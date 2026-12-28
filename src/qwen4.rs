//! Qwen4 MoE (`qwen4exp`): four parallel residual streams instead of one, mixed before every block
//! and written back with learned weights (hyper-connections); Gated DeltaNet in three of four layers;
//! attention that keeps only the most relevant blocks of a long context (QSA); and one layer that reads
//! hashed word pairs and triples from a table on disk (PLE). Port of llama.cpp's `qwen4exp.cpp`.
//!
//! One function runs one token or a batch: every value is computed the same way in both, so decode
//! and prefill agree bit for bit.

use crate::engine::{load_tiled, load_tiled_row_ranges, KvCache, ModelConfig, RopeTables};
use crate::gdn::{matmul, quantize_acts, read_f32, Acts, GdnLayer, GdnScratch, SyncPtr};
use crate::gguf::{dequantize_row_slice, GgmlType, GgufFile, MetadataValue, ModelFile};
use crate::moe::{ExpertStore, MoeFfn, MoeParams, MoeScratch};
use crate::ple::F32Rows;
use crate::simd::{dot_f32, dot_f32_rows, rmsnorm, rmsnorm_inplace, sigmoid_mul_inplace_f32, silu_mul_inplace_f32, TiledMatrix};
use crate::threadpool::SubCorePool;
use std::cell::RefCell;
use std::io;
use std::sync::Arc;

/// Shapes and constants that only this family has.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// Residual streams.
    pub hc: usize,
    /// Inner size of the stream mixers.
    pub low_rank: usize,
    /// Query heads and head size of the block index.
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// Tokens in a block, and blocks that a query keeps.
    pub pool: usize,
    pub keep: usize,
    /// Attention layers in order; the index of a layer in it is its place in `KvCache::idx_keys`.
    pub attn_layers: Vec<usize>,
    pub ple: Option<PleParams>,
}

/// The layer with the n-gram table.
#[derive(Debug, Clone, PartialEq)]
pub struct PleParams {
    pub layer: usize,
    /// Longest n-gram, also the step between the taps of the convolution.
    pub ngram: usize,
    /// Table rows read for each n-gram length, and values in a row.
    pub heads: usize,
    pub dim: usize,
    pub conv_k: usize,
    pub eos: u32,
    pub mult: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl PleParams {
    /// Positions before a token that its convolution reads.
    fn hist(&self) -> usize {
        (self.conv_k - 1) * self.ngram
    }

    /// Table rows of a token; `prev[s]` is the token `s + 1` places before it (`None` before the start).
    fn rows(&self, token: u32, prev: &[Option<u32>], out: &mut Vec<u64>) {
        out.clear();
        let mut mixed = (token as u64).wrapping_mul(self.mult[0]);
        // From an end of text (or the start) on, everything earlier counts as end of text.
        let mut cut = false;
        for n in 1..self.ngram {
            let t = prev[n - 1].filter(|&t| t != self.eos && !cut);
            cut = t.is_none();
            mixed ^= (t.unwrap_or(self.eos) as u64).wrapping_mul(self.mult[n]);
            for h in (n - 1) * self.heads..n * self.heads {
                out.push(mixed % self.sizes[h] + self.offsets[h]);
            }
        }
    }
}

fn bad(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

impl Params {
    /// `recurrent[l]`: layer `l` is a Gated DeltaNet layer.
    pub fn from_gguf(gguf: &GgufFile, arch: &str, d: usize, recurrent: &[bool]) -> io::Result<Self> {
        let meta = |k: &str| gguf.metadata.get(&format!("{arch}.{k}"));
        let num = |k: &str| meta(k).and_then(MetadataValue::as_usize).filter(|&v| v > 0).ok_or_else(|| bad(format!("Missing key {arch}.{k}")));
        let hc = num("hyper_connection.count")?;
        let low_rank = num("hyper_connection.low_rank")?;
        if hc < 2 || hc % 4 != 0 || low_rank % 4 != 0 {
            return Err(bad(format!("Unsupported hyper-connections: {hc} streams, rank {low_rank}")));
        }
        let attn_layers: Vec<usize> = (0..recurrent.len()).filter(|&l| !recurrent[l]).collect();
        let ratio = |l: usize| meta("attention.compress_ratios").and_then(|v| v.usize_at(l)).unwrap_or(0);
        let pool = attn_layers.first().map_or(4, |&l| ratio(l));
        let top_k = num("attention.indexer.top_k")?;
        if pool < 2 || top_k % pool != 0 || attn_layers.iter().any(|&l| ratio(l) != pool) {
            return Err(bad(format!("Unsupported sparse attention: blocks of {pool}, {top_k} tokens kept")));
        }
        let n_ple = match meta("ple.layers") {
            Some(MetadataValue::ArrayI32(a)) => a.len(),
            Some(MetadataValue::ArrayU32(a)) => a.len(),
            Some(MetadataValue::ArrayU64(a)) => a.len(),
            _ => 0,
        };
        let ple = match n_ple {
            0 => None,
            1 => {
                let layer = meta("ple.layers").and_then(|v| v.usize_at(0)).unwrap_or(usize::MAX);
                let list = |k: &str, n: usize| -> io::Result<Vec<u64>> {
                    let v = meta(k).ok_or_else(|| bad(format!("Missing key {arch}.{k}")))?;
                    (0..n).map(|i| v.usize_at(i).map(|x| x as u64).ok_or_else(|| bad(format!("{arch}.{k} is too short")))).collect()
                };
                let (ngram, heads) = (num("ple.ngram_size")?, num("ple.heads_per_ngram")?);
                if !(2..=8).contains(&ngram) || heads > 64 {
                    return Err(bad(format!("Unsupported n-gram table: {ngram}-grams, {heads} rows each")));
                }
                let rows = (ngram - 1) * heads;
                let p = PleParams {
                    layer,
                    ngram,
                    heads,
                    dim: num("embedding_length_per_layer_input")?,
                    conv_k: num("ple.conv_kernel")?,
                    eos: meta("ple.eos_token_id").and_then(MetadataValue::as_u32).ok_or_else(|| bad(format!("Missing key {arch}.ple.eos_token_id")))?,
                    mult: list("ple.layer_multipliers", ngram)?,
                    offsets: list("ple.head_offsets", rows)?,
                    sizes: list("ple.head_vocab_sizes", rows)?,
                };
                if recurrent.get(layer) != Some(&true) || rows * p.dim != d || p.sizes.contains(&0) {
                    return Err(bad(format!("Unsupported n-gram table in layer {layer}: {rows} rows of {}", p.dim)));
                }
                Some(p)
            }
            n => return Err(bad(format!("{arch}.ple.layers names {n} layers, only one is supported"))),
        };
        Ok(Self {
            hc,
            low_rank,
            idx_heads: num("attention.indexer.head_count")?,
            idx_dim: num("attention.indexer.key_length")?,
            pool,
            keep: top_k / pool,
            attn_layers,
            ple,
        })
    }

    /// Values kept in `KvCache::rs` after the Gated DeltaNet states: the convolution history and the last
    /// tokens for the table, then the sum of the open block for every attention layer.
    pub fn state_len(&self, d: usize) -> usize {
        self.sums_at(d) + self.attn_layers.len() * self.idx_dim
    }

    fn sums_at(&self, d: usize) -> usize {
        self.ple.as_ref().map_or(0, |p| p.hist() * self.hc * d + p.ngram - 1)
    }

    /// Block keys of the index for a context of `ctx` tokens.
    pub fn idx_len(&self, ctx: usize) -> usize {
        self.attn_layers.len() * (ctx / self.pool) * self.idx_dim
    }
}

fn load_float_rows(gguf: &GgufFile, file: &mut ModelFile, name: &str, rows: usize, cols: usize) -> io::Result<F32Rows> {
    F32Rows::load(gguf, file, name, rows, cols)
}

fn check(name: &str, m: TiledMatrix, rows: usize, cols: usize) -> io::Result<TiledMatrix> {
    if (m.rows(), m.cols()) != (rows, cols) {
        return Err(bad(format!("{name}: shape {}x{}, expected {rows}x{cols}", m.rows(), m.cols())));
    }
    Ok(m)
}

/// Joins the streams into the input of a block.
struct Mixer {
    /// One norm weight for every value of every stream.
    norm: Vec<f32>,
    down: TiledMatrix,
    up: TiledMatrix,
    /// Weights with which the block's output goes back to each stream (not for the output head).
    inject: Option<TiledMatrix>,
}

impl Mixer {
    /// `at`: name of the tensors up to the part, e.g. `blk.0.hc_attn`.
    fn load(gguf: &GgufFile, file: &mut ModelFile, at: &str, p: &Params, d: usize, head: bool) -> io::Result<Self> {
        let wide = p.hc * d;
        let fused = format!("{at}_down_inject.weight");
        let (down, inject) = if gguf.tensors.contains_key(&fused) {
            let mut part = |r: std::ops::Range<usize>| load_tiled_row_ranges(gguf, file, &fused, std::iter::once(r), false);
            (part(0..p.low_rank)?, Some(part(p.low_rank..p.low_rank + p.hc)?))
        } else {
            let down = load_tiled(gguf, file, &format!("{at}_down.weight"), false)?;
            (down, if head { None } else { Some(load_tiled(gguf, file, &format!("{at}_inject.weight"), false)?) })
        };
        Ok(Self {
            norm: read_f32(gguf, file, &format!("{at}_norm.weight"), wide)?,
            down: check(at, down, p.low_rank, wide)?,
            up: check(at, load_tiled(gguf, file, &format!("{at}_up.weight"), false)?, wide, p.low_rank)?,
            inject: inject.map(|m| check(at, m, p.hc, wide)).transpose()?,
        })
    }

    fn byte_len(&self) -> usize {
        self.norm.len() * 4 + self.down.byte_len() + self.up.byte_len() + self.inject.as_ref().map_or(0, TiledMatrix::byte_len)
    }

    /// `out[t * d..]` = mixed streams of token `t`; the scatter weights go to `scr.inj[t * hc..]`.
    fn mix(&self, p: &Params, res: &[f32], b: usize, d: usize, eps: f32, scr: &mut MixScratch, out: &mut [f32], pool: &SubCorePool) {
        let (hc, wide, lr) = (p.hc, p.hc * d, p.low_rank);
        for (v, n) in [(&mut scr.xn, b * wide), (&mut scr.lo, b * lr), (&mut scr.gate, b * wide), (&mut scr.inj, b * hc)] {
            grow(v, n);
        }
        let xn = SyncPtr(scr.xn.as_mut_ptr());
        each_token(b, pool, |t| {
            for s in 0..hc {
                let i = t * wide + s * d;
                // SAFETY: a token and stream of its own.
                let dst = unsafe { std::slice::from_raw_parts_mut(xn.get().add(i), d) };
                rmsnorm(&res[i..i + d], &self.norm[s * d..(s + 1) * d], eps, dst);
            }
        });
        let scale = 1.0 / hc as f32;
        match self.inject {
            Some(ref inject) => {
                quantize_acts(&mut scr.acts, &scr.xn, b, wide, &[&self.down, inject], pool);
                matmul(inject, &scr.acts, b, &mut scr.inj, hc, pool);
                for w in &mut scr.inj[..b * hc] {
                    *w = 2.0 / (1.0 + (-(*w * scale)).exp());
                }
            }
            None => quantize_acts(&mut scr.acts, &scr.xn, b, wide, &[&self.down], pool),
        }
        matmul(&self.down, &scr.acts, b, &mut scr.lo, lr, pool);
        let ones = vec![1.0f32; lr];
        for lo in scr.lo[..b * lr].chunks_exact_mut(lr) {
            lo.iter_mut().for_each(|v| *v *= scale);
            silu_mul_inplace_f32(lo, &ones);
        }
        quantize_acts(&mut scr.acts_lo, &scr.lo, b, lr, &[&self.up], pool);
        matmul(&self.up, &scr.acts_lo, b, &mut scr.gate, wide, pool);
        let (gate, out) = (&scr.gate, SyncPtr(out.as_mut_ptr()));
        each_token(b, pool, |t| {
            // SAFETY: a token of its own.
            let (x, out) = unsafe {
                (std::slice::from_raw_parts_mut(xn.get().add(t * wide), wide), std::slice::from_raw_parts_mut(out.get().add(t * d), d))
            };
            sigmoid_mul_inplace_f32(x, &gate[t * wide..(t + 1) * wide]);
            let (first, rest) = x.split_at(d);
            out.copy_from_slice(first);
            for s in rest.chunks_exact(d) {
                out.iter_mut().zip(s).for_each(|(o, &v)| *o += v);
            }
            out.iter_mut().for_each(|o| *o *= scale);
        });
    }
}

/// Adds a block's output to every stream, each with its own weight.
fn scatter(res: &mut [f32], out: &[f32], inj: &[f32], b: usize, d: usize, hc: usize, pool: &SubCorePool) {
    assert!(res.len() >= b * hc * d && out.len() >= b * d && inj.len() >= b * hc);
    let res = SyncPtr(res.as_mut_ptr());
    each_token(b, pool, |t| {
        let o = &out[t * d..(t + 1) * d];
        for s in 0..hc {
            // SAFETY: a token of its own.
            let r = unsafe { std::slice::from_raw_parts_mut(res.get().add((t * hc + s) * d), d) };
            let w = inj[t * hc + s];
            r.iter_mut().zip(o).for_each(|(r, &o)| *r += o * w);
        }
    });
}

/// Runs `f` for every token of a batch; one token is not worth waking the other threads.
fn each_token(b: usize, pool: &SubCorePool, f: impl Fn(usize) + Sync) {
    if b == 1 {
        f(0);
    } else {
        pool.parallel_for(b, |_tid, t| f(t));
    }
}

fn grow(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// `out[t * rows + r] = row r . x_t`.
fn float_mul(m: &F32Rows, xs: &[f32], b: usize, out: &mut [f32], pool: &SubCorePool) {
    const STEP: usize = 16;
    assert!(out.len() >= b * m.rows);
    let out = SyncPtr(out.as_mut_ptr());
    pool.parallel_for(m.rows.div_ceil(STEP), |_tid, i| {
        let r = i * STEP..((i + 1) * STEP).min(m.rows);
        // SAFETY: every task writes its own rows.
        unsafe { m.matmul_range(xs, m.cols, b, r.clone(), out.get().add(r.start), m.rows) };
    });
}

/// The table and the weights of the layer that reads it.
struct Ple {
    file: ModelFile,
    table_off: u64,
    table_type: GgmlType,
    row_bytes: usize,
    key: F32Rows,
    value: F32Rows,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[tap][channel]`, oldest tap first.
    conv: Vec<f32>,
}

impl Ple {
    fn load(gguf: &GgufFile, file: &mut ModelFile, p: &PleParams, hc: usize, d: usize) -> io::Result<Self> {
        let name = "per_layer_token_embd.weight";
        let info = gguf.tensors.get(name).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing {name}")))?;
        let need = p.offsets.iter().zip(&p.sizes).map(|(o, s)| o + s).max().unwrap_or(0);
        if info.cols() != p.dim || (info.rows() as u64) < need {
            return Err(bad(format!("{name}: {} rows of {} values, expected {need} of {}", info.rows(), info.cols(), p.dim)));
        }
        let wide = hc * d;
        let n = |s: &str| format!("blk.{}.ple_{s}.weight", p.layer);
        Ok(Self {
            file: ModelFile::open(&gguf.path)?,
            table_off: gguf.data_offset + info.rel_offset,
            table_type: info.ggml_type,
            row_bytes: info.byte_len / info.rows(),
            key: load_float_rows(gguf, file, &n("key"), wide, d)?,
            value: load_float_rows(gguf, file, &n("value"), d, d)?,
            norm_key: read_f32(gguf, file, &n("norm_key"), wide)?,
            norm_query: read_f32(gguf, file, &n("norm_query"), wide)?,
            norm_conv: read_f32(gguf, file, &n("norm_conv"), wide)?,
            conv: {
                let w = read_f32(gguf, file, &n("conv1d"), wide * p.conv_k)?;
                (0..w.len()).map(|i| w[i % wide * p.conv_k + i / wide]).collect()
            },
        })
    }

    fn byte_len(&self) -> usize {
        self.key.byte_len() + self.value.byte_len() + 4 * (3 * self.norm_key.len() + self.conv.len())
    }

    /// Reads the rows of every token into `emb` (`d` values each).
    fn read(&self, p: &PleParams, tokens: &[u32], last: &[f32], emb: &mut [f32], d: usize, pool: &SubCorePool) -> io::Result<()> {
        let n_prev = p.ngram - 1;
        // `last[s]`: 1 + the token `s + 1` places before the batch, 0 when there is none.
        let prev = |t: usize, s: usize| if s < t { Some(tokens[t - 1 - s]) } else { Some(last[s - t] as u32).filter(|&v| v > 0).map(|v| v - 1) };
        let mut rows = Vec::with_capacity(tokens.len() * n_prev * p.heads);
        let mut one = Vec::new();
        for (t, &token) in tokens.iter().enumerate() {
            let before: Vec<Option<u32>> = (0..n_prev).map(|s| prev(t, s)).collect();
            p.rows(token, &before, &mut one);
            rows.extend_from_slice(&one);
        }
        assert!(emb.len() >= tokens.len() * d && rows.len() * p.dim == tokens.len() * d);
        let emb = SyncPtr(emb.as_mut_ptr());
        let err = std::sync::Mutex::new(None);
        // Reads wait for the disk, so they go out side by side.
        pool.parallel_for(rows.len(), |_tid, i| {
            let mut raw = vec![0u8; self.row_bytes];
            // SAFETY: a row of its own.
            let dst = unsafe { std::slice::from_raw_parts_mut(emb.get().add(i * p.dim), p.dim) };
            match self.file.read_at(&mut raw, self.table_off + rows[i] * self.row_bytes as u64) {
                Ok(()) => dequantize_row_slice(&raw, self.table_type, dst),
                Err(e) => {
                    dst.fill(0.0);
                    *err.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
                }
            }
        });
        err.into_inner().unwrap_or_else(|p| p.into_inner()).map_or(Ok(()), Err)
    }

    /// Adds what the table says about each token to its streams. `state`: the convolution history as a ring by
    /// position, then the last tokens.
    #[allow(clippy::too_many_arguments)]
    fn apply(&self, p: &PleParams, tokens: &[u32], pos: usize, res: &mut [f32], hc: usize, d: usize, eps: f32, state: &mut [f32], scr: &mut PleScratch, pool: &SubCorePool) {
        let (b, wide, hist) = (tokens.len(), hc * d, p.hist());
        let (ring, last) = state.split_at_mut(hist * wide);
        for (v, n) in [(&mut scr.emb, b * d), (&mut scr.key, b * wide), (&mut scr.value, b * d), (&mut scr.gated, b * wide), (&mut scr.x, b * wide)] {
            grow(v, n);
        }
        if let Err(e) = self.read(p, tokens, last, &mut scr.emb, d, pool) {
            eprintln!("[BeeBit] n-gram table read failed: {e}");
        }
        float_mul(&self.key, &scr.emb, b, &mut scr.key, pool);
        float_mul(&self.value, &scr.emb, b, &mut scr.value, pool);
        let (key, gated, x, res) = (SyncPtr(scr.key.as_mut_ptr()), SyncPtr(scr.gated.as_mut_ptr()), SyncPtr(scr.x.as_mut_ptr()), SyncPtr(res.as_mut_ptr()));
        let value = &scr.value;
        each_token(b, pool, |t| {
            let mut query = vec![0.0f32; d];
            for s in 0..hc {
                let (i, w) = (t * wide + s * d, s * d..(s + 1) * d);
                // SAFETY: a token and stream of its own.
                let (k, g, x, r) = unsafe {
                    let part = |p: SyncPtr| std::slice::from_raw_parts_mut(p.get().add(i), d);
                    (part(key), part(gated), part(x), part(res))
                };
                rmsnorm_inplace(k, &self.norm_key[w.clone()], eps);
                rmsnorm(r, &self.norm_query[w.clone()], eps, &mut query);
                let dot = dot_f32(k, &query) * (1.0 / (d as f32).sqrt());
                let root = if dot == 0.0 { 0.0 } else { dot.abs().max(1e-6).sqrt().copysign(dot) };
                let gate = 1.0 / (1.0 + (-root).exp());
                g.iter_mut().zip(&value[t * d..]).for_each(|(g, &v)| *g = v * gate);
                rmsnorm(g, &self.norm_conv[w], eps, x);
            }
        });
        let (x, gated, ring_now) = (&scr.x, &scr.gated, &*ring);
        each_token(b, pool, |t| {
            let mut sum = vec![0.0f32; wide];
            for (k, w) in self.conv.chunks_exact(wide).enumerate() {
                let back = (p.conv_k - 1 - k) * p.ngram;
                let from = if back <= t {
                    &x[(t - back) * wide..][..wide]
                } else if back <= pos + t {
                    &ring_now[(pos + t - back) % hist * wide..][..wide]
                } else {
                    continue;
                };
                for ((s, &x), &w) in sum.iter_mut().zip(from).zip(w) {
                    *s += x * w;
                }
            }
            silu_mul_inplace_f32(&mut sum, &vec![1.0; wide]);
            // SAFETY: a token of its own.
            let r = unsafe { std::slice::from_raw_parts_mut(res.get().add(t * wide), wide) };
            for ((r, &g), &c) in r.iter_mut().zip(&gated[t * wide..]).zip(&sum) {
                *r += g + c;
            }
        });
        for t in b.saturating_sub(hist)..b {
            ring[(pos + t) % hist * wide..][..wide].copy_from_slice(&scr.x[t * wide..(t + 1) * wide]);
        }
        let old = last.to_vec();
        for (s, l) in last.iter_mut().enumerate() {
            *l = if s < b { (tokens[b - 1 - s] + 1) as f32 } else { old[s - b] };
        }
    }
}

struct Attention {
    /// Index of this layer among the attention layers.
    nth: usize,
    wq: TiledMatrix,
    wgate: TiledMatrix,
    wk: TiledMatrix,
    wv: TiledMatrix,
    wo: TiledMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q: F32Rows,
    idx_k: F32Rows,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

thread_local! {
    static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static QUERIES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static PICKED: RefCell<Picked> = RefCell::new(Picked::default());
}

/// Keys and values of the chosen positions of one KV head, side by side.
#[derive(Default)]
pub struct Picked {
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub kq: Vec<i8>,
    pub vq: Vec<i8>,
    pub ks: Vec<f32>,
    pub vs: Vec<f32>,
}

/// Blocks that a query sees, in order: the `keep` best of `scores` (the earlier one of two equal ones).
fn best_blocks(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    if keep < order.len() {
        order.select_nth_unstable_by(keep, |&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
        order.truncate(keep);
        order.sort_unstable();
    }
    order
}

impl Attention {
    fn load(gguf: &GgufFile, file: &mut ModelFile, l: usize, cfg: &ModelConfig, p: &Params) -> io::Result<Self> {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let (d, ld) = (cfg.hidden_size, cfg.ld(l));
        let (hd, qd, kd) = (ld.head_dim, ld.q_dim(), ld.kv_dim());
        // Per head: its query rows, then its gate rows.
        let pick = |gate: usize| (0..ld.num_heads).map(move |h| (2 * h + gate) * hd..(2 * h + gate + 1) * hd);
        let wq = load_tiled_row_ranges(gguf, file, &n("attn_q"), pick(0), false)?;
        let wgate = load_tiled_row_ranges(gguf, file, &n("attn_q"), pick(1), false)?;
        let mut mat = |s: &str, rows: usize, cols: usize| check(&n(s), load_tiled(gguf, file, &n(s), false)?, rows, cols);
        Ok(Self {
            nth: p.attn_layers.iter().position(|&a| a == l).unwrap_or(0),
            wq: check(&n("attn_q"), wq, qd, d)?,
            wgate: check(&n("attn_q"), wgate, qd, d)?,
            wk: mat("attn_k", kd, d)?,
            wv: mat("attn_v", kd, d)?,
            wo: mat("attn_output", d, qd)?,
            q_norm: read_f32(gguf, file, &n("attn_q_norm"), hd)?,
            k_norm: read_f32(gguf, file, &n("attn_k_norm"), hd)?,
            idx_q: load_float_rows(gguf, file, &n("indexer.q_proj"), p.idx_heads * p.idx_dim, d)?,
            idx_k: load_float_rows(gguf, file, &n("indexer.k_proj"), p.idx_dim, d)?,
            idx_q_norm: read_f32(gguf, file, &n("indexer.q_norm"), p.idx_dim)?,
            idx_k_norm: read_f32(gguf, file, &n("indexer.k_norm"), p.idx_dim)?,
        })
    }

    fn byte_len(&self) -> usize {
        [&self.wq, &self.wgate, &self.wk, &self.wv, &self.wo].iter().map(|m| m.byte_len()).sum::<usize>()
            + self.idx_q.byte_len()
            + self.idx_k.byte_len()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(&self, l: usize, cfg: &ModelConfig, p: &Params, rope: &RopeTables, x: &[f32], b: usize, pos: usize, kv: &mut KvCache, sum_at: usize, scr: &mut AttnScratch, out: &mut [f32], pool: &SubCorePool) {
        let (d, ld, eps) = (cfg.hidden_size, cfg.ld(l), cfg.rms_eps);
        let (hd, qd, kd, id) = (ld.head_dim, ld.q_dim(), ld.kv_dim(), p.idx_dim);
        let share = ld.num_heads / ld.num_kv_heads;
        for (v, n) in [(&mut scr.q, b * qd), (&mut scr.gate, b * qd), (&mut scr.k, b * kd), (&mut scr.v, b * kd), (&mut scr.o, b * qd)] {
            grow(v, n);
        }
        quantize_acts(&mut scr.acts, x, b, d, &[&self.wq, &self.wgate, &self.wk, &self.wv], pool);
        matmul(&self.wq, &scr.acts, b, &mut scr.q, qd, pool);
        matmul(&self.wgate, &scr.acts, b, &mut scr.gate, qd, pool);
        matmul(&self.wk, &scr.acts, b, &mut scr.k, kd, pool);
        matmul(&self.wv, &scr.acts, b, &mut scr.v, kd, pool);

        // Keys of the blocks that end in this batch.
        grow(&mut scr.raw, b * id);
        float_mul(&self.idx_k, x, b, &mut scr.raw, pool);
        let blocks_at = self.nth * (kv.max_seq_len / p.pool) * id;
        for t in 0..b {
            let at = pos + t;
            let sum = &mut kv.rs[sum_at..sum_at + id];
            let raw = &scr.raw[t * id..(t + 1) * id];
            if at % p.pool == 0 {
                sum.copy_from_slice(raw);
            } else {
                sum.iter_mut().zip(raw).for_each(|(s, &v)| *s += v);
            }
            if at % p.pool == p.pool - 1 {
                let key = &mut kv.idx_keys[blocks_at + at / p.pool * id..][..id];
                let scale = 1.0 / p.pool as f32;
                key.iter_mut().zip(sum.iter()).for_each(|(k, &s)| *k = s * scale);
                rmsnorm_inplace(key, &self.idx_k_norm, eps);
                rope.apply_inplace(key, at + 1 - p.pool);
            }
        }

        let (q, k, v) = (SyncPtr(scr.q.as_mut_ptr()), SyncPtr(scr.k.as_mut_ptr()), &scr.v);
        let kv_ptr = KvPtr(kv);
        each_token(b, pool, |t| {
            for h in 0..ld.num_heads {
                // SAFETY: a token of its own.
                let q = unsafe { std::slice::from_raw_parts_mut(q.get().add(t * qd + h * hd), hd) };
                rmsnorm_inplace(q, &self.q_norm, eps);
                rope.apply_inplace(q, pos + t);
            }
            for h in 0..ld.num_kv_heads {
                let i = t * kd + h * hd;
                // SAFETY: a token of its own, here and in the cache.
                let (k, kv) = unsafe { (std::slice::from_raw_parts_mut(k.get().add(i), hd), &mut *kv_ptr.get()) };
                rmsnorm_inplace(k, &self.k_norm, eps);
                rope.apply_inplace(k, pos + t);
                let off = kv.offset(l, h, pos + t);
                kv.store_k(off, k);
                kv.store_v(off, &v[i..i + hd]);
            }
        });

        // Tokens before this one see every block, so they attend to the whole context.
        let dense = ((p.keep + 1) * p.pool - 1).saturating_sub(pos).min(b);
        let kv = &*kv;
        let (q, o) = (&scr.q, SyncPtr(scr.o.as_mut_ptr()));
        if dense == 1 && b == 1 {
            crate::engine::decode_attention(kv, l, ld.num_kv_heads, share, hd, 0, pos + 1, cfg.attn_scale, q, &mut scr.o, pool);
        } else if dense > 0 {
            let step = (32 / share).max(1);
            let parts = dense.div_ceil(step);
            pool.parallel_for(parts * ld.num_kv_heads, |_tid, i| {
                let (h, t0) = (i / parts, i % parts * step);
                let n = step.min(dense - t0);
                let lens: Vec<usize> = (0..n * share).map(|j| pos + t0 + j / share + 1).collect();
                QUERIES.with(|c| {
                    let mut buf = c.borrow_mut();
                    grow(&mut buf, 2 * n * share * hd);
                    let (qs, os) = buf[..2 * n * share * hd].split_at_mut(n * share * hd);
                    let at = |t: usize| (t0 + t) * qd + h * share * hd;
                    for (t, dst) in qs.chunks_exact_mut(share * hd).enumerate() {
                        dst.copy_from_slice(&q[at(t)..at(t) + share * hd]);
                    }
                    SCORES.with(|s| kv.attend(qs, &lens, &vec![0; lens.len()], kv.offset(l, h, 0), hd, cfg.attn_scale, &mut s.borrow_mut(), os));
                    for (t, src) in os.chunks_exact(share * hd).enumerate() {
                        // SAFETY: the heads of one KV head of one token.
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), o.get().add(at(t)), share * hd) };
                    }
                });
            });
        }
        if dense < b {
            self.sparse(l, cfg, p, rope, x, dense..b, pos, kv, blocks_at, &mut scr.idx_q, q, o, pool);
        }

        let gate = &scr.gate;
        each_token(b, pool, |t| {
            // SAFETY: a token of its own.
            let o = unsafe { std::slice::from_raw_parts_mut(o.get().add(t * qd), qd) };
            sigmoid_mul_inplace_f32(o, &gate[t * qd..(t + 1) * qd]);
        });
        quantize_acts(&mut scr.acts_o, &scr.o, b, qd, &[&self.wo], pool);
        matmul(&self.wo, &scr.acts_o, b, out, d, pool);
    }

    /// Attention of the tokens `ts` of a batch to their best blocks and the block that is still open.
    #[allow(clippy::too_many_arguments)]
    fn sparse(&self, l: usize, cfg: &ModelConfig, p: &Params, rope: &RopeTables, x: &[f32], ts: std::ops::Range<usize>, pos: usize, kv: &KvCache, blocks_at: usize, idx_q: &mut Vec<f32>, q: &[f32], o: SyncPtr, pool: &SubCorePool) {
        let (d, ld, id, nh) = (cfg.hidden_size, cfg.ld(l), p.idx_dim, p.idx_heads);
        let (hd, qd, share) = (ld.head_dim, ld.q_dim(), ld.num_heads / ld.num_kv_heads);
        let (n, first) = (ts.len(), pos + ts.start);
        grow(idx_q, n * nh * id);
        float_mul(&self.idx_q, &x[ts.start * d..ts.end * d], n, idx_q, pool);
        for (i, h) in idx_q[..n * nh * id].chunks_exact_mut(id).enumerate() {
            rmsnorm_inplace(h, &self.idx_q_norm, cfg.rms_eps);
            rope.apply_inplace(h, first + i / nh);
        }
        let idx_q = &*idx_q;
        // Score of block `c` for token `t`: the sum of the positive products of its heads.
        let score = |t: usize, blocks: std::ops::Range<usize>, out: &mut [f32]| {
            let qs = &idx_q[t * nh * id..(t + 1) * nh * id];
            for (s, c) in out.iter_mut().zip(blocks) {
                let key = &kv.idx_keys[blocks_at + c * id..][..id];
                *s = 0.0;
                for four in qs.chunks(4 * id) {
                    let k = four.len() / id;
                    let heads: [&[f32]; 4] = std::array::from_fn(|i| &four[i.min(k - 1) * id..][..id]);
                    dot_f32_rows(key, &heads, k)[..k].iter().for_each(|&v| *s += v.max(0.0));
                }
            }
        };
        let closed = |t: usize| (first + t + 1) / p.pool;
        // Positions that token `t` sees, as runs `(start, length)`.
        let runs = |t: usize, best: &[u32]| -> Vec<(usize, usize)> {
            let mut r: Vec<(usize, usize)> = Vec::with_capacity(best.len() + 1);
            let open = closed(t) * p.pool;
            for (s, len) in best.iter().map(|&c| (c as usize * p.pool, p.pool)).chain([(open, first + t + 1 - open)]) {
                match r.last_mut() {
                    Some(last) if last.0 + last.1 == s => last.1 += len,
                    _ if len > 0 => r.push((s, len)),
                    _ => {}
                }
            }
            r
        };
        // SAFETY of the writes to `o`: every task has query heads of its own.
        let attend = |t: usize, h0: usize, nq: usize, picked: &Picked, len: usize| {
            let at = (ts.start + t) * qd + h0 * hd;
            let out = unsafe { std::slice::from_raw_parts_mut(o.get().add(at), nq * hd) };
            SCORES.with(|s| kv.attend_picked(&q[at..at + nq * hd], nq, picked, len, hd, cfg.attn_scale, &mut s.borrow_mut(), out));
        };
        if n > 1 {
            pool.parallel_for(n, |_tid, t| {
                let mut scores = vec![0.0f32; closed(t)];
                score(t, 0..closed(t), &mut scores);
                let runs = runs(t, &best_blocks(&scores, p.keep));
                PICKED.with(|c| {
                    let picked = &mut *c.borrow_mut();
                    for h in 0..ld.num_kv_heads {
                        let len = kv.pick(l, h, &runs, picked);
                        for part in (0..share).step_by(32) {
                            attend(t, h * share + part, (share - part).min(32), picked, len);
                        }
                    }
                });
            });
            return;
        }
        // One token: its blocks and heads are shared among the threads.
        const STEP: usize = 256;
        let mut scores = vec![0.0f32; closed(0)];
        let (n_blocks, sp) = (scores.len(), SyncPtr(scores.as_mut_ptr()));
        pool.parallel_for(n_blocks.div_ceil(STEP), |_tid, i| {
            let r = i * STEP..((i + 1) * STEP).min(n_blocks);
            // SAFETY: blocks of its own.
            score(0, r.clone(), unsafe { std::slice::from_raw_parts_mut(sp.get().add(r.start), r.len()) });
        });
        let runs = runs(0, &best_blocks(&scores, p.keep));
        let picked: Vec<std::sync::Mutex<(Picked, usize)>> = (0..ld.num_kv_heads).map(|_| Default::default()).collect();
        pool.parallel_for(ld.num_kv_heads, |_tid, h| {
            let mut g = picked[h].lock().unwrap_or_else(|e| e.into_inner());
            g.1 = kv.pick(l, h, &runs, &mut g.0);
        });
        let picked: Vec<(Picked, usize)> = picked.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
        let group = crate::engine::attn_group_size(ld.num_kv_heads, share, pool.num_threads());
        let parts = share.div_ceil(group);
        pool.parallel_for(ld.num_kv_heads * parts, |_tid, i| {
            let (h, part) = (i / parts, i % parts * group);
            attend(0, h * share + part, group.min(share - part), &picked[h].0, picked[h].1);
        });
    }
}

#[derive(Clone, Copy)]
struct KvPtr(*mut KvCache);
unsafe impl Send for KvPtr {}
unsafe impl Sync for KvPtr {}
impl KvPtr {
    fn get(self) -> *mut KvCache {
        self.0
    }
}

#[allow(clippy::large_enum_variant)]
enum Block {
    DeltaNet(GdnLayer),
    Attention(Attention),
}

struct Layer {
    mix_attn: Mixer,
    block: Block,
    mix_ffn: Mixer,
    moe: MoeFfn,
}

pub struct Qwen4Model {
    p: Params,
    layers: Vec<Layer>,
    ple: Option<Ple>,
    head: Mixer,
}

#[derive(Default)]
struct MixScratch {
    xn: Vec<f32>,
    lo: Vec<f32>,
    gate: Vec<f32>,
    inj: Vec<f32>,
    acts: Acts,
    acts_lo: Acts,
}

#[derive(Default)]
struct AttnScratch {
    q: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    raw: Vec<f32>,
    idx_q: Vec<f32>,
    acts: Acts,
    acts_o: Acts,
}

#[derive(Default)]
struct PleScratch {
    emb: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    gated: Vec<f32>,
    x: Vec<f32>,
}

/// Buffers reused from token to token.
#[derive(Default)]
pub struct Scratch {
    res: Vec<f32>,
    x: Vec<f32>,
    out: Vec<f32>,
    mix: MixScratch,
    attn: AttnScratch,
    ple: PleScratch,
    gdn: GdnScratch,
}

impl Qwen4Model {
    pub fn load(gguf: &GgufFile, file: &mut ModelFile, cfg: &ModelConfig, moe: &MoeParams, store: Option<&Arc<ExpertStore>>, pool: &SubCorePool) -> io::Result<Self> {
        let p = cfg.qwen4.clone().ok_or_else(|| bad("not a Qwen4 model"))?;
        let gdn = cfg.gdn.ok_or_else(|| bad("Qwen4 without Gated DeltaNet sizes"))?;
        let d = cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            layers.push(Layer {
                mix_attn: Mixer::load(gguf, file, &format!("blk.{l}.hc_attn"), &p, d, false)?,
                block: if cfg.ld(l).recurrent {
                    Block::DeltaNet(GdnLayer::load(gguf, file, l, d, &gdn, true)?)
                } else {
                    Block::Attention(Attention::load(gguf, file, l, cfg, &p)?)
                },
                mix_ffn: Mixer::load(gguf, file, &format!("blk.{l}.hc_ffn"), &p, d, false)?,
                moe: MoeFfn::load(gguf, file, l, d, cfg.rms_eps, moe, false, store, pool)?,
            });
        }
        let ple = p.ple.as_ref().map(|t| Ple::load(gguf, file, t, p.hc, d)).transpose()?;
        let head = Mixer::load(gguf, file, "output_hc", &p, d, true)?;
        Ok(Self { p, layers, ple, head })
    }

    pub fn byte_len(&self) -> usize {
        let layer = |l: &Layer| {
            let block = match &l.block {
                Block::DeltaNet(g) => g.byte_len(),
                Block::Attention(a) => a.byte_len(),
            };
            l.mix_attn.byte_len() + block + l.mix_ffn.byte_len() + l.moe.byte_len()
        };
        self.layers.iter().map(layer).sum::<usize>() + self.head.byte_len() + self.ple.as_ref().map_or(0, Ple::byte_len)
    }

    /// Runs `tokens` from position `pos` on. `out` gets what the LM head reads (already normed): for every token, or only
    /// for the last one when it has room for one.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, cfg: &ModelConfig, rope: &RopeTables, embed: impl Fn(u32, &mut [f32]) + Sync, tokens: &[u32], pos: usize, kv: &mut KvCache, scr: &mut Scratch, moe: &mut MoeScratch, out: &mut [f32], pool: &SubCorePool) {
        let (b, d, p, eps) = (tokens.len(), cfg.hidden_size, &self.p, cfg.rms_eps);
        let (hc, wide) = (p.hc, p.hc * d);
        let gdn = cfg.gdn.as_ref().expect("checked when loading");
        let state_at = kv.rs.len() - p.state_len(d);
        for (v, n) in [(&mut scr.res, b * wide), (&mut scr.x, b * d), (&mut scr.out, b * d)] {
            grow(v, n);
        }
        let res = SyncPtr(scr.res.as_mut_ptr());
        each_token(b, pool, |t| {
            // SAFETY: a token of its own.
            let r = unsafe { std::slice::from_raw_parts_mut(res.get().add(t * wide), wide) };
            let (first, rest) = r.split_at_mut(d);
            embed(tokens[t], first);
            rest.chunks_exact_mut(d).for_each(|s| s.copy_from_slice(first));
        });
        for (l, layer) in self.layers.iter().enumerate() {
            if let (Some(ple), Some(t)) = (&self.ple, p.ple.as_ref().filter(|t| t.layer == l)) {
                let state = &mut kv.rs[state_at..state_at + p.sums_at(d)];
                ple.apply(t, tokens, pos, &mut scr.res, hc, d, eps, state, &mut scr.ple, pool);
            }
            layer.mix_attn.mix(p, &scr.res, b, d, eps, &mut scr.mix, &mut scr.x, pool);
            match &layer.block {
                Block::DeltaNet(g) => {
                    let state = kv.recurrent_state(l, gdn.state_len());
                    g.forward(gdn, &scr.x, b, d, state, eps, &mut scr.out, d, &mut scr.gdn, pool);
                }
                Block::Attention(a) => {
                    let sum_at = state_at + p.sums_at(d) + a.nth * p.idx_dim;
                    a.forward(l, cfg, p, rope, &scr.x, b, pos, kv, sum_at, &mut scr.attn, &mut scr.out, pool);
                }
            }
            scatter(&mut scr.res, &scr.out, &scr.mix.inj, b, d, hc, pool);
            layer.mix_ffn.mix(p, &scr.res, b, d, eps, &mut scr.mix, &mut scr.x, pool);
            moe.ensure_input(b, d);
            moe.xn[..b * d].copy_from_slice(&scr.x[..b * d]);
            // SAFETY: `scr.out` holds `b` rows of `d` values.
            unsafe { layer.moe.forward(b, &scr.x, moe, scr.out.as_mut_ptr(), d, pool) };
            scatter(&mut scr.res, &scr.out, &scr.mix.inj, b, d, hc, pool);
        }
        let n = if out.len() >= b * d { b } else { 1 };
        self.head.mix(p, &scr.res[(b - n) * wide..b * wide], n, d, eps, &mut scr.mix, &mut out[..n * d], pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_blocks_are_in_order_and_the_earlier_wins_a_tie() {
        assert_eq!(best_blocks(&[1.0, 3.0, 2.0, 3.0, 0.0], 2), [1, 3]);
        assert_eq!(best_blocks(&[2.0, 1.0, 2.0, 2.0], 2), [0, 2]);
        assert_eq!(best_blocks(&[0.0; 6], 3), [0, 1, 2]);
        assert_eq!(best_blocks(&[1.0, 2.0], 5), [0, 1]);
    }

    /// Nothing before an end of text (or before the start) may change the rows.
    #[test]
    fn table_rows_stop_at_the_end_of_a_text() {
        let p = PleParams { layer: 1, ngram: 3, heads: 2, dim: 4, conv_k: 4, eos: 9, mult: vec![23703573157769, 20109073645365, 8052911324071], offsets: vec![0, 100, 200, 300], sizes: vec![97, 89, 83, 79] };
        let rows = |t: u32, prev: [Option<u32>; 2]| {
            let mut v = Vec::new();
            p.rows(t, &prev, &mut v);
            v
        };
        let two = (5u64 * 23703573157769) ^ (6 * 20109073645365);
        let three = two ^ (7 * 8052911324071);
        assert_eq!(rows(5, [Some(6), Some(7)]), [two % 97, 100 + two % 89, 200 + three % 83, 300 + three % 79]);
        assert_eq!(rows(5, [Some(9), Some(7)]), rows(5, [None, None]));
        assert_eq!(rows(5, [Some(6), None]), rows(5, [Some(6), Some(9)]));
        assert_ne!(rows(9, [Some(6), Some(7)]), rows(9, [Some(9), Some(9)]));
    }
}
