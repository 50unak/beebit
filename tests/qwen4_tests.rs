//! Qwen4 (`qwen4exp`): a small random model against a plain reference written from llama.cpp's `qwen4exp.cpp`,
//! and batches, saved states, split files and streamed experts against single tokens, bit for bit.

use beebit::engine::{Engine, EngineMode, KvCache};
use beebit::gguf::{GgufFile, GgufWriter, MetadataValue};
use beebit::threadpool::SubCorePool;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const D: usize = 256;
const HC: usize = 4;
const LR: usize = 32;
const LAYERS: usize = 5;
const VOCAB: usize = 96;
const EOS: u32 = 7;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 64;
const ROT: usize = 32;
const THETA: f64 = 10000.0;
const EPS: f64 = 1e-6;
// Gated DeltaNet.
const DS: usize = 32;
const NK: usize = 4;
const NV: usize = 8;
const CONV: usize = 4;
const KEY_DIM: usize = NK * DS;
const VALUE_DIM: usize = NV * DS;
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM;
// Experts.
const EXPERTS: usize = 6;
const USED: usize = 2;
const FFN: usize = 64;
// Block index: 4 blocks of 4 tokens are kept, so choosing begins with the 20th token.
const IH: usize = 4;
const ID: usize = 32;
const POOL: usize = 4;
const KEEP: usize = 4;
// Table.
const PLE_LAYER: usize = 1;
const NGRAM: usize = 3;
const ROWS: usize = 2;
const PD: usize = 64;
const MULT: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];
const SIZES: [u64; 4] = [53, 47, 43, 41];
const OFFSETS: [u64; 4] = [0, 53, 100, 143];

/// The KV type is set for the whole process, so one test runs at a time.
static ONE: Mutex<()> = Mutex::new(());

fn recurrent(l: usize) -> bool {
    l != 2 && l != 4
}

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * s
            })
            .collect()
    }
    /// Around 1, as norm weights are.
    fn norm(&mut self, n: usize) -> Vec<f32> {
        self.vec(n, 0.3).iter().map(|v| 1.0 + v).collect()
    }
}

struct Model {
    /// Matrices that share an input are stored as one, as in the published files.
    fused: bool,
    t: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl Model {
    fn new(fused: bool) -> Self {
        let mut r = Rng(11);
        let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let wide = HC * D;
        let mat = |t: &mut Vec<(String, Vec<u64>, Vec<f32>)>, r: &mut Rng, name: String, rows: usize, cols: usize, s: f32| {
            t.push((name, vec![cols as u64, rows as u64], r.vec(rows * cols, s)))
        };
        mat(&mut t, &mut r, "token_embd.weight".into(), VOCAB, D, 0.5);
        mat(&mut t, &mut r, "output.weight".into(), VOCAB, D, 0.5);
        let mixer = |t: &mut Vec<_>, r: &mut Rng, at: &str, head: bool| {
            t.push((format!("{at}_norm.weight"), vec![wide as u64], r.norm(wide)));
            t.push((format!("{at}_down.weight"), vec![wide as u64, LR as u64], r.vec(LR * wide, 0.15)));
            t.push((format!("{at}_up.weight"), vec![LR as u64, wide as u64], r.vec(wide * LR, 0.5)));
            if !head {
                t.push((format!("{at}_inject.weight"), vec![wide as u64, HC as u64], r.vec(HC * wide, 0.15)));
            }
        };
        mixer(&mut t, &mut r, "output_hc", true);
        for l in 0..LAYERS {
            let b = |s: &str| format!("blk.{l}.{s}");
            mixer(&mut t, &mut r, &b("hc_attn"), false);
            mixer(&mut t, &mut r, &b("hc_ffn"), false);
            if recurrent(l) {
                mat(&mut t, &mut r, b("attn_qkv.weight"), CONV_DIM, D, 0.1);
                mat(&mut t, &mut r, b("attn_gate.weight"), VALUE_DIM, D, 0.1);
                mat(&mut t, &mut r, b("ssm_beta.weight"), NV, D, 0.1);
                mat(&mut t, &mut r, b("ssm_alpha.weight"), NV, D, 0.1);
                mat(&mut t, &mut r, b("ssm_conv1d.weight"), CONV_DIM, CONV, 0.5);
                t.push((b("ssm_dt.bias"), vec![NV as u64], r.vec(NV, 1.0)));
                t.push((b("ssm_a"), vec![NV as u64], r.vec(NV, 1.0).iter().map(|v| -v.exp()).collect()));
                t.push((b("ssm_norm.weight"), vec![DS as u64], r.norm(DS)));
                mat(&mut t, &mut r, b("ssm_out.weight"), D, VALUE_DIM, 0.1);
            } else {
                mat(&mut t, &mut r, b("attn_q.weight"), 2 * HEADS * HD, D, 0.1);
                mat(&mut t, &mut r, b("attn_k.weight"), KV * HD, D, 0.1);
                mat(&mut t, &mut r, b("attn_v.weight"), KV * HD, D, 0.1);
                mat(&mut t, &mut r, b("attn_output.weight"), D, HEADS * HD, 0.1);
                t.push((b("attn_q_norm.weight"), vec![HD as u64], r.norm(HD)));
                t.push((b("attn_k_norm.weight"), vec![HD as u64], r.norm(HD)));
                mat(&mut t, &mut r, b("indexer.q_proj.weight"), IH * ID, D, 0.1);
                mat(&mut t, &mut r, b("indexer.k_proj.weight"), ID, D, 0.1);
                t.push((b("indexer.q_norm.weight"), vec![ID as u64], r.norm(ID)));
                t.push((b("indexer.k_norm.weight"), vec![ID as u64], r.norm(ID)));
            }
            if l == PLE_LAYER {
                mat(&mut t, &mut r, b("ple_key.weight"), wide, D, 0.1);
                mat(&mut t, &mut r, b("ple_value.weight"), D, D, 0.1);
                for n in ["key", "query", "conv"] {
                    t.push((b(&format!("ple_norm_{n}.weight")), vec![wide as u64], r.norm(wide)));
                }
                mat(&mut t, &mut r, b("ple_conv1d.weight"), wide, CONV, 0.5);
            }
            let (d, f, e) = (D as u64, FFN as u64, EXPERTS as u64);
            mat(&mut t, &mut r, b("ffn_gate_inp.weight"), EXPERTS, D, 0.4);
            for n in ["gate", "up"] {
                t.push((b(&format!("ffn_{n}_exps.weight")), vec![d, f, e], r.vec(EXPERTS * FFN * D, 0.1)));
                mat(&mut t, &mut r, b(&format!("ffn_{n}_shexp.weight")), FFN, D, 0.1);
            }
            t.push((b("ffn_down_exps.weight"), vec![f, d, e], r.vec(EXPERTS * FFN * D, 0.1)));
            mat(&mut t, &mut r, b("ffn_down_shexp.weight"), D, FFN, 0.1);
            t.push((b("ffn_gate_inp_shexp.weight"), vec![d], r.vec(D, 0.1)));
        }
        mat(&mut t, &mut r, "per_layer_token_embd.weight".into(), SIZES.iter().sum::<u64>() as usize, PD, 0.5);
        Self { fused, t }
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.t.iter().find(|(n, _, _)| n == name).unwrap_or_else(|| panic!("no {name}")).2
    }

    /// `[cols, rows]` matrix number `e` of `name` times `x`.
    fn mul_nth(&self, name: &str, e: usize, x: &[f64], rows: usize) -> Vec<f64> {
        let w = &self.get(name)[e * rows * x.len()..];
        (0..rows).map(|r| x.iter().zip(&w[r * x.len()..]).map(|(x, &w)| x * w as f64).sum()).collect()
    }

    fn mul(&self, name: &str, x: &[f64], rows: usize) -> Vec<f64> {
        assert_eq!(self.get(name).len(), rows * x.len(), "{name}");
        self.mul_nth(name, 0, x, rows)
    }

    /// Writes the model as `parts` files (the table in the last) and returns the path of the first.
    fn write(&self, name: &str, parts: usize) -> PathBuf {
        let mut kv: Vec<(&str, MetadataValue)> = Vec::new();
        let mut u = |k: &'static str, v: usize| kv.push((k, MetadataValue::U32(v as u32)));
        u("embedding_length", D);
        u("block_count", LAYERS + 1);
        u("nextn_predict_layers", 1);
        u("context_length", 4096);
        u("attention.head_count", HEADS);
        u("attention.head_count_kv", KV);
        u("attention.key_length", HD);
        u("attention.value_length", HD);
        u("rope.dimension_count", ROT);
        u("ssm.conv_kernel", CONV);
        u("ssm.state_size", DS);
        u("ssm.group_count", NK);
        u("ssm.time_step_rank", NV);
        u("ssm.inner_size", VALUE_DIM);
        u("full_attention_interval", 4);
        u("expert_count", EXPERTS);
        u("expert_used_count", USED);
        u("expert_feed_forward_length", FFN);
        u("expert_shared_feed_forward_length", FFN);
        u("hyper_connection.count", HC);
        u("hyper_connection.low_rank", LR);
        u("attention.indexer.head_count", IH);
        u("attention.indexer.key_length", ID);
        u("attention.indexer.top_k", KEEP * POOL);
        u("ple.ngram_size", NGRAM);
        u("ple.heads_per_ngram", ROWS);
        u("ple.conv_kernel", CONV);
        u("ple.eos_token_id", EOS as usize);
        u("embedding_length_per_layer_input", PD);
        kv.push(("rope.freq_base", MetadataValue::F32(THETA as f32)));
        kv.push(("attention.layer_norm_rms_epsilon", MetadataValue::F32(EPS as f32)));
        kv.push(("attention.recurrent_layers", MetadataValue::ArrayBool((0..=LAYERS).map(|l| l < LAYERS && recurrent(l)).collect())));
        let ratios = (0..=LAYERS).map(|l| if l < LAYERS && recurrent(l) { 0 } else { POOL as i32 }).collect();
        kv.push(("attention.compress_ratios", MetadataValue::ArrayI32(ratios)));
        kv.push(("ple.layers", MetadataValue::ArrayI32(vec![PLE_LAYER as i32])));
        kv.push(("ple.layer_multipliers", MetadataValue::ArrayU64(MULT.to_vec())));
        kv.push(("ple.head_offsets", MetadataValue::ArrayU64(OFFSETS.to_vec())));
        kv.push(("ple.head_vocab_sizes", MetadataValue::ArrayU64(SIZES.to_vec())));

        // The published files keep these pairs together.
        let mut t = self.t.clone();
        if self.fused {
            for (a, b, both) in [
                ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
                ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"),
                ("attn_qkv", "attn_gate", "attn_qkv_gate"),
                ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
            ] {
                for l in 0..LAYERS {
                    let at = |t: &Vec<(String, Vec<u64>, Vec<f32>)>, n: &str| t.iter().position(|x| x.0 == format!("blk.{l}.{n}.weight"));
                    let Some(j) = at(&t, b) else { continue };
                    let (_, dims, v) = t.remove(j);
                    let i = at(&t, a).unwrap();
                    t[i].0 = format!("blk.{l}.{both}.weight");
                    t[i].1[1] += dims[1];
                    t[i].2.extend(v);
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("beebit_qwen4_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |i: usize| dir.join(if parts == 1 { format!("{name}.gguf") } else { format!("{name}-{:05}-of-{parts:05}.gguf", i + 1) });
        let table = t.pop().unwrap();
        for i in 0..parts {
            let mut w = GgufWriter::new();
            if i == 0 {
                w.add_kv("general.architecture", MetadataValue::String("qwen4exp".into()));
                for (k, v) in &kv {
                    w.add_kv(&format!("qwen4exp.{k}"), v.clone());
                }
            }
            if parts > 1 {
                w.add_kv("split.no", MetadataValue::U16(i as u16));
                w.add_kv("split.count", MetadataValue::U16(parts as u16));
                w.add_kv("split.tensors.count", MetadataValue::I32(t.len() as i32 + 1));
            }
            let each = t.len().div_ceil((parts - 1).max(1));
            for (n, dims, v) in t.iter().skip(if parts == 1 { 0 } else { i * each }).take(each) {
                w.add_tensor_f32(n, dims, v).unwrap();
            }
            if i + 1 == parts {
                w.add_tensor_f32(&table.0, &table.1, &table.2).unwrap();
            }
            w.write_to(path(i)).unwrap();
        }
        path(0)
    }
}

fn remove(path: &Path) {
    for p in beebit::gguf::part_paths(path) {
        std::fs::remove_file(p).unwrap();
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + EPS).sqrt();
    x.iter().zip(w).map(|(v, &w)| v * s * w as f64).collect()
}

fn l2(x: &[f64]) -> Vec<f64> {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + EPS).sqrt();
    x.iter().map(|v| v * s).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn rope(x: &mut [f64], pos: usize) {
    for i in 0..ROT / 2 {
        let (s, c) = (pos as f64 / THETA.powf(2.0 * i as f64 / ROT as f64)).sin_cos();
        let (a, b) = (x[i], x[i + ROT / 2]);
        (x[i], x[i + ROT / 2]) = (a * c - b * s, a * s + b * c);
    }
}

/// Everything the model remembers, as plain lists over the tokens so far.
#[derive(Clone, Default)]
struct Reference {
    tokens: Vec<u32>,
    /// Inputs of the convolutions of every layer.
    conv: Vec<Vec<Vec<f64>>>,
    ssm: Vec<Vec<f64>>,
    ple: Vec<Vec<f64>>,
    keys: Vec<Vec<Vec<f64>>>,
    values: Vec<Vec<Vec<f64>>>,
    raw: Vec<Vec<Vec<f64>>>,
    /// Smallest distance at a choice (expert or block) of the last token, relative to the scores.
    margin: f64,
    /// Blocks were left out for the last token.
    sparse: bool,
}

impl Reference {
    fn new() -> Self {
        let lists = vec![Vec::new(); LAYERS];
        Self { conv: lists.clone(), ssm: vec![vec![0.0; NV * DS * DS]; LAYERS], keys: lists.clone(), values: lists.clone(), raw: lists, ..Default::default() }
    }

    fn choose(&mut self, scores: &[f64], n: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        if n < order.len() {
            let spread = scores[order[0]] - scores[order[order.len() - 1]];
            self.margin = self.margin.min((scores[order[n - 1]] - scores[order[n]]) / spread.max(1e-9));
            order.truncate(n);
        }
        order.sort_unstable();
        order
    }

    fn mix(m: &Model, at: &str, res: &[Vec<f64>], head: bool) -> (Vec<f64>, Vec<f64>) {
        let norm = m.get(&format!("{at}_norm.weight"));
        let xn: Vec<f64> = (0..HC).flat_map(|s| rms(&res[s], &norm[s * D..(s + 1) * D])).collect();
        let lo: Vec<f64> = m.mul(&format!("{at}_down.weight"), &xn, LR).iter().map(|v| silu(v / HC as f64)).collect();
        let gate = m.mul(&format!("{at}_up.weight"), &lo, HC * D);
        let mixed = (0..D).map(|i| (0..HC).map(|s| xn[s * D + i] * sigmoid(gate[s * D + i])).sum::<f64>() / HC as f64).collect();
        let inject = if head { Vec::new() } else { m.mul(&format!("{at}_inject.weight"), &xn, HC).iter().map(|v| 2.0 * sigmoid(v / HC as f64)).collect() };
        (mixed, inject)
    }

    fn combine(res: &mut [Vec<f64>], out: &[f64], w: &[f64]) {
        for (r, w) in res.iter_mut().zip(w) {
            r.iter_mut().zip(out).for_each(|(r, o)| *r += o * w);
        }
    }

    fn table(&mut self, m: &Model, res: &mut [Vec<f64>]) {
        let b = |s: &str| format!("blk.{PLE_LAYER}.ple_{s}.weight");
        let t = self.tokens.len() - 1;
        let mut ctx = vec![self.tokens[t]];
        for s in 1..NGRAM {
            let cut = ctx.len() > 1 && ctx[s - 1] == EOS;
            ctx.push(if s > t || cut { EOS } else { self.tokens[t - s] });
        }
        let table = m.get("per_layer_token_embd.weight");
        let mut emb = Vec::new();
        for n in 2..=NGRAM {
            let mixed = (0..n).fold(0u64, |a, j| a ^ (ctx[j] as u64 * MULT[j]));
            for g in 0..ROWS {
                let h = (n - 2) * ROWS + g;
                let row = (mixed % SIZES[h] + OFFSETS[h]) as usize;
                emb.extend(table[row * PD..(row + 1) * PD].iter().map(|&v| v as f64));
            }
        }
        let (key, value) = (m.mul(&b("key"), &emb, HC * D), m.mul(&b("value"), &emb, D));
        let mut gated = Vec::new();
        let mut x = Vec::new();
        for s in 0..HC {
            let r = s * D..(s + 1) * D;
            let k = rms(&key[r.clone()], &m.get(&b("norm_key"))[r.clone()]);
            let q = rms(&res[s], &m.get(&b("norm_query"))[r.clone()]);
            let z = dot(&k, &q) / (D as f64).sqrt();
            let g = sigmoid(z.signum() * z.abs().max(1e-6).sqrt());
            let v: Vec<f64> = value.iter().map(|v| v * g).collect();
            x.extend(rms(&v, &m.get(&b("norm_conv"))[r]));
            gated.push(v);
        }
        self.ple.push(x);
        let w = m.get(&b("conv1d"));
        for s in 0..HC {
            for i in 0..D {
                let c = s * D + i;
                let sum: f64 = (0..CONV)
                    .filter(|k| (CONV - 1 - k) * NGRAM <= t)
                    .map(|k| w[c * CONV + k] as f64 * self.ple[t - (CONV - 1 - k) * NGRAM][c])
                    .sum();
                res[s][i] += gated[s][i] + silu(sum);
            }
        }
    }

    fn delta_net(&mut self, m: &Model, l: usize, x: &[f64]) -> Vec<f64> {
        let b = |s: &str| format!("blk.{l}.{s}");
        self.conv[l].push(m.mul(&b("attn_qkv.weight"), x, CONV_DIM));
        let z = m.mul(&b("attn_gate.weight"), x, VALUE_DIM);
        let (al, be) = (m.mul(&b("ssm_alpha.weight"), x, NV), m.mul(&b("ssm_beta.weight"), x, NV));
        let w = m.get(&b("ssm_conv1d.weight"));
        let t = self.conv[l].len() - 1;
        let conv: Vec<f64> = (0..CONV_DIM)
            .map(|c| silu((0..CONV).filter(|k| CONV - 1 - k <= t).map(|k| w[c * CONV + k] as f64 * self.conv[l][t + k + 1 - CONV][c]).sum()))
            .collect();
        let mut o = Vec::new();
        for h in 0..NV {
            let hk = h % NK;
            let (q, k) = (l2(&conv[hk * DS..][..DS]), l2(&conv[KEY_DIM + hk * DS..][..DS]));
            let v = &conv[2 * KEY_DIM + h * DS..][..DS];
            let decay = ((1.0 + (al[h] + m.get(&b("ssm_dt.bias"))[h] as f64).exp()).ln() * m.get(&b("ssm_a"))[h] as f64).exp();
            let s = &mut self.ssm[l][h * DS * DS..(h + 1) * DS * DS];
            let mut oh = vec![0.0; DS];
            for j in 0..DS {
                let row = &mut s[j * DS..(j + 1) * DS];
                row.iter_mut().for_each(|r| *r *= decay);
                let delta = (v[j] - dot(row, &k)) * sigmoid(be[h]);
                row.iter_mut().zip(&k).for_each(|(r, k)| *r += k * delta);
                oh[j] = dot(row, &q) / (DS as f64).sqrt();
            }
            o.extend(rms(&oh, m.get(&b("ssm_norm.weight"))).iter().zip(&z[h * DS..]).map(|(o, &z)| o * sigmoid(z)));
        }
        m.mul(&b("ssm_out.weight"), &o, D)
    }

    fn attention(&mut self, m: &Model, l: usize, x: &[f64]) -> Vec<f64> {
        let b = |s: &str| format!("blk.{l}.{s}.weight");
        let pos = self.tokens.len() - 1;
        let turned = |v: &[f64], norm: &str, pos: usize| {
            let mut v = rms(v, m.get(&b(norm)));
            rope(&mut v, pos);
            v
        };
        let k = m.mul(&b("attn_k"), x, KV * HD);
        self.keys[l].push(k.chunks(HD).flat_map(|k| turned(k, "attn_k_norm", pos)).collect());
        self.values[l].push(m.mul(&b("attn_v"), x, KV * HD));
        self.raw[l].push(m.mul(&b("indexer.k_proj"), x, ID));
        let iq: Vec<Vec<f64>> = m.mul(&b("indexer.q_proj"), x, IH * ID).chunks(ID).map(|q| turned(q, "indexer.q_norm", pos)).collect();
        let blocks = (pos + 1) / POOL;
        let scores: Vec<f64> = (0..blocks)
            .map(|c| {
                let mean: Vec<f64> = (0..ID).map(|i| (0..POOL).map(|j| self.raw[l][c * POOL + j][i]).sum::<f64>() / POOL as f64).collect();
                let key = turned(&mean, "indexer.k_norm", c * POOL);
                iq.iter().map(|q| dot(q, &key).max(0.0)).sum()
            })
            .collect();
        self.sparse = blocks > KEEP;
        let mut seen: Vec<usize> = self.choose(&scores, KEEP).iter().flat_map(|c| c * POOL..(c + 1) * POOL).collect();
        seen.extend(blocks * POOL..=pos);
        let qg = m.mul(&b("attn_q"), x, 2 * HEADS * HD);
        let mut o = Vec::new();
        for h in 0..HEADS {
            let q = turned(&qg[2 * h * HD..][..HD], "attn_q_norm", pos);
            let g = h / (HEADS / KV) * HD;
            let e: Vec<f64> = seen.iter().map(|&t| (dot(&q, &self.keys[l][t][g..g + HD]) / (HD as f64).sqrt()).exp()).collect();
            let sum: f64 = e.iter().sum();
            for i in 0..HD {
                let v: f64 = seen.iter().zip(&e).map(|(&t, e)| e / sum * self.values[l][t][g + i]).sum();
                o.push(v * sigmoid(qg[(2 * h + 1) * HD + i]));
            }
        }
        m.mul(&b("attn_output"), &o, D)
    }

    fn experts(&mut self, m: &Model, l: usize, x: &[f64]) -> Vec<f64> {
        let b = |s: &str| format!("blk.{l}.ffn_{s}.weight");
        let ffn = |suffix: &str, e: usize| {
            let g = m.mul_nth(&b(&format!("gate_{suffix}")), e, x, FFN);
            let u = m.mul_nth(&b(&format!("up_{suffix}")), e, x, FFN);
            let h: Vec<f64> = g.iter().zip(&u).map(|(&g, u)| silu(g) * u).collect();
            m.mul_nth(&b(&format!("down_{suffix}")), e, &h, D)
        };
        let logits = m.mul(&b("gate_inp"), x, EXPERTS);
        let used = self.choose(&logits, USED);
        let sum: f64 = used.iter().map(|&e| logits[e].exp()).sum();
        let own = sigmoid(m.mul(&b("gate_inp_shexp"), x, 1)[0]);
        let mut y: Vec<f64> = ffn("shexp", 0).iter().map(|v| v * own).collect();
        for e in used {
            y.iter_mut().zip(ffn("exps", e)).for_each(|(y, v)| *y += logits[e].exp() / sum * v);
        }
        y
    }

    /// Scores of all words after one more token.
    fn step(&mut self, m: &Model, token: u32) -> Vec<f64> {
        self.tokens.push(token);
        self.margin = f64::INFINITY;
        let x: Vec<f64> = m.get("token_embd.weight")[token as usize * D..][..D].iter().map(|&v| v as f64).collect();
        let mut res = vec![x; HC];
        for l in 0..LAYERS {
            if l == PLE_LAYER {
                self.table(m, &mut res);
            }
            let (x, w) = Self::mix(m, &format!("blk.{l}.hc_attn"), &res, false);
            let y = if recurrent(l) { self.delta_net(m, l, &x) } else { self.attention(m, l, &x) };
            Self::combine(&mut res, &y, &w);
            let (x, w) = Self::mix(m, &format!("blk.{l}.hc_ffn"), &res, false);
            let y = self.experts(m, l, &x);
            Self::combine(&mut res, &y, &w);
        }
        let (x, _) = Self::mix(m, "output_hc", &res, true);
        m.mul("output.weight", &x, VOCAB)
    }
}

/// `n` tokens for which every expert and block is chosen clearly (with a near-tie, rounding alone changes the choice),
/// an end of text among them, and the reference scores after each.
fn clear_tokens(m: &Model, n: usize, least: f64) -> (Vec<u32>, Vec<Vec<f64>>) {
    let (mut state, mut want) = (Reference::new(), Vec::new());
    let mut next = 5u32;
    'token: while want.len() < n {
        for i in 0..4 * VOCAB as u32 {
            let token = if want.len() == 10 && i == 0 { EOS } else { (next + i * 37) % VOCAB as u32 };
            let mut s = state.clone();
            let scores = s.step(m, token);
            if s.margin >= least || (token == EOS && i == 0) {
                state = s;
                want.push(scores);
                next = token + 41;
                continue 'token;
            }
        }
        panic!("no clear token at {}", want.len());
    }
    assert!(state.sparse, "the text is too short to leave blocks out");
    (state.tokens, want)
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let a: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    dot(&a, b) / (dot(&a, &a) * dot(b, b)).sqrt()
}

fn decode(e: &Engine, pool: &SubCorePool, kv: &mut KvCache, tokens: &[u32], start: usize) -> Vec<Vec<f32>> {
    let mut sc = e.new_scratch(pool);
    let mut one = |i: usize, t: u32| {
        let mut logits = Vec::new();
        e.forward_token_logits(t, start + i, kv, &mut sc, pool, EngineMode::Exact, &mut logits);
        logits
    };
    tokens.iter().enumerate().map(|(i, &t)| one(i, t)).collect()
}

fn read(e: &Engine, pool: &SubCorePool, kv: &mut KvCache, tokens: &[u32], start: usize) -> Vec<f32> {
    let mut logits = Vec::new();
    e.prefill_tokens_logits(tokens, start, kv, &mut e.new_scratch(pool), pool, EngineMode::Exact, &mut logits);
    logits
}

fn some_tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| if i % 50 == 13 { EOS } else { (i * i * 7 + i * 37 + 5) % VOCAB as u32 }).collect()
}

#[test]
fn qwen4_matches_the_reference() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let m = Model::new(true);
    let (tokens, want) = clear_tokens(&m, 44, 0.02);
    let pool = SubCorePool::new(4);
    let mut first: Option<Vec<Vec<f32>>> = None;
    for fused in [true, false] {
        let path = Model { fused, t: m.t.clone() }.write(if fused { "fused" } else { "apart" }, 1);
        let gguf = GgufFile::open(&path).unwrap();
        let e = Engine::load(&gguf, &pool, EngineMode::Exact, 64, None).unwrap();
        assert_eq!(e.cfg.num_layers, LAYERS);
        let got = decode(&e, &pool, &mut e.new_kv_cache(), &tokens, 0);
        let worst = got.iter().zip(&want).map(|(g, w)| cosine(g, w)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        eprintln!("fused {fused}: lowest cosine {:.5} at token {}", worst.1, worst.0);
        assert!(worst.1 > 0.995, "token {}: cosine {} to the reference", worst.0, worst.1);
        match first {
            Some(ref f) => assert!(*f == got, "the two ways to store the same matrices differ"),
            None => first = Some(got),
        }
        remove(&path);
    }
}

#[test]
fn qwen4_batches_have_the_bits_of_single_tokens() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = Model::new(true).write("batch", 1);
    let gguf = GgufFile::open(&path).unwrap();
    let tokens = some_tokens(300);
    let mut plain = Vec::new();
    for (threads, kv_type) in [(4, "f16"), (1, "f16"), (3, "q8")] {
        beebit::engine::set_kv_cache_type(kv_type).unwrap();
        let pool = SubCorePool::new(threads);
        let e = Engine::load(&gguf, &pool, EngineMode::Exact, 320, None).unwrap();
        let one = decode(&e, &pool, &mut e.new_kv_cache(), &tokens, 0);
        for n in [1usize, 2, 4, 9, 19, 20, 21, 131, 300] {
            assert!(read(&e, &pool, &mut e.new_kv_cache(), &tokens[..n], 0) == one[n - 1], "{n} tokens read together, {threads} threads, {kv_type}");
        }
        // In pieces, and a used cache that starts over.
        let mut kv = e.new_kv_cache();
        for ends in [&[3usize, 5, 18, 26, 150, 300][..], &[17, 40]] {
            let mut at = 0;
            for &end in ends {
                assert!(read(&e, &pool, &mut kv, &tokens[at..end], at) == one[end - 1], "piece {at}..{end}, {threads} threads, {kv_type}");
                at = end;
            }
        }
        match kv_type {
            "f16" if plain.is_empty() => plain = one,
            "f16" => assert!(plain == one, "the number of threads changes the result"),
            _ => {}
        }
    }
    beebit::engine::set_kv_cache_type("f16").unwrap();
    // Experts read from the disk when they are needed.
    let pool = SubCorePool::new(4);
    let e = Engine::load_with_moe_cache(&gguf, &pool, EngineMode::Exact, 320, 0.4).unwrap();
    assert!(e.moe_store.is_some());
    assert!(decode(&e, &pool, &mut e.new_kv_cache(), &tokens[..40], 0) == plain[..40], "streamed experts differ");
    assert!(read(&e, &pool, &mut e.new_kv_cache(), &tokens, 0) == plain[299], "streamed experts differ in a batch");
    remove(&path);
}

#[test]
fn qwen4_goes_on_from_a_saved_state() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let path = Model::new(true).write("resume", 1);
    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    let e = Engine::load(&gguf, &pool, EngineMode::Exact, 128, None).unwrap();
    let mut kv = e.new_kv_cache();
    let chat = some_tokens(70);
    // Places inside a block of four and at its end, before and after blocks are left out.
    for at in [6usize, 8, 37, 47] {
        read(&e, &pool, &mut kv, &chat[..at], 0);
        e.save_recurrent(&mut kv, &chat[..at]);
        // A reply that the next question does not repeat.
        decode(&e, &pool, &mut kv, &[1, 2, 3, 4, 5, 6, 8, 9], at);
        let mut next = chat[..at].to_vec();
        next.extend((0..15).map(|i| (i * 11 + 3) % VOCAB as u32));
        assert_eq!(e.resume_recurrent(&mut kv, &next), at);
        let got = read(&e, &pool, &mut kv, &next[at..], at);
        assert!(got == read(&e, &pool, &mut e.new_kv_cache(), &next, 0), "after {at} tokens");
    }
    remove(&path);
}

#[test]
fn qwen4_in_several_files_is_the_same_model() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let m = Model::new(true);
    let pool = SubCorePool::new(4);
    let tokens = some_tokens(30);
    let run = |path: &Path| {
        let e = Engine::load(&GgufFile::open(path).unwrap(), &pool, EngineMode::Exact, 64, None).unwrap();
        read(&e, &pool, &mut e.new_kv_cache(), &tokens, 0)
    };
    let (whole, parts) = (m.write("whole", 1), m.write("parts", 3));
    let want = run(&whole);
    for p in beebit::gguf::part_paths(&parts) {
        assert!(run(&p) == want, "opened by {}", p.display());
    }
    remove(&whole);
    remove(&parts);
}
