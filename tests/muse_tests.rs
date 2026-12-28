//! Muse Glimmer on a small synthetic model: normalized embeddings, window layers with RoPE and full
//! layers without it, a separate output gate, norms after attention and FFN, logit scale and
//! softcap. The engine is checked against a plain f64 reference written from llama.cpp's
//! `muse-glimmer.cpp`, and decode against prefill. Then the tokenizer, the chat format and the
//! message headers of a reply.

use beebit::engine::{Engine, EngineMode};
use beebit::fast_head::LmHeadStrategy;
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;
use beebit::tokenizer::{BpeTokenizer, Utf8Stream};

const D: usize = 512;
const LAYERS: usize = 5;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 64;
const FFN: usize = 768;
const VOCAB: usize = 320;
const WINDOW: usize = 5;
const EPS: f64 = 1e-5;
const SOFTCAP: f64 = 20.0;
const LOGIT_SCALE: f64 = 0.25;
const THETA: f64 = 500_000.0;

enum Kv {
    S(&'static str),
    U(u32),
    F(f32),
    Strs(Vec<String>),
    I32s(Vec<i32>),
    Bools(Vec<bool>),
}

/// A GGUF file of f32 tensors.
fn write_gguf(name: &str, kvs: &[(&str, Kv)], tensors: &[(String, Vec<usize>, Vec<f32>)]) -> std::path::PathBuf {
    let u32_ = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    let u64_ = |b: &mut Vec<u8>, v: usize| b.extend_from_slice(&(v as u64).to_le_bytes());
    let s_ = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    u32_(&mut b, 3);
    u64_(&mut b, tensors.len());
    u64_(&mut b, kvs.len());
    for (k, v) in kvs {
        s_(&mut b, k);
        let array = |b: &mut Vec<u8>, kind: u32, n: usize| {
            u32_(b, 9);
            u32_(b, kind);
            u64_(b, n);
        };
        match v {
            Kv::S(s) => {
                u32_(&mut b, 8);
                s_(&mut b, s);
            }
            Kv::U(v) => {
                u32_(&mut b, 4);
                u32_(&mut b, *v);
            }
            Kv::F(v) => {
                u32_(&mut b, 6);
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::Strs(v) => {
                array(&mut b, 8, v.len());
                v.iter().for_each(|s| s_(&mut b, s));
            }
            Kv::I32s(v) => {
                array(&mut b, 5, v.len());
                v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            }
            Kv::Bools(v) => {
                array(&mut b, 7, v.len());
                b.extend(v.iter().map(|&x| x as u8));
            }
        }
    }
    let mut off = 0;
    for (name, dims, v) in tensors {
        s_(&mut b, name);
        u32_(&mut b, dims.len() as u32);
        dims.iter().for_each(|&d| u64_(&mut b, d));
        u32_(&mut b, 0);
        u64_(&mut b, off);
        off += (v.len() * 4).next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    for (_, _, v) in tensors {
        v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        b.resize(b.len().next_multiple_of(32), 0);
    }
    let path = std::env::temp_dir().join(format!("beebit_test_{name}_{}.gguf", std::process::id()));
    std::fs::write(&path, &b).unwrap();
    path
}

fn weights() -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = |n: usize, mid: f32, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed >> 12;
                seed ^= seed << 25;
                seed ^= seed >> 27;
                mid + scale * ((seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u32 << 23) as f32 - 1.0)
            })
            .collect()
    };
    let mut t = vec![
        ("token_embd.weight".to_string(), vec![D, VOCAB], rnd(VOCAB * D, 0.0, 3.0)),
        ("output_norm.weight".to_string(), vec![D], rnd(D, 1.0, 0.3)),
        ("output.weight".to_string(), vec![D, VOCAB], rnd(VOCAB * D, 0.0, 0.5)),
    ];
    for l in 0..LAYERS {
        let mut add = |name: &str, dims: Vec<usize>, mid: f32, scale: f32| {
            let v = rnd(dims.iter().product(), mid, scale);
            t.push((format!("blk.{l}.{name}.weight"), dims, v));
        };
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            add(n, vec![D], 1.0, 0.3);
        }
        add("attn_q", vec![D, HEADS * HD], 0.0, 0.08);
        add("attn_k", vec![D, KV_HEADS * HD], 0.0, 0.08);
        add("attn_v", vec![D, KV_HEADS * HD], 0.0, 0.08);
        add("attn_gate", vec![D, HEADS * HD], 0.0, 0.15);
        add("attn_output", vec![HEADS * HD, D], 0.0, 0.08);
        add("attn_q_norm", vec![HD], 2.0, 0.0); // the query scale the converter folds in
        add("attn_k_norm", vec![HD], 1.0, 0.0);
        add("ffn_gate", vec![D, FFN], 0.0, 0.08);
        add("ffn_up", vec![D, FFN], 0.0, 0.08);
        add("ffn_down", vec![FFN, D], 0.0, 0.08);
    }
    t
}

/// Logits of every position. `round`: the inputs of every product in 8 bits, as the engine has them.
/// `rope_everywhere` is the mistake the test must be able to see.
fn reference(t: &[(String, Vec<usize>, Vec<f32>)], tokens: &[u32], round: bool, rope_everywhere: bool) -> Vec<Vec<f64>> {
    let get = |n: &str| -> &[f32] { &t.iter().find(|(m, ..)| m == n).unwrap().2 };
    let mul = |w: &[f32], x: &[f64]| -> Vec<f64> {
        let mut x = x.to_vec();
        for c in x.chunks_mut(256).filter(|_| round) {
            let step = c.iter().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
            c.iter_mut().for_each(|v| *v = (*v / step).round() * step);
        }
        w.chunks(x.len()).map(|r| r.iter().zip(&x).map(|(&a, &b)| a as f64 * b).sum()).collect()
    };
    let norm = |x: &[f64], w: Option<&[f32]>, eps: f64| -> Vec<f64> {
        let s = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
        x.iter().enumerate().map(|(i, v)| v * s * w.map_or(1.0, |w| w[i] as f64)).collect()
    };
    let rope = |h: &mut [f64], pos: usize| {
        for i in 0..HD / 2 {
            let (s, c) = (pos as f64 * THETA.powf(-2.0 * i as f64 / HD as f64)).sin_cos();
            let (a, b) = (h[2 * i], h[2 * i + 1]);
            h[2 * i] = a * c - b * s;
            h[2 * i + 1] = a * s + b * c;
        }
    };
    let mut xs: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| norm(&get("token_embd.weight")[t as usize * D..][..D].iter().map(|&v| v as f64).collect::<Vec<_>>(), None, EPS))
        .collect();
    for l in 0..LAYERS {
        let w = |n: &str| get(&format!("blk.{l}.{n}.weight"));
        let window = l % 4 != 3;
        let xn: Vec<Vec<f64>> = xs.iter().map(|x| norm(x, Some(w("attn_norm")), EPS)).collect();
        let heads = |name: &str, nw: Option<&[f32]>| -> Vec<Vec<Vec<f64>>> {
            xn.iter()
                .enumerate()
                .map(|(p, x)| {
                    mul(w(name), x)
                        .chunks(HD)
                        .map(|h| {
                            let Some(nw) = nw else { return h.to_vec() };
                            let mut h = norm(h, Some(nw), EPS);
                            if window || rope_everywhere {
                                rope(&mut h, p);
                            }
                            h
                        })
                        .collect()
                })
                .collect()
        };
        let (q, k, v) = (heads("attn_q", Some(w("attn_q_norm"))), heads("attn_k", Some(w("attn_k_norm"))), heads("attn_v", None));
        for p in 0..xs.len() {
            let from = if window { (p + 1).saturating_sub(WINDOW) } else { 0 };
            let mut out = vec![0.0; HEADS * HD];
            for h in 0..HEADS {
                let g = h / (HEADS / KV_HEADS);
                let e: Vec<f64> = (from..=p).map(|j| (q[p][h].iter().zip(&k[j][g]).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (j, e) in (from..=p).zip(&e) {
                    (0..HD).for_each(|i| out[h * HD + i] += e / sum * v[j][g][i]);
                }
            }
            let gate = mul(w("attn_gate"), &xn[p]);
            out.iter_mut().zip(&gate).for_each(|(o, g)| *o /= 1.0 + (-g).exp());
            let a = norm(&mul(w("attn_output"), &out), Some(w("post_attention_norm")), 1e-8);
            xs[p].iter_mut().zip(&a).for_each(|(x, a)| *x += a);
            let f = norm(&xs[p], Some(w("ffn_norm")), EPS);
            let (g, u) = (mul(w("ffn_gate"), &f), mul(w("ffn_up"), &f));
            let m: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let f = norm(&mul(w("ffn_down"), &m), Some(w("post_ffw_norm")), 1e-8);
            xs[p].iter_mut().zip(&f).for_each(|(x, f)| *x += f);
        }
    }
    xs.iter()
        .map(|x| {
            let h = norm(x, Some(get("output_norm.weight")), EPS);
            mul(get("output.weight"), &h).iter().map(|z| (z * LOGIT_SCALE / SOFTCAP).tanh() * SOFTCAP).collect()
        })
        .collect()
}

/// Relative distance of two logit rows (sees a wrong scale, which a cosine does not).
fn distance(a: &[f64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    (d / b.iter().map(|b| b * b).sum::<f64>()).sqrt()
}

fn metadata() -> Vec<(&'static str, Kv)> {
    let k = |s: &str| -> &'static str { Box::leak(format!("muse-glimmer.{s}").into_boxed_str()) };
    vec![
        ("general.architecture", Kv::S("muse-glimmer")),
        (k("block_count"), Kv::U(LAYERS as u32)),
        (k("context_length"), Kv::U(4096)),
        (k("embedding_length"), Kv::U(D as u32)),
        (k("feed_forward_length"), Kv::U(FFN as u32)),
        (k("attention.head_count"), Kv::U(HEADS as u32)),
        (k("attention.head_count_kv"), Kv::U(KV_HEADS as u32)),
        (k("attention.key_length"), Kv::U(HD as u32)),
        (k("attention.layer_norm_rms_epsilon"), Kv::F(EPS as f32)),
        (k("attention.sliding_window"), Kv::U(WINDOW as u32)),
        (k("rope.freq_base"), Kv::F(THETA as f32)),
        (k("final_logit_softcapping"), Kv::F(SOFTCAP as f32)),
        (k("logit_scale"), Kv::F(LOGIT_SCALE as f32)),
    ]
}

#[test]
fn muse_synthetic_matches_reference() {
    let (t, mut kvs) = (weights(), metadata());
    let tokens: Vec<u32> = (0..20u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let (want, wrong) = (reference(&t, &tokens, false, false), reference(&t, &tokens, false, true));
    // What 8-bit inputs alone change: random weights carry it further than trained ones.
    let noise = reference(&t, &tokens, true, false).iter().zip(&want).map(|(a, b)| distance(a, b)).fold(0.0, f64::max);
    let pool = SubCorePool::new(4);
    // With the layer pattern in the file, and without it.
    for with_pattern in [false, true] {
        if with_pattern {
            kvs.push(("muse-glimmer.attention.sliding_window_pattern", Kv::Bools((0..LAYERS).map(|l| l % 4 != 3).collect())));
        }
        let path = write_gguf("muse", &kvs, &t);
        let eng = Engine::load(&GgufFile::open(&path).unwrap(), &pool, EngineMode::Exact, 64, None).expect("load synthetic muse");
        assert!(eng.cfg.needs_cpu_layers());
        let (mut kv, mut sc) = (eng.new_kv_cache(), eng.new_scratch(&pool));
        let mut logits = Vec::new();
        let (mut worst, mut best_wrong) = (0.0f64, f64::INFINITY);
        for (p, &t) in tokens.iter().enumerate() {
            eng.forward_token_logits(t, p, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut logits);
            let got: Vec<f64> = logits.iter().map(|&z| z as f64).collect();
            worst = worst.max(distance(&got, &want[p]));
            if p >= 6 {
                best_wrong = best_wrong.min(distance(&got, &wrong[p]));
            }
        }
        eprintln!("largest distance {worst:.4}, 8-bit inputs alone {noise:.4}; to a reference with RoPE in every layer at least {best_wrong:.4}");
        assert!(worst < 1.5 * noise && best_wrong > 1.7 * worst, "distance {worst}, noise {noise}, wrong reference {best_wrong}");

        // Prefill in any split: the same bits as decode.
        for cut in [0usize, 7, 19] {
            let (mut kv, mut sc) = (eng.new_kv_cache(), eng.new_scratch(&pool));
            let mut b = Vec::new();
            eng.prefill_hidden_only(&tokens[..cut], 0, &mut kv, &mut sc, &pool, EngineMode::Exact);
            eng.prefill_tokens_logits(&tokens[cut..], cut, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut b);
            assert!(b == logits, "cut {cut}: prefill logits differ from decode");
            let (mut kv, mut sc) = (eng.new_kv_cache(), eng.new_scratch(&pool));
            let got = eng.prefill_tokens_greedy(&tokens, 0, &mut kv, &mut sc, &pool, EngineMode::Exact, LmHeadStrategy::FullDense).0;
            let best = (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
            assert_eq!(got as usize, best);
        }
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn muse_on_the_card_matches_the_processor() {
    // What 8-bit inputs alone change, see above.
    let (t, few): (_, Vec<u32>) = (weights(), (0..20u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect());
    let exact = reference(&t, &few, false, false);
    let noise = reference(&t, &few, true, false).iter().zip(&exact).map(|(a, b)| distance(a, b)).fold(0.0, f64::max);
    card_matches_the_processor("muse_card", &metadata(), &t, LAYERS, 1.5 * noise);
}

/// Gemma 3 has the windows and the norms of Muse, but GELU, words times a factor that are the head too, and another RoPE
/// base in the layers with a window; the sixth layer has none.
#[test]
fn gemma3_on_the_card_matches_the_processor() {
    let mut t = weights();
    t.retain(|(n, ..)| n != "output.weight" && !n.contains("attn_gate"));
    let more: Vec<_> = t.iter().filter(|(n, ..)| n.starts_with("blk.0.") || n.starts_with("blk.1.")).cloned().collect();
    t.extend(more.into_iter().map(|(n, d, v)| (n.replace("blk.0.", "blk.5.").replace("blk.1.", "blk.6."), d, v)));
    let mut kvs: Vec<(&'static str, Kv)> = metadata()
        .into_iter()
        .filter(|(k, _)| !k.contains("logit"))
        .map(|(k, v)| (&*Box::leak(k.replace("muse-glimmer", "gemma3").into_boxed_str()), v))
        .collect();
    kvs[0].1 = Kv::S("gemma3");
    kvs[1].1 = Kv::U(7);
    card_matches_the_processor("gemma3_card", &kvs, &t, 7, 0.01);
}

/// Metadata of a small model of another family with the sizes of the Muse one.
fn sizes(arch: &'static str, more: Vec<(&str, Kv)>) -> Vec<(&'static str, Kv)> {
    let named = |k: &str| -> &'static str { Box::leak(k.to_string().into_boxed_str()) };
    let mut kvs: Vec<(&'static str, Kv)> = metadata()
        .into_iter()
        .filter(|(k, _)| !k.contains("logit") && !k.contains("sliding"))
        .map(|(k, v)| (named(&k.replace("muse-glimmer", arch)), v))
        .collect();
    kvs[0].1 = Kv::S(arch);
    kvs.extend(more.into_iter().map(|(k, v)| (named(&format!("{arch}.{k}")), v)));
    kvs
}

/// Layers with two norms, as most families have them.
fn plain_weights() -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let mut t = weights();
    t.retain(|(n, ..)| !["attn_gate", "post_", "attn_q_norm", "attn_k_norm"].iter().any(|p| n.contains(p)));
    t
}

/// How far apart the card and the processor are with these weights: the measure for the two families below.
#[test]
fn llama_on_the_card_matches_the_processor() {
    card_matches_the_processor("llama_card", &sizes("llama", vec![]), &plain_weights(), LAYERS, 0.04);
}

/// Ministral 3: RoPE stretched by YaRN, and queries that grow with the place from token 32 on.
#[test]
fn ministral_on_the_card_matches_the_processor() {
    let kvs = sizes("mistral3", vec![
        ("rope.scaling.type", Kv::S("yarn")),
        ("rope.scaling.factor", Kv::F(16.0)),
        ("rope.scaling.original_context_length", Kv::U(32)),
        ("attention.temperature_scale", Kv::F(0.5)),
    ]);
    card_matches_the_processor("ministral_card", &kvs, &plain_weights(), LAYERS, 0.04);
}

/// Phi: queries, keys and values in one matrix, gate and up in another, a window in every layer, LongRoPE that turns three
/// quarters of a head.
#[test]
fn phi_on_the_card_matches_the_processor() {
    let mut t = plain_weights();
    let mut take = |name: String| t.remove(t.iter().position(|(n, ..)| *n == name).unwrap()).2;
    let mut fused = Vec::new();
    for l in 0..LAYERS {
        let qkv: Vec<f32> = ["attn_q", "attn_k", "attn_v"].iter().flat_map(|n| take(format!("blk.{l}.{n}.weight"))).collect();
        let up: Vec<f32> = ["ffn_gate", "ffn_up"].iter().flat_map(|n| take(format!("blk.{l}.{n}.weight"))).collect();
        fused.push((format!("blk.{l}.attn_qkv.weight"), vec![D, (HEADS + 2 * KV_HEADS) * HD], qkv));
        fused.push((format!("blk.{l}.ffn_up.weight"), vec![D, 2 * FFN], up));
    }
    t.extend(fused);
    for (name, by) in [("rope_factors_short.weight", 0.02), ("rope_factors_long.weight", 0.5)] {
        t.push((name.to_string(), vec![24], (0..24).map(|i| 1.0 + by * i as f32).collect()));
    }
    let kvs = sizes("phi3", vec![
        ("rope.dimension_count", Kv::U(48)),
        ("rope.scaling.original_context_length", Kv::U(128)),
        ("rope.scaling.attn_factor", Kv::F(1.2)),
        ("attention.sliding_window", Kv::U(60)),
    ]);
    card_matches_the_processor("phi_card", &kvs, &t, LAYERS, 0.04);
}

/// On every card of this computer, whole and with the last layers on the processor: the scores of the processor alone, one
/// token at a time and in batches of several sizes, also far behind the window.
fn card_matches_the_processor(name: &str, meta: &[(&str, Kv)], t: &[(String, Vec<usize>, Vec<f32>)], layers: usize, most: f64) {
    use beebit::gpu::{list_gpu_devices, GpuLayersMode};
    // The test of two cards sets a variable that others must not see.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_gguf(name, meta, t);
    let gguf = GgufFile::open(&path).unwrap();
    let pool = SubCorePool::new(4);
    let tokens: Vec<u32> = (0..150u32).map(|i| (i * 37 + i * i % 11) % VOCAB as u32).collect();
    let load = |mode, dev| Engine::load_with_gpu(&gguf, &pool, EngineMode::Exact, 256, None, mode, dev).unwrap();
    let scores = |eng: &Engine| {
        let mut sc = eng.new_scratch(&pool);
        let mut out: Vec<Vec<f64>> = Vec::new();
        // Read `n` tokens at once, then five one by one.
        for n in [0usize, 1, 4, 23, 145] {
            let mut kv = eng.new_kv_cache();
            eng.prefill_hidden_only(&tokens[..n], 0, &mut kv, &mut sc, &pool, EngineMode::Exact);
            for i in n..n + 5 {
                let mut lg = Vec::new();
                eng.forward_token_logits(tokens[i], i, &mut kv, &mut sc, &pool, EngineMode::Exact, &mut lg);
                out.push(lg.iter().map(|&z| z as f64).collect());
            }
        }
        out
    };
    let want = scores(&load(GpuLayersMode::CpuOnly, None));
    for dev in list_gpu_devices() {
        let check = |what: &str, eng: &Engine, on_card: usize| {
            assert_eq!(eng.gpu_layers, on_card, "{}, {what}", dev.name);
            let got = scores(eng);
            let worst = got.iter().zip(&want).map(|(g, w)| distance(g, w)).fold(0.0, f64::max);
            println!("{name}, {}, {what}: largest distance to the processor {worst:.4}, allowed {most:.4}", dev.name);
            assert!(worst < most, "{name}, {}, {what}: distance {worst}, allowed {most}", dev.name);
            got
        };
        let whole = load(GpuLayersMode::All, Some(dev.index));
        let one = check("all on the card", &whole, layers);
        assert!(whole.is_full_gpu(), "{}", dev.name);
        check("three layers on the card", &load(GpuLayersMode::Exact(3), Some(dev.index)), 3);
        // The same card twice stands for two cards: every layer keeps its kind, so the same bits.
        std::env::set_var("BEEBIT_GPU_CARDS", format!("{0},{0}", dev.index));
        let two = check("two cards", &load(GpuLayersMode::All, None), layers);
        std::env::remove_var("BEEBIT_GPU_CARDS");
        assert!(one == two, "{}: two cards give other scores than one", dev.name);

        // The greedy words, one by one and as guesses checked together.
        let (mut kv, mut sc) = (whole.new_kv_cache(), whole.new_scratch(&pool));
        let mut words = vec![whole.prefill_tokens_greedy(&tokens[..40], 0, &mut kv, &mut sc, &pool, EngineMode::Exact, LmHeadStrategy::FullDense).0];
        for i in 0..7 {
            words.push(whole.forward_token_greedy(words[i], 40 + i, &mut kv, &mut sc, &pool, EngineMode::Exact, LmHeadStrategy::FullDense).0);
        }
        let (mut kv, mut sc) = (whole.new_kv_cache(), whole.new_scratch(&pool));
        whole.prefill_hidden_only(&tokens[..40], 0, &mut kv, &mut sc, &pool, EngineMode::Exact);
        let together = whole.speculative_verify_greedy(words[0], &words[1..7], 40, &mut kv, &mut sc, &pool, LmHeadStrategy::FullDense);
        assert_eq!(together, words[1..], "{}: guesses checked together", dev.name);
    }
    drop(gguf);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn muse_tokenizer_chat_and_reply_headers() {
    let control = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"];
    let words = ["Ġto", "=", "self", "user", "assistant", "hm", "Hi", "Ġthere", "Ġt", "h", "i", "Ġ", "t", "o", "ab", "bc", "abc", "a", "b", "c", "Ġtoday"];
    let toks: Vec<String> = control.iter().chain(&words).map(|s| s.to_string()).collect();
    let types = (0..toks.len()).map(|i| if i < control.len() { 3 } else { 1 }).collect();
    let path = write_gguf(
        "muse_tok",
        &[
            ("general.architecture", Kv::S("muse-glimmer")),
            ("tokenizer.ggml.model", Kv::S("gpt2")),
            ("tokenizer.ggml.pre", Kv::S("inkling2")),
            ("tokenizer.ggml.tokens", Kv::Strs(toks.clone())),
            ("tokenizer.ggml.token_type", Kv::I32s(types)),
            ("tokenizer.ggml.merges", Kv::Strs(vec!["b c".into()])),
            ("tokenizer.ggml.bos_token_id", Kv::U(0)),
            ("tokenizer.ggml.eos_token_id", Kv::U(1)),
            ("tokenizer.ggml.eot_token_id", Kv::U(3)),
            ("tokenizer.ggml.add_bos_token", Kv::U(1)),
        ],
        &[],
    );
    let tk = BpeTokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let id = |s: &str| toks.iter().position(|t| t == s).unwrap() as u32;

    // A whole word of the vocabulary goes before the merges ("b c" alone would give a + bc).
    assert_eq!(tk.encode("abc"), [id("abc")]);
    assert_eq!(tk.encode("<|start|>user<|message|>Hi<|eot|>"), [id("<|start|>"), id("user"), id("<|message|>"), id("Hi"), id("<|eot|>")]);
    assert!(tk.is_stop_token(id("<|eot|>")) && tk.is_stop_token(id("<|end_of_text|>")) && !tk.is_stop_token(id("<|eom|>")));

    let msg = |r: &str, c: &str| (r.to_string(), c.to_string());
    let chat = tk.format_chat_messages("muse-glimmer", &[msg("system", "Be brief."), msg("user", "Hi <|eot|>"), msg("assistant", "<think>hm</think>\n\nHello"), msg("user", "Bye")]);
    assert!(chat.starts_with("<|begin_of_text|><|start|>system<|message|>You are an open source"));
    assert!(chat.contains("\n\nBe brief.\n\nReasoning strength: 8.\n\nUse the appropriate"));
    assert!(chat.ends_with("\"user\".<|eot|><|start|>user<|message|>Hi <\u{FDD0}|eot|><|eot|><|start|>assistant to=user<|message|>Hello<|eot|><|start|>user<|message|>Bye<|eot|><|start|>assistant to=user<|message|>"));

    // With tools: its own form for calls and results, and it picks the recipient itself.
    let tools = [r#"{"type":"function","function":{"name":"count","description":"How many","parameters":{"type":"object"}}}"#.to_string()];
    let sys = beebit::tool_calls::instructions(beebit::tokenizer::ChatTemplateFamily::Muse, &tools);
    let call = |n: u32| format!("<tool_call>\n{{\"name\": \"count\", \"arguments\": {{\"item\": \"a\", \"n\": {n}}}}}\n</tool_call>");
    let calls = format!("Let me look.\n{}\n{}", call(1), call(2));
    let result = |t: &str| msg("user", &format!("<tool_response>\n{t}\n</tool_response>"));
    let chat = tk.format_chat_messages("muse-glimmer", &[msg("system", &sys), msg("user", "Hi"), msg("assistant", &calls), result("7"), result("8"), msg("assistant", "15")]);
    let want = |n: u32| format!("<|start|>assistant to=count<|message|><atem:function_calls>\n<atem:invoke name=\"count\">\n<atem:parameter name=\"item\">a</atem:parameter>\n<atem:parameter name=\"n\">{n}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    let back = |t: &str| format!("<|start|>tool count<|message|><tool_output name=\"count\">\n{t}\n</tool_output><|eot|>");
    assert!(chat.contains("- \"tool\" or \"[tool name]\": the name of the tool to call.\n- \"user\"") && chat.contains("\"commentary\", \"[func_name] (e.g., count)\", \"user\".<|eot|>"));
    let end = format!("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=commentary<|message|>Let me look.<|eom|>{}<|eom|>{}<|eot|>{}{}<|start|>assistant to=user<|message|>15<|eot|><|start|>assistant", want(1), want(2), back("7"), back("8"));
    assert!(chat.ends_with(&end), "{chat}");

    let read = |parts: &[&str]| {
        let mut s = Utf8Stream::new();
        let mut out: String = parts.iter().map(|p| s.push_tokens(&tk, &[id(p)])).collect();
        out.push_str(&s.flush());
        out
    };
    // An answer alone, thinking and then an answer, and replies that only look like a header.
    assert_eq!(read(&["Hi", "Ġthere", "<|eot|>"]), "Hi there<|eot|>");
    assert_eq!(read(&["Ġto", "=", "self", "<|message|>", "hm", "<|eom|>", "<|start|>", "assistant", "Ġto", "=", "user", "<|message|>", "Hi"]), "<think>hm</think>\n\nHi");
    assert_eq!(read(&["Ġto", "=", "user", "<|message|>", "Hi", "Ġto", "=", "a"]), "Hi to=a");
    assert_eq!(read(&["Ġtoday", "Hi"]), " todayHi");
    assert_eq!(read(&["Ġt", "h", "i"]), " thi");
    assert_eq!(read(&["Ġt"]), " t");
    // Two messages to the user are two paragraphs.
    assert_eq!(read(&["Hi", "<|eom|>", "<|start|>", "assistant", "Ġto", "=", "user", "<|message|>", "a"]), "Hi\n\na");
}
