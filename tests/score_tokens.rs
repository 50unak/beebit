//! Scores given token ids with a real model, one by one, to compare with another engine:
//! `BEEBIT_SCORE_MODEL=<gguf> BEEBIT_SCORE_IDS=<file> cargo test --release --test score_tokens -- --ignored --nocapture`
//! Each line of the file is `<n>: <ids>`; for every id after the first `n` the log-probability and
//! the token the model prefers are printed as `S <line> <index> <id> <logprob> <best id> <best logprob>`.

use beebit::engine::{Engine, EngineMode};
use beebit::gguf::GgufFile;
use beebit::threadpool::SubCorePool;

#[test]
#[ignore]
fn score_tokens() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let text = std::fs::read_to_string(var("BEEBIT_SCORE_IDS")).unwrap();
    let gguf = GgufFile::open(var("BEEBIT_SCORE_MODEL")).unwrap();
    let threads = std::env::var("BEEBIT_REGRESS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let pool = SubCorePool::new(threads);
    let eng = Engine::load(&gguf, &pool, EngineMode::Turbo, 2048, None).unwrap();
    let mut sc = eng.new_scratch(&pool);
    let mut logits = Vec::new();
    for (line, row) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let (n, ids) = row.split_once(':').unwrap();
        let n: usize = n.trim().parse().unwrap();
        let ids: Vec<u32> = ids.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let mut kv = eng.new_kv_cache();
        for pos in 0..ids.len() - 1 {
            eng.forward_token_logits(ids[pos], pos, &mut kv, &mut sc, &pool, EngineMode::Turbo, &mut logits);
            if pos + 1 < n {
                continue;
            }
            let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
            let max = logits[best] as f64;
            let sum = logits.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
            let lp = |t: usize| logits[t] as f64 - max - sum;
            println!("S {line} {} {} {:.5} {best} {:.5}", pos + 1, ids[pos + 1], lp(ids[pos + 1] as usize), lp(best));
        }
    }
}

/// How reading on the card in one go changes what the model says next, against reading one token at a time in floats:
/// `BEEBIT_SCORE_MODEL=<gguf> BEEBIT_SCORE_TEXT=<file> cargo test --release --test score_tokens gpu_reading -- --ignored --nocapture`
/// 240 tokens are read, the next 16 are scored one by one; perplexity, KL divergence and how often the best word is the same.
#[test]
#[ignore]
fn gpu_reading() {
    use beebit::gpu::GpuLayersMode;
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let gguf = GgufFile::open(var("BEEBIT_SCORE_MODEL")).unwrap();
    let tok = beebit::tokenizer::BpeTokenizer::from_gguf(&gguf).unwrap();
    let ids = tok.encode(&std::fs::read_to_string(var("BEEBIT_SCORE_TEXT")).unwrap());
    let pool = SubCorePool::new(4);
    let mut want: Vec<Vec<f64>> = Vec::new();
    for (name, floats, one_by_one, gpu) in [
        ("card, one by one", true, true, GpuLayersMode::All),
        ("card, floats", true, false, GpuLayersMode::All),
        ("card, whole numbers", false, false, GpuLayersMode::All),
        ("processor", false, false, GpuLayersMode::CpuOnly),
    ] {
        // SAFETY: no other thread of this test reads the environment now.
        unsafe {
            if floats {
                std::env::set_var("BEEBIT_GPU_FLOAT", "1")
            } else {
                std::env::remove_var("BEEBIT_GPU_FLOAT")
            }
        }
        let eng = Engine::load_with_gpu(&gguf, &pool, EngineMode::Turbo, 512, None, gpu, None).unwrap();
        let mut sc = eng.new_scratch(&pool);
        let (mut logits, mut nll, mut kl, mut same, mut n) = (Vec::new(), 0f64, 0f64, 0usize, 0usize);
        for part in ids.chunks_exact(257).take(12) {
            let mut kv = eng.new_kv_cache();
            if one_by_one {
                (0..240).for_each(|i| eng.forward_hidden(part[i], i, &mut kv, &mut sc, &pool, EngineMode::Turbo));
            } else {
                eng.prefill_hidden_only(&part[..240], 0, &mut kv, &mut sc, &pool, EngineMode::Turbo);
            }
            for pos in 240..256 {
                eng.forward_token_logits(part[pos], pos, &mut kv, &mut sc, &pool, EngineMode::Turbo, &mut logits);
                let max = logits.iter().fold(f64::MIN, |m, &v| m.max(v as f64));
                let sum = logits.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
                let lp: Vec<f64> = logits.iter().map(|&v| v as f64 - max - sum).collect();
                nll -= lp[part[pos + 1] as usize];
                if one_by_one {
                    want.push(lp);
                } else {
                    let best = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
                    kl += want[n].iter().zip(&lp).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
                    same += usize::from(best(&want[n]) == best(&lp));
                }
                n += 1;
            }
        }
        let (nf, same) = (n as f64, if one_by_one { n } else { same });
        println!("Q {name}: PPL {:.4}, KL {:.6}, same best word {same} of {n}", (nll / nf).exp(), kl / nf);
    }
}

/// What a step over several tokens costs, in one-token steps, and whether it finds the same words:
/// `BEEBIT_SCORE_MODEL=<gguf> BEEBIT_SCORE_TEXT=<file> cargo test --release --test score_tokens guess_steps -- --ignored --nocapture`
/// Every guess is right, so this is the most that guessing can bring. `BEEBIT_SCORE_READ` is the number of tokens before.
#[test]
#[ignore]
fn guess_steps() {
    use beebit::gpu::GpuLayersMode;
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let gguf = GgufFile::open(var("BEEBIT_SCORE_MODEL")).unwrap();
    let tok = beebit::tokenizer::BpeTokenizer::from_gguf(&gguf).unwrap();
    let read = std::env::var("BEEBIT_SCORE_READ").ok().and_then(|v| v.parse().ok()).unwrap_or(200usize);
    let ids: Vec<u32> = tok.encode(&std::fs::read_to_string(var("BEEBIT_SCORE_TEXT")).unwrap()).into_iter().cycle().take(read).collect();
    let pool = SubCorePool::new(4);
    let eng = Engine::load_with_gpu(&gguf, &pool, EngineMode::Turbo, read + 160, None, GpuLayersMode::All, None).unwrap();
    let (mut sc, mut kv) = (eng.new_scratch(&pool), eng.new_kv_cache());
    let head = beebit::fast_head::LmHeadStrategy::CertifiedExact;
    eng.prefill_hidden_only(&ids[..read - 1], 0, &mut kv, &mut sc, &pool, EngineMode::Turbo);
    let mut words = vec![ids[read - 1]];
    let mut one = 0.0;
    for n in [1usize, 2, 3, 4, 6, 8] {
        let (mut wrong, mut secs) = (0, Vec::new());
        for at in (0..=words.len().max(145) - 1 - n).step_by(n) {
            let t0 = std::time::Instant::now();
            let got = if n == 1 {
                vec![eng.forward_token_greedy(words[at], read - 1 + at, &mut kv, &mut sc, &pool, EngineMode::Turbo, head).0]
            } else {
                eng.speculative_verify_greedy(words[at], &words[at + 1..at + n], read - 1 + at, &mut kv, &mut sc, &pool, head)
            };
            secs.push(t0.elapsed().as_secs_f64() * 1e3);
            if n == 1 {
                words.push(got[0]);
            } else {
                wrong += usize::from(got != words[at + 1..at + n + 1]);
            }
        }
        secs.sort_by(f64::total_cmp);
        let ms = secs[secs.len() / 2];
        if n == 1 {
            one = ms;
        }
        println!("G {n} tokens: {ms:.2} ms, {:.2} steps of one, {:.1} tok/s, other words in {wrong} of {} steps", ms / one, n as f64 * 1e3 / ms, secs.len());
    }
}
