//! Attention kernels and the KV cache formats (`f16`, `q8`).

use super::*;

/// Dot product of `f32` query head (`len = 128`) against `f16` KV cache key head (`u16[128]`).
#[inline]
pub fn dot_f32_f16(q: &[f32], k_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let n = q.len();
        if has_avx2_fma_f16c() && n % 16 == 0 {
            return unsafe { dot_f32_f16_avx2(q, k_f16) };
        }
    }
    q.iter()
        .zip(k_f16.iter())
        .map(|(&qv, &kh)| qv * f16_to_f32(kh))
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    let n = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let pq = q.as_ptr();
    let pk = k_f16.as_ptr();
    for i in (0..n).step_by(16) {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(pk.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(pk.add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i)), k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(i + 8)), k1, acc1);
    }
    hsum_ps_avx2(_mm256_add_ps(acc0, acc1))
}

/// Accumulates `out_f32 += weight * v_f16` using F16C + AVX2 FMA (halves KV-cache RAM & bandwidth!).
#[inline]
pub fn axpy_f16_to_f32(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    let n = out.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma_f16c() && n % 16 == 0 {
            unsafe { axpy_f16_to_f32_avx2(weight, v_f16, out) };
            return;
        }
    }
    for i in 0..n {
        out[i] += weight * f16_to_f32(v_f16[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn axpy_f16_to_f32_avx2(weight: f32, v_f16: &[u16], out: &mut [f32]) {
    let n = out.len();
    let vw = _mm256_set1_ps(weight);
    let pv = v_f16.as_ptr();
    let po = out.as_mut_ptr();
    for i in (0..n).step_by(16) {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(pv.add(i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(pv.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(po.add(i))));
        _mm256_storeu_ps(po.add(i + 8), _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(po.add(i + 8))));
    }
}

/// Query sets per K/V pass in the prefill attention kernels (8 queries each).
pub const ATTN_MAX_SETS: usize = 4;

/// Keys per block: a block of K/V rows stays in L1/L2 while every query set uses it.
pub(super) const ATTN_KEY_BLOCK: usize = 64;

/// Causal attention for 1 to 32 query vectors that share ONE KV head (prefill and decode).
///
/// - `q8`: the queries, contiguous (`lens.len() * hd` floats).
/// - `lens[j]`: number of visible keys for query `j` (`>= 1`).
/// - `starts[j]`: first visible key of query `j` (sliding window; 0 = all), `< lens[j]`. Hidden
///   keys get probability exactly 0.
/// - Key/value `t` live at `k[off0 + t * stride ..][..hd]` / `v[...]` (f16).
/// - `scores`: reusable scratch (grown to 8 lanes x `max(lens)` per set of 8 queries).
/// - `out8`: receives the attention outputs (`lens.len() * hd` floats).
///
/// Each block of K/V rows stays in cache for all query sets, and the softmax runs vectorized
/// across 8 queries (two-pass: scores+max, then exp/sum, then P·V). Every query gets the same
/// operations in the same order whatever the other queries are, so decoding a token alone and
/// inside a batch give the same bits.
pub fn attn_multi8_f16(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[u16],
    v: &[u16],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    out8: &mut [f32],
) {
    let nq = lens.len();
    assert!(nq >= 1 && nq <= 8 * ATTN_MAX_SETS);
    let n_keys = *lens.iter().max().unwrap();
    assert!(n_keys >= 1 && lens.iter().all(|&l| l >= 1));
    assert!(q8.len() >= nq * hd && out8.len() >= nq * hd && hd % 8 == 0);
    assert!(off0 + (n_keys - 1) * stride + hd <= k.len().min(v.len()));
    let n_scores = nq.next_multiple_of(8) * n_keys;
    if scores.len() < n_scores {
        scores.resize(n_scores, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (k, v) = (k.as_ptr(), v.as_ptr());
        if has_avx512_vnni() {
            unsafe { attn_all(&F16Avx512 { k, v }, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
            return;
        }
        if has_avx2_fma_f16c() {
            unsafe { attn_all(&F16Avx2 { k, v }, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        let rows = F16Neon { k: k.as_ptr(), v: v.as_ptr() };
        unsafe { attn_all(&rows, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
        return;
    }
    attn_multi8_f16_scalar(q8, lens, starts, k, v, off0, stride, hd, scale, n_keys, scores, out8);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attn_multi8_f16_scalar(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[u16],
    v: &[u16],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    n_keys: usize,
    scores: &mut [f32],
    out8: &mut [f32],
) {
    let nq = lens.len();
    for j in 0..nq {
        let q = &q8[j * hd..(j + 1) * hd];
        let len = lens[j];
        let start = starts[j];
        let mut m = f32::NEG_INFINITY;
        for t in 0..n_keys {
            let s = if t < len && t >= start {
                let kt = &k[off0 + t * stride..off0 + t * stride + hd];
                q.iter().zip(kt).map(|(&a, &b)| a * f16_to_f32(b)).sum::<f32>() * scale
            } else {
                f32::NEG_INFINITY
            };
            scores[t * nq + j] = s;
            m = m.max(s);
        }
        let mut sum = 0.0f32;
        for t in 0..n_keys {
            let p = if t < len && t >= start { (scores[t * nq + j] - m).exp() } else { 0.0 };
            scores[t * nq + j] = p;
            sum += p;
        }
        let o = &mut out8[j * hd..(j + 1) * hd];
        o.fill(0.0);
        for t in 0..len {
            let p = scores[t * nq + j];
            let vt = &v[off0 + t * stride..off0 + t * stride + hd];
            for (oi, &vh) in o.iter_mut().zip(vt) {
                *oi += p * f16_to_f32(vh);
            }
        }
        let inv = 1.0 / sum;
        for oi in o.iter_mut() {
            *oi *= inv;
        }
    }
}

/// Rows `t0..t1` of a K/V stream: row `t` begins at `off0 + t * stride` and has `hd` values.
#[derive(Clone, Copy)]
struct Rows {
    off0: usize,
    stride: usize,
    hd: usize,
    t0: usize,
    t1: usize,
}

/// What the 8 lanes of a set see: keys `starts[j]..lens[j]`. Unused lanes see none.
struct Seen {
    scale: f32,
    lens: [i32; 8],
    starts: [i32; 8],
}

/// The attention kernels for one K/V format and instruction set. A set has 8 query lanes, `w` of them used. A dot product
/// is always 8 running sums over the columns, added up in the same order, and an output value one running sum over the
/// keys. So a query gets the same bits whatever `w`, the number of sets and the instruction set are.
trait AttnRows {
    /// `ss[t][j] = scale * <q_j, k_t>`, `-inf` where a query does not see the key; `vmax` is raised to the largest.
    unsafe fn score(&self, w: usize, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8]);
    /// `ss = exp(ss - vmax)`, exactly 0 for unseen keys. Returns one divided by the sum of each lane.
    unsafe fn softmax(&self, ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8];
    /// Adds `ss[t][j] * v_t` to the outputs of one set.
    unsafe fn add_values(&self, w: usize, r: Rows, ss: *const f32, os: *mut f32);
}

#[allow(clippy::too_many_arguments)]
unsafe fn attn_all(
    kv: &impl AttnRows,
    q: &[f32],
    lens: &[usize],
    starts: &[usize],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    n_keys: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let nq = lens.len();
    let ns = nq.div_ceil(8);
    let (qp, sp, op) = (q.as_ptr(), scores.as_mut_ptr(), out.as_mut_ptr());
    let lanes = |v: &[usize], si: usize| {
        let mut a = [0i32; 8];
        for (x, &l) in a.iter_mut().zip(&v[si * 8..]) {
            *x = l as i32;
        }
        a
    };
    let width = |si: usize| (nq - si * 8).min(8);
    let block = |t0: usize| Rows { off0, stride, hd, t0, t1: (t0 + ATTN_KEY_BLOCK).min(n_keys) };

    // Pass 1: scores[t][j]. Set `si` keeps them at `sp + si * 8 * n_keys`.
    let mut vmax = [[f32::NEG_INFINITY; 8]; ATTN_MAX_SETS];
    for t0 in (0..n_keys).step_by(ATTN_KEY_BLOCK) {
        for si in 0..ns {
            let seen = Seen { scale, lens: lanes(lens, si), starts: lanes(starts, si) };
            kv.score(width(si), block(t0), qp.add(si * 8 * hd), sp.add(si * 8 * n_keys), &seen, &mut vmax[si]);
        }
    }

    // Pass 2: probabilities, not yet divided by their sum.
    let mut inv = [[0.0f32; 8]; ATTN_MAX_SETS];
    for si in 0..ns {
        inv[si] = kv.softmax(sp.add(si * 8 * n_keys), n_keys, &vmax[si]);
    }

    // Pass 3: out_j = (sum_t p[t][j] * v_t) / sum_j. Running sums park in `out` between key blocks.
    out[..nq * hd].fill(0.0);
    for t0 in (0..n_keys).step_by(ATTN_KEY_BLOCK) {
        for si in 0..ns {
            kv.add_values(width(si), block(t0), sp.add(si * 8 * n_keys), op.add(si * 8 * hd));
        }
    }
    for (j, o) in out[..nq * hd].chunks_exact_mut(hd).enumerate() {
        let iv = inv[j / 8][j % 8];
        o.iter_mut().for_each(|x| *x *= iv);
    }
}

/// The `W` sums of `$a` and zeros up to 8. Written out: copying them as a slice sends all of them through memory.
macro_rules! lanes8 {
    ($w:ident, $a:expr, $zero:expr) => {
        lanes8!(@ $w, $a, $zero, 0 1 2 3 4 5 6 7)
    };
    (@ $w:ident, $a:expr, $zero:expr, $($j:literal)*) => {
        [$(if $j < $w { $a[if $j < $w { $j } else { 0 }] } else { $zero }),*]
    };
}

/// Calls `$f::<W, U>` with the `U` listed for each number of queries `W` from 1 to 8.
macro_rules! by_width {
    ($w:expr, $f:ident, $args:tt, $u1:literal $u2:literal $u3:literal $u4:literal $u5:literal $u6:literal $u7:literal $u8:literal) => {
        match $w {
            1 => $f::<1, $u1> $args,
            2 => $f::<2, $u2> $args,
            3 => $f::<3, $u3> $args,
            4 => $f::<4, $u4> $args,
            5 => $f::<5, $u5> $args,
            6 => $f::<6, $u6> $args,
            7 => $f::<7, $u7> $args,
            _ => $f::<8, $u8> $args,
        }
    };
}

/// AVX2: `$kl` / `$vl` load 8 key / value floats at flat offset `$o` of `$kv`. A set may hold `W < 8` queries; `U` keys (or
/// output columns) are then worked on side by side so the FMA units stay busy.
#[cfg(target_arch = "x86_64")]
macro_rules! attn_avx2 {
    ($rows:ident, $m:ident, $feat:literal, $kv:ident, $o:ident, $kl:expr, $vl:expr) => {
        mod $m {
            use super::*;

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn score<const W: usize, const U: usize>(
                $kv: &$rows, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8],
            ) {
                let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
                let lens = _mm256_loadu_si256(seen.lens.as_ptr() as *const __m256i);
                let starts = _mm256_loadu_si256(seen.starts.as_ptr() as *const __m256i);
                let scale = _mm256_set1_ps(seen.scale);
                let mut most = _mm256_loadu_ps(vmax.as_ptr());
                let mut t = r.t0;
                while t + U <= r.t1 {
                    let mut acc = [[_mm256_setzero_ps(); W]; U];
                    let mut c = 0;
                    while c < r.hd {
                        for u in 0..U {
                            let $o = r.off0 + (t + u) * r.stride + c;
                            let keys = $kl;
                            for j in 0..W {
                                acc[u][j] = _mm256_fmadd_ps(_mm256_loadu_ps(qs.add(j * r.hd + c)), keys, acc[u][j]);
                            }
                        }
                        c += 8;
                    }
                    for u in 0..U {
                        let a = lanes8!(W, acc[u], _mm256_setzero_ps());
                        let s = _mm256_mul_ps(hsum8_ps(a), scale);
                        let tv = _mm256_set1_epi32((t + u) as i32);
                        let sees = _mm256_castsi256_ps(_mm256_andnot_si256(
                            _mm256_cmpgt_epi32(starts, tv),
                            _mm256_cmpgt_epi32(lens, tv),
                        ));
                        let s = _mm256_blendv_ps(neg_inf, s, sees);
                        most = _mm256_max_ps(most, s);
                        _mm256_storeu_ps(ss.add((t + u) * 8), s);
                    }
                    t += U;
                }
                _mm256_storeu_ps(vmax.as_mut_ptr(), most);
                if U > 1 && t < r.t1 {
                    score::<W, 1>($kv, Rows { t0: t, ..r }, qs, ss, seen, vmax);
                }
            }

            /// From column `c0` on.
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn pv<const W: usize, const U: usize>($kv: &$rows, r: Rows, ss: *const f32, os: *mut f32, c0: usize) {
                let mut c = c0;
                while c + 8 * U <= r.hd {
                    let mut acc = [[_mm256_setzero_ps(); W]; U];
                    for u in 0..U {
                        for j in 0..W {
                            acc[u][j] = _mm256_loadu_ps(os.add(j * r.hd + c + 8 * u));
                        }
                    }
                    for t in r.t0..r.t1 {
                        let mut vv = [_mm256_setzero_ps(); U];
                        for u in 0..U {
                            let $o = r.off0 + t * r.stride + c + 8 * u;
                            vv[u] = $vl;
                        }
                        let pt = ss.add(t * 8);
                        for j in 0..W {
                            let pj = _mm256_broadcast_ss(&*pt.add(j));
                            for u in 0..U {
                                acc[u][j] = _mm256_fmadd_ps(pj, vv[u], acc[u][j]);
                            }
                        }
                    }
                    for u in 0..U {
                        for j in 0..W {
                            _mm256_storeu_ps(os.add(j * r.hd + c + 8 * u), acc[u][j]);
                        }
                    }
                    c += 8 * U;
                }
                if U > 1 && c < r.hd {
                    pv::<W, 1>($kv, r, ss, os, c);
                }
            }
        }

        impl AttnRows for $rows {
            unsafe fn score(&self, w: usize, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8]) {
                use $m::score;
                by_width!(w, score, (self, r, qs, ss, seen, vmax), 8 4 3 2 2 2 1 1)
            }
            unsafe fn softmax(&self, ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
                softmax_avx2(ss, n_keys, vmax)
            }
            unsafe fn add_values(&self, w: usize, r: Rows, ss: *const f32, os: *mut f32) {
                use $m::pv;
                by_width!(w, pv, (self, r, ss, os, 0), 8 4 3 2 2 2 1 1)
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
    let vmax = _mm256_loadu_ps(vmax.as_ptr());
    let mut vsum = _mm256_setzero_ps();
    for t in 0..n_keys {
        let s = _mm256_loadu_ps(ss.add(t * 8));
        let keep = _mm256_cmp_ps(s, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_GT_OQ);
        let p = _mm256_and_ps(exp256_ps(_mm256_sub_ps(s, vmax)), keep);
        vsum = _mm256_add_ps(vsum, p);
        _mm256_storeu_ps(ss.add(t * 8), p);
    }
    let mut inv = [0.0f32; 8];
    _mm256_storeu_ps(inv.as_mut_ptr(), _mm256_div_ps(_mm256_set1_ps(1.0), vsum));
    inv
}

/// AVX-512: a register holds the sums of two keys (`$kl`: 8 floats at `$o` and 8 at `$o2`) or 16 output columns (`$vl`).
/// What is left over goes to the AVX2 kernels in `$rest`, so every value has the bits they give.
#[cfg(target_arch = "x86_64")]
macro_rules! attn_avx512 {
    ($rows:ident, $m:ident, $avx2:ident, $rest:ident, ($($d:ident),*), $kv:ident, $o:ident, $o2:ident, $kl:expr, $vl:expr) => {
        mod $m {
            use super::*;

            /// `U` pairs of keys side by side.
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
            pub(super) unsafe fn score<const W: usize, const U: usize>(
                $kv: &$rows, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8],
            ) {
                let twice = |v: &[i32; 8]| _mm512_broadcast_i64x4(_mm256_loadu_si256(v.as_ptr() as *const __m256i));
                let (lens, starts) = (twice(&seen.lens), twice(&seen.starts));
                let second = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
                let scale = _mm512_set1_ps(seen.scale);
                let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
                let mut most = neg_inf;
                let mut t = r.t0;
                while t + 2 * U <= r.t1 {
                    let mut acc = [[_mm512_setzero_ps(); W]; U];
                    let mut c = 0;
                    while c < r.hd {
                        let mut keys = [_mm512_setzero_ps(); U];
                        for u in 0..U {
                            let $o = r.off0 + (t + 2 * u) * r.stride + c;
                            let $o2 = $o + r.stride;
                            keys[u] = $kl;
                        }
                        for j in 0..W {
                            let q = _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_loadu_pd(qs.add(j * r.hd + c) as *const f64)));
                            for u in 0..U {
                                acc[u][j] = _mm512_fmadd_ps(q, keys[u], acc[u][j]);
                            }
                        }
                        c += 8;
                    }
                    for u in 0..U {
                        let a = lanes8!(W, acc[u], _mm512_setzero_ps());
                        let s = _mm512_mul_ps(hsum8x2_ps(a), scale);
                        let tv = _mm512_add_epi32(_mm512_set1_epi32((t + 2 * u) as i32), second);
                        let sees = _mm512_cmpgt_epi32_mask(lens, tv) & _mm512_cmple_epi32_mask(starts, tv);
                        let s = _mm512_mask_blend_ps(sees, neg_inf, s);
                        most = _mm512_max_ps(most, s);
                        _mm512_storeu_ps(ss.add((t + 2 * u) * 8), s);
                    }
                    t += 2 * U;
                }
                let halves = _mm256_max_ps(_mm512_castps512_ps256(most), upper_ps(most));
                _mm256_storeu_ps(vmax.as_mut_ptr(), _mm256_max_ps(_mm256_loadu_ps(vmax.as_ptr()), halves));
                if t < r.t1 {
                    let r = Rows { t0: t, ..r };
                    if U > 1 {
                        score::<W, 1>($kv, r, qs, ss, seen, vmax);
                    } else {
                        $rest::score::<W, 1>(&$avx2 { $($d: $kv.$d),* }, r, qs, ss, seen, vmax);
                    }
                }
            }

            /// `U` times 16 columns side by side, from column `c0` on.
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
            pub(super) unsafe fn pv<const W: usize, const U: usize>($kv: &$rows, r: Rows, ss: *const f32, os: *mut f32, c0: usize) {
                let mut c = c0;
                while c + 16 * U <= r.hd {
                    let mut acc = [[_mm512_setzero_ps(); W]; U];
                    for u in 0..U {
                        for j in 0..W {
                            acc[u][j] = _mm512_loadu_ps(os.add(j * r.hd + c + 16 * u));
                        }
                    }
                    for t in r.t0..r.t1 {
                        let mut vv = [_mm512_setzero_ps(); U];
                        for u in 0..U {
                            let $o = r.off0 + t * r.stride + c + 16 * u;
                            vv[u] = $vl;
                        }
                        let pt = ss.add(t * 8);
                        for j in 0..W {
                            let pj = _mm512_set1_ps(*pt.add(j));
                            for u in 0..U {
                                acc[u][j] = _mm512_fmadd_ps(pj, vv[u], acc[u][j]);
                            }
                        }
                    }
                    for u in 0..U {
                        for j in 0..W {
                            _mm512_storeu_ps(os.add(j * r.hd + c + 16 * u), acc[u][j]);
                        }
                    }
                    c += 16 * U;
                }
                if c < r.hd {
                    if U > 1 {
                        pv::<W, 1>($kv, r, ss, os, c);
                    } else {
                        $rest::pv::<W, 1>(&$avx2 { $($d: $kv.$d),* }, r, ss, os, c);
                    }
                }
            }
        }

        impl AttnRows for $rows {
            unsafe fn score(&self, w: usize, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8]) {
                use $m::score;
                by_width!(w, score, (self, r, qs, ss, seen, vmax), 8 4 4 4 3 3 2 2)
            }
            unsafe fn softmax(&self, ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
                softmax_avx512(ss, n_keys, vmax)
            }
            unsafe fn add_values(&self, w: usize, r: Rows, ss: *const f32, os: *mut f32) {
                use $m::pv;
                by_width!(w, pv, (self, r, ss, os, 0), 8 4 4 4 4 4 2 2)
            }
        }
    };
}

/// [`softmax_avx2`] with two keys per register; the sums are still added key by key.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")]
unsafe fn softmax_avx512(ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
    let vmax8 = _mm256_loadu_ps(vmax.as_ptr());
    let vmax = _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(vmax8)));
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut vsum = _mm256_setzero_ps();
    for t in (0..n_keys).step_by(2) {
        // The last key may be alone; the other half is then neither read nor written, and counts as 0.
        let there: __mmask16 = if t + 1 < n_keys { 0xFFFF } else { 0x00FF };
        let s = _mm512_mask_loadu_ps(neg_inf, there, ss.add(t * 8));
        let keep = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(s, neg_inf);
        let p = _mm512_maskz_mov_ps(keep, exp512_ps(_mm512_sub_ps(s, vmax)));
        vsum = _mm256_add_ps(_mm256_add_ps(vsum, _mm512_castps512_ps256(p)), upper_ps(p));
        _mm512_mask_storeu_ps(ss.add(t * 8), there, p);
    }
    let mut inv = [0.0f32; 8];
    _mm256_storeu_ps(inv.as_mut_ptr(), _mm256_div_ps(_mm256_set1_ps(1.0), vsum));
    inv
}

#[cfg(target_arch = "x86_64")]
struct F16Avx2 {
    k: *const u16,
    v: *const u16,
}

#[cfg(target_arch = "x86_64")]
struct F16Avx512 {
    k: *const u16,
    v: *const u16,
}

/// Int8 values and one scale per [`KV_Q8_GROUP`] of them.
#[cfg(target_arch = "x86_64")]
struct Q8Avx2 {
    k: *const i8,
    ks: *const f32,
    v: *const i8,
    vs: *const f32,
}

#[cfg(target_arch = "x86_64")]
struct Q8Avx512 {
    k: *const i8,
    ks: *const f32,
    v: *const i8,
    vs: *const f32,
}

#[cfg(target_arch = "x86_64")]
attn_avx2!(
    F16Avx2, f16_avx2, "avx2,fma,f16c", kv, o,
    _mm256_cvtph_ps(_mm_loadu_si128(kv.k.add(o) as *const __m128i)),
    _mm256_cvtph_ps(_mm_loadu_si128(kv.v.add(o) as *const __m128i))
);

#[cfg(target_arch = "x86_64")]
attn_avx2!(
    Q8Avx2, q8_avx2, "avx2,fma", kv, o,
    _mm256_mul_ps(load8_i8_ps(kv.k.add(o)), _mm256_broadcast_ss(&*kv.ks.add(o / KV_Q8_GROUP))),
    _mm256_mul_ps(load8_i8_ps(kv.v.add(o)), _mm256_broadcast_ss(&*kv.vs.add(o / KV_Q8_GROUP)))
);

#[cfg(target_arch = "x86_64")]
attn_avx512!(
    F16Avx512, f16_avx512, F16Avx2, f16_avx2, (k, v), kv, o, o2,
    _mm512_cvtph_ps(_mm256_loadu2_m128i(kv.k.add(o2) as *const __m128i, kv.k.add(o) as *const __m128i)),
    _mm512_cvtph_ps(_mm256_loadu_si256(kv.v.add(o) as *const __m256i))
);

#[cfg(target_arch = "x86_64")]
attn_avx512!(
    Q8Avx512, q8_avx512, Q8Avx2, q8_avx2, (k, ks, v, vs), kv, o, o2,
    {
        let two = _mm_unpacklo_epi64(_mm_loadl_epi64(kv.k.add(o) as *const __m128i), _mm_loadl_epi64(kv.k.add(o2) as *const __m128i));
        let (s, s2) = (_mm512_set1_ps(*kv.ks.add(o / KV_Q8_GROUP)), _mm512_set1_ps(*kv.ks.add(o2 / KV_Q8_GROUP)));
        _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(two)), _mm512_mask_blend_ps(0xFF00, s, s2))
    },
    _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kv.v.add(o) as *const __m128i))),
        _mm512_set1_ps(*kv.vs.add(o / KV_Q8_GROUP))
    )
);

/// NEON: 8 floats are two registers; `$kl` / `$vl` load them at flat offset `$o` of `$kv`. The same sums in the same order
/// as on x86, so the same bits.
#[cfg(target_arch = "aarch64")]
macro_rules! attn_neon {
    ($rows:ident, $m:ident, $kv:ident, $o:ident, $kl:expr, $vl:expr) => {
        mod $m {
            use super::*;

            pub(super) unsafe fn score<const W: usize, const U: usize>(
                $kv: &$rows, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8],
            ) {
                let neg_inf = vdupq_n_f32(f32::NEG_INFINITY);
                let lens = [vld1q_s32(seen.lens.as_ptr()), vld1q_s32(seen.lens.as_ptr().add(4))];
                let starts = [vld1q_s32(seen.starts.as_ptr()), vld1q_s32(seen.starts.as_ptr().add(4))];
                let mut most = [vld1q_f32(vmax.as_ptr()), vld1q_f32(vmax.as_ptr().add(4))];
                let mut t = r.t0;
                while t + U <= r.t1 {
                    let mut acc = [[[vdupq_n_f32(0.0); 2]; W]; U];
                    let mut c = 0;
                    while c < r.hd {
                        for u in 0..U {
                            let $o = r.off0 + (t + u) * r.stride + c;
                            let keys: [float32x4_t; 2] = $kl;
                            for j in 0..W {
                                let q = qs.add(j * r.hd + c);
                                acc[u][j][0] = vfmaq_f32(acc[u][j][0], vld1q_f32(q), keys[0]);
                                acc[u][j][1] = vfmaq_f32(acc[u][j][1], vld1q_f32(q.add(4)), keys[1]);
                            }
                        }
                        c += 8;
                    }
                    for u in 0..U {
                        let a = lanes8!(W, acc[u], [vdupq_n_f32(0.0); 2]);
                        let tv = vdupq_n_s32((t + u) as i32);
                        for h in 0..2 {
                            let s = vmulq_n_f32(hsum4x8_neon([a[4 * h], a[4 * h + 1], a[4 * h + 2], a[4 * h + 3]]), seen.scale);
                            let sees = vandq_u32(vcgtq_s32(lens[h], tv), vcleq_s32(starts[h], tv));
                            let s = vbslq_f32(sees, s, neg_inf);
                            most[h] = vmaxq_f32(most[h], s);
                            vst1q_f32(ss.add((t + u) * 8 + 4 * h), s);
                        }
                    }
                    t += U;
                }
                vst1q_f32(vmax.as_mut_ptr(), most[0]);
                vst1q_f32(vmax.as_mut_ptr().add(4), most[1]);
                if U > 1 && t < r.t1 {
                    score::<W, 1>($kv, Rows { t0: t, ..r }, qs, ss, seen, vmax);
                }
            }

            /// `U` times 8 columns side by side, from column `c0` on.
            pub(super) unsafe fn pv<const W: usize, const U: usize>($kv: &$rows, r: Rows, ss: *const f32, os: *mut f32, c0: usize) {
                let mut c = c0;
                while c + 8 * U <= r.hd {
                    let mut acc = [[[vdupq_n_f32(0.0); 2]; W]; U];
                    for u in 0..U {
                        for j in 0..W {
                            let o = os.add(j * r.hd + c + 8 * u);
                            acc[u][j] = [vld1q_f32(o), vld1q_f32(o.add(4))];
                        }
                    }
                    for t in r.t0..r.t1 {
                        let pt = ss.add(t * 8);
                        for u in 0..U {
                            let $o = r.off0 + t * r.stride + c + 8 * u;
                            let values: [float32x4_t; 2] = $vl;
                            for j in 0..W {
                                let pj = *pt.add(j);
                                acc[u][j][0] = vfmaq_n_f32(acc[u][j][0], values[0], pj);
                                acc[u][j][1] = vfmaq_n_f32(acc[u][j][1], values[1], pj);
                            }
                        }
                    }
                    for u in 0..U {
                        for j in 0..W {
                            let o = os.add(j * r.hd + c + 8 * u);
                            vst1q_f32(o, acc[u][j][0]);
                            vst1q_f32(o.add(4), acc[u][j][1]);
                        }
                    }
                    c += 8 * U;
                }
                if U > 1 && c < r.hd {
                    pv::<W, 1>($kv, r, ss, os, c);
                }
            }
        }

        impl AttnRows for $rows {
            unsafe fn score(&self, w: usize, r: Rows, qs: *const f32, ss: *mut f32, seen: &Seen, vmax: &mut [f32; 8]) {
                use $m::score;
                by_width!(w, score, (self, r, qs, ss, seen, vmax), 8 4 3 2 2 2 1 1)
            }
            unsafe fn softmax(&self, ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
                softmax_neon(ss, n_keys, vmax)
            }
            unsafe fn add_values(&self, w: usize, r: Rows, ss: *const f32, os: *mut f32) {
                use $m::pv;
                by_width!(w, pv, (self, r, ss, os, 0), 8 4 3 2 2 2 1 1)
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
unsafe fn softmax_neon(ss: *mut f32, n_keys: usize, vmax: &[f32; 8]) -> [f32; 8] {
    let vmax = [vld1q_f32(vmax.as_ptr()), vld1q_f32(vmax.as_ptr().add(4))];
    let mut sum = [vdupq_n_f32(0.0); 2];
    for t in 0..n_keys {
        for h in 0..2 {
            let at = ss.add(t * 8 + 4 * h);
            let s = vld1q_f32(at);
            let keep = vcgtq_f32(s, vdupq_n_f32(f32::NEG_INFINITY));
            let p = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(exp_neon(vsubq_f32(s, vmax[h]))), keep));
            sum[h] = vaddq_f32(sum[h], p);
            vst1q_f32(at, p);
        }
    }
    let mut inv = [0.0f32; 8];
    vst1q_f32(inv.as_mut_ptr(), vdivq_f32(vdupq_n_f32(1.0), sum[0]));
    vst1q_f32(inv.as_mut_ptr().add(4), vdivq_f32(vdupq_n_f32(1.0), sum[1]));
    inv
}

#[cfg(target_arch = "aarch64")]
struct F16Neon {
    k: *const u16,
    v: *const u16,
}

#[cfg(target_arch = "aarch64")]
struct Q8Neon {
    k: *const i8,
    ks: *const f32,
    v: *const i8,
    vs: *const f32,
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16x8_neon(p: *const u16) -> [float32x4_t; 2] {
    [vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p.add(4))))]
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn i8x8_neon(p: *const i8, scale: f32) -> [float32x4_t; 2] {
    let x = vmovl_s8(vld1_s8(p));
    [
        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(x))), scale),
        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(x))), scale),
    ]
}

#[cfg(target_arch = "aarch64")]
attn_neon!(F16Neon, f16_neon, kv, o, f16x8_neon(kv.k.add(o)), f16x8_neon(kv.v.add(o)));

#[cfg(target_arch = "aarch64")]
attn_neon!(
    Q8Neon, q8_neon, kv, o,
    i8x8_neon(kv.k.add(o), *kv.ks.add(o / KV_Q8_GROUP)),
    i8x8_neon(kv.v.add(o), *kv.vs.add(o / KV_Q8_GROUP))
);

// ---------------------------------------------------------------------------------------------
// q8 KV cache: int8 values with one f32 scale per 32 values (like GGML q8_0, f32 scale)
// ---------------------------------------------------------------------------------------------

/// Values per q8 KV scale group.
pub const KV_Q8_GROUP: usize = 32;

/// Quantizes `src` (length multiple of 32) to int8 with one scale per 32 values
/// (`x ≈ q * scale`, `scale = max|x| / 127`).
#[inline]
pub fn quantize_kv_q8(src: &[f32], dst: &mut [i8], scales: &mut [f32]) {
    debug_assert!(src.len() % KV_Q8_GROUP == 0 && dst.len() == src.len());
    for (g, chunk) in src.chunks_exact(KV_Q8_GROUP).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales[g] = scale;
        for (d, &x) in dst[g * KV_Q8_GROUP..(g + 1) * KV_Q8_GROUP].iter_mut().zip(chunk) {
            *d = (x * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// `sum(q[i] * k[i] * scale[i / 32])`.
#[inline]
pub fn dot_f32_q8(q: &[f32], k: &[i8], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && q.len() % KV_Q8_GROUP == 0 {
            return unsafe { dot_f32_q8_avx2(q, k, scales) };
        }
    }
    let mut total = 0.0f32;
    for (g, (qc, kc)) in q.chunks(KV_Q8_GROUP).zip(k.chunks(KV_Q8_GROUP)).enumerate() {
        let acc: f32 = qc.iter().zip(kc).map(|(&a, &b)| a * b as f32).sum();
        total += acc * scales[g];
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn load8_i8_ps(p: *const i8) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot_f32_q8_avx2(q: &[f32], k: &[i8], scales: &[f32]) -> f32 {
    let pq = q.as_ptr();
    let pk = k.as_ptr();
    let mut total = _mm256_setzero_ps();
    for g in 0..q.len() / KV_Q8_GROUP {
        let b = g * KV_Q8_GROUP;
        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(pq.add(b)), load8_i8_ps(pk.add(b)));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 8)), load8_i8_ps(pk.add(b + 8)), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 16)), load8_i8_ps(pk.add(b + 16)), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pq.add(b + 24)), load8_i8_ps(pk.add(b + 24)), acc);
        total = _mm256_fmadd_ps(acc, _mm256_set1_ps(*scales.get_unchecked(g)), total);
    }
    hsum_ps_avx2(total)
}

/// `out[i] += weight * v[i] * scale[i / 32]`.
#[inline]
pub fn axpy_q8_to_f32(weight: f32, v: &[i8], scales: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && out.len() % KV_Q8_GROUP == 0 {
            unsafe { axpy_q8_to_f32_avx2(weight, v, scales, out) };
            return;
        }
    }
    for (g, (oc, vc)) in out.chunks_mut(KV_Q8_GROUP).zip(v.chunks(KV_Q8_GROUP)).enumerate() {
        let ws = weight * scales[g];
        for (o, &x) in oc.iter_mut().zip(vc) {
            *o += ws * x as f32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn axpy_q8_to_f32_avx2(weight: f32, v: &[i8], scales: &[f32], out: &mut [f32]) {
    let pv = v.as_ptr();
    let po = out.as_mut_ptr();
    for g in 0..out.len() / KV_Q8_GROUP {
        let ws = _mm256_set1_ps(weight * *scales.get_unchecked(g));
        let b = g * KV_Q8_GROUP;
        for c in (0..KV_Q8_GROUP).step_by(8) {
            let o = po.add(b + c);
            _mm256_storeu_ps(o, _mm256_fmadd_ps(ws, load8_i8_ps(pv.add(b + c)), _mm256_loadu_ps(o)));
        }
    }
}

/// [`attn_multi8_f16`] for a q8 KV cache: `k`/`v` int8, `ks`/`vs` one scale per 32 values of
/// the same flat layout (`off0` and `stride` must be multiples of 32).
#[allow(clippy::too_many_arguments)]
pub fn attn_multi8_q8(
    q8: &[f32],
    lens: &[usize],
    starts: &[usize],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    off0: usize,
    stride: usize,
    hd: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    out8: &mut [f32],
) {
    let nq = lens.len();
    assert!(nq >= 1 && nq <= 8 * ATTN_MAX_SETS);
    let n_keys = *lens.iter().max().unwrap();
    assert!(n_keys >= 1 && lens.iter().all(|&l| l >= 1));
    assert!(q8.len() >= nq * hd && out8.len() >= nq * hd && hd % KV_Q8_GROUP == 0);
    assert!(off0 % KV_Q8_GROUP == 0 && stride % KV_Q8_GROUP == 0);
    assert!((off0 + (n_keys - 1) * stride + hd).div_ceil(KV_Q8_GROUP) <= ks.len().min(vs.len()));
    assert!(off0 + (n_keys - 1) * stride + hd <= k.len().min(v.len()));
    let n_scores = nq.next_multiple_of(8) * n_keys;
    if scores.len() < n_scores {
        scores.resize(n_scores, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let (k, ks, v, vs) = (k.as_ptr(), ks.as_ptr(), v.as_ptr(), vs.as_ptr());
        if has_avx512_vnni() {
            unsafe { attn_all(&Q8Avx512 { k, ks, v, vs }, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
            return;
        }
        if has_avx2_fma() {
            unsafe { attn_all(&Q8Avx2 { k, ks, v, vs }, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        let rows = Q8Neon { k: k.as_ptr(), ks: ks.as_ptr(), v: v.as_ptr(), vs: vs.as_ptr() };
        unsafe { attn_all(&rows, q8, lens, starts, off0, stride, hd, scale, n_keys, scores, out8) };
        return;
    }
    for j in 0..nq {
        let q = &q8[j * hd..(j + 1) * hd];
        let len = lens[j];
        let start = starts[j];
        let mut m = f32::NEG_INFINITY;
        for t in 0..n_keys {
            let s = if t < len && t >= start {
                let o = off0 + t * stride;
                dot_f32_q8(q, &k[o..o + hd], &ks[o / KV_Q8_GROUP..]) * scale
            } else {
                f32::NEG_INFINITY
            };
            scores[t * nq + j] = s;
            m = m.max(s);
        }
        let mut sum = 0.0f32;
        for t in 0..n_keys {
            let p = if t < len && t >= start { (scores[t * nq + j] - m).exp() } else { 0.0 };
            scores[t * nq + j] = p;
            sum += p;
        }
        let o = &mut out8[j * hd..(j + 1) * hd];
        o.fill(0.0);
        for t in 0..len {
            let vo = off0 + t * stride;
            axpy_q8_to_f32(scores[t * nq + j], &v[vo..vo + hd], &vs[vo / KV_Q8_GROUP..], o);
        }
        let inv = 1.0 / sum;
        for oi in o.iter_mut() {
            *oi *= inv;
        }
    }
}

#[inline]
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_f16c() && n % 8 == 0 {
            unsafe { f32_slice_to_f16_avx2(src, dst) };
            return;
        }
    }
    for i in 0..n {
        dst[i] = f32_to_f16(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn f32_slice_to_f16_avx2(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let ps = src.as_ptr();
    let pd = dst.as_mut_ptr();
    for i in (0..n).step_by(8) {
        let v = _mm256_loadu_ps(ps.add(i));
        let h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(pd.add(i) as *mut __m128i, h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels' arithmetic written out plainly: 8 running sums per dot product, one per output value.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "fma"))]
    fn plain(q: &[f32], seen: std::ops::Range<usize>, k: &[f32], v: &[f32], hd: usize, scale: f32) -> Vec<f32> {
        let exp = |x: f32| {
            let x = x.max(-87.336_55).min(88.376_26);
            let fx = x.mul_add(std::f32::consts::LOG2_E, 0.5).floor();
            let x = (-fx).mul_add(0.693_359_4, x);
            let x = (-fx).mul_add(-2.121_944_4e-4, x);
            let mut y = 1.987_569_1e-4f32;
            for c in [1.398_2e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
                y = y.mul_add(x, c);
            }
            y.mul_add(x * x, x + 1.0) * f32::from_bits(((fx as i32 + 127) << 23) as u32)
        };
        let scores: Vec<f32> = seen
            .clone()
            .map(|t| {
                let mut a = [0.0f32; 8];
                for c in 0..hd {
                    a[c % 8] = q[c].mul_add(k[t * hd + c], a[c % 8]);
                }
                (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) * scale
            })
            .collect();
        let most = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let (mut sum, mut out) = (0.0f32, vec![0.0f32; hd]);
        for (t, s) in seen.zip(scores) {
            let p = exp(s - most);
            sum += p;
            for c in 0..hd {
                out[c] = p.mul_add(v[t * hd + c], out[c]);
            }
        }
        let inv = 1.0 / sum;
        out.iter().map(|x| x * inv).collect()
    }

    /// AVX2, AVX-512 and NEON give the bits of [`plain`], for every number of queries.
    #[test]
    fn attention_has_the_same_bits_on_every_cpu() {
        #[cfg(target_arch = "x86_64")]
        if !has_avx2_fma_f16c() {
            return;
        }
        let mut state = 7u32;
        let mut rand = |n: usize, amp: f32| -> Vec<f32> {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 23) as f32 - 1.0
            };
            (0..n).map(|_| next() * amp).collect()
        };
        for (hd, n_keys) in [(32usize, 1usize), (32, 6), (64, 131), (96, 67), (128, 301), (256, 77)] {
            let (kf, vf, q) = (rand(n_keys * hd, 1.5), rand(n_keys * hd, 1.0), rand(29 * hd, 2.0));
            let (mut k, mut v) = (vec![0u16; kf.len()], vec![0u16; vf.len()]);
            f32_slice_to_f16(&kf, &mut k);
            f32_slice_to_f16(&vf, &mut v);
            let g = kf.len() / KV_Q8_GROUP;
            let (mut kq, mut vq, mut ks, mut vs) = (vec![0i8; kf.len()], vec![0i8; vf.len()], vec![0.0f32; g], vec![0.0f32; g]);
            quantize_kv_q8(&kf, &mut kq, &mut ks);
            quantize_kv_q8(&vf, &mut vq, &mut vs);
            let half = |x: &[u16]| x.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>();
            let whole = |x: &[i8], s: &[f32]| x.iter().enumerate().map(|(i, &b)| b as f32 * s[i / KV_Q8_GROUP]).collect::<Vec<f32>>();
            let lens: Vec<usize> = (0..29).map(|j| n_keys - (j * 7) % (n_keys / 2 + 1)).collect();
            let starts: Vec<usize> = (0..29).map(|j| if j % 3 == 0 { lens[j] / 4 } else { 0 }).collect();

            let check = |name: &str, kv: &dyn Fn(&[f32], &[usize], &[usize], &mut [f32], &mut [f32]), k: &[f32], v: &[f32]| {
                let want: Vec<Vec<f32>> = (0..29)
                    .map(|j| unsafe { plain(&q[j * hd..(j + 1) * hd], starts[j]..lens[j], k, v, hd, 0.3) })
                    .collect();
                for nq in 1..=29usize {
                    let (mut scores, mut out) = (vec![0.0f32; nq.next_multiple_of(8) * n_keys], vec![0.0f32; nq * hd]);
                    kv(&q, &lens[..nq], &starts[..nq], &mut scores, &mut out);
                    for (i, (a, b)) in out.iter().zip(want.iter().flatten()).enumerate() {
                        assert!(a.to_bits() == b.to_bits(), "{name}, hd {hd}, {nq} queries, value {i}: {a} but {b}");
                    }
                }
            };
            macro_rules! kernel {
                ($rows:expr) => {
                    &|q: &[f32], l: &[usize], s: &[usize], sc: &mut [f32], out: &mut [f32]| unsafe {
                        attn_all(&$rows, q, l, s, 0, hd, hd, 0.3, *l.iter().max().unwrap(), sc, out)
                    }
                };
            }
            let (k, v, kq, vq) = ((k.as_ptr(), half(&k)), (v.as_ptr(), half(&v)), (kq.as_ptr(), whole(&kq, &ks)), (vq.as_ptr(), whole(&vq, &vs)));
            let (ks, vs) = (ks.as_ptr(), vs.as_ptr());
            #[cfg(target_arch = "x86_64")]
            {
                check("f16 AVX2", kernel!(F16Avx2 { k: k.0, v: v.0 }), &k.1, &v.1);
                check("q8 AVX2", kernel!(Q8Avx2 { k: kq.0, ks, v: vq.0, vs }), &kq.1, &vq.1);
                if has_avx512_vnni() {
                    check("f16 AVX-512", kernel!(F16Avx512 { k: k.0, v: v.0 }), &k.1, &v.1);
                    check("q8 AVX-512", kernel!(Q8Avx512 { k: kq.0, ks, v: vq.0, vs }), &kq.1, &vq.1);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                check("f16 NEON", kernel!(F16Neon { k: k.0, v: v.0 }), &k.1, &v.1);
                check("q8 NEON", kernel!(Q8Neon { k: kq.0, ks, v: vq.0, vs }), &kq.1, &vq.1);
            }
        }
    }
}
