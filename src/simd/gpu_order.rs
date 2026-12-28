//! `Q2_K`, `Q3_K` and `IQ4_XS` tiles in the order of the GPU kernels: the four scales (and minimums), the scales of the
//! sub-blocks `[sub-block][row]`, then the values as bit fields of 32 bytes, field `c` = values `32c .. 32c + 32`.

use super::*;

/// The 256 codes of a row in the order of the file.
type Codes = [u8; 256];

/// Writes bits `from .. from + BITS` of the codes to `out`, `[group of 8 / BITS chunks][32 bytes]`, the groups `step` apart.
fn put_bits<const BITS: usize>(codes: &Codes, from: usize, out: &mut [u8], step: usize) {
    let per = 8 / BITS;
    for (g, chunks) in codes.chunks(32 * per).enumerate() {
        let out = &mut out[g * step..][..32];
        for (c, chunk) in chunks.chunks_exact(32).enumerate() {
            for (o, v) in out.iter_mut().zip(chunk) {
                *o |= ((v >> from) & ((1 << BITS) - 1)) << (BITS * c);
            }
        }
    }
}

/// Codes of the lane vectors `[h][j]`: the transpose undoes the lane order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn from_lanes_avx2(v: [[std::arch::x86_64::__m256i; 4]; 2]) -> Codes {
    let mut out = [0u8; 256];
    for (h, v) in v.into_iter().enumerate() {
        for (c, v) in transpose4_avx2(v).into_iter().enumerate() {
            std::arch::x86_64::_mm256_storeu_si256(out.as_mut_ptr().add(128 * h + 32 * c) as *mut _, v);
        }
    }
    out
}

fn put_halves(out: &mut [u8], v: &[u16; 4]) {
    for (o, v) in out.chunks_exact_mut(2).zip(v) {
        o.copy_from_slice(&v.to_le_bytes());
    }
}

impl Tile4x256Q3K {
    /// Bytes 0: `d`, 8: scales, 72: low 2 bits `[half][row]`, 328: high bit `[row]`.
    pub fn for_gpu(&self) -> [u8; 456] {
        let mut out = [0u8; 456];
        put_halves(&mut out[..8], &self.d_f16);
        for r in 0..4 {
            for s in 0..16 {
                out[8 + 4 * s + r] = q3k_at(self, r, s, 0).0 as i8 as u8;
            }
            let codes = self.codes(r);
            put_bits::<2>(&codes, 0, &mut out[72 + 32 * r..328], 128);
            put_bits::<1>(&codes, 2, &mut out[328 + 32 * r..], 0);
        }
        out
    }

    fn codes(&self, r: usize) -> Codes {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 checked.
            return unsafe { from_lanes_avx2(split3_avx2(&self.qs[r], &self.hm[r])) };
        }
        std::array::from_fn(|i| (q3k_at(self, r, i / 16, i % 16).1 + 4) as u8)
    }
}

impl Tile4x256Q2K {
    /// Bytes 0: `d`, 8: `dmin`, 16: scale | minimum << 4, 80: values `[half][row]`.
    pub fn for_gpu(&self) -> [u8; 336] {
        let mut out = [0u8; 336];
        put_halves(&mut out[..8], &self.d_f16);
        put_halves(&mut out[8..16], &self.dmin_f16);
        for r in 0..4 {
            for s in 0..16 {
                out[16 + 4 * s + r] = q2k_at(self, r, s, 0).0;
            }
            put_bits::<2>(&self.codes(r), 0, &mut out[80 + 32 * r..], 128);
        }
        out
    }

    fn codes(&self, r: usize) -> Codes {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            let p = self.qs[r].as_ptr() as *const std::arch::x86_64::__m256i;
            // SAFETY: AVX2 checked, a row has 64 bytes.
            return unsafe {
                let half = |h: usize| split2_avx2(std::arch::x86_64::_mm256_loadu_si256(p.add(h)));
                from_lanes_avx2([half(0), half(1)])
            };
        }
        std::array::from_fn(|i| q2k_at(self, r, i / 16, i % 16).1 as u8)
    }
}

impl Tile4x256IQ4XS {
    /// Bytes 0: `d`, 8: scales, 40: places in the table of values `[pair][row]`.
    pub fn for_gpu(&self) -> [u8; 552] {
        let mut out = [0u8; 552];
        put_halves(&mut out[..8], &self.d_f16);
        for r in 0..4 {
            for c in 0..8 {
                out[8 + 4 * c + r] = self.sc[r][c] as u8;
            }
            put_bits::<4>(&self.codes(r), 0, &mut out[40 + 32 * r..], 128);
        }
        out
    }

    fn codes(&self, r: usize) -> Codes {
        let qs = &self.qs[r];
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 checked.
            return unsafe { from_lanes_avx2(split4_avx2(qs)) };
        }
        std::array::from_fn(|i| {
            let (at, shift) = if BY_LANE { nibble_at(i / 16, i % 16) } else { (i / 64 * 32 + i % 32, 4 * (i / 32 % 2)) };
            (qs[at] >> shift) & 15
        })
    }
}

impl Tile4x256Q8_0 {
    /// Bytes 0: scales `[sub-block][row]`, 64: values `[sub-block][row]`.
    pub fn for_gpu(&self) -> [u8; 1088] {
        let mut out = [0u8; 1088];
        for (s, d) in self.d_f16.iter().enumerate() {
            put_halves(&mut out[8 * s..8 * s + 8], d);
        }
        if BY_LANE {
            // 4 bytes at a time: `[e / 4][s % 4][row]` of a half becomes `[s % 4][row][e / 4]`.
            let (from, to) = (self.qs.as_flattened().as_flattened(), &mut out[64..]);
            for (half, to) in from.chunks_exact(512).zip(to.chunks_exact_mut(512)) {
                for (i, v) in half.chunks_exact(4).enumerate() {
                    let at = 32 * (i % 16) + 4 * (i / 16);
                    to[at..at + 4].copy_from_slice(&[v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
                }
            }
            return out;
        }
        for (i, o) in out[64..].iter_mut().enumerate() {
            *o = self.q(i / 128, i / 32 % 4, i % 32) as u8;
        }
        out
    }
}

/// The packed `IQ2` and `IQ3` tiles keep the table places and signs of the file. In front are `d` (bytes 0..8) and one byte
/// of scales `[sub-block of 32][row]`, from byte 40 on 16 bytes `[pair of sub-blocks][row]`.
fn put_word(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// `IQ2_XXS`, `IQ2_XS` (`N` = 296): the 16 bytes are the places of both sub-blocks, then their signs. `IQ2_XS` has bit 8 of a
/// place where the eighth sign was, that sign makes the number of minuses even. `IQ2_S` (328): bits 8 and 9 of the places
/// are at 296, `[pair][row][sub-block]`. The scale byte is `2s + 1` for `IQ2_XXS`, else `s` of both halves.
fn iq2_for_gpu<const F: u8, const N: usize, const OUT: usize>(t: &Tile4x256IQ2<F, N>) -> [u8; OUT] {
    let mut out = [0u8; OUT];
    put_halves(&mut out[..8], &t.d_f16);
    for (r, b) in t.body.iter().enumerate() {
        let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        for ib in 0..8 {
            let (places, signs, scale) = match F {
                0 => {
                    let aux = word(8 * ib + 4);
                    let sign = |l: u32| crate::iq_tables::KSIGNS_IQ2XS[(aux >> (7 * l) & 127) as usize] as u32;
                    (word(8 * ib), (0..4).fold(0, |m, l| m | sign(l) << (8 * l)), 2 * (aux >> 28) as u8 + 1)
                }
                1 => {
                    let (mut places, mut signs) = (0u32, 0u32);
                    for l in 0..4 {
                        let v = u16::from_le_bytes([b[8 * ib + 2 * l], b[8 * ib + 2 * l + 1]]) as u32;
                        places |= (v & 255) << (8 * l);
                        signs |= (v >> 9 | (v >> 8 & 1) << 7) << (8 * l);
                    }
                    (places, signs, b[64 + ib])
                }
                _ => {
                    out[296 + 8 * (ib / 2) + 2 * r + ib % 2] = b[64 + ib];
                    (word(4 * ib), word(32 + 4 * ib), b[72 + ib])
                }
            };
            let at = 40 + 64 * (ib / 2) + 16 * r + 4 * (ib % 2);
            put_word(&mut out, at, places);
            put_word(&mut out, at + 8, signs);
            out[8 + 4 * ib + r] = scale;
        }
    }
    out
}

impl Tile4x256IQ2XXS {
    pub fn for_gpu(&self) -> [u8; 296] {
        iq2_for_gpu(self)
    }
}

impl Tile4x256IQ2XS {
    pub fn for_gpu(&self) -> [u8; 296] {
        iq2_for_gpu(self)
    }
}

impl Tile4x256IQ2S {
    pub fn for_gpu(&self) -> [u8; 328] {
        iq2_for_gpu(self)
    }
}

/// The 16 bytes are the places of both sub-blocks; the signs are at 296, `[pair][row][8 bytes]`, bit 8 of the places of
/// `IQ3_S` at 424, `[pair][row][sub-block]`. The scale byte is `2s + 1`.
fn iq3_for_gpu<const S: bool, const OUT: usize>(t: &Tile4x256IQ3<S>) -> [u8; OUT] {
    let mut out = [0u8; OUT];
    put_halves(&mut out[..8], &t.d_f16);
    for r in 0..4 {
        for ib in 0..8 {
            let (pair, k) = (ib / 2, ib % 2);
            out[40 + 64 * pair + 16 * r + 8 * k..][..8].copy_from_slice(&t.qs[r][8 * ib..8 * ib + 8]);
            put_word(&mut out, 296 + 32 * pair + 8 * r + 4 * k, t.signs[r][ib]);
            if S {
                out[424 + 8 * pair + 2 * r + k] = t.qh[r][ib];
            }
            out[8 + 4 * ib + r] = t.sc[r][ib];
        }
    }
    out
}

impl Tile4x256IQ3XXS {
    pub fn for_gpu(&self) -> [u8; 424] {
        iq3_for_gpu(self)
    }
}

impl Tile4x256IQ3S {
    pub fn for_gpu(&self) -> [u8; 456] {
        iq3_for_gpu(self)
    }
}
