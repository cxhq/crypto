//! SHA-512 core (FIPS 180-4 §6.4). 64-bit words, 1024-bit blocks, 80 rounds.
//! Shared by SHA-512 and SHA-384 (same compression, different IV and output length).
//!
//! `compress` dispatches to the ARMv8.2 SHA-512 backend or the x86-64 AVX2 and BMI2
//! kernels when available, and uses the portable software core otherwise.

use crate::consts::K512;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod armv8;

// Soft-float x86-64 targets cannot enable SIMD in a function.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;

const BLOCK: usize = 128;

/// Streaming SHA-512 state. `total` is a 128-bit byte count for the 128-bit length
/// field; SHA-384 uses the same machinery with a different IV.
#[derive(Clone)]
pub(crate) struct State512 {
    h: [u64; 8],
    buf: [u8; BLOCK],
    buflen: usize,
    total: u128,
}

#[cfg(feature = "erase")]
impl Drop for State512 {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.h.erase();
        self.buf.erase();
        self.buflen.erase();
        self.total.erase();
    }
}

impl State512 {
    #[inline]
    pub(crate) fn new(iv: [u64; 8]) -> Self {
        Self {
            h: iv,
            buf: [0u8; BLOCK],
            buflen: 0,
            total: 0,
        }
    }

    #[inline]
    pub(crate) fn digest(mut h: [u64; 8], data: &[u8]) -> [u8; 64] {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if !cfg!(feature = "erase") && avx2::detected() {
            // SAFETY: detection established AVX2 and BMI2.
            return output(unsafe { avx2::digest(h, data) });
        }
        let (blocks, tail) = data.split_at(data.len() / BLOCK * BLOCK);
        let mut padding = [0; 2 * BLOCK];
        let padded = if tail.len() < BLOCK - 16 {
            BLOCK
        } else {
            2 * BLOCK
        };
        padding[..tail.len()].copy_from_slice(tail);
        padding[tail.len()] = 0x80;
        let bits = (data.len() as u128).wrapping_mul(8);
        padding[padded - 16..padded].copy_from_slice(&bits.to_be_bytes());
        compress_both(&mut h, blocks, &padding[..padded]);
        let digest = output(h);
        #[cfg(feature = "erase")]
        {
            use cx_erase::Erase;
            padding.erase();
            h.erase();
        }
        digest
    }

    #[inline]
    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u128);

        if self.buflen > 0 {
            let need = BLOCK - self.buflen;
            let take = need.min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if self.buflen < BLOCK {
                return;
            }
            compress(&mut self.h, &self.buf);
            #[cfg(feature = "erase")]
            cx_erase::Erase::erase(&mut self.buf);
            self.buflen = 0;
        }

        let full = data.len() - data.len() % BLOCK;
        if full > 0 {
            compress(&mut self.h, &data[..full]);
            data = &data[full..];
        }

        self.buf[..data.len()].copy_from_slice(data);
        self.buflen = data.len();
    }

    /// Pad (FIPS 180-4 §5.1.2, 128-bit length) and emit the full 64-byte digest.
    #[inline]
    pub(crate) fn finalize(mut self) -> [u8; 64] {
        let bitlen = self.total.wrapping_mul(8);
        self.buf[self.buflen] = 0x80;
        self.buflen += 1;

        if self.buflen > BLOCK - 16 {
            self.buf[self.buflen..].fill(0);
            compress(&mut self.h, &self.buf);
            self.buflen = 0;
        }
        self.buf[self.buflen..BLOCK - 16].fill(0);
        self.buf[BLOCK - 16..].copy_from_slice(&bitlen.to_be_bytes());
        compress(&mut self.h, &self.buf);

        output(self.h)
    }
}

#[inline]
fn output(h: [u64; 8]) -> [u8; 64] {
    let mut out = [0; 64];
    for (bytes, word) in out.chunks_exact_mut(8).zip(h) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compress `first` and then `second`, each whole blocks. The AArch64 kernel takes both
/// in one call: on Qualcomm Oryon, back-to-back calls cost a short message up to 40% more.
#[inline]
fn compress_both(h: &mut [u64; 8], first: &[u8], second: &[u8]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if armv8::detected() {
        // SAFETY: detected() established SHA-512 and the module is gated on NEON.
        unsafe { armv8::compress(h, first, second) };
        return;
    }
    if !first.is_empty() {
        compress(h, first);
    }
    compress(h, second);
}

/// Compress `data` (a whole number of 1024-bit blocks) into the chaining value,
/// using an accelerated backend when available.
#[inline]
fn compress(h: &mut [u64; 8], data: &[u8]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if armv8::detected() {
        // SAFETY: detected() established SHA-512 and the module is gated on NEON.
        unsafe { armv8::compress(h, data, &[]) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if avx2::detected() {
        // SAFETY: detection established AVX2 and BMI2.
        unsafe { avx2::compress(h, data) };
        return;
    }
    compress_soft(h, data);
}

// A 32-bit Arm EOR can shift one operand. Expanding the three rotations
// by halves lets those shifts feed the XORs directly.
#[cfg(target_arch = "arm")]
#[inline(always)]
fn sigma0_half(lo: u32, hi: u32) -> u32 {
    (lo >> 28) ^ (hi >> 2) ^ (hi >> 7) ^ (hi << 4) ^ (lo << 30) ^ (lo << 25)
}

#[cfg(target_arch = "arm")]
#[inline(always)]
fn sigma1_half(lo: u32, hi: u32) -> u32 {
    (lo >> 14) ^ (lo >> 18) ^ (hi >> 9) ^ (hi << 18) ^ (hi << 14) ^ (lo << 23)
}

#[inline(always)]
fn sigma0(x: u64) -> u64 {
    #[cfg(target_arch = "arm")]
    {
        let lo = x as u32;
        let hi = (x >> 32) as u32;
        u64::from(sigma0_half(lo, hi)) | (u64::from(sigma0_half(hi, lo)) << 32)
    }
    #[cfg(not(target_arch = "arm"))]
    {
        x.rotate_right(28) ^ x.rotate_right(34) ^ x.rotate_right(39)
    }
}

#[inline(always)]
fn sigma1(x: u64) -> u64 {
    #[cfg(target_arch = "arm")]
    {
        let lo = x as u32;
        let hi = (x >> 32) as u32;
        u64::from(sigma1_half(lo, hi)) | (u64::from(sigma1_half(hi, lo)) << 32)
    }
    #[cfg(not(target_arch = "arm"))]
    {
        x.rotate_right(14) ^ x.rotate_right(18) ^ x.rotate_right(41)
    }
}

macro_rules! round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $word:expr) => {{
        let sum_e = sigma1($e);
        let choose = crate::soft::choose!($e, $f, $g);
        let t1 = $h
            .wrapping_add($word)
            .wrapping_add(sum_e)
            .wrapping_add(choose);
        let sum_a = sigma0($a);
        let majority = crate::soft::majority!($a, $b, $c);
        $d = $d.wrapping_add(t1);
        $h = t1.wrapping_add(sum_a).wrapping_add(majority);
    }};
}

crate::soft::compression!(u64, K512.0, 1, 8, 7, 19, 61, 6);

#[cfg(test)]
mod tests {
    use super::{compress, compress_soft, BLOCK};
    use crate::consts::H512;

    #[test]
    fn final_length_carries_into_the_high_word() {
        let mut state = super::State512::new(H512);
        state.total = (1u128 << 61) - 1;
        state.buflen = BLOCK - 1;
        state.buf.fill(0x5a);
        state.update(&[0x5a]);
        #[cfg(feature = "erase")]
        assert_eq!(state.buf, [0; BLOCK]);

        let mut expected = H512;
        compress_soft(&mut expected, &[0x5a; BLOCK]);
        for tail in [&[][..], &[0x35][..]] {
            let mut hash = state.clone();
            hash.update(tail);
            let mut h = expected;
            let mut padding = [0; BLOCK];
            padding[..tail.len()].copy_from_slice(tail);
            padding[tail.len()] = 0x80;
            padding[BLOCK - 9] = 1; // 2^64 prefix bits, big endian.
            padding[BLOCK - 1] = (tail.len() * 8) as u8;
            compress_soft(&mut h, &padding);
            assert_eq!(hash.finalize(), super::output(h));
        }
    }

    #[test]
    fn soft_matches_dispatch() {
        const BLOCKS: usize = 9;
        let mut data = [0u8; BLOCKS * BLOCK + 31];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 47 + 3) ^ (i >> 3)) as u8;
        }
        for offset in 0..32 {
            for blocks in 0..=BLOCKS {
                let input = &data[offset..offset + blocks * BLOCK];
                let initial = H512.map(|word| word ^ offset as u64);
                let (mut portable, mut dispatched) = (initial, initial);
                compress_soft(&mut portable, input);
                compress(&mut dispatched, input);
                assert_eq!(portable, dispatched, "offset {offset}, blocks {blocks}");
            }
        }
    }
}
