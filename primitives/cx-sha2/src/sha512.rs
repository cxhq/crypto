//! SHA-512 core (FIPS 180-4 §6.4). 64-bit words, 1024-bit blocks, 80 rounds.
//! Shared by SHA-512 and SHA-384 (same compression, different IV and output length).
//!
//! `compress` dispatches to the ARMv8.2 SHA-512 backend or the x86 AVX2 message
//! scheduler when available, and uses the portable software core otherwise.

use crate::consts::K512;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod armv8;

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod x86;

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
        #[cfg(target_arch = "x86_64")]
        if (data.len() < BLOCK - 16 || data.len() == BLOCK)
            && x86::detected()
            && x86::bmi2_available()
        {
            // SAFETY: detection established both AVX2 and BMI2.
            unsafe {
                x86::short_bmi2(&mut h, data);
            }
            return output(h);
        }
        let full = data.len() / BLOCK * BLOCK;
        let (blocks, tail) = data.split_at(full);
        if !blocks.is_empty() {
            compress(&mut h, blocks);
        }
        #[cfg(target_arch = "x86_64")]
        if tail.is_empty() && x86::detected() && x86::bmi2_available() {
            // SAFETY: detection established both features and the message is block-aligned.
            unsafe { x86::finish_aligned(&mut h, (data.len() as u128) * 8) };
            return output(h);
        }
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
        compress(&mut h, &padding[..padded]);
        output(h)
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
            let block = self.buf;
            compress(&mut self.h, &block);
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
        #[cfg(target_arch = "x86_64")]
        if self.buflen == 0 && x86::detected() && x86::bmi2_available() {
            // SAFETY: the buffered tail is empty and detection established both features.
            unsafe { x86::finish_aligned(&mut self.h, bitlen) };
            return output(self.h);
        }
        self.buf[self.buflen] = 0x80;
        self.buflen += 1;

        if self.buflen > BLOCK - 16 {
            self.buf[self.buflen..].fill(0);
            let block = self.buf;
            compress(&mut self.h, &block);
            self.buflen = 0;
        }
        self.buf[self.buflen..BLOCK - 16].fill(0);
        self.buf[BLOCK - 16..].copy_from_slice(&bitlen.to_be_bytes());
        let block = self.buf;
        compress(&mut self.h, &block);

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
        unsafe { armv8::compress(h, data) };
        return;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if x86::detected() {
        // SAFETY: detected() established AVX2.
        unsafe { x86::compress(h, data) };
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

crate::soft::compression!(u64, K512, 1, 8, 7, 19, 61, 6);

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
