//! SHA-256 core (FIPS 180-4 §6.2). 32-bit words, 512-bit blocks, 64 rounds.
//!
//! Compression uses SHA-NI or Arm SHA where available. On x86-64, AVX2 and
//! BMI2 accelerate compression on CPUs without SHA-NI.

use crate::consts::{H256, K256};

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod armv8;
// SSE2 implies x86. Soft-float x86 targets cannot enable SIMD in a function.
#[cfg(target_feature = "sse2")]
mod x86;

const BLOCK: usize = 64;

/// Streaming SHA-256 state: chaining value, a partial-block buffer, and the total
/// byte count for the length padding.
#[derive(Clone)]
pub(crate) struct State256 {
    h: [u32; 8],
    buf: [u8; BLOCK],
    buflen: usize,
    total: u64,
}

#[cfg(feature = "erase")]
impl Drop for State256 {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.h.erase();
        self.buf.erase();
        self.buflen.erase();
        self.total.erase();
    }
}

impl State256 {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            h: H256,
            buf: [0u8; BLOCK],
            buflen: 0,
            total: 0,
        }
    }

    #[inline]
    pub(crate) fn from_midstate(h: [u32; 8], total: u64) -> Self {
        debug_assert!(total % BLOCK as u64 == 0);
        Self {
            h,
            buf: [0u8; BLOCK],
            buflen: 0,
            total,
        }
    }

    #[inline]
    pub(crate) fn midstate(&self) -> Option<([u32; 8], u64)> {
        (self.buflen == 0).then_some((self.h, self.total))
    }

    /// Finalize a block-aligned midstate after at most 55 segmented bytes.
    #[inline]
    pub(crate) fn finalize_midstate_parts(
        midstate: &[u32; 8],
        total: u64,
        parts: &[&[u8]],
    ) -> Option<[u8; 32]> {
        let additional = parts
            .iter()
            .try_fold(0usize, |sum, part| sum.checked_add(part.len()))?;
        if additional > BLOCK - 1 - 8 {
            return None;
        }

        let mut h = *midstate;
        let mut block = [0u8; BLOCK];
        let mut offset = 0;
        for part in parts {
            block[offset..offset + part.len()].copy_from_slice(part);
            offset += part.len();
        }
        block[offset] = 0x80;
        let bytes = total.wrapping_add(additional as u64);
        block[BLOCK - 8..].copy_from_slice(&bytes.wrapping_mul(8).to_be_bytes());
        compress(&mut h, &block);

        let digest = output(h);
        #[cfg(feature = "erase")]
        {
            use cx_erase::Erase;
            block.erase();
            h.erase();
        }
        Some(digest)
    }

    #[inline]
    pub(crate) fn digest(data: &[u8]) -> [u8; 32] {
        #[cfg(target_feature = "sse2")]
        if data.len() < 2 * BLOCK - 8 && x86::detected() {
            // SAFETY: detection established SHA, SSE2 and SSSE3.
            return unsafe { x86::digest_short(data) };
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if !cfg!(feature = "erase") && !x86::detected() && avx2::detected() {
            // SAFETY: detection established AVX2 and BMI2.
            return output(unsafe { avx2::digest(data) });
        }

        let mut h = H256;
        let (blocks, tail) = data.split_at(data.len() / BLOCK * BLOCK);
        let mut padding = [0; 2 * BLOCK];
        compress_both(&mut h, blocks, pad(&mut padding, tail, data.len()));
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
        self.total = self.total.wrapping_add(data.len() as u64);

        // Top up a partial block first.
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

        // Compress whole blocks straight from the input, in one dispatched call.
        let full = data.len() - data.len() % BLOCK;
        if full > 0 {
            compress(&mut self.h, &data[..full]);
            data = &data[full..];
        }

        // Stash the remainder.
        self.buf[..data.len()].copy_from_slice(data);
        self.buflen = data.len();
    }

    /// Pad (FIPS 180-4 §5.1.1) and emit the big-endian chaining value.
    #[inline]
    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let bitlen = (self.total as u128) * 8;
        self.buf[self.buflen] = 0x80;
        self.buflen += 1;

        // If the 8-byte length won't fit, flush this block zero-padded first.
        if self.buflen > BLOCK - 8 {
            self.buf[self.buflen..].fill(0);
            compress(&mut self.h, &self.buf);
            self.buflen = 0;
        }
        self.buf[self.buflen..BLOCK - 8].fill(0);
        self.buf[BLOCK - 8..].copy_from_slice(&(bitlen as u64).to_be_bytes());
        compress(&mut self.h, &self.buf);

        output(self.h)
    }
}

#[inline]
fn pad<'a>(block: &'a mut [u8; 2 * BLOCK], tail: &[u8], total: usize) -> &'a [u8] {
    let end = if tail.len() < BLOCK - 8 {
        BLOCK
    } else {
        2 * BLOCK
    };
    block[..tail.len()].copy_from_slice(tail);
    block[tail.len()] = 0x80;
    block[end - 8..end].copy_from_slice(&(total as u64).wrapping_mul(8).to_be_bytes());
    &block[..end]
}

#[inline]
fn output(h: [u32; 8]) -> [u8; 32] {
    let mut out = [0; 32];
    for (bytes, word) in out.chunks_exact_mut(4).zip(h) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compress `first` and then `second`, each whole blocks. The AArch64 kernel takes both
/// in one call: on Qualcomm Oryon, back-to-back calls cost a short message up to 40% more.
#[inline]
fn compress_both(h: &mut [u32; 8], first: &[u8], second: &[u8]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if armv8::detected() {
        // SAFETY: detected() established SHA-256 and the module is gated on NEON.
        unsafe { armv8::compress(h, first, second) };
        return;
    }
    if !first.is_empty() {
        compress(h, first);
    }
    compress(h, second);
}

/// Compress `data` (a whole number of 512-bit blocks) into the chaining value,
/// using hardware SHA when available.
#[inline]
fn compress(h: &mut [u32; 8], data: &[u8]) {
    #[cfg(target_feature = "sse2")]
    if x86::detected() {
        // SAFETY: detected() established the sha/sse2/ssse3 features.
        unsafe { x86::compress(h, data) };
        return;
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if armv8::detected() {
        // SAFETY: detected() established SHA-256 and the module is gated on NEON.
        unsafe { armv8::compress(h, data, &[]) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if avx2::detected() {
        // SAFETY: detection established AVX2 and BMI2. Data contains full blocks.
        unsafe { avx2::compress(h, data) };
        return;
    }
    compress_soft(h, data);
}

macro_rules! round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $word:expr) => {{
        let sum_e = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
        let choose = crate::soft::choose!($e, $f, $g);
        let t1 = $h
            .wrapping_add($word)
            .wrapping_add(sum_e)
            .wrapping_add(choose);
        let sum_a = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
        let majority = crate::soft::majority!($a, $b, $c);
        $d = $d.wrapping_add(t1);
        $h = t1.wrapping_add(sum_a).wrapping_add(majority);
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;

crate::soft::compression!(u32, K256.0, 7, 18, 3, 17, 19, 10);

#[cfg(test)]
mod tests {
    use super::{compress, compress_soft, BLOCK, H256};

    #[test]
    fn final_length_carries_into_the_high_word() {
        let mut state = super::State256::new();
        state.total = (1u64 << 29) - 1;
        state.buflen = BLOCK - 1;
        state.buf.fill(0x5a);
        state.update(&[0x5a]);
        #[cfg(feature = "erase")]
        assert_eq!(state.buf, [0; BLOCK]);

        let mut expected = H256;
        compress_soft(&mut expected, &[0x5a; BLOCK]);
        for tail in [&[][..], &[0x35][..]] {
            let mut hash = state.clone();
            hash.update(tail);
            let mut h = expected;
            let mut padding = [0; BLOCK];
            padding[..tail.len()].copy_from_slice(tail);
            padding[tail.len()] = 0x80;
            padding[BLOCK - 5] = 1; // 2^32 prefix bits, big endian.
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
            *b = ((i * 53 + 1) ^ (i >> 3)) as u8;
        }
        for offset in 0..32 {
            for blocks in 0..=BLOCKS {
                let input = &data[offset..offset + blocks * BLOCK];
                let initial = H256.map(|word| word ^ offset as u32);
                let (mut portable, mut dispatched) = (initial, initial);
                compress_soft(&mut portable, input);
                compress(&mut dispatched, input);
                assert_eq!(portable, dispatched, "offset {offset}, blocks {blocks}");
            }
        }
    }
}
