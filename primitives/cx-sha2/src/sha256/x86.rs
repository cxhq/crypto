//! FIPS 180-4 SHA-256 compression with the x86 SHA extension.

use super::{BLOCK, H256, K256};

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[inline]
pub(crate) fn detected() -> bool {
    if cfg!(all(
        target_feature = "sha",
        target_feature = "sse2",
        target_feature = "ssse3"
    )) {
        return true;
    }
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse2")
            && std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

// The round instruction consumes two words from the low half of W + K.
// Its result takes the opposite register role on the following instruction.
macro_rules! four_rounds {
    ($abef:ident, $cdgh:ident, $sums:expr) => {{
        let sums = $sums;
        $cdgh = _mm_sha256rnds2_epu32($cdgh, $abef, sums);
        $abef = _mm_sha256rnds2_epu32($abef, $cdgh, _mm_unpackhi_epi64(sums, sums));
    }};
}

/// Compress every complete block into the chaining state.
///
/// # Safety
/// The CPU must support SHA, SSE2 and SSSE3.
#[target_feature(enable = "sha,sse2,ssse3")]
pub(crate) unsafe fn compress(state: &mut [u32; 8], data: &[u8]) {
    // SAFETY: the target features cover the compression instructions.
    unsafe { blocks::<false>(state, data) }
}

/// Hash a message shorter than 120 bytes, so its padding fits in two blocks.
///
/// # Safety
/// The CPU must support SHA, SSE2 and SSSE3.
#[target_feature(enable = "sha,sse2,ssse3")]
pub(super) unsafe fn digest_short(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() < 2 * BLOCK - 8);
    let mut state = H256;
    // SAFETY: each branch passes complete blocks with the required features enabled.
    unsafe {
        match data.len() {
            BLOCK => blocks::<true>(&mut state, data),
            32 => {
                let mut block = [0; BLOCK];
                block[..32].copy_from_slice(data);
                block[32] = 0x80;
                block[BLOCK - 8..].copy_from_slice(&256u64.to_be_bytes());
                blocks::<false>(&mut state, &block);
            }
            _ => {
                let (lanes, count) = padded_lanes(data);
                let bytes = core::slice::from_raw_parts(lanes.as_ptr().cast::<u8>(), count * BLOCK);
                blocks::<false>(&mut state, bytes);
            }
        }
    }
    super::output(state)
}

/// The padded message as 16-byte lanes, for `data.len() < 2 * BLOCK - 8`.
///
/// Each lane comes from fixed-width loads combined in registers and is stored whole, so
/// the block loads forward from single stores. A variable-length copy into a stack block
/// makes them wait for the stores to retire, which also serializes consecutive digests.
///
/// # Safety
/// The CPU must support SSE2.
#[inline(always)]
unsafe fn padded_lanes(data: &[u8]) -> ([__m128i; 8], usize) {
    let len = data.len();
    let lanes_used = if len < BLOCK - 8 { 4 } else { 8 };
    // SAFETY: every load lies within `data`; SSE2 is enabled by the caller.
    unsafe {
        let mut lanes = [_mm_setzero_si128(); 8];
        for (i, lane) in lanes.iter_mut().enumerate() {
            let start = 16 * i;
            if start < len {
                let n = (len - start).min(16);
                let source = data.as_ptr().add(start);
                *lane = if n == 16 {
                    _mm_loadu_si128(source.cast())
                } else {
                    partial(source, n)
                };
            }
        }
        lanes[len / 16] = _mm_or_si128(lanes[len / 16], from_u128(0x80 << (8 * (len % 16))));
        let bits = (len as u64) * 8;
        let last = lanes_used - 1;
        lanes[last] = _mm_or_si128(lanes[last], _mm_set_epi64x(bits.swap_bytes() as i64, 0));
        (lanes, lanes_used / 4)
    }
}

/// `n < 16` bytes at `source` in the low bytes of a vector, from two overlapping reads.
///
/// # Safety
/// `source` must be valid for `n` bytes and the CPU must support SSE2.
#[inline(always)]
unsafe fn partial(source: *const u8, n: usize) -> __m128i {
    // SAFETY: each read covers bytes 0..w or n-w..n with w <= n.
    let value: u128 = unsafe {
        if n >= 8 {
            let low = source.cast::<u64>().read_unaligned();
            let high = source.add(n - 8).cast::<u64>().read_unaligned();
            u128::from(low) | u128::from(high) << (8 * (n - 8))
        } else if n >= 4 {
            let low = source.cast::<u32>().read_unaligned();
            let high = source.add(n - 4).cast::<u32>().read_unaligned();
            u128::from(low) | u128::from(high) << (8 * (n - 4))
        } else if n >= 2 {
            let low = source.cast::<u16>().read_unaligned();
            let high = source.add(n - 2).cast::<u16>().read_unaligned();
            u128::from(low) | u128::from(high) << (8 * (n - 2))
        } else {
            u128::from(*source)
        }
    };
    // SAFETY: SSE2 is enabled by the caller.
    unsafe { from_u128(value) }
}

/// # Safety
/// The CPU must support SSE2.
#[inline(always)]
unsafe fn from_u128(value: u128) -> __m128i {
    // SAFETY: SSE2 is enabled by the caller.
    unsafe { _mm_set_epi64x((value >> 64) as i64, value as i64) }
}

// Expanded W + K for the padding block following a 64-byte message.
static PAD64: [u32; 64] = {
    let mut w = [0u32; 64];
    w[0] = 0x8000_0000;
    w[15] = 512;
    let mut t = 16;
    while t < 64 {
        let x = w[t - 15];
        let y = w[t - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        w[t] = w[t - 16]
            .wrapping_add(s0)
            .wrapping_add(w[t - 7])
            .wrapping_add(s1);
        t += 1;
    }
    let mut t = 0;
    while t < 64 {
        w[t] = w[t].wrapping_add(K256.0[t]);
        t += 1;
    }
    w
};

/// # Safety
/// The CPU must support SHA, SSE2 and SSSE3.
#[inline(always)]
unsafe fn blocks<const FIXED_PADDING: bool>(state: &mut [u32; 8], data: &[u8]) {
    // SAFETY: the caller established SHA, SSE2 and SSSE3.
    let byte_order = unsafe { _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12) };

    // SAFETY: all vector loads and stores are unaligned and span four words
    // wholly within the state, a complete input block, or the constants table.
    unsafe {
        let dcba = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().cast()), 0x1b);
        let hgfe = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr().add(4).cast()), 0x1b);
        let mut abef = _mm_unpackhi_epi64(hgfe, dcba);
        let mut cdgh = _mm_unpacklo_epi64(hgfe, dcba);

        let constants = K256.0.as_ptr();
        for block in data.chunks_exact(BLOCK) {
            let saved = (abef, cdgh);
            let input = block.as_ptr();
            let mut words = [_mm_setzero_si128(); 4];
            for (group, word) in words.iter_mut().enumerate() {
                *word = _mm_shuffle_epi8(_mm_loadu_si128(input.add(group * 16).cast()), byte_order);
                let k = _mm_loadu_si128(constants.add(group * 4).cast());
                four_rounds!(abef, cdgh, _mm_add_epi32(*word, k));
            }

            for first_round in (16..64).step_by(16) {
                // A four-word update uses the next group for sigma0, words
                // t-7..t-4 from two adjacent groups, and the most recent
                // group for sigma1. MSG2 also handles the within-group dependency.
                macro_rules! extend_and_round {
                    ($group:literal) => {{
                        let i = $group;
                        let sigma0 = _mm_sha256msg1_epu32(words[i], words[(i + 1) & 3]);
                        let w7 = _mm_alignr_epi8(words[(i + 3) & 3], words[(i + 2) & 3], 4);
                        words[i] =
                            _mm_sha256msg2_epu32(_mm_add_epi32(sigma0, w7), words[(i + 3) & 3]);
                        let k = _mm_loadu_si128(constants.add(first_round + 4 * i).cast());
                        four_rounds!(abef, cdgh, _mm_add_epi32(words[i], k));
                    }};
                }
                extend_and_round!(0);
                extend_and_round!(1);
                extend_and_round!(2);
                extend_and_round!(3);
            }

            abef = _mm_add_epi32(abef, saved.0);
            cdgh = _mm_add_epi32(cdgh, saved.1);
        }

        if FIXED_PADDING {
            let saved = (abef, cdgh);
            for group in PAD64.chunks_exact(4) {
                let w = _mm_loadu_si128(group.as_ptr().cast());
                four_rounds!(abef, cdgh, w);
            }
            abef = _mm_add_epi32(abef, saved.0);
            cdgh = _mm_add_epi32(cdgh, saved.1);
        }

        let dcba = _mm_unpackhi_epi64(cdgh, abef);
        let hgfe = _mm_unpacklo_epi64(cdgh, abef);
        _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_shuffle_epi32(dcba, 0x1b));
        _mm_storeu_si128(
            state.as_mut_ptr().add(4).cast(),
            _mm_shuffle_epi32(hgfe, 0x1b),
        );
    }
}
