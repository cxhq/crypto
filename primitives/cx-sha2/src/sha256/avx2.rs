//! Interleave SHA-256 rounds with scheduling for one or two blocks using AVX2 and BMI2.

use super::{BLOCK, K256};
use core::arch::x86_64::*;

static REVERSE: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

#[inline]
pub(super) fn detected() -> bool {
    if cfg!(all(target_feature = "avx2", target_feature = "bmi2")) {
        return true;
    }
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    false
}

/// # Safety
/// The CPU must support AVX2 and BMI2.
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn compress(h: &mut [u32; 8], data: &[u8]) {
    // SAFETY: this entry point enables AVX2 and BMI2.
    let data = unsafe { bulk::compress(h, data) };
    let mut pairs = data.chunks_exact(2 * BLOCK);
    for pair in &mut pairs {
        // SAFETY: the pair contains two blocks and both features are enabled.
        unsafe {
            group::<true>(h, pair);
        }
    }
    if let Some(block) = pairs.remainder().get(..BLOCK) {
        // SAFETY: the input contains complete blocks, leaving one last block.
        unsafe {
            group::<false>(h, block);
        }
    }
}

macro_rules! rounds4 {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $words:expr) => {{
        let w = $words;
        round!($a, $b, $c, $d, $e, $f, $g, $h, w[0]);
        round!($h, $a, $b, $c, $d, $e, $f, $g, w[1]);
        round!($g, $h, $a, $b, $c, $d, $e, $f, w[2]);
        round!($f, $g, $h, $a, $b, $c, $d, $e, w[3]);
    }};
}

/// # Safety
/// AVX2 and BMI2 are enabled. The input holds two blocks when paired, one otherwise.
#[inline(always)]
unsafe fn group<const PAIRED: bool>(state: &mut [u32; 8], input: &[u8]) {
    // SAFETY: the caller established AVX2 and the fixed mask contains 16 bytes.
    let (mask, mut schedule) = unsafe {
        let mask = _mm_loadu_si128(REVERSE.as_ptr().cast());
        (
            _mm256_broadcastsi128_si256(mask),
            [_mm256_setzero_si256(); 4],
        )
    };
    let mut words = [[0u32; 4]; 16];
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    // SAFETY: the group contains the blocks read by load!. Each index is below
    // four, and each schedule group selects four round constants.
    unsafe {
        macro_rules! load {
            ($i:literal) => {{
                let p = input.as_ptr().add(16 * $i);
                let lo = _mm_loadu_si128(p.cast());
                let hi = if PAIRED {
                    _mm_loadu_si128(p.add(BLOCK).cast())
                } else {
                    lo
                };
                let v = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), mask);
                schedule[$i] = v;
                split(v, $i, &mut words)
            }};
        }
        rounds4!(a, b, c, d, e, f, g, h, load!(0));
        rounds4!(e, f, g, h, a, b, c, d, load!(1));
        rounds4!(a, b, c, d, e, f, g, h, load!(2));
        rounds4!(e, f, g, h, a, b, c, d, load!(3));
        for base in (4..16).step_by(4) {
            macro_rules! extend {
                ($i:literal) => {{
                    let next = schedule4(
                        schedule[$i],
                        schedule[($i + 1) & 3],
                        schedule[($i + 2) & 3],
                        schedule[($i + 3) & 3],
                    );
                    schedule[$i] = next;
                    split(next, base + $i, &mut words)
                }};
            }
            rounds4!(a, b, c, d, e, f, g, h, extend!(0));
            rounds4!(e, f, g, h, a, b, c, d, extend!(1));
            rounds4!(a, b, c, d, e, f, g, h, extend!(2));
            rounds4!(e, f, g, h, a, b, c, d, extend!(3));
        }
    }
    for (word, result) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *word = word.wrapping_add(result);
    }
    if PAIRED {
        rounds(state, &words);
    }
}

#[inline(always)]
unsafe fn schedule4(w16: __m256i, next: __m256i, prev2: __m256i, prev: __m256i) -> __m256i {
    // SAFETY: the AVX2 caller establishes the feature for these operations.
    unsafe {
        let (base, sigma0) = partial(w16, next, prev2, prev);
        let first = _mm256_add_epi32(
            base,
            _mm256_add_epi32(sigma0, sigma1(_mm256_srli_si256::<8>(prev))),
        );
        // The upper two words depend on the lower two just computed.
        _mm256_add_epi32(first, sigma1(_mm256_slli_si256::<8>(first)))
    }
}

#[inline(always)]
unsafe fn partial(
    w16: __m256i,
    next: __m256i,
    prev2: __m256i,
    prev: __m256i,
) -> (__m256i, __m256i) {
    // SAFETY: the caller enables AVX2.
    unsafe {
        let w15 = _mm256_alignr_epi8::<4>(next, w16);
        let w7 = _mm256_alignr_epi8::<4>(prev, prev2);
        let sigma0 = _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_or_si256(_mm256_srli_epi32::<7>(w15), _mm256_slli_epi32::<25>(w15)),
                _mm256_or_si256(_mm256_srli_epi32::<18>(w15), _mm256_slli_epi32::<14>(w15)),
            ),
            _mm256_srli_epi32::<3>(w15),
        );
        (_mm256_add_epi32(w16, w7), sigma0)
    }
}

#[inline(always)]
unsafe fn bulk_base<const I: usize>(ring: &[__m256i; 4]) -> __m256i {
    // SAFETY: the caller enables AVX2 and I selects one of the four rows.
    unsafe {
        let (sum, sigma0) = partial(
            ring[I],
            ring[(I + 1) & 3],
            ring[(I + 2) & 3],
            ring[(I + 3) & 3],
        );
        _mm256_add_epi32(sum, sigma0)
    }
}

#[inline(always)]
unsafe fn sigma1(w: __m256i) -> __m256i {
    // SAFETY: the AVX2 caller establishes the feature for these operations.
    unsafe {
        _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_or_si256(_mm256_srli_epi32::<17>(w), _mm256_slli_epi32::<15>(w)),
                _mm256_or_si256(_mm256_srli_epi32::<19>(w), _mm256_slli_epi32::<13>(w)),
            ),
            _mm256_srli_epi32::<10>(w),
        )
    }
}

#[inline(always)]
unsafe fn split(vector: __m256i, group: usize, saved: &mut [[u32; 4]; 16]) -> [u32; 4] {
    // SAFETY: group indexes four constants. Each vector half fits four words.
    unsafe {
        let k = _mm_loadu_si128(K256.as_ptr().add(4 * group).cast());
        let sums = _mm256_add_epi32(vector, _mm256_broadcastsi128_si256(k));
        let mut halves = [[0; 4]; 2];
        _mm256_storeu_si256(halves.as_mut_ptr().cast(), sums);
        saved[group] = halves[1];
        halves[0]
    }
}

#[inline(always)]
fn rounds(state: &mut [u32; 8], words: &[[u32; 4]; 16]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for pair in words.chunks_exact(2) {
        rounds4!(a, b, c, d, e, f, g, h, pair[0]);
        rounds4!(e, f, g, h, a, b, c, d, pair[1]);
    }
    for (word, result) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *word = word.wrapping_add(result);
    }
}

#[inline(always)]
unsafe fn bulk_words<const I: usize>(ring: &[__m256i; 4]) -> __m256i {
    // SAFETY: the bulk caller enables AVX2. All four ring indices are fixed.
    unsafe {
        schedule4(
            ring[I],
            ring[(I + 1) & 3],
            ring[(I + 2) & 3],
            ring[(I + 3) & 3],
        )
    }
}

crate::x86_bulk::backend!(
    u32,
    64,
    4,
    1024,
    K256,
    REVERSE,
    _mm256_add_epi32,
    "6",
    "11",
    "25",
    "2",
    "13",
    "22",
    "0,4,8,12,32,36,40,44",
    "cx_eight {a:e},{b:e},{c:e},{d:e},{e:e},{f:e},{g:e},{h:e},{t:e},{v:e},{x:e},{y:e}",
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_schedule_matches_portable() {
        if !detected() {
            return;
        }
        let data: [u8; 97 * BLOCK + 31] = core::array::from_fn(|i| (i * 43 + i / 17) as u8);
        for blocks in (0..=9).chain(14..=20).chain(62..=68).chain([95, 96, 97]) {
            for offset in 0..32 {
                let message = &data[offset..offset + blocks * BLOCK];
                let mut expected = super::super::H256.map(|word| word ^ offset as u32);
                let mut actual = expected;
                super::super::compress_soft(&mut expected, message);
                // SAFETY: detection passed and message contains complete blocks.
                unsafe { compress(&mut actual, message) };
                assert_eq!(actual, expected);
            }
        }
    }
}
