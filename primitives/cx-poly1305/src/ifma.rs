//! Eight Poly1305 chains in the lanes of each AVX-512 vector.

use core::arch::x86_64::*;

const MASK44: u64 = (1 << 44) - 1;
const MASK42: u64 = (1 << 42) - 1;
pub(crate) const BLOCK_BYTES: usize = 8 * 16;

type Limbs = [u64; 3];
type V = __m512i;

#[inline]
pub(crate) fn available() -> bool {
    #[cfg(feature = "std")]
    let ifma = std::is_x86_feature_detected!("avx512ifma");
    #[cfg(not(feature = "std"))]
    let ifma = cfg!(target_feature = "avx512ifma");
    ifma && crate::avx512::is_available()
}

#[inline]
fn split([lo, hi, top]: [u64; 3]) -> Limbs {
    [
        lo & MASK44,
        (lo >> 44 | hi << 20) & MASK44,
        hi >> 24 | top << 40,
    ]
}

#[inline]
fn clamped_square([x, y]: [u64; 2]) -> Limbs {
    // The clamp clears the low two bits of y, so 2^128 * y^2 folds to
    // y * (5*y/4). Both word products fit in 122 bits after summation.
    let a = u128::from(x) * u128::from(x) + u128::from(y) * u128::from(y + (y >> 2));
    let b = 2 * u128::from(x) * u128::from(y) + (a >> 64);
    let mut r2 = split([a as u64, b as u64, (b >> 64) as u64 & 3]);
    let fold = 5 * (b >> 66) as u64;
    r2[0] += fold & MASK44;
    r2[1] += fold >> 44;
    r2
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn decode(block: &[u8; BLOCK_BYTES]) -> [V; 3] {
    let ptr = block.as_ptr();
    // SAFETY: both unaligned 64-byte loads are inside the 128-byte block.
    let (a, b) = unsafe {
        (
            _mm512_loadu_si512(ptr.cast()),
            _mm512_loadu_si512(ptr.add(64).cast()),
        )
    };
    let lo = _mm512_unpacklo_epi64(a, b);
    let hi = _mm512_unpackhi_epi64(a, b);
    let mask44 = _mm512_set1_epi64(MASK44 as i64);
    [
        _mm512_and_si512(lo, mask44),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64(lo, 44), _mm512_slli_epi64(hi, 20)),
            mask44,
        ),
        _mm512_or_si512(_mm512_srli_epi64(hi, 24), _mm512_set1_epi64(1 << 40)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn accumulate(
    [d0lo, d0hi, d1lo, d1hi, d2lo, d2hi]: [V; 6],
    [a0, a1, a2]: [V; 3],
    [b0, b1, b2, b1x20, b2x20]: [V; 5],
) -> [V; 6] {
    // With B = 2^44, B^3 = 20 modulo 2^130 - 5. Even the scaled
    // factors fit 52 bits since b < (2^45, 2^45, 2^43).
    let d0lo = _mm512_madd52lo_epu64(d0lo, a0, b0);
    let d0hi = _mm512_madd52hi_epu64(d0hi, a0, b0);
    let d1lo = _mm512_madd52lo_epu64(d1lo, a0, b1);
    let d1hi = _mm512_madd52hi_epu64(d1hi, a0, b1);
    let d2lo = _mm512_madd52lo_epu64(d2lo, a0, b2);
    let d2hi = _mm512_madd52hi_epu64(d2hi, a0, b2);

    let d0lo = _mm512_madd52lo_epu64(d0lo, a1, b2x20);
    let d0hi = _mm512_madd52hi_epu64(d0hi, a1, b2x20);
    let d1lo = _mm512_madd52lo_epu64(d1lo, a1, b0);
    let d1hi = _mm512_madd52hi_epu64(d1hi, a1, b0);
    let d2lo = _mm512_madd52lo_epu64(d2lo, a1, b1);
    let d2hi = _mm512_madd52hi_epu64(d2hi, a1, b1);

    let d0lo = _mm512_madd52lo_epu64(d0lo, a2, b1x20);
    let d0hi = _mm512_madd52hi_epu64(d0hi, a2, b1x20);
    let d1lo = _mm512_madd52lo_epu64(d1lo, a2, b2x20);
    let d1hi = _mm512_madd52hi_epu64(d1hi, a2, b2x20);
    let d2lo = _mm512_madd52lo_epu64(d2lo, a2, b0);
    let d2hi = _mm512_madd52hi_epu64(d2hi, a2, b0);

    [d0lo, d0hi, d1lo, d1hi, d2lo, d2hi]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn columns([d0lo, d0hi, d1lo, d1hi, d2lo, d2hi]: [V; 6]) -> [V; 3] {
    // Per product, a < (2^46,2^46,2^44) gives d < (2^95,2^93,2^92).
    // Redistributing the 52-bit halves leaves each column below 2^55 per
    // product, hence below 2^58 for eight. Bits above bit 129 fold by five.
    let wrap = _mm512_add_epi64(_mm512_slli_epi64(d2hi, 10), _mm512_slli_epi64(d2hi, 12));
    let s0 = _mm512_add_epi64(d0lo, wrap);
    let s1 = _mm512_add_epi64(d1lo, _mm512_slli_epi64(d0hi, 8));
    let s2 = _mm512_add_epi64(d2lo, _mm512_slli_epi64(d1hi, 8));
    [s0, s1, s2]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn carry(input: [V; 6]) -> [V; 3] {
    let [s0, s1, s2] = columns(input);
    let c2 = _mm512_srli_epi64(s2, 42);
    let mask44 = _mm512_set1_epi64(MASK44 as i64);
    let mask42 = _mm512_set1_epi64(MASK42 as i64);

    // Each output limb exceeds its radix by at most 5 * 2^16. This
    // preserves the limb bounds for the next block and for tail weights.
    [
        _mm512_madd52lo_epu64(_mm512_and_si512(s0, mask44), c2, _mm512_set1_epi64(5)),
        _mm512_add_epi64(_mm512_and_si512(s1, mask44), _mm512_srli_epi64(s0, 44)),
        _mm512_add_epi64(_mm512_and_si512(s2, mask42), _mm512_srli_epi64(s1, 44)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn mul(a: [V; 3], b: [V; 5]) -> [V; 3] {
    carry(accumulate([_mm512_setzero_si512(); 6], a, b))
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn add([a0, a1, a2]: [V; 3], [b0, b1, b2]: [V; 3]) -> [V; 3] {
    [
        _mm512_add_epi64(a0, b0),
        _mm512_add_epi64(a1, b1),
        _mm512_add_epi64(a2, b2),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn factors([b0, b1, b2]: [V; 3]) -> [V; 5] {
    let x20 = |b| _mm512_madd52lo_epu64(_mm512_setzero_si512(), b, _mm512_set1_epi64(20));
    [b0, b1, b2, x20(b1), x20(b2)]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn broadcast_first(limbs: [V; 3]) -> [V; 3] {
    limbs.map(|limb| _mm512_permutexvar_epi64(_mm512_setzero_si512(), limb))
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn batch<const N: usize>(
    groups: &[[u8; BLOCK_BYTES]],
    mut acc: [V; 3],
    mut weights: [V; 3],
) -> [V; 3] {
    // Raising [r^8, ..., r] to the Nth power gives all N strides at lane spacing 8/N.
    debug_assert!(matches!(N, 4 | 8));
    for _ in 0..N.trailing_zeros() {
        weights = mul(weights, factors(weights));
    }
    let table = factors(weights);
    let steps: [[V; 5]; N] = core::array::from_fn(|j| {
        table.map(|v| _mm512_permutexvar_epi64(_mm512_set1_epi64((j * 8 / N) as i64), v))
    });

    // Expand N Horner steps and carry the six product sums only once.
    let zero = [_mm512_setzero_si512(); 6];
    let (batches, tail) = groups.as_chunks::<N>();
    for blocks in batches {
        let mut d = accumulate(zero, add(acc, decode(&blocks[0])), steps[0]);
        for j in 1..N {
            d = accumulate(d, decode(&blocks[j]), steps[j]);
        }
        acc = carry(d);
    }
    if let Some((head, rest)) = tail.split_first() {
        let mut d = accumulate(zero, add(acc, decode(head)), steps[N - tail.len()]);
        for (block, &step) in rest.iter().zip(&steps[N - rest.len()..]) {
            d = accumulate(d, decode(block), step);
        }
        acc = carry(d);
    }
    acc
}

/// Absorb a positive multiple of `BLOCK_BYTES` full-block bytes.
///
/// # Safety
/// `available()` must pass.
/// The byte slice length must be a positive multiple of `BLOCK_BYTES`.
/// The accumulator must be below 2^130 and r must be clamped.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn full_blocks(h: &mut [u64; 3], r: [u64; 2], bytes: &[u8]) {
    debug_assert!(!bytes.is_empty() && bytes.len().is_multiple_of(BLOCK_BYTES));
    let r1 = split([r[0], r[1], 0]).map(|limb| _mm512_set1_epi64(limb as i64));
    let r2 = clamped_square(r).map(|limb| _mm512_set1_epi64(limb as i64));
    // Duplicate pairs, then quartets, to build [r^8, ..., r] in two products.
    let pairs = [0, 1, 2].map(|i| _mm512_mask_blend_epi64(0x55, r1[i], r2[i]));
    let upper = mul(pairs, factors(r2));
    let quads = [0, 1, 2].map(|i| _mm512_mask_blend_epi64(0x33, pairs[i], upper[i]));
    let upper = mul(quads, factors(broadcast_first(upper)));
    let weights = [0, 1, 2].map(|i| _mm512_mask_blend_epi64(0x0f, quads[i], upper[i]));
    let start = split(*h).map(|limb| _mm512_maskz_set1_epi64(1, limb as i64));
    // Unpacking the low and high words interleaves blocks 0,4,1,5,2,6,3,7.
    let terminal = factors(
        weights.map(|a| _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), a)),
    );

    let groups = bytes.as_chunks::<BLOCK_BYTES>().0;
    let (last, prefix) = groups.split_last().unwrap();
    let acc = if groups.len() >= 32 {
        batch::<8>(prefix, start, weights)
    } else if groups.len() >= 8 {
        batch::<4>(prefix, start, weights)
    } else {
        let step = factors(broadcast_first(weights));
        let mut acc = start;
        for block in prefix {
            acc = mul(add(acc, decode(block)), step);
        }
        acc
    };
    let result = columns(accumulate(
        [_mm512_setzero_si512(); 6],
        add(acc, decode(last)),
        terminal,
    ));
    // A single terminal product per lane leaves each horizontal sum below 2^58.
    let [a, b, c] = result.map(|v| _mm512_reduce_add_epi64(v) as u64);
    let ab = (a as u128) + ((b as u128) << 44);
    let (low, carry) = ab.overflowing_add((c as u128) << 88);
    let hi = (c >> 40) + u64::from(carry);
    let (low, carry) = low.overflowing_add(u128::from(5 * (hi >> 2)));
    // If the fold overflows, low is smaller than the fold, so adding five fits.
    let top = (hi & 3) + u64::from(carry);
    *h = [(low as u64) + 5 * (top >> 2), (low >> 64) as u64, top & 3];
}
