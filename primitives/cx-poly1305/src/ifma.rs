//! Eight Poly1305 chains in the lanes of each AVX-512 vector.

use core::arch::x86_64::*;

const MASK44: u64 = (1 << 44) - 1;
const MASK42: u64 = (1 << 42) - 1;
pub(crate) const BLOCK_BYTES: usize = 8 * 16;
const INTERLEAVED_BYTES: usize = 2 * BLOCK_BYTES;
const INTERLEAVE_THRESHOLD: usize = 5 * BLOCK_BYTES;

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
fn scalar_mul([a0, a1, a2]: Limbs, [b0, b1, b2]: Limbs) -> Limbs {
    let (a0, a1, a2) = (a0 as u128, a1 as u128, a2 as u128);
    let (b0, b1, b2) = (b0 as u128, b1 as u128, b2 as u128);
    // With B = 2^44, B^3 = 20 modulo 2^130 - 5. All products and
    // carries fit u128, and the folded limbs are below 2^51.
    let d0 = a0 * b0 + 20 * (a1 * b2 + a2 * b1);
    let d1 = a0 * b1 + a1 * b0 + 20 * a2 * b2 + (d0 >> 44);
    let d2 = a0 * b2 + a1 * b1 + a2 * b0 + (d1 >> 44);
    reduce([
        (d0 as u64 & MASK44) + 5 * (d2 >> 42) as u64,
        d1 as u64 & MASK44,
        d2 as u64 & MASK42,
    ])
}

#[inline]
fn reduce([mut a0, mut a1, mut a2]: Limbs) -> Limbs {
    // The input limbs are below 2^51. After one pass, the fold into a0
    // leaves at most one carry. If it reaches a2, the low part of a0
    // has room for the final addition of five.
    a1 += a0 >> 44;
    a0 &= MASK44;
    a2 += a1 >> 44;
    a1 &= MASK44;
    a0 += 5 * (a2 >> 42);
    a2 &= MASK42;

    a1 += a0 >> 44;
    a0 &= MASK44;
    a2 += a1 >> 44;
    a1 &= MASK44;
    a0 += 5 * (a2 >> 42);
    a2 &= MASK42;
    [a0, a1, a2]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn decode(ptr: *const u8) -> [V; 3] {
    // SAFETY: the caller supplies eight complete blocks. Loads are unaligned.
    let (a, b) = unsafe {
        (
            _mm512_loadu_si512(ptr.cast()),
            _mm512_loadu_si512(ptr.add(64).cast()),
        )
    };
    let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    let odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    let lo = _mm512_permutex2var_epi64(a, even, b);
    let hi = _mm512_permutex2var_epi64(a, odd, b);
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
fn mul([a0, a1, a2]: [V; 3], [b0, b1, b2, b1x20, b2x20]: [V; 5]) -> [V; 3] {
    // Input a is below (2^46, 2^46, 2^44) and the unfolded b is below
    // (2^45, 2^45, 2^43). Scaling b1 and b2 by 20 fits a 52-bit operand.
    let zero = _mm512_setzero_si512();
    let d0lo = _mm512_madd52lo_epu64(zero, a0, b0);
    let d0hi = _mm512_madd52hi_epu64(zero, a0, b0);
    let d1lo = _mm512_madd52lo_epu64(zero, a0, b1);
    let d1hi = _mm512_madd52hi_epu64(zero, a0, b1);
    let d2lo = _mm512_madd52lo_epu64(zero, a0, b2);
    let d2hi = _mm512_madd52hi_epu64(zero, a0, b2);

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

    // Each low sum is below 3 * 2^52. The complete sums are below
    // (2^95, 2^93, 2^92), so shifting the high parts gives s_i < 2^55.
    // The high part of d2 wraps into limb zero with a factor of five.
    let wrap = _mm512_add_epi64(_mm512_slli_epi64(d2hi, 10), _mm512_slli_epi64(d2hi, 12));
    let s0 = _mm512_add_epi64(d0lo, wrap);
    let s1 = _mm512_add_epi64(d1lo, _mm512_slli_epi64(d0hi, 8));
    let s2 = _mm512_add_epi64(d2lo, _mm512_slli_epi64(d1hi, 8));
    let c2 = _mm512_srli_epi64(s2, 42);
    let c2x5 = _mm512_add_epi64(c2, _mm512_slli_epi64(c2, 2));
    let mask44 = _mm512_set1_epi64(MASK44 as i64);
    let mask42 = _mm512_set1_epi64(MASK42 as i64);

    // Each output limb exceeds its radix by at most 5 * 2^13. This
    // preserves the limb bounds for the next block and for tail weights.
    [
        _mm512_add_epi64(_mm512_and_si512(s0, mask44), c2x5),
        _mm512_add_epi64(_mm512_and_si512(s1, mask44), _mm512_srli_epi64(s0, 44)),
        _mm512_add_epi64(_mm512_and_si512(s2, mask42), _mm512_srli_epi64(s1, 44)),
    ]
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
    let x20 = |b| _mm512_slli_epi64(_mm512_add_epi64(b, _mm512_slli_epi64(b, 2)), 2);
    [b0, b1, b2, x20(b1), x20(b2)]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn broadcast([b0, b1, b2]: Limbs) -> [V; 5] {
    [b0, b1, b2, 20 * b1, 20 * b2].map(|b| _mm512_set1_epi64(b as i64))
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
    let r1 = split([r[0], r[1], 0]);
    let r2 = scalar_mul(r1, r1);
    let r3 = scalar_mul(r2, r1);
    let r4 = scalar_mul(r2, r2);
    let r8 = scalar_mul(r4, r4);
    let start = split(*h).map(|limb| _mm512_maskz_set1_epi64(1, limb as i64));

    // Compute [r^8, ..., r] from two copies of [r^4, r^3, r^2, r].
    let base = [0, 1, 2].map(|i| {
        _mm512_setr_epi64(
            r4[i] as i64,
            r3[i] as i64,
            r2[i] as i64,
            r1[i] as i64,
            r4[i] as i64,
            r3[i] as i64,
            r2[i] as i64,
            r1[i] as i64,
        )
    });
    let upper = mul(base, broadcast(r4));
    let weights = [0, 1, 2].map(|i| _mm512_mask_blend_epi64(0x0f, base[i], upper[i]));
    let weights_low = factors(weights);

    let mut ptr = bytes.as_ptr();
    // Each lane receives every eighth or sixteenth block and advances by
    // r^8 or r^16. The last multiply weights each lane by its distance
    // from the end of the message so the lanes can be added together.
    // SAFETY: Each decode reads one group of eight complete blocks.
    let result = unsafe {
        if bytes.len() < INTERLEAVE_THRESHOLD {
            let step = broadcast(r8);
            let mut acc = start;
            for _ in 1..bytes.len() / BLOCK_BYTES {
                acc = mul(add(acc, decode(ptr)), step);
                ptr = ptr.add(BLOCK_BYTES);
            }
            mul(add(acc, decode(ptr)), weights_low)
        } else {
            let r16 = scalar_mul(r8, r8);
            let step = broadcast(r16);
            let weights_high = factors(mul(weights, broadcast(r8)));
            let zero = [_mm512_setzero_si512(); 3];
            let (mut lo, mut hi) = if bytes.len().is_multiple_of(INTERLEAVED_BYTES) {
                (start, zero)
            } else {
                // An unpaired first group uses the second chain's tail weights.
                let hi = mul(add(start, decode(ptr)), step);
                ptr = ptr.add(BLOCK_BYTES);
                (zero, hi)
            };
            for _ in 1..bytes.len() / INTERLEAVED_BYTES {
                lo = mul(add(lo, decode(ptr)), step);
                hi = mul(add(hi, decode(ptr.add(BLOCK_BYTES))), step);
                ptr = ptr.add(INTERLEAVED_BYTES);
            }
            add(
                mul(add(lo, decode(ptr)), weights_high),
                mul(add(hi, decode(ptr.add(BLOCK_BYTES))), weights_low),
            )
        }
    };
    let [a0, a1, a2] = reduce(result.map(|v| _mm512_reduce_add_epi64(v) as u64));
    *h = [a0 | a1 << 44, a1 >> 20 | a2 << 24, a2 >> 40];
}
