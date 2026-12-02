use core::arch::x86_64::*;

use crate::vector::{join, powers, split, MASK};

pub(crate) const BLOCK_BYTES: usize = 128;

#[inline]
pub(crate) fn is_available() -> bool {
    #[cfg(feature = "std")]
    {
        // Rust's AVX-512F target feature also enables AVX2, FMA, and F16C.
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma",
            target_feature = "f16c"
        ))
    }
}

type Lanes = [__m512i; 5];

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn message(ptr: *const u8, mask: __m512i, high_bit: __m512i) -> Lanes {
    let a = _mm512_loadu_si512(ptr.cast::<__m512i>());
    let b = _mm512_loadu_si512(ptr.add(64).cast::<__m512i>());
    // Each unpack interleaves the two inputs separately in each 128-bit half.
    // The resulting block order is 0, 4, 1, 5, 2, 6, 3, 7.
    let lo = _mm512_unpacklo_epi64(a, b);
    let hi = _mm512_unpackhi_epi64(a, b);
    [
        _mm512_and_si512(lo, mask),
        _mm512_and_si512(_mm512_srli_epi64::<26>(lo), mask),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64::<52>(lo), _mm512_slli_epi64::<12>(hi)),
            mask,
        ),
        _mm512_and_si512(_mm512_srli_epi64::<14>(hi), mask),
        _mm512_or_si512(_mm512_srli_epi64::<40>(hi), high_bit),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
fn five(x: __m512i) -> __m512i {
    _mm512_add_epi64(x, _mm512_slli_epi64::<2>(x))
}

#[target_feature(enable = "avx512f")]
#[inline]
fn folded(r: Lanes) -> [__m512i; 4] {
    let [_, r1, r2, r3, r4] = r;
    [five(r1), five(r2), five(r3), five(r4)]
}

#[target_feature(enable = "avx512f")]
#[inline]
fn mul(a: __m512i, b: __m512i) -> __m512i {
    // Keep this a single low-dword multiply even when LLVM cannot infer
    // the upper dword is zero at the head of the multiplication loop.
    let product;
    unsafe {
        core::arch::asm!(
            "vpmuludq {product}, {a}, {b}",
            product = lateout(zmm_reg) product,
            a = in(zmm_reg) a,
            b = in(zmm_reg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    product
}

#[target_feature(enable = "avx512f")]
#[inline]
fn multiply(a: Lanes, r: Lanes, s: [__m512i; 4], mask: __m512i) -> Lanes {
    let [a0, a1, a2, a3, a4] = a;
    let [r0, r1, r2, r3, r4] = r;
    let [s1, s2, s3, s4] = s;
    macro_rules! sum {
        ($r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr) => {{
            let p0 = mul(a0, $r0);
            let p1 = mul(a1, $r1);
            let p2 = mul(a2, $r2);
            let p3 = mul(a3, $r3);
            let p4 = mul(a4, $r4);
            _mm512_add_epi64(
                _mm512_add_epi64(_mm512_add_epi64(p0, p1), p2),
                _mm512_add_epi64(p3, p4),
            )
        }};
    }

    // With B = 2^26, input limbs are below 2B + 256, and r limbs are
    // below B. Each column has a coefficient sum at most 21, so d < 43B².
    let d0 = sum!(r0, s4, s3, s2, s1);
    let d1 = sum!(r1, r0, s4, s3, s2);
    let d2 = sum!(r2, r1, r0, s4, s3);
    let d3 = sum!(r3, r2, r1, r0, s4);
    let d4 = sum!(r4, r3, r2, r1, r0);

    // Start carries at d0 and d3 so the two chains overlap. The folded
    // carry into d0 is below 220B. The final additions into d1 and d4
    // leave those limbs below B + 256, ready for another message group.
    let d1 = _mm512_add_epi64(d1, _mm512_srli_epi64::<26>(d0));
    let d4 = _mm512_add_epi64(d4, _mm512_srli_epi64::<26>(d3));
    let d2 = _mm512_add_epi64(d2, _mm512_srli_epi64::<26>(d1));
    let d0 = _mm512_add_epi64(
        _mm512_and_si512(d0, mask),
        five(_mm512_srli_epi64::<26>(d4)),
    );
    let d3 = _mm512_add_epi64(_mm512_and_si512(d3, mask), _mm512_srli_epi64::<26>(d2));
    let d1 = _mm512_add_epi64(_mm512_and_si512(d1, mask), _mm512_srli_epi64::<26>(d0));
    let d4 = _mm512_add_epi64(_mm512_and_si512(d4, mask), _mm512_srli_epi64::<26>(d3));
    [
        _mm512_and_si512(d0, mask),
        d1,
        _mm512_and_si512(d2, mask),
        _mm512_and_si512(d3, mask),
        d4,
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
fn horizontal_sum(x: __m512i) -> u64 {
    _mm512_reduce_add_epi64(x) as u64
}

/// Processes a positive multiple of 128 bytes.
///
/// # Safety
/// `is_available()` must pass, the multiplier must be clamped, and h must be below 2^130.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn full_blocks(h: &mut [u64; 3], r: [u64; 2], bytes: &[u8]) {
    debug_assert!(!bytes.is_empty() && bytes.len().is_multiple_of(BLOCK_BYTES));
    let powers = powers::<8>(r);
    let mask = _mm512_set1_epi64(MASK as i64);
    let high_bit = _mm512_set1_epi64(1 << 24);

    let mut ptr = bytes.as_ptr();
    let end = ptr.add(bytes.len());
    let mut acc = message(ptr, mask, high_bit);
    let initial = split(*h);
    for i in 0..5 {
        acc[i] = _mm512_add_epi64(
            acc[i],
            _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, initial[i] as i64),
        );
    }
    ptr = ptr.add(BLOCK_BYTES);

    if ptr != end {
        let r = powers[7].map(|x| _mm512_set1_epi64(x as i64));
        let s = folded(r);
        loop {
            let product = multiply(acc, r, s, mask);
            let block = message(ptr, mask, high_bit);
            acc = core::array::from_fn(|i| _mm512_add_epi64(product[i], block[i]));
            ptr = ptr.add(BLOCK_BYTES);
            if ptr == end {
                break;
            }
        }
    }

    let r = core::array::from_fn(|i| {
        _mm512_set_epi64(
            powers[0][i] as i64,
            powers[4][i] as i64,
            powers[1][i] as i64,
            powers[5][i] as i64,
            powers[2][i] as i64,
            powers[6][i] as i64,
            powers[3][i] as i64,
            powers[7][i] as i64,
        )
    });
    let acc = multiply(acc, r, folded(r), mask);
    *h = join(core::array::from_fn(|i| horizontal_sum(acc[i])));
}
