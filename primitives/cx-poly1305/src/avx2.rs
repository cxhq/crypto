#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::vector::{join, powers4, split, MASK};

pub(crate) const BLOCK_BYTES: usize = 64;

#[inline]
pub(crate) fn is_available() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

type Lanes = [__m256i; 5];

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn message(ptr: *const u8, mask: __m256i, high_bit: __m256i) -> Lanes {
    // SAFETY: the caller supplies a full 64-byte group, with no alignment requirement.
    let (a, b) = unsafe {
        (
            _mm256_loadu_si256(ptr.cast()),
            _mm256_loadu_si256(ptr.add(32).cast()),
        )
    };
    // Each unpack interleaves the two inputs separately in each 128-bit half.
    // The resulting block order is 0, 2, 1, 3.
    let lo = _mm256_unpacklo_epi64(a, b);
    let hi = _mm256_unpackhi_epi64(a, b);
    [
        _mm256_and_si256(lo, mask),
        _mm256_and_si256(_mm256_srli_epi64::<26>(lo), mask),
        _mm256_and_si256(
            _mm256_or_si256(_mm256_srli_epi64::<52>(lo), _mm256_slli_epi64::<12>(hi)),
            mask,
        ),
        _mm256_and_si256(_mm256_srli_epi64::<14>(hi), mask),
        _mm256_or_si256(_mm256_srli_epi64::<40>(hi), high_bit),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
fn five(x: __m256i) -> __m256i {
    _mm256_add_epi64(x, _mm256_slli_epi64::<2>(x))
}

#[target_feature(enable = "avx2")]
#[inline]
fn folded(r: Lanes) -> [__m256i; 4] {
    let [_, r1, r2, r3, r4] = r;
    [five(r1), five(r2), five(r3), five(r4)]
}

#[target_feature(enable = "avx2")]
#[inline]
fn mul(a: __m256i, b: __m256i) -> __m256i {
    // Keep this a single low-dword multiply even when LLVM cannot infer
    // the upper dword is zero at the head of the multiplication loop.
    let product;
    // SAFETY: AVX2 is enabled and all operands are registers.
    unsafe {
        core::arch::asm!(
            "vpmuludq {product}, {a}, {b}",
            product = lateout(ymm_reg) product,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    product
}

#[target_feature(enable = "avx2")]
#[inline]
fn columns(a: Lanes, r: Lanes, s: [__m256i; 4]) -> Lanes {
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
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_add_epi64(p0, p1), p2),
                _mm256_add_epi64(p3, p4),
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

    [d0, d1, d2, d3, d4]
}

#[target_feature(enable = "avx2")]
#[inline]
fn reduce([d0, d1, d2, d3, d4]: Lanes, mask: __m256i) -> Lanes {
    // At most (5B+256)*21B enters each column for B=2^26, or (5B+256)*5B
    // in column four. The split carry chains leave each output below B+256.
    let d1 = _mm256_add_epi64(d1, _mm256_srli_epi64::<26>(d0));
    let d4 = _mm256_add_epi64(d4, _mm256_srli_epi64::<26>(d3));
    let d2 = _mm256_add_epi64(d2, _mm256_srli_epi64::<26>(d1));
    let d0 = _mm256_add_epi64(
        _mm256_and_si256(d0, mask),
        five(_mm256_srli_epi64::<26>(d4)),
    );
    let d3 = _mm256_add_epi64(_mm256_and_si256(d3, mask), _mm256_srli_epi64::<26>(d2));
    let d1 = _mm256_add_epi64(_mm256_and_si256(d1, mask), _mm256_srli_epi64::<26>(d0));
    let d4 = _mm256_add_epi64(_mm256_and_si256(d4, mask), _mm256_srli_epi64::<26>(d3));
    [
        _mm256_and_si256(d0, mask),
        d1,
        _mm256_and_si256(d2, mask),
        _mm256_and_si256(d3, mask),
        d4,
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
fn horizontal_sum(x: __m256i) -> u64 {
    let x = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    let x = _mm_add_epi64(x, _mm_srli_si128::<8>(x));
    // Extract by storing the low 64 bits, including on 32-bit x86.
    let mut lo = 0u64;
    // SAFETY: lo supplies the eight writable bytes of the low lane.
    unsafe { _mm_storel_epi64((&mut lo as *mut u64).cast(), x) };
    lo
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[repr(C, align(32))]
struct Factors {
    // The assembly addresses these coefficient vectors at 32-byte strides.
    r: Lanes,
    folded: [__m256i; 4],
    mask: __m256i,
    high_bit: __m256i,
}

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn groups(acc: &mut Lanes, factors: &Factors, data: *const u8, count: usize) {
    // The five columns are accumulated by input limb. Each vector
    // register holds four independent polynomial chains.
    // SAFETY: count is positive and data spans count complete groups.
    // The state supplies five writable vectors and the table is 32-byte aligned.
    unsafe {
        core::arch::asm!(
            "vmovdqu ymm0, [{acc} + 0]",
            "vmovdqu ymm1, [{acc} + 32]",
            "vmovdqu ymm2, [{acc} + 64]",
            "vmovdqu ymm3, [{acc} + 96]",
            "vmovdqu ymm4, [{acc} + 128]",
            "vmovdqa ymm15, [{factors} + {mask}]",
            "2:",
            "vpmuludq ymm5, ymm0, [{factors} + 0]",
            "vpmuludq ymm6, ymm0, [{factors} + 32]",
            "vpmuludq ymm7, ymm0, [{factors} + 64]",
            "vpmuludq ymm8, ymm0, [{factors} + 96]",
            "vpmuludq ymm9, ymm0, [{factors} + 128]",
            "vpmuludq ymm10, ymm1, [{factors} + 256]",
            "vpmuludq ymm11, ymm1, [{factors} + 0]",
            "vpmuludq ymm12, ymm1, [{factors} + 32]",
            "vpmuludq ymm13, ymm1, [{factors} + 64]",
            "vpmuludq ymm14, ymm1, [{factors} + 96]",
            "vpaddq ymm5, ymm5, ymm10",
            "vpaddq ymm6, ymm6, ymm11",
            "vpaddq ymm7, ymm7, ymm12",
            "vpaddq ymm8, ymm8, ymm13",
            "vpaddq ymm9, ymm9, ymm14",
            "vmovdqu ymm0, [{data}]",
            "vmovdqu ymm1, [{data} + 32]",
            "vpmuludq ymm10, ymm2, [{factors} + 224]",
            "vpmuludq ymm11, ymm2, [{factors} + 256]",
            "vpmuludq ymm12, ymm2, [{factors} + 0]",
            "vpmuludq ymm13, ymm2, [{factors} + 32]",
            "vpmuludq ymm14, ymm2, [{factors} + 64]",
            "vpaddq ymm5, ymm5, ymm10",
            "vpaddq ymm6, ymm6, ymm11",
            "vpaddq ymm7, ymm7, ymm12",
            "vpaddq ymm8, ymm8, ymm13",
            "vpaddq ymm9, ymm9, ymm14",
            "vpmuludq ymm10, ymm3, [{factors} + 192]",
            "vpmuludq ymm11, ymm3, [{factors} + 224]",
            "vpmuludq ymm12, ymm3, [{factors} + 256]",
            "vpmuludq ymm13, ymm3, [{factors} + 0]",
            "vpmuludq ymm14, ymm3, [{factors} + 32]",
            "vpaddq ymm5, ymm5, ymm10",
            "vpaddq ymm6, ymm6, ymm11",
            "vpaddq ymm7, ymm7, ymm12",
            "vpaddq ymm8, ymm8, ymm13",
            "vpaddq ymm9, ymm9, ymm14",
            "vpmuludq ymm10, ymm4, [{factors} + 160]",
            "vpmuludq ymm11, ymm4, [{factors} + 192]",
            "vpmuludq ymm12, ymm4, [{factors} + 224]",
            "vpmuludq ymm13, ymm4, [{factors} + 256]",
            "vpmuludq ymm14, ymm4, [{factors} + 0]",
            "vpaddq ymm5, ymm5, ymm10",
            "vpaddq ymm6, ymm6, ymm11",
            "vpaddq ymm7, ymm7, ymm12",
            "vpaddq ymm8, ymm8, ymm13",
            "vpaddq ymm9, ymm9, ymm14",

            // Fold the columns modulo 2^130 - 5 and carry in two chains.
            "vpsrlq ymm10, ymm5, 26",
            "vpsrlq ymm11, ymm8, 26",
            "vpaddq ymm6, ymm6, ymm10",
            "vpaddq ymm9, ymm9, ymm11",
            "vpunpcklqdq ymm2, ymm0, ymm1",
            "vpunpckhqdq ymm3, ymm0, ymm1",
            "vpsrlq ymm10, ymm6, 26",
            "vpsrlq ymm11, ymm9, 26",
            "vpaddq ymm7, ymm7, ymm10",
            "vpsllq ymm10, ymm11, 2",
            "vpand ymm5, ymm5, ymm15",
            "vpaddq ymm11, ymm11, ymm10",
            "vpaddq ymm5, ymm5, ymm11",
            "vpsrlq ymm10, ymm7, 26",
            "vpand ymm8, ymm8, ymm15",
            "vpaddq ymm8, ymm8, ymm10",
            "vpsrlq ymm11, ymm5, 26",
            "vpsrlq ymm10, ymm8, 26",
            "vpand ymm6, ymm6, ymm15",
            "vpand ymm9, ymm9, ymm15",
            "vpaddq ymm6, ymm6, ymm11",
            "vpaddq ymm9, ymm9, ymm10",
            "vpand ymm5, ymm5, ymm15",
            "vpand ymm7, ymm7, ymm15",
            "vpand ymm8, ymm8, ymm15",
            "vpand ymm10, ymm2, ymm15",
            "vpsrlq ymm11, ymm2, 26",
            "vpsrlq ymm12, ymm2, 52",
            "vpsllq ymm13, ymm3, 12",
            "vpor ymm12, ymm12, ymm13",
            "vpsrlq ymm13, ymm3, 14",
            "vpsrlq ymm14, ymm3, 40",
            "vpand ymm11, ymm11, ymm15",
            "vpand ymm12, ymm12, ymm15",
            "vpand ymm13, ymm13, ymm15",
            "vpor ymm14, ymm14, [{factors} + {high_bit}]",
            "vpaddq ymm0, ymm5, ymm10",
            "vpaddq ymm1, ymm6, ymm11",
            "vpaddq ymm2, ymm7, ymm12",
            "vpaddq ymm3, ymm8, ymm13",
            "vpaddq ymm4, ymm9, ymm14",
            "add {data}, 64",
            "dec {count}",
            "jnz 2b",
            "vmovdqu [{acc} + 0], ymm0",
            "vmovdqu [{acc} + 32], ymm1",
            "vmovdqu [{acc} + 64], ymm2",
            "vmovdqu [{acc} + 96], ymm3",
            "vmovdqu [{acc} + 128], ymm4",
            acc = in(reg) acc.as_mut_ptr(),
            factors = in(reg) factors,
            mask = const core::mem::offset_of!(Factors, mask),
            high_bit = const core::mem::offset_of!(Factors, high_bit),
            data = inout(reg) data => _,
            count = inout(reg) count => _,
            out("ymm0") _,
            out("ymm1") _,
            out("ymm2") _,
            out("ymm3") _,
            out("ymm4") _,
            out("ymm5") _,
            out("ymm6") _,
            out("ymm7") _,
            out("ymm8") _,
            out("ymm9") _,
            out("ymm10") _,
            out("ymm11") _,
            out("ymm12") _,
            out("ymm13") _,
            out("ymm14") _,
            out("ymm15") _,
            options(nostack),
        );
    }
}

/// Processes a positive multiple of 64 bytes. Requires AVX2, a clamped
/// multiplier, and an accumulator below 2^130.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn full_blocks(h: &mut [u64; 3], r: [u64; 2], bytes: &[u8]) {
    // SAFETY: AVX2 is enabled. The first, batched and trailing reads each cover whole groups.
    unsafe {
        debug_assert!(!bytes.is_empty() && bytes.len().is_multiple_of(BLOCK_BYTES));
        let powers = powers4(r);
        let mask = _mm256_set1_epi64x(MASK as i64);
        let high_bit = _mm256_set1_epi64x(1 << 24);

        let mut ptr = bytes.as_ptr();
        let end = ptr.add(bytes.len());
        let mut acc = message(ptr, mask, high_bit);
        let initial = split(*h);
        for i in 0..5 {
            acc[i] = _mm256_add_epi64(acc[i], _mm256_set_epi64x(0, 0, 0, initial[i] as i64));
        }
        ptr = ptr.add(BLOCK_BYTES);

        if ptr != end {
            let r = powers[3].map(|x| _mm256_set1_epi64x(x as i64));
            let s = folded(r);
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            if bytes.len() >= 8192 {
                let [_, r8, r12, r16] = crate::vector::strides::<4>(powers[3]);
                let weights = |w: [u64; 5]| {
                    let r = w.map(|x| _mm256_set1_epi64x(x as i64));
                    (r, folded(r))
                };
                let (r8, s8) = weights(r8);
                let (r12, s12) = weights(r12);
                let (r16, s16) = weights(r16);
                let groups = (bytes.len() / BLOCK_BYTES - 1) / 4;
                for _ in 0..groups {
                    // Advance sixteen blocks before carrying the five columns.
                    let a = columns(acc, r16, s16);
                    let b = columns(message(ptr, mask, high_bit), r12, s12);
                    let c = columns(message(ptr.add(BLOCK_BYTES), mask, high_bit), r8, s8);
                    let d = columns(message(ptr.add(2 * BLOCK_BYTES), mask, high_bit), r, s);
                    let reduced = reduce(
                        core::array::from_fn(|i| {
                            _mm256_add_epi64(
                                _mm256_add_epi64(a[i], b[i]),
                                _mm256_add_epi64(c[i], d[i]),
                            )
                        }),
                        mask,
                    );
                    let next = message(ptr.add(3 * BLOCK_BYTES), mask, high_bit);
                    acc = core::array::from_fn(|i| _mm256_add_epi64(reduced[i], next[i]));
                    ptr = ptr.add(4 * BLOCK_BYTES);
                }
            }
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            if ptr != end {
                let table = Factors {
                    r,
                    folded: s,
                    mask,
                    high_bit,
                };
                let remaining = end.offset_from(ptr) as usize / BLOCK_BYTES;
                groups(&mut acc, &table, ptr, remaining);
            }
            #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64")))]
            while ptr != end {
                let product = reduce(columns(acc, r, s), mask);
                let block = message(ptr, mask, high_bit);
                acc = core::array::from_fn(|i| _mm256_add_epi64(product[i], block[i]));
                ptr = ptr.add(BLOCK_BYTES);
            }
        }

        let r = core::array::from_fn(|i| {
            _mm256_set_epi64x(
                powers[0][i] as i64,
                powers[2][i] as i64,
                powers[1][i] as i64,
                powers[3][i] as i64,
            )
        });
        let acc = columns(acc, r, folded(r));
        *h = join(core::array::from_fn(|i| horizontal_sum(acc[i])));
    }
}
