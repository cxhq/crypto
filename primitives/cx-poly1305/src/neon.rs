//! Four interleaved Poly1305 lanes in radix 2^26.
//!
//! A lane advances by r^4 per group. The final weights r^4 through r
//! bring the four lanes back to the sequential accumulator.

use core::arch::aarch64::*;

use crate::vector::{join, powers4, split, MASK};

pub(crate) const BLOCK_BYTES: usize = 64;

type Limbs = [uint32x4_t; 5];
type Columns = [(uint64x2_t, uint64x2_t); 5];
type Packed = [uint32x4_t; 3];

#[inline(always)]
unsafe fn message(group: &[u8; BLOCK_BYTES]) -> Limbs {
    // SAFETY: NEON is enabled and group contains four complete blocks.
    unsafe {
        let [w0, w1, w2, w3] = words(group);
        let mask = vdupq_n_u32(MASK as u32);
        [
            vandq_u32(w0, mask),
            vandq_u32(vsriq_n_u32::<26>(vshlq_n_u32::<6>(w1), w0), mask),
            vandq_u32(vsriq_n_u32::<20>(vshlq_n_u32::<12>(w2), w1), mask),
            vandq_u32(vsriq_n_u32::<14>(vshlq_n_u32::<18>(w3), w2), mask),
            vorrq_u32(vshrq_n_u32::<8>(w3), vdupq_n_u32(1 << 24)),
        ]
    }
}

#[inline(always)]
fn five(x: uint32x4_t) -> uint32x4_t {
    // SAFETY: this module is compiled only when NEON is enabled.
    unsafe { vaddq_u32(x, vshlq_n_u32::<2>(x)) }
}

#[inline(always)]
fn columns<const FIRST: bool>(acc: Columns, a: Limbs, r: Limbs, s: [uint32x4_t; 4]) -> Columns {
    // SAFETY: NEON is enabled.
    unsafe {
        let column = |(lo, hi), w: Limbs| {
            let mut lo = if FIRST {
                vmull_u32(vget_low_u32(a[0]), vget_low_u32(w[0]))
            } else {
                vmlal_u32(lo, vget_low_u32(a[0]), vget_low_u32(w[0]))
            };
            let mut hi = if FIRST {
                vmull_high_u32(a[0], w[0])
            } else {
                vmlal_high_u32(hi, a[0], w[0])
            };
            for i in 1..5 {
                lo = vmlal_u32(lo, vget_low_u32(a[i]), vget_low_u32(w[i]));
                hi = vmlal_high_u32(hi, a[i], w[i]);
            }
            (lo, hi)
        };
        let [r0, r1, r2, r3, r4] = r;
        let [s1, s2, s3, s4] = s;
        [
            column(acc[0], [r0, s4, s3, s2, s1]),
            column(acc[1], [r1, r0, s4, s3, s2]),
            column(acc[2], [r2, r1, r0, s4, s3]),
            column(acc[3], [r3, r2, r1, r0, s4]),
            column(acc[4], [r4, r3, r2, r1, r0]),
        ]
    }
}

#[inline(always)]
fn pack(r: [u64; 5]) -> Packed {
    // SAFETY: the first load reads four of five words and the folded array contains four words.
    unsafe {
        let w = r.map(|v| v as u32);
        [
            vld1q_u32(w.as_ptr()),
            vdupq_n_u32(w[4]),
            vld1q_u32([w[1] * 5, w[2] * 5, w[3] * 5, w[4] * 5].as_ptr()),
        ]
    }
}

#[inline(always)]
fn reduce_columns(cols: Columns) -> Limbs {
    let lo = cols.map(|x| x.0);
    let hi = cols.map(|x| x.1);
    // SAFETY: NEON is enabled. With B = 2^26, eight products give columns below
    // (9B+256)*21B, or (9B+256)*5B in column four. The two carry chains
    // leave each limb below B+256, so narrowing preserves its value.
    unsafe {
        let reduce = |mut a, mut b, c, mut d, mut e| {
            let mask = vdupq_n_u64(MASK);
            b = vsraq_n_u64::<26>(b, a);
            e = vsraq_n_u64::<26>(e, d);
            let c = vsraq_n_u64::<26>(c, b);
            let wrap = vshrq_n_u64::<26>(e);
            a = vaddq_u64(vandq_u64(a, mask), vaddq_u64(wrap, vshlq_n_u64::<2>(wrap)));
            d = vsraq_n_u64::<26>(vandq_u64(d, mask), c);
            [
                vandq_u64(a, mask),
                vsraq_n_u64::<26>(vandq_u64(b, mask), a),
                vandq_u64(c, mask),
                vandq_u64(d, mask),
                vsraq_n_u64::<26>(vandq_u64(e, mask), d),
            ]
        };
        let lo = reduce(lo[0], lo[1], lo[2], lo[3], lo[4]);
        let hi = reduce(hi[0], hi[1], hi[2], hi[3], hi[4]);
        core::array::from_fn(|i| vmovn_high_u64(vmovn_u64(lo[i]), hi[i]))
    }
}

#[inline(always)]
fn weights(p: Packed) -> (Limbs, [uint32x4_t; 4]) {
    // SAFETY: NEON is enabled and all lane indices are in range.
    unsafe {
        let [a, e, f] = p;
        (
            [
                vdupq_laneq_u32::<0>(a),
                vdupq_laneq_u32::<1>(a),
                vdupq_laneq_u32::<2>(a),
                vdupq_laneq_u32::<3>(a),
                e,
            ],
            [
                vdupq_laneq_u32::<0>(f),
                vdupq_laneq_u32::<1>(f),
                vdupq_laneq_u32::<2>(f),
                vdupq_laneq_u32::<3>(f),
            ],
        )
    }
}

#[inline(always)]
unsafe fn batch<'a, const K: usize>(
    lanes: &mut Limbs,
    r4: [u64; 5],
    rest: &'a [[u8; BLOCK_BYTES]],
) -> &'a [[u8; BLOCK_BYTES]] {
    #[cfg(all(feature = "std", target_os = "linux"))]
    if neoverse::detected() {
        return neoverse::batch(lanes, r4, rest);
    }
    // SAFETY: the slice contains complete message groups and NEON is enabled.
    unsafe {
        // Sum K products with weights r^(4K) through r^4 before carrying.
        let powers = crate::vector::strides::<K>(r4);
        let coeff: [Packed; K] = core::array::from_fn(|i| pack(powers[K - 1 - i]));
        let (chunks, remaining) = rest.as_chunks::<K>();
        for chunk in chunks {
            let zero = [(vdupq_n_u64(0), vdupq_n_u64(0)); 5];
            let (r, s) = weights(coeff[0]);
            let mut d = columns::<true>(zero, *lanes, r, s);
            for i in 1..K {
                let (r, s) = weights(coeff[i]);
                d = columns::<false>(d, message(&chunk[i - 1]), r, s);
            }
            *lanes = reduce_columns(d);
            let m = message(&chunk[K - 1]);
            for j in 0..5 {
                lanes[j] = vaddq_u32(lanes[j], m[j]);
            }
        }
        remaining
    }
}

/// # Safety
/// NEON is enabled. `data` contains a whole number of 64-byte groups.
pub(crate) unsafe fn full_blocks(h: &mut [u64; 3], r: [u64; 2], data: &[u8]) {
    let (groups, tail) = data.as_chunks::<BLOCK_BYTES>();
    debug_assert!(tail.is_empty());
    let Some((first, rest)) = groups.split_first() else {
        return;
    };
    let powers = powers4(r);
    // SAFETY: all message loads use full groups, and NEON is enabled.
    unsafe {
        let r4 = powers[3].map(|x| vdupq_n_u32(x as u32));
        let fold = |r: Limbs| [five(r[1]), five(r[2]), five(r[3]), five(r[4])];
        let s4 = fold(r4);
        let zero = [(vdupq_n_u64(0), vdupq_n_u64(0)); 5];
        let mut lanes = message(first);
        for (limb, state) in lanes.iter_mut().zip(split(*h)) {
            *limb = vaddq_u32(*limb, vsetq_lane_u32::<0>(state as u32, vdupq_n_u32(0)));
        }
        let add_input = |lanes: &mut Limbs, input| {
            for (limb, input) in lanes.iter_mut().zip(input) {
                *limb = vaddq_u32(*limb, input);
            }
        };
        let tail = if groups.len() >= 48 {
            batch::<8>(&mut lanes, powers[3], rest)
        } else if rest.len() >= 2 {
            batch::<2>(&mut lanes, powers[3], rest)
        } else {
            rest
        };
        for group in tail {
            let cols = columns::<true>(zero, lanes, r4, s4);
            lanes = reduce_columns(cols);
            add_input(&mut lanes, message(group));
        }
        let weights = core::array::from_fn(|limb| {
            let words = [3, 2, 1, 0].map(|i| powers[i][limb] as u32);
            vld1q_u32(words.as_ptr())
        });
        let folded = fold(weights);
        let sum = columns::<true>(zero, lanes, weights, folded)
            .map(|(lo, hi)| vaddvq_u64(vaddq_u64(lo, hi)));
        *h = join(sum);
    }
}

#[cfg(all(feature = "std", target_os = "linux"))]
mod neoverse;

#[inline(always)]
unsafe fn words(group: &[u8; BLOCK_BYTES]) -> [uint32x4_t; 4] {
    // Keep byte loads explicit: LLVM can fold the transpose into a word load.
    // SAFETY: NEON is enabled and LD1 reads exactly one group using byte elements.
    unsafe {
        let (a, b, c, d);
        let input = group.as_ptr() as u64; // Widen the address on AArch64 ILP32.
        core::arch::asm!(
            "ld1 {{ v0.16b, v1.16b, v2.16b, v3.16b }}, [{input}]",
            input = in(reg) input,
            out("v0") a,
            out("v1") b,
            out("v2") c,
            out("v3") d,
            options(readonly, nostack, preserves_flags),
        );
        // Transpose the words so each lane holds one message block.
        let [a, b, c, d] = [a, b, c, d].map(|block| vreinterpretq_u32_u8(block));
        let transpose = |ab, cd| {
            let ab = vreinterpretq_u64_u32(ab);
            let cd = vreinterpretq_u64_u32(cd);
            (
                vreinterpretq_u32_u64(vzip1q_u64(ab, cd)),
                vreinterpretq_u32_u64(vzip2q_u64(ab, cd)),
            )
        };
        let (w0, w2) = transpose(vtrn1q_u32(a, b), vtrn1q_u32(c, d));
        let (w1, w3) = transpose(vtrn2q_u32(a, b), vtrn2q_u32(c, d));
        [w0, w1, w2, w3]
    }
}
