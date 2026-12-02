//! Four interleaved Poly1305 lanes in radix 2^26.
//!
//! A lane advances by r^4 per group. The final weights r^4 through r
//! bring the four lanes back to the sequential accumulator.

use core::arch::aarch64::*;

use crate::vector::{join, powers, split, square, MASK};

pub(crate) const BLOCK_BYTES: usize = 64;

type Limbs = [uint32x4_t; 5];

#[inline(always)]
unsafe fn message(group: &[u8; BLOCK_BYTES]) -> Limbs {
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
fn multiply<const DOUBLE: bool>(
    a: Limbs,
    r: Limbs,
    s: [uint32x4_t; 4],
    b: Limbs,
    q: Limbs,
    t: [uint32x4_t; 4],
) -> Limbs {
    // SAFETY: this module is compiled only when NEON is enabled.
    unsafe {
        let [a0, a1, a2, a3, a4] = a;
        let [r0, r1, r2, r3, r4] = r;
        let [s1, s2, s3, s4] = s;
        let [b0, b1, b2, b3, b4] = b;
        let [q0, q1, q2, q3, q4] = q;
        let [t1, t2, t3, t4] = t;
        let column = |[r0, r1, r2, r3, r4]: Limbs, q: Limbs| {
            let mut lo = vmull_u32(vget_low_u32(a0), vget_low_u32(r0));
            let mut hi = vmull_high_u32(a0, r0);
            for (a, r) in [(a1, r1), (a2, r2), (a3, r3), (a4, r4)] {
                lo = vmlal_u32(lo, vget_low_u32(a), vget_low_u32(r));
                hi = vmlal_high_u32(hi, a, r);
            }
            if DOUBLE {
                let mut blo = vmull_u32(vget_low_u32(b0), vget_low_u32(q[0]));
                let mut bhi = vmull_high_u32(b0, q[0]);
                for (b, q) in [(b1, q[1]), (b2, q[2]), (b3, q[3]), (b4, q[4])] {
                    blo = vmlal_u32(blo, vget_low_u32(b), vget_low_u32(q));
                    bhi = vmlal_high_u32(bhi, b, q);
                }
                lo = vaddq_u64(lo, blo);
                hi = vaddq_u64(hi, bhi);
            }
            (
                vmovn_high_u64(vmovn_u64(lo), hi),
                vshrn_high_n_u64::<26>(vshrn_n_u64::<26>(lo), hi),
            )
        };

        // With B = 2^26, a < 2B + 256 and b < B per limb. The sum of
        // coefficients is at most 21, or 5 in column four. With two
        // products the respective bounds are 64B² and 16B².
        let [(d0, c0), (d1, c1), (d2, c2), (d3, c3), (d4, c4)] = [
            column([r0, s4, s3, s2, s1], [q0, t4, t3, t2, t1]),
            column([r1, r0, s4, s3, s2], [q1, q0, t4, t3, t2]),
            column([r2, r1, r0, s4, s3], [q2, q1, q0, t4, t3]),
            column([r3, r2, r1, r0, s4], [q3, q2, q1, q0, t4]),
            column([r4, r3, r2, r1, r0], [q4, q3, q2, q1, q0]),
        ];
        let mask = vdupq_n_u32(MASK as u32);
        let add_low = |d, c| vaddq_u32(vandq_u32(d, mask), c);
        // Split the two largest carries before adding them to avoid overflow.
        let (d0, d1, upper0, upper1) = if DOUBLE {
            (
                add_low(d0, five(vandq_u32(c4, mask))),
                add_low(d1, vandq_u32(c0, mask)),
                five(vshrq_n_u32::<26>(c4)),
                vshrq_n_u32::<26>(c0),
            )
        } else {
            (
                add_low(d0, five(c4)),
                add_low(d1, c0),
                vdupq_n_u32(0),
                vdupq_n_u32(0),
            )
        };
        let d2 = add_low(d2, c1);
        let d3 = add_low(d3, c2);
        let d4 = add_low(d4, c3);
        // After the second pass all limbs are below B + 256.
        [
            add_low(d0, five(vshrq_n_u32::<26>(d4))),
            add_low(d1, vsraq_n_u32::<26>(upper0, d0)),
            add_low(d2, vsraq_n_u32::<26>(upper1, d1)),
            add_low(d3, vshrq_n_u32::<26>(d2)),
            add_low(d4, vshrq_n_u32::<26>(d3)),
        ]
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
    let powers = powers::<4>(r);
    // SAFETY: all message loads use full groups, and NEON is enabled.
    unsafe {
        let r4 = powers[3].map(|x| vdupq_n_u32(x as u32));
        let fold = |r: Limbs| [five(r[1]), five(r[2]), five(r[3]), five(r[4])];
        let s4 = fold(r4);
        let mut lanes = message(first);
        for (limb, state) in lanes.iter_mut().zip(split(*h)) {
            *limb = vaddq_u32(*limb, vsetq_lane_u32::<0>(state as u32, vdupq_n_u32(0)));
        }
        let add_input = |lanes: &mut Limbs, input| {
            for (limb, input) in lanes.iter_mut().zip(input) {
                *limb = vaddq_u32(*limb, input);
            }
        };
        let mut tail = rest;
        if groups.len() >= 32 {
            let r8 = square(powers[3]).map(|x| vdupq_n_u32(x as u32));
            let s8 = fold(r8);
            let (pairs, remaining) = rest.as_chunks::<2>();
            // Advance eight blocks with one reduction, then add the next group.
            for [second, third] in pairs {
                lanes = multiply::<true>(lanes, r8, s8, message(second), r4, s4);
                add_input(&mut lanes, message(third));
            }
            tail = remaining;
        }
        for group in tail {
            lanes = multiply::<false>(lanes, r4, s4, lanes, r4, s4);
            add_input(&mut lanes, message(group));
        }
        let weights = core::array::from_fn(|limb| {
            let words = [3, 2, 1, 0].map(|i| powers[i][limb] as u32);
            vld1q_u32(words.as_ptr())
        });
        let folded = fold(weights);
        let sum = multiply::<false>(lanes, weights, folded, lanes, weights, folded)
            .map(|limb| u64::from(vaddvq_u32(limb)));
        *h = join(sum);
    }
}
