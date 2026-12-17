//! Four-word message products for Neoverse V1 and V2.
//!
//! Twelve-block batches reduced measured bulk latency on both cores.
//!
//! For each stride power p, tabulate p * 2^(32i) modulo 2^130-5 in radix
//! 2^26. Four message words then take twenty widening multiplies per lane.
//! The coefficient for the implicit bit at 128 is constant across chunks.

use super::{
    columns, message, pack, reduce_columns, weights, words, Columns, Limbs, BLOCK_BYTES, MASK,
};
use core::arch::aarch64::*;
use core::arch::asm;
use core::ffi::c_ulong;
use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[inline]
pub(super) fn detected() -> bool {
    static NEOVERSE: AtomicU8 = AtomicU8::new(0);
    match NEOVERSE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = is_v1_or_v2();
            NEOVERSE.store(if yes { 2 } else { 1 }, Relaxed);
            yes
        }
    }
}

fn is_v1_or_v2() -> bool {
    extern "C" {
        fn getauxval(kind: c_ulong) -> c_ulong;
    }
    const AT_HWCAP: c_ulong = 16;
    const HWCAP_CPUID: c_ulong = 1 << 11;
    // SAFETY: getauxval accepts any auxiliary vector key.
    if unsafe { getauxval(AT_HWCAP) } & HWCAP_CPUID == 0 {
        return false;
    }
    let midr: u64;
    // SAFETY: HWCAP_CPUID permits user-space reads of MIDR_EL1.
    unsafe { asm!("mrs {}, midr_el1", out(reg) midr, options(nomem, nostack, preserves_flags)) };
    let implementer = (midr >> 24) & 0xff;
    let part = (midr >> 4) & 0xfff;
    implementer == 0x41 && matches!(part, 0xd40 | 0xd4f)
}

// Multiply by 2^32 = 64 * 2^26, with (2^26)^5 = 5 modulo the prime.
fn shift_word(w: [u64; 5]) -> [u64; 5] {
    let v = [320 * w[4], 64 * w[0], 64 * w[1], 64 * w[2], 64 * w[3]];
    // One simultaneous carry suffices. The resulting digits are at most B+320.
    core::array::from_fn(|i| {
        (v[i] & MASK)
            + if i == 0 {
                5 * (v[4] >> 26)
            } else {
                v[i - 1] >> 26
            }
    })
}

#[derive(Clone, Copy)]
struct WordPower {
    limbs: [uint32x4_t; 5],
    high: [u64; 5],
}

impl WordPower {
    fn new(a: [u64; 5]) -> Self {
        let b = shift_word(a);
        let c = shift_word(b);
        let d = shift_word(c);
        let limbs = core::array::from_fn(|i| {
            let digits = [a[i] as u32, b[i] as u32, c[i] as u32, d[i] as u32];
            // SAFETY: NEON is enabled and digits contains exactly four words.
            unsafe { vld1q_u32(digits.as_ptr()) }
        });
        Self {
            limbs,
            high: shift_word(d),
        }
    }

    #[inline(always)]
    fn accumulate(&self, columns: &mut Columns, input: &[u8; BLOCK_BYTES]) {
        // SAFETY: words reads four complete blocks. Lane indices are constant and in range.
        unsafe {
            let w = words(input);
            for ((lo, hi), &p) in columns.iter_mut().zip(&self.limbs) {
                macro_rules! add_word {
                    ($i:literal) => {{
                        *lo = vmlal_laneq_u32::<$i>(*lo, vget_low_u32(w[$i]), p);
                        *hi = vmlal_high_laneq_u32::<$i>(*hi, w[$i], p);
                    }};
                }
                add_word!(0);
                add_word!(1);
                add_word!(2);
                add_word!(3);
            }
        }
    }
}

pub(super) fn batch<'a>(
    lanes: &mut Limbs,
    r4: [u64; 5],
    rest: &'a [[u8; BLOCK_BYTES]],
) -> &'a [[u8; BLOCK_BYTES]] {
    if rest.len() < 47 {
        return pairs(lanes, r4, rest);
    }
    if rest.len() >= 191 {
        word_batches::<8>(lanes, r4, rest)
    } else {
        word_batches::<3>(lanes, r4, rest)
    }
}

#[inline(always)]
fn word_batches<'a, const K: usize>(
    lanes: &mut Limbs,
    r4: [u64; 5],
    rest: &'a [[u8; BLOCK_BYTES]],
) -> &'a [[u8; BLOCK_BYTES]] {
    let powers = crate::vector::strides::<K>(r4);
    let (r, s) = weights(pack(powers[K - 1]));
    let coeff: [WordPower; K] = core::array::from_fn(|i| WordPower::new(powers[K - 1 - i]));
    let (chunks, remaining) = rest.as_chunks::<K>();
    // SAFETY: NEON is enabled. For B = 2^26 every shifted digit is at most B+320.
    // Seven raw groups contribute at most 28*(2^32-1)*(B+320) per column.
    // Including the lane product and high bits, each column is below 2^63.
    // After reduce_columns the limbs are below B+16384, leaving room for the next message.
    unsafe {
        let bias = core::array::from_fn(|i| {
            let sum = vdupq_n_u64(coeff[1..].iter().map(|p| p.high[i]).sum());
            (sum, sum)
        });
        for chunk in chunks {
            let mut d = columns::<false>(bias, *lanes, r, s);
            for (p, group) in coeff[1..].iter().zip(chunk) {
                p.accumulate(&mut d, group);
            }
            *lanes = reduce_columns(d);
            for (lane, m) in lanes.iter_mut().zip(message(&chunk[K - 1])) {
                *lane = vaddq_u32(*lane, m);
            }
        }
    }
    remaining
}

#[inline(always)]
fn square(a: [u64; 5]) -> [u64; 5] {
    let d = crate::vector::square_columns(a);
    // Two simultaneous carries bound each digit by 2^26+64.
    let carry = |v: [u64; 5]| {
        core::array::from_fn(|i| {
            (v[i] & MASK) + (v[(i + 4) % 5] >> 26) * if i == 0 { 5 } else { 1 }
        })
    };
    carry(carry(d))
}

#[inline(always)]
fn pairs<'a>(
    lanes: &mut Limbs,
    r4: [u64; 5],
    mut rest: &'a [[u8; BLOCK_BYTES]],
) -> &'a [[u8; BLOCK_BYTES]] {
    let (r, s) = weights(pack(r4));
    let (r8, s8) = weights(pack(square(r4)));
    // SAFETY: NEON is enabled and each input is a whole group.
    unsafe {
        let zero = [(vdupq_n_u64(0), vdupq_n_u64(0)); 5];
        let add = |lanes: &mut Limbs, columns, group| {
            *lanes = reduce_columns(columns);
            for (lane, m) in lanes.iter_mut().zip(message(group)) {
                *lane = vaddq_u32(*lane, m);
            }
        };
        if !rest.len().is_multiple_of(2) {
            let d = columns::<true>(zero, *lanes, r, s);
            add(lanes, d, &rest[0]);
            rest = &rest[1..];
        }
        let (pairs, tail) = rest.as_chunks::<2>();
        for pair in pairs {
            let d = columns::<true>(zero, *lanes, r8, s8);
            let d = columns::<false>(d, message(&pair[0]), r, s);
            add(lanes, d, &pair[1]);
        }
        tail
    }
}
