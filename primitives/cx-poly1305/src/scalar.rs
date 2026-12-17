use crate::BLOCK_LEN;

#[cfg(cx_poly1305_thumbv7m)]
mod thumbv7m;
#[cfg(cx_poly1305_thumbv7m)]
use thumbv7m::{product, times_five};

#[cfg(not(any(
    cx_poly1305_thumbv7m,
    all(target_arch = "riscv32", not(target_feature = "m"))
)))]
#[inline(always)]
fn product(a: u128, b: u64) -> u128 {
    a.wrapping_mul(u128::from(b))
}

#[cfg(all(target_arch = "riscv32", not(target_feature = "m")))]
use software_product as product;

// Without M, the compiler's multiply helper can stop early. Consume all
// 64 bits from the top, doubling the partial product before each addition.
#[cfg(any(test, all(target_arch = "riscv32", not(target_feature = "m"))))]
#[inline(never)]
fn software_product(a: u128, mut b: u64) -> u128 {
    let mut acc = 0;
    for _ in 0..64 {
        let mask = 0u128.wrapping_sub(u128::from(b >> 63));
        acc = add(acc << 1, a & mask);
        b <<= 1;
    }
    acc
}

#[cfg(not(cx_poly1305_thumbv7m))]
#[inline(always)]
fn times_five(x: u64) -> u64 {
    x.wrapping_mul(5)
}

const WIDTH: u32 = 65;
const MASK: u128 = (1 << WIDTH) - 1;

#[inline(always)]
fn add(a: u128, b: u128) -> u128 {
    add3(a, b, 0)
}

#[inline(always)]
fn add3(a: u128, b: u128, c: u128) -> u128 {
    if !cfg!(target_arch = "riscv32") {
        return a.wrapping_add(b).wrapping_add(c);
    }

    // On RV32, LLVM can branch on the carry out of a 64-bit sum. Add the
    // low half a word at a time. Each sum, including carry, fits in 34 bits.
    #[inline(always)]
    fn word(a: u128, b: u128, c: u128, shift: u32) -> u64 {
        let x = u64::from((a >> shift) as u32);
        let y = u64::from((b >> shift) as u32);
        let z = u64::from((c >> shift) as u32);
        x.wrapping_add(y).wrapping_add(z)
    }
    let lo = word(a, b, c, 0);
    let mid = word(a, b, c, 32).wrapping_add(lo >> 32);
    let high = ((a >> 64) as u64)
        .wrapping_add((b >> 64) as u64)
        .wrapping_add((c >> 64) as u64)
        .wrapping_add(mid >> 32);
    join(u64::from(lo as u32) | (mid << 32), high)
}

/// Processes whole blocks, or one partial block with its delimiter already inserted.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), inline(always))]
#[cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64")),
    inline(never)
)]
pub(crate) fn blocks(h: &mut [u64; 3], r: [u64; 2], data: &[u8], final_block: bool) {
    debug_assert!(data.len().is_multiple_of(BLOCK_LEN));
    debug_assert!(!final_block || data.len() == BLOCK_LEN);

    let (mut h0, mut h1) = split(join(h[0], h[1]), h[2]);
    // The clamp clears bit 64 and bits 60–63. After splitting at bit 65,
    // the two key limbs are below 2^60 and 2^59, respectively.
    let r0 = r[0];
    let r1 = r[1] >> 1;
    let f1 = times_five(r1);
    let high_bit = u64::from(!final_block);
    // Both limbs are below 2^65. The fold is added to the low limb
    // and the carry to the high limb when processing the next block.
    let mut fold = 0;
    let mut carry = 0;

    let mut absorb = |block: &[u8; BLOCK_LEN]| {
        let (m0, m1) = split(u128::from_le_bytes(*block), high_bit);
        let a0 = add3(h0, m0, u128::from(fold));
        let a1 = add3(h1, m1, u128::from(carry));

        // (2^65)^2 is congruent to five. With W = 2^64, a0 < 5W
        // and a1 < 7W/2. Thus d0 < 55W^2/64 and d1 < 3W^2/8.
        let d0 = add(product(a0, r0), product(a1, f1));
        let d1 = add(product(a0, r1), product(a1, r0));

        // These are below 15W/16 and 55W/128, respectively.
        fold = times_five((d1 >> WIDTH) as u64);
        carry = (d0 >> WIDTH) as u64;
        h0 = d0 & MASK;
        h1 = d1 & MASK;
    };
    let blocks = data.as_chunks::<BLOCK_LEN>().0.iter();
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let mut blocks = blocks;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    if let Some(first) = blocks.next() {
        // With an empty accumulator, the first block needs no incoming carries.
        absorb(first);
    }
    for block in blocks {
        absorb(block);
    }

    h0 = add(h0, u128::from(fold));
    h1 = add(h1, u128::from(carry));
    h1 = add(h1, h0 >> WIDTH);
    // If h1 crosses the radix boundary, its remainder is at most
    // carry, leaving room to add five to the low 128 bits.
    let fold = u128::from(times_five((h1 >> WIDTH) as u64));
    let low = add((h0 & MASK) | (h1 << WIDTH), fold);
    *h = [low as u64, (low >> 64) as u64, ((h1 >> 63) as u64) & 3];
}

pub(crate) fn tag(h: [u64; 3], s: u128) -> [u8; 16] {
    let [h0, h1, h2] = h;
    let low = join(h0, h1);
    // h >= 2^130 - 5 exactly when adding five carries into bit 130.
    let carry = if cfg!(target_arch = "arm") {
        // On baseline Thumb a boolean overflow can compile to branches.
        // Adding five wraps exactly when the top bit goes from one to zero.
        ((low & !low.wrapping_add(5)) >> 127) as u64
    } else {
        u64::from(low.overflowing_add(5).1)
    };
    let reduce = h2.wrapping_add(carry) >> 2;
    add3(low, u128::from(times_five(reduce)), s).to_le_bytes()
}

#[inline]
fn join(low: u64, high: u64) -> u128 {
    u128::from(low) | (u128::from(high) << 64)
}

#[inline]
fn split(low: u128, high: u64) -> (u128, u128) {
    (low & MASK, (low >> WIDTH) | (u128::from(high) << 63))
}

#[test]
fn software_product_matches_wrapping_mul() {
    for a in [0, 1, MASK, (5 << 64) - 1, u128::MAX] {
        for b in [0, 1, 1 << 31, 1 << 32, 1 << 63, u64::MAX / 3, u64::MAX] {
            assert_eq!(software_product(a, b), a.wrapping_mul(u128::from(b)));
        }
    }
}
