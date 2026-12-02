use crate::BLOCK_LEN;

const WIDTH: u32 = 65;
const MASK: u128 = (1 << WIDTH) - 1;

/// Processes whole blocks, or one partial block with its delimiter already inserted.
#[inline(never)]
pub(crate) fn blocks(h: &mut [u64; 3], r: [u64; 2], data: &[u8], final_block: bool) {
    debug_assert!(data.len().is_multiple_of(BLOCK_LEN));
    debug_assert!(!final_block || data.len() == BLOCK_LEN);

    let (mut h0, mut h1) = split(join(h[0], h[1]), h[2]);
    // The clamp clears bit 64 and bits 60–63. After splitting at bit 65,
    // the two key limbs are below 2^60 and 2^59, respectively.
    let r0 = r[0];
    let r1 = r[1] >> 1;
    let f1 = r1.wrapping_mul(5);
    let high_bit = u64::from(!final_block);
    // Both limbs are below 2^65. The fold is added to the low limb
    // and the carry to the high limb when processing the next block.
    let mut fold = 0;
    let mut carry = 0;

    for block in data.as_chunks::<BLOCK_LEN>().0 {
        let (m0, m1) = split(u128::from_le_bytes(*block), high_bit);
        let a0 = h0.wrapping_add(m0).wrapping_add(u128::from(fold));
        let a1 = h1.wrapping_add(m1).wrapping_add(u128::from(carry));

        // (2^65)^2 is congruent to five. With W = 2^64, a0 < 5W
        // and a1 < 7W/2. Thus d0 < 55W^2/64 and d1 < 3W^2/8.
        let d0 = a0
            .wrapping_mul(u128::from(r0))
            .wrapping_add(a1.wrapping_mul(u128::from(f1)));
        let d1 = a0
            .wrapping_mul(u128::from(r1))
            .wrapping_add(a1.wrapping_mul(u128::from(r0)));

        // These are below 15W/16 and 55W/128, respectively.
        fold = ((d1 >> WIDTH) as u64).wrapping_mul(5);
        carry = (d0 >> WIDTH) as u64;
        h0 = d0 & MASK;
        h1 = d1 & MASK;
    }

    h0 = h0.wrapping_add(u128::from(fold));
    h1 = h1.wrapping_add(u128::from(carry)).wrapping_add(h0 >> WIDTH);
    // If h1 crosses the radix boundary, its remainder is at most
    // carry, leaving room to add five to the low 128 bits.
    let fold = (h1 >> WIDTH).wrapping_mul(5);
    let low = ((h0 & MASK) | (h1 << WIDTH)).wrapping_add(fold);
    *h = [low as u64, (low >> 64) as u64, ((h1 >> 63) as u64) & 3];
}

pub(crate) fn tag(h: [u64; 3], s: u128) -> [u8; 16] {
    let [h0, h1, h2] = h;
    let low = join(h0, h1);
    // h >= 2^130 - 5 exactly when adding five carries into bit 130.
    let (_, carry) = low.overflowing_add(5);
    let reduce = h2.wrapping_add(u64::from(carry)) >> 2;
    low.wrapping_add(u128::from(reduce.wrapping_mul(5)))
        .wrapping_add(s)
        .to_le_bytes()
}

#[inline]
fn join(low: u64, high: u64) -> u128 {
    u128::from(low) | (u128::from(high) << 64)
}

#[inline]
fn split(low: u128, high: u64) -> (u128, u128) {
    (low & MASK, (low >> WIDTH) | (u128::from(high) << 63))
}
