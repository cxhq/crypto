//! Scalar `Keccak-f[1600]`. Lane i stores the FIPS 202 word rotated right by `LANE_ROT[i]`.

use super::RC;

// Source lane and rho rotation in pi output order (FIPS 202, sections 3.2.2 and 3.2.3).
const PI_SOURCE: [usize; 25] = [
    0, 6, 12, 18, 24, 3, 9, 10, 16, 22, 1, 7, 13, 19, 20, 4, 5, 11, 17, 23, 2, 8, 14, 15, 21,
];
const RHO: [u32; 25] = [
    0, 44, 43, 21, 14, 28, 20, 3, 45, 61, 1, 6, 25, 8, 18, 27, 36, 10, 15, 56, 62, 55, 39, 41, 2,
];

// Each parity shares its offset with a lane in its column. Each theta correction
// shares its offset with either the left parity or the rotated right parity.
// This lets both reductions use EOR's rotated second operand.
const PARITY_ROT: [u32; 5] = [49, 2, 21, 41, 0];
const DELTA_ROT: [u32; 5] = [0, 22, 42, 21, 50];
const LANE_ROT: [u32; 25] = {
    let mut offsets = [0; 25];
    let mut i = 0;
    while i < 25 {
        offsets[i] = (DELTA_ROT[PI_SOURCE[i] % 5] + RHO[i]) % 64;
        i += 1;
    }
    offsets
};

#[inline(always)]
fn rotate_to(word: u64, from: u32, to: u32) -> u64 {
    word.rotate_left(from.wrapping_sub(to))
}

#[inline]
pub(super) fn permute(state: &mut [u64; 25]) {
    scalar(state, &[], 0);
}

#[cfg(all(
    target_pointer_width = "64",
    target_endian = "little",
    target_feature = "neon"
))]
#[inline]
pub(crate) fn absorb_blocks(state: &mut [u64; 25], blocks: &[u8], rate: usize) {
    if super::armv8::detected() {
        // SAFETY: NEON and SHA-3 are available and the caller supplies whole rate-byte blocks.
        unsafe { super::armv8::permute(state, blocks, rate) };
    } else {
        scalar(state, blocks, rate);
    }
}

// Empty input requests one permutation. Otherwise each full block precedes a permutation.
#[inline(never)]
fn scalar(state: &mut [u64; 25], mut blocks: &[u8], rate: usize) {
    debug_assert!(
        blocks.is_empty() || (matches!(rate, 72 | 136 | 168) && blocks.len() % rate == 0)
    );
    let mut a = *state;
    for (word, &offset) in a.iter_mut().zip(&LANE_ROT) {
        *word = word.rotate_right(offset);
    }
    loop {
        if !blocks.is_empty() {
            let (block, tail) = blocks.split_at(rate);
            blocks = tail;
            match rate {
                72 => absorb::<72>(&mut a, block),
                136 => absorb::<136>(&mut a, block),
                168 => absorb::<168>(&mut a, block),
                _ => unreachable!(),
            }
        }
        if !neoverse_rounds(&mut a) {
            for group in RC.chunks_exact(6) {
                round(&mut a, group[0]);
                round(&mut a, group[1]);
                round(&mut a, group[2]);
                round(&mut a, group[3]);
                round(&mut a, group[4]);
                round(&mut a, group[5]);
            }
        }
        if blocks.is_empty() {
            break;
        }
    }
    for ((dst, &word), &offset) in state.iter_mut().zip(&a).zip(&LANE_ROT) {
        *dst = word.rotate_left(offset);
    }
}

#[inline(always)]
fn round(a: &mut [u64; 25], rc: u64) {
    let c: [u64; 5] = core::array::from_fn(|x| {
        let term = |i: usize| rotate_to(a[i], LANE_ROT[i], PARITY_ROT[x]);
        term(x) ^ term(x + 5) ^ term(x + 10) ^ term(x + 15) ^ term(x + 20)
    });
    let d: [u64; 5] = core::array::from_fn(|x| {
        let (left, right) = ((x + 4) % 5, (x + 1) % 5);
        rotate_to(c[left], PARITY_ROT[left], DELTA_ROT[x])
            ^ rotate_to(c[right], PARITY_ROT[right] + 1, DELTA_ROT[x])
    });
    let input = *a;
    row::<0>(a, &input, &d);
    row::<5>(a, &input, &d);
    row::<10>(a, &input, &d);
    row::<15>(a, &input, &d);
    row::<20>(a, &input, &d);
    a[0] ^= rc.rotate_right(LANE_ROT[0]);
}

#[inline(always)]
fn row<const BASE: usize>(a: &mut [u64; 25], input: &[u64; 25], d: &[u64; 5]) {
    // Applying theta in d's orientation leaves rho implicit in the new lane offset.
    let b: [u64; 5] = core::array::from_fn(|x| {
        let i = PI_SOURCE[BASE + x];
        d[i % 5] ^ rotate_to(input[i], LANE_ROT[i], DELTA_ROT[i % 5])
    });
    for x in 0..5 {
        let (x1, x2) = ((x + 1) % 5, (x + 2) % 5);
        let (r0, r1, r2) = (LANE_ROT[BASE + x], LANE_ROT[BASE + x1], LANE_ROT[BASE + x2]);
        // BIC aligns x+1 with x+2. EOR aligns their mask with x.
        let mask = b[x2] & !rotate_to(b[x1], r1, r2);
        a[BASE + x] = b[x] ^ rotate_to(mask, r2, r0);
    }
}

#[inline(always)]
fn absorb<const RATE: usize>(a: &mut [u64; 25], block: &[u8]) {
    let block: &[u8; RATE] = block.try_into().unwrap();
    for ((word, &rot), bytes) in a.iter_mut().zip(&LANE_ROT).zip(block.chunks_exact(8)) {
        *word ^= u64::from_le_bytes(bytes.try_into().unwrap()).rotate_right(rot);
    }
}

#[inline(always)]
fn neoverse_rounds(_lanes: &mut [u64; 25]) -> bool {
    #[cfg(all(
        feature = "std",
        target_os = "linux",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if neoverse::detected() {
        neoverse::rounds(_lanes);
        return true;
    }
    false
}

#[cfg(all(
    feature = "std",
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little",
    target_feature = "neon"
))]
mod neoverse;
