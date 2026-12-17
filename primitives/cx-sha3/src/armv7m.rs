//! SHA-3 sponge and `Keccak-f[1600]` for 32-bit M-profile Arm with Thumb-2 (ARMv7-M, ARMv8-M
//! Mainline).
//!
//! The state is bit-interleaved: a lane is two 32-bit words, its even bits and its odd bits,
//! so a 64-bit rotation is two 32-bit rotations. Lane (x, y) keeps its even word at index
//! `10 * (3 * x % 5) + y` and its odd word five places later: the five words of a column half
//! are adjacent and the θ parities load them with one `ldm`. Input is interleaved as it is
//! absorbed and output as it is squeezed, so only the rate lanes pay for the conversion.

#[cfg(cx_sha3_thumb2)]
use core::arch::asm;

/// ι constants, interleaved: even word then odd word of each round.
#[rustfmt::skip]
static RC: [u32; 48] = [
    0x00000001, 0x00000000, 0x00000000, 0x00000089, 0x00000000, 0x8000008b,
    0x00000000, 0x80008080, 0x00000001, 0x0000008b, 0x00000001, 0x00008000,
    0x00000001, 0x80008088, 0x00000001, 0x80000082, 0x00000000, 0x0000000b,
    0x00000000, 0x0000000a, 0x00000001, 0x00008082, 0x00000000, 0x00008003,
    0x00000001, 0x0000808b, 0x00000001, 0x8000000b, 0x00000001, 0x8000008a,
    0x00000001, 0x80000081, 0x00000000, 0x80000081, 0x00000000, 0x80000008,
    0x00000000, 0x00000083, 0x00000000, 0x80008003, 0x00000001, 0x80008088,
    0x00000000, 0x80000088, 0x00000001, 0x00008000, 0x00000000, 0x80008082,
];

/// The first RATE bytes of the state hold the input and output lanes.
#[derive(Clone)]
pub(crate) struct Sponge<const RATE: usize> {
    state: [u32; 50],
    pos: usize,
}

#[cfg(feature = "erase")]
impl<const RATE: usize> Drop for Sponge<RATE> {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.state.erase();
        self.pos.erase();
    }
}

impl<const RATE: usize> Sponge<RATE> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            state: [0; 50],
            pos: 0,
        }
    }

    #[inline]
    pub(crate) fn absorb(&mut self, mut data: &[u8]) {
        if self.pos != 0 {
            let take = data.len().min(RATE - self.pos);
            xor_bytes(&mut self.state, self.pos, &data[..take]);
            self.pos += take;
            if self.pos < RATE {
                return;
            }
            permute(&mut self.state);
            data = &data[take..];
        }

        let (blocks, tail) = data.split_at(data.len() / RATE * RATE);
        for block in blocks.chunks_exact(RATE) {
            xor_lanes(&mut self.state, 0, block);
            permute(&mut self.state);
        }
        xor_bytes(&mut self.state, 0, tail);
        self.pos = tail.len();
    }

    #[inline]
    pub(crate) fn pad(&mut self, domain: u8) {
        let (even, odd) = nibbles(domain);
        let (i, shift) = (word(self.pos / 8), 4 * (self.pos % 8));
        self.state[i] ^= even << shift;
        self.state[i + 5] ^= odd << shift;
        // Bit 63 of the last rate lane.
        self.state[word(RATE / 8 - 1) + 5] ^= 1 << 31;
        permute(&mut self.state);
    }

    #[inline]
    pub(crate) fn squeeze(&mut self, out: &mut [u8]) {
        for (i, block) in out.chunks_mut(RATE).enumerate() {
            if i != 0 {
                permute(&mut self.state);
            }
            let (lanes, tail) = block.split_at_mut(block.len() / 8 * 8);
            if !lanes.is_empty() {
                copy_lanes(&self.state, lanes);
            }
            if !tail.is_empty() {
                let last = lane(&self.state, lanes.len() / 8).to_le_bytes();
                tail.copy_from_slice(&last[..tail.len()]);
            }
        }
    }
}

/// Index of the even word of lane `5 * y + x`: `10 * (3 * x % 5) + y`.
#[rustfmt::skip]
static WORD: [u8; 25] = [
    0, 30, 10, 40, 20, 1, 31, 11, 41, 21, 2, 32, 12, 42, 22, 3, 33, 13, 43, 23, 4, 34, 14, 44, 24,
];

#[inline(always)]
fn word(lane: usize) -> usize {
    usize::from(WORD[lane])
}

/// Even bits of `x` to the low half, odd bits to the high half (Hacker's Delight 7-2).
#[cfg(test)]
fn unshuffle(mut x: u32) -> u32 {
    let mut t = (x ^ (x >> 1)) & 0x2222_2222;
    x ^= t ^ (t << 1);
    t = (x ^ (x >> 2)) & 0x0c0c_0c0c;
    x ^= t ^ (t << 2);
    t = (x ^ (x >> 4)) & 0x00f0_00f0;
    x ^= t ^ (t << 4);
    t = (x ^ (x >> 8)) & 0x0000_ff00;
    x ^ t ^ (t << 8)
}

/// Odd-numbered bits from the high half, even-numbered from the low half: the inverse.
#[inline(always)]
fn shuffle(mut x: u32) -> u32 {
    let mut t = (x ^ (x >> 8)) & 0x0000_ff00;
    x ^= t ^ (t << 8);
    t = (x ^ (x >> 4)) & 0x00f0_00f0;
    x ^= t ^ (t << 4);
    t = (x ^ (x >> 2)) & 0x0c0c_0c0c;
    x ^= t ^ (t << 2);
    t = (x ^ (x >> 1)) & 0x2222_2222;
    x ^ t ^ (t << 1)
}

#[cfg(test)]
fn xor_lane(a: &mut [u32; 50], i: usize, lane: u64) {
    let (lo, hi) = (unshuffle(lane as u32), unshuffle((lane >> 32) as u32));
    a[word(i)] ^= (lo & 0xffff) | (hi << 16);
    a[word(i) + 5] ^= (lo >> 16) | (hi & 0xffff_0000);
}

#[inline(always)]
fn lane(a: &[u32; 50], i: usize) -> u64 {
    let (even, odd) = (a[word(i)], a[word(i) + 5]);
    let lo = shuffle((even & 0xffff) | (odd << 16));
    let hi = shuffle((even >> 16) | (odd & 0xffff_0000));
    u64::from(lo) | u64::from(hi) << 32
}

/// XOR `data` into the state bytes starting at `pos`.
#[inline]
fn xor_bytes(a: &mut [u32; 50], mut pos: usize, mut data: &[u8]) {
    if pos % 8 != 0 {
        let (head, rest) = data.split_at(data.len().min(8 - pos % 8));
        xor_part(a, pos, head);
        pos += head.len();
        data = rest;
    }
    let (lanes, tail) = data.split_at(data.len() / 8 * 8);
    if !lanes.is_empty() {
        xor_lanes(a, pos / 8, lanes);
    }
    if !tail.is_empty() {
        xor_part(a, pos + lanes.len(), tail);
    }
}

/// XOR `data`, which ends within the lane of byte `pos`, into the state from `pos` on.
// Byte by byte: a one-byte update costs a few instructions, not a lane conversion.
#[inline]
fn xor_part(a: &mut [u32; 50], pos: usize, data: &[u8]) {
    let (mut even, mut odd) = (0, 0);
    for (shift, &byte) in (4 * (pos % 8)..).step_by(4).zip(data) {
        let (e, o) = nibbles(byte);
        even |= e << shift;
        odd |= o << shift;
    }
    a[word(pos / 8)] ^= even;
    a[word(pos / 8) + 5] ^= odd;
}

/// The even bits and the odd bits of a byte.
#[inline(always)]
fn nibbles(byte: u8) -> (u32, u32) {
    let pack = |x: u32| {
        let x = (x | x >> 1) & 0x33;
        (x | x >> 2) & 0x0f
    };
    let b = u32::from(byte);
    (pack(b & 0x55), pack(b >> 1 & 0x55))
}

/// Host model of the lane loop below.
#[cfg(not(cx_sha3_thumb2))]
fn xor_lanes(a: &mut [u32; 50], first: usize, data: &[u8]) {
    for (i, bytes) in (first..).zip(data.chunks_exact(8)) {
        xor_lane(a, i, u64::from_le_bytes(bytes.try_into().unwrap()));
    }
}

/// Host model of the lane loop below.
#[cfg(not(cx_sha3_thumb2))]
fn copy_lanes(a: &[u32; 50], out: &mut [u8]) {
    for (i, dst) in out.chunks_exact_mut(8).enumerate() {
        dst.copy_from_slice(&lane(a, i).to_le_bytes());
    }
}

/// XOR the lanes of `data`, a nonzero multiple of 8 bytes, into the state from lane `first` on.
// The two halves run their swaps in step: a shifted-operand result is ready a cycle late.
#[cfg(cx_sha3_thumb2)]
#[inline(never)]
fn xor_lanes(a: &mut [u32; 50], first: usize, data: &[u8]) {
    debug_assert!(!data.is_empty() && data.len() % 8 == 0 && first + data.len() / 8 <= 25);
    let data = data.as_ptr_range();
    // SAFETY: the loop updates the state words of lanes `first..first + data.len() / 8`, which
    // the caller keeps below 25. It reads `data` in words only when it is 4-byte aligned and in
    // bytes otherwise, so it is safe where unaligned access traps. Every register it uses is an
    // operand, and it does not touch the stack.
    unsafe {
        asm!(
            "lsls r2, r1, #30; bne 4f",
            ".balign 4",
            "3:",
            "ldr r2, [r1], #4; ldr r3, [r1], #4; ldrb r12, [lr], #1; eor.w r4, r2, r2, lsr #1",
            "eor.w r5, r3, r3, lsr #1; and.w r4, r4, #0x22222222; and.w r5, r5, #0x22222222; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #1; eor.w r3, r3, r5, lsl #1; eor.w r4, r2, r2, lsr #2",
            "eor.w r5, r3, r3, lsr #2; and.w r4, r4, #0x0c0c0c0c; and.w r5, r5, #0x0c0c0c0c; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #2; eor.w r3, r3, r5, lsl #2; eor.w r4, r2, r2, lsr #4",
            "eor.w r5, r3, r3, lsr #4; and.w r4, r4, #0x00f000f0; and.w r5, r5, #0x00f000f0; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #4; eor.w r3, r3, r5, lsl #4; eor.w r4, r2, r2, lsr #8",
            "eor.w r5, r3, r3, lsr #8; and.w r4, r4, #0x0000ff00; and.w r5, r5, #0x0000ff00; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #8; eor.w r3, r3, r5, lsl #8; add.w r12, r0, r12, lsl #2",
            "lsrs r4, r2, #16; bfi r2, r3, #16, #16; bfi r3, r4, #0, #16; ldr.w r4, [r12]",
            "ldr.w r5, [r12, #20]; eors r2, r4; eors r3, r5; str.w r2, [r12]; str.w r3, [r12, #20]",
            "cmp r1, r8; bne 3b; b 5f",
            // Bytes, for data that is not 4-byte aligned.
            ".balign 4",
            "4:",
            "ldrb r2, [r1]; ldrb r4, [r1, #1]; ldrb r5, [r1, #2]; orr.w r2, r2, r4, lsl #8",
            "ldrb r4, [r1, #3]; orr.w r2, r2, r5, lsl #16; ldrb r3, [r1, #4]; ldrb r5, [r1, #5]",
            "orr.w r2, r2, r4, lsl #24; ldrb r4, [r1, #6]; orr.w r3, r3, r5, lsl #8; ldrb r5, [r1, #7]",
            "orr.w r3, r3, r4, lsl #16; adds r1, #8; orr.w r3, r3, r5, lsl #24; ldrb r12, [lr], #1",
            "eor.w r4, r2, r2, lsr #1; eor.w r5, r3, r3, lsr #1; and.w r4, r4, #0x22222222",
            "and.w r5, r5, #0x22222222; eors r2, r4; eors r3, r5; eor.w r2, r2, r4, lsl #1",
            "eor.w r3, r3, r5, lsl #1; eor.w r4, r2, r2, lsr #2; eor.w r5, r3, r3, lsr #2",
            "and.w r4, r4, #0x0c0c0c0c; and.w r5, r5, #0x0c0c0c0c; eors r2, r4; eors r3, r5",
            "eor.w r2, r2, r4, lsl #2; eor.w r3, r3, r5, lsl #2; eor.w r4, r2, r2, lsr #4",
            "eor.w r5, r3, r3, lsr #4; and.w r4, r4, #0x00f000f0; and.w r5, r5, #0x00f000f0; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #4; eor.w r3, r3, r5, lsl #4; eor.w r4, r2, r2, lsr #8",
            "eor.w r5, r3, r3, lsr #8; and.w r4, r4, #0x0000ff00; and.w r5, r5, #0x0000ff00; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #8; eor.w r3, r3, r5, lsl #8; add.w r12, r0, r12, lsl #2",
            "lsrs r4, r2, #16; bfi r2, r3, #16, #16; bfi r3, r4, #0, #16; ldr.w r4, [r12]",
            "ldr.w r5, [r12, #20]; eors r2, r4; eors r3, r5; str.w r2, [r12]; str.w r3, [r12, #20]",
            "cmp r1, r8; bne 4b",
            "5:",
            in("r0") a.as_mut_ptr(),
            inout("r1") data.start => _,
            in("r8") data.end,
            inout("lr") WORD.as_ptr().add(first) => _,
            out("r2") _,
            out("r3") _,
            out("r4") _,
            out("r5") _,
            out("r12") _,
            options(nostack),
        );
    }
}

/// Write lanes 0, 1, ... to `out`, a nonzero multiple of 8 bytes.
#[cfg(cx_sha3_thumb2)]
#[inline(never)]
fn copy_lanes(a: &[u32; 50], out: &mut [u8]) {
    debug_assert!(!out.is_empty() && out.len() % 8 == 0 && out.len() <= 200);
    // One borrow for both ends: a second `as_mut_ptr` would invalidate the first pointer.
    let out = out.as_mut_ptr_range();
    // SAFETY: the loop reads the state words of lanes `0..out.len() / 8`, at most 25. It writes
    // `out` in words only when it is 4-byte aligned and in bytes otherwise. Every register it
    // uses is an operand, and it does not touch the stack.
    unsafe {
        asm!(
            "lsls r2, r1, #30; bne 4f",
            ".balign 4",
            "3:",
            "ldrb r12, [lr], #1; add.w r12, r0, r12, lsl #2; ldr.w r2, [r12]; ldr.w r3, [r12, #20]",
            "lsrs r4, r2, #16; bfi r2, r3, #16, #16; bfi r3, r4, #0, #16; eor.w r4, r2, r2, lsr #8",
            "eor.w r5, r3, r3, lsr #8; and.w r4, r4, #0x0000ff00; and.w r5, r5, #0x0000ff00; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #8; eor.w r3, r3, r5, lsl #8; eor.w r4, r2, r2, lsr #4",
            "eor.w r5, r3, r3, lsr #4; and.w r4, r4, #0x00f000f0; and.w r5, r5, #0x00f000f0; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #4; eor.w r3, r3, r5, lsl #4; eor.w r4, r2, r2, lsr #2",
            "eor.w r5, r3, r3, lsr #2; and.w r4, r4, #0x0c0c0c0c; and.w r5, r5, #0x0c0c0c0c; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #2; eor.w r3, r3, r5, lsl #2; eor.w r4, r2, r2, lsr #1",
            "eor.w r5, r3, r3, lsr #1; and.w r4, r4, #0x22222222; and.w r5, r5, #0x22222222; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #1; eor.w r3, r3, r5, lsl #1; str r2, [r1], #4",
            "str r3, [r1], #4; cmp r1, r8; bne 3b; b 5f",
            // Bytes, for output that is not 4-byte aligned.
            ".balign 4",
            "4:",
            "ldrb r12, [lr], #1; add.w r12, r0, r12, lsl #2; ldr.w r2, [r12]; ldr.w r3, [r12, #20]",
            "lsrs r4, r2, #16; bfi r2, r3, #16, #16; bfi r3, r4, #0, #16; eor.w r4, r2, r2, lsr #8",
            "eor.w r5, r3, r3, lsr #8; and.w r4, r4, #0x0000ff00; and.w r5, r5, #0x0000ff00; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #8; eor.w r3, r3, r5, lsl #8; eor.w r4, r2, r2, lsr #4",
            "eor.w r5, r3, r3, lsr #4; and.w r4, r4, #0x00f000f0; and.w r5, r5, #0x00f000f0; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #4; eor.w r3, r3, r5, lsl #4; eor.w r4, r2, r2, lsr #2",
            "eor.w r5, r3, r3, lsr #2; and.w r4, r4, #0x0c0c0c0c; and.w r5, r5, #0x0c0c0c0c; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #2; eor.w r3, r3, r5, lsl #2; eor.w r4, r2, r2, lsr #1",
            "eor.w r5, r3, r3, lsr #1; and.w r4, r4, #0x22222222; and.w r5, r5, #0x22222222; eors r2, r4",
            "eors r3, r5; eor.w r2, r2, r4, lsl #1; eor.w r3, r3, r5, lsl #1; strb r2, [r1]",
            "lsrs r4, r2, #8; strb r4, [r1, #1]; lsrs r4, r2, #16; strb r4, [r1, #2]; lsrs r4, r2, #24",
            "strb r4, [r1, #3]; strb r3, [r1, #4]; lsrs r4, r3, #8; strb r4, [r1, #5]; lsrs r4, r3, #16",
            "strb r4, [r1, #6]; lsrs r4, r3, #24; strb r4, [r1, #7]; adds r1, #8; cmp r1, r8; bne 4b",
            "5:",
            in("r0") a.as_ptr(),
            inout("r1") out.start => _,
            in("r8") out.end,
            inout("lr") WORD.as_ptr() => _,
            out("r2") _,
            out("r3") _,
            out("r4") _,
            out("r5") _,
            out("r12") _,
            options(nostack),
        );
    }
}

/// Host model of the kernel, for the tests below.
#[cfg(not(cx_sha3_thumb2))]
fn permute(a: &mut [u32; 50]) {
    let mut plain = core::array::from_fn(|i| lane(a, i));
    crate::keccak::f1600(&mut plain);
    *a = [0; 50];
    for (i, &lane) in plain.iter().enumerate() {
        xor_lane(a, i, lane);
    }
}

/// `Keccak-f[1600]` on the interleaved state.
///
/// The working state lives in the stack frame, where every load and store is a 16-bit
/// sp-relative instruction: round 0 reads the caller's state and writes frame buffer E, rounds
/// 1 to 22 alternate between E and A, round 23 writes the result back. Per round: ten column
/// parities, then ten half rows of θ, ρ, π and χ on r0-r5, with eight of the ten θ words D in
/// registers (seven in the first and last rounds, where r6 points at the state).
///
/// The text is generated. Rows are woven: the next half row's first loads sit between the χ
/// outputs of the current one and r0-r5 rotate roles, so that every load and store has a
/// 16-bit neighbour. Where code and data share a bus, each fetch and each access is a cycle.
///
/// Stack: 488 bytes (a 456-byte frame and r4-r11) that the compiler does not see, so
/// stack-usage tools report this function 488 bytes short. All fourteen general registers are
/// in use, r7 included: inside the kernel r7 is not a frame pointer, and an unwinder that
/// interrupts it cannot walk past this frame. Doing without r7 costs a θ register: 2.7 to 3.0%
/// more cycles on the Cortex-M33.
#[cfg(cx_sha3_thumb2)]
#[inline(never)]
fn permute(a: &mut [u32; 50]) {
    // SAFETY: the code reads and writes the 50 state words, 48 constants and its own 456-byte
    // frame, all word-aligned and at or above sp. It saves r4-r11 itself (LLVM reserves r6 and
    // r7, so they cannot be declared) and restores sp. No branch or address depends on the state.
    unsafe {
        asm!(
            "push {{r4-r11}}; sub sp, #456; str r0, [sp, #448]; str r1, [sp, #440]; adds r1, #176",
            "str r1, [sp, #444]; mov r6, r0",
            // Round 0: state to E.
            "mov r5, r6; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r8, r0, r2",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r11, r0, r2",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r9, r0, r2",
            "eor.w r1, r11, r9; str r1, [sp, #412]; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w r10, r0, r2; eor.w r7, r8, r10, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r12, r0, r2; eor.w r1, r10, r12; str r1, [sp, #428]",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r10, r0, r2",
            "eor.w r9, r9, r10, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w lr, r0, r2; eor.w r1, r10, lr; str r1, [sp, #404]; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r10, r0, r2; eor.w r12, r12, r10, ror #31",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eors r0, r2; eor.w r10, r10, r0",
            "eor.w r11, r0, r11, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "ldr r1, [r6, #124]; eors r0, r4; ldr r3, [r6, #0]; eors r0, r2; ldr r4, [r6, #68]",
            "eor.w lr, lr, r0, ror #31; eor.w r8, r0, r8; str r9, [sp, #424]; ldr r9, [sp, #428]",
            "ldr r2, [r6, #192]; eors r1, r7; ldr r5, [r6, #96]; eor.w r3, r3, r12; eor.w r4, r4, r10",
            "eor.w r2, r2, r9; eor.w r5, r5, r11; ror.w r1, r1, #10; ror.w r4, r4, #10; ror.w r2, r2, #21",
            "ror.w r5, r5, #25; bic.w r0, r3, r5; eors r0, r2; str r0, [sp, #360]; bic.w r0, r1, r3",
            "eors r0, r5; str r0, [sp, #280]; ldr r0, [r6, #132]; bics r5, r2; eors r5, r4",
            "str r5, [sp, #240]; ldr r5, [r6, #180]; bics r2, r4; eors r2, r1; str r2, [sp, #320]",
            "ldr r2, [sp, #440]; bics r4, r1; ldr r2, [r2, #0]; eors r4, r3; eors r4, r2",
            "str r4, [sp, #200]; ldr r2, [r6, #104]; ldr r1, [r6, #8]; eors r0, r7; ldr r3, [r6, #56]",
            "eor.w r5, r5, r9; eor.w r2, r2, r8; eor.w r1, r1, r12; eor.w r3, r3, lr; ror.w r0, r0, #10",
            "ror.w r5, r5, #18; ror.w r2, r2, #22; ror.w r1, r1, #31; ror.w r3, r3, #2",
            "str r11, [sp, #432]; ldr r11, [sp, #404]; bic.w r4, r1, r2; eors r4, r5; str r4, [sp, #224]",
            "bic.w r4, r0, r1; eors r4, r2; str r4, [sp, #344]; ldr r4, [r6, #136]; bics r2, r5",
            "eors r2, r3; str r2, [sp, #304]; ldr r2, [r6, #40]; bics r5, r3; eors r5, r0",
            "str r5, [sp, #384]; ldr r5, [r6, #184]; bics r3, r0; eors r3, r1; str r3, [sp, #264]",
            "ldr r0, [r6, #108]; eors r4, r7; ldr r1, [r6, #32]; eor.w r2, r2, lr; eor.w r5, r5, r9",
            "eor.w r0, r0, r8; eor.w r1, r1, r11; ror.w r4, r4, #31; ror.w r2, r2, #1; ror.w r5, r5, #4",
            "ror.w r0, r0, #12; ror.w r1, r1, #11; ldr r9, [sp, #424]; bic.w r3, r0, r5; eors r3, r2",
            "str r3, [sp, #216]; bic.w r3, r1, r0; eors r3, r5; str r3, [sp, #336]; ldr r3, [r6, #120]",
            "bics r5, r2; eors r5, r4; str r5, [sp, #296]; ldr r5, [r6, #64]; bics r2, r4; eors r2, r1",
            "str r2, [sp, #376]; ldr r2, [r6, #168]; bics r4, r1; eors r4, r0; str r4, [sp, #256]",
            "ldr r1, [r6, #112]; eors r3, r7; ldr r0, [r6, #36]; eor.w r5, r5, r10; eor.w r2, r2, r9",
            "eor.w r1, r1, r8; eor.w r0, r0, r11; ror.w r5, r5, #29; ror.w r2, r2, #20; ror.w r1, r1, #28",
            "ror.w r0, r0, #23; bic.w r4, r2, r5; eors r4, r3; str r4, [sp, #228]; bic.w r4, r1, r2",
            "eors r4, r5; str r4, [sp, #348]; ldr r4, [r6, #128]; bics r5, r3; eors r5, r0",
            "str r5, [sp, #308]; ldr r5, [r6, #100]; bics r3, r0; eors r3, r1; str r3, [sp, #388]",
            "ldr r3, [r6, #4]; bics r0, r1; eors r0, r2; str r0, [sp, #268]; ldr r1, [r6, #72]",
            "eors r4, r7; ldr r2, [r6, #176]; eor.w r5, r5, r8; eor.w r3, r3, r12; eor.w r1, r1, r10",
            "eor.w r2, r2, r9; ror.w r4, r4, #27; ror.w r5, r5, #18; ror.w r3, r3, #14; ror.w r1, r1, #24",
            "ror.w r2, r2, #4; ldr r7, [sp, #412]; bic.w r0, r4, r3; eors r0, r5; str r0, [sp, #212]",
            "bic.w r0, r1, r4; eors r0, r3; str r0, [sp, #332]; ldr r0, [r6, #144]; bics r3, r5",
            "eors r3, r2; str r3, [sp, #292]; ldr r3, [r6, #20]; bics r5, r2; eors r5, r1",
            "str r5, [sp, #372]; ldr r5, [r6, #48]; bics r2, r1; eors r2, r4; str r2, [sp, #252]",
            "ldr r1, [r6, #172]; eors r0, r7; ldr r4, [r6, #116]; eor.w r3, r3, r11; eor.w r5, r5, lr",
            "eor.w r1, r1, r9; eor.w r4, r4, r8; ror.w r0, r0, #10; ror.w r5, r5, #11; ror.w r1, r1, #22",
            "ror.w r4, r4, #25; ldr r8, [sp, #432]; bic.w r2, r3, r4; eors r2, r1; str r2, [sp, #380]",
            "bic.w r2, r0, r3; eors r2, r4; str r2, [sp, #300]; ldr r2, [r6, #156]; bics r4, r1",
            "eors r4, r5; str r4, [sp, #260]; ldr r4, [r6, #60]; bics r1, r5; eors r1, r0",
            "str r1, [sp, #340]; ldr r1, [sp, #440]; bics r5, r0; ldr r1, [r1, #4]; eors r5, r3",
            "eors r5, r1; str r5, [sp, #220]; ldr r1, [r6, #164]; ldr r0, [r6, #88]; eors r2, r7",
            "ldr r3, [r6, #12]; eor.w r4, r4, r10; eor.w r1, r1, r9; eor.w r0, r0, r8; eor.w r3, r3, r12",
            "ror.w r2, r2, #31; ror.w r4, r4, #1; ror.w r1, r1, #5; ror.w r0, r0, #13; ror.w r3, r3, #12",
            "bic.w r5, r0, r1; eors r5, r4; str r5, [sp, #236]; bic.w r5, r3, r0; eors r5, r1",
            "str r5, [sp, #356]; ldr r5, [r6, #152]; bics r1, r4; eors r1, r2; str r1, [sp, #316]",
            "ldr r1, [r6, #160]; bics r4, r2; eors r4, r3; str r4, [sp, #396]; ldr r4, [r6, #84]",
            "bics r2, r3; eors r2, r0; str r2, [sp, #276]; ldr r3, [r6, #28]; eors r5, r7",
            "ldr r0, [r6, #76]; eor.w r1, r1, r9; eor.w r4, r4, r8; eor.w r3, r3, r11; eor.w r0, r0, r10",
            "ror.w r5, r5, #9; ror.w r1, r1, #18; ror.w r4, r4, #22; ror.w r3, r3, #30; ror.w r0, r0, #1",
            "ldr r10, [sp, #428]; bic.w r2, r3, r4; eors r2, r1; str r2, [sp, #204]; bic.w r2, r5, r3",
            "eors r2, r4; str r2, [sp, #324]; ldr r2, [r6, #140]; bics r4, r1; eors r4, r0",
            "str r4, [sp, #284]; ldr r4, [r6, #44]; bics r1, r0; eors r1, r5; str r1, [sp, #364]",
            "ldr r1, [r6, #188]; bics r0, r5; eors r0, r3; str r0, [sp, #244]; ldr r5, [r6, #92]",
            "eors r2, r7; ldr r3, [r6, #16]; eor.w r4, r4, lr; eor.w r1, r1, r10; eor.w r5, r5, r8",
            "eor.w r3, r3, r12; ror.w r2, r2, #31; ror.w r4, r4, #29; ror.w r1, r1, #19",
            "ror.w r5, r5, #28; ror.w r3, r3, #23; bic.w r0, r1, r4; eors r0, r2; str r0, [sp, #208]",
            "bic.w r0, r5, r1; eors r0, r4; str r0, [sp, #328]; ldr r0, [r6, #148]; bics r4, r2",
            "eors r4, r3; str r4, [sp, #288]; ldr r4, [r6, #80]; bics r2, r3; eors r2, r5",
            "str r2, [sp, #368]; ldr r2, [r6, #24]; bics r3, r5; eors r3, r1; str r3, [sp, #248]",
            "ldr r5, [r6, #52]; eors r0, r7; ldr r1, [r6, #196]; eor.w r4, r4, r8; eor.w r2, r2, r11",
            "eor.w r5, r5, lr; eor.w r1, r1, r10; ror.w r0, r0, #27; ror.w r4, r4, #19; ror.w r2, r2, #14",
            "ror.w r5, r5, #25; ror.w r1, r1, #4; bic.w r3, r0, r2; eors r3, r4; str r3, [sp, #232]",
            "bic.w r3, r5, r0; eors r3, r2; str r3, [sp, #352]; bics r2, r4; eors r2, r1",
            "str r2, [sp, #312]; bics r4, r1; eors r4, r5; str r4, [sp, #392]; bics r1, r5; eors r1, r0",
            "str r1, [sp, #272]",
            ".balign 4",
            "2:",
            // Odd round: E to A.
            "add r5, sp, #200; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w lr, r0, r2; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r12, r0, r2; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r9, r0, r2; eor.w r1, r12, r9; str r1, [sp, #412]; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r7, r0, r2; eor.w r6, lr, r7, ror #31; ldm r5!, {{r0-r4}}",
            "eors r0, r1; eors r2, r3; eors r0, r4; eor.w r8, r0, r2; eor.w r7, r7, r8",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r11, r0, r2",
            "eor.w r1, r9, r11, ror #31; str r1, [sp, #424]; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w r10, r0, r2; eor.w r9, r11, r10; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r11, r0, r2; eor.w r8, r8, r11, ror #31; ldm r5!, {{r0-r4}}",
            "eors r0, r1; eors r2, r3; eors r0, r4; eors r0, r2; eor.w r11, r11, r0",
            "eor.w r12, r0, r12, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "ldr r1, [sp, #324]; eors r0, r4; ldr r3, [sp, #392]; eors r0, r2; ldr r4, [sp, #200]",
            "eor.w r10, r10, r0, ror #31; eor.w lr, r0, lr; ldr r2, [sp, #268]; eors r1, r6",
            "ldr r5, [sp, #296]; eors r3, r7; eor.w r4, r4, r8; eor.w r2, r2, r11; eor.w r5, r5, r12",
            "ror.w r1, r1, #10; ror.w r3, r3, #21; ror.w r2, r2, #10; ror.w r5, r5, #25; bic.w r0, r4, r5",
            "eors r0, r3; str r0, [sp, #160]; bic.w r0, r1, r4; eors r0, r5; str r0, [sp, #80]",
            "ldr r0, [sp, #380]; bics r5, r3; eors r5, r2; str r5, [sp, #40]; ldr r5, [sp, #332]",
            "bics r3, r2; eors r3, r1; str r3, [sp, #120]; ldr r3, [sp, #440]; bics r2, r1",
            "ldr r3, [r3, #8]; eors r2, r4; eors r2, r3; str r2, [sp, #0]; ldr r3, [sp, #304]",
            "ldr r1, [sp, #208]; eors r0, r7; ldr r4, [sp, #256]; eors r5, r6; eor.w r3, r3, lr",
            "eor.w r1, r1, r8; eor.w r4, r4, r10; ror.w r0, r0, #18; ror.w r5, r5, #10; ror.w r3, r3, #22",
            "ror.w r1, r1, #31; ror.w r4, r4, #2; bic.w r2, r1, r3; eors r2, r0; str r2, [sp, #24]",
            "bic.w r2, r5, r1; eors r2, r3; str r2, [sp, #144]; ldr r2, [sp, #384]; bics r3, r0",
            "eors r3, r4; str r3, [sp, #104]; ldr r3, [sp, #336]; bics r0, r4; eors r0, r5",
            "str r0, [sp, #184]; ldr r0, [sp, #240]; bics r4, r5; eors r4, r1; str r4, [sp, #64]",
            "ldr r5, [sp, #308]; eors r2, r7; ldr r1, [sp, #232]; eors r3, r6; eor.w r0, r0, r10",
            "eor.w r5, r5, lr; eor.w r1, r1, r9; ror.w r2, r2, #4; ror.w r3, r3, #31; ror.w r0, r0, #1",
            "ror.w r5, r5, #12; ror.w r1, r1, #11; str r6, [sp, #408]; ldr r6, [sp, #412]",
            "bic.w r4, r5, r2; eors r4, r0; str r4, [sp, #16]; bic.w r4, r1, r5; eors r4, r2",
            "str r4, [sp, #136]; ldr r4, [sp, #348]; bics r2, r0; eors r2, r3; str r2, [sp, #96]",
            "ldr r2, [sp, #396]; bics r0, r3; eors r0, r1; str r0, [sp, #176]; ldr r0, [sp, #280]",
            "bics r3, r1; eors r3, r5; str r3, [sp, #56]; ldr r1, [sp, #224]; eors r4, r6",
            "ldr r5, [sp, #252]; eors r2, r7; eor.w r0, r0, r12; eor.w r1, r1, r9; eor.w r5, r5, r10",
            "ror.w r4, r4, #27; ror.w r2, r2, #4; ror.w r0, r0, #19; ror.w r1, r1, #14; ror.w r5, r5, #25",
            "bic.w r3, r4, r1; eors r3, r0; str r3, [sp, #32]; bic.w r3, r5, r4; eors r3, r1",
            "str r3, [sp, #152]; ldr r3, [sp, #340]; bics r1, r0; eors r1, r2; str r1, [sp, #112]",
            "ldr r1, [sp, #388]; bics r0, r2; eors r0, r5; str r0, [sp, #192]; ldr r0, [sp, #244]",
            "bics r2, r5; eors r2, r4; str r2, [sp, #72]; ldr r5, [sp, #292]; eors r3, r6",
            "ldr r4, [sp, #216]; eors r1, r7; eor.w r0, r0, r10; eor.w r5, r5, r12; eor.w r4, r4, r8",
            "ror.w r3, r3, #31; ror.w r1, r1, #19; ror.w r0, r0, #29; ror.w r5, r5, #28",
            "ror.w r4, r4, #23; ldr r7, [sp, #424]; bic.w r2, r1, r0; eors r2, r3; str r2, [sp, #8]",
            "bic.w r2, r5, r1; eors r2, r0; str r2, [sp, #128]; ldr r2, [sp, #360]; bics r0, r3",
            "eors r0, r4; str r0, [sp, #88]; ldr r0, [sp, #352]; bics r3, r4; eors r3, r5",
            "str r3, [sp, #168]; ldr r3, [sp, #284]; bics r4, r5; eors r4, r1; str r4, [sp, #48]",
            "ldr r5, [sp, #228]; eors r2, r7; ldr r1, [sp, #276]; eors r0, r6; eor.w r3, r3, r12",
            "eor.w r5, r5, r9; eor.w r1, r1, r11; ror.w r2, r2, #18; ror.w r0, r0, #9; ror.w r3, r3, #22",
            "ror.w r5, r5, #30; ror.w r1, r1, #1; bic.w r4, r5, r3; eors r4, r2; str r4, [sp, #4]",
            "bic.w r4, r0, r5; eors r4, r3; str r4, [sp, #124]; ldr r4, [sp, #344]; bics r3, r2",
            "eors r3, r1; str r3, [sp, #84]; ldr r3, [sp, #372]; bics r2, r1; eors r2, r0",
            "str r2, [sp, #164]; ldr r2, [sp, #220]; bics r1, r0; eors r1, r5; str r1, [sp, #44]",
            "ldr r0, [sp, #248]; eors r4, r6; ldr r5, [sp, #316]; eors r3, r7; eor.w r2, r2, r9",
            "eor.w r0, r0, r10; eor.w r5, r5, lr; ror.w r4, r4, #10; ror.w r3, r3, #22; ror.w r0, r0, #11",
            "ror.w r5, r5, #25; bic.w r1, r2, r5; eors r1, r3; str r1, [sp, #180]; bic.w r1, r4, r2",
            "eors r1, r5; str r1, [sp, #100]; ldr r1, [sp, #364]; bics r5, r3; eors r5, r0",
            "str r5, [sp, #60]; ldr r5, [sp, #356]; bics r3, r0; eors r3, r4; str r3, [sp, #140]",
            "ldr r3, [sp, #440]; bics r0, r4; ldr r3, [r3, #12]; eors r0, r2; eors r0, r3",
            "str r0, [sp, #20]; ldr r3, [sp, #260]; ldr r4, [sp, #288]; eors r1, r7; ldr r2, [sp, #212]",
            "eors r5, r6; eor.w r3, r3, r11; eor.w r4, r4, r12; eor.w r2, r2, r8; ror.w r1, r1, #5",
            "ror.w r5, r5, #31; ror.w r3, r3, #1; ror.w r4, r4, #13; ror.w r2, r2, #12",
            "ldr r6, [sp, #408]; bic.w r0, r4, r1; eors r0, r3; str r0, [sp, #36]; bic.w r0, r2, r4",
            "eors r0, r1; str r0, [sp, #156]; ldr r0, [sp, #328]; bics r1, r3; eors r1, r5",
            "str r1, [sp, #116]; ldr r1, [sp, #376]; bics r3, r5; eors r3, r2; str r3, [sp, #196]",
            "ldr r3, [sp, #300]; bics r5, r2; eors r5, r4; str r5, [sp, #76]; ldr r2, [sp, #204]",
            "eors r0, r6; ldr r4, [sp, #272]; eors r1, r7; eor.w r3, r3, lr; eor.w r2, r2, r8",
            "eor.w r4, r4, r11; ror.w r0, r0, #27; ror.w r1, r1, #4; ror.w r3, r3, #18; ror.w r2, r2, #14",
            "ror.w r4, r4, #24; bic.w r5, r0, r2; eors r5, r3; str r5, [sp, #12]; bic.w r5, r4, r0",
            "eors r5, r2; str r5, [sp, #132]; ldr r5, [sp, #320]; bics r2, r3; eors r2, r1",
            "str r2, [sp, #92]; ldr r2, [sp, #368]; bics r3, r1; eors r3, r4; str r3, [sp, #172]",
            "ldr r3, [sp, #264]; bics r1, r4; eors r1, r0; str r1, [sp, #52]; ldr r4, [sp, #312]",
            "eors r5, r6; ldr r0, [sp, #236]; eors r2, r7; eor.w r3, r3, r11; eor.w r4, r4, lr",
            "eor.w r0, r0, r9; ror.w r2, r2, #20; ror.w r3, r3, #29; ror.w r4, r4, #28; ror.w r0, r0, #23",
            "bic.w r1, r2, r3; eors r1, r5; str r1, [sp, #28]; bic.w r1, r4, r2; eors r1, r3",
            "str r1, [sp, #148]; bics r3, r5; eors r3, r0; str r3, [sp, #108]; bics r5, r0; eors r5, r4",
            "str r5, [sp, #188]; bics r0, r4; eors r0, r2; str r0, [sp, #68]",
            // Even round: A to E.
            "add r5, sp, #0; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w lr, r0, r2",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r12, r0, r2",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eor.w r9, r0, r2",
            "eor.w r1, r12, r9; str r1, [sp, #412]; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w r7, r0, r2; eor.w r6, lr, r7, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r8, r0, r2; eor.w r7, r7, r8; ldm r5!, {{r0-r4}}",
            "eors r0, r1; eors r2, r3; eors r0, r4; eor.w r11, r0, r2; eor.w r1, r9, r11, ror #31",
            "str r1, [sp, #424]; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r10, r0, r2; eor.w r9, r11, r10; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w r11, r0, r2; eor.w r8, r8, r11, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eors r0, r2; eor.w r11, r11, r0; eor.w r12, r0, r12, ror #31",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; ldr r1, [sp, #124]; eors r0, r4",
            "ldr r3, [sp, #192]; eors r0, r2; ldr r4, [sp, #0]; eor.w r10, r10, r0, ror #31",
            "eor.w lr, r0, lr; ldr r2, [sp, #68]; eors r1, r6; ldr r5, [sp, #96]; eors r3, r7",
            "eor.w r4, r4, r8; eor.w r2, r2, r11; eor.w r5, r5, r12; ror.w r1, r1, #10; ror.w r3, r3, #21",
            "ror.w r2, r2, #10; ror.w r5, r5, #25; bic.w r0, r4, r5; eors r0, r3; str r0, [sp, #360]",
            "bic.w r0, r1, r4; eors r0, r5; str r0, [sp, #280]; ldr r0, [sp, #180]; bics r5, r3",
            "eors r5, r2; str r5, [sp, #240]; ldr r5, [sp, #132]; bics r3, r2; eors r3, r1",
            "str r3, [sp, #320]; ldr r3, [sp, #440]; bics r2, r1; ldr r3, [r3, #16]; eors r2, r4",
            "eors r2, r3; str r2, [sp, #200]; ldr r3, [sp, #104]; ldr r1, [sp, #8]; eors r0, r7",
            "ldr r4, [sp, #56]; eors r5, r6; eor.w r3, r3, lr; eor.w r1, r1, r8; eor.w r4, r4, r10",
            "ror.w r0, r0, #18; ror.w r5, r5, #10; ror.w r3, r3, #22; ror.w r1, r1, #31; ror.w r4, r4, #2",
            "bic.w r2, r1, r3; eors r2, r0; str r2, [sp, #224]; bic.w r2, r5, r1; eors r2, r3",
            "str r2, [sp, #344]; ldr r2, [sp, #184]; bics r3, r0; eors r3, r4; str r3, [sp, #304]",
            "ldr r3, [sp, #136]; bics r0, r4; eors r0, r5; str r0, [sp, #384]; ldr r0, [sp, #40]",
            "bics r4, r5; eors r4, r1; str r4, [sp, #264]; ldr r5, [sp, #108]; eors r2, r7",
            "ldr r1, [sp, #32]; eors r3, r6; eor.w r0, r0, r10; eor.w r5, r5, lr; eor.w r1, r1, r9",
            "ror.w r2, r2, #4; ror.w r3, r3, #31; ror.w r0, r0, #1; ror.w r5, r5, #12; ror.w r1, r1, #11",
            "str r6, [sp, #408]; ldr r6, [sp, #412]; bic.w r4, r5, r2; eors r4, r0; str r4, [sp, #216]",
            "bic.w r4, r1, r5; eors r4, r2; str r4, [sp, #336]; ldr r4, [sp, #148]; bics r2, r0",
            "eors r2, r3; str r2, [sp, #296]; ldr r2, [sp, #196]; bics r0, r3; eors r0, r1",
            "str r0, [sp, #376]; ldr r0, [sp, #80]; bics r3, r1; eors r3, r5; str r3, [sp, #256]",
            "ldr r1, [sp, #24]; eors r4, r6; ldr r5, [sp, #52]; eors r2, r7; eor.w r0, r0, r12",
            "eor.w r1, r1, r9; eor.w r5, r5, r10; ror.w r4, r4, #27; ror.w r2, r2, #4; ror.w r0, r0, #19",
            "ror.w r1, r1, #14; ror.w r5, r5, #25; bic.w r3, r4, r1; eors r3, r0; str r3, [sp, #232]",
            "bic.w r3, r5, r4; eors r3, r1; str r3, [sp, #352]; ldr r3, [sp, #140]; bics r1, r0",
            "eors r1, r2; str r1, [sp, #312]; ldr r1, [sp, #188]; bics r0, r2; eors r0, r5",
            "str r0, [sp, #392]; ldr r0, [sp, #44]; bics r2, r5; eors r2, r4; str r2, [sp, #272]",
            "ldr r5, [sp, #92]; eors r3, r6; ldr r4, [sp, #16]; eors r1, r7; eor.w r0, r0, r10",
            "eor.w r5, r5, r12; eor.w r4, r4, r8; ror.w r3, r3, #31; ror.w r1, r1, #19; ror.w r0, r0, #29",
            "ror.w r5, r5, #28; ror.w r4, r4, #23; ldr r7, [sp, #424]; bic.w r2, r1, r0; eors r2, r3",
            "str r2, [sp, #208]; bic.w r2, r5, r1; eors r2, r0; str r2, [sp, #328]; ldr r2, [sp, #160]",
            "bics r0, r3; eors r0, r4; str r0, [sp, #288]; ldr r0, [sp, #152]; bics r3, r4; eors r3, r5",
            "str r3, [sp, #368]; ldr r3, [sp, #84]; bics r4, r5; eors r4, r1; str r4, [sp, #248]",
            "ldr r5, [sp, #28]; eors r2, r7; ldr r1, [sp, #76]; eors r0, r6; eor.w r3, r3, r12",
            "eor.w r5, r5, r9; eor.w r1, r1, r11; ror.w r2, r2, #18; ror.w r0, r0, #9; ror.w r3, r3, #22",
            "ror.w r5, r5, #30; ror.w r1, r1, #1; bic.w r4, r5, r3; eors r4, r2; str r4, [sp, #204]",
            "bic.w r4, r0, r5; eors r4, r3; str r4, [sp, #324]; ldr r4, [sp, #144]; bics r3, r2",
            "eors r3, r1; str r3, [sp, #284]; ldr r3, [sp, #172]; bics r2, r1; eors r2, r0",
            "str r2, [sp, #364]; ldr r2, [sp, #20]; bics r1, r0; eors r1, r5; str r1, [sp, #244]",
            "ldr r0, [sp, #48]; eors r4, r6; ldr r5, [sp, #116]; eors r3, r7; eor.w r2, r2, r9",
            "eor.w r0, r0, r10; eor.w r5, r5, lr; ror.w r4, r4, #10; ror.w r3, r3, #22; ror.w r0, r0, #11",
            "ror.w r5, r5, #25; bic.w r1, r2, r5; eors r1, r3; str r1, [sp, #380]; bic.w r1, r4, r2",
            "eors r1, r5; str r1, [sp, #300]; ldr r1, [sp, #164]; bics r5, r3; eors r5, r0",
            "str r5, [sp, #260]; ldr r5, [sp, #156]; bics r3, r0; eors r3, r4; str r3, [sp, #340]",
            "ldr r3, [sp, #440]; bics r0, r4; ldr r3, [r3, #20]; eors r0, r2; eors r0, r3",
            "str r0, [sp, #220]; ldr r3, [sp, #60]; ldr r4, [sp, #88]; eors r1, r7; ldr r2, [sp, #12]",
            "eors r5, r6; eor.w r3, r3, r11; eor.w r4, r4, r12; eor.w r2, r2, r8; ror.w r1, r1, #5",
            "ror.w r5, r5, #31; ror.w r3, r3, #1; ror.w r4, r4, #13; ror.w r2, r2, #12",
            "ldr r6, [sp, #408]; bic.w r0, r4, r1; eors r0, r3; str r0, [sp, #236]; bic.w r0, r2, r4",
            "eors r0, r1; str r0, [sp, #356]; ldr r0, [sp, #128]; bics r1, r3; eors r1, r5",
            "str r1, [sp, #316]; ldr r1, [sp, #176]; bics r3, r5; eors r3, r2; str r3, [sp, #396]",
            "ldr r3, [sp, #100]; bics r5, r2; eors r5, r4; str r5, [sp, #276]; ldr r2, [sp, #4]",
            "eors r0, r6; ldr r4, [sp, #72]; eors r1, r7; eor.w r3, r3, lr; eor.w r2, r2, r8",
            "eor.w r4, r4, r11; ror.w r0, r0, #27; ror.w r1, r1, #4; ror.w r3, r3, #18; ror.w r2, r2, #14",
            "ror.w r4, r4, #24; bic.w r5, r0, r2; eors r5, r3; str r5, [sp, #212]; bic.w r5, r4, r0",
            "eors r5, r2; str r5, [sp, #332]; ldr r5, [sp, #120]; bics r2, r3; eors r2, r1",
            "str r2, [sp, #292]; ldr r2, [sp, #168]; bics r3, r1; eors r3, r4; str r3, [sp, #372]",
            "ldr r3, [sp, #64]; bics r1, r4; eors r1, r0; str r1, [sp, #252]; ldr r4, [sp, #112]",
            "eors r5, r6; ldr r0, [sp, #36]; eors r2, r7; eor.w r3, r3, r11; eor.w r4, r4, lr",
            "eor.w r0, r0, r9; ror.w r2, r2, #20; ror.w r3, r3, #29; ror.w r4, r4, #28; ror.w r0, r0, #23",
            "bic.w r1, r2, r3; eors r1, r5; str r1, [sp, #228]; bic.w r1, r4, r2; eors r1, r3",
            "str r1, [sp, #348]; bics r3, r5; eors r3, r0; str r3, [sp, #308]; bics r5, r0; eors r5, r4",
            "str r5, [sp, #388]; bics r0, r4; eors r0, r2; str r0, [sp, #268]; ldr r0, [sp, #440]",
            "ldr r1, [sp, #444]; adds r0, #16; str r0, [sp, #440]; cmp r0, r1; bne.w 2b",
            // Round 23: E to state.
            "ldr r6, [sp, #448]; add r5, sp, #200; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w r8, r0, r2; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r11, r0, r2; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r9, r0, r2; eor.w r1, r11, r9; str r1, [sp, #412]; ldm r5!, {{r0-r4}}; eors r0, r1",
            "eors r2, r3; eors r0, r4; eor.w r10, r0, r2; eor.w r7, r8, r10, ror #31; ldm r5!, {{r0-r4}}",
            "eors r0, r1; eors r2, r3; eors r0, r4; eor.w r12, r0, r2; eor.w r1, r10, r12",
            "str r1, [sp, #428]; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4",
            "eor.w r10, r0, r2; eor.w r9, r9, r10, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "eors r0, r4; eor.w lr, r0, r2; eor.w r1, r10, lr; str r1, [sp, #404]; ldm r5!, {{r0-r4}}",
            "eors r0, r1; eors r2, r3; eors r0, r4; eor.w r10, r0, r2; eor.w r12, r12, r10, ror #31",
            "ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3; eors r0, r4; eors r0, r2; eor.w r10, r10, r0",
            "eor.w r11, r0, r11, ror #31; ldm r5!, {{r0-r4}}; eors r0, r1; eors r2, r3",
            "ldr r1, [sp, #324]; eors r0, r4; ldr r3, [sp, #200]; eors r0, r2; ldr r4, [sp, #268]",
            "eor.w lr, lr, r0, ror #31; eor.w r8, r0, r8; str r9, [sp, #424]; ldr r9, [sp, #428]",
            "ldr r2, [sp, #392]; eors r1, r7; ldr r5, [sp, #296]; eor.w r3, r3, r12; eor.w r4, r4, r10",
            "eor.w r2, r2, r9; eor.w r5, r5, r11; ror.w r1, r1, #10; ror.w r4, r4, #10; ror.w r2, r2, #21",
            "ror.w r5, r5, #25; bic.w r0, r3, r5; eors r0, r2; str r0, [r6, #160]; bic.w r0, r1, r3",
            "eors r0, r5; str r0, [r6, #80]; ldr r0, [sp, #332]; bics r5, r2; eors r5, r4",
            "str r5, [r6, #40]; ldr r5, [sp, #380]; bics r2, r4; eors r2, r1; str r2, [r6, #120]",
            "ldr r2, [sp, #440]; bics r4, r1; ldr r2, [r2, #8]; eors r4, r3; eors r4, r2",
            "str r4, [r6, #0]; ldr r2, [sp, #304]; ldr r1, [sp, #208]; eors r0, r7; ldr r3, [sp, #256]",
            "eor.w r5, r5, r9; eor.w r2, r2, r8; eor.w r1, r1, r12; eor.w r3, r3, lr; ror.w r0, r0, #10",
            "ror.w r5, r5, #18; ror.w r2, r2, #22; ror.w r1, r1, #31; ror.w r3, r3, #2",
            "str r11, [sp, #432]; ldr r11, [sp, #404]; bic.w r4, r1, r2; eors r4, r5; str r4, [r6, #24]",
            "bic.w r4, r0, r1; eors r4, r2; str r4, [r6, #144]; ldr r4, [sp, #336]; bics r2, r5",
            "eors r2, r3; str r2, [r6, #104]; ldr r2, [sp, #240]; bics r5, r3; eors r5, r0",
            "str r5, [r6, #184]; ldr r5, [sp, #384]; bics r3, r0; eors r3, r1; str r3, [r6, #64]",
            "ldr r0, [sp, #308]; eors r4, r7; ldr r1, [sp, #232]; eor.w r2, r2, lr; eor.w r5, r5, r9",
            "eor.w r0, r0, r8; eor.w r1, r1, r11; ror.w r4, r4, #31; ror.w r2, r2, #1; ror.w r5, r5, #4",
            "ror.w r0, r0, #12; ror.w r1, r1, #11; ldr r9, [sp, #424]; bic.w r3, r0, r5; eors r3, r2",
            "str r3, [r6, #16]; bic.w r3, r1, r0; eors r3, r5; str r3, [r6, #136]; ldr r3, [sp, #320]",
            "bics r5, r2; eors r5, r4; str r5, [r6, #96]; ldr r5, [sp, #264]; bics r2, r4; eors r2, r1",
            "str r2, [r6, #176]; ldr r2, [sp, #368]; bics r4, r1; eors r4, r0; str r4, [r6, #56]",
            "ldr r1, [sp, #312]; eors r3, r7; ldr r0, [sp, #236]; eor.w r5, r5, r10; eor.w r2, r2, r9",
            "eor.w r1, r1, r8; eor.w r0, r0, r11; ror.w r5, r5, #29; ror.w r2, r2, #20; ror.w r1, r1, #28",
            "ror.w r0, r0, #23; bic.w r4, r2, r5; eors r4, r3; str r4, [r6, #28]; bic.w r4, r1, r2",
            "eors r4, r5; str r4, [r6, #148]; ldr r4, [sp, #328]; bics r5, r3; eors r5, r0",
            "str r5, [r6, #108]; ldr r5, [sp, #300]; bics r3, r0; eors r3, r1; str r3, [r6, #188]",
            "ldr r3, [sp, #204]; bics r0, r1; eors r0, r2; str r0, [r6, #68]; ldr r1, [sp, #272]",
            "eors r4, r7; ldr r2, [sp, #376]; eor.w r5, r5, r8; eor.w r3, r3, r12; eor.w r1, r1, r10",
            "eor.w r2, r2, r9; ror.w r4, r4, #27; ror.w r5, r5, #18; ror.w r3, r3, #14; ror.w r1, r1, #24",
            "ror.w r2, r2, #4; ldr r7, [sp, #412]; bic.w r0, r4, r3; eors r0, r5; str r0, [r6, #12]",
            "bic.w r0, r1, r4; eors r0, r3; str r0, [r6, #132]; ldr r0, [sp, #344]; bics r3, r5",
            "eors r3, r2; str r3, [r6, #92]; ldr r3, [sp, #220]; bics r5, r2; eors r5, r1",
            "str r5, [r6, #172]; ldr r5, [sp, #248]; bics r2, r1; eors r2, r4; str r2, [r6, #52]",
            "ldr r1, [sp, #372]; eors r0, r7; ldr r4, [sp, #316]; eor.w r3, r3, r11; eor.w r5, r5, lr",
            "eor.w r1, r1, r9; eor.w r4, r4, r8; ror.w r0, r0, #10; ror.w r5, r5, #11; ror.w r1, r1, #22",
            "ror.w r4, r4, #25; ldr r8, [sp, #432]; bic.w r2, r3, r4; eors r2, r1; str r2, [r6, #180]",
            "bic.w r2, r0, r3; eors r2, r4; str r2, [r6, #100]; ldr r2, [sp, #356]; bics r4, r1",
            "eors r4, r5; str r4, [r6, #60]; ldr r4, [sp, #260]; bics r1, r5; eors r1, r0",
            "str r1, [r6, #140]; ldr r1, [sp, #440]; bics r5, r0; ldr r1, [r1, #12]; eors r5, r3",
            "eors r5, r1; str r5, [r6, #20]; ldr r1, [sp, #364]; ldr r0, [sp, #288]; eors r2, r7",
            "ldr r3, [sp, #212]; eor.w r4, r4, r10; eor.w r1, r1, r9; eor.w r0, r0, r8; eor.w r3, r3, r12",
            "ror.w r2, r2, #31; ror.w r4, r4, #1; ror.w r1, r1, #5; ror.w r0, r0, #13; ror.w r3, r3, #12",
            "bic.w r5, r0, r1; eors r5, r4; str r5, [r6, #36]; bic.w r5, r3, r0; eors r5, r1",
            "str r5, [r6, #156]; ldr r5, [sp, #352]; bics r1, r4; eors r1, r2; str r1, [r6, #116]",
            "ldr r1, [sp, #360]; bics r4, r2; eors r4, r3; str r4, [r6, #196]; ldr r4, [sp, #284]",
            "bics r2, r3; eors r2, r0; str r2, [r6, #76]; ldr r3, [sp, #228]; eors r5, r7",
            "ldr r0, [sp, #276]; eor.w r1, r1, r9; eor.w r4, r4, r8; eor.w r3, r3, r11; eor.w r0, r0, r10",
            "ror.w r5, r5, #9; ror.w r1, r1, #18; ror.w r4, r4, #22; ror.w r3, r3, #30; ror.w r0, r0, #1",
            "ldr r10, [sp, #428]; bic.w r2, r3, r4; eors r2, r1; str r2, [r6, #4]; bic.w r2, r5, r3",
            "eors r2, r4; str r2, [r6, #124]; ldr r2, [sp, #340]; bics r4, r1; eors r4, r0",
            "str r4, [r6, #84]; ldr r4, [sp, #244]; bics r1, r0; eors r1, r5; str r1, [r6, #164]",
            "ldr r1, [sp, #388]; bics r0, r5; eors r0, r3; str r0, [r6, #44]; ldr r5, [sp, #292]",
            "eors r2, r7; ldr r3, [sp, #216]; eor.w r4, r4, lr; eor.w r1, r1, r10; eor.w r5, r5, r8",
            "eor.w r3, r3, r12; ror.w r2, r2, #31; ror.w r4, r4, #29; ror.w r1, r1, #19",
            "ror.w r5, r5, #28; ror.w r3, r3, #23; bic.w r0, r1, r4; eors r0, r2; str r0, [r6, #8]",
            "bic.w r0, r5, r1; eors r0, r4; str r0, [r6, #128]; ldr r0, [sp, #348]; bics r4, r2",
            "eors r4, r3; str r4, [r6, #88]; ldr r4, [sp, #280]; bics r2, r3; eors r2, r5",
            "str r2, [r6, #168]; ldr r2, [sp, #224]; bics r3, r5; eors r3, r1; str r3, [r6, #48]",
            "ldr r5, [sp, #252]; eors r0, r7; ldr r1, [sp, #396]; eor.w r4, r4, r8; eor.w r2, r2, r11",
            "eor.w r5, r5, lr; eor.w r1, r1, r10; ror.w r0, r0, #27; ror.w r4, r4, #19; ror.w r2, r2, #14",
            "ror.w r5, r5, #25; ror.w r1, r1, #4; bic.w r3, r0, r2; eors r3, r4; str r3, [r6, #32]",
            "bic.w r3, r5, r0; eors r3, r2; str r3, [r6, #152]; bics r2, r4; eors r2, r1",
            "str r2, [r6, #112]; bics r4, r1; eors r4, r5; str r4, [r6, #192]; bics r1, r5; eors r1, r0",
            "str r1, [r6, #72]; add sp, #456; pop {{r4-r11}}",
            inout("r0") a.as_mut_ptr() => _,
            inout("r1") RC.as_ptr() => _,
            out("r2") _,
            out("r3") _,
            out("r12") _,
            out("lr") _,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(a: &[u32; 50]) -> [u8; 200] {
        let mut out = [0; 200];
        copy_lanes(a, &mut out);
        out
    }

    fn noise(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn layout_and_constants() {
        for i in 0..25 {
            assert_eq!(word(i), 10 * (3 * (i % 5) % 5) + i / 5);
        }
        // ι constants from the LFSR of FIPS 202 Algorithm 5.
        let mut lfsr = 1u8;
        for pair in RC.chunks_exact(2) {
            let mut rc = 0u64;
            for j in 0..7 {
                rc |= u64::from(lfsr & 1) << ((1 << j) - 1);
                lfsr = (lfsr << 1) ^ if lfsr & 0x80 != 0 { 0x71 } else { 0 };
            }
            let mut a = [0; 50];
            xor_lane(&mut a, 0, rc);
            assert_eq!([a[0], a[5]], [pair[0], pair[1]]);
        }
    }

    #[test]
    fn interleaving_round_trips() {
        let mut seed = 0x9e3779b97f4a7c15;
        for _ in 0..200 {
            let v = noise(&mut seed);
            let mut a = [0; 50];
            xor_lane(&mut a, 7, v);
            let (even, odd) = (a[word(7)], a[word(7) + 5]);
            for bit in 0..32 {
                assert_eq!(even >> bit & 1, (v >> (2 * bit)) as u32 & 1);
                assert_eq!(odd >> bit & 1, (v >> (2 * bit + 1)) as u32 & 1);
            }
            assert_eq!(lane(&a, 7), v);
        }
    }

    // Every position and length against a plain byte array.
    #[test]
    fn xor_bytes_matches_plain_bytes() {
        let mut seed = 0x243f6a8885a308d3;
        let data: [u8; 200] = core::array::from_fn(|_| noise(&mut seed) as u8);
        for pos in 0..200 {
            for len in [0, 1, 2, 7, 8, 9, 15, 16, 17, 64, 200] {
                let len = len.min(200 - pos);
                let mut a = [0; 50];
                let mut plain = [0u8; 200];
                xor_bytes(&mut a, 3, &data[..5]);
                xor_bytes(&mut a, pos, &data[..len]);
                for (p, d) in plain[3..8].iter_mut().zip(&data) {
                    *p ^= d;
                }
                for (p, d) in plain[pos..pos + len].iter_mut().zip(&data) {
                    *p ^= d;
                }
                assert_eq!(bytes(&a), plain, "pos {pos} len {len}");
            }
        }
    }

    // The sponge with the host model of the kernel against the portable one: one-shot
    // lengths across every rate boundary, split updates, and multi-block squeezes.
    #[test]
    fn sponge_matches_portable() {
        fn run<const RATE: usize>(parts: &[&[u8]], domain: u8, out: &mut [u8]) {
            let mut s = Sponge::<RATE>::new();
            for part in parts {
                s.absorb(part);
            }
            s.clone().pad(domain);
            s.pad(domain);
            s.squeeze(out);
        }
        let mut seed = 0x13198a2e03707344;
        let data: [u8; 400] = core::array::from_fn(|_| noise(&mut seed) as u8);
        for len in 0..=data.len() {
            let m = &data[..len];
            let mut out = [0; 64];
            run::<136>(&[m], crate::DOMAIN_SHA3, &mut out[..32]);
            assert_eq!(out[..32], crate::Sha3_256::digest(m), "sha3-256 len {len}");
            run::<72>(&[m], crate::DOMAIN_SHA3, &mut out);
            assert_eq!(out, crate::Sha3_512::digest(m), "sha3-512 len {len}");
        }
        let input = &data[1..];
        let mut want128 = [0; 401];
        let mut want256 = [0; 401];
        crate::Shake128::digest_xof(input, &mut want128);
        crate::Shake256::digest_xof(input, &mut want256);
        for split in 0..=input.len() {
            let (left, right) = input.split_at(split);
            let (mid, right) = right.split_at(right.len().min(3));
            let mut out = [0; 401];
            run::<168>(&[left, &[], mid, right], crate::DOMAIN_SHAKE, &mut out);
            assert_eq!(out, want128, "shake128 split {split}");
            run::<136>(&[left, mid, right], crate::DOMAIN_SHAKE, &mut out);
            assert_eq!(out, want256, "shake256 split {split}");
        }
    }
}
