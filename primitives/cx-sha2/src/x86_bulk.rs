//! Schedule the next pair of blocks while the current pair advances the chaining state.
//! Each AVX2 lane holds consecutive words from one block. The scalar BMI2 rounds
//! read a complete schedule, so neither block waits for a vector-to-integer transfer.

use core::arch::x86_64::__m128i;

// A byte-array load also emits a single unaligned read with debug assertions enabled.
/// # Safety
/// The pointer must address 16 initialized bytes.
#[inline(always)]
pub(crate) unsafe fn load128(p: *const u8) -> __m128i {
    // SAFETY: the source has byte alignment and every 128-bit pattern is valid.
    unsafe { core::mem::transmute::<[u8; 16], __m128i>(*p.cast::<[u8; 16]>()) }
}

// Carry Sigma0(A) across the round boundary. Adjacent rounds also share A xor B.
macro_rules! eight {
    ($work:expr, $p:expr, [$e0:literal, $e1:literal, $e2:literal, $a0:literal, $a1:literal, $a2:literal],
     $invoke:literal, $offsets:literal, $stages:expr, [$($operand:tt)*]) => {{
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *$work;
        let address = $p;
        // The assembly uses 64-bit addresses on the x32 ABI too.
        #[cfg(target_pointer_width = "32")]
        let address = address as usize as u64;
        core::arch::asm!(
            $stages,
            concat!(r".macro cx_round a,b,c,d,e,f,g,h,t,v,x,y,offset,i
                .if \i
                    add \a, \t
                .endif
                add \h, [{p} + \offset]
                mov \y, \f
                xor \y, \g
                and \y, \e
                xor \y, \g
                add \h, \y
                rorx \y, \e, ", $e0, r"
                rorx \v, \e, ", $e1, r"
                xor \y, \v
                rorx \v, \e, ", $e2, r"
                xor \y, \v
                add \h, \y
                add \d, \h
                cx_schedule \i
                mov \y, \a
                xor \y, \b
                and \x, \y
                xor \x, \b
                add \h, \x
                rorx \t, \a, ", $a0, r"
                rorx \v, \a, ", $a1, r"
                xor \t, \v
                rorx \v, \a, ", $a2, r"
                xor \t, \v
                .if \i == 7
                    add \h, \t
                .endif
            .endm"),
            r".macro cx_eight a,b,c,d,e,f,g,h,t,v,x,y,o0,o1,o2,o3,o4,o5,o6,o7
                mov \x, \b
                xor \x, \c
                cx_round \a,\b,\c,\d,\e,\f,\g,\h,\t,\v,\x,\y,\o0,0
                cx_round \h,\a,\b,\c,\d,\e,\f,\g,\t,\v,\y,\x,\o1,1
                cx_round \g,\h,\a,\b,\c,\d,\e,\f,\t,\v,\x,\y,\o2,2
                cx_round \f,\g,\h,\a,\b,\c,\d,\e,\t,\v,\y,\x,\o3,3
                cx_round \e,\f,\g,\h,\a,\b,\c,\d,\t,\v,\x,\y,\o4,4
                cx_round \d,\e,\f,\g,\h,\a,\b,\c,\t,\v,\y,\x,\o5,5
                cx_round \c,\d,\e,\f,\g,\h,\a,\b,\t,\v,\x,\y,\o6,6
                cx_round \b,\c,\d,\e,\f,\g,\h,\a,\t,\v,\y,\x,\o7,7
            .endm",
            concat!($invoke, ",", $offsets),
            ".purgem cx_schedule", ".purgem cx_eight", ".purgem cx_round",
            $($operand)*
            a = inout(reg) a, b = inout(reg) b, c = inout(reg) c, d = inout(reg) d,
            e = inout(reg) e, f = inout(reg) f, g = inout(reg) g, h = inout(reg) h,
            t = out(reg) _, v = out(reg) _, x = out(reg) _, y = out(reg) _,
            p = in(reg) address, options(readonly, nostack),
        );
        *$work = [a, b, c, d, e, f, g, h];
    }};
}

// Each duplicated u32 forms a cyclic 64-bit lane. Shifting that lane
// gives the rotated value in its low 32 bits. The shuffle gathers just
// those results into the half of the schedule row they update.
macro_rules! schedule256 {
    () => {
        r".macro cx_schedule i
            .if \i == 0
                vpunpckhdq {u}, {last}, {last}
                vpsrlq {v0}, {u}, 17
            .elseif \i == 1
                vpsrlq {v1}, {u}, 19
                vpxor {v0}, {v0}, {v1}
            .elseif \i == 2
                vpsrld {v1}, {u}, 10
                vpxor {v0}, {v0}, {v1}
            .elseif \i == 3
                vpshufb {v0}, {v0}, {mask_low}
                vpaddd {first}, {first}, {v0}
            .elseif \i == 4
                vpunpckldq {u}, {first}, {first}
                vpsrld {v0}, {u}, 10
            .elseif \i == 5
                vpsrlq {v1}, {u}, 17
                vpxor {v0}, {v0}, {v1}
            .elseif \i == 6
                vpsrlq {v1}, {u}, 19
                vpxor {v0}, {v0}, {v1}
            .else
                vpshufb {v0}, {v0}, {mask_high}
                vpaddd {first}, {first}, {v0}
            .endif
        .endm"
    };
}

// Each SHA-512 row holds two words per block. The second row depends on
// the first, so compute the two sigmas in successive groups of four rounds.
macro_rules! schedule512 {
    () => {
        r".macro cx_sigma i,src,dst
            .if \i == 0
                vpsrlq {u}, \src, 19
                vpsllq {v0}, \src, 45
            .elseif \i == 1
                vpor {u}, {u}, {v0}
                vpsrlq {v0}, \src, 61
                vpsllq {v1}, \src, 3
            .elseif \i == 2
                vpor {v0}, {v0}, {v1}
                vpxor {u}, {u}, {v0}
            .else
                vpsrlq {v1}, \src, 6
                vpxor {u}, {u}, {v1}
                vpaddq \dst, \dst, {u}
            .endif
        .endm
        .macro cx_schedule i
            .if \i < 4
                cx_sigma \i, {last}, {first}
            .else
                cx_sigma (\i-4), {first}, {second}
                .if \i == 7
                    .purgem cx_sigma
                .endif
            .endif
        .endm"
    };
}

const SIGMA_LOW: [i8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1];
const SIGMA_HIGH: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 8, 9, 10, 11];

// Repeat the gather mask in both AVX2 lanes.
const fn duplicate_mask(mask: [i8; 16]) -> [i8; 32] {
    let mut result = [0; 32];
    let mut index = 0;
    while index < 32 {
        result[index] = mask[index % 16];
        index += 1;
    }
    result
}

pub(crate) static SIGMA_LOW_MASK: [i8; 32] = duplicate_mask(SIGMA_LOW);
pub(crate) static SIGMA_HIGH_MASK: [i8; 32] = duplicate_mask(SIGMA_HIGH);

macro_rules! backend {
    ($word:ty, $rounds:literal, $lanes:literal, $minimum:literal, $k:ident, $shuffle:ident, $add:ident,
     $e0:literal, $e1:literal, $e2:literal, $a0:literal, $a1:literal, $a2:literal,
     $offsets:literal, $invoke:literal $(,)?) => {
        mod bulk {
            use super::*;
            use $crate::x86_bulk::{eight, load128, schedule256, schedule512, SIGMA_HIGH_MASK, SIGMA_LOW_MASK};

            const _: () = assert!($minimum >= 2 * BLOCK);
            const GROUPS: usize = $rounds / $lanes;
            const RING: usize = 16 / $lanes;
            type Schedule = [core::mem::MaybeUninit<__m256i>; GROUPS];

            /// # Safety
            /// The caller enables AVX2 and BMI2.
            #[inline]
            pub(super) unsafe fn compress<'a>(state: &mut [$word; 8], data: &'a [u8]) -> &'a [u8] {
                if data.len() < $minimum {
                    return data;
                }
                // SAFETY: the length check supplies the first pair and both features are enabled.
                unsafe { pairs(state, data) }
            }

            #[target_feature(enable = "avx2,bmi2")]
            unsafe fn pairs<'a>(state: &mut [$word; 8], data: &'a [u8]) -> &'a [u8] {
                let mut blocks = data.chunks_exact(2 * BLOCK);
                let first = blocks.next().unwrap();
                // SAFETY: each slice is two full blocks. prime initializes every row of current.
                // Each pipeline call initializes every row of next before the swap.
                unsafe {
                    let mut a = [core::mem::MaybeUninit::uninit(); GROUPS];
                    let mut b = a;
                    let (mut current, mut next) = (&mut a, &mut b);
                    prime(first, current);
                    for pair in &mut blocks {
                        pipeline(state, pair, current, next);
                        core::mem::swap(&mut current, &mut next);
                    }
                    finish(state, current);
                }
                blocks.remainder()
            }

            #[inline(always)]
            unsafe fn load(input: *const u8, mask: __m256i) -> __m256i {
                // SAFETY: the AVX2 caller supplies 16 readable bytes at each block offset.
                unsafe {
                    let lo = load128(input);
                    let hi = load128(input.add(BLOCK));
                    _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), mask)
                }
            }

            #[inline(always)]
            unsafe fn round_input(w: __m256i, index: usize) -> __m256i {
                // SAFETY: index < GROUPS and the AVX2 caller loads one full constant row.
                unsafe {
                    let k = load128($k.as_ptr().add(index * $lanes).cast());
                    $add(w, _mm256_broadcastsi128_si256(k))
                }
            }

            #[inline(always)]
            fn write_row<const SLOT: usize>(ring: &mut [__m256i; RING], word: __m256i) {
                ring[SLOT] = word;
            }

            #[inline(always)]
            unsafe fn seed<const SLOT: usize>(
                ring: &mut [__m256i; RING],
                input: *const u8,
                mask: __m256i,
                index: usize,
            ) -> __m256i {
                // SAFETY: the AVX2 caller loads only the first 16 words from each
                // message block. Every row selects a full 16 bytes of constants.
                unsafe {
                    let w = load(input.add(16 * index), mask);
                    write_row::<SLOT>(ring, w);
                    round_input(w, index)
                }
            }

            #[target_feature(enable = "avx2,bmi2")]
            unsafe fn prime(input: &[u8], keys: &mut Schedule) {
                // SAFETY: the pair contains two blocks. The rolling schedule reads a row
                // only after it has been filled, and initializes every row of keys.
                unsafe {
                    let mask = _mm256_broadcastsi128_si256(load128($shuffle.as_ptr().cast()));
                    let mut ring = [_mm256_setzero_si256(); RING];
                    for (i, word) in ring.iter_mut().enumerate() {
                        *word = load(input.as_ptr().add(16 * i), mask);
                        keys[i].write(round_input(*word, i));
                    }
                    // Replace a full ring per iteration so every lane index stays constant.
                    for base in (RING..GROUPS).step_by(RING) {
                        macro_rules! extend {
                            ($j:literal) => {{
                                const I: usize = $j % RING;
                                let word = bulk_words::<I>(&ring);
                                write_row::<I>(&mut ring, word);
                                keys[base + I].write(round_input(word, base + I));
                            }};
                        }
                        extend!(0);
                        extend!(1);
                        extend!(2);
                        extend!(3);
                        if RING == 8 {
                            extend!(4);
                            extend!(5);
                            extend!(6);
                            extend!(7);
                        }
                    }
                }
            }

            #[inline(always)]
            unsafe fn eight(work: &mut [$word; 8], p: *const $word) {
                // SAFETY: the BMI2 caller supplies eight initialized words in one lane.
                unsafe {
                    eight!(
                        work, p, [$e0, $e1, $e2, $a0, $a1, $a2], $invoke, $offsets,
                        ".macro cx_schedule i\n.endm", []
                    );
                }
            }

            #[target_feature(enable = "avx2,bmi2")]
            unsafe fn finish(state: &mut [$word; 8], keys: &Schedule) {
                for lane in 0..2 {
                    let mut work = *state;
                    for row in keys.chunks_exact(8 / $lanes) {
                        // SAFETY: all rows are initialized. The sequence of offsets
                        // covers eight words from the selected 128-bit lane.
                        unsafe {
                            let p = row.as_ptr().cast::<$word>().add(lane * $lanes);
                            eight(&mut work, p);
                        }
                    }
                    for (h, v) in state.iter_mut().zip(work) {
                        *h = h.wrapping_add(v);
                    }
                }
            }

            // Rust 1.79 requires AVX explicitly for ymm_reg operands.
            #[target_feature(enable = "avx,avx2,bmi2")]
            unsafe fn pipeline(
                state: &mut [$word; 8],
                input: &[u8],
                current: &Schedule,
                next: &mut Schedule,
            ) {
                // SAFETY: each eight-round step prepares four words per future block.
                // All message loads, constant loads and schedule accesses stay in the pair.
                unsafe {
                    let mut ring = [_mm256_setzero_si256(); RING];
                    let mask = _mm256_broadcastsi128_si256(load128($shuffle.as_ptr().cast()));
                    macro_rules! block {
                        ($lane:literal) => {{
                            let mut work = *state;
                            macro_rules! step {
                                ($off:expr, $phase:expr, $initial:expr) => {{
                                    let off = $off;
                                    let i = ($lane * $rounds + off) / (2 * $lanes);
                                    const SLOT: usize = (($phase) & 3) * (4 / $lanes);
                                    let p = current.as_ptr().add(off / $lanes).cast::<$word>().add($lane * $lanes);
                                    if $initial {
                                        next[i].write(seed::<SLOT>(&mut ring, input.as_ptr(), mask, i));
                                        if $lanes == 2 {
                                            next[i + 1].write(seed::<{ (SLOT + 1) % RING }>(&mut ring, input.as_ptr(), mask, i + 1));
                                        }
                                        eight(&mut work, p);
                                    } else {
                                        // The next two sigma1 inputs depend on successive schedule words.
                                        let last = ring[(SLOT + RING - 1) % RING];
                                        let mut first = bulk_base::<SLOT>(&ring);
                                        if $lanes == 4 {
                                            let low = _mm256_loadu_si256(SIGMA_LOW_MASK.as_ptr().cast());
                                            let high = _mm256_loadu_si256(SIGMA_HIGH_MASK.as_ptr().cast());
                                            eight!(&mut work, p, [$e0, $e1, $e2, $a0, $a1, $a2], $invoke, $offsets, schedule256!(), [
                                                first = inout(ymm_reg) first, last = in(ymm_reg) last,
                                                mask_low = in(ymm_reg) low, mask_high = in(ymm_reg) high,
                                                u = out(ymm_reg) _, v0 = out(ymm_reg) _, v1 = out(ymm_reg) _,
                                            ]);
                                            write_row::<SLOT>(&mut ring, first);
                                            next[i].write(round_input(first, i));
                                        } else {
                                            let mut second = bulk_base::<{ (SLOT + 1) % RING }>(&ring);
                                            eight!(&mut work, p, [$e0, $e1, $e2, $a0, $a1, $a2], $invoke, $offsets, schedule512!(), [
                                                first = inout(ymm_reg) first, second = inout(ymm_reg) second,
                                                last = in(ymm_reg) last, u = out(ymm_reg) _, v0 = out(ymm_reg) _, v1 = out(ymm_reg) _,
                                            ]);
                                            write_row::<SLOT>(&mut ring, first);
                                            write_row::<{ (SLOT + 1) % RING }>(&mut ring, second);
                                            next[i].write(round_input(first, i));
                                            next[i + 1].write(round_input(second, i + 1));
                                        }
                                    }
                                }};
                            }
                            macro_rules! thirty_two {
                                ($base:expr, $phase:expr, $initial:expr) => {{
                                    step!($base, $phase, $initial);
                                    step!($base + 8, $phase + 1, $initial);
                                    step!($base + 16, $phase + 2, $initial);
                                    step!($base + 24, $phase + 3, $initial);
                                }};
                            }
                            // Four eight-round steps replace one complete schedule ring.
                            const PHASE: usize = ($lane * $rounds / 8) & 3;
                            thirty_two!(0, PHASE, $lane == 0);
                            for base in (32..($rounds / 32 * 32)).step_by(32) {
                                thirty_two!(base, PHASE, false);
                            }
                            if $rounds % 32 != 0 {
                                step!($rounds - 16, PHASE, false);
                                step!($rounds - 8, PHASE + 1, false);
                            }
                            for (h, v) in state.iter_mut().zip(work) {
                                *h = h.wrapping_add(v);
                            }
                        }};
                    }
                    block!(0);
                    block!(1);
                }
            }
        }
    };
}

pub(crate) use {backend, eight, schedule256, schedule512};
