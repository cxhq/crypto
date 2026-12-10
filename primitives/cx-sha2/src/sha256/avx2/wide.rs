//! Rows contain the same word from four consecutive blocks. Each AVX2
//! operation extends two adjacent rows, including the unaligned W[t-15]
//! and W[t-7] windows. Only the scalar rounds carry state between blocks.

use super::BLOCK;
use crate::consts::K256;
use core::arch::x86_64::*;
use core::mem::MaybeUninit;

// A byte-array load also emits a single unaligned read with debug assertions enabled.
/// # Safety
/// The pointer must address 16 initialized bytes.
#[inline(always)]
unsafe fn load128(p: *const u8) -> __m128i {
    // SAFETY: the source has byte alignment and every 128-bit pattern is valid.
    unsafe { core::mem::transmute::<[u8; 16], __m128i>(*p.cast::<[u8; 16]>()) }
}

static REVERSE: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

// Adjacent rounds share A xor B. The vector scheduler fills the two slots
// between independent scalar operations.
macro_rules! scalar_rounds {
    () => {
        r".macro cx_round a,b,c,d,e,f,g,h,x,y,off,i,w0,w1,w2,w3,row
            cx_pre \i,\w0,\w1,\w2,\w3,\row
            rorx {rot:e}, \e, 11
            add \h, [{p}+\off]
            cx_sched \i,\w0,\w1,\w2,\w3,\row
            mov \y, \f
            xor \y, \g
            rorx {t:e}, \e, 25
            and \y, \e
            xor {t:e}, {rot:e}
            xor \y, \g
            add \h, \y
            mov \y, \a
            rorx {rot:e}, \e, 6
            xor \y, \b
            xor {t:e}, {rot:e}
            and \x, \y
            add \h, {t:e}
            add \d, \h
            rorx {rot:e}, \a, 13
            rorx {t:e}, \a, 22
            xor \x, \b
            xor {t:e}, {rot:e}
            rorx {rot:e}, \a, 2
            xor {t:e}, {rot:e}
            add \h, \x
            add \h, {t:e}
        .endm
        .macro cx_four a,b,c,d,e,f,g,h,off,stride,i,w0,w1,w2,w3
            cx_round \a,\b,\c,\d,\e,\f,\g,\h,{x:e},{y:e},\off,\i,\w0,\w1,\w2,\w3,\off
            cx_round \h,\a,\b,\c,\d,\e,\f,\g,{y:e},{x:e},(\off+\stride),(\i+1),\w0,\w1,\w2,\w3,\off
            cx_round \g,\h,\a,\b,\c,\d,\e,\f,{x:e},{y:e},(\off+2*\stride),(\i+2),\w0,\w1,\w2,\w3,\off
            cx_round \f,\g,\h,\a,\b,\c,\d,\e,{y:e},{x:e},(\off+3*\stride),(\i+3),\w0,\w1,\w2,\w3,\off
        .endm
        .macro cx_lo off,stride,i,w0=0,w1=0,w2=0,w3=0
            cx_four {a:e},{b:e},{c:e},{d:e},{e:e},{f:e},{g:e},{h:e},\off,\stride,\i,\w0,\w1,\w2,\w3
        .endm
        .macro cx_hi off,stride,i,w0=0,w1=0,w2=0,w3=0
            cx_four {e:e},{f:e},{g:e},{h:e},{a:e},{b:e},{c:e},{d:e},\off,\stride,\i,\w0,\w1,\w2,\w3
        .endm
        .macro cx_feed
            vmovq {x}, {hp:x}
            add {a:e}, [{x}+0]
            add {b:e}, [{x}+4]
            add {c:e}, [{x}+8]
            add {d:e}, [{x}+12]
            add {e:e}, [{x}+16]
            add {f:e}, [{x}+20]
            add {g:e}, [{x}+24]
            add {h:e}, [{x}+28]
            mov [{x}+0], {a:e}
            mov [{x}+4], {b:e}
            mov [{x}+8], {c:e}
            mov [{x}+12], {d:e}
            mov [{x}+16], {e:e}
            mov [{x}+20], {f:e}
            mov [{x}+24], {g:e}
            mov [{x}+28], {h:e}
        .endm"
    };
}

macro_rules! end_rounds {
    () => {
        ".purgem cx_round\n.purgem cx_four\n.purgem cx_lo\n.purgem cx_hi\n.purgem cx_feed\n.purgem cx_pre\n.purgem cx_sched"
    };
}

// Each row repeats one constant for the four blocks.
#[repr(C, align(32))]
struct Constants([[u32; 4]; 64]);
static K: Constants = {
    let mut keys = [[0; 4]; 64];
    let mut i = 0;
    while i < 64 {
        keys[i] = [K256.0[i]; 4];
        i += 1;
    }
    Constants(keys)
};

// The pipelined loops end when the write pointer reaches a multiple of 256 bytes.
// Expansion keys row t while it writes row t + 16, so the keys of rows 0 to 47
// follow the rows and sit 768 bytes past the write pointer.
#[repr(C, align(256))]
struct Schedule {
    rows: [MaybeUninit<__m128i>; 64],
    keys: [[u32; 4]; 48],
}

#[inline(always)]
unsafe fn next(w16: __m256i, w15: __m256i, w7: __m256i, w2: __m256i) -> __m256i {
    // SAFETY: the caller enables AVX2.
    unsafe {
        let s0 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_srli_epi32::<7>(w15), _mm256_slli_epi32::<25>(w15)),
            _mm256_xor_si256(
                _mm256_xor_si256(_mm256_srli_epi32::<18>(w15), _mm256_slli_epi32::<14>(w15)),
                _mm256_srli_epi32::<3>(w15),
            ),
        );
        let s1 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_srli_epi32::<17>(w2), _mm256_slli_epi32::<15>(w2)),
            _mm256_xor_si256(
                _mm256_xor_si256(_mm256_srli_epi32::<19>(w2), _mm256_slli_epi32::<13>(w2)),
                _mm256_srli_epi32::<10>(w2),
            ),
        );
        _mm256_add_epi32(_mm256_add_epi32(w16, w7), _mm256_add_epi32(s0, s1))
    }
}

#[inline(always)]
unsafe fn prime(input: &[u8], schedule: &mut Schedule) {
    // SAFETY: the four blocks supply sixteen words each. The recurrence reads
    // earlier rows and its aligned stores always start at an even row.
    unsafe {
        let w = schedule.rows.as_mut_ptr().cast::<__m128i>();
        let mask = load128(REVERSE.as_ptr());
        for i in 0..4 {
            let load = |block: usize| {
                _mm_shuffle_epi8(load128(input.as_ptr().add(block * BLOCK + 16 * i)), mask)
            };
            let (a, b, c, d) = (load(0), load(1), load(2), load(3));
            let ab = _mm_unpacklo_epi32(a, b);
            let cd = _mm_unpacklo_epi32(c, d);
            w.add(4 * i).write(_mm_unpacklo_epi64(ab, cd));
            w.add(4 * i + 1).write(_mm_unpackhi_epi64(ab, cd));
            let ab = _mm_unpackhi_epi32(a, b);
            let cd = _mm_unpackhi_epi32(c, d);
            w.add(4 * i + 2).write(_mm_unpacklo_epi64(ab, cd));
            w.add(4 * i + 3).write(_mm_unpackhi_epi64(ab, cd));
        }
        let read = |i: usize| _mm256_loadu_si256(w.add(i).cast());
        for t in (16..64).step_by(2) {
            let word = next(read(t - 16), read(t - 15), read(t - 7), read(t - 2));
            _mm256_store_si256(w.add(t).cast(), word);
        }
        add_constants::<0>(schedule);
    }
}

#[inline(always)]
unsafe fn add_constants<const START: usize>(schedule: &mut Schedule) {
    // SAFETY: the even start selects initialized pairs of 16-byte rows.
    unsafe {
        for t in (START..64).step_by(2) {
            let p = schedule.rows.as_mut_ptr().add(t).cast::<__m256i>();
            let k = _mm256_load_si256(K.0.as_ptr().add(t).cast());
            _mm256_store_si256(p, _mm256_add_epi32(_mm256_load_si256(p), k));
        }
    }
}

// Four transposes seed the next group during the first block's rounds.
macro_rules! seed_rows {
    () => {
        r".macro cx_sched i,w0,w1,w2,w3,row
        .if \i == 0
            vmovq {t}, {ip:x}
            vmovdqu {m0:x}, [{t}+0]
            vmovdqu {m1:x}, [{t}+64]
            vmovdqu {m2:x}, [{t}+128]
            vmovdqu {m3:x}, [{t}+192]
            add {t}, 16
            vmovq {ip:x}, {t}
        .elseif \i == 1
            vpshufb {m0:x}, {m0:x}, {rev:x}
        .elseif \i == 2
            vpshufb {m1:x}, {m1:x}, {rev:x}
        .elseif \i == 4
            vpshufb {m2:x}, {m2:x}, {rev:x}
        .elseif \i == 5
            vpshufb {m3:x}, {m3:x}, {rev:x}
        .elseif \i == 6
            vpunpckldq {u:x}, {m0:x}, {m1:x}
        .elseif \i == 7
            vpunpckldq {v:x}, {m2:x}, {m3:x}
            vpunpcklqdq {s:x},{u:x},{v:x}
        .elseif \i == 8
            vpunpckhqdq {r:x},{u:x},{v:x}
        .elseif \i == 9
            vmovdqa [{q}+0],{s:x}
        .elseif \i == 10
            vmovdqa [{q}+16],{r:x}
            vpunpckhdq {u:x}, {m0:x}, {m1:x}
        .elseif \i == 11
            vpunpckhdq {v:x}, {m2:x}, {m3:x}
        .elseif \i == 12
            vpunpcklqdq {s:x},{u:x},{v:x}
        .elseif \i == 13
            vpunpckhqdq {r:x},{u:x},{v:x}
            vmovdqa [{q}+32],{s:x}
        .elseif \i == 14
            vmovdqa [{q}+48],{r:x}
        .elseif \i == 15
            add {q},64
        .endif
        .endm"
    };
}

// Once W[t-16] has supplied its last sum, its slot can hold W[t-16]+K[t-16].
macro_rules! extend_rows {
    () => {
        r".macro cx_sched i,w0,w1,w2,w3,row
        .if \i == 0
            vmovdqu {u}, [{q}-15*16]
            vpsrld {s}, {u}, 7
            vpslld {r}, {u}, 25
        .elseif \i == 1
            vpxor {s}, {s}, {r}
            vpsrld {r}, {u}, 18
            vpxor {s}, {s}, {r}
            vpslld {r}, {u}, 14
        .elseif \i == 2
            vpxor {s}, {s}, {r}
            vpsrld {r}, {u}, 3
            vmovdqa {u}, [{q}-2*16]
            vpxor {s}, {s}, {r}
        .elseif \i == 3
            vpaddd {s}, {s}, [{q}-16*16]
            vpsrld {v}, {u}, 17
            vpslld {r}, {u}, 15
        .elseif \i == 4
            vpaddd {s}, {s}, [{q}-7*16]
            vpxor {v}, {v}, {r}
            vpsrld {r}, {u}, 19
            vpxor {v}, {v}, {r}
        .elseif \i == 5
            vpslld {r}, {u}, 13
            vpxor {v}, {v}, {r}
            vpsrld {r}, {u}, 10
        .elseif \i == 6
            vpxor {v}, {v}, {r}
            vpaddd {s}, {s}, {v}
            vmovdqa {r}, [{q}+768]
        .else
            vmovdqa [{q}], {s}
            vpaddd {r}, {r}, [{q}-16*16]
            vmovdqa [{q}-16*16], {r}
            add {q}, 32
        .endif
        .endm"
    };
}

#[target_feature(enable = "avx,avx2,bmi2")]
#[inline(never)]
unsafe fn consume<const PIPE: bool>(
    state: &mut [u32; 8],
    current: &Schedule,
    next: &mut Schedule,
    input: &[u8],
) {
    let [a, b, c, d, e, f, g, h] = *state;
    let words = current.rows.as_ptr() as usize as u64;
    // From the whole schedule: expansion also reads the keys after the rows.
    let dest = next as *mut Schedule as usize as u64;
    let hp = state.as_mut_ptr() as usize as u64;
    // SAFETY: current holds 64 keyed rows. When pipelining, input holds four
    // blocks. Seeding and expansion initialize all rows of next in order.
    unsafe {
        let rev = load128(REVERSE.as_ptr());
        macro_rules! rounds {
            ($pipe:literal) => {
                core::arch::asm!(
                    r".macro cx_pre args:vararg
                    .endm",
                    scalar_rounds!(),
                    concat!(".if ",$pipe),
                    seed_rows!(),
                    r"
        mov {x:e}, {b:e}
        xor {x:e}, {c:e}
        .p2align 5
    5:
        cx_lo   0,16,0
        cx_hi  64,16,4
        cx_lo 128,16,8
        cx_hi 192,16,12
        add {p},256
        test {q:e},3*64
        jnz 5b
        cx_feed
        sub {p},1024-4
        .purgem cx_sched",
                    extend_rows!(),
                    r".else
        .macro cx_sched args:vararg
        .endm
        .endif
        .p2align 5
    3:",
                    concat!(".if !",$pipe),
                    r"mov {q:e},8
        .endif
        mov {x:e},{b:e}
        xor {x:e},{c:e}
        .p2align 5
    2:
        cx_lo  0,16,0
        cx_hi 64,16,4
        add {p},128",
                    concat!(".if ",$pipe),
                    r"test {q:e},7*32
        .else
        dec {q:e}
        .endif
        jnz 2b
        cx_feed
        sub {p},1024-4
        test {p:e},15
        jnz 3b",
                    end_rounds!(),
                    a = inout(reg) a => _, b = inout(reg) b => _, c = inout(reg) c => _, d = inout(reg) d => _,
                    e = inout(reg) e => _, f = inout(reg) f => _, g = inout(reg) g => _, h = inout(reg) h => _,
                    rot = out(reg) _, t = out(reg) _, x = out(reg) _, y = out(reg) _,
                    p = inout(reg) words => _, q = inout(reg) dest => _,
                    ip = inout(xmm_reg) input.as_ptr() as usize as u64 => _, hp = in(xmm_reg) hp,
                    rev = in(xmm_reg) rev, m0 = out(xmm_reg) _, m1 = out(xmm_reg) _,
                    m2 = out(xmm_reg) _, m3 = out(xmm_reg) _,
                    u = out(ymm_reg) _, v = out(ymm_reg) _, s = out(ymm_reg) _, r = out(ymm_reg) _,
                    options(nostack),
                )
            };
        }
        if PIPE {
            rounds!("1");
        } else {
            rounds!("0");
        }
    }
}

/// # Safety
/// AVX2 and BMI2 are enabled. The input contains at least four complete blocks.
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn compress<'a>(h: &mut [u32; 8], input: &'a [u8]) -> &'a [u8] {
    let mut groups = input.chunks_exact(4 * BLOCK);
    let first = groups.next().unwrap();
    // SAFETY: each group supplies four blocks. Prime keys all 64 rows.
    // The pipeline keys the first 48 as it goes, leaving the last 16 here.
    unsafe {
        // Literals, not a constructor: a returned Schedule was copied into place.
        let keys = *K.0.first_chunk().unwrap();
        let mut a = Schedule {
            rows: [MaybeUninit::uninit(); 64],
            keys,
        };
        let mut b = Schedule {
            rows: [MaybeUninit::uninit(); 64],
            keys,
        };
        let (mut current, mut next) = (&mut a, &mut b);
        prime(first, current);
        for group in &mut groups {
            consume::<true>(h, current, next, group);
            add_constants::<48>(next);
            core::mem::swap(&mut current, &mut next);
        }
        consume::<false>(h, current, next, &[]);
    }
    groups.remainder()
}
