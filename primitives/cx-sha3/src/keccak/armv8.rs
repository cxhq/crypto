//! `Keccak-f[1600]` using the Arm SHA-3 extension.
//!
//! `eor3`, `rax1`, `xar` and `bcax` take two cycles on each of four vector pipes on the cores
//! this was measured on (Oryon, Apple M4). A round is 66 such ops against a dependency chain
//! of five, so its cost is set by how the scheduler orders them. Two things follow:
//!
//! - The ops of a round are in a tuned order, and five theta terms of the next round start
//!   before the last chi ops of the current one.
//! - Blocks are separated by a short pause. Oryon binds each op to one of four queues at
//!   dispatch. When dispatch stays rounds ahead of execution the binding degrades, and after
//!   about 30 rounds a round costs up to a fifth more. Holding the front end for 24 cycles
//!   lets the queues drain. Removing the pause at 1 MiB
//!   costs 7.8-14.7% on Oryon and 1.2-1.5% on M4.

use super::RC;
use core::arch::asm;
use core::ptr;

/// Whether to use this kernel: the CPU has the SHA-3 instructions and they are fast there.
///
/// Without `std`, a build for `+sha3` uses the kernel on every core.
#[inline]
pub(crate) fn detected() -> bool {
    #[cfg(feature = "std")]
    {
        supported() && fast_sha3()
    }
    #[cfg(not(feature = "std"))]
    {
        supported()
    }
}

/// Whether the CPU has the SHA-3 instructions.
#[inline]
pub(crate) fn supported() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sha3")
    }
}

/// Whether the SHA-3 instructions beat the scalar rounds on this core.
///
/// Measured: they win on Apple (M4, A17 Pro) and on Qualcomm Oryon, and lose by nearly half on
/// Arm Neoverse V1 and V2, where the scalar rounds keep pace with the best published code. Arm's
/// own cores are assumed to behave like Neoverse.
#[cfg(feature = "std")]
fn fast_sha3() -> bool {
    if cfg!(target_vendor = "apple") {
        return true;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0: not yet known, 1: no, 2: yes.
        static CACHE: AtomicU8 = AtomicU8::new(0);
        match CACHE.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
        let yes = midr().map_or(false, |midr| {
            let implementer = (midr >> 24) & 0xff;
            let part = (midr >> 4) & 0xfff;
            // Qualcomm Oryon.
            implementer == 0x51 && part == 0x001
        });
        CACHE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
        yes
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        false
    }
}

/// MIDR_EL1 of the current core, if the kernel lets user space read it.
#[cfg(all(feature = "std", any(target_os = "linux", target_os = "android")))]
pub(super) fn midr() -> Option<u64> {
    use core::ffi::c_ulong;
    extern "C" {
        fn getauxval(kind: c_ulong) -> c_ulong;
    }
    const AT_HWCAP: c_ulong = 16;
    const HWCAP_CPUID: c_ulong = 1 << 11;
    // SAFETY: every Linux and Android C library provides getauxval; it has no preconditions.
    if unsafe { getauxval(AT_HWCAP) } & HWCAP_CPUID == 0 {
        return None;
    }
    let midr: u64;
    // SAFETY: with HWCAP_CPUID the kernel emulates reads of MIDR_EL1 from user space.
    unsafe { asm!("mrs {}, midr_el1", out(reg) midr, options(nomem, nostack, preserves_flags)) };
    Some(midr)
}

/// Permute once if `blocks` is empty. Otherwise absorb and permute each block.
///
/// # Safety
/// The CPU must support NEON and SHA-3. Nonempty input must consist of
/// entire blocks of `rate` bytes (72, 136, or 168).
#[inline]
#[target_feature(enable = "neon,sha3")]
pub(crate) unsafe fn permute(state: &mut [u64; 25], blocks: &[u8], rate: usize) {
    debug_assert!(
        blocks.is_empty() || (matches!(rate, 72 | 136 | 168) && blocks.len() % rate == 0)
    );
    // SAFETY: the caller checked the CPU features and supplies complete blocks. With a state
    // and no last block, `sponge` reads and writes the state only.
    unsafe {
        sponge(
            state.as_mut_ptr(),
            blocks,
            rate,
            ptr::null(),
            ptr::null_mut(),
            0,
        )
    }
}

/// One-shot sponge: absorb `data` padded with `domain`, write the first `out.len()` bytes.
///
/// The state stays in registers from the first block to the output. That leaves few enough
/// stores per digest for consecutive short digests to overlap in the out-of-order window.
///
/// # Safety
/// The CPU must support NEON and SHA-3. `rate` is 72, 136, or 168 and `out.len()` is 32 or 64.
#[inline]
#[target_feature(enable = "neon,sha3")]
pub(crate) unsafe fn digest(data: &[u8], rate: usize, domain: u8, out: &mut [u8]) {
    debug_assert!(matches!(rate, 72 | 136 | 168) && matches!(out.len(), 32 | 64));
    let (blocks, tail) = data.split_at(data.len() - data.len() % rate);
    // Build the padded last block from whole lanes, so each lane load in `sponge` forwards
    // from a single store.
    let mut last = [0u64; 21];
    let mut words = tail.chunks_exact(8);
    for (lane, word) in last.iter_mut().zip(words.by_ref()) {
        *lane = u64::from_le_bytes(word.try_into().unwrap());
    }
    let mut partial = u64::from(domain);
    for &byte in words.remainder().iter().rev() {
        partial = (partial << 8) | u64::from(byte);
    }
    last[tail.len() / 8] = partial;
    last[rate / 8 - 1] ^= 1 << 63;
    // SAFETY: the caller checked the CPU features. `blocks` holds complete blocks, `last` holds
    // one more block of `rate` bytes, and `out` has room for `out.len()` (32 or 64) bytes.
    unsafe {
        sponge(
            ptr::null_mut(),
            blocks,
            rate,
            last.as_ptr().cast(),
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

/// Absorb `blocks`, then the block at `last` unless it is null, permuting after each. With no
/// input at all, permute once. A null `state` starts from zero and writes `outlen` bytes of the
/// result to `out`; otherwise the state is read and written back.
///
/// # Safety
/// The CPU must support NEON and SHA-3. `blocks` consists of entire blocks of `rate` bytes
/// (72, 136, or 168) and `last`, if not null, points to one more. Either `state` points to 25
/// lanes, or it is null, `last` is not, and `out` points to `outlen` (32 or 64) writable bytes.
#[target_feature(enable = "neon,sha3")]
#[inline(never)]
unsafe fn sponge(
    state: *mut u64,
    blocks: &[u8],
    rate: usize,
    last: *const u8,
    out: *mut u8,
    outlen: usize,
) {
    // At round entry v(5*y+x) holds A[x,y] in its low 64 bits.
    // SAFETY: the caller checked the CPU features. Loads cover the state, the blocks and the
    // last block exactly; stores cover the state or `outlen` bytes of `out`. The inner loop
    // traverses RC once per permutation.
    unsafe {
        asm!(

            "cbz {state}, 7f",
            "ldp d0, d1, [{state}, #0]",
            "ldp d2, d3, [{state}, #16]",
            "ldp d4, d5, [{state}, #32]",
            "ldp d6, d7, [{state}, #48]",
            "ldp d8, d9, [{state}, #64]",
            "ldp d10, d11, [{state}, #80]",
            "ldp d12, d13, [{state}, #96]",
            "ldp d14, d15, [{state}, #112]",
            "ldp d16, d17, [{state}, #128]",
            "ldp d18, d19, [{state}, #144]",
            "ldp d20, d21, [{state}, #160]",
            "ldp d22, d23, [{state}, #176]",
            "ldr d24, [{state}, #192]",
            "b 9f",
            "7:",
            "movi d0, #0",
            "movi d1, #0",
            "movi d2, #0",
            "movi d3, #0",
            "movi d4, #0",
            "movi d5, #0",
            "movi d6, #0",
            "movi d7, #0",
            "movi d8, #0",
            "movi d9, #0",
            "movi d10, #0",
            "movi d11, #0",
            "movi d12, #0",
            "movi d13, #0",
            "movi d14, #0",
            "movi d15, #0",
            "movi d16, #0",
            "movi d17, #0",
            "movi d18, #0",
            "movi d19, #0",
            "movi d20, #0",
            "movi d21, #0",
            "movi d22, #0",
            "movi d23, #0",
            "movi d24, #0",
            "9:",
            "cmp {input}, {limit}",
            "b.ne 3f",
            "cbz {last}, 4f",
            "mov {input}, {last}",
            "add {limit}, {last}, {rate}",
            "mov {last}, #0",
            "3:",
            // Byte-element loads accept any input alignment, even with alignment checking enabled.
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v0.16b, v0.16b, v25.16b",
            "eor v1.16b, v1.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v2.16b, v2.16b, v25.16b",
            "eor v3.16b, v3.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v4.16b, v4.16b, v25.16b",
            "eor v5.16b, v5.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v6.16b, v6.16b, v25.16b",
            "eor v7.16b, v7.16b, v26.16b",
            "ld1 {{v25.8b}}, [{input}], #8",
            "eor v8.16b, v8.16b, v25.16b",
            "cmp {rate}, #72",
            "b.eq 4f",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v9.16b, v9.16b, v25.16b",
            "eor v10.16b, v10.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v11.16b, v11.16b, v25.16b",
            "eor v12.16b, v12.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v13.16b, v13.16b, v25.16b",
            "eor v14.16b, v14.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v15.16b, v15.16b, v25.16b",
            "eor v16.16b, v16.16b, v26.16b",
            "cmp {rate}, #136",
            "b.eq 4f",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v17.16b, v17.16b, v25.16b",
            "eor v18.16b, v18.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v19.16b, v19.16b, v25.16b",
            "eor v20.16b, v20.16b, v26.16b",
            "4:",
            // Theta terms that the round loop computes one round ahead.
            "eor3 v25.16b, v10.16b, v15.16b, v20.16b",
            "eor3 v30.16b, v13.16b, v18.16b, v3.16b",
            "eor3 v26.16b, v12.16b, v17.16b, v22.16b",
            "eor3 v27.16b, v30.16b, v23.16b, v8.16b",
            "eor3 v28.16b, v4.16b, v19.16b, v24.16b",
            "mov {rc}, {base}",
            "2:",
            // One round: theta, rho and pi, chi and iota, interleaved. The order is tuned (see module docs).
            "eor3 v25.16b, v25.16b, v5.16b, v0.16b",
            "eor3 v29.16b, v16.16b, v21.16b, v1.16b",
            "eor3 v29.16b, v29.16b, v6.16b, v11.16b",
            "eor3 v26.16b, v26.16b, v7.16b, v2.16b",
            "eor3 v28.16b, v28.16b, v9.16b, v14.16b",
            "rax1 v30.2d, v28.2d, v29.2d",
            "rax1 v28.2d, v26.2d, v28.2d",
            "rax1 v26.2d, v25.2d, v26.2d",
            "rax1 v29.2d, v29.2d, v27.2d",
            "rax1 v25.2d, v27.2d, v25.2d",
            "xar v27.2d, v24.2d, v25.2d, #50",
            "xar v31.2d, v3.2d, v28.2d, #36",
            "xar v3.2d, v7.2d, v29.2d, #58",
            "xar v1.2d, v1.2d, v26.2d, #63",
            "xar v23.2d, v23.2d, v28.2d, #8",
            "xar v24.2d, v21.2d, v26.2d, #62",
            "xar v7.2d, v6.2d, v26.2d, #20",
            "xar v17.2d, v17.2d, v29.2d, #49",
            "xar v6.2d, v10.2d, v30.2d, #61",
            "xar v21.2d, v4.2d, v25.2d, #37",
            "xar v4.2d, v2.2d, v29.2d, #2",
            "xar v9.2d, v9.2d, v25.2d, #44",
            "xar v8.2d, v8.2d, v28.2d, #9",
            "xar v10.2d, v13.2d, v28.2d, #39",
            "xar v14.2d, v14.2d, v25.2d, #25",
            "xar v2.2d, v12.2d, v29.2d, #21",
            "xar v13.2d, v5.2d, v30.2d, #28",
            "eor v0.16b, v0.16b, v30.16b",
            "xar v5.2d, v15.2d, v30.2d, #23",
            "xar v11.2d, v11.2d, v26.2d, #54",
            "xar v28.2d, v18.2d, v28.2d, #43",
            "xar v30.2d, v20.2d, v30.2d, #46",
            "xar v26.2d, v16.2d, v26.2d, #19",
            "bcax v16.16b, v13.16b, v17.16b, v11.16b",
            "xar v25.2d, v19.2d, v25.2d, #56",
            "bcax v18.16b, v17.16b, v21.16b, v23.16b",
            "bcax v15.16b, v21.16b, v11.16b, v13.16b",
            "bcax v12.16b, v10.16b, v30.16b, v25.16b",
            "xar v29.2d, v22.2d, v29.2d, #3",
            "bcax v17.16b, v11.16b, v23.16b, v17.16b",
            "bcax v11.16b, v3.16b, v25.16b, v10.16b",
            "bcax v20.16b, v4.16b, v14.16b, v8.16b",
            "bcax v19.16b, v23.16b, v13.16b, v21.16b",
            "bcax v13.16b, v25.16b, v1.16b, v30.16b",
            "bcax v21.16b, v8.16b, v5.16b, v14.16b",
            "bcax v22.16b, v14.16b, v24.16b, v5.16b",
            "bcax v23.16b, v5.16b, v4.16b, v24.16b",
            "bcax v14.16b, v30.16b, v3.16b, v1.16b",
            "bcax v5.16b, v31.16b, v6.16b, v9.16b",
            "bcax v10.16b, v1.16b, v10.16b, v3.16b",
            "bcax v3.16b, v28.16b, v0.16b, v27.16b",
            "bcax v30.16b, v0.16b, v2.16b, v7.16b",
            "bcax v1.16b, v7.16b, v28.16b, v2.16b",
            "eor3 v25.16b, v10.16b, v15.16b, v20.16b",
            "bcax v24.16b, v24.16b, v8.16b, v4.16b",
            "bcax v4.16b, v27.16b, v7.16b, v0.16b",
            "bcax v7.16b, v6.16b, v29.16b, v26.16b",
            "ldr d0, [{rc}], #8",
            "eor v0.16b, v30.16b, v0.16b",
            "eor3 v30.16b, v13.16b, v18.16b, v3.16b",
            "bcax v6.16b, v9.16b, v26.16b, v6.16b",
            "bcax v8.16b, v26.16b, v31.16b, v29.16b",
            "bcax v2.16b, v2.16b, v27.16b, v28.16b",
            "eor3 v26.16b, v12.16b, v17.16b, v22.16b",
            "eor3 v27.16b, v30.16b, v23.16b, v8.16b",
            "eor3 v28.16b, v4.16b, v19.16b, v24.16b",
            "bcax v9.16b, v29.16b, v9.16b, v31.16b",
            "cmp {rc}, {end}",
            "b.ne 2b",
            "cmp {input}, {limit}",
            "b.ne 8f",
            "cbz {last}, 5f",
            "mov {input}, {last}",
            "add {limit}, {last}, {rate}",
            "mov {last}, #0",
            "8:",
            // Let the queues drain before the next block (see module docs).
            "mov {spin}, #24",
            "6:",
            "subs {spin}, {spin}, #1",
            "b.ne 6b",
            "b 3b",
            "5:",
            "cbz {state}, 20f",
            "stp d0, d1, [{state}, #0]",
            "stp d2, d3, [{state}, #16]",
            "stp d4, d5, [{state}, #32]",
            "stp d6, d7, [{state}, #48]",
            "stp d8, d9, [{state}, #64]",
            "stp d10, d11, [{state}, #80]",
            "stp d12, d13, [{state}, #96]",
            "stp d14, d15, [{state}, #112]",
            "stp d16, d17, [{state}, #128]",
            "stp d18, d19, [{state}, #144]",
            "stp d20, d21, [{state}, #160]",
            "stp d22, d23, [{state}, #176]",
            "str d24, [{state}, #192]",
            "b 30f",
            "20:",
            // The caller's output may have only byte alignment, even with alignment traps on.
            "st1 {{v0.8b, v1.8b, v2.8b, v3.8b}}, [{out}], #32",
            "cmp {outlen}, #32",
            "b.eq 30f",
            "st1 {{v4.8b, v5.8b, v6.8b, v7.8b}}, [{out}]",
            "30:",
            state = in(reg) state,
            input = inout(reg) blocks.as_ptr() => _,
            limit = inout(reg) blocks.as_ptr().add(blocks.len()) => _,
            rate = in(reg) rate,
            last = inout(reg) last => _,
            out = inout(reg) out => _,
            outlen = in(reg) outlen,
            rc = out(reg) _,
            base = in(reg) RC.as_ptr(),
            end = in(reg) RC.as_ptr().add(RC.len()),
            spin = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack)
        );
    }
}
