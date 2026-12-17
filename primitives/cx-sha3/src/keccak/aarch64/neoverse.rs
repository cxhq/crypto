//! Scalar `Keccak-f[1600]` for Neoverse V1 and V2.
//!
//! Bulk measurements on Neoverse V2 favor this schedule over the generic rounds.
//! The lanes keep their rotated representation across absorb blocks. Within a group,
//! pi only renames registers. The output operands undo that renaming at the boundary.

use super::super::RC;

#[inline(always)]
pub(super) fn rounds(state: &mut [u64; 25]) {
    for group in RC.chunks_exact(12) {
        // SAFETY: the rounds read one constant per round, use 32 bytes of aligned
        // stack scratch, and restore SP. All lane inputs and outputs are explicit.
        unsafe {
            core::arch::asm!(
                include_str!("rounds.S"),
                inout("x0") state[0] => state[0],
                inout("x1") state[1] => state[4],
                inout("x2") state[2] => state[3],
                inout("x3") state[3] => state[2],
                inout("x4") state[4] => state[1],
                inout("x5") state[5] => state[20],
                inout("x6") state[6] => state[24],
                inout("x7") state[7] => state[23],
                inout("x8") state[8] => state[22],
                inout("x9") state[9] => state[21],
                inout("x10") state[10] => state[15],
                inout("x11") state[11] => state[19],
                inout("x12") state[12] => state[18],
                inout("x13") state[13] => state[17],
                inout("x14") state[14] => state[16],
                inout("x15") state[15] => state[10],
                inout("x16") state[16] => state[14],
                inout("x17") state[17] => state[13],
                inout("x20") state[18] => state[12],
                inout("x21") state[19] => state[11],
                inout("x22") state[20] => state[5],
                inout("x23") state[21] => state[9],
                inout("x24") state[22] => state[8],
                inout("x25") state[23] => state[7],
                inout("x26") state[24] => state[6],
                inout("x27") group.as_ptr() as u64 => _,
                out("x28") _, out("x30") _,
                options(preserves_flags),
            );
        }
    }
}

#[inline]
pub(super) fn detected() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static NEOVERSE: AtomicU8 = AtomicU8::new(0);
    match NEOVERSE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = super::super::armv8::midr().map_or(false, |midr| {
                (midr >> 24) & 0xff == 0x41 && matches!((midr >> 4) & 0xfff, 0xd40 | 0xd4f)
            });
            NEOVERSE.store(if yes { 2 } else { 1 }, Relaxed);
            yes
        }
    }
}
