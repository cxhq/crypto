//! Long multiplies can have operand-dependent latency on Armv7-M.
//! Use fixed-latency MUL for each 16-bit product and keep LLVM from fusing
//! the multiply and the 64-bit accumulation into UMLAL.

use core::arch::asm;

#[inline]
pub(super) fn times_five(x: u64) -> u64 {
    let mut lo = x as u32;
    let mut hi = (x >> 32) as u32;
    let shifted = x << 2;
    // SAFETY: the two instructions compute x + (x << 2) in registers.
    unsafe {
        asm!(
            "adds {lo}, {lo}, {a}",
            "adc {hi}, {hi}, {b}",
            lo = inout(reg) lo, hi = inout(reg) hi,
            a = in(reg) shifted as u32, b = in(reg) (shifted >> 32) as u32,
            options(pure, nomem, nostack)
        );
    }
    u64::from(lo) | (u64::from(hi) << 32)
}

/// The accumulator plus message and pending carry is below 5 * 2^64.
#[inline(never)]
pub(super) fn product(a: u128, b: u64) -> u128 {
    let mut columns = [0u64; 8];
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    for (i, &x) in a[..10].as_chunks::<2>().0.iter().enumerate() {
        let x = u32::from(u16::from_le_bytes(x));
        for (j, &y) in b.as_chunks::<2>().0.iter().enumerate() {
            let y = u32::from(u16::from_le_bytes(y));
            let term: u32;
            // SAFETY: a register-only product of two 16-bit integers fits u32.
            unsafe {
                asm!("mul {term}, {x}, {y}", term = out(reg) term, x = in(reg) x, y = in(reg) y,
                     options(pure, nomem, nostack, preserves_flags));
            }
            // Each column holds at most four products.
            columns[i + j] = columns[i + j].wrapping_add(u64::from(term));
        }
    }
    columns
        .into_iter()
        .rev()
        .fold(0u128, |p, c| (p << 16).wrapping_add(u128::from(c)))
}
