use crate::Erase;
use alloc::{boxed::Box, string::String, vec::Vec};
use core::sync::atomic::{compiler_fence, Ordering};

impl<T: Erase + ?Sized> Erase for Box<T> {
    fn erase(&mut self) {
        (**self).erase();
    }
}

impl<T: Erase> Erase for Vec<T> {
    fn erase(&mut self) {
        self.as_mut_slice().erase();
        self.clear();

        // After dropping the elements we can also wipe padding, stale pointers
        // and bytes left behind by a previous truncate.
        let spare = self.spare_capacity_mut();
        let bytes = core::mem::size_of_val(spare);
        let ptr = spare.as_mut_ptr().cast::<u8>();
        for i in 0..bytes {
            // SAFETY: The entire allocation is now spare, exclusively borrowed
            // and writable as bytes. No T is constructed or read.
            unsafe { core::ptr::write_volatile(ptr.add(i), 0) };
        }
        compiler_fence(Ordering::SeqCst);
    }
}

impl Erase for String {
    fn erase(&mut self) {
        self.clear();
        // SAFETY: The vector stays empty, so the string remains valid UTF-8.
        unsafe { self.as_mut_vec() }.erase();
    }
}
