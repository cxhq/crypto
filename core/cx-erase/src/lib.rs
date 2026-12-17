#![no_std]
#![doc = include_str!("../README.md")]

/// Derive `Erase` for a struct or enum.
///
/// ```
/// use cx_erase::Erase;
///
/// #[derive(Erase)]
/// struct Key([u8; 32]);
///
/// let mut key = Key([7; 32]);
/// key.erase();
/// assert_eq!(key.0, [0; 32]);
/// ```
///
/// For generic fields the derive infers bounds on type parameters and
/// associated types. It recognizes `PhantomData` by its final path segment.
/// If imported as `Marker`, put `#[erase(where Marker<T>: Erase)]` on the
/// struct or enum to replace the inferred bounds. The original bounds and
/// all field calls remain in effect.
///
/// ```compile_fail,E0277
/// use cx_erase::Erase;
/// struct Unsupported;
/// #[derive(Erase)]
/// #[erase(where T: Erase)]
/// struct Key<T>(T, Unsupported);
/// ```
///
/// The derive borrows each field mutably. Packed structs with potentially
/// unaligned fields and unions are unsupported.
///
/// ```compile_fail,E0793
/// #[repr(packed)]
/// #[derive(cx_erase::Erase)]
/// struct Packed(u8, u32);
/// ```
///
/// ```compile_fail
/// #[derive(cx_erase::Erase)]
/// union Key { bytes: [u8; 8], word: u64 }
/// ```
#[cfg(feature = "derive")]
pub use cx_erase_derive::Erase;

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
mod owned;

use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{compiler_fence, Ordering};

/// Wipes a value in place, leaving it valid to use or drop.
///
/// Primitive values are overwritten with zero using volatile stores followed
/// by a compiler fence. Arrays and slices erase each element. An `Option`
/// erases its contents before becoming `None`.
///
/// Implementations for composite types should call [`Erase::erase`] on each
/// sensitive field. An ordinary assignment to an unused value can be removed
/// by the compiler.
pub trait Erase {
    /// Erases the sensitive contents of this value.
    fn erase(&mut self);

    /// Erases each element. Primitive types share one fence across the slice.
    fn erase_slice(values: &mut [Self])
    where
        Self: Sized,
    {
        for value in values {
            value.erase();
        }
    }
}

#[inline]
fn wipe<T: Copy + Default>(values: &mut [T]) {
    for value in values {
        // SAFETY: Each reference is aligned and exclusive. The primitive
        // default is a valid zero value of its own type.
        unsafe { core::ptr::write_volatile(value, T::default()) };
    }
}

macro_rules! primitives {
    ($($t:ty),*) => {$(
        impl Erase for $t {
            #[inline]
            fn erase(&mut self) {
                Self::erase_slice(core::slice::from_mut(self));
            }

            #[inline]
            fn erase_slice(values: &mut [Self]) {
                wipe(values);
                compiler_fence(Ordering::SeqCst);
            }
        }
    )*};
}

primitives!(u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, bool);

impl Erase for u8 {
    #[inline]
    fn erase(&mut self) {
        wipe(core::slice::from_mut(self));
        compiler_fence(Ordering::SeqCst);
    }

    #[inline]
    fn erase_slice(bytes: &mut [u8]) {
        // SAFETY: Every bit pattern is a valid usize. The three slices are
        // disjoint and the middle one has word alignment.
        let (head, words, tail) = unsafe { bytes.align_to_mut::<usize>() };
        wipe(head);
        wipe(words);
        wipe(tail);
        compiler_fence(Ordering::SeqCst);
    }
}

impl<T: Erase> Erase for [T] {
    #[inline]
    fn erase(&mut self) {
        T::erase_slice(self);
    }
}

impl<T: Erase, const N: usize> Erase for [T; N] {
    #[inline]
    fn erase(&mut self) {
        T::erase_slice(self);
    }
}

impl<T: Erase> Erase for Option<T> {
    fn erase(&mut self) {
        if let Some(value) = self {
            value.erase();
            *self = None;
        }
    }
}

impl<T: ?Sized> Erase for PhantomData<T> {
    fn erase(&mut self) {}
}

impl Erase for () {
    fn erase(&mut self) {}
}

/// Owns a value and calls [`Erase::erase`] on it before its destructor runs.
///
/// Access the value by dereferencing the guard. Replacing the value through
/// a mutable reference does not erase the old value. Erase it first.
#[must_use]
pub struct Erasing<T: Erase>(T);

impl<T: Erase> Erasing<T> {
    /// Takes ownership of the value. Prefer filling sensitive data in place.
    #[inline]
    pub fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Erase> Deref for Erasing<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Erase> DerefMut for Erasing<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Erase> Erase for Erasing<T> {
    #[inline]
    fn erase(&mut self) {
        self.0.erase();
    }
}

impl<T: Erase> Drop for Erasing<T> {
    #[inline]
    fn drop(&mut self) {
        self.erase();
    }
}
