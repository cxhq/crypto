use cx_erase::{Erase, Erasing};
use std::cell::Cell;

#[test]
fn erases_only_the_requested_storage() {
    for start in 1..=core::mem::size_of::<usize>() {
        for len in 0..=33 {
            let mut bytes = [0x55_u8; 48];
            let mut expected = bytes;
            expected[start..start + len].fill(0);
            bytes[start..start + len].erase();
            assert_eq!(bytes, expected);
        }
    }

    let mut words = [[u128::MAX; 3]; 2];
    words.erase();
    assert_eq!(words, [[0; 3]; 2]);
    let mut flags = [true; 3];
    flags.erase();
    assert_eq!(flags, [false; 3]);
    let mut floats = [f64::NAN, -0.0, f64::INFINITY];
    floats.erase();
    assert_eq!(floats.map(f64::to_bits), [0; 3]);
}

struct Secret<'a> {
    bytes: [u8; 8],
    drops: &'a Cell<usize>,
}

impl Erase for Secret<'_> {
    fn erase(&mut self) {
        self.bytes.erase();
    }
}

impl Drop for Secret<'_> {
    fn drop(&mut self) {
        assert_eq!(self.bytes, [0; 8]);
        self.drops.set(self.drops.get() + 1);
    }
}

#[test]
fn erases_before_the_inner_destructor() {
    let drops = Cell::new(0);
    let secret = || Secret {
        bytes: [0xaa; 8],
        drops: &drops,
    };
    let mut guarded = Erasing::new(secret());
    guarded.bytes[0] = 9;
    assert_eq!(guarded.bytes[0], 9);
    drop(guarded);
    assert_eq!(drops.get(), 1);

    let mut optional = Some(secret());
    optional.erase();
    assert!(optional.is_none());
    optional.erase();
    assert_eq!(drops.get(), 2);

    let mut guards = [Erasing::new(secret()), Erasing::new(secret())];
    guards.erase();
    assert!(guards.iter().all(|guard| guard.bytes == [0; 8]));
    drop(guards);
    assert_eq!(drops.get(), 4);

    #[cfg(feature = "alloc")]
    {
        let mut nested = vec![Box::new(secret()), Box::new(secret())];
        nested.erase();
        assert!(nested.is_empty());
        assert_eq!(drops.get(), 6);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn wipes_full_capacity_after_truncation() {
    fn check(mut v: Vec<u8>, capacity: usize) {
        assert!(v.is_empty());
        assert_eq!(v.capacity(), capacity);
        for byte in v.spare_capacity_mut() {
            // SAFETY: Erase initialized every byte in the retained allocation.
            assert_eq!(unsafe { byte.assume_init() }, 0);
        }
    }

    let mut bytes = Vec::with_capacity(65);
    bytes.resize(bytes.capacity(), 0xaa);
    let capacity = bytes.capacity();
    bytes.truncate(3);
    bytes.erase();
    check(bytes, capacity);

    for keep in [0, 3] {
        let mut text = String::with_capacity(32);
        text.push_str("sécret ünïcode");
        let capacity = text.capacity();
        while text.len() < capacity {
            text.push('x');
        }
        text.truncate(keep);
        text.erase();
        check(text.into_bytes(), capacity);
    }

    let mut empty = Vec::<u32>::new();
    empty.erase();
    let mut units = vec![(); 3];
    units.erase();
    assert!(units.is_empty());
}
