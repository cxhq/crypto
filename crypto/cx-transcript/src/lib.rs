//! Domain-separated hashing with SHA-256.
//!
//! The tag and each appended item are encoded as an eight-byte little-endian length
//! followed by the bytes. This fixes item boundaries even for empty values.
//! Use a unique, versioned tag for each format and agree on the order and encoding
//! of its fields.
//!
//! The framed input, including the tag and all length fields, must be shorter than
//! 2⁶¹ bytes. The digest inherits SHA-256's length-extension property. For message
//! authentication, use a MAC.
//!
//! Enable `erase` to wipe the underlying SHA-256 state on drop.

#![cfg_attr(not(feature = "std"), no_std)]

use cx_sha2::Sha256;

/// A domain-separated hash under construction. Append items, then [`finalize`](Self::finalize).
pub struct Transcript(Sha256);

impl Transcript {
    /// Start a transcript under a protocol tag, typically a byte string literal.
    pub fn new(tag: &'static [u8]) -> Self {
        let mut t = Self(Sha256::new());
        t.append(tag);
        t
    }

    /// Absorb one length-prefixed item, including fixed-width or empty items.
    pub fn append(&mut self, item: &[u8]) {
        self.0.update(&(item.len() as u64).to_le_bytes());
        self.0.update(item);
    }

    /// Absorb an integer (party id, count, index) as its 8 LE bytes, framed like any item.
    pub fn append_u64(&mut self, x: u64) {
        self.append(&x.to_le_bytes());
    }

    /// Returns the 32-byte transcript digest.
    pub fn finalize(self) -> [u8; 32] {
        self.0.finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(build: impl FnOnce(&mut Transcript)) -> [u8; 32] {
        let mut t = Transcript::new(b"cx-transcript/test/v1");
        build(&mut t);
        t.finalize()
    }

    #[test]
    fn boundaries_are_injective() {
        // The classic ambiguity the framing exists to kill: same concatenation, different splits.
        let ab_c = h(|t| {
            t.append(b"ab");
            t.append(b"c");
        });
        let a_bc = h(|t| {
            t.append(b"a");
            t.append(b"bc");
        });
        let abc = h(|t| t.append(b"abc"));
        let c_ab = h(|t| {
            t.append(b"c");
            t.append(b"ab");
        });
        assert_ne!(ab_c, a_bc);
        assert_ne!(ab_c, abc);
        assert_ne!(a_bc, abc);
        assert_ne!(ab_c, c_ab);
        // An empty item is an item.
        assert_ne!(h(|t| t.append(b"")), h(|_| {}));
    }

    #[test]
    fn empty_tag_and_item_have_length_fields() {
        assert_eq!(Transcript::new(b"").finalize(), Sha256::digest(&[0; 8]));
        let mut t = Transcript::new(b"");
        t.append(b"");
        assert_eq!(t.finalize(), Sha256::digest(&[0; 16]));
    }

    #[test]
    fn tags_need_not_be_prefix_free() {
        let mut a = Transcript::new(b"cx-x/pair/v1");
        a.append(b"2");
        let mut b = Transcript::new(b"cx-x/pair/v12");
        b.append(b"");
        // Unframed, both would absorb `cx-x/pair/v12` at the front.
        assert_ne!(a.finalize(), b.finalize());
    }

    #[test]
    fn append_u64_is_append_of_its_le_bytes() {
        let a = h(|t| t.append_u64(7));
        let b = h(|t| t.append(&7u64.to_le_bytes()));
        assert_eq!(a, b);
    }

    /// Pins the framing byte layout. If this breaks, the wire/label format of every consumer
    /// changed: that must be a deliberate, workspace-wide version bump, never an accident.
    #[test]
    fn framing_is_pinned() {
        let mut t = Transcript::new(b"cx-transcript/kat/v1");
        t.append(b"item");
        t.append_u64(3);
        let d = t.finalize();
        let mut hex = [0u8; 64];
        for (i, b) in d.iter().enumerate() {
            let x = b"0123456789abcdef";
            hex[2 * i] = x[(b >> 4) as usize];
            hex[2 * i + 1] = x[(b & 15) as usize];
        }
        assert_eq!(
            core::str::from_utf8(&hex).unwrap(),
            "1949669daff517b220ada8061a5e817cc621eabb7f282ed291c828b0544c9f1e",
        );
    }
}
