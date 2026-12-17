# cx-kdf

HMAC-SHA256 ([RFC 2104]) and HKDF-SHA256 ([RFC 5869]), over [`cx-sha2`].

Allocation-free and `no_std` by default.

## Usage

```rust
use cx_kdf::{hkdf, hmac_sha256};

let tag = hmac_sha256(b"key", b"message"); // [u8; 32]

let mut okm = [0u8; 42];
hkdf(b"salt", b"input key material", b"context", &mut okm).unwrap();
```

Use `hkdf_extract` and `hkdf_expand` to run the two steps separately.
Expand requires a PRK of at least 32 bytes. HKDF supports up to 8,160 output bytes.

## Features

- **`erase`** wipes internal key buffers, keyed SHA-256 states and intermediate
  keys on drop. The caller owns the inputs and outputs. Temporary copies may remain.
- **`std`** enables runtime CPU detection for SHA-256.

## License

Apache-2.0

[RFC 2104]: https://www.rfc-editor.org/rfc/rfc2104
[RFC 5869]: https://www.rfc-editor.org/rfc/rfc5869
[`cx-sha2`]: https://crates.io/crates/cx-sha2
