# cx-sha2

SHA-256, SHA-384 and SHA-512 from
[FIPS 180-4](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf), with hardware
acceleration and no dependencies.

This crate does not erase memory after use.

## Usage

```rust
use cx_sha2::Sha256;

let digest = Sha256::digest(b"abc"); // one-shot

let mut h = Sha256::new(); // streaming
h.update(b"ab");
h.update(b"c");
assert_eq!(h.finalize(), digest);
```

`Sha384` and `Sha512` share the API, returning `[u8; 48]` / `[u8; 64]`.

## Features

- **`std`** *(default)* enables runtime CPU detection for the hardware backends.
  On iOS, runtime detection of the SHA-512 instructions needs Rust 1.99 or later.
- Without `std`, use target features to select acceleration for a known CPU.
  On x86, use `+sha,+sse2,+ssse3` for SHA-256.
  On x86-64, `+avx2,+bmi2` enables the SHA-256 fallback and the SHA-384/512
  backend. The AVX-512 path needs `std`, because only CPUID tells the CPU family.
  On AArch64, use `+sha2,+sha3`.

## License

Apache-2.0
