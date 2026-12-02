# cx-sha2

SHA-256 / SHA-384 / SHA-512, with hardware acceleration.

Concrete, trait-free hash primitives from [FIPS 180-4], with no runtime
dependencies. SHA-256 can use SHA-NI or, on x86-64, AVX2 with BMI2.
SHA-384/512 can use AVX2. On AArch64, the crate can use Arm SHA instructions.
All targets have a portable fallback.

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
- Without `std`, use target features to select acceleration for a known CPU.
  On x86, use `+sha,+sse2,+ssse3` for SHA-256 and `+avx2` for SHA-384/512.
  On x86-64, `+avx2,+bmi2` enables the SHA-256 fallback and faster
  scalar rounds for SHA-384/512.
  On AArch64, use `+sha2,+sha3`.

## License

Apache-2.0

[FIPS 180-4]: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf
