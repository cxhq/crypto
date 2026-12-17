# cx-sha2

SHA-256, SHA-384 and SHA-512 from
[FIPS 180-4](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf), with hardware
acceleration and no dependencies by default.

Enable `erase` to wipe buffered input, chaining values and midstates on drop.
Temporary copies may remain.

## Usage

```rust
use cx_sha2::Sha256;

let digest = Sha256::digest(b"abc"); // one-shot

let mut h = Sha256::new(); // streaming
h.update(b"ab");
h.update(b"c");
assert_eq!(h.finalize(), digest);
```

The example also works with `Sha384` (48 bytes) and `Sha512` (64 bytes).

## Features

The default `std` feature enables runtime CPU detection, including AVX-512
dispatch. On iOS, detecting SHA-512 instructions requires Rust 1.99 or later.

Disable default features for `no_std` and use `-C target-feature` for acceleration.

| Target | Target features |
| --- | --- |
| x86 and x86-64 | `+sha,+sse2,+ssse3` for SHA-256 |
| x86-64 | `+avx2,+bmi2` for SHA-256, SHA-384, and SHA-512 |
| Little-endian AArch64 | `+sha2,+sha3` |

## License

Apache-2.0
