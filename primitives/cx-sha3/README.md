# cx-sha3

SHA3-256, SHA3-512, SHAKE128, and SHAKE256 from [FIPS 202].
The default build uses `std` and has no external runtime dependencies.

## Usage

```rust
use cx_sha3::{Sha3_256, Shake128};

let hash = Sha3_256::digest(b"abc");

// SHAKE is an extendable-output function: squeeze any number of bytes.
let mut out = [0u8; 64];
Shake128::digest_xof(b"abc", &mut out);
```

## Features

Enable `erase` to wipe the sponge on drop. Temporary copies may remain.

The default `std` feature selects a backend at run time. Disable default features
for `no_std` and use `-C target-feature` to enable acceleration at compile time.

| Target | Target features |
| --- | --- |
| Little-endian AArch64 with 64-bit pointers and NEON | `+sha3` |
| x86-64 | `+bmi1,+bmi2`, `+avx2,+bmi1`, or `+avx2,+avx512f,+avx512vl` (Rust 1.89+ for AVX-512) |

The `thumbv7m-*`, `thumbv7em-*`, and `thumbv8m.main-*` targets use a Thumb-2
kernel. Its assembly uses 488 bytes of stack outside compiler stack reports.
Debugger backtraces may stop inside the kernel.

## License

Apache-2.0

[FIPS 202]: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.202.pdf
