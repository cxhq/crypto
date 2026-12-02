# cx-poly1305

Poly1305 one-time authenticator from [RFC 8439]. The portable core uses radix
2⁶⁵, with AVX2 on x86, AVX-512F and IFMA on x86-64, and NEON on little-endian AArch64.
`no_std` by default, with no runtime dependencies.

**Use a fresh key for each message.** Derive one per message as in
ChaCha20-Poly1305.

## Usage

```rust
use cx_poly1305::Poly1305;

fn tag(key: &[u8; 32], chunks: &[&[u8]]) -> [u8; 16] {
    let mut mac = Poly1305::new(key);
    for chunk in chunks {
        mac.update(chunk);
    }
    mac.finalize()
}
```

For a single slice, use `cx_poly1305::poly1305(key, msg)`. Compare received
tags in constant time. The key and internal state are not zeroized on drop.

## Features

- **`std`** enables runtime detection for the x86 backends. In a default
  build, hardware selection uses compile-time target features.

## License

Apache-2.0

[RFC 8439]: https://www.rfc-editor.org/rfc/rfc8439
