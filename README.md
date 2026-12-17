# cx-crypto

Cryptographic libraries in `no_std` Rust.

## Crate overview

### [`core/`](core)

| Crate | Description |
|---|---|
| [`cx-erase`](core/cx-erase) | Erase secrets explicitly or on drop. |
| [`cx-erase-derive`](core/cx-erase-derive) | Implements `#[derive(Erase)]`. |

### [`primitives/`](primitives)

| Crate | Description |
|---|---|
| [`cx-sha2`](primitives/cx-sha2) | SHA-256, SHA-384, and SHA-512. |
| [`cx-sha3`](primitives/cx-sha3) | SHA3-256, SHA3-512, SHAKE128, and SHAKE256. |
| [`cx-poly1305`](primitives/cx-poly1305) | Poly1305 one-time message authenticator. |

### [`crypto/`](crypto)

| Crate | Description |
|---|---|
| [`cx-kdf`](crypto/cx-kdf) | HMAC-SHA256 and HKDF-SHA256. |
| [`cx-transcript`](crypto/cx-transcript) | Domain-separated SHA-256 transcript hashing. |

## Security

Report security issues privately, as described in [SECURITY.md](SECURITY.md).

## License

Distributed under the [Apache License, Version 2.0](LICENSE-APACHE), without any warranty.

## AI use and internal review

The library is developed with AI models, mainly OpenAI's GPT and Anthropic's Claude.

Internal benchmarks and AI reviews are available at [crypto-audit.cryptax.com](https://crypto-audit.cryptax.com).
