# cx-transcript

Domain-separated SHA-256 over length-prefixed items, starting with a tag. Each
item is encoded as `len(item) as u64 LE || item`, including empty items.
The full framed input must be shorter than 2⁶¹ bytes. Use a MAC for message
authentication.

`no_std` by default, with [`cx-sha2`] as the only runtime dependency.

## Usage

```rust
use cx_transcript::Transcript;

let mut t = Transcript::new(b"example/session-id/v1"); // tag: protocol and format version
t.append(b"party list");
t.append_u64(7);
let digest: [u8; 32] = t.finalize();
```

Use a versioned tag for each protocol format. Append per-run values as items
and agree on their order and encoding. The byte format is part of the API.

## Features

- **`erase`** wipes the SHA-256 state on drop.
- **`std`** enables runtime detection of the SHA-256 hardware backends.

## License

Apache-2.0

[`cx-sha2`]: https://crates.io/crates/cx-sha2
