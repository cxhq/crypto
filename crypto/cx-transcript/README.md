# cx-transcript

Domain-separated hashing with one framing convention: a tag, then items, each absorbed as
`len(item) as u64 LE || item`, all under SHA-256 (from [`cx-sha2`]).

Length prefixes preserve item boundaries, including empty items. Callers agree on
the field order and encoding for each tag. The framed input must be shorter than
2⁶¹ bytes, including the tag and all length fields. Use a MAC for message authentication.

`no_std`, no runtime dependencies beyond `cx-sha2`.

## Usage

```rust
use cx_transcript::Transcript;

let mut t = Transcript::new(b"example/session-id/v1"); // tag: protocol and format version
t.append(b"party list");
t.append_u64(7);
let digest: [u8; 32] = t.finalize();
```

Tags name the protocol and format version; bump the version when a tag's meaning changes.
Per-run values (which session, which pair) are appended as items, not built into the tag.

The byte format is part of the crate's API: a change to it is a breaking release.

## Features

- **`std`**: forwards to `cx-sha2/std` (runtime detection of the SHA-256 hardware backends).

## License

Apache-2.0

[`cx-sha2`]: https://crates.io/crates/cx-sha2
