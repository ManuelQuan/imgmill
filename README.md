# imgmill

A reliable, pure-Rust image processing core library and CLI tool (`lib + bin`), built for personal batch image workflows and offline Godot source asset preparation.

> **Status**: Active WIP (`S01-C` single-image `resize` slice, built layer-by-layer).
> - Layer 1 (`error` + `model`): Implemented & unit-tested
> - Layer 2 (`ops` geometry & resampling): Implemented & unit-tested
> - Layer 3 (`codec` I/O, limits & safe write): In progress
> - Layer 4 (`main.rs` CLI & end-to-end tests): Planned

## Design Goals

- **Isolated Domain Model (Owned Pixel Buffer)**: Core types (`Dimensions`, `PixelFormat`, `Image`, `ResizeOptions`, `DecodeLimits`) use standard library primitives (`NonZeroU32`, `checked_mul`) and never leak third-party `image` crate types into the public API.
- **Typed Error Boundary**: Library layer uses `thiserror` (`ImageError`), reserving `anyhow` strictly for the CLI entrypoint (`main.rs`) and exit-code mapping (`0` success, `1` runtime/I/O/safety error, `2` invalid CLI args, `3` reserved for batch partial failure).
- **Pure Rust Codecs**: JPEG, PNG, and lossless WebP via `image` with `default-features = false` (zero C dependencies).
- **Safety First**:
  - Decompression bomb limits by default: `16,384 px` max edge, `100,000,000` max total pixels, `512 MiB` max decode allocation.
  - Explicit metadata policy (`MetadataPolicy::StripAll` by default).
  - Never overwrites existing files without `--overwrite`, and blocks same-path input/output even when `--overwrite` is set.

## Planned Project Layout

```text
imgmill/
├── Cargo.toml
├── Cargo.lock
├── src/
│   ├── lib.rs          # Public library facade (no anyhow / image leakage)
│   ├── main.rs         # CLI entrypoint (WIP)
│   ├── error.rs        # Typed ImageError & exit-code classification
│   ├── model.rs        # Domain models, invariants & re-exports
│   ├── model/          # Submodules: image, format, resize, output
│   ├── ops.rs          # Pure in-memory dimension math & resampling
│   └── codec.rs        # Isolated decode/encode & safe file write (WIP)
└── tests/              # Integration tests
```

## Development Checks

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Planned CLI Usage (`S01-C`)

```bash
# Once Layer 3 & Layer 4 are completed:
imgmill resize <input> <output> --width 1280 --mode fit --filter high
```