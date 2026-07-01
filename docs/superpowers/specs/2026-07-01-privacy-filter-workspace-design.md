# Privacy Filter Workspace Design

## Goal

Turn the current single binary into a Cargo workspace with five crates:

- `privacy-filter`: reusable ONNX model library.
- `privacy-filter-cli`: command-line interface for running the model.
- `privacy-filter-serve`: small HTTP service for running the model.
- `privacy-filter-download`: model asset download and cache management.
- `privacy-filter-bench`: benchmark-only command-line interface.

The library must take explicit paths to the model and tokenizer. Cache discovery
and download policy belong outside the model crate.

## Current State

The repo is a fresh Rust binary crate. `src/main.rs` currently owns all behavior:
argument parsing, tokenizer/model loading, ONNX session setup, forward pass,
span decoding, redaction, and benchmarking. It hard-codes `model_q4.onnx` and
`tokenizer.json` relative to `CARGO_MANIFEST_DIR`.

The workspace conversion should preserve the existing inference behavior while
making the path and cache boundaries explicit.

## Workspace Layout

The root `Cargo.toml` becomes a virtual workspace manifest:

```toml
[workspace]
members = [
  "crates/privacy-filter",
  "crates/privacy-filter-cli",
  "crates/privacy-filter-bench",
  "crates/privacy-filter-serve",
  "crates/privacy-filter-download",
]
resolver = "3"
```

Shared versions for common dependencies can live under
`[workspace.dependencies]` when that reduces duplication.

## Crate Responsibilities

### `privacy-filter`

This is the reusable model crate. It owns:

- ONNX Runtime session setup.
- Tokenizer loading.
- Tokenization and input tensor construction.
- Forward pass execution.
- Logit shape validation.
- BIO label decoding into spans.
- Redaction helpers.

Public API:

- `PrivacyFilter::from_paths(model_path, tokenizer_path) -> Result<Self>`
- `PrivacyFilter::detect(text) -> Result<Detection>`
- `PrivacyFilter::redact(text) -> Result<Redaction>`
- Public `Span`, `Detection`, and `Redaction` structs.

The crate does not know about `~/.cache/privacy-filter`, download URLs, web
server routing, or CLI argument formats.

### `privacy-filter-download`

This crate owns model asset resolution. It provides both a library API and a
binary.

Library API:

- `default_cache_dir() -> PathBuf`, resolving to `~/.cache/privacy-filter`.
- `ModelCache::new(cache_dir)`.
- `ModelCache::paths() -> ModelPaths`, returning expected model/tokenizer
  paths.
- `ModelCache::ensure_assets(source) -> Result<ModelPaths>`.

The first implementation supports configurable source URLs or local file paths
for `model_q4.onnx` and `tokenizer.json`. The cache filenames are stable:

- `model_q4.onnx`
- `tokenizer.json`

The binary supports an explicit cache directory and source arguments. It prints
the resolved paths after assets are present.

### `privacy-filter-cli`

This is the user-facing command-line model runner. It owns:

- Text input handling.
- CLI flags.
- Calling `privacy-filter-download` when default cached assets are requested.
- Constructing `privacy-filter` from resolved paths.
- Printing detected spans and redacted output.

Initial flags:

- `--model <path>`
- `--tokenizer <path>`
- `--cache-dir <path>`
- `--no-download`

If `--model` and `--tokenizer` are both supplied, the CLI uses them directly and
does not download. Otherwise it resolves assets from the cache directory.

### `privacy-filter-bench`

This is the benchmark-only command-line runner. It owns:

- Benchmark flags.
- Synthetic token-count input generation.
- Forward-pass warmup and timing loops.
- Markdown benchmark table output.

Initial flags:

- `--model <path>`
- `--tokenizer <path>`
- `--cache-dir <path>`
- `--no-download`
- `--lengths <csv>`
- `--warmup <n>`
- `--iters <n>`

Benchmarks should be run with Cargo directly:

```bash
cargo run -p privacy-filter-bench -- --lengths 128,256,512 --warmup 3 --iters 10
```

### `privacy-filter-serve`

This is a small HTTP server around the library. It owns:

- Server startup and bind address.
- Model/cache path resolution.
- JSON request and response types.
- Calling `PrivacyFilter`.

Initial endpoints:

- `GET /health` returns service health.
- `POST /redact` accepts `{"text":"..."}` and returns redacted text plus spans.
- `POST /detect` accepts `{"text":"..."}` and returns spans without redaction.

It should load the model once at startup and share it across requests.

## Data Flow

Direct path flow:

1. Caller passes `--model` and `--tokenizer`.
2. CLI or server constructs `PrivacyFilter::from_paths`.
3. Input text is tokenized, run through ONNX, decoded into spans, and redacted.

Cached flow:

1. CLI or server resolves a cache directory, defaulting to
   `~/.cache/privacy-filter`.
2. `privacy-filter-download` ensures `model_q4.onnx` and `tokenizer.json`
   exist in that directory.
3. The resolved paths are passed into `privacy-filter`.

## Error Handling

The library should return contextual errors for:

- Missing model or tokenizer files.
- Tokenization failures.
- Empty tokenization output.
- Inputs over the 512-token model limit.
- ONNX Runtime session setup or execution failures.
- Unexpected output tensor shape.

The download crate should return contextual errors for:

- Cache directory creation failures.
- Missing source configuration when assets are absent.
- Download or local copy failures.
- Incomplete cache writes.

The CLI should print errors and exit non-zero. The server should return `400`
for invalid request input and `500` for model/runtime failures.

## Testing

Use test-first implementation for behavior changes.

Required tests:

- `privacy-filter` keeps the current logit shape, BIO span, and redaction tests.
- `privacy-filter` constructor accepts explicit model and tokenizer paths at
  the type/API level.
- `privacy-filter-download` resolves `~/.cache/privacy-filter` by default.
- `privacy-filter-download` reports stable `model_q4.onnx` and
  `tokenizer.json` cache paths.
- `privacy-filter-download` can populate a temp cache from local source files.
- `privacy-filter-cli` argument parsing distinguishes direct paths from cached
  resolution.
- `privacy-filter-bench` validates benchmark lengths and iteration counts
  without loading the model.
- `privacy-filter-serve` request/response types serialize as expected.

Broad verification:

- `cargo fmt --check`
- `cargo test --workspace`
- `cargo check --workspace`

## Out of Scope

- Changing the model architecture or label set.
- Adding authentication to the server.
- Adding model checksums unless source metadata becomes available.
- Publishing crates.
- Replacing ONNX Runtime or the WebGPU execution provider.
