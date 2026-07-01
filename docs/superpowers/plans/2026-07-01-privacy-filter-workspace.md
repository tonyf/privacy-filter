# Privacy Filter Workspace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the current single binary into a four-crate Cargo workspace with a reusable ONNX model library, CLI, HTTP server, and cache/download crate.

**Architecture:** `privacy-filter` is the only crate that owns inference, tokenization, span decoding, and redaction. `privacy-filter-download` owns cache paths and asset materialization. `privacy-filter-cli` and `privacy-filter-serve` resolve paths, construct the model, and expose user-facing interfaces.

**Tech Stack:** Rust 2024, Cargo workspace resolver 3, `anyhow`, `ort`, `tokenizers`, `clap`, `serde`, `axum`, `tokio`, `ureq`, `tempfile`.

---

## File Structure

- Modify: `Cargo.toml`
  - Convert from package manifest to virtual workspace manifest.
  - Define workspace dependencies.
- Modify: `.gitignore`
  - Keep build artifacts and local model assets out of git.
- Modify: `scripts/bench.py`
  - Run the benchmark through `privacy-filter-cli`.
- Delete after migration: `src/main.rs`
  - Its logic moves into library and CLI crates.
- Create: `crates/privacy-filter/Cargo.toml`
  - Library manifest.
- Create: `crates/privacy-filter/src/lib.rs`
  - Public API, ONNX session setup, detection, redaction, benchmark helper.
- Create: `crates/privacy-filter-download/Cargo.toml`
  - Download/cache crate manifest.
- Create: `crates/privacy-filter-download/src/lib.rs`
  - Cache path, source, copy/download, and atomic write helpers.
- Create: `crates/privacy-filter-download/src/main.rs`
  - Download CLI.
- Create: `crates/privacy-filter-cli/Cargo.toml`
  - CLI crate manifest.
- Create: `crates/privacy-filter-cli/src/main.rs`
  - CLI entrypoint.
- Create: `crates/privacy-filter-cli/src/args.rs`
  - Clap arguments and path resolution helpers.
- Create: `crates/privacy-filter-serve/Cargo.toml`
  - Server crate manifest.
- Create: `crates/privacy-filter-serve/src/main.rs`
  - Server entrypoint.
- Create: `crates/privacy-filter-serve/src/http.rs`
  - Request/response types and route handlers.

## Task 1: Workspace Skeleton

**Files:**
- Modify: `Cargo.toml`
- Modify: `.gitignore`
- Create: `crates/privacy-filter/Cargo.toml`
- Create: `crates/privacy-filter/src/lib.rs`
- Create: `crates/privacy-filter-download/Cargo.toml`
- Create: `crates/privacy-filter-download/src/lib.rs`
- Create: `crates/privacy-filter-download/src/main.rs`
- Create: `crates/privacy-filter-cli/Cargo.toml`
- Create: `crates/privacy-filter-cli/src/main.rs`
- Create: `crates/privacy-filter-cli/src/args.rs`
- Create: `crates/privacy-filter-serve/Cargo.toml`
- Create: `crates/privacy-filter-serve/src/main.rs`
- Create: `crates/privacy-filter-serve/src/http.rs`

- [ ] **Step 1: Verify the current workspace shape fails the target check**

Run:

```bash
cargo metadata --no-deps --format-version 1 | rg '"name":"privacy-filter-cli"'
```

Expected: command exits non-zero because `privacy-filter-cli` does not exist yet.

- [ ] **Step 2: Convert the root manifest to a virtual workspace**

Replace `Cargo.toml` with:

```toml
[workspace]
members = [
    "crates/privacy-filter",
    "crates/privacy-filter-cli",
    "crates/privacy-filter-serve",
    "crates/privacy-filter-download",
]
resolver = "3"

[workspace.package]
version = "0.1.0"
edition = "2024"

[workspace.dependencies]
anyhow = "1.0.103"
axum = "0.8.6"
clap = { version = "4.5.50", features = ["derive"] }
ort = { version = "=2.0.0-rc.12", features = ["webgpu"] }
serde = { version = "1.0.228", features = ["derive"] }
serde_json = "1.0.145"
tempfile = "3.23.0"
tokenizers = "0.23.1"
tokio = { version = "1.48.0", features = ["macros", "rt-multi-thread", "signal", "sync"] }
tracing-subscriber = "0.3.23"
ureq = "3.1.2"
```

- [ ] **Step 3: Update `.gitignore`**

Replace `.gitignore` with:

```gitignore
/target
.cargo-cache
model_fp16.onnx*
model_q4.onnx
tokenizer.json
```

- [ ] **Step 4: Add minimal crate manifests and code**

Create `crates/privacy-filter/Cargo.toml`:

```toml
[package]
name = "privacy-filter"
version.workspace = true
edition.workspace = true

[dependencies]
anyhow.workspace = true
ort.workspace = true
tokenizers.workspace = true
```

Create `crates/privacy-filter/src/lib.rs`:

```rust
pub fn crate_ready() -> bool {
    true
}
```

Create `crates/privacy-filter-download/Cargo.toml`:

```toml
[package]
name = "privacy-filter-download"
version.workspace = true
edition.workspace = true

[dependencies]
anyhow.workspace = true
clap.workspace = true
ureq.workspace = true

[dev-dependencies]
tempfile.workspace = true
```

Create `crates/privacy-filter-download/src/lib.rs`:

```rust
pub fn crate_ready() -> bool {
    true
}
```

Create `crates/privacy-filter-download/src/main.rs`:

```rust
fn main() {
    println!("privacy-filter-download");
}
```

Create `crates/privacy-filter-cli/Cargo.toml`:

```toml
[package]
name = "privacy-filter-cli"
version.workspace = true
edition.workspace = true

[[bin]]
name = "privacy-filter"
path = "src/main.rs"

[dependencies]
anyhow.workspace = true
clap.workspace = true
privacy-filter = { path = "../privacy-filter" }
privacy-filter-download = { path = "../privacy-filter-download" }
tracing-subscriber.workspace = true
```

Create `crates/privacy-filter-cli/src/main.rs`:

```rust
mod args;

fn main() {
    println!("privacy-filter");
}
```

Create `crates/privacy-filter-cli/src/args.rs`:

```rust
pub fn crate_ready() -> bool {
    true
}
```

Create `crates/privacy-filter-serve/Cargo.toml`:

```toml
[package]
name = "privacy-filter-serve"
version.workspace = true
edition.workspace = true

[dependencies]
anyhow.workspace = true
axum.workspace = true
clap.workspace = true
privacy-filter = { path = "../privacy-filter" }
privacy-filter-download = { path = "../privacy-filter-download" }
serde.workspace = true
tokio.workspace = true
tracing-subscriber.workspace = true

[dev-dependencies]
serde_json.workspace = true
```

Create `crates/privacy-filter-serve/src/main.rs`:

```rust
mod http;

#[tokio::main]
async fn main() {
    println!("privacy-filter-serve");
}
```

Create `crates/privacy-filter-serve/src/http.rs`:

```rust
pub fn crate_ready() -> bool {
    true
}
```

- [ ] **Step 5: Verify workspace metadata sees all crates**

Run:

```bash
cargo metadata --no-deps --format-version 1 | rg '"name":"privacy-filter-(cli|serve|download)"'
```

Expected: output includes `privacy-filter-cli`, `privacy-filter-serve`, and `privacy-filter-download`.

- [ ] **Step 6: Commit the skeleton**

Run:

```bash
git add Cargo.toml .gitignore crates/privacy-filter crates/privacy-filter-cli crates/privacy-filter-serve crates/privacy-filter-download
git commit -m "Create privacy filter workspace skeleton"
```

## Task 2: Extract the `privacy-filter` Library

**Files:**
- Modify: `crates/privacy-filter/src/lib.rs`
- Delete: `src/main.rs` after CLI migration in Task 4

- [ ] **Step 1: Write the failing library tests**

Replace `crates/privacy-filter/src/lib.rs` with this test-first skeleton:

```rust
use std::path::Path;

use anyhow::Result;

pub const MAX_SEQUENCE_TOKENS: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub category: &'static str,
    pub start: usize,
    pub end: usize,
    pub start_token: usize,
    pub end_token: usize,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub spans: Vec<Span>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Redaction {
    pub spans: Vec<Span>,
    pub redacted: String,
}

pub struct PrivacyFilter;

impl PrivacyFilter {
    pub fn from_paths(
        _model_path: impl AsRef<Path>,
        _tokenizer_path: impl AsRef<Path>,
    ) -> Result<Self> {
        panic!("explicit model and tokenizer path loading is not implemented yet")
    }

    pub fn detect(&mut self, _text: &str) -> Result<Detection> {
        panic!("model detection is not implemented yet")
    }

    pub fn redact(&mut self, _text: &str) -> Result<Redaction> {
        panic!("model redaction is not implemented yet")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_from_output_accepts_rampart_35_label_shape() {
        let logits = vec![0.0; 2 * 35];

        let output = logits_from_output(&[1, 2, 35], &logits, 2).unwrap();

        assert_eq!(output.len(), logits.len());
    }

    #[test]
    fn labels_to_spans_uses_rampart_bio_labels_and_keeps_coarse_geography() {
        let input = "Alex moved to Berlin at 12 Elm Street";
        let label_ids = vec![1, 29, 23, 25, 26];
        let offsets = vec![(0, 4), (14, 20), (24, 26), (27, 30), (31, 37)];
        let scores = vec![0.95, 0.94, 0.93, 0.92, 0.91];

        let spans = labels_to_spans(input, &label_ids, &offsets, &scores);

        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].category, "GIVEN_NAME");
        assert_eq!(spans[0].start..spans[0].end, 0..4);
        assert_eq!(spans[1].category, "BUILDING_NUMBER");
        assert_eq!(spans[1].start..spans[1].end, 24..26);
        assert_eq!(spans[2].category, "STREET_NAME");
        assert_eq!(spans[2].start..spans[2].end, 27..37);
        assert_eq!(
            redact_text(input, &spans),
            "[GIVEN_NAME] moved to Berlin at [BUILDING_NUMBER] [STREET_NAME]"
        );
    }

    #[test]
    fn constructor_reports_missing_explicit_model_path() {
        let err = PrivacyFilter::from_paths("/missing/model_q4.onnx", "/missing/tokenizer.json")
            .unwrap_err()
            .to_string();

        assert!(err.contains("model"));
        assert!(err.contains("/missing/model_q4.onnx"));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cargo test -p privacy-filter
```

Expected: compile fails because `logits_from_output`, `labels_to_spans`, and `redact_text` are not defined.

- [ ] **Step 3: Implement the library by adapting the existing binary logic**

Replace `crates/privacy-filter/src/lib.rs` with the existing `src/main.rs` model logic adapted this way:

```rust
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use ort::{
    ep, inputs,
    session::{Session, SessionOutputs, builder::GraphOptimizationLevel},
    value::{DynValue, TensorRef},
};
use tokenizers::Tokenizer;

pub const MAX_SEQUENCE_TOKENS: usize = 512;

const OUTPUT_NAME: &str = "logits";
const NUM_LABELS: usize = 35;
const BENCH_SEED_TEXT: &str = "Case 0: Anna Kowalski reported an issue. Contact at anna.kowalski0@mail.example.com or +48 123 456 789. Ships to 12 Elm Street, Lyon. Refund to IBAN DE89 3704 0044 0532 0130 00.\n\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Boundary {
    Begin,
    Inside,
}

#[derive(Debug, Clone, Copy)]
struct Label {
    category: Option<&'static str>,
    boundary: Option<Boundary>,
    redact: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub category: &'static str,
    pub start: usize,
    pub end: usize,
    pub start_token: usize,
    pub end_token: usize,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub spans: Vec<Span>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Redaction {
    pub spans: Vec<Span>,
    pub redacted: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchmarkRow {
    pub tokens: usize,
    pub forward: Duration,
    pub tokens_per_second: f64,
}

#[derive(Debug)]
struct ActiveSpan {
    category: &'static str,
    start: usize,
    end: usize,
    start_token: usize,
    end_token: usize,
    score_sum: f32,
    token_count: usize,
}

pub struct PrivacyFilter {
    tokenizer: Tokenizer,
    session: Session,
}
```

Then copy the current `LABELS`, `ActiveSpan`, `create_session`, `model_output`,
`logits_from_output`, `argmax_decode`, `selected_label_scores`,
`labels_to_spans`, and redaction logic from `src/main.rs`, with these concrete
renames and signatures:

```rust
impl PrivacyFilter {
    pub fn from_paths(model_path: impl AsRef<Path>, tokenizer_path: impl AsRef<Path>) -> Result<Self> {
        let model_path = model_path.as_ref();
        let tokenizer_path = tokenizer_path.as_ref();

        if !model_path.exists() {
            bail!("model file does not exist: {}", model_path.display());
        }
        if !tokenizer_path.exists() {
            bail!("tokenizer file does not exist: {}", tokenizer_path.display());
        }

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|err| anyhow!("failed to load {}: {err}", tokenizer_path.display()))?;
        let session = create_session(model_path.to_path_buf())?;

        Ok(Self { tokenizer, session })
    }

    pub fn detect(&mut self, text: &str) -> Result<Detection> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|err| anyhow!("failed to tokenize input: {err}"))?;
        let input_ids = encoding
            .get_ids()
            .iter()
            .map(|id| i64::from(*id))
            .collect::<Vec<_>>();
        let offsets = encoding.get_offsets().to_vec();
        let logits = self.forward_logits(&input_ids)?;
        let label_ids = argmax_decode(logits, input_ids.len());
        let token_scores = selected_label_scores(logits, &label_ids);
        let spans = labels_to_spans(text, &label_ids, &offsets, &token_scores);

        Ok(Detection { spans })
    }

    pub fn redact(&mut self, text: &str) -> Result<Redaction> {
        let detection = self.detect(text)?;
        let redacted = redact_text(text, &detection.spans);

        Ok(Redaction {
            spans: detection.spans,
            redacted,
        })
    }

    pub fn benchmark_forward(&mut self, tokens: usize, warmup: usize, iters: usize) -> Result<BenchmarkRow> {
        if iters == 0 {
            bail!("benchmark iterations must be greater than zero");
        }

        let input_ids = self.build_bench_ids(tokens)?;
        for _ in 0..warmup {
            self.forward_logits(&input_ids)?;
        }

        let start = Instant::now();
        for _ in 0..iters {
            self.forward_logits(&input_ids)?;
        }
        let elapsed = start.elapsed();
        let forward = Duration::from_secs_f64(elapsed.as_secs_f64() / iters as f64);
        let tokens_per_second = tokens as f64 / forward.as_secs_f64();

        Ok(BenchmarkRow {
            tokens,
            forward,
            tokens_per_second,
        })
    }

    fn build_bench_ids(&self, tokens: usize) -> Result<Vec<i64>> {
        if tokens > MAX_SEQUENCE_TOKENS {
            bail!("benchmark length {tokens} exceeds Rampart's {MAX_SEQUENCE_TOKENS}-token maximum");
        }

        let seed = self
            .tokenizer
            .encode(BENCH_SEED_TEXT, false)
            .map_err(|err| anyhow!("failed to tokenize benchmark seed text: {err}"))?;
        let seed_ids = seed.get_ids();
        if seed_ids.is_empty() {
            bail!("benchmark seed text produced no tokens");
        }

        Ok(seed_ids
            .iter()
            .copied()
            .cycle()
            .take(tokens)
            .map(i64::from)
            .collect())
    }

    fn forward_logits(&mut self, input_ids: &[i64]) -> Result<&[f32]> {
        if input_ids.is_empty() {
            bail!("input produced no tokens");
        }
        if input_ids.len() > MAX_SEQUENCE_TOKENS {
            bail!(
                "input produced {} tokens; Rampart supports at most {} tokens",
                input_ids.len(),
                MAX_SEQUENCE_TOKENS
            );
        }

        let seq_len = input_ids.len();
        let attention_mask = vec![1_i64; seq_len];
        let token_type_ids = vec![0_i64; seq_len];
        let input_ids_tensor =
            TensorRef::from_array_view((vec![1_i64, seq_len as i64], input_ids))
                .map_err(|err| anyhow!("failed to create input_ids tensor: {err}"))?;
        let attention_mask_tensor =
            TensorRef::from_array_view((vec![1_i64, seq_len as i64], attention_mask.as_slice()))
                .map_err(|err| anyhow!("failed to create attention_mask tensor: {err}"))?;
        let token_type_ids_tensor =
            TensorRef::from_array_view((vec![1_i64, seq_len as i64], token_type_ids.as_slice()))
                .map_err(|err| anyhow!("failed to create token_type_ids tensor: {err}"))?;
        let outputs = self
            .session
            .run(inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor
            ])
            .map_err(|err| anyhow!("failed to run ONNX model: {err}"))?;
        let output = model_output(&outputs)?;
        let (shape, logits) = output
            .try_extract_tensor()
            .map_err(|err| anyhow!("failed to extract {OUTPUT_NAME} output tensor: {err}"))?;

        logits_from_output(shape, logits, seq_len)
    }
}

fn redact_text(input: &str, spans: &[Span]) -> String {
    let mut redacted = String::new();
    let mut cursor = 0;

    for span in spans {
        if span.start < cursor {
            continue;
        }
        redacted.push_str(&input[cursor..span.start]);
        redacted.push('[');
        redacted.push_str(span.category);
        redacted.push(']');
        cursor = span.end;
    }

    redacted.push_str(&input[cursor..]);
    redacted
}
```

Keep the copied tests at the bottom of `lib.rs`.

- [ ] **Step 4: Run library tests to verify they pass**

Run:

```bash
cargo test -p privacy-filter
```

Expected: all `privacy-filter` unit tests pass.

- [ ] **Step 5: Commit the library extraction**

Run:

```bash
git add crates/privacy-filter
git commit -m "Extract privacy filter model library"
```

## Task 3: Implement `privacy-filter-download`

**Files:**
- Modify: `crates/privacy-filter-download/src/lib.rs`
- Modify: `crates/privacy-filter-download/src/main.rs`
- Modify: `crates/privacy-filter-download/Cargo.toml`

- [ ] **Step 1: Write failing cache and local-source tests**

Replace `crates/privacy-filter-download/src/lib.rs` with:

```rust
use std::path::PathBuf;

use anyhow::Result;

pub const MODEL_FILE: &str = "model_q4.onnx";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ModelCache {
    cache_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub enum AssetLocation {
    Path(PathBuf),
    Url(String),
}

#[derive(Debug, Clone)]
pub struct AssetSource {
    pub model: AssetLocation,
    pub tokenizer: AssetLocation,
}

pub fn default_cache_dir() -> PathBuf {
    panic!("default cache directory resolution is not implemented yet")
}

impl ModelCache {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
        }
    }

    pub fn paths(&self) -> ModelPaths {
        panic!("stable cache path resolution is not implemented yet")
    }

    pub fn ensure_assets(&self, _source: Option<&AssetSource>) -> Result<ModelPaths> {
        panic!("asset materialization is not implemented yet")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn default_cache_dir_uses_home_cache_privacy_filter() {
        let path = default_cache_dir();

        assert!(path.ends_with(".cache/privacy-filter"));
    }

    #[test]
    fn cache_paths_use_stable_asset_names() {
        let cache = ModelCache::new("/tmp/privacy-filter-cache");

        let paths = cache.paths();

        assert_eq!(paths.model, PathBuf::from("/tmp/privacy-filter-cache/model_q4.onnx"));
        assert_eq!(paths.tokenizer, PathBuf::from("/tmp/privacy-filter-cache/tokenizer.json"));
    }

    #[test]
    fn ensure_assets_populates_cache_from_local_sources() {
        let temp = tempfile::tempdir().unwrap();
        let source_dir = temp.path().join("source");
        let cache_dir = temp.path().join("cache");
        fs::create_dir_all(&source_dir).unwrap();
        let source_model = source_dir.join(MODEL_FILE);
        let source_tokenizer = source_dir.join(TOKENIZER_FILE);
        fs::write(&source_model, b"model").unwrap();
        fs::write(&source_tokenizer, b"tokenizer").unwrap();

        let cache = ModelCache::new(&cache_dir);
        let paths = cache
            .ensure_assets(Some(&AssetSource {
                model: AssetLocation::Path(source_model),
                tokenizer: AssetLocation::Path(source_tokenizer),
            }))
            .unwrap();

        assert_eq!(fs::read(paths.model).unwrap(), b"model");
        assert_eq!(fs::read(paths.tokenizer).unwrap(), b"tokenizer");
    }

    #[test]
    fn ensure_assets_errors_without_source_when_cache_is_missing() {
        let temp = tempfile::tempdir().unwrap();
        let cache = ModelCache::new(temp.path().join("cache"));

        let err = cache.ensure_assets(None).unwrap_err().to_string();

        assert!(err.contains("missing"));
        assert!(err.contains(MODEL_FILE));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cargo test -p privacy-filter-download
```

Expected: tests fail because the cache functions panic before returning values.

- [ ] **Step 3: Implement cache path and asset materialization**

Replace the production section of `crates/privacy-filter-download/src/lib.rs`
above the tests with:

```rust
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, bail};

pub const MODEL_FILE: &str = "model_q4.onnx";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ModelCache {
    cache_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub enum AssetLocation {
    Path(PathBuf),
    Url(String),
}

#[derive(Debug, Clone)]
pub struct AssetSource {
    pub model: AssetLocation,
    pub tokenizer: AssetLocation,
}

pub fn default_cache_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("privacy-filter")
}

impl ModelCache {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
        }
    }

    pub fn paths(&self) -> ModelPaths {
        ModelPaths {
            model: self.cache_dir.join(MODEL_FILE),
            tokenizer: self.cache_dir.join(TOKENIZER_FILE),
        }
    }

    pub fn ensure_assets(&self, source: Option<&AssetSource>) -> Result<ModelPaths> {
        let paths = self.paths();
        if paths.model.exists() && paths.tokenizer.exists() {
            return Ok(paths);
        }

        let source = source.ok_or_else(|| {
            anyhow!(
                "missing cached assets {}; provide source paths or URLs",
                missing_assets(&paths).join(", ")
            )
        })?;

        fs::create_dir_all(&self.cache_dir)
            .with_context(|| format!("failed to create cache dir {}", self.cache_dir.display()))?;

        if !paths.model.exists() {
            materialize(&source.model, &paths.model)
                .with_context(|| format!("failed to populate {}", paths.model.display()))?;
        }
        if !paths.tokenizer.exists() {
            materialize(&source.tokenizer, &paths.tokenizer)
                .with_context(|| format!("failed to populate {}", paths.tokenizer.display()))?;
        }

        Ok(paths)
    }
}

fn missing_assets(paths: &ModelPaths) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if !paths.model.exists() {
        missing.push(MODEL_FILE);
    }
    if !paths.tokenizer.exists() {
        missing.push(TOKENIZER_FILE);
    }
    missing
}

fn materialize(source: &AssetLocation, destination: &Path) -> Result<()> {
    let temp = destination.with_extension("tmp");
    match source {
        AssetLocation::Path(path) => {
            fs::copy(path, &temp).with_context(|| {
                format!("failed to copy {} to {}", path.display(), temp.display())
            })?;
        }
        AssetLocation::Url(url) => {
            let mut response = ureq::get(url).call().map_err(|err| anyhow!("{err}"))?;
            let mut reader = response.body_mut().as_reader();
            let mut file = fs::File::create(&temp)
                .with_context(|| format!("failed to create {}", temp.display()))?;
            let mut buffer = [0_u8; 64 * 1024];
            loop {
                let read = reader.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                file.write_all(&buffer[..read])?;
            }
        }
    }

    let metadata = fs::metadata(&temp)
        .with_context(|| format!("failed to stat downloaded asset {}", temp.display()))?;
    if metadata.len() == 0 {
        bail!("downloaded asset is empty: {}", temp.display());
    }

    fs::rename(&temp, destination).with_context(|| {
        format!(
            "failed to move {} into {}",
            temp.display(),
            destination.display()
        )
    })?;
    Ok(())
}
```

Keep the tests from Step 1 at the bottom of the file.

- [ ] **Step 4: Implement the download binary**

Replace `crates/privacy-filter-download/src/main.rs` with:

```rust
use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use privacy_filter_download::{
    AssetLocation, AssetSource, ModelCache, default_cache_dir,
};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    tokenizer: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cache = ModelCache::new(args.cache_dir.unwrap_or_else(default_cache_dir));
    let source = match (args.model, args.tokenizer) {
        (Some(model), Some(tokenizer)) => Some(AssetSource {
            model: parse_location(model),
            tokenizer: parse_location(tokenizer),
        }),
        (None, None) => None,
        _ => bail!("--model and --tokenizer must be provided together"),
    };

    let paths = cache.ensure_assets(source.as_ref())?;
    println!("model={}", paths.model.display());
    println!("tokenizer={}", paths.tokenizer.display());
    Ok(())
}

fn parse_location(value: String) -> AssetLocation {
    if value.starts_with("http://") || value.starts_with("https://") {
        AssetLocation::Url(value)
    } else {
        AssetLocation::Path(PathBuf::from(value))
    }
}
```

- [ ] **Step 5: Run download tests**

Run:

```bash
cargo test -p privacy-filter-download
```

Expected: all tests pass.

- [ ] **Step 6: Commit the download crate**

Run:

```bash
git add crates/privacy-filter-download
git commit -m "Add privacy filter model cache"
```

## Task 4: Implement `privacy-filter-cli`

**Files:**
- Modify: `crates/privacy-filter-cli/src/args.rs`
- Modify: `crates/privacy-filter-cli/src/main.rs`
- Modify: `scripts/bench.py`
- Delete: `src/main.rs`

- [ ] **Step 1: Write failing argument-resolution tests**

Replace `crates/privacy-filter-cli/src/args.rs` with:

```rust
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use privacy_filter_download::ModelPaths;

#[derive(Debug, Parser)]
pub struct Args {
    #[arg(long)]
    pub model: Option<PathBuf>,
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    #[arg(long)]
    pub no_download: bool,
    #[arg(long)]
    pub bench: bool,
    #[arg(long, default_value = "128,256,512")]
    pub lengths: String,
    #[arg(long, default_value_t = 3)]
    pub warmup: usize,
    #[arg(long, default_value_t = 10)]
    pub iters: usize,
    pub text: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathResolution {
    Direct(ModelPaths),
    Cache { cache_dir: PathBuf, allow_download: bool },
}

pub fn resolve_paths(args: &Args) -> Result<PathResolution> {
    panic!("CLI path resolution is not implemented yet")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_model_and_tokenizer_paths_do_not_use_download() {
        let args = Args::parse_from([
            "privacy-filter",
            "--model",
            "model_q4.onnx",
            "--tokenizer",
            "tokenizer.json",
            "hello",
        ]);

        let resolution = resolve_paths(&args).unwrap();

        assert_eq!(
            resolution,
            PathResolution::Direct(ModelPaths {
                model: PathBuf::from("model_q4.onnx"),
                tokenizer: PathBuf::from("tokenizer.json"),
            })
        );
    }

    #[test]
    fn cache_resolution_uses_no_download_flag() {
        let args = Args::parse_from([
            "privacy-filter",
            "--cache-dir",
            "/tmp/pf",
            "--no-download",
            "hello",
        ]);

        let resolution = resolve_paths(&args).unwrap();

        assert_eq!(
            resolution,
            PathResolution::Cache {
                cache_dir: PathBuf::from("/tmp/pf"),
                allow_download: false,
            }
        );
    }

    #[test]
    fn model_and_tokenizer_must_be_provided_together() {
        let args = Args::parse_from(["privacy-filter", "--model", "model_q4.onnx"]);

        let err = resolve_paths(&args).unwrap_err().to_string();

        assert!(err.contains("--model and --tokenizer"));
    }
}
```

- [ ] **Step 2: Run CLI tests to verify they fail**

Run:

```bash
cargo test -p privacy-filter-cli
```

Expected: tests fail because `resolve_paths` panics before returning a resolution.

- [ ] **Step 3: Implement argument resolution**

Replace the `resolve_paths` function in `crates/privacy-filter-cli/src/args.rs`
with:

```rust
pub fn resolve_paths(args: &Args) -> Result<PathResolution> {
    match (&args.model, &args.tokenizer) {
        (Some(model), Some(tokenizer)) => Ok(PathResolution::Direct(ModelPaths {
            model: model.clone(),
            tokenizer: tokenizer.clone(),
        })),
        (None, None) => Ok(PathResolution::Cache {
            cache_dir: args
                .cache_dir
                .clone()
                .unwrap_or_else(privacy_filter_download::default_cache_dir),
            allow_download: !args.no_download,
        }),
        _ => anyhow::bail!("--model and --tokenizer must be provided together"),
    }
}
```

- [ ] **Step 4: Implement the CLI entrypoint**

Replace `crates/privacy-filter-cli/src/main.rs` with:

```rust
mod args;

use anyhow::{Result, bail};
use args::{Args, PathResolution, resolve_paths};
use clap::Parser;
use privacy_filter::PrivacyFilter;
use privacy_filter_download::ModelCache;

const DEFAULT_INPUT: &str =
    "My name is Harry Potter and my email is harry.potter@hogwarts.edu.";

fn main() -> Result<()> {
    tracing_subscriber::fmt::try_init().ok();
    let args = Args::parse();
    let paths = match resolve_paths(&args)? {
        PathResolution::Direct(paths) => paths,
        PathResolution::Cache {
            cache_dir,
            allow_download,
        } => {
            let cache = ModelCache::new(cache_dir);
            if allow_download {
                cache.ensure_assets(None)?
            } else {
                cache.paths()
            }
        }
    };

    let mut filter = PrivacyFilter::from_paths(&paths.model, &paths.tokenizer)?;
    if args.bench {
        return run_benchmark(&mut filter, &args);
    }

    let input = if args.text.is_empty() {
        DEFAULT_INPUT.to_string()
    } else {
        args.text.join(" ")
    };
    let redaction = filter.redact(&input)?;

    println!("Input:\n{input}\n");
    if redaction.spans.is_empty() {
        println!("Detected spans: none");
    } else {
        println!("Detected spans:");
        for span in &redaction.spans {
            let text = input.get(span.start..span.end).unwrap_or("");
            println!(
                "- {} token={}..{} char={}..{} score={:.4}: {:?}",
                span.category,
                span.start_token,
                span.end_token,
                span.start,
                span.end,
                span.score,
                text
            );
        }
    }

    println!("\nRedacted:\n{}", redaction.redacted);
    Ok(())
}

fn run_benchmark(filter: &mut PrivacyFilter, args: &Args) -> Result<()> {
    if args.iters == 0 {
        bail!("--iters must be greater than zero");
    }
    let lengths = parse_lengths(&args.lengths)?;
    if lengths.is_empty() {
        bail!("--lengths must include at least one token count");
    }

    println!(
        "ort privacy-filter | Rampart q4 ONNX | WebGPU EP | {} warmup | {} iters\n",
        args.warmup, args.iters
    );
    println!(
        "| {:>8} | {:>11} | {:>8} | {:>8} |",
        "tokens", "forward ms", "tok/s", "peak MiB"
    );
    println!("|---------:|------------:|---------:|---------:|");

    for tokens in lengths {
        match filter.benchmark_forward(tokens, args.warmup, args.iters) {
            Ok(row) => {
                println!(
                    "| {:>8} | {:>11.1} | {:>8.0} | {:>8} |",
                    row.tokens,
                    row.forward.as_secs_f64() * 1_000.0,
                    row.tokens_per_second,
                    "-"
                );
            }
            Err(err) => {
                let message = err.to_string();
                let short = if message.to_lowercase().contains("memory") {
                    "OOM".to_string()
                } else {
                    format!("err: {}", message.chars().take(36).collect::<String>())
                };
                println!(
                    "| {:>8} | {:>11} | {:>8} | {:>8} |",
                    tokens, short, "-", "-"
                );
            }
        }
    }

    Ok(())
}

fn parse_lengths(value: &str) -> Result<Vec<usize>> {
    value
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            item.trim()
                .parse::<usize>()
                .map_err(anyhow::Error::from)
        })
        .collect()
}
```

- [ ] **Step 5: Update benchmark script**

In `scripts/bench.py`, change the cargo command construction to include the
CLI package:

```python
    command = ["cargo", "run", "-p", "privacy-filter-cli"]
```

Keep the existing `--release` and benchmark flag behavior unchanged.

- [ ] **Step 6: Remove the old single-crate source file**

Delete `src/main.rs`.

- [ ] **Step 7: Run CLI tests**

Run:

```bash
cargo test -p privacy-filter-cli
```

Expected: all CLI tests pass.

- [ ] **Step 8: Commit the CLI migration**

Run:

```bash
git add crates/privacy-filter-cli scripts/bench.py src/main.rs
git commit -m "Add privacy filter CLI crate"
```

## Task 5: Implement `privacy-filter-serve`

**Files:**
- Modify: `crates/privacy-filter-serve/src/http.rs`
- Modify: `crates/privacy-filter-serve/src/main.rs`

- [ ] **Step 1: Write failing serialization tests**

Replace `crates/privacy-filter-serve/src/http.rs` with this test-only file:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_response_serializes_redacted_text_and_spans() {
        let body = serde_json::to_value(RedactResponse {
            redacted: "[EMAIL]".to_string(),
            spans: vec![SpanResponse {
                category: "EMAIL",
                start: 0,
                end: 12,
                start_token: 0,
                end_token: 1,
                score: 0.99,
            }],
        })
        .unwrap();

        assert_eq!(body["redacted"], "[EMAIL]");
        assert_eq!(body["spans"][0]["category"], "EMAIL");
        assert_eq!(body["spans"][0]["start"], 0);
    }
}
```

- [ ] **Step 2: Run server tests to verify they fail**

Run:

```bash
cargo test -p privacy-filter-serve
```

Expected: compile fails because `RedactResponse` and `SpanResponse` are not
defined yet.

- [ ] **Step 3: Implement server HTTP types and handlers**

Replace `crates/privacy-filter-serve/src/http.rs` with:

```rust
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use privacy_filter::{PrivacyFilter, Span};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

#[derive(Clone)]
pub struct AppState {
    filter: Arc<Mutex<PrivacyFilter>>,
}

impl AppState {
    pub fn new(filter: PrivacyFilter) -> Self {
        Self {
            filter: Arc::new(Mutex::new(filter)),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct TextRequest {
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct SpanResponse {
    pub category: &'static str,
    pub start: usize,
    pub end: usize,
    pub start_token: usize,
    pub end_token: usize,
    pub score: f32,
}

#[derive(Debug, Serialize)]
pub struct DetectResponse {
    pub spans: Vec<SpanResponse>,
}

#[derive(Debug, Serialize)]
pub struct RedactResponse {
    pub redacted: String,
    pub spans: Vec<SpanResponse>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/detect", post(detect))
        .route("/redact", post(redact))
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn detect(
    State(state): State<AppState>,
    Json(request): Json<TextRequest>,
) -> Result<Json<DetectResponse>, AppError> {
    if request.text.is_empty() {
        return Err(AppError::bad_request("text must not be empty"));
    }

    let mut filter = state.filter.lock().await;
    let detection = filter.detect(&request.text)?;

    Ok(Json(DetectResponse {
        spans: detection.spans.into_iter().map(SpanResponse::from).collect(),
    }))
}

async fn redact(
    State(state): State<AppState>,
    Json(request): Json<TextRequest>,
) -> Result<Json<RedactResponse>, AppError> {
    if request.text.is_empty() {
        return Err(AppError::bad_request("text must not be empty"));
    }

    let mut filter = state.filter.lock().await;
    let redaction = filter.redact(&request.text)?;

    Ok(Json(RedactResponse {
        redacted: redaction.redacted,
        spans: redaction.spans.into_iter().map(SpanResponse::from).collect(),
    }))
}

impl From<Span> for SpanResponse {
    fn from(span: Span) -> Self {
        Self {
            category: span.category,
            start: span.start,
            end: span.end,
            start_token: span.start_token,
            end_token: span.end_token,
            score: span.score,
        }
    }
}

pub struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }
}

impl From<anyhow::Error> for AppError {
    fn from(error: anyhow::Error) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: error.to_string(),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (self.status, self.message).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_response_serializes_redacted_text_and_spans() {
        let body = serde_json::to_value(RedactResponse {
            redacted: "[EMAIL]".to_string(),
            spans: vec![SpanResponse {
                category: "EMAIL",
                start: 0,
                end: 12,
                start_token: 0,
                end_token: 1,
                score: 0.99,
            }],
        })
        .unwrap();

        assert_eq!(body["redacted"], "[EMAIL]");
        assert_eq!(body["spans"][0]["category"], "EMAIL");
        assert_eq!(body["spans"][0]["start"], 0);
    }
}
```

- [ ] **Step 4: Implement server startup**

Replace `crates/privacy-filter-serve/src/main.rs` with:

```rust
mod http;

use std::{net::SocketAddr, path::PathBuf};

use anyhow::{Result, bail};
use clap::Parser;
use http::{AppState, router};
use privacy_filter::PrivacyFilter;
use privacy_filter_download::{ModelCache, ModelPaths, default_cache_dir};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8787")]
    bind: SocketAddr,
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    no_download: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::try_init().ok();
    let args = Args::parse();
    let paths = resolve_paths(&args)?;
    let filter = PrivacyFilter::from_paths(&paths.model, &paths.tokenizer)?;
    let listener = tokio::net::TcpListener::bind(args.bind).await?;

    axum::serve(listener, router(AppState::new(filter))).await?;
    Ok(())
}

fn resolve_paths(args: &Args) -> Result<ModelPaths> {
    match (&args.model, &args.tokenizer) {
        (Some(model), Some(tokenizer)) => Ok(ModelPaths {
            model: model.clone(),
            tokenizer: tokenizer.clone(),
        }),
        (None, None) => {
            let cache = ModelCache::new(args.cache_dir.clone().unwrap_or_else(default_cache_dir));
            if args.no_download {
                Ok(cache.paths())
            } else {
                cache.ensure_assets(None)
            }
        }
        _ => bail!("--model and --tokenizer must be provided together"),
    }
}
```

- [ ] **Step 5: Run server tests**

Run:

```bash
cargo test -p privacy-filter-serve
```

Expected: all server tests pass.

- [ ] **Step 6: Commit the server crate**

Run:

```bash
git add Cargo.toml crates/privacy-filter-serve
git commit -m "Add privacy filter HTTP server"
```

## Task 6: Workspace Verification and Cleanup

**Files:**
- Modify: `Cargo.lock`
- Modify: any source files reported by formatter or compiler.

- [ ] **Step 1: Run formatting**

Run:

```bash
cargo fmt --check
```

Expected: exits non-zero if formatting changes are needed; otherwise exits zero.

- [ ] **Step 2: Apply formatting if needed**

Run:

```bash
cargo fmt
```

- [ ] **Step 3: Run all tests**

Run:

```bash
cargo test --workspace
```

Expected: all workspace tests pass.

- [ ] **Step 4: Run workspace check**

Run:

```bash
cargo check --workspace
```

Expected: all crates check successfully.

- [ ] **Step 5: Run a direct-path smoke test using local artifacts**

Run:

```bash
cargo run -p privacy-filter-cli -- --model model_q4.onnx --tokenizer tokenizer.json "My email is a@example.com"
```

Expected: command exits zero and prints `Input:`, `Detected spans:`, and `Redacted:`.

- [ ] **Step 6: Run the download crate with local sources into a temp cache**

Run:

```bash
tmp_cache="$(mktemp -d)"
cargo run -p privacy-filter-download -- --cache-dir "$tmp_cache" --model model_q4.onnx --tokenizer tokenizer.json
test -s "$tmp_cache/model_q4.onnx"
test -s "$tmp_cache/tokenizer.json"
```

Expected: both `test -s` checks pass.

- [ ] **Step 7: Inspect git status**

Run:

```bash
git status --short
```

Expected: workspace source, manifests, lockfile, `.gitignore`, and plan/spec
docs may be modified or untracked. `model_q4.onnx`, `tokenizer.json`, `target/`,
and `.cargo-cache/` must not appear as staged files.

- [ ] **Step 8: Commit final cleanup**

Run:

```bash
git add Cargo.lock Cargo.toml .gitignore scripts/bench.py crates docs/superpowers/plans/2026-07-01-privacy-filter-workspace.md
git add -u src
git commit -m "Finish privacy filter workspace migration"
```
