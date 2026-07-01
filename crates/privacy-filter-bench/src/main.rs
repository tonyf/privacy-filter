use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use privacy_filter::{MAX_SEQUENCE_TOKENS, PrivacyFilter};
use privacy_filter_download::{ModelCache, ModelPaths};
use tokenizers::Tokenizer;

const BENCH_SEED_TEXT: &str = "Case 0: Anna Kowalski reported an issue. Contact at anna.kowalski0@mail.example.com or +48 123 456 789. Ships to 12 Elm Street, Lyon. Refund to IBAN DE89 3704 0044 0532 0130 00.\n\n";

#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    no_download: bool,
    #[arg(long, default_value = "128,256,512")]
    lengths: String,
    #[arg(long, default_value_t = 3)]
    warmup: usize,
    #[arg(long, default_value_t = 10)]
    iters: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BenchConfig {
    lengths: Vec<usize>,
    warmup: usize,
    iters: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PathResolution {
    Direct(ModelPaths),
    Cache {
        cache_dir: PathBuf,
        allow_download: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct BenchmarkRow {
    tokens: usize,
    forward: Duration,
    tokens_per_second: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config = parse_bench_config(&args)?;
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

    let tokenizer = load_tokenizer(&paths.tokenizer)?;
    let mut filter = PrivacyFilter::from_paths(&paths.model, &paths.tokenizer)?;
    run_benchmark(&mut filter, &tokenizer, &config)
}

fn parse_bench_config(args: &Args) -> Result<BenchConfig> {
    if args.iters == 0 {
        bail!("--iters must be greater than zero");
    }

    let lengths = parse_lengths(&args.lengths)?;
    if lengths.is_empty() {
        bail!("--lengths must include at least one token count");
    }
    for &tokens in &lengths {
        if !(1..=MAX_SEQUENCE_TOKENS).contains(&tokens) {
            bail!("benchmark length {tokens} must be in 1..={MAX_SEQUENCE_TOKENS}");
        }
    }

    Ok(BenchConfig {
        lengths,
        warmup: args.warmup,
        iters: args.iters,
    })
}

fn resolve_paths(args: &Args) -> Result<PathResolution> {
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

fn run_benchmark(
    filter: &mut PrivacyFilter,
    tokenizer: &Tokenizer,
    config: &BenchConfig,
) -> Result<()> {
    println!(
        "ort privacy-filter | Rampart q4 ONNX | WebGPU EP | {} warmup | {} iters\n",
        config.warmup, config.iters
    );
    println!(
        "| {:>8} | {:>11} | {:>8} | {:>8} |",
        "tokens", "forward ms", "tok/s", "peak MiB"
    );
    println!("|---------:|------------:|---------:|---------:|");

    for &tokens in &config.lengths {
        match benchmark_forward(filter, tokenizer, tokens, config.warmup, config.iters) {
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

fn benchmark_forward(
    filter: &mut PrivacyFilter,
    tokenizer: &Tokenizer,
    tokens: usize,
    warmup: usize,
    iters: usize,
) -> Result<BenchmarkRow> {
    if iters == 0 {
        bail!("iters must be greater than zero");
    }

    let input_ids = build_bench_ids(tokenizer, tokens)?;

    for _ in 0..warmup {
        let _ = filter.forward_token_ids(&input_ids)?;
    }

    let start = Instant::now();
    for _ in 0..iters {
        let _ = filter.forward_token_ids(&input_ids)?;
    }
    let forward = start.elapsed().div_f64(iters as f64);
    let tokens_per_second = tokens as f64 / forward.as_secs_f64();

    Ok(BenchmarkRow {
        tokens,
        forward,
        tokens_per_second,
    })
}

fn build_bench_ids(tokenizer: &Tokenizer, tokens: usize) -> Result<Vec<i64>> {
    if tokens > MAX_SEQUENCE_TOKENS {
        bail!("benchmark length {tokens} exceeds Rampart's {MAX_SEQUENCE_TOKENS}-token maximum");
    }

    let seed = tokenizer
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

fn load_tokenizer(tokenizer_path: &PathBuf) -> Result<Tokenizer> {
    Tokenizer::from_file(tokenizer_path).map_err(|err| {
        anyhow!(
            "failed to load tokenizer {}: {err}",
            tokenizer_path.display()
        )
    })
}

fn parse_lengths(value: &str) -> Result<Vec<usize>> {
    value
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .map(|item| {
            item.trim()
                .parse::<usize>()
                .with_context(|| format!("invalid token length {item:?}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn benchmark_config_rejects_invalid_lengths_without_loading_model() {
        let args = Args::parse_from(["privacy-filter-bench", "--lengths", "one"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("invalid token length"));
    }

    #[test]
    fn benchmark_config_rejects_zero_iters_without_loading_model() {
        let args = Args::parse_from(["privacy-filter-bench", "--iters", "0"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("--iters must be greater than zero"));
    }

    #[test]
    fn benchmark_config_rejects_empty_lengths_without_loading_model() {
        let args = Args::parse_from(["privacy-filter-bench", "--lengths", ","]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("--lengths must include at least one token count"));
    }

    #[test]
    fn benchmark_config_rejects_zero_length_without_loading_model() {
        let args = Args::parse_from(["privacy-filter-bench", "--lengths", "0"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("benchmark length 0"));
    }

    #[test]
    fn benchmark_config_rejects_too_large_length_without_loading_model() {
        let too_large = (privacy_filter::MAX_SEQUENCE_TOKENS + 1).to_string();
        let args = Args::parse_from(["privacy-filter-bench", "--lengths", &too_large]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains(&format!("benchmark length {too_large}")));
    }
}
