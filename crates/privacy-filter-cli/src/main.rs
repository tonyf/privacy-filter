mod args;

use anyhow::{Context, Result, bail};
use args::{Args, PathResolution, resolve_paths};
use clap::Parser;
use privacy_filter::PrivacyFilter;
use privacy_filter_download::ModelCache;

const DEFAULT_INPUT: &str = "My name is Harry Potter and my email is harry.potter@hogwarts.edu.";

fn main() -> Result<()> {
    let args = Args::parse();
    let bench_config = if args.bench {
        Some(parse_bench_config(&args)?)
    } else {
        None
    };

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
    if let Some(config) = bench_config {
        return run_benchmark(&mut filter, &config);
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct BenchConfig {
    lengths: Vec<usize>,
    warmup: usize,
    iters: usize,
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
        if !(1..=privacy_filter::MAX_SEQUENCE_TOKENS).contains(&tokens) {
            bail!(
                "benchmark length {tokens} must be in 1..={}",
                privacy_filter::MAX_SEQUENCE_TOKENS
            );
        }
    }

    Ok(BenchConfig {
        lengths,
        warmup: args.warmup,
        iters: args.iters,
    })
}

fn run_benchmark(filter: &mut PrivacyFilter, config: &BenchConfig) -> Result<()> {
    let lengths = &config.lengths;

    println!(
        "ort privacy-filter | Rampart q4 ONNX | WebGPU EP | {} warmup | {} iters\n",
        config.warmup, config.iters
    );
    println!(
        "| {:>8} | {:>11} | {:>8} | {:>8} |",
        "tokens", "forward ms", "tok/s", "peak MiB"
    );
    println!("|---------:|------------:|---------:|---------:|");

    for &tokens in lengths {
        match filter.benchmark_forward(tokens, config.warmup, config.iters) {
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
                .with_context(|| format!("invalid token length {item:?}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_config_rejects_invalid_lengths_without_loading_model() {
        let args = Args::parse_from(["privacy-filter", "--bench", "--lengths", "one"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("invalid token length"));
    }

    #[test]
    fn benchmark_config_rejects_zero_iters_without_loading_model() {
        let args = Args::parse_from(["privacy-filter", "--bench", "--iters", "0"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("--iters must be greater than zero"));
    }

    #[test]
    fn benchmark_config_rejects_empty_lengths_without_loading_model() {
        let args = Args::parse_from(["privacy-filter", "--bench", "--lengths", ","]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("--lengths must include at least one token count"));
    }

    #[test]
    fn benchmark_config_rejects_zero_length_without_loading_model() {
        let args = Args::parse_from(["privacy-filter", "--bench", "--lengths", "0"]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains("benchmark length 0"));
    }

    #[test]
    fn benchmark_config_rejects_too_large_length_without_loading_model() {
        let too_large = (privacy_filter::MAX_SEQUENCE_TOKENS + 1).to_string();
        let args = Args::parse_from(["privacy-filter", "--bench", "--lengths", &too_large]);

        let err = parse_bench_config(&args).unwrap_err().to_string();

        assert!(err.contains(&format!("benchmark length {too_large}")));
    }
}
