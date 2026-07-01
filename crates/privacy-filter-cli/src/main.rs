mod args;

use anyhow::{Context, Result, bail};
use args::{Args, PathResolution, resolve_paths};
use clap::Parser;
use privacy_filter::PrivacyFilter;
use privacy_filter_download::ModelCache;

const DEFAULT_INPUT: &str = "My name is Harry Potter and my email is harry.potter@hogwarts.edu.";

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
                .with_context(|| format!("invalid token length {item:?}"))
        })
        .collect()
}
