mod args;

use anyhow::Result;
use args::{Args, PathResolution, resolve_paths};
use clap::Parser;
use privacy_filter::PrivacyFilter;
use privacy_filter_download::ModelCache;

const DEFAULT_INPUT: &str = "My name is Harry Potter and my email is harry.potter@hogwarts.edu.";

fn main() -> Result<()> {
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
