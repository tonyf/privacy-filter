mod http;

use std::{net::SocketAddr, path::PathBuf};

use anyhow::{Result, bail};
use clap::Parser;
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
    let args = Args::parse();
    let paths = resolve_paths(&args)?;
    let filter = PrivacyFilter::from_paths(&paths.model, &paths.tokenizer)?;
    let listener = tokio::net::TcpListener::bind(args.bind).await?;

    axum::serve(listener, http::router(http::AppState::new(filter))).await?;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_model_and_tokenizer_paths_do_not_use_cache() {
        let args = Args::parse_from([
            "privacy-filter-serve",
            "--model",
            "model_q4.onnx",
            "--tokenizer",
            "tokenizer.json",
            "--cache-dir",
            "/missing/cache",
            "--no-download",
        ]);

        let paths = resolve_paths(&args).unwrap();

        assert_eq!(
            paths,
            ModelPaths {
                model: PathBuf::from("model_q4.onnx"),
                tokenizer: PathBuf::from("tokenizer.json"),
            }
        );
    }

    #[test]
    fn no_download_returns_cache_paths() {
        let args = Args::parse_from([
            "privacy-filter-serve",
            "--cache-dir",
            "/tmp/privacy-filter-test-cache",
            "--no-download",
        ]);

        let paths = resolve_paths(&args).unwrap();

        assert_eq!(
            paths,
            ModelPaths {
                model: PathBuf::from("/tmp/privacy-filter-test-cache/model_q4.onnx"),
                tokenizer: PathBuf::from("/tmp/privacy-filter-test-cache/tokenizer.json"),
            }
        );
    }

    #[test]
    fn model_without_tokenizer_errors() {
        let args = Args::parse_from(["privacy-filter-serve", "--model", "model_q4.onnx"]);

        let err = resolve_paths(&args).unwrap_err().to_string();

        assert!(err.contains("--model and --tokenizer must be provided together"));
    }
}
