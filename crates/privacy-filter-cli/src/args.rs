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
    Cache {
        cache_dir: PathBuf,
        allow_download: bool,
    },
}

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
