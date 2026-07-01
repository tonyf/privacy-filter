use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use privacy_filter_download::{AssetLocation, AssetSource, ModelCache, default_cache_dir};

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
    let cache_dir = args.cache_dir.unwrap_or_else(default_cache_dir);
    let source = match (args.model, args.tokenizer) {
        (Some(model), Some(tokenizer)) => Some(AssetSource {
            model: parse_asset_location(model),
            tokenizer: parse_asset_location(tokenizer),
        }),
        (None, None) => None,
        _ => bail!("--model and --tokenizer must be provided together"),
    };

    let paths = ModelCache::new(cache_dir).ensure_assets(source.as_ref())?;

    println!("model={}", paths.model.display());
    println!("tokenizer={}", paths.tokenizer.display());

    Ok(())
}

fn parse_asset_location(value: String) -> AssetLocation {
    if value.starts_with("http://") || value.starts_with("https://") {
        AssetLocation::Url(value)
    } else {
        AssetLocation::Path(PathBuf::from(value))
    }
}
