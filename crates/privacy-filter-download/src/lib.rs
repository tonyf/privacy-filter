use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};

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
    env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("privacy-filter")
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
        let mut missing = Vec::new();

        if !asset_ready(&paths.model) {
            missing.push(MODEL_FILE);
        }

        if !asset_ready(&paths.tokenizer) {
            missing.push(TOKENIZER_FILE);
        }

        if missing.is_empty() {
            return Ok(paths);
        }

        let source =
            source.with_context(|| format!("missing cached asset(s): {}", missing.join(", ")))?;

        fs::create_dir_all(&self.cache_dir).with_context(|| {
            format!("create model cache directory {}", self.cache_dir.display())
        })?;

        if !asset_ready(&paths.model) {
            materialize_asset(&source.model, &paths.model, MODEL_FILE)?;
        }

        if !asset_ready(&paths.tokenizer) {
            materialize_asset(&source.tokenizer, &paths.tokenizer, TOKENIZER_FILE)?;
        }

        Ok(paths)
    }
}

fn asset_ready(path: &Path) -> bool {
    path.metadata()
        .map(|metadata| metadata.is_file() && metadata.len() > 0)
        .unwrap_or(false)
}

fn materialize_asset(source: &AssetLocation, destination: &Path, file_name: &str) -> Result<()> {
    let temp_path = temporary_path(destination, file_name)?;
    let result = write_temp_asset(source, &temp_path, file_name).and_then(|bytes_written| {
        if bytes_written == 0 {
            bail!("empty asset {file_name} from {}", source_label(source));
        }

        remove_invalid_destination(destination, file_name)?;

        fs::rename(&temp_path, destination).with_context(|| {
            format!(
                "rename temporary asset {} to {}",
                temp_path.display(),
                destination.display()
            )
        })
    });

    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }

    result
}

fn remove_invalid_destination(destination: &Path, file_name: &str) -> Result<()> {
    if asset_ready(destination) {
        return Ok(());
    }

    let metadata = match destination.symlink_metadata() {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(error).with_context(|| {
                format!(
                    "inspect cached asset {file_name} at {}",
                    destination.display()
                )
            });
        }
    };

    if metadata.is_dir() {
        fs::remove_dir_all(destination).with_context(|| {
            format!(
                "remove invalid cached directory {file_name} at {}",
                destination.display()
            )
        })
    } else {
        fs::remove_file(destination).with_context(|| {
            format!(
                "remove invalid cached asset {file_name} at {}",
                destination.display()
            )
        })
    }
}

fn write_temp_asset(source: &AssetLocation, temp_path: &Path, file_name: &str) -> Result<u64> {
    let mut output = File::create(temp_path)
        .with_context(|| format!("create temporary asset file {}", temp_path.display()))?;

    let bytes_written = match source {
        AssetLocation::Path(source_path) => {
            let mut input = File::open(source_path).with_context(|| {
                format!(
                    "copy {file_name} from local source {}",
                    source_path.display()
                )
            })?;
            io::copy(&mut input, &mut output).with_context(|| {
                format!(
                    "copy {file_name} from local source {}",
                    source_path.display()
                )
            })?
        }
        AssetLocation::Url(url) => {
            let mut response = ureq::get(url)
                .call()
                .with_context(|| format!("download {file_name} from {url}"))?;
            let mut reader = response.body_mut().as_reader();
            io::copy(&mut reader, &mut output)
                .with_context(|| format!("download {file_name} from {url}"))?
        }
    };

    output
        .flush()
        .with_context(|| format!("flush temporary asset file {}", temp_path.display()))?;

    Ok(bytes_written)
}

fn source_label(source: &AssetLocation) -> String {
    match source {
        AssetLocation::Path(path) => path.display().to_string(),
        AssetLocation::Url(url) => url.clone(),
    }
}

fn temporary_path(destination: &Path, file_name: &str) -> Result<PathBuf> {
    let parent = destination.parent().with_context(|| {
        format!(
            "resolve destination directory for {}",
            destination.display()
        )
    })?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("resolve system time for temporary asset name")?
        .as_nanos();

    Ok(parent.join(format!(".{file_name}.{}.{}.tmp", std::process::id(), nanos)))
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

        assert_eq!(
            paths.model,
            PathBuf::from("/tmp/privacy-filter-cache/model_q4.onnx")
        );
        assert_eq!(
            paths.tokenizer,
            PathBuf::from("/tmp/privacy-filter-cache/tokenizer.json")
        );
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
    fn ensure_assets_repairs_zero_byte_cached_model_from_local_source() {
        let temp = tempfile::tempdir().unwrap();
        let source_dir = temp.path().join("source");
        let cache_dir = temp.path().join("cache");
        fs::create_dir_all(&source_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let source_model = source_dir.join(MODEL_FILE);
        let source_tokenizer = source_dir.join(TOKENIZER_FILE);
        fs::write(&source_model, b"model").unwrap();
        fs::write(&source_tokenizer, b"source tokenizer").unwrap();

        let cached_model = cache_dir.join(MODEL_FILE);
        let cached_tokenizer = cache_dir.join(TOKENIZER_FILE);
        fs::write(&cached_model, b"").unwrap();
        fs::write(&cached_tokenizer, b"cached tokenizer").unwrap();

        let cache = ModelCache::new(&cache_dir);
        let paths = cache
            .ensure_assets(Some(&AssetSource {
                model: AssetLocation::Path(source_model),
                tokenizer: AssetLocation::Path(source_tokenizer),
            }))
            .unwrap();

        assert_eq!(fs::read(paths.model).unwrap(), b"model");
        assert_eq!(fs::read(paths.tokenizer).unwrap(), b"cached tokenizer");
    }

    #[test]
    fn ensure_assets_repairs_directory_cached_model_from_local_source() {
        let temp = tempfile::tempdir().unwrap();
        let source_dir = temp.path().join("source");
        let cache_dir = temp.path().join("cache");
        fs::create_dir_all(&source_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let source_model = source_dir.join(MODEL_FILE);
        let source_tokenizer = source_dir.join(TOKENIZER_FILE);
        fs::write(&source_model, b"model").unwrap();
        fs::write(&source_tokenizer, b"source tokenizer").unwrap();

        let cached_model = cache_dir.join(MODEL_FILE);
        let cached_tokenizer = cache_dir.join(TOKENIZER_FILE);
        fs::create_dir(&cached_model).unwrap();
        fs::write(&cached_tokenizer, b"cached tokenizer").unwrap();

        let cache = ModelCache::new(&cache_dir);
        let paths = cache
            .ensure_assets(Some(&AssetSource {
                model: AssetLocation::Path(source_model),
                tokenizer: AssetLocation::Path(source_tokenizer),
            }))
            .unwrap();

        assert_eq!(fs::read(paths.model).unwrap(), b"model");
        assert_eq!(fs::read(paths.tokenizer).unwrap(), b"cached tokenizer");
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
