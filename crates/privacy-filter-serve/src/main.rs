mod http;

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};
use clap::Parser;
use privacy_filter::PrivacyFilter;
use privacy_filter_download::{ModelCache, ModelPaths, default_cache_dir};
use privacy_filter_tokenizer::PrivacyFilterTokenizer;

#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    bind: Option<SocketAddr>,
    #[arg(long)]
    unix_socket: Option<PathBuf>,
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
    let tokenizer = PrivacyFilterTokenizer::from_path(&paths.tokenizer)?;
    let filter = PrivacyFilter::from_model_path(&paths.model)?;
    let target = resolve_listen_target(&args)?;

    serve(filter, tokenizer, target).await?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ListenTarget {
    Tcp(SocketAddr),
    #[cfg(unix)]
    Unix(PathBuf),
}

fn resolve_listen_target(args: &Args) -> Result<ListenTarget> {
    match (args.bind, &args.unix_socket) {
        (Some(_), Some(_)) => bail!("--bind and --unix-socket cannot be used together"),
        (Some(addr), None) => Ok(ListenTarget::Tcp(addr)),
        (None, Some(path)) => unix_listen_target(path),
        (None, None) => Ok(ListenTarget::Tcp("127.0.0.1:8787".parse()?)),
    }
}

#[cfg(unix)]
fn unix_listen_target(path: &Path) -> Result<ListenTarget> {
    Ok(ListenTarget::Unix(path.to_path_buf()))
}

#[cfg(not(unix))]
fn unix_listen_target(_path: &Path) -> Result<ListenTarget> {
    bail!("--unix-socket is only supported on Unix platforms")
}

async fn serve(
    filter: PrivacyFilter,
    tokenizer: PrivacyFilterTokenizer,
    target: ListenTarget,
) -> Result<()> {
    match target {
        ListenTarget::Tcp(addr) => {
            let listener = tokio::net::TcpListener::bind(addr).await?;
            axum::serve(
                listener,
                http::router(http::AppState::new(filter, tokenizer)),
            )
            .await?;
        }
        #[cfg(unix)]
        ListenTarget::Unix(path) => {
            prepare_unix_socket_path(&path)?;
            let listener = tokio::net::UnixListener::bind(&path)?;
            axum::serve(
                listener,
                http::router(http::AppState::new(filter, tokenizer)),
            )
            .await?;
        }
    }

    Ok(())
}

#[cfg(unix)]
fn prepare_unix_socket_path(path: &Path) -> Result<()> {
    use std::{fs, io::ErrorKind, os::unix::fs::FileTypeExt};

    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => {
            fs::remove_file(path)?;
            Ok(())
        }
        Ok(_) => bail!(
            "unix socket path exists and is not a socket: {}",
            path.display()
        ),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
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

    #[test]
    fn default_listen_target_is_tcp_bind_address() {
        let args = Args::parse_from(["privacy-filter-serve"]);

        let target = resolve_listen_target(&args).unwrap();

        assert_eq!(target, ListenTarget::Tcp("127.0.0.1:8787".parse().unwrap()));
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_selects_unix_listener_target() {
        let args = Args::parse_from(["privacy-filter-serve", "--unix-socket", "/tmp/pf.sock"]);

        let target = resolve_listen_target(&args).unwrap();

        assert_eq!(target, ListenTarget::Unix(PathBuf::from("/tmp/pf.sock")));
    }

    #[test]
    fn bind_and_unix_socket_conflict() {
        let args = Args::parse_from([
            "privacy-filter-serve",
            "--bind",
            "127.0.0.1:9000",
            "--unix-socket",
            "/tmp/pf.sock",
        ]);

        let err = resolve_listen_target(&args).unwrap_err().to_string();

        assert!(err.contains("--bind and --unix-socket"));
    }

    #[cfg(unix)]
    #[test]
    fn stale_unix_socket_path_is_removed_before_bind() {
        let temp = tempfile::tempdir().unwrap();
        let socket_path = temp.path().join("privacy-filter.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket_path).unwrap();
        drop(listener);

        prepare_unix_socket_path(&socket_path).unwrap();

        assert!(!socket_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn non_socket_unix_path_is_not_removed() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("privacy-filter.sock");
        std::fs::write(&path, b"not a socket").unwrap();

        let err = prepare_unix_socket_path(&path).unwrap_err().to_string();

        assert!(err.contains("exists and is not a socket"));
        assert!(path.exists());
    }
}
