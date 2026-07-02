use std::{fmt, path::Path};

use anyhow::{Result, anyhow, bail};
pub use privacy_filter::{MAX_SEQUENCE_TOKENS, TokenizedInput};
use tokenizers::Tokenizer;

pub struct PrivacyFilterTokenizer {
    tokenizer: Tokenizer,
}

impl fmt::Debug for PrivacyFilterTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrivacyFilterTokenizer")
            .finish_non_exhaustive()
    }
}

impl PrivacyFilterTokenizer {
    pub fn from_path(tokenizer_path: impl AsRef<Path>) -> Result<Self> {
        let tokenizer_path = tokenizer_path.as_ref();

        if !tokenizer_path.exists() {
            bail!(
                "tokenizer path does not exist: {}",
                tokenizer_path.display()
            );
        }

        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|err| {
            anyhow!(
                "failed to load tokenizer {}: {err}",
                tokenizer_path.display()
            )
        })?;

        Ok(Self { tokenizer })
    }

    pub fn tokenize(&self, text: &str) -> Result<TokenizedInput> {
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

        TokenizedInput::from_parts(input_ids, offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_tokenizer_path_reports_path() {
        let err = PrivacyFilterTokenizer::from_path("/missing/tokenizer.json")
            .unwrap_err()
            .to_string();

        assert!(err.contains("tokenizer"));
        assert!(err.contains("/missing/tokenizer.json"));
    }
}
