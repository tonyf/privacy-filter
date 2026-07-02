use std::{fmt, path::Path};

use anyhow::{Result, anyhow, bail};
use ort::{
    ep, inputs,
    session::{Session, SessionOutputs, builder::GraphOptimizationLevel},
    value::{DynValue, TensorRef},
};

const OUTPUT_NAME: &str = "logits";
const NUM_LABELS: usize = 35;

pub const MAX_SEQUENCE_TOKENS: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub category: &'static str,
    pub start: usize,
    pub end: usize,
    pub start_token: usize,
    pub end_token: usize,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub spans: Vec<Span>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Redaction {
    pub spans: Vec<Span>,
    pub redacted: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedInput {
    input_ids: Vec<i64>,
    offsets: Vec<(usize, usize)>,
}

impl TokenizedInput {
    pub fn from_parts(input_ids: Vec<i64>, offsets: Vec<(usize, usize)>) -> Result<Self> {
        validate_tokenized_input_count(input_ids.len())?;

        if input_ids.len() != offsets.len() {
            bail!(
                "input produced {} token ids but {} offsets",
                input_ids.len(),
                offsets.len()
            );
        }

        Ok(Self { input_ids, offsets })
    }

    pub fn input_ids(&self) -> &[i64] {
        &self.input_ids
    }

    pub fn offsets(&self) -> &[(usize, usize)] {
        &self.offsets
    }
}

pub struct PrivacyFilter {
    session: Session,
}

impl fmt::Debug for PrivacyFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrivacyFilter").finish_non_exhaustive()
    }
}

impl PrivacyFilter {
    pub fn from_model_path(model_path: impl AsRef<Path>) -> Result<Self> {
        let model_path = model_path.as_ref();

        if !model_path.exists() {
            bail!("model path does not exist: {}", model_path.display());
        }

        Ok(Self {
            session: create_session(model_path)?,
        })
    }

    pub fn detect_tokenized(&mut self, text: &str, input: &TokenizedInput) -> Result<Detection> {
        let logits = run_logits(&mut self.session, input.input_ids())?;
        let label_ids = argmax_decode(&logits, input.input_ids().len());
        let token_scores = selected_label_scores(&logits, &label_ids);
        let spans = labels_to_spans(text, &label_ids, input.offsets(), &token_scores);

        Ok(Detection { spans })
    }

    pub fn redact_tokenized(&mut self, text: &str, input: &TokenizedInput) -> Result<Redaction> {
        let Detection { spans } = self.detect_tokenized(text, input)?;
        let redacted = redact_text(text, &spans);

        Ok(Redaction { spans, redacted })
    }

    pub fn forward_token_ids(&mut self, input_ids: &[i64]) -> Result<Vec<f32>> {
        validate_forward_token_count(input_ids.len())?;

        run_logits(&mut self.session, input_ids)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Boundary {
    Begin,
    Inside,
}

#[derive(Debug, Clone, Copy)]
struct Label {
    category: Option<&'static str>,
    boundary: Option<Boundary>,
    redact: bool,
}

#[derive(Debug)]
struct ActiveSpan {
    category: &'static str,
    start: usize,
    end: usize,
    start_token: usize,
    end_token: usize,
    score_sum: f32,
    token_count: usize,
}

impl ActiveSpan {
    fn new(category: &'static str, start: usize, end: usize, token_idx: usize, score: f32) -> Self {
        Self {
            category,
            start,
            end,
            start_token: token_idx,
            end_token: token_idx + 1,
            score_sum: score,
            token_count: 1,
        }
    }

    fn extend(&mut self, end: usize, token_idx: usize, score: f32) {
        self.end = end;
        self.end_token = token_idx + 1;
        self.score_sum += score;
        self.token_count += 1;
    }

    fn finish(self) -> Span {
        Span {
            category: self.category,
            start: self.start,
            end: self.end,
            start_token: self.start_token,
            end_token: self.end_token,
            score: self.score_sum / self.token_count as f32,
        }
    }
}

const LABELS: [Label; NUM_LABELS] = [
    Label {
        category: None,
        boundary: None,
        redact: false,
    },
    Label {
        category: Some("GIVEN_NAME"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("GIVEN_NAME"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("SURNAME"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("SURNAME"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("EMAIL"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("EMAIL"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("PHONE"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("PHONE"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("URL"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("URL"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("TAX_ID"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("TAX_ID"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("BANK_ACCOUNT"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("BANK_ACCOUNT"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("ROUTING_NUMBER"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("ROUTING_NUMBER"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("GOVERNMENT_ID"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("GOVERNMENT_ID"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("PASSPORT"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("PASSPORT"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("DRIVERS_LICENSE"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("DRIVERS_LICENSE"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("BUILDING_NUMBER"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("BUILDING_NUMBER"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("STREET_NAME"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("STREET_NAME"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("SECONDARY_ADDRESS"),
        boundary: Some(Boundary::Begin),
        redact: true,
    },
    Label {
        category: Some("SECONDARY_ADDRESS"),
        boundary: Some(Boundary::Inside),
        redact: true,
    },
    Label {
        category: Some("CITY"),
        boundary: Some(Boundary::Begin),
        redact: false,
    },
    Label {
        category: Some("CITY"),
        boundary: Some(Boundary::Inside),
        redact: false,
    },
    Label {
        category: Some("STATE"),
        boundary: Some(Boundary::Begin),
        redact: false,
    },
    Label {
        category: Some("STATE"),
        boundary: Some(Boundary::Inside),
        redact: false,
    },
    Label {
        category: Some("ZIP_CODE"),
        boundary: Some(Boundary::Begin),
        redact: false,
    },
    Label {
        category: Some("ZIP_CODE"),
        boundary: Some(Boundary::Inside),
        redact: false,
    },
];

fn create_session(model_path: impl AsRef<Path>) -> Result<Session> {
    Session::builder()
        .map_err(|err| anyhow!("failed to create ONNX Runtime session builder: {err}"))?
        .with_execution_providers([ep::WebGPU::default().build().error_on_failure()])
        .map_err(|err| anyhow!("failed to register WebGPU execution provider: {err}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|err| anyhow!("failed to set graph optimization level: {err}"))?
        .with_intra_threads(1)
        .map_err(|err| anyhow!("failed to set ONNX Runtime thread count: {err}"))?
        .commit_from_file(model_path)
        .map_err(|err| anyhow!("failed to load ONNX model: {err}"))
}

fn validate_tokenized_input_count(token_count: usize) -> Result<()> {
    if token_count == 0 {
        bail!("input produced no tokens");
    }
    if token_count > MAX_SEQUENCE_TOKENS {
        bail!(
            "input produced {} tokens; Rampart supports at most {} tokens",
            token_count,
            MAX_SEQUENCE_TOKENS
        );
    }

    Ok(())
}

fn validate_forward_token_count(token_count: usize) -> Result<()> {
    if token_count == 0 {
        bail!("input token ids must not be empty");
    }
    if token_count > MAX_SEQUENCE_TOKENS {
        bail!(
            "input token ids length {} exceeds Rampart's {}-token maximum",
            token_count,
            MAX_SEQUENCE_TOKENS
        );
    }

    Ok(())
}

fn model_output<'outputs>(outputs: &'outputs SessionOutputs<'_>) -> Result<&'outputs DynValue> {
    if let Some(output) = outputs.get(OUTPUT_NAME) {
        Ok(output)
    } else if outputs.len() == 1 {
        Ok(&outputs[0])
    } else {
        let names = outputs.keys().collect::<Vec<_>>().join(", ");
        Err(anyhow!(
            "no output named {OUTPUT_NAME:?}; available outputs: {names}"
        ))
    }
}

fn logits_from_output<'a>(shape: &[i64], logits: &'a [f32], seq_len: usize) -> Result<&'a [f32]> {
    match shape {
        [1, tokens, labels] if *tokens as usize == seq_len && *labels as usize == NUM_LABELS => {
            Ok(logits)
        }
        [tokens, labels] if *tokens as usize == seq_len && *labels as usize == NUM_LABELS => {
            Ok(logits)
        }
        _ => Err(anyhow!(
            "unexpected logits shape {:?}; expected [1, {}, {}]",
            shape,
            seq_len,
            NUM_LABELS
        )),
    }
}

fn argmax_decode(logits: &[f32], seq_len: usize) -> Vec<usize> {
    (0..seq_len)
        .map(|token_idx| {
            let row = &logits[token_idx * NUM_LABELS..(token_idx + 1) * NUM_LABELS];
            row.iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(label_id, _)| label_id)
                .unwrap_or(0)
        })
        .collect()
}

fn selected_label_scores(logits: &[f32], label_ids: &[usize]) -> Vec<f32> {
    label_ids
        .iter()
        .enumerate()
        .map(|(token_idx, label_id)| {
            let row = &logits[token_idx * NUM_LABELS..(token_idx + 1) * NUM_LABELS];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator = row.iter().map(|score| (*score - max).exp()).sum::<f32>();
            (row[*label_id] - max).exp() / denominator
        })
        .collect()
}

fn labels_to_spans(
    input: &str,
    label_ids: &[usize],
    offsets: &[(usize, usize)],
    token_scores: &[f32],
) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut active: Option<ActiveSpan> = None;

    for (token_idx, (&label_id, &(start, end))) in label_ids.iter().zip(offsets).enumerate() {
        if start == end || input.get(start..end).is_none() {
            if let Some(span) = active.take() {
                spans.push(span.finish());
            }
            continue;
        }

        let Some(label) = LABELS.get(label_id).copied() else {
            if let Some(span) = active.take() {
                spans.push(span.finish());
            }
            continue;
        };

        if !label.redact {
            if let Some(span) = active.take() {
                spans.push(span.finish());
            }
            continue;
        }

        match (label.boundary, label.category) {
            (Some(Boundary::Begin), Some(category)) => {
                if let Some(span) = active.take() {
                    spans.push(span.finish());
                }
                active = Some(ActiveSpan::new(
                    category,
                    start,
                    end,
                    token_idx,
                    token_scores[token_idx],
                ));
            }
            (Some(Boundary::Inside), Some(category)) => {
                if let Some(span) = active.as_mut()
                    && span.category == category
                {
                    span.extend(end, token_idx, token_scores[token_idx]);
                } else {
                    if let Some(span) = active.take() {
                        spans.push(span.finish());
                    }
                    active = Some(ActiveSpan::new(
                        category,
                        start,
                        end,
                        token_idx,
                        token_scores[token_idx],
                    ));
                }
            }
            _ => {
                if let Some(span) = active.take() {
                    spans.push(span.finish());
                }
            }
        }
    }

    if let Some(span) = active.take() {
        spans.push(span.finish());
    }

    spans
}

fn redact_text(input: &str, spans: &[Span]) -> String {
    let mut redacted = String::new();
    let mut cursor = 0;

    for span in spans {
        if span.start < cursor {
            continue;
        }
        redacted.push_str(&input[cursor..span.start]);
        redacted.push('[');
        redacted.push_str(span.category);
        redacted.push(']');
        cursor = span.end;
    }

    redacted.push_str(&input[cursor..]);
    redacted
}

fn run_logits(session: &mut Session, input_ids: &[i64]) -> Result<Vec<f32>> {
    let seq_len = input_ids.len();
    let attention_mask = vec![1_i64; seq_len];
    let token_type_ids = vec![0_i64; seq_len];
    let input_ids_tensor = TensorRef::from_array_view((vec![1_i64, seq_len as i64], input_ids))
        .map_err(|err| anyhow!("failed to create input_ids tensor: {err}"))?;
    let attention_mask_tensor =
        TensorRef::from_array_view((vec![1_i64, seq_len as i64], attention_mask.as_slice()))
            .map_err(|err| anyhow!("failed to create attention_mask tensor: {err}"))?;
    let token_type_ids_tensor =
        TensorRef::from_array_view((vec![1_i64, seq_len as i64], token_type_ids.as_slice()))
            .map_err(|err| anyhow!("failed to create token_type_ids tensor: {err}"))?;
    let outputs = session
        .run(inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids_tensor
        ])
        .map_err(|err| anyhow!("failed to run ONNX model: {err}"))?;
    let output = model_output(&outputs)?;
    let (shape, logits) = output
        .try_extract_tensor::<f32>()
        .map_err(|err| anyhow!("failed to extract {OUTPUT_NAME} output tensor: {err}"))?;

    Ok(logits_from_output(shape, logits, seq_len)?.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_from_output_accepts_rampart_35_label_shape() {
        let logits = vec![0.0; 2 * 35];

        let output = logits_from_output(&[1, 2, 35], &logits, 2).unwrap();

        assert_eq!(output.len(), logits.len());
    }

    #[test]
    fn labels_to_spans_uses_rampart_bio_labels_and_keeps_coarse_geography() {
        let input = "Alex moved to Berlin at 12 Elm Street";
        let label_ids = vec![1, 29, 23, 25, 26];
        let offsets = vec![(0, 4), (14, 20), (24, 26), (27, 30), (31, 37)];
        let scores = vec![0.95, 0.94, 0.93, 0.92, 0.91];

        let spans = labels_to_spans(input, &label_ids, &offsets, &scores);

        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].category, "GIVEN_NAME");
        assert_eq!(spans[0].start..spans[0].end, 0..4);
        assert_eq!(spans[1].category, "BUILDING_NUMBER");
        assert_eq!(spans[1].start..spans[1].end, 24..26);
        assert_eq!(spans[2].category, "STREET_NAME");
        assert_eq!(spans[2].start..spans[2].end, 27..37);
        assert_eq!(
            redact_text(input, &spans),
            "[GIVEN_NAME] moved to Berlin at [BUILDING_NUMBER] [STREET_NAME]"
        );
    }

    #[test]
    fn tokenized_input_requires_matching_ids_and_offsets() {
        let err = TokenizedInput::from_parts(vec![1, 2], vec![(0, 1)])
            .unwrap_err()
            .to_string();

        assert!(err.contains("2 token ids but 1 offsets"));
    }

    #[test]
    fn constructor_reports_missing_explicit_model_path() {
        let err = PrivacyFilter::from_model_path("/missing/model_q4.onnx")
            .unwrap_err()
            .to_string();

        assert!(err.contains("model"));
        assert!(err.contains("/missing/model_q4.onnx"));
    }
}
