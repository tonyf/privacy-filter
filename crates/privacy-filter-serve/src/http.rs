use std::sync::Arc;

use anyhow::Error;
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use privacy_filter::{PrivacyFilter, Span};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

const EMPTY_TEXT_MESSAGE: &str = "text must not be empty";
const INTERNAL_ERROR_MESSAGE: &str = "internal server error";

#[derive(Clone)]
pub struct AppState {
    filter: Arc<Mutex<PrivacyFilter>>,
}

impl AppState {
    pub fn new(filter: PrivacyFilter) -> Self {
        Self {
            filter: Arc::new(Mutex::new(filter)),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct TextRequest {
    text: String,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    status: &'static str,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpanResponse {
    category: &'static str,
    start: usize,
    end: usize,
    start_token: usize,
    end_token: usize,
    score: f32,
}

#[derive(Debug, Serialize)]
pub struct DetectResponse {
    spans: Vec<SpanResponse>,
}

#[derive(Debug, Serialize)]
pub struct RedactResponse {
    redacted: String,
    spans: Vec<SpanResponse>,
}

#[derive(Debug)]
pub enum AppError {
    BadRequest(&'static str),
    Runtime(Error),
}

impl From<Error> for AppError {
    fn from(error: Error) -> Self {
        Self::Runtime(error)
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        match self {
            Self::BadRequest(message) => (StatusCode::BAD_REQUEST, message).into_response(),
            Self::Runtime(_error) => {
                (StatusCode::INTERNAL_SERVER_ERROR, INTERNAL_ERROR_MESSAGE).into_response()
            }
        }
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/detect", post(detect))
        .route("/redact", post(redact))
        .with_state(state)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn detect(
    State(state): State<AppState>,
    Json(request): Json<TextRequest>,
) -> Result<Json<DetectResponse>, AppError> {
    validate_text(&request.text)?;

    let mut filter = state.filter.lock().await;
    let detection = filter.detect(&request.text)?;

    Ok(Json(DetectResponse {
        spans: detection
            .spans
            .into_iter()
            .map(SpanResponse::from)
            .collect(),
    }))
}

async fn redact(
    State(state): State<AppState>,
    Json(request): Json<TextRequest>,
) -> Result<Json<RedactResponse>, AppError> {
    validate_text(&request.text)?;

    let mut filter = state.filter.lock().await;
    let redaction = filter.redact(&request.text)?;

    Ok(Json(RedactResponse {
        redacted: redaction.redacted,
        spans: redaction
            .spans
            .into_iter()
            .map(SpanResponse::from)
            .collect(),
    }))
}

fn validate_text(text: &str) -> Result<(), AppError> {
    if text.is_empty() {
        return Err(AppError::BadRequest(EMPTY_TEXT_MESSAGE));
    }

    Ok(())
}

impl From<Span> for SpanResponse {
    fn from(span: Span) -> Self {
        Self {
            category: span.category,
            start: span.start,
            end: span.end,
            start_token: span.start_token,
            end_token: span.end_token,
            score: span.score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::to_bytes, http::StatusCode};

    #[tokio::test]
    async fn health_returns_ok_status() {
        let Json(response) = health().await;

        assert_eq!(response.status, "ok");
    }

    #[tokio::test]
    async fn empty_text_validation_returns_bad_request_message() {
        let response = validate_text("").unwrap_err().into_response();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(&body[..], b"text must not be empty");
    }

    #[tokio::test]
    async fn runtime_errors_return_stable_internal_error_message() {
        let response = AppError::from(anyhow::anyhow!("model path /secret/model_q4.onnx failed"))
            .into_response();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();

        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(&body[..], b"internal server error");
    }

    #[test]
    fn redact_response_serializes_redacted_text_and_spans() {
        let body = serde_json::to_value(RedactResponse {
            redacted: "[EMAIL]".to_string(),
            spans: vec![SpanResponse {
                category: "EMAIL",
                start: 0,
                end: 12,
                start_token: 0,
                end_token: 1,
                score: 0.99,
            }],
        })
        .unwrap();

        assert_eq!(body["redacted"], "[EMAIL]");
        assert_eq!(body["spans"][0]["category"], "EMAIL");
        assert_eq!(body["spans"][0]["start"], 0);
    }
}
