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
            Self::Runtime(error) => {
                (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response()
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
    if request.text.is_empty() {
        return Err(AppError::BadRequest("text must not be empty"));
    }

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
    if request.text.is_empty() {
        return Err(AppError::BadRequest("text must not be empty"));
    }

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
