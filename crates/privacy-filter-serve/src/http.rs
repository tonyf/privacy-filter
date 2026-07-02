use std::sync::Arc;

use anyhow::Error;
use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use privacy_filter::{PrivacyFilter, Span};
use privacy_filter_tokenizer::PrivacyFilterTokenizer;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

const EMPTY_TEXT_MESSAGE: &str = "text must not be empty";
const INTERNAL_ERROR_MESSAGE: &str = "internal server error";

#[derive(Clone)]
pub struct AppState {
    filter: Arc<Mutex<PrivacyFilter>>,
    tokenizer: Arc<PrivacyFilterTokenizer>,
}

impl AppState {
    pub fn new(filter: PrivacyFilter, tokenizer: PrivacyFilterTokenizer) -> Self {
        Self {
            filter: Arc::new(Mutex::new(filter)),
            tokenizer: Arc::new(tokenizer),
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
    payload: Result<Json<TextRequest>, JsonRejection>,
) -> Result<Json<DetectResponse>, AppError> {
    let request = parse_text_request(payload)?;
    validate_text(&request.text)?;

    let tokenized = state.tokenizer.tokenize(&request.text)?;
    let mut filter = state.filter.lock().await;
    let detection = filter.detect_tokenized(&request.text, &tokenized)?;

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
    payload: Result<Json<TextRequest>, JsonRejection>,
) -> Result<Json<RedactResponse>, AppError> {
    let request = parse_text_request(payload)?;
    validate_text(&request.text)?;

    let tokenized = state.tokenizer.tokenize(&request.text)?;
    let mut filter = state.filter.lock().await;
    let redaction = filter.redact_tokenized(&request.text, &tokenized)?;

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

fn parse_text_request(
    payload: Result<Json<TextRequest>, JsonRejection>,
) -> Result<TextRequest, AppError> {
    payload
        .map(|Json(request)| request)
        .map_err(|_rejection| AppError::BadRequest(EMPTY_TEXT_MESSAGE))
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
    use axum::{
        body::{Body, to_bytes},
        http::{Request, StatusCode},
        routing::post,
    };
    use tower::ServiceExt;

    async fn validate_only(
        payload: Result<Json<TextRequest>, JsonRejection>,
    ) -> Result<StatusCode, AppError> {
        let request = parse_text_request(payload)?;
        validate_text(&request.text)?;

        Ok(StatusCode::NO_CONTENT)
    }

    async fn post_validate(body: &'static str, content_type: Option<&'static str>) -> Response {
        let app = Router::new().route("/detect", post(validate_only));
        let mut request = Request::post("/detect").body(Body::from(body)).unwrap();
        if let Some(content_type) = content_type {
            request
                .headers_mut()
                .insert("content-type", content_type.parse().unwrap());
        }

        app.oneshot(request).await.unwrap()
    }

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
    async fn missing_text_json_returns_bad_request_message() {
        let response = post_validate("{}", Some("application/json")).await;
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(&body[..], b"text must not be empty");
    }

    #[tokio::test]
    async fn malformed_json_returns_bad_request_message() {
        let response = post_validate("{", Some("application/json")).await;
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(&body[..], b"text must not be empty");
    }

    #[tokio::test]
    async fn missing_content_type_returns_bad_request_message() {
        let response = post_validate(r#"{"text":"hello"}"#, None).await;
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
