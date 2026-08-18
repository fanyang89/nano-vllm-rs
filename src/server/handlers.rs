use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;

use crate::chat::{ChatMessage, ChatRole};
use crate::{FinishReason, SamplingParams};

use super::engine_loop::{InferenceRequest, ResponseChannel, StreamEvent};
use super::sse::stream_events;
use super::types::*;

#[derive(Clone)]
pub struct AppState {
    pub request_tx: mpsc::Sender<InferenceRequest>,
    pub model_name: String,
    pub created_at: i64,
}

pub async fn health() -> impl IntoResponse {
    Json(serde_json::json!({"status": "ok"}))
}

pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelObject {
            id: state.model_name.clone(),
            object: "model",
            created: state.created_at,
            owned_by: "nano-vllm-rs",
        }],
    })
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<impl IntoResponse, (StatusCode, Json<serde_json::Value>)> {
    let messages: Vec<ChatMessage> = req
        .messages
        .iter()
        .map(|m| {
            let role = match m.role.as_str() {
                "system" => ChatRole::System,
                "assistant" => ChatRole::Assistant,
                _ => ChatRole::User,
            };
            ChatMessage::new(role, m.content.clone())
        })
        .collect();

    let do_sample = req.temperature > 1e-10;
    let sampling_params = SamplingParams::new(
        if do_sample { req.temperature } else { 1.0 },
        req.effective_max_tokens(),
        false,
        do_sample,
    );

    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;

    if req.stream {
        let (stream_tx, stream_rx) = mpsc::channel::<StreamEvent>();
        let inference_req = InferenceRequest {
            request_id: request_id.clone(),
            messages,
            sampling_params,
            stream: true,
            response_tx: ResponseChannel::Streaming(stream_tx),
        };

        state.request_tx.send(inference_req).map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "engine unavailable"})),
            )
        })?;

        Ok(stream_events(stream_rx, request_id, state.model_name.clone(), now).into_response())
    } else {
        let (result_tx, result_rx) = mpsc::channel();
        let inference_req = InferenceRequest {
            request_id: request_id.clone(),
            messages,
            sampling_params,
            stream: false,
            response_tx: ResponseChannel::NonStreaming(result_tx),
        };

        state.request_tx.send(inference_req).map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "engine unavailable"})),
            )
        })?;

        // Wait for result in a blocking task so we don't block the async runtime
        let result = tokio::task::spawn_blocking(move || result_rx.recv())
            .await
            .map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": "task join error"})),
                )
            })?
            .map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": "engine channel closed"})),
                )
            })?
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": e})),
                )
            })?;

        let finish_reason = match result.finish_reason {
            Some(FinishReason::Stop) => Some("stop".to_string()),
            Some(FinishReason::Length) => Some("length".to_string()),
            None => Some("stop".to_string()),
        };

        let model_name = req.model;
        let response = ChatCompletionResponse {
            id: request_id,
            object: "chat.completion",
            created: now,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatChoiceMessage {
                    role: "assistant",
                    content: result.text,
                },
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: result.prompt_tokens,
                completion_tokens: result.completion_tokens,
                total_tokens: result.prompt_tokens + result.completion_tokens,
            },
        };

        Ok(Json(response).into_response())
    }
}
