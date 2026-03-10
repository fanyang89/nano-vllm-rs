use axum::response::sse::{Event, Sse};
use std::convert::Infallible;
use std::sync::mpsc;
use tokio_stream::Stream;

use crate::FinishReason;

use super::engine_loop::StreamEvent;
use super::types::{ChatCompletionChunk, ChunkChoice, ChunkDelta};

pub fn stream_events(
    rx: mpsc::Receiver<StreamEvent>,
    request_id: String,
    model: String,
    created: i64,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let stream = async_stream::stream! {
        // Send initial chunk with role
        let initial = ChatCompletionChunk {
            id: request_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant"),
                    content: None,
                },
                finish_reason: None,
            }],
        };
        let json = serde_json::to_string(&initial).unwrap();
        yield Ok(Event::default().data(json));

        // Stream token deltas
        loop {
            // Use blocking recv in a spawn_blocking to not block the async runtime
            let event = {
                let rx_ref = &rx;
                // We need to move this to a blocking context
                match rx_ref.recv() {
                    Ok(e) => e,
                    Err(_) => break,
                }
            };

            match event {
                StreamEvent::Delta(text) => {
                    let chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: Some(text),
                            },
                            finish_reason: None,
                        }],
                    };
                    let json = serde_json::to_string(&chunk).unwrap();
                    yield Ok(Event::default().data(json));
                }
                StreamEvent::Done { finish_reason } => {
                    let reason_str = match finish_reason {
                        Some(FinishReason::Stop) => "stop",
                        Some(FinishReason::Length) => "length",
                        None => "stop",
                    };
                    let chunk = ChatCompletionChunk {
                        id: request_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: None,
                                content: None,
                            },
                            finish_reason: Some(reason_str.to_string()),
                        }],
                    };
                    let json = serde_json::to_string(&chunk).unwrap();
                    yield Ok(Event::default().data(json));
                    yield Ok(Event::default().data("[DONE]".to_string()));
                    break;
                }
                StreamEvent::Error(e) => {
                    yield Ok(Event::default().data(format!("{{\"error\":\"{e}\"}}")));
                    break;
                }
            }
        }
    };

    Sse::new(stream)
}
