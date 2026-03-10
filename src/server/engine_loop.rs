use std::collections::HashMap;
use std::sync::mpsc;
use std::time::Duration;

use crate::chat::{ChatMessage, render_chat_prompt};
use crate::{FinishReason, LLMEngine, SamplingParams};

pub struct InferenceRequest {
    pub request_id: String,
    pub messages: Vec<ChatMessage>,
    pub sampling_params: SamplingParams,
    pub stream: bool,
    pub response_tx: ResponseChannel,
}

pub enum ResponseChannel {
    NonStreaming(mpsc::Sender<Result<CompletionResult, String>>),
    Streaming(mpsc::Sender<StreamEvent>),
}

pub struct CompletionResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug)]
pub enum StreamEvent {
    Delta(String),
    Done {
        finish_reason: Option<FinishReason>,
    },
    Error(String),
}

struct InFlightRequest {
    _request_id: String,
    _seq_id: usize,
    stream: bool,
    response_tx: ResponseChannel,
    sent_text_len: usize,
}

pub fn run_engine_loop(engine: &mut LLMEngine, rx: mpsc::Receiver<InferenceRequest>) {
    let chat_format = engine.chat_format();
    let mut in_flight: HashMap<usize, InFlightRequest> = HashMap::new();

    loop {
        // If no active work, block on the channel (with timeout to allow graceful shutdown)
        if !engine.has_pending() && in_flight.is_empty() {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(req) => {
                    accept_request(&mut in_flight, engine, chat_format, req);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        // Drain any additional pending requests
        while let Ok(req) = rx.try_recv() {
            accept_request(&mut in_flight, engine, chat_format, req);
        }

        if !engine.has_pending() {
            continue;
        }

        // Run one engine step
        let events = match engine.step_once() {
            Ok(events) => events,
            Err(e) => {
                eprintln!("Engine step error: {e}");
                // Notify all in-flight requests of the error
                for (_, flight) in in_flight.drain() {
                    match flight.response_tx {
                        ResponseChannel::NonStreaming(tx) => {
                            let _ = tx.send(Err(e.to_string()));
                        }
                        ResponseChannel::Streaming(tx) => {
                            let _ = tx.send(StreamEvent::Error(e.to_string()));
                        }
                    }
                }
                continue;
            }
        };

        // Process token events
        for event in events {
            let Some(flight) = in_flight.get_mut(&event.seq_id) else {
                continue;
            };

            if flight.stream {
                // Get all completion tokens so far, decode, diff against sent text
                if let Some(all_tokens) = engine.completion_token_ids(event.seq_id) {
                    let full_text = engine.decode_tokens(&all_tokens);
                    if full_text.len() > flight.sent_text_len {
                        let delta = full_text[flight.sent_text_len..].to_string();
                        flight.sent_text_len = full_text.len();
                        if let ResponseChannel::Streaming(ref tx) = flight.response_tx {
                            let _ = tx.send(StreamEvent::Delta(delta));
                        }
                    }
                }

                if event.is_finished {
                    if let ResponseChannel::Streaming(ref tx) = flight.response_tx {
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: event.finish_reason,
                        });
                    }
                    in_flight.remove(&event.seq_id);
                }
            } else if event.is_finished {
                // Non-streaming: send full result when done
                let prompt_tokens = engine.prompt_token_count(event.seq_id).unwrap_or(0);
                let all_tokens = engine
                    .completion_token_ids(event.seq_id)
                    .unwrap_or_default();
                let text = engine.decode_tokens(&all_tokens);
                let completion_tokens = all_tokens.len();

                let flight = in_flight.remove(&event.seq_id).unwrap();
                if let ResponseChannel::NonStreaming(tx) = flight.response_tx {
                    let _ = tx.send(Ok(CompletionResult {
                        text,
                        prompt_tokens,
                        completion_tokens,
                        finish_reason: event.finish_reason,
                    }));
                }
            }
        }
    }
}

fn accept_request(
    in_flight: &mut HashMap<usize, InFlightRequest>,
    engine: &mut LLMEngine,
    chat_format: crate::chat::ChatFormat,
    req: InferenceRequest,
) {
    let prompt = render_chat_prompt(&req.messages, chat_format, false);
    match engine.add_formatted_request_returning_id(&prompt, &req.sampling_params) {
        Ok(seq_id) => {
            in_flight.insert(
                seq_id,
                InFlightRequest {
                    _request_id: req.request_id,
                    _seq_id: seq_id,
                    stream: req.stream,
                    response_tx: req.response_tx,
                    sent_text_len: 0,
                },
            );
        }
        Err(e) => match req.response_tx {
            ResponseChannel::NonStreaming(tx) => {
                let _ = tx.send(Err(e.to_string()));
            }
            ResponseChannel::Streaming(tx) => {
                let _ = tx.send(StreamEvent::Error(e.to_string()));
            }
        },
    }
}
