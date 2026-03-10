mod engine_loop;
mod handlers;
mod sse;
pub mod types;

use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::Router;
use axum::routing::{get, post};
use tower_http::cors::CorsLayer;

use crate::{LLMEngine, RuntimeDevice};

use handlers::AppState;

pub async fn run_server(
    model_path: &str,
    runtime_device: RuntimeDevice,
    host: &str,
    port: u16,
) -> Result<()> {
    tracing_subscriber::fmt::init();

    println!("Loading model from: {model_path}");
    let mut engine = LLMEngine::new(model_path, runtime_device)?;

    let model_name = std::path::Path::new(model_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| model_path.to_string());

    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;

    let (request_tx, request_rx) = mpsc::channel::<engine_loop::InferenceRequest>();

    // Spawn the engine loop in a dedicated thread
    std::thread::spawn(move || {
        engine_loop::run_engine_loop(&mut engine, request_rx);
    });

    let state = AppState {
        request_tx,
        model_name: model_name.clone(),
        created_at,
    };

    let app = Router::new()
        .route("/health", get(handlers::health))
        .route("/v1/models", get(handlers::list_models))
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr = format!("{host}:{port}");
    println!("Server listening on http://{addr}");
    println!("Model: {model_name}");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
