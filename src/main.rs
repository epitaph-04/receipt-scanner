use anyhow::{anyhow, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    routing::{get, post},
};
use rusto::{
    DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, OutputGranularity, RustO,
};
use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::services::{ServeDir, ServeFile};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// A reconstructed receipt: plain text with real line breaks and spacing.
#[derive(Debug, serde::Serialize)]
pub struct ReceiptText {
    pub text: String,
}

/// OCR engine: loaded once at startup, shared by every request.
/// The `Mutex` guard is held inside `spawn_blocking`, so the synchronous
/// RTen inference never blocks the async runtime threads.
#[derive(Clone)]
struct OcrEngine(Arc<Mutex<RustO>>);

#[tokio::main]
async fn main() {
    let public_dir = env::var("FRONTEND_DIR").unwrap_or_else(|_| "./build".to_string());
    let frontend_path = PathBuf::from(&public_dir);
    let index_html_path = frontend_path.join("index.html");

    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                format!("{}=debug,tower_http=debug", env!("CARGO_CRATE_NAME")).into()
            }),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    // Fail fast: without the models the whole app has no purpose.
    let engine = OcrEngine(Arc::new(Mutex::new(
        RustO::initialize(InitializeConfig::ppv6(
            "models/det.rten",
            "models/rec.rten",
            "models/dict.txt",
        ))
        .expect("failed to load OCR models from models/"),
    )));

    let api_routes = Router::new()
        .route("/", get(root))
        .route("/receipt", post(accept_form))
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(
            250 * 1024 * 1024, /* 250mb */
        ))
        .layer(tower_http::trace::TraceLayer::new_for_http());

    let app = Router::new()
        .nest("/api", api_routes)
        .fallback_service(ServeDir::new(frontend_path).not_found_service(ServeFile::new(index_html_path)))
        .with_state(engine);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
    tracing::debug!("listening on {}", listener.local_addr().unwrap());
    axum::serve(listener, app).await.unwrap();
}

async fn root() -> &'static str {
    "Hello, World!"
}

#[cfg(test)]
mod ah_experiments {
    use super::*;

    #[test]
    fn try_ah_options_variants() {
        let image = std::fs::read("/Users/mahassan2001/Desktop/Albert_Heijn_01.jpg").unwrap();

        let variants: Vec<(&str, InitializeConfig, OcrRunOptions)> = vec![
            ("small, default", InitializeConfig::ppv6("models/det.rten", "models/rec.rten", "models/dict.txt"), OcrRunOptions {
                output: OutputGranularity::Spatial,
                line_y_threshold: Some(0.5),
                word_x_threshold: Some(0.4),
                ..Default::default()
            }),
            ("small, text_score 0.6", InitializeConfig::ppv6("models/det.rten", "models/rec.rten", "models/dict.txt"), OcrRunOptions {
                output: OutputGranularity::Spatial,
                line_y_threshold: Some(0.5),
                word_x_threshold: Some(0.4),
                text_score: Some(0.6),
                ..Default::default()
            }),
            ("medium, default", InitializeConfig::ppv6("models/medium/det.rten", "models/medium/rec.rten", "models/medium/dict.txt"), OcrRunOptions {
                output: OutputGranularity::Spatial,
                line_y_threshold: Some(0.5),
                word_x_threshold: Some(0.4),
                ..Default::default()
            }),
        ];

        for (label, init, options) in variants {
            let mut ocr = RustO::initialize(init).unwrap();
            let result = ocr
                .detect_text(&ImageSource::Bytes(image.clone()), &options)
                .unwrap();
            let DetectTextResult::Spatial(text) = result else {
                panic!()
            };
            println!("\n===== {label} =====\n{text}");
        }
    }
}

async fn accept_form(
    State(engine): State<OcrEngine>,
    mut multipart: Multipart,
) -> Result<Json<ReceiptText>, StatusCode> {
    // Collect the first file-looking field; other fields are ignored.
    let mut image: Option<Vec<u8>> = None;
    while let Some(field) = multipart.next_field().await.map_err(|e| {
        tracing::error!("reading multipart body: {e}");
        StatusCode::BAD_REQUEST
    })? {
        let file_like = field.name() == Some("file")
            || field
                .content_type()
                .is_some_and(|ct| ct.starts_with("image/"));
        if !file_like || image.is_some() {
            continue;
        }

        let name = field.name().unwrap_or_default().to_string();
        let data = field.bytes().await.map_err(|e| {
            tracing::error!("reading field `{name}`: {e}");
            StatusCode::BAD_REQUEST
        })?;
        image = Some(data.to_vec());
    }

    let image = image.ok_or(StatusCode::BAD_REQUEST)?;
    let receipt = process_receipt(&engine, image).await.map_err(|e| {
        tracing::error!("receipt processing failed: {e:#}");
        StatusCode::UNPROCESSABLE_ENTITY
    })?;

    Ok(Json(receipt))
}

async fn process_receipt(engine: &OcrEngine, image_bytes: Vec<u8>) -> Result<ReceiptText> {
    // RTen inference is synchronous CPU work — run it on the blocking
    // thread pool so async workers stay responsive.
    let ocr = engine.0.clone();
    let receipt = tokio::task::spawn_blocking(move || -> Result<ReceiptText> {
        let mut ocr = ocr.lock().map_err(|e| anyhow!("OCR engine lock poisoned: {e}"))?;
        let result = ocr.detect_text(
            &ImageSource::Bytes(image_bytes),
            &OcrRunOptions {
                output: OutputGranularity::Spatial,
                line_y_threshold: Some(0.5),
                word_x_threshold: Some(0.4),
                ..Default::default()
            },
        )?;

        let text = match result {
            // Preferred path: the engine's own spatial formatter.
            DetectTextResult::Spatial(text) => text,
            // Fallback: rebuild layout from bounding-box geometry.
            DetectTextResult::Structured(items) => {
                let mut t = String::with_capacity(0);
                for item in items {
                    t.push_str(format!("{}\n", item.text).as_str());
                }
                t
            }
        };

        Ok(ReceiptText { text })
    })
    .await
    .map_err(|e| anyhow!("OCR task failed: {e}"))??;

    Ok(receipt)
}
