use anyhow::Result;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    routing::post,
};
use engine::ocr_engine::OcrEngine;
use std::env;
use std::path::PathBuf;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::services::{ServeDir, ServeFile};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

pub mod engine;
mod enhance;
mod llm;

#[cfg(test)]
mod enhance_tests {
    use crate::enhance::*;

    #[test]
    fn serializes_camel_case_with_nulls() {
        let fields = ReceiptFields {
            merchant: Some("AH".into()),
            address: None,
            date: None,
            currency: Some("EUR".into()),
            total: Some(5.25),
            tax: None,
            payment_method: Some("Maestro".into()),
            items: vec![ReceiptItem { name: "AH Paracetamol".into(), qty: 1.0, price: 1.02 }],
        };
        let json = serde_json::to_string(&fields).unwrap();
        assert!(json.contains("\"paymentMethod\":\"Maestro\""));
        assert!(json.contains("\"tax\":null"));
        assert!(json.contains("\"name\":\"AH Paracetamol\""));
        let back: ReceiptFields = serde_json::from_str(&json).unwrap();
        assert_eq!(back.total, Some(5.25));
    }

    #[test]
    fn summary_prefers_fields_falls_back_to_raw() {
        let f = ReceiptFields {
            merchant: Some("AH".into()),
            address: None,
            date: None,
            currency: None,
            total: Some(5.25),
            tax: None,
            payment_method: None,
            items: vec![],
        };
        assert_eq!(summary_text(Some(&f), "ignored raw"), "AH | total 5.25");
        assert_eq!(summary_text(None, "raw"), "raw");
        // all-fields-empty falls back to raw text
        let empty = ReceiptFields {
            merchant: None,
            address: None,
            date: None,
            currency: None,
            total: None,
            tax: None,
            payment_method: None,
            items: vec![],
        };
        assert_eq!(summary_text(Some(&empty), "raw receipt"), "raw receipt");
    }
}

/// A reconstructed receipt: plain text with real line breaks and spacing.
#[derive(Debug, serde::Serialize)]
pub struct ReceiptText {
    pub text: String,
}

#[tokio::main]
async fn main() -> Result<()> {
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
    let engine = OcrEngine::new()?;

    let api_routes = Router::new()
        .route("/receipt", post(accept_form))
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(
            250 * 1024 * 1024, /* 250mb */
        ))
        .layer(tower_http::trace::TraceLayer::new_for_http());

    let app = Router::new()
        .nest("/api", api_routes)
        .fallback_service(
            ServeDir::new(frontend_path).not_found_service(ServeFile::new(index_html_path)),
        )
        .with_state(engine);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
    tracing::debug!("listening on {}", listener.local_addr().unwrap());
    axum::serve(listener, app).await?;
    Ok(())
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

async fn process_receipt(ocr: &OcrEngine, image_bytes: Vec<u8>) -> Result<ReceiptText> {
    // RTen inference is synchronous CPU work — run it on the blocking
    // thread pool so async workers stay responsive.
    let result = ocr.process(image_bytes).await?;
    Ok(ReceiptText { text: result })
}
