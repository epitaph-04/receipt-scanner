use anyhow::Result;
use mistralrs::{IsqBits, Model, ModelBuilder, RequestBuilder, TextMessageRole, TextMessages};
use std::sync::Arc;

use crate::enhance::ReceiptFields;

/**
Default extraction model (spec choice: local 2-4B instruct, 4-bit ISQ).
Overridable for experiments via the `EXTRACT_MODEL` env var — but note
that a different model also needs prompt revalidation (see below).
*/
pub const DEFAULT_EXTRACT_MODEL: &str = "Qwen/Qwen3.5-0.8B";

/**
System instructions for receipt extraction. The JSON *format* is enforced
by the schema constraint on the request; this prompt only carries the
extraction semantics (noise lines, product-name expansion, decimal comma,
ISO formats, null for unreadable fields).
*/
pub const EXTRACTION_SYSTEM_PROMPT: &str = r#"You are a receipt data extraction engine.
You receive OCR text captured from a photographed store receipt.
Lines that look like advertisements, posters, or store hours are noise: ignore them.
Expand shorthand product names into their full names (e.g. "PARACETAM" -> "Paracetamol").
Fix OCR artifacts in amounts (a European decimal comma must not become a thousands separator).
Dates are ISO 8601; currency is ISO 4217. Use null for any field you cannot read."#;

/**
Local LLM extraction engine (mistral.rs library mode: in-process,
no server, no port). Model: Qwen2.5-3B-Instruct with 4-bit ISQ,
downloaded to the HF cache on first load (~2 GB, one-time).
*/
#[derive(Clone)]
pub struct MistralEngine {
    model: Arc<Model>,
}

impl MistralEngine {
    pub async fn new() -> Result<Self> {
        let model_id = std::env::var("EXTRACT_MODEL")
            .unwrap_or_else(|_| DEFAULT_EXTRACT_MODEL.into());
        let model = ModelBuilder::new(model_id)
            .with_auto_isq(IsqBits::Four)
            .with_logging()
            .build()
            .await?;
        Ok(Self { model: Arc::new(model) })
    }

    /**
    Extract structured fields from OCR text.

    Output is schema-constrained (`Constraint::JsonSchema` derived from
    `ReceiptFields`), so the model cannot emit prose or fenced JSON; the
    only failure modes are engine/generation errors, which get one retry
    per the spec before surfacing to the caller.
    */
    pub async fn extract(&self, ocr_text: &str) -> Result<ReceiptFields> {
        let messages = |user: String| {
            RequestBuilder::from(
                TextMessages::new()
                    .add_message(TextMessageRole::System, EXTRACTION_SYSTEM_PROMPT)
                    .add_message(TextMessageRole::User, user),
            )
            .set_sampler_max_len(1024)
        };
        tracing::info!(chars = ocr_text.len(), "extraction: attempt 1 started");
        let started = std::time::Instant::now();
        if let Ok(fields) =
            self.model.generate_structured::<ReceiptFields>(messages(ocr_text.to_owned())).await
        {
            tracing::info!(
                chars = ocr_text.len(),
                elapsed = started.elapsed().as_secs_f32(),
                "extraction: attempt 1 succeeded"
            );
            return Ok(fields);
        }
        // First attempt failed (engine/generation error, not output format —
        // the schema constraint already prevents prose). One retry per spec.
        tracing::warn!(
            elapsed = started.elapsed().as_secs_f32(),
            "extraction: attempt 1 failed; retrying once"
        );
        let retried = std::time::Instant::now();
        let result = self
            .model
            .generate_structured::<ReceiptFields>(messages(format!(
                "{ocr_text}\n\nReturn only values that are actually printed on the receipt."
            )))
            .await;
        tracing::info!(
            elapsed = retried.elapsed().as_secs_f32(),
            ok = result.is_ok(),
            "extraction: attempt 2 (strict) finished"
        );
        result.map_err(anyhow::Error::new)
    }
}
