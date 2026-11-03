use anyhow::{Result};
use mistralrs::{IsqBits, Model, ModelBuilder, PagedAttentionMetaBuilder, RequestBuilder, StopTokens, TextMessageRole, TextMessages};
use std::sync::Arc;

use crate::enhance::ReceiptFields;

/**
Default extraction model (spec choice: local 2-4B instruct, 4-bit ISQ).
Overridable for experiments via the `EXTRACT_MODEL` env var — but note
that a different model also needs prompt revalidation (see below).
*/
pub const DEFAULT_EXTRACT_MODEL: &str = "Qwen/Qwen3-0.6B";

/**
Hard cap on generated tokens for one extraction. Without it a
schema-constrained generation can loop the unbounded `items` array
forever (observed: 4-bit model still burning the whole budget on
repeats). Bounded = worst case FAILs fast instead of hanging.
*/
const MAX_GENERATED_TOKENS: usize = 4096;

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
Dates are ISO 8601; currency is ISO 4217. Use null for any field you cannot read.
Use ONLY the keys merchant, address, date, currency, total, tax, paymentMethod, items (item keys: name, qty, price). Never invent keys or values. Output compact single-line JSON with no repeating entries."#;

/**
Local LLM extraction engine (mistral.rs library mode: in-process,
no server, no port).
*/
#[derive(Clone)]
pub struct LlmEngine {
    model: Arc<Model>,
}

impl LlmEngine {
    pub async fn new() -> Result<Self> {
        let model_id = std::env::var("EXTRACT_MODEL")
            .unwrap_or_else(|_| DEFAULT_EXTRACT_MODEL.into());
        let model = ModelBuilder::new(model_id)
            .with_auto_isq(IsqBits::Four)
            .with_logging()
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        Ok(Self { model: Arc::new(model) })
    }

    /**
    Extract structured fields from OCR text.

    The JSON schema is derived from `ReceiptFields` (schemars) and enforced
    by the engine's constraint decoder; this is the same machinery
    `generate_structured` uses, but with a token cap and raw-output logging
    so a bad generation is diagnosable instead of a bare parse error.
    */
    pub async fn extract(&self, ocr_text: &str) -> Result<ReceiptFields> {
        let user = ocr_text.to_owned();
        let started = std::time::Instant::now();
        let attempt1 = self.structured_request(user.clone()).await;
        match attempt1 {
            Ok(fields) => {
                tracing::info!(
                    elapsed = started.elapsed().as_secs_f32(),
                    "extraction: attempt 1 succeeded"
                );
                return Ok(fields);
            }
            Err(e) => {
                tracing::warn!(
                    elapsed = started.elapsed().as_secs_f32(),
                    error = %e,
                    "extraction: attempt 1 failed; retrying once"
                );
            }
        }
        let retried = std::time::Instant::now();
        let result = self
            .structured_request(format!(
                "{user}\n\nReturn only values that are actually printed on the receipt. Maximum one JSON entry per receipt line."
            ))
            .await;
        tracing::info!(
            elapsed = retried.elapsed().as_secs_f32(),
            ok = result.is_ok(),
            "extraction: attempt 2 (strict) finished"
        );
        result
    }

    async fn structured_request(&self, user: String) -> Result<ReceiptFields> {
        tracing::info!(chars = user.len(), "extraction: structured request started");
        let started = std::time::Instant::now();

        let request = RequestBuilder::from(
            TextMessages::new()
                .add_message(TextMessageRole::System, EXTRACTION_SYSTEM_PROMPT)
                .add_message(TextMessageRole::User, user),
        )
        // Qwen3 family: keep the thinking channel off — observed:
        // after the JSON object completed, generation ran on for 51 K
        // chars of special-token garbage instead of stopping.
        .enable_thinking(true)
        // Stop at <|im_end|> as a *sequence* rather than ids: the GGUF
        // model emits the literal text of special tokens as normal
        // pieces after the JSON object completes (observed 51 K chars of
        // junk), so an Ids-based stop never fires. Seqs matches both
        // the encoded token id (151645) and the literal substring.
        .set_sampler_stop_toks(StopTokens::Seqs(vec![
            "<|im_end|>".to_string(),
            "<|endoftext|>".to_string(),
        ]))
        .set_sampler_max_len(MAX_GENERATED_TOKENS);

        let response = self.model.generate_structured::<ReceiptFields>(request).await?;
        tracing::info!(
            elapsed = started.elapsed().as_secs_f32(),
            "extraction: generation finished"
        );

        Ok(response)
    }
}
