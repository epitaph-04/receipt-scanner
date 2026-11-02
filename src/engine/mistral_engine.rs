use anyhow::{bail, Result};
use mistralrs::{
    Constraint, GgufModelBuilder, IsqBits, Model, ModelBuilder, RequestBuilder, StopTokens,
    TextMessageRole, TextMessages,
};
use schemars::schema_for;
use std::sync::Arc;

use crate::enhance::ReceiptFields;

/**
Default extraction model (spec choice: local 2-4B instruct, 4-bit ISQ).
Overridable for experiments via the `EXTRACT_MODEL` env var — but note
that a different model also needs prompt revalidation (see below).
*/
pub const DEFAULT_EXTRACT_MODEL: &str = "Qwen/Qwen3.5-0.8B";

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
pub struct MistralEngine {
    model: Arc<Model>,
}

impl MistralEngine {
    pub async fn new() -> Result<Self> {
        let model = match std::env::var("EXTRACT_MODEL_GGUF") {
            // "bartowski/Qwen_Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf"
            Ok(spec) => {
                let (repo, file) = spec
                    .split_once(':')
                    .ok_or_else(|| anyhow::anyhow!("EXTRACT_MODEL_GGUF must be `<repo>:<gguf file>`"))?;
                tracing::info!(repo, file, "loading GGUF extraction model");
                GgufModelBuilder::new(repo, vec![file])
                    .with_logging()
                    .build()
                    .await?
            }
            Err(_) => {
                let model_id = std::env::var("EXTRACT_MODEL")
                    .unwrap_or_else(|_| DEFAULT_EXTRACT_MODEL.into());
                ModelBuilder::new(model_id)
                    .with_auto_isq(IsqBits::Four)
                    .with_logging()
                    .build()
                    .await?
            }
        };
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
        let schema = serde_json::to_value(schema_for!(ReceiptFields))?;

        let request = RequestBuilder::from(
            TextMessages::new()
                .add_message(TextMessageRole::System, EXTRACTION_SYSTEM_PROMPT)
                .add_message(TextMessageRole::User, user),
        )
        .set_constraint(Constraint::JsonSchema(schema))
        // Qwen3 family: keep the thinking channel off — observed:
        // after the JSON object completed, generation ran on for 51 K
        // chars of special-token garbage instead of stopping.
        .enable_thinking(false)
        // Stop at <|im_end|> (Qwen family EOS id, incl. the GGUF path
        // whose metadata confirms 151645) instead of only at max_len.
        .set_sampler_stop_toks(StopTokens::Ids(vec![151645]))
        .set_sampler_max_len(MAX_GENERATED_TOKENS);

        let response = self.model.send_chat_request(request).await?;
        tracing::info!(
            elapsed = started.elapsed().as_secs_f32(),
            "extraction: generation finished"
        );

        let content = response
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();
        if content.is_empty() {
            bail!("generation returned empty content");
        }
        // Truncated peek: enough to spot loops/verbosity, not flood the log.
        tracing::debug!(raw = %truncate(&content, 800), "extraction: raw model output");

        // The engine can emit trailing garbage after the JSON completes
        // (special tokens etc.), so strict from_str fails with "trailing
        // characters" even when the object itself is correct. Extract the
        // first balanced {...} and parse only that.
        let json = extract_first_object(&content)
            .ok_or_else(|| anyhow::anyhow!("no JSON object found in output; raw starts with: {:?}", truncate(&content, 400)))?;

        serde_json::from_str::<ReceiptFields>(&json).and_then(|f| {
            if f.is_empty() {
                // A valid-but-empty object is a failed extraction, not a
                // success — observed: `{}` under schema constraint.
                Err(serde::de::Error::custom(
                    "model returned an empty object; no usable fields",
                ))
            } else {
                tracing::info!(
                    merchant = f.merchant.as_deref().unwrap_or("-"),
                    total = f.total.unwrap_or(f64::NAN),
                    items = f.items.len(),
                    "extraction: fields ready"
                );
                Ok(f)
            }
        }).map_err(|e| {
            anyhow::anyhow!("parse failed: {e}; raw starts with: {:?}", truncate(&content, 400))
        })
    }
}

/**
Extract the first balanced top-level JSON object from text (string literals
and escapes respected). Returns the exact substring, without trailing junk
the engine may have appended after the object completed.
*/
fn extract_first_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in text[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn truncate(text: &str, max_chars: usize) -> String {
    let mut end = 0;
    let mut len = 0;
    for c in text.chars() {
        if len >= max_chars {
            break;
        }
        end += c.len_utf8();
        len += 1;
    }
    if end < text.len() {
        let _ = &text[..end];
        format!("{}…[{} more chars]", &text[..end], text.len() - end)
    } else {
        text.to_string()
    }
}
