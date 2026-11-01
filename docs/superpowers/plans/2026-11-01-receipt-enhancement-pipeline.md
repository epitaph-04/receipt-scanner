# Receipt Enhancement Pipeline (LLM Extraction + Semantic Search) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After OCR, normalize + structure the receipt text with a local mistral.rs LLM, embed each receipt, index it in a pure-Rust HNSW graph, and serve semantic search.

**Architecture:** One Axum binary gains two in-process mistral.rs engines (chat + embedding, both loaded once at startup, no HTTP server), a JSONL record store, and an hnsw_rs vector index kept besides them. `/api/receipt` becomes OCR → LLM extract → store → embed → index; `GET /api/search` embeds the query and returns top-k records.

**Tech Stack:** rusto/RTen OCR (existing), mistralrs (Rust crate, library mode, Metal feature on macOS), hnsw_rs + anndists, tokio, serde. No C dependencies, no external services.

**Spec:** `docs/superpowers/specs/2026-11-01-receipt-llm-embedding-search-design.md`

## Global Constraints

Pure Rust only — no C-linked dependencies: mistralrs + hnsw_rs + anndists; **no** rusqlite/sqlite-vec; record store = JSON-lines file `data/receipts.jsonl`.
Everything runs in one binary; mistral.rs used in **library mode** only (no subprocess/server/port).
camelCase JSON field names end-to-end; empty/missing → JSON `null`.
mod counts: extraction module `src/enhance.rs`, LLM engine `src/llm.rs`, embeddings `src/embed.rs`, vector store `src/vector.rs`, record store `src/store.rs`.
macOS build/test with `cargo build --features metal` / `cargo test --features metal` (feature alias defined in Task 2).
First model builds require network + disk: Qwen2.5-3B-Instruct (~2 GB HF cache) at first LLM build, embeddinggemma-300m (~0.6 GB) at first embed build. This is a documented one-time cost, not an error.
Unit tests must pass without models (all model-dependent tests are `#[ignore]`).

---

### Task 1: Extraction data model + LLM-output parsing (`src/enhance.rs`)

**Files:**
- Create: `src/enhance.rs`
- Modify: `src/main.rs` (add `mod enhance;`)

**Interfaces:**
- Consumes: nothing
- Produces:
  - `pub struct ReceiptFields { pub merchant: Option<String>, pub address: Option<String>, pub date: Option<String>, pub currency: Option<String>, pub total: Option<f64>, pub tax: Option<f64>, pub payment_method: Option<String>, pub items: Vec<ReceiptItem> }` (serde camelCase)
  - `pub struct ReceiptItem { pub name: String, pub qty: f64, pub price: f64 }` (serde camelCase)
  - `pub enum ParseError { Empty, InvalidJson(String) }` (impl Display)
  - `pub fn parse_llm_json(raw: &str) -> Result<ReceiptFields, ParseError>` — strips ``` fences, parses camelCase JSON, tolerates trailing prose.
  - `pub fn summary_text(fields: Option<&ReceiptFields>, raw_text: &str) -> String` — deterministic embedding input per spec ("merchant + items + total + date; raw text fallback").

- [ ] **Step 1: Write the failing test** — append at the end of `src/main.rs`:

```rust
#[cfg(test)]
mod enhance_tests {
    use crate::enhance::*;

    #[test]
    fn parses_plain_camel_case_json() {
        let fields = parse_llm_json(
            r#"{"merchant":"AH","total":5.25,"items":[{"name":"Paracetamol","qty":1,"price":1.02}]}"#,
        );
        let f = fields.unwrap();
        assert_eq!(f.merchant.as_deref(), Some("AH"));
        assert_eq!(f.total, Some(5.25));
        assert_eq!(f.items[0].name, "Paracetamol");
        assert_eq!(f.items[0].qty, 1.0);
        assert_eq!(f.items[0].price, 1.02);
        assert_eq!(f.currency, None); // unknown stays null
    }

    #[test]
    fn parses_fenced_json_with_trailing_prose() {
        let raw = "Sure! Here is the receipt:\n```json\n\
            {\"merchant\":\"IKEA\",\"date\":\"2018-03-26T15:33:00\",\
            \"items\":[]}\n```\nLet me know if you need more.";
        let f = parse_llm_json(raw).unwrap();
        assert_eq!(f.merchant.as_deref(), Some("IKEA"));
        assert!(f.total.is_none());
        assert!(f.items.is_empty());
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(parse_llm_json("no json here"), Err(ParseError::Empty)));
        assert!(matches!(parse_llm_json("{oops"), Err(ParseError::InvalidJson(_))));
    }

    #[test]
    fn summary_prefers_fields_falls_back_to_raw() {
        let f = parse_llm_json(r#"{"merchant":"AH","total":5.25,"items":[]}"#).unwrap();
        assert_eq!(summary_text(Some(&f), "ignored raw"), "AH | total 5.25");
        assert_eq!(summary_text(None, "raw"), "raw");
    }
}
```

- [ ] **Step 2: Run to verify failure** — `cargo test enhance_tests --features metal`
  Expected: compile error (`enhance` module not found).

- [ ] **Step 3: Implement `src/enhance.rs`**

```rust
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReceiptFields {
    pub merchant: Option<String>,
    pub address: Option<String>,
    pub date: Option<String>,
    pub currency: Option<String>,
    pub total: Option<f64>,
    pub tax: Option<f64>,
    pub payment_method: Option<String>,
    pub items: Vec<ReceiptItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReceiptItem {
    pub name: String,
    pub qty: f64,
    pub price: f64,
}

#[derive(Debug)]
pub enum ParseError {
    Empty,
    InvalidJson(String),
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::Empty => write!(f, "no JSON found"),
            ParseError::InvalidJson(e) => write!(f, "invalid JSON: {e}"),
        }
    }
}

/// Extract the first balanced {...} JSON object from LLM output,
/// tolerating model prefixes, code fences, and trailing prose.
fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let bytes = raw.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        match b {
            b'"' if !escaped => in_string = !in_string,
            b'\\' if in_string => escaped = !escaped,
            b'{' if !in_string => depth += 1,
            b'}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    return Some(&raw[start..=i]);
                }
            }
            _ => {}
        }
        if b != b'\\' {
            escaped = false;
        }
    }
    None
}

pub fn parse_llm_json(raw: &str) -> Result<ReceiptFields, ParseError> {
    let object = extract_json_object(raw).ok_or(ParseError::Empty)?;
    serde_json::from_str(object).map_err(|e| ParseError::InvalidJson(e.to_string()))
}

/// Deterministic embedding input: structured fields when available,
/// otherwise the raw OCR text (spec: "rawText fallback").
pub fn summary_text(fields: Option<&ReceiptFields>, raw_text: &str) -> String {
    let Some(f) = fields else { return raw_text.to_string() };
    let mut parts = Vec::new();
    if let Some(m) = &f.merchant { parts.push(m.clone()); }
    if let Some(t) = f.total { parts.push(format!("total {t}")); }
    for i in &f.items { parts.push(i.name.clone()); }
    if let Some(d) = &f.date { parts.push(d.clone()); }
    if parts.is_empty() { return raw_text.to_string(); }
    parts.join(" | ")
}
```

Also add `serde_json = "1"` to `[dependencies]` in `Cargo.toml` (serde already present; serde_json is not — add), and `mod enhance;` at the top of `src/main.rs`.

- [ ] **Step 4: Run to verify pass** — `cargo test enhance_tests --features metal`
  Expected: 4 pass.

- [ ] **Step 5: Commit**

```bash
git add src/enhance.rs src/main.rs Cargo.toml Cargo.lock
git commit -m "feat: receipt field model + fenced-JSON parsing for LLM output"
```

---

### Task 2: LLM extraction engine (`src/llm.rs`)

**Files:**
- Create: `src/llm.rs`
- Modify: `src/main.rs` (`mod llm;`), `Cargo.toml` (mistralrs + feature alias)

**Interfaces:**
- Consumes: `enhance::{parse_llm_json, ReceiptFields, ParseError}`
- Produces:
  - `pub struct LlmEngine { model: mistralrs::Model }` — `#[derive(Clone)]` (mistralrs Model is an Arc'd engine)
  - `impl LlmEngine { pub async fn new() -> anyhow::Result<Self>; pub async fn extract(&self, ocr_text: &str, strict_retry: bool) -> Result<crate::enhance::ReceiptFields, anyhow::Error> }`
  - `strict_retry=true` appends the stricter "JSON only" reminder (spec: one retry).

- [ ] **Step 1: Add dependency** — in `Cargo.toml`:

```toml
mistralrs = "0.9"
hnsw_rs = "0.3"
anndists = "0.1"

[features]
default = []
metal = ["mistralrs/metal"]
```

(`cargo add mistralrs hnsw_rs anndists` — accept the latest versions cargo resolves; all three exist on crates.io. Add the `[features]` block above manually, then `mod llm;` at the top of `src/main.rs`.)

- [ ] **Step 2: Write the failing test** — in `src/main.rs`:

```rust
#[cfg(test)]
mod llm_tests {
    use crate::llm::*;

    #[test]
    fn prompt_contract() {
        assert!(extraction_system_prompt().contains("\"items\""));
        assert!(extraction_system_prompt().contains("JSON"));
        let strict = extraction_system_prompt();
        assert!(strict.contains("no markdown"));
    }
}
```

- [ ] **Step 3: Run** — `cargo test llm_tests --features metal` → compile error (impl missing).

- [ ] **Step 4: Implement `src/llm.rs`**

```rust
use anyhow::Result;
use mistralrs::{
    IsqBits, MistralRs, ModelBuilder, RequestBuilder, TextMessageRole, TextMessages,
};
use std::sync::Arc;

use crate::enhance::{parse_llm_json, ReceiptFields};

pub const EXTRACTION_SYSTEM_PROMPT: &str = r#"You are a receipt data extraction engine.
You receive OCR text captured from a photographed store receipt.
Lines that look like advertisements, posters, or store hours are noise: ignore them.
Expand shorthand product names into their full names (e.g. "PARACETAM" -> "AH Paracetamol").
Fix OCR artifacts in amounts (e.g. "5.25" written with a dot may be a European decimal comma: use the comma convention if most amounts use commas).
Return ONLY a JSON object, no markdown, no commentary, exactly matching this schema:
{"merchant": string|null, "address": string|null, "date": string|null (ISO 8601), "currency": string|null (ISO 4217), "total": number|null, "tax": number|null, "payment_method": string|null, "items": [{"name": string, "qty": number, "price": number}]}
Use null for any field you cannot read. Return valid JSON with no trailing text."#;

pub fn extraction_system_prompt() -> &'static str { EXTRACTION_SYSTEM_PROMPT }

#[derive(Clone)]
pub struct LlmEngine {
    model: Arc<MistralRs>,
}

impl LlmEngine {
    /// Downloads Qwen2.5-3B-Instruct (HF cache) on first run and applies
    /// 4-bit ISQ quantization in-process. No HTTP server is started.
    pub async fn new() -> Result<Self> {
        let model = ModelBuilder::new("Qwen/Qwen2.5-3B-Instruct")
            .with_auto_isq(IsqBits::Four)
            .with_logging()
            .build()
            .await?;
        Ok(Self { model })
    }

    pub async fn extract(&self, ocr_text: &str, strict_retry: bool) -> Result<ReceiptFields> {
        let mut messages = TextMessages::new()
            .add_message(TextMessageRole::System, EXTRACTION_SYSTEM_PROMPT)
            .add_message(TextMessageRole::User, ocr_text);
        if strict_retry {
            messages = TextMessages::new()
                .add_message(TextMessageRole::System, EXTRACTION_SYSTEM_PROMPT)
                .add_message(
                    TextMessageRole::User,
                    format!("{ocr_text}\n\nReply with ONLY the JSON object and nothing else."),
                );
        }
        let response = self
            .model
            .send_chat_request(RequestBuilder::from(messages).build())
            .await?;
        let content = response
            .choices[0]
            .message
            .content
            .as_deref()
            .unwrap_or("");
        Ok(parse_llm_json(content)?)
    }
}
```

(Signature note: if `RequestBuilder::from(...).build()` or `send_chat_request` differs by version, align with mistral.rs docs example `model.send_chat_request(messages)` — the library-mode quickstart passes `TextMessages` directly for plain chat; use whichever compiles, but keep the `strict_retry` parameter shape.)

- [ ] **Step 5: Compile + tests** — `cargo build --features metal` (first build downloads Qwen via HF at runtime, not compile; compile itself needs `HF network` only on first `.build()` call). Run `cargo test enhance_tests llm_tests --features metal`
  Expected: prompt_contract passes.

- [ ] **Step 6: Integration smoke test (ignored by default, requires network first time)** — in `src/main.rs`:

```rust
#[cfg(test)]
mod llm_integration {
    use crate::llm::*;

    #[tokio::test]
    #[ignore = "downloads ~2 GB model on first run; run manually"]
    async fn extracts_ah_receipt() {
        let engine = LlmEngine::new().await.unwrap();
        let text = "Albert Heijn XL\nTRIADE 14 Assen\n1 AH PARACETAM 1,74 1,02\n1 SEVEN UP 2,49\nSUBTOTAAL 5,25\nTE BETALEN 5,25\nPINNEN 5,25\nMAESTRO";
        let f = engine.extract(text, false).await.unwrap();
        assert_eq!(f.merchant.as_deref(), Some("AH"));
        assert!(f.total.is_some());
    }
}
```

Run manually: `cargo test llm_integration --features metal -- --ignored --nocapture`. Expected: merchant "AH", total ≈ 5.25.

- [ ] **Step 7: Commit**

```bash
git add src/llm.rs src/main.rs Cargo.toml Cargo.lock
git commit -m "feat: mistralrs library-mode LLM extraction engine"
```

---

### Task 3: Vector store (`src/vector.rs`)

**Files:**
- Create: `src/vector.rs`
- Modify: `src/main.rs` (`mod vector;`)

**Interfaces:**
- Consumes: nothing (works on raw f32 vectors)
- Produces:
  - `pub struct VectorStore { inner: std::sync::RwLock<hnsw_rs::prelude::Hnsw<'static, f32, anndists::dist::distances::DistCosine>>, dir: PathBuf, name: String, pub dim: usize }` — `dim` is set from the first inserted vector; `search` asserts equality.
  - `pub fn normalized(vector: &[f32]) -> Vec<f32>` — L2-normalize (cosine achieved per spec).
  - `pub fn cosine_score(distance: f32) -> f32` — anndists `DistCosine` yields `1 - cos`; score = `1 - distance`.
  - `impl VectorStore { pub fn empty(dim_hint: usize, dir: &Path) -> Self; pub fn load(dir: &Path) -> Self /* warn + fresh on failure */; pub fn insert(&self, id: u64, vector: &[f32]) -> Vec<f32> /* returns stored normalized vector */; pub fn search(&self, query: &[f32], k: usize) -> Vec<(u64, f32) /* (id, cosine similarity) */>; }`

hnsw_rs reality check (docs verified): `Hnsw::new(max_nb_connection, max_elements, max_layer, ef_construction, dist)` with runtime params; `insert((&[f32], id_usize))`; `search(&[f32], knbn, ef) -> Vec<Neighbour>`; dump `hnsw.dump_hierarchy(dir, file, compress)`; reload via prelude generated loader `load_hnswdump_f32_DistCosine(&mut reader, dir)`. If the loader's exact name/signature differs on the version cargo resolves, adjust only inside `VectorStore::load` (single-file impact, rest of API is stable).

Types: model `SearchHit { pub id: u64, pub score: f32 }`.

- [ ] **Step 1: Write the failing test** — in `src/main.rs`:

```rust
#[cfg(test)]
mod vector_tests {
    use crate::vector::*;

    #[test]
    fn normalizes_to_unit_length() {
        let v = normalized(&[3.0, 4.0]);
        assert!((v[0] * v[0] + v[1] * v[1]).sqrt() - 1.0 < 1e-5);
    }

    #[test]
    fn inserts_and_finds_closest() {
        let store = VectorStore::empty(std::path::Path::new("/tmp"));
        let a = normalized(&[1.0, 0.0, 0.0]);
        let b = normalized(&[0.0, 1.0, 0.0]);
        store.insert(1, &a);
        store.insert(2, &b);
        let query = normalized(&[0.99, 0.01, 0.0]);
        let hits = store.search(&query, 2);
        assert_eq!(hits[0].id, 1);
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let store = VectorStore::empty(std::path::Path::new("/tmp"));
        store.insert(1, &normalized(&[1.0, 0.0, 0.0]));
        let bad = normalized(&[1.0, 0.0]);
        // chosen behavior: wrong dimension → empty hits, no panic
        assert!(store.search(&bad, 1).is_empty());
    }
}
```

Note: `VectorStore::search` on dimension mismatch returns an empty vec WITHOUT panicking (impl in the code below matches this contract).

- [ ] **Step 2: Implement `src/vector.rs`**

```rust
use anyhow::anyhow;
use hnsw_rs::prelude::*;
use anndists::dist::distances::DistCosine;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

const MAX_CONNECTIONS: usize = 24;
const MAX_ELEMENTS: usize = 100_000;
const MAX_LAYER: usize = 12;
const EF_CONSTRUCTION: usize = 240;

pub struct SearchHit { pub id: u64, pub score: f32 }

pub fn normalized(vector: &[f32]) -> Vec<f32> {
    let norm: f32 = vector.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    vector.iter().map(|v| v / norm).collect()
}

pub fn cosine_score(distance: f32) -> f32 { (1.0 - distance).clamp(0.0, 1.0) }

pub struct VectorStore {
    inner: RwLock<Option<Hnsw<'static, f32, DistCosine>>>,
    dir: PathBuf,
    name: String,
    dim: std::sync::atomic::AtomicUsize,
}

impl VectorStore {
    /// Fresh empty index; `dim` is learned from the first insert.
    pub fn empty(dir: &Path) -> Self {
        Self {
            inner: RwLock::new(Some(Hnsw::<f32, DistCosine>::new(
                MAX_CONNECTIONS, MAX_ELEMENTS, MAX_LAYER, EF_CONSTRUCTION, DistCosine,
            ))),
            dir: dir.to_path_buf(),
            name: "receipts.hnsw.bin".into(),
            dim: 0.into(),
        }
    }

    /// Load from disk; any failure logs a warning and starts fresh (spec).
    pub fn load(dir: &Path) -> Self {
        let file = std::fs::File::open(dir.join("receipts.hnsw.bin"));
        match file {
            Ok(mut f) => match load_hnswdump_f32_DistCosine(&mut f, dir) {
                Ok(hnsw) => {
                    // Restore dim hint from the meta file Task 5 writes
                    // (frozen model metadata); 0 = learn on next insert.
                    let dim = std::fs::read_to_string(dir.join("vectors.meta.json"))
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|v| v["dimension"].as_u64().map(|d| d as usize))
                        .unwrap_or(0);
                    Self {
                        inner: RwLock::new(Some(hnsw)),
                        dir: dir.to_path_buf(),
                        name: "receipts.hnsw.bin".into(),
                        dim: dim.into(),
                    }
                }
                Err(e) => {
                    tracing::warn!("vector index reload failed ({e}); starting fresh");
                    Self::empty(dir)
                }
            },
            Err(_) => Self::empty(dir),
        }
    }

    pub fn insert(&self, id: u64, vector: &[f32]) -> anyhow::Result<()> {
        let normalized = normalized(vector);
        let dim = self.dim.load(std::sync::atomic::Ordering::Relaxed);
        if dim == 0 {
            self.dim.store(normalized.len(), std::sync::atomic::Ordering::Relaxed);
        } else if normalized.len() != dim {
            return Err(anyhow!("vector dim {} != index dim {}", normalized.len(), dim));
        }
        let guard = self.inner.read().unwrap();
        // Hnsw is internally thread-safe; insert through the read guard.
        guard.as_ref().unwrap().insert((&normalized, id as usize));
        drop(guard);
        let guard = self.inner.read().unwrap();
        guard
            .as_ref()
            .unwrap()
            .dump_hierarchy(&self.dir, &self.name, true)
            .map_err(|e| anyhow!("hnsw dump failed: {e}"))?;
        Ok(())
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<SearchHit> {
        let dim = self.dim.load(std::sync::atomic::Ordering::Relaxed);
        if dim == 0 || query.len() != dim { return vec![]; }
        let normalized = normalized(query);
        let guard = self.inner.read().unwrap();
        let Some(hnsw) = guard.as_ref() else { return vec![] };
        let ef = (k * 8).max(64);
        hnsw.search(&normalized, k, ef)
            .into_iter()
            .map(|n| SearchHit { id: n.origin_id as u64, score: cosine_score(n.distance) })
            .collect()
    }

    pub fn dimension(&self) -> usize { self.dim.load(std::sync::atomic::Ordering::Relaxed) }
}
```

(Persistence API note stands: if `dump_hierarchy`/`load_hnswdump_f32_DistCosine` signatures differ on the resolved version, fix only inside this file. `Hnsw$insert`/`search`/`new` shapes above are docs-verified for 0.3.x.)

- [ ] **Step 3: Run** — `cargo test vector_tests --features metal`. Expected 3 pass.

- [ ] **Step 4: Commit**

```bash
git add src/vector.rs src/main.rs Cargo.lock
git commit -m "feat: pure-Rust HNSW vector store with dump/load persistence"
```

---

### Task 4: Record store (`src/store.rs`)

**Files:**
- Create: `src/store.rs`
- Modify: `src/main.rs` (`mod store;`)

**Interfaces:**
- Consumes: `enhance::ReceiptFields`
- Produces:
  - `pub struct ReceiptRecord { pub id: u64, pub fields: Option<crate::enhance::ReceiptFields>, pub raw_text: String }` (serde camelCase: `id`, `fields`, `rawText`)
  - `pub struct RecordStore { path: PathBuf, next_id: u64 }` — `Clone`
  - `impl RecordStore { pub fn open(path: &Path) -> anyhow::Result<Self>; pub async fn insert(&self, fields: Option<ReceiptFields>, raw_text: String) -> anyhow::Result<ReceiptRecord>; pub fn load_all(&self) -> Vec<ReceiptRecord>; }`
    - `next_id` starts at max(existing)+1 so restarts continue the sequence.

- [ ] **Step 1: Write failing test** — `src/main.rs`:

```rust
#[cfg(test)]
mod store_tests {
    use crate::store::*;

    #[tokio::test]
    async fn append_and_reload() {
        // unique temp path per test process
        let dir = std::env::temp_dir().join(format!("receipt-store-test-{}", std::process::id() as u64 % 100000));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = RecordStore::open(&dir.join("receipts.jsonl")).unwrap();
        let r1 = store.insert(None, "raw one".into()).await.unwrap();
        let r2 = store.insert(None, "raw two".into()).await.unwrap();
        assert_eq!(r1.id, 1); assert_eq!(r2.id, 2);
        let store2 = RecordStore::open(&dir.join("receipts.jsonl")).unwrap();
        let all = store2.load_all();
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].raw_text, "raw two");
    }
}
```

- [ ] **Step 2: Implement `src/store.rs`**

```rust
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReceiptRecord {
    pub id: u64,
    pub fields: Option<crate::enhance::ReceiptFields>,
    #[serde(rename = "rawText")]
    pub raw_text: String,
}

pub struct RecordStore {
    path: PathBuf,
    next_id: Mutex<u64>,
}

impl Clone for RecordStore {
    fn clone(&self) -> Self { Self { path: self.path.clone(), next_id: Mutex::new(self.next_id.lock().unwrap().clone()) } }
}

impl RecordStore {
    pub fn open(path: &Path) -> Result<Self> {
        let mut next = 1u64;
        if path.exists() {
            for line in std::fs::read_to_string(path)?.lines() {
                if line.trim().is_empty() { continue; }
                if let Ok(r) = serde_json::from_str::<ReceiptRecord>(line) { next = next.max(r.id + 1); }
            }
        }
        if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
        Ok(Self { path: path.to_path_buf(), next_id: Mutex::new(next) })
    }

    pub async fn insert(&self, fields: Option<crate::enhance::ReceiptFields>, raw_text: String) -> Result<ReceiptRecord> {
        let id = { let mut n = self.next_id.lock().unwrap(); let id = *n; *n += 1; id };
        let record = ReceiptRecord { id, fields, raw_text };
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&record)?)?;
        Ok(record)
    }

    pub fn load_all(&self) -> Vec<ReceiptRecord> {
        let mut out = Vec::new();
        if let Ok(text) = std::fs::read_to_string(&self.path) {
            for line in text.lines() {
                if let Ok(r) = serde_json::from_str::<ReceiptRecord>(line) { out.push(r); }
            }
        }
        out
    }
}
```

- [ ] **Step 3: Run** — `cargo test store_tests --features metal`. Expected 1 pass.
- [ ] **Step 4: Commit**

```bash
git add src/store.rs src/main.rs
git commit -m "feat: JSONL receipt record store"
```

---

### Task 5: Embedding engine (`src/embed.rs`)

**Files:**
- Create: `src/embed.rs`
- Modify: `src/main.rs` (`mod embed;`)

**Interfaces:**
- Consumes: `enhance::summary_text`
- Produces: `pub struct Embedder { model: mistralrs::EmbeddingModel }` — Clone — with `pub async fn new() -> anyhow::Result<Self>` (`google/embeddinggemma-300m`, docs-verified API) and `pub async fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>>`.

Model note (spec deviation, documented): spec mentioned MiniLM-L6-v2 as example; the verified mistral.rs Rust embedding API loads `google/embeddinggemma-300m` (768-dim, MiniLM-class size). Using it means ONE framework (mistralrs) for chat + embeddings, satisfying the spec's primary path ("mistral.rs embedding support if it covers MiniLM-class"). Per spec controversial-freeze rule: record dimension and model name **in every record** from day one (add `embeddingModel`/`dimension` fields to `data/vectors.meta.json` written by embed/index step) so a future swap is detectable, not silent.

- [ ] **Step 1: Implement `src/embed.rs`**

```rust
use anyhow::Result;
use mistralrs::{EmbeddingModelBuilder, EmbeddingRequest};

/// Search-prompt prefix: EmbeddingGemma tasks are named families; using the
/// SAME prefix on documents and queries makes embeddings comparable.
const PROMPT_PREFIX: &str = "task: search result | query: ";

#[derive(Clone)]
pub struct Embedder {
    model: mistralrs::EmbeddingModel,
}

impl Embedder {
    pub async fn new() -> Result<Self> {
        let model = EmbeddingModelBuilder::new("google/embeddinggemma-300m")
            .with_logging()
            .build()
            .await?;
        Ok(Self { model })
    }

    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let prompts = self.model.generate_embeddings(
            EmbeddingRequest::builder().add_prompt(format!("{PROMPT_PREFIX}{text}")),
        ).await?;
        Ok(prompts.into_iter().next().ok_or_else(|| anyhow::anyhow!("no embedding returned"))?)
    }
}
```

(If `generate_embeddings` returns `Vec<Vec<f32>>` vs responses differ, adapt inside `embed` only.)

- [ ] **Step 2: Integration smoke test (ignored)** — in `src/main.rs`:

```rust
#[cfg(test)]
mod embed_integration {
    use crate::embed::*;

    #[tokio::test]
    #[ignore = "downloads ~0.6 GB model on first run; run manually"]
    async fn embeds_text() {
        let e = Embedder::new().await.unwrap();
        let v = e.embed("IKEA furniture").await.unwrap();
        assert_eq!(v.len(), 768);
        assert!(v.iter().any(|x| x.abs() > 1e-6));
    }
}
```

Run manually: `cargo test embed_integration --features metal -- --ignored`. Expected 1 pass.

- [ ] **Step 3: Housekeeping — frozen-model metadata (spec)**

```rust
// in src/embed.rs, alongside Embedder:
pub async fn record_meta(dir: &std::path::Path, dim: usize) -> anyhow::Result<()> {
    let meta = serde_json::json!({
        "embeddingModel": "google/embeddinggemma-300m",
        "dimension": dim
    });
    let path = dir.join("vectors.meta.json");
    if path.exists() { return Ok(()); } // frozen once written
    std::fs::write(path, serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}
```

Call it from the Task 6 handler right after the first successful embed (pass `data_dir`). `vectors.meta.json` is written **once** and matches `VectorStore::load`, which reads `meta.json`'s `dimension` to restore the dim hint (see Task 3).

- [ ] **Step 4: Commit**

```bash
git add src/embed.rs src/main.rs
git commit -m "feat: mistralrs embedding engine for receipts"
```

---

### Task 6: Pipeline wiring (`src/main.rs`)

**Files:**
- Modify: `src/main.rs` (state struct, startup init, `/api/receipt` body, new `/api/search` handler)

**Interfaces:**
- Consumes: `LlmEngine`, `Embedder`, `VectorStore`, `RecordStore`, `ReceiptFields`, `summary_text` — all from Tasks 1–5.
- Produces:
  - `#[derive(Clone)] struct App { ocr: OcrEngine, llm: LlmEngine, embedder: Embedder, vectors: std::sync::Arc<VectorStore>, records: RecordStore, scans: Arc<tokio::sync::Semaphore> }` (permit budget = 2, per spec)
  - `async fn accept_form(State(app): State<App>, ...)` — response body: `{ "text": String, "receipt": { "id": u64, "fields": ReceiptFields|null, "rawText": String } }` via existing `ReceiptText` extended.
  - `async fn search(Query<SearchParams>) -> Json<SearchResponse>` where `SearchParams { q: String, limit: Option<usize }` and response `results: [ { id, score, fields, rawText } ]`.

- [ ] **Step 1: Extend state struct and startup** — replace `OcrEngine` state with combined `App`:

```rust
#[derive(Clone)]
struct App {
    ocr: OcrEngine,
    llm: LlmEngine,
    embedder: Embedder,
    vectors: Arc<VectorStore>,
    records: RecordStore,
    scans: Arc<tokio::sync::Semaphore>,
}

// in main():
let data_dir = std::path::Path::new("data");
std::fs::create_dir_all(data_dir).ok();
// ocr: existing RustO init (unchanged)
let llm = LlmEngine::new().await.expect("failed to load LLM (Qwen2.5-3B-Instruct)");
let embedder = Embedder::new().await.expect("failed to load embedding model");
let vectors = Arc::new(VectorStore::load(data_dir));
let records = RecordStore::open(&data_dir.join("receipts.jsonl")).expect("open receipts store");
// ... Router::new().nest("/api", api_routes).fallback_service(...).with_state(App { ocr, llm, embedder, vectors, records, scans })
```

- [ ] **Step 2: Rewrite `accept_form` chain** — extend the response types first:

```rust
#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReceiptEnvelope {
    pub id: u64,
    pub fields: Option<crate::enhance::ReceiptFields>,
    #[serde(rename = "rawText")]
    pub raw_text: String,
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReceiptText {
    pub text: String,
    pub receipt: ReceiptEnvelope,
}
```

Then, after the existing OCR `spawn_blocking` chain has produced `ocr_text: String`:

```rust
let _permit = app.scans.acquire().await.unwrap();

// LLM extract + one strict retry on parse failure (spec)
let fields = match app.llm.extract(&ocr_text, false).await {
    Ok(f) => Some(f),
    Err(e) => {
        tracing::warn!("llm extraction failed ({e:#}); strict retry");
        app.llm.extract(&ocr_text, true).await
            .map_err(|e2| {
                tracing::warn!("strict retry failed ({e2:#}); adding raw-only record");
                StatusCode::UNPROCESSABLE_ENTITY
            })
            .ok()
    }
};

// persist record (always persists, even without readable fields)
let record = app.records.insert(fields.clone(), ocr_text.clone()).await
    .map_err(|e| {
        tracing::error!("record insert failed: {e:#}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

// embed + index; failing here keeps the record, just without a vector (spec)
let summary = crate::enhance::summary_text(fields.as_ref(), &record.raw_text);
if let Ok(embedding) = app.embedder.embed(&summary).await {
    let _ = crate::embed::record_meta(std::path::Path::new("data"), embedding.len()).await;
    if let Err(e) = app.vectors.insert(record.id, &embedding) {
        tracing::warn!("vector insert failed ({e:#}); receipt stored without vector");
    }
} else {
    tracing::warn!("embedding failed; receipt stored without vector");
}

Ok(Json(ReceiptText {
    text: ocr_text,
    receipt: ReceiptEnvelope {
        id: record.id,
        fields,
        raw_text: record.raw_text,
    },
}))
```

Add to the imports at the top of `src/main.rs`: `use std::collections::HashMap; use axum::extract::Query;`.

Response JSON becomes: `{ "text": String, "receipt": { "id": u64, "fields": ReceiptFields|null, "rawText": String } }`.

- [ ] **Step 3: Add `GET /api/search` handler**

```rust
#[derive(serde::Deserialize)]
struct SearchParams { q: String, limit: Option<usize> }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct SearchHitJson { id: u64, score: f32, fields: Option<crate::enhance::ReceiptFields>, raw_text: String }

async fn search(State(app): State<App>, Query(params): Query<SearchParams>) -> Result<Json<serde_json::Value>, StatusCode> {
    let embedding = app.embedder.embed(&params.q).await
        .map_err(|e| { tracing::error!("query embedding failed: {e:#}"); StatusCode::INTERNAL_SERVER_ERROR })?;
    let hits = app.vectors.search(&embedding, params.limit.unwrap_or(5).clamp(1, 50));
    let mut by_id: HashMap<u64, crate::store::ReceiptRecord> = HashMap::new();
    for r in app.records.load_all() { by_id.insert(r.id, r); }
    let results: Vec<SearchHitJson> = hits.into_iter().filter_map(|hit| {
        by_id.remove(&hit.id).map(|r| SearchHitJson { id: hit.id, score: hit.score, fields: r.fields, raw_text: r.raw_text })
    }).collect();
    Ok(Json(serde_json::json!({ "results": results })))
}
```

Route it: `.route("/search", get(search))` in the api_routes builder.

- [ ] **Step 4: Delete the experimental AH test module** (`mod ah_experiments` — hardcoded personal path; its conclusions are recorded in `docs/superpowers/specs/...-design.md`).

- [ ] **Step 5: Full check** — `cargo build --features metal && cargo test --features metal` — Expected: clean compile (tests pass; model-dependent tests are `#[ignore]`).
- [ ] **Step 6: Commit**

```bash
git add src/main.rs
git commit -m "feat: wire receipt pipeline: OCR -> LLM -> store -> embed -> index + /api/search"
```

---

### Task 7: Frontend structured display

**Files:**
- Modify: `frontend/src/routes/+page.svelte`, `frontend/src/lib/components/ReceiptDetails.svelte`

**Interfaces:**
- Consumes: POST response `{ text, receipt: { id, fields, rawText } }`; type from Task 1 schema (camelCase).
- Produces: `let receiptFields = $state<ReceiptFields | null>` on page; `ReceiptDetails` gains prop `fields`.

- [ ] **Step 1: Type `ReceiptFields` in `+page.svelte`** (local interface, mirroring Task 1 exactly):

```svelte
<script lang="ts">
	import ReceiptDetails from '#lib/components/ReceiptDetails.svelte';

	interface ReceiptItem { name: string; qty: number; price: number }
	interface ReceiptFields {
		merchant: string | null;
		address: string | null;
		date: string | null;
		currency: string | null;
		total: number | null;
		tax: number | null;
		paymentMethod: string | null;
		items: ReceiptItem[];
	}

	// ...existing runes (fileInput, selectedFile, previewSrc, statusMessage, statusKind, isUploading)
	let receiptText = $state<string | null>(null);
	let receiptFields = $state<ReceiptFields | null>(null);
```

In `handleUpload`, inside the `if (response.ok)` branch:

```ts
const body = await response.json();
receiptText = body.text ?? null;
receiptFields = body.receipt?.fields ?? null;
statusKind = 'success';
statusMessage = 'Receipt scanned — see details below.';
```

- [ ] **Step 2: `ReceiptDetails` props + structured card.** Full new props decl (replace rune block at top; file stays self-contained — no lib import needed, interface declared locally):

```svelte
<script lang="ts">
	interface ReceiptItem { name: string; qty: number; price: number }
	interface ReceiptFields {
		merchant: string | null;
		address: string | null;
		date: string | null;
		currency: string | null;
		total: number | null;
		tax: number | null;
		paymentMethod: string | null;
		items: ReceiptItem[];
	}

	let {
		text = null,
		fields = null,
		loading = false
	}: { text?: string | null; fields?: ReceiptFields | null; loading?: boolean } = $props();
</script>
```

Header `<section>` and the `{#if loading}` / `{:else if !text}` skeleton/empty branches stay as-is. When text exists, render structured card (if fields) **then** the raw `<pre>`:

```svelte
{:else}
	{#if fields}
		<div
			class="grid grid-cols-2 gap-x-6 gap-y-2 rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-4 sm:grid-cols-4"
		>
			{#if fields.merchant}
				<div>
					<p class="text-[11px] font-medium uppercase tracking-wide text-slate-500">Merchant</p>
					<p class="text-sm font-semibold text-slate-900">{fields.merchant}</p>
				</div>
			{/if}
			{#if fields.date}
				<div>
					<p class="text-[11px] font-medium uppercase tracking-wide text-slate-500">Date</p>
					<p class="text-sm text-slate-900">{fields.date}</p>
				</div>
			{/if}
			{#if fields.total != null}
				<div>
					<p class="text-[11px] font-medium uppercase tracking-wide text-slate-500">Total</p>
					<p class="text-sm font-semibold tabular-nums text-slate-900">
						{fields.currency ?? ''} {fields.total.toFixed(2)}
					</p>
				</div>
			{/if}
			{#if fields.paymentMethod}
				<div>
					<p class="text-[11px] font-medium uppercase tracking-wide text-slate-500">Payment</p>
					<p class="text-sm text-slate-900">{fields.paymentMethod}</p>
				</div>
			{/if}
		</div>

		{#if fields.items.length}
			<ul
				class="mt-4 divide-y divide-slate-200/70 rounded-xl border border-slate-100 bg-white px-4"
			>
				{#each fields.items as item (item.name)}
					<li class="flex items-center justify-between py-1.5 text-sm">
						<span class="min-w-0 truncate text-slate-700">{item.name} × {item.qty}</span>
						<span class="shrink-0 tabular-nums text-slate-600">
							{fields.currency ?? ''} {item.price.toFixed(2)}
						</span>
					</li>
				{/each}
			</ul>
		{/if}
	{/if}

	<pre
		class="mt-4 max-h-96 overflow-auto rounded-xl border border-slate-100 bg-slate-50/70 px-4 py-4 font-mono text-[11px] leading-5 text-slate-800 whitespace-pre-wrap break-words"
	>{text}</pre>
{/if}
```

- [ ] **Step 3: Pass props from page:**

```svelte
<ReceiptDetails text={receiptText} fields={receiptFields} loading={isUploading} />
```
- [ ] **Step 4: Verify** — `cd frontend && bun run check && bun run build`. Expected: 0 errors.
- [ ] **Step 5: Commit**

```bash
git add frontend/src/routes/+page.svelte frontend/src/lib/components/ReceiptDetails.svelte
git commit -m "feat(ui): structured receipt fields card above raw OCR text"
```

---

### Task 8: Housekeeping + end-to-end verification

**Files:**
- Modify: `.gitignore`, `Cargo.toml`

- [ ] **Step 1:** Append to `.gitignore`: `data/`, `.DS_Store`.
- [ ] **Step 2:** `cargo build --features metal && bun run build` — Expected: both succeed.
- [ ] **Step 3:** Run server `cargo run --features metal` from repo root; scan Albert Heijn (Desktop) then verify:

```bash
curl -s -X POST http://localhost:3000/api/receipt -F "file=@/Users/mahassan2001/Desktop/Albert_Heijn_01.jpg"
curl -s "http://localhost:3000/api/search?q=paracetamol"
```

Expected: response contains `receipt.fields.merchant` ≈ "Albert Heijn"; search returns this receipt's id with the highest score among stored; `data/receipts.jsonl` has one line; `data/receipts.hnsw.bin` exists.
- [ ] **Step 4:** `cargo test --features metal` (unit tests only). Then `git add .gitignore && git commit -m "chore: ignore data dir + DS_Store"`.
