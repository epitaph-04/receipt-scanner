# Receipt Enhancement Pipeline: LLM Extraction + Semantic Search

Date: 2026-11-01
Status: Approved (chat), awaiting spec review

## Problem

The current pipeline (`POST /api/receipt`) returns only reconstructed OCR
text. Item names are shorthand OCR fragments ("AH PARACETAM", "PARACETAM"),
timestamps are dotted ("5.25"), and garbage fragments survive
("kKaartxxx01"). Nothing is persisted, so receipts cannot be searched.

## Goal

After OCR, run on-device enhancement (pure Rust, no C libraries — hard
constraint) so that:

1. A small LLM (2–4B class) normalizes shorthand, drops noise, and extracts
   structured fields from the OCR text.
2. Every receipt is embedded and stored so it is semantically searchable
   later (`GET /api/search?q=...`).
3. Everything stays one Axum binary, zero external services.

## Pipeline

```
POST /api/receipt
  ├─ rusto/RTen OCR                 → { text }                (exists)
  ├─ mistral.rs (library mode)     → structured record        (new)
  ├─ embedding model               → vector                   (new)
  ├─ vector store (brute force v1) → persisted                (new)
  └─ response { text, receipt }

GET /api/search?q=...
  └─ embed query → cosine top-k → receipt records              (new)
```

## Component 1 — LLM extraction (mistral.rs, library mode)

- Engine: **mistral.rs** as a library (no HTTP server, no subprocess).
  Instantiated once at startup next to the OCR engine; held in shared app
  state like `OcrEngine`.
- Model: **Qwen2.5-3B-Instruct**, Q4_K GGUF (~2 GB), downloaded at install
  time into `models/llm/` (gitignored). Metal acceleration on macOS.
- Prompt: one system instruction + the OCR text as user message. The LLM
  returns JSON matching this schema (camelCase, shared with the frontend):

```json
{
  "merchant": "string | null",
  "address": "string | null",
  "date": "ISO 8601 string | null",
  "currency": "ISO 4217 | null",
  "total": "number | null",
  "tax": "number | null",
  "paymentMethod": "string | null",
  "items": [{ "name": "string", "qty": "number", "price": "number" }]
}
```

- Parsing rules:
  - Strip code fences if the model wraps output.
  - Validate with serde; on failure **do not fail the request** — persist a
    raw-text-only record (`fields: null`) and retry the LLM once with a
    stricter "JSON only" reminder. A second failure keeps the raw record.
- The raw OCR text is always stored inside the record (`rawText`) so the
  enhancement stage is fully reconstructable and debuggable.

## Component 2 — Embeddings

- Model candidates (in-process, pure Rust): mistral.rs embedding support if
  it robustly covers MiniLM-class models (10-minute spike decides), else
  `candle` + BERT/MiniLM (`all-MiniLM-L6-v2`, 384-dim).
- Embedding input: a deterministic text summary of the structured record —
  merchant + item names + total + date. If fields are null (LLM failure),
  embed the raw OCR text instead.
- **Freeze rule:** the embedding model is frozen once real receipts are
  stored; switching models requires re-embedding all records (vectors from
  different models are not comparable).

## Component 3 — Vector store (brute force v1)

- Store: vectors kept in memory in a plain `Vec<(ReceiptId, Vec<f32>)>`,
  persisted after each write to a local flat file (`data/vectors.bin`; id +
  f32 little-endian). Rebuilt on startup from that file.
- Search: exact cosine similarity, top-k. Simple, exact, dependency-free.
- Record store: JSON-lines file (`data/receipts.jsonl`, one record per
  line) — pure Rust std file I/O, keeps the "no C anywhere" rule intact.
  Loaded on startup into an in-memory map keyed by receipt id.
- **Upgrade path (documented, not built):** when scale demands it, swap the
  cosine scan for `hnsw_rs`. The contract is only (dimension, id) — the
  embedding layer and stored data are untouched by that change.

## API

- `POST /api/receipt` — response gains `receipt` alongside `text`:
  `{ text, receipt: { fields, rawText, id } }`.
- `GET /api/search?q=...&limit=5` — returns top-k records:
  `{ results: [{ id, score, fields, rawText }] }`.

## Concurrency & performance

- LLM and embedding run inside `tokio::task::spawn_blocking` behind a
  `Mutex`, mirroring the OCR engine pattern. Safeguard: a single global
  `Semaphore` caps concurrent scans so GPU/CPU contention stays bounded.
- Startup adds model load time (LLM ~seconds); first request is therefore
  faster.

## Failure & edge cases

- OCR garbage/poster noise is *not* pre-filtered; the LLM prompt explicitly
  ignores lines that look like ads.
- Non-receipt images: LLM returns nulls → raw-only record, still searchable
  by raw text.
- Embedding failure: record saved without vector (excluded from search).
- 250 MB body limit stays as-is.

## What is explicitly out of scope

- hnsw_rs integration (documented above, not built).
- Larger LLMs (7B+) — revisit if 3B extraction quality disappoints.
- Re-ranking, filters (date/merchant range queries) — later.
