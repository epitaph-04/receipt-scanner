# Receipt Scanner

Receipt Scanner is an on-device receipt capture application that turns a photograph into both searchable text and structured purchase data. It combines spatial OCR, a local instruction-tuned language model, and a Svelte interface in a single deployable stack.

## Vision

The goal is a privacy-preserving receipt ledger that can run locally without an account or hosted AI service:

- Capture a receipt from an image.
- Reconstruct its text with OCR.
- Normalize merchant, date, currency, total, tax, payment method, and line items.
- Preserve raw OCR output when enhancement fails.
- Later, store receipts and support semantic questions such as "find the pharmacy purchase from last month."

The first release is intentionally focused on the local scan-to-structure workflow. Receipt persistence and semantic search are described in the design roadmap below, but are not yet implemented in the running application.

## Current State

The implementation currently provides:

- An Axum API and static frontend on one Rust server.
- Receipt image upload through `POST /api/receipt`.
- Rusto/RTen spatial OCR using local PP-OCRv6-style detection, recognition, and dictionary models.
- Local LLM-based extraction using `mistralrs` and structured JSON schema constraints.
- One retry with a stricter prompt when the first extraction fails.
- Graceful fallback to raw OCR text when extraction produces no usable fields.
- A responsive Svelte 5 upload UI with image preview, upload state, extracted field cards, line items, and raw OCR output.

Not implemented yet:

- Receipt storage or an ID for each accepted scan.
- Embedding generation.
- A vector index or `GET /api/search`.
- OCR or extraction quality evaluation datasets.
- Authentication, multi-user storage, or encrypted at-rest storage.

## Architecture

```text
Browser / Svelte 5
        |
        | multipart POST /api/receipt
        v
Axum + Rust
        |
        +--> Rusto/RTen OCR actor
        |      detection + recognition models
        |
        +--> mistralrs local LLM
               4-bit schema-constrained extraction
               first attempt + one strict retry
        |
        v
{ text, fields }
```

`OcrEngine` owns a Rusto inference session in a dedicated blocking worker and communicates over an actor-style mailbox. Because RTen sessions are not `Sync`, the Axum-shared engine is a cloneable mailbox handle rather than a shared inference object. OCR work runs outside Axum's async workers.

`LlmEngine` loads one model at application startup and shares it as an `Arc<Model>`. Its default model is `Qwen/Qwen3-0.6B`, configured to use 4-bit in-process quantization. The request is constrained against the `ReceiptFields` JSON schema, and generation is capped at 4096 tokens.

The frontend uses Svelte 5 runes and Tailwind CSS. In development, Vite proxies `/api` requests to the Rust server. In production, Axum serves the static build directory by default.

## API

### `POST /api/receipt`

Accepts a multipart form with an image field.

```bash
curl -F "file=@./receipt.jpg" http://localhost:3000/api/receipt
```

Response:

```json
{
  "text": "Reconstructed OCR text",
  "fields": {
    "merchant": "Example Store",
    "address": null,
    "date": "2026-12-22",
    "currency": "EUR",
    "total": 42.5,
    "tax": 7.95,
    "paymentMethod": "Maestro",
    "items": [
      {
        "name": "Example Item",
        "qty": 1,
        "price": 42.5
      }
    ]
  }
}
```

`fields` is `null` if LLM extraction fails. In that case, `text` remains available. Uploaded bodies are limited to 250 MB.

## Local Setup

### Requirements

- Rust and Cargo supporting the edition 2024 toolchain.
- Bun or Node.js/npm for the frontend.
- A local OCR model bundle:
  - `models/det.rten`
  - `models/rec.rten`
  - `models/dict.txt`
- Network access or an existing Hugging Face cache for the first extraction-model download.
- Enough CPU, RAM, and disk for the OCR and LLM models.

The `models/` directory is intentionally excluded from Git.

### Run the frontend

```bash
cd frontend
bun install
bun run dev
```

Vite serves the UI and proxies `/api` to `http://localhost:3000`.

### Build the frontend

```bash
cd frontend
bun run build
```

The static bundle is written to `frontend/build`.

### Run the server

For a static bundle produced at `frontend/build`:

```bash
cargo run
```

The server listens on `0.0.0.0:3000`.

To serve a frontend build from another directory:

```bash
FRONTEND_DIR=/absolute/path/to/build cargo run
```

To select a different extraction model:

```bash
EXTRACT_MODEL=organization/model-name cargo run
```

Apple Silicon builds can enable the Metal feature:

```bash
cargo run --features metal
```

### Checks

```bash
cargo test
```

```bash
cd frontend
bun run check
bun run build
```

## Technical Challenges

- **OCR quality:** receipts vary widely in layout, blur, glare, folded surfaces, thermal print fade, and language.
- **Small-model reliability:** a 0.6B model may misread amounts, invent values, repeat items, or emit malformed structures.
- **European and multilingual formats:** decimal commas, thousands separators, VAT labels, and locale-specific dates require careful normalization.
- **Noise:** advertisements and promotional text can mix into OCR output.
- **Startup cost:** both OCR and LLM model loading affect time to first scan.
- **Memory and concurrency:** on-device inference is compute-intensive and must be bounded to avoid CPU/GPU contention.
- **Privacy:** raw images and OCR text must remain local in the intended deployment; persistence needs deletion and retention controls.
- **Model correctness:** extraction remains probabilistic. The schema reduces malformed responses but does not prove that an extracted value is accurate.

## Approved Search Roadmap

The repository includes an approved design for a second pipeline stage:

1. Generate a deterministic search summary from merchant, item names, total, and date.
2. Embed summaries locally with mistralrs.
3. Persist receipt records as JSON Lines under `data/`.
4. Build and persist a pure-Rust HNSW cosine index.
5. Add `/api/search?q=...&limit=5`.
6. Freeze the embedding model and dimension after the first stored receipts.

Planned data and index files include `data/receipts.jsonl`, `data/receipts.hnsw.bin`, and embedding metadata. These components are not present in the current server state.
