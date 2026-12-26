# PDF Structured Extraction & Grounded Q&A API

A lightweight FastAPI microservice that accepts PDFs, extracts structured JSON metadata (emails, dates, currency amounts, preview, plus optional LLM-extracted summary/entities), indexes chunks in SQLite, and answers questions with `[Page X]` citations.

**Demo Video (60s):** [Watch on Loom](https://example.com)

## Features
- **Zero-key local mode:** Runs out of the box using pure-Python extractive extraction and cosine-similarity chunk retrieval (no paid API keys or heavy ML installs required).
- **Drop-in LLM upgrade:** Configure any OpenAI-compatible provider (OpenAI, Groq, OpenRouter, Gemini OpenAI endpoint, or local Ollama) via environment variables for full RAG answers and structured summaries.
- **Auto-generated interactive docs:** Ready to test immediately at `/docs`.

## Endpoints
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status + whether LLM mode is enabled |
| `GET` | `/docs-list` | List indexed PDFs |
| `POST` | `/upload-pdf` | Upload a PDF, extract JSON fields, and index chunks |
| `POST` | `/ask` | Ask a question against a `doc_id` with page citations |

## Quickstart
```bash
git clone https://github.com/amakzy/pdf-json-rag-api.git
cd pdf-json-rag-api
pip install -r requirements.txt
uvicorn main:app --reload
```
Open **http://127.0.0.1:8000/docs** to upload a PDF and test `/ask`.

## Optional LLM Mode
Copy `.env.example` to set your provider (PowerShell/bash env vars):
```bash
export LLM_API_KEY="your_key_here"
export LLM_BASE_URL="https://api.openai.com/v1"   # or Groq / OpenRouter / Gemini OpenAI-compat URL
export LLM_MODEL="gpt-4o-mini"
```

## Example `POST /upload-pdf` Response
```json
{
  "doc_id": "a1b2c3d4e5",
  "filename": "sample_invoice.pdf",
  "chunks_indexed": 4,
  "extracted": {
    "page_count": 2,
    "word_count": 412,
    "emails": ["billing@example.com"],
    "dates": ["2026-12-15"],
    "currency_mentions": ["$250.00"],
    "preview": "Invoice #1042 issued to..."
  }
}
```
```

**C. Add `.gitignore`:**
```text
__pycache__/
*.py[cod]
.venv/
venv/
.env
*.db
```
