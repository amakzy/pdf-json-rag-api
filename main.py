import io
import json
import math
import os
import re
import sqlite3
import uuid
from collections import Counter
from typing import List, Optional

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

DB_PATH = os.getenv("DB_PATH", "docs.db")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

app = FastAPI(
    title="PDF Structured Extraction & Grounded Q&A API",
    description="Upload business/medical PDFs, extract structured JSON, and ask cited questions.",
    version="1.0.0",
)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT,
                page_count INTEGER,
                extracted_json TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT,
                page INTEGER,
                text TEXT
            )"""
        )


init_db()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    out, start = [], 0
    while start < len(text):
        out.append(text[start : start + size])
        start += size - overlap
    return out


def rule_based_extract(full_text: str, pages: int) -> dict:
    emails = sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", full_text)))
    dates = sorted(
        set(
            re.findall(
                r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
                full_text,
                re.I,
            )
        )
    )
    amounts = re.findall(r"(?:USD|\$|EUR|€|GBP|£|NGN|₦)\s?\d[\d,]*(?:\.\d{2})?", full_text)
    words = full_text.split()
    return {
        "page_count": pages,
        "word_count": len(words),
        "emails": emails[:10],
        "dates": dates[:10],
        "currency_mentions": amounts[:15],
        "preview": " ".join(words[:60]) + ("..." if len(words) > 60 else ""),
    }


async def call_llm(system_prompt: str, user_prompt: str) -> Optional[str]:
    if not LLM_API_KEY:
        return None
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            r = await client.post(f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def score_chunks(question: str, rows: List[tuple], top_k: int) -> List[dict]:
    q_tokens = Counter(tokenize(question))
    if not q_tokens:
        return []
    scored = []
    for page, text in rows:
        c_tokens = Counter(tokenize(text))
        dot = sum(q_tokens[t] * c_tokens[t] for t in q_tokens)
        norm = math.sqrt(sum(v * v for v in q_tokens.values())) * math.sqrt(
            sum(v * v for v in c_tokens.values())
        )
        sim = dot / norm if norm else 0.0
        scored.append({"page": page, "score": round(sim, 3), "text": text})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


class AskRequest(BaseModel):
    doc_id: str
    question: str
    top_k: int = 3

def health():
    return {"status": "ok", "llm_enabled": bool(LLM_API_KEY)}

@app.get("/docs-list")
    with sqlite3.connect(DB_PATH) as conn:
    return [{"doc_id": r[0], "filename": r[1], "page_count": r[2]} for r in rows]


@app.post("/upload-pdf")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    raw = await file.read()
    try:
        reader = PdfReader(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not parse PDF file.")

    page_chunks, full_parts = [], []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            full_parts.append(txt)
            for ch in chunk_text(txt):
                page_chunks.append((idx, ch))

    if not full_parts:
        raise HTTPException(400, "No selectable text found (scanned PDFs require OCR).")

    full_text = "\n".join(full_parts)
    extracted = rule_based_extract(full_text, len(reader.pages))

    llm_summary = await call_llm(
        "Extract a strict JSON object with keys: doc_type, summary, key_entities (list), action_items (list). Return JSON only.",
        full_text[:6000],
    )
    if llm_summary:
        cleaned = re.sub(r"^```json\s*|\s*```$", "", llm_summary.strip())
        try:
            extracted["llm_structured"] = json.loads(cleaned)
        except json.JSONDecodeError:
            extracted["llm_structured_raw"] = llm_summary

    doc_id = uuid.uuid4().hex[:10]
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO documents (id, filename, page_count, extracted_json) VALUES (?, ?, ?, ?)",
            (doc_id, file.filename, len(reader.pages), json.dumps(extracted)),
        )
        conn.executemany(
            "INSERT INTO chunks (doc_id, page, text) VALUES (?, ?, ?)",
            [(doc_id, p, t) for p, t in page_chunks],
        )

    return {"doc_id": doc_id, "filename": file.filename, "chunks_indexed": len(page_chunks), "extracted": extracted}


@app.post("/ask")
async def ask(req: AskRequest):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT page, text FROM chunks WHERE doc_id = ?", (req.doc_id,)).fetchall()
    if not rows:
        raise HTTPException(404, "doc_id not found.")

    hits = score_chunks(req.question, rows, max(1, min(req.top_k, 6)))
    context = "\n\n".join(f"[Page {h['page']}]\n{h['text']}" for h in hits)

    llm_answer = await call_llm(
        "Answer ONLY using the provided excerpts. Cite page numbers like [Page X]. If missing, say not found.",
        f"Excerpts:\n{context}\n\nQuestion: {req.question}",
    )
    if llm_answer:
        return {"mode": "llm_rag", "answer": llm_answer, "sources": hits}
    return {
        "mode": "extractive_fallback",
        "answer": "Set LLM_API_KEY (+ optional LLM_BASE_URL/LLM_MODEL) for synthesized answers. Top matching excerpts:",
        "sources": hits,
    }async def upload_pdf(file: UploadFile = File(...)):
        rows = conn.execute("SELECT id, filename, page_count FROM documents").fetchall()
def docs_list():

@app.get("/health")

