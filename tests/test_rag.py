import io
import os
import sys
from unittest.mock import patch

import pytest
from pypdf import PdfWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data_loader import extract_chunks_from_bytes
from llm_router import generate_grounded_answer
from rag_engine import ingest_document_bytes, query_scoped_documents


def _make_blank_pdf_bytes() -> bytes:
    """Create a valid minimal 1-page PDF with no text to simulate a scanned/empty PDF."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_session_and_document_isolation(monkeypatch):
    """Verify two different users/documents sharing a vector store NEVER leak into each other."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    stores = {}
    doc_resume = (
        b"Ansh Tiwari is a Computer Science undergraduate building FastAPI and React applications in Lucknow."
    )
    doc_medical = (
        b"Cardiology Discharge Protocol: Patient must take 10mg Atorvastatin nightly and return in 14 days for lipid panel."
    )

    ingest_document_bytes(
        doc_resume,
        "ansh_resume.txt",
        session_id="session_old_user",
        memory_stores=stores,
        force_memory=True,
    )
    med_meta = ingest_document_bytes(
        doc_medical,
        "discharge_notes.txt",
        session_id="session_judge_b",
        memory_stores=stores,
        force_memory=True,
    )

    res = query_scoped_documents(
        question="Summarize this doc",
        session_id="session_judge_b",
        doc_ids=[med_meta["doc_id"]],
        expected_dim=med_meta["dim"],
        expected_prefer_local_embed=True,
        memory_stores=stores,
        local_chunks_cache=[
            {"doc_id": med_meta["doc_id"], "source": "discharge_notes.txt", "chunk_index": 0, "text": t}
            for t in med_meta["chunk_texts"]
        ],
        force_memory=True,
    )

    assert "Ansh Tiwari" not in res["answer"]
    assert all(s == "discharge_notes.txt" for s in res["sources"])
    assert any("Atorvastatin" in c for c in res["contexts"])


def test_empty_session_never_returns_other_user_data(monkeypatch):
    """Verify a fresh session with 0 documents returns a clean prompt rather than leaking global chunks."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    stores = {}
    ingest_document_bytes(
        b"Secret Resume Text for Ansh Tiwari.",
        "secret.txt",
        session_id="other_user",
        memory_stores=stores,
        force_memory=True,
    )

    res = query_scoped_documents(
        question="Summarize this doc",
        session_id="fresh_judge_session",
        expected_dim=384,
        expected_prefer_local_embed=True,
        memory_stores=stores,
        force_memory=True,
    )

    assert res["contexts"] == []
    assert "No context chunks were found" in res["answer"]
    assert "Ansh Tiwari" not in res["answer"]


def test_multi_provider_llm_failover_and_extractive_fallback(monkeypatch):
    """Verify Groq/Gemini/OpenRouter cascade cleanly on failures and never crash."""
    monkeypatch.setenv("GROQ_API_KEY", "fake_groq")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake_or")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    calls = []

    def fake_post(url, headers=None, json=None, timeout=30):
        calls.append((url, json["model"]))

        class Resp:
            def __init__(self, code, data, text=""):
                self.status_code = code
                self._data = data
                self.text = text

            def json(self):
                return self._data

        if "groq.com" in url:
            return Resp(429, {}, "rate limited")
        return Resp(200, {"choices": [{"message": {"content": "Grounded summary via OpenRouter."}}]})

    with patch("llm_router.requests.post", side_effect=fake_post):
        out = generate_grounded_answer(
            question="Summarize",
            contexts=["Atlas uses Redis Cluster Lua scripts."],
            sources=["atlas.md"],
        )

    assert out.provider == "OpenRouter"
    assert "Grounded summary" in out.text
    assert any("groq.com" in u for u, _ in calls)
    assert any("openrouter.ai" in u for u, _ in calls)


def test_empty_and_scanned_pdf_validation():
    with pytest.raises(ValueError, match="empty"):
        extract_chunks_from_bytes(b"", "empty.pdf")

    blank_pdf = _make_blank_pdf_bytes()
    with pytest.raises(ValueError, match="scanned/image-only"):
        extract_chunks_from_bytes(blank_pdf, "scanned_scan.pdf")
