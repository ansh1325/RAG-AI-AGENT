import hashlib
import io
import math
import os
import re
from typing import Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from llama_index.readers.file import PDFReader as LlamaPDFReader
    from llama_index.core.node_parser import SentenceSplitter
except Exception:
    LlamaPDFReader = None
    SentenceSplitter = None


LOCAL_EMBED_DIM = 384
GEMINI_EMBED_MODELS = ["gemini-embedding-001", "text-embedding-004", "gemini-embedding-2"]
EMBED_DIM = LOCAL_EMBED_DIM
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def get_gemini_api_key(override: Optional[str] = None) -> str:
    """Resolve Gemini API key from override, environment, or Streamlit secrets."""
    if override and override.strip():
        return override.strip()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            sec = st.secrets.get("GEMINI_API_KEY", "")
            if isinstance(sec, str) and sec.strip():
                return sec.strip()
    except Exception:
        pass
    return ""


def compute_doc_id(session_id: str, filename: str, raw_bytes: bytes) -> str:
    """Compute a deterministic document ID scoped strictly to a user session."""
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename or "document")[:40]
    return f"{session_id}:{safe_name}:{digest}"


def _split_text_cleanly(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks preferring sentence and paragraph boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text or "").strip()
    if not cleaned:
        return []

    if SentenceSplitter is not None:
        try:
            splitter = SentenceSplitter(chunk_size=max(200, chunk_size // 3), chunk_overlap=max(40, overlap // 3))
            parts = [p.strip() for p in splitter.split_text(cleaned) if p and p.strip()]
            if parts:
                return parts
        except Exception:
            pass

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush_long_block(block: str) -> None:
        start = 0
        n = len(block)
        step = max(100, chunk_size - overlap)
        while start < n:
            end = min(n, start + chunk_size)
            if end < n:
                boundary = max(block.rfind(". ", start, end), block.rfind("\n", start, end), block.rfind(" ", start, end))
                if boundary > start + chunk_size // 2:
                    end = boundary + 1
            piece = block[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            start = max(start + step, end - overlap)

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
                current = f"{tail}\n\n{para}".strip() if tail else para
                if len(current) > chunk_size:
                    flush_long_block(current)
                    current = ""
            else:
                flush_long_block(para)
                current = ""

    if current:
        chunks.append(current)
    return chunks


def extract_chunks_from_bytes(file_bytes: bytes, filename: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> tuple[list[str], int]:
    """Extract and chunk text from PDF, TXT, MD, CSV, or JSON bytes, returning (chunks, page_count)."""
    if not file_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty (0 bytes).")

    ext = os.path.splitext((filename or "").lower())[1]
    page_texts: list[tuple[int, str]] = []

    if ext == ".pdf":
        if PdfReader is not None:
            reader = PdfReader(io.BytesIO(file_bytes))
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    page_texts.append((idx, txt))
            page_count = len(reader.pages)
        elif LlamaPDFReader is not None:
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            try:
                docs = LlamaPDFReader().load_data(file=tmp_path)
                for idx, doc in enumerate(docs, start=1):
                    txt = (getattr(doc, "text", "") or "").strip()
                    if txt:
                        page_texts.append((idx, txt))
                page_count = max(1, len(docs))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            raise RuntimeError("Neither pypdf nor llama-index PDFReader is available.")

        if not page_texts:
            raise ValueError(
                f"Could not extract any readable text from '{filename}'. "
                "The PDF appears to be scanned/image-only or password-protected."
            )
    else:
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError(f"File '{filename}' contains no readable text.")
        page_texts = [(1, text)]
        page_count = 1

    all_chunks: list[str] = []
    for page_num, txt in page_texts:
        prefix = f"[Page {page_num}] " if ext == ".pdf" else ""
        for ch in _split_text_cleanly(txt, chunk_size=chunk_size, overlap=overlap):
            all_chunks.append(f"{prefix}{ch}".strip())

    if not all_chunks:
        raise ValueError(f"No chunks were produced from '{filename}'.")
    return all_chunks, page_count


def load_and_chunk(path: str) -> list[str]:
    """Load a local document path and return overlapping text chunks."""
    with open(path, "rb") as f:
        raw = f.read()
    chunks, _ = extract_chunks_from_bytes(raw, os.path.basename(path))
    return chunks


def _local_hybrid_embed(texts: list[str], dim: int = LOCAL_EMBED_DIM) -> list[list[float]]:
    """Deterministic zero-quota 384-dim semantic/lexical projection via feature hashing."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        lowered = re.sub(r"\s+", " ", (text or "").lower()).strip()
        words = re.findall(r"[a-z0-9_+#.-]{2,}", lowered)
        # Word unigrams + bigrams
        tokens: list[tuple[str, float]] = [(w, 1.0) for w in words]
        for i in range(len(words) - 1):
            tokens.append((f"{words[i]}_{words[i + 1]}", 1.35))
        # Character 4-grams help capture morphology & typo resilience (e.g., "summarizer")
        compact = f" {lowered[:3000]} "
        for i in range(max(0, len(compact) - 3)):
            tokens.append((f"c:{compact[i:i+4]}", 0.35))

        for tok, weight in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if ((val >> 31) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        vectors.append(vec.tolist())
    return vectors


def embed_texts_with_meta(
    texts: list[str],
    api_key_override: Optional[str] = None,
    prefer_local: bool = False,
) -> tuple[list[list[float]], str, int]:
    """Embed texts with Gemini primary cascade and deterministic zero-quota local fallback."""
    if not texts:
        return [], "none", LOCAL_EMBED_DIM

    gemini_key = "" if prefer_local else get_gemini_api_key(api_key_override)
    if gemini_key and genai is not None:
        client = genai.Client(api_key=gemini_key)
        batch_size = 50
        for model_name in GEMINI_EMBED_MODELS:
            try:
                all_vecs: list[list[float]] = []
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    res = client.models.embed_content(model=model_name, contents=batch)
                    all_vecs.extend([list(item.values) for item in res.embeddings])
                if len(all_vecs) == len(texts) and all_vecs:
                    dim = len(all_vecs[0])
                    return all_vecs, f"gemini:{model_name}", dim
            except Exception:
                continue

    return _local_hybrid_embed(texts, LOCAL_EMBED_DIM), "local-hybrid-384", LOCAL_EMBED_DIM


def embed_texts(texts: list[str], api_key_override: Optional[str] = None) -> list[list[float]]:
    """Backward-compatible wrapper returning embedding vectors."""
    vecs, _, _ = embed_texts_with_meta(texts, api_key_override=api_key_override)
    return vecs


def is_summary_or_overview_query(question: str) -> bool:
    """Detect broad document-overview prompts that need multi-section coverage rather than narrow hits."""
    q = (question or "").lower()
    keywords = (
        "summar",
        "overview",
        "tldr",
        "tl;dr",
        "key point",
        "takeaway",
        "main topic",
        "what is this",
        "what does this",
        "explain this doc",
        "brief me",
    )
    return any(k in q for k in keywords)


def lexical_overlap_score(query: str, text: str) -> float:
    """Compute normalized BM25-inspired keyword overlap score in [0, 1]."""
    q_terms = {t for t in re.findall(r"[a-z0-9]{2,}", (query or "").lower())}
    if not q_terms or not text:
        return 0.0
    t_lower = text.lower()
    t_terms = re.findall(r"[a-z0-9]{2,}", t_lower)
    if not t_terms:
        return 0.0
    t_set = set(t_terms)
    hits = len(q_terms & t_set)
    # Soft stem match for typos/suffixes (e.g. "summarizer" / "summary")
    prefix_hits = sum(1 for qt in q_terms if len(qt) >= 5 and any(tt.startswith(qt[:5]) for tt in t_set))
    combined = min(len(q_terms), hits + 0.5 * max(0, prefix_hits - hits))
    return float(combined) / math.sqrt(max(1.0, len(q_terms)))
