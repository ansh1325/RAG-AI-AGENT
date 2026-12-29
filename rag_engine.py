import time
import uuid
from typing import Optional

from data_loader import (
    compute_doc_id,
    embed_texts_with_meta,
    extract_chunks_from_bytes,
    is_summary_or_overview_query,
    lexical_overlap_score,
)
from llm_router import generate_grounded_answer, get_secret_or_env
from vector_db import InMemoryVectorStorage, QdrantStorage


def _get_memory_store(memory_stores: Optional[dict[int, InMemoryVectorStorage]], dim: int) -> InMemoryVectorStorage:
    if memory_stores is None:
        return InMemoryVectorStorage(dim=dim)
    if dim not in memory_stores:
        memory_stores[dim] = InMemoryVectorStorage(dim=dim)
    return memory_stores[dim]


def _resolve_store(
    dim: int,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    memory_stores: Optional[dict[int, InMemoryVectorStorage]] = None,
    force_memory: bool = False,
):
    url = (qdrant_url or get_secret_or_env("QDRANT_URL")).strip()
    api_key = (qdrant_api_key or get_secret_or_env("QDRANT_API_KEY")).strip() or None

    if not force_memory and url:
        try:
            return QdrantStorage(url=url, api_key=api_key, dim=dim), "qdrant-cloud" if api_key else "qdrant-local", None
        except Exception as exc:
            return _get_memory_store(memory_stores, dim), "memory-fallback", str(exc)

    return _get_memory_store(memory_stores, dim), "session-memory", None


def ingest_document_bytes(
    file_bytes: bytes,
    filename: str,
    session_id: str,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    memory_stores: Optional[dict[int, InMemoryVectorStorage]] = None,
    key_overrides: Optional[dict[str, str]] = None,
    force_memory: bool = False,
) -> dict:
    """Extract, chunk, embed, and index a document strictly scoped to session_id."""
    if not session_id or not session_id.strip():
        raise ValueError("session_id is required for strict document isolation.")

    t0 = time.perf_counter()
    ov = key_overrides or {}
    doc_id = compute_doc_id(session_id, filename, file_bytes)
    chunks, page_count = extract_chunks_from_bytes(file_bytes, filename)

    gemini_key = ov.get("GEMINI_API_KEY") or get_secret_or_env("GEMINI_API_KEY")
    vecs, embed_provider, dim = embed_texts_with_meta(chunks, api_key_override=gemini_key)

    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, name=f"{doc_id}:{i}")) for i in range(len(chunks))]
    payloads = [
        {
            "session_id": session_id,
            "doc_id": doc_id,
            "source": filename,
            "chunk_index": i,
            "text": chunks[i],
        }
        for i in range(len(chunks))
    ]

    # Always keep session in-memory mirror populated for instant fallback & summary coverage
    mem_store = _get_memory_store(memory_stores, dim)
    mem_store.upsert(ids, vecs, payloads)

    store, storage_backend, qdrant_warn = _resolve_store(
        dim=dim,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        memory_stores=memory_stores,
        force_memory=force_memory,
    )
    if not getattr(store, "is_memory", False):
        try:
            store.upsert(ids, vecs, payloads)
        except Exception as exc:
            storage_backend = "memory-fallback"
            qdrant_warn = str(exc)

    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    return {
        "doc_id": doc_id,
        "session_id": session_id,
        "filename": filename,
        "pages": page_count,
        "chunks": len(chunks),
        "char_count": sum(len(c) for c in chunks),
        "chunk_texts": chunks,
        "embed_provider": embed_provider,
        "dim": dim,
        "storage_backend": storage_backend,
        "qdrant_warning": qdrant_warn,
        "elapsed_ms": elapsed_ms,
    }


def _chunk_dedup_key(text: str) -> str:
    """Normalize text for duplicate/near-duplicate chunk suppression."""
    collapsed = " ".join((text or "").lower().split())
    return collapsed[:140]


def _hybrid_select_chunks(
    question: str,
    raw_contexts: list[str],
    raw_sources: list[str],
    raw_scores: list[float],
    all_session_chunks: list[dict],
    top_k: int,
) -> tuple[list[str], list[str], list[float]]:
    """Combine dense vector scores, lexical overlap, and representative spread with near-duplicate filtering."""
    candidates: dict[str, dict] = {}
    for txt, src, sc in zip(raw_contexts, raw_sources, raw_scores):
        if not txt or not txt.strip():
            continue
        key = _chunk_dedup_key(txt)
        lex = min(1.0, lexical_overlap_score(question, txt))
        blended = round(min(1.0, max(0.0, 0.75 * float(sc) + 0.25 * lex)), 4)
        prev = candidates.get(key)
        if prev is None or blended > prev["score"]:
            candidates[key] = {"text": txt, "source": src, "score": blended}

    for rec in all_session_chunks:
        txt = rec.get("text", "")
        src = rec.get("source", "document")
        if not txt or not txt.strip():
            continue
        key = _chunk_dedup_key(txt)
        if key in candidates:
            continue
        lex = min(1.0, lexical_overlap_score(question, txt))
        if lex > 0:
            candidates[key] = {"text": txt, "source": src, "score": round(min(1.0, 0.35 * lex), 4)}

    ranked = sorted(candidates.values(), key=lambda c: c["score"], reverse=True)
    selected: list[dict] = []
    seen_keys: set[str] = set()

    if is_summary_or_overview_query(question) and all_session_chunks:
        total = len(all_session_chunks)
        sample_count = min(max(3, top_k), total)
        sample_indices = sorted({int(i * (total - 1) / max(1, sample_count - 1)) for i in range(sample_count)})
        for idx in sample_indices:
            rec = all_session_chunks[idx]
            txt = rec.get("text", "")
            key = _chunk_dedup_key(txt)
            if txt and key not in seen_keys:
                seen_keys.add(key)
                selected.append({"text": txt, "source": rec.get("source", "document"), "score": 0.99})

    for item in ranked:
        if len(selected) >= max(top_k, 1):
            break
        key = _chunk_dedup_key(item["text"])
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(item)

    selected = selected[: max(top_k, 1)]
    return (
        [item["text"] for item in selected],
        [item["source"] for item in selected],
        [item["score"] for item in selected],
    )


def query_scoped_documents(
    question: str,
    session_id: str,
    top_k: int = 5,
    doc_ids: Optional[list[str]] = None,
    expected_dim: Optional[int] = None,
    expected_prefer_local_embed: Optional[bool] = None,
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    memory_stores: Optional[dict[int, InMemoryVectorStorage]] = None,
    preferred_provider: str = "Auto",
    key_overrides: Optional[dict[str, str]] = None,
    local_chunks_cache: Optional[list[dict]] = None,
    force_memory: bool = False,
) -> dict:
    """Query strictly within the caller's session_id (and optional doc_ids) with multi-LLM failover."""
    if not session_id or not session_id.strip():
        raise ValueError("session_id is required to query documents.")
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    t0 = time.perf_counter()
    ov = key_overrides or {}
    gemini_key = ov.get("GEMINI_API_KEY") or get_secret_or_env("GEMINI_API_KEY")
    prefer_local = bool(expected_prefer_local_embed) if expected_prefer_local_embed is not None else False

    query_vecs, embed_provider, dim = embed_texts_with_meta(
        [question.strip()],
        api_key_override=gemini_key,
        prefer_local=prefer_local,
    )
    if expected_dim and dim != expected_dim:
        # Align query embedding dimension with how this document batch was indexed
        query_vecs, embed_provider, dim = embed_texts_with_meta(
            [question.strip()],
            api_key_override=gemini_key,
            prefer_local=(expected_dim == 384),
        )

    query_vec = query_vecs[0]
    store, storage_backend, qdrant_warn = _resolve_store(
        dim=dim,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        memory_stores=memory_stores,
        force_memory=force_memory,
    )

    found = {"contexts": [], "sources": [], "scores": [], "payloads": []}
    all_chunks: list[dict] = list(local_chunks_cache or [])

    try:
        found = store.search(
            query_vec,
            top_k=max(top_k * 3, 10),
            session_id=session_id,
            doc_ids=doc_ids,
        )
        if not all_chunks and hasattr(store, "list_session_chunks"):
            all_chunks = store.list_session_chunks(session_id=session_id, doc_ids=doc_ids)
    except Exception as exc:
        qdrant_warn = str(exc)
        mem_store = _get_memory_store(memory_stores, dim)
        storage_backend = "memory-fallback"
        found = mem_store.search(query_vec, top_k=max(top_k * 3, 10), session_id=session_id, doc_ids=doc_ids)
        if not all_chunks:
            all_chunks = mem_store.list_session_chunks(session_id=session_id, doc_ids=doc_ids)

    # Secondary safety check: if external Qdrant returned nothing due to propagation delay/fallback, query memory mirror
    if not found.get("contexts"):
        mem_store = _get_memory_store(memory_stores, dim)
        mem_found = mem_store.search(query_vec, top_k=max(top_k * 3, 10), session_id=session_id, doc_ids=doc_ids)
        if mem_found.get("contexts"):
            found = mem_found
            storage_backend = f"{storage_backend}+session-cache" if storage_backend != "session-memory" else "session-memory"

    if doc_ids and all_chunks:
        all_chunks = [c for c in all_chunks if c.get("doc_id") in doc_ids]

    final_contexts, final_sources, final_scores = _hybrid_select_chunks(
        question=question.strip(),
        raw_contexts=found.get("contexts", []),
        raw_sources=found.get("sources", []),
        raw_scores=found.get("scores", []),
        all_session_chunks=all_chunks,
        top_k=int(top_k),
    )

    if not final_contexts:
        return {
            "answer": (
                "No context chunks were found for this session's selected document(s). "
                "Please upload a readable PDF/text file (or click **Load Sample Doc**) first."
            ),
            "contexts": [],
            "sources": [],
            "scores": [],
            "provider": "None",
            "model": "none",
            "embed_provider": embed_provider,
            "storage_backend": storage_backend,
            "qdrant_warning": qdrant_warn,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            "errors": [],
        }

    llm_res = generate_grounded_answer(
        question=question.strip(),
        contexts=final_contexts,
        sources=final_sources,
        preferred_provider=preferred_provider,
        key_overrides=ov,
    )

    return {
        "answer": llm_res.text,
        "contexts": final_contexts,
        "sources": final_sources,
        "scores": final_scores,
        "provider": llm_res.provider,
        "model": llm_res.model,
        "embed_provider": embed_provider,
        "storage_backend": storage_backend,
        "qdrant_warning": qdrant_warn,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
        "errors": llm_res.errors,
    }
