from dataclasses import asdict
import base64
import logging
import os
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

try:
    import inngest
    import inngest.fast_api
except Exception:
    inngest = None

from custom_types import RAGChunkAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
from data_loader import compute_doc_id, embed_texts_with_meta, extract_chunks_from_bytes
from llm_router import generate_grounded_answer, get_configured_llm_providers
from rag_engine import ingest_document_bytes, query_scoped_documents
from vector_db import InMemoryVectorStorage, QdrantStorage

SHARED_MEMORY_STORES: dict[int, InMemoryVectorStorage] = {}

is_production = bool(os.getenv("INNGEST_SIGNING_KEY") or os.getenv("INNGEST_EVENT_KEY")) and os.getenv("INNGEST_DEV", "0") != "1"


class IngestRequest(BaseModel):
    pdf_base64: str
    filename: str = "uploaded_doc.pdf"
    session_id: Optional[str] = None


class QueryRequest(BaseModel):
    question: str
    session_id: str
    top_k: int = 5
    doc_ids: Optional[list[str]] = None
    preferred_provider: str = "Auto"


app = FastAPI(title="Resilient Multi-Provider RAG Agent API", version="2.0.0")


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Resilient RAG Agent backend is running",
        "llm_providers": get_configured_llm_providers(),
        "qdrant_configured": bool(os.getenv("QDRANT_URL")),
        "inngest_enabled": inngest is not None,
    }


@app.post("/api/ingest")
def api_ingest(req: IngestRequest):
    session_id = (req.session_id or uuid.uuid4().hex[:12]).strip()
    try:
        raw_bytes = base64.b64decode(req.pdf_base64)
        res = ingest_document_bytes(
            file_bytes=raw_bytes,
            filename=req.filename,
            session_id=session_id,
            memory_stores=SHARED_MEMORY_STORES,
        )
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")


@app.post("/api/query")
def api_query(req: QueryRequest):
    try:
        return query_scoped_documents(
            question=req.question,
            session_id=req.session_id,
            top_k=req.top_k,
            doc_ids=req.doc_ids,
            memory_stores=SHARED_MEMORY_STORES,
            preferred_provider=req.preferred_provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")


if inngest is not None:
    inngest_client = inngest.Inngest(
        app_id="rag-app",
        logger=logging.getLogger("uvicorn"),
        is_production=is_production,
        serializer=inngest.PydanticSerializer(),
    )

    @inngest_client.create_function(
        fn_id="RAG: Ingest Pdf",
        trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    )
    async def rag_ingest_pdf(ctx: inngest.Context):
        def _load() -> RAGChunkAndSrc:
            session_id = ctx.event.data.get("session_id") or "default"
            if "pdf_base64" in ctx.event.data:
                pdf_bytes = base64.b64decode(ctx.event.data["pdf_base64"])
                source_id = ctx.event.data.get("source_id", "uploaded_doc.pdf")
                chunks, _ = extract_chunks_from_bytes(pdf_bytes, source_id)
                doc_id = ctx.event.data.get("doc_id") or compute_doc_id(session_id, source_id, pdf_bytes)
                return RAGChunkAndSrc(chunks=chunks, source_id=source_id, session_id=session_id, doc_id=doc_id)

            pdf_path = ctx.event.data["pdf_path"]
            source_id = ctx.event.data.get("source_id", os.path.basename(pdf_path))
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            chunks, _ = extract_chunks_from_bytes(pdf_bytes, source_id)
            doc_id = ctx.event.data.get("doc_id") or compute_doc_id(session_id, source_id, pdf_bytes)
            return RAGChunkAndSrc(chunks=chunks, source_id=source_id, session_id=session_id, doc_id=doc_id)

        def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
            chunks = chunks_and_src.chunks
            source_id = chunks_and_src.source_id or "uploaded_doc.pdf"
            session_id = chunks_and_src.session_id or "default"
            doc_id = chunks_and_src.doc_id or source_id
            vecs, embed_provider, dim = embed_texts_with_meta(chunks)
            ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, name=f"{doc_id}:{i}")) for i in range(len(chunks))]
            payloads = [
                {
                    "session_id": session_id,
                    "doc_id": doc_id,
                    "source": source_id,
                    "chunk_index": i,
                    "text": chunks[i],
                }
                for i in range(len(chunks))
            ]
            QdrantStorage(dim=dim).upsert(ids, vecs, payloads)
            return RAGUpsertResult(
                ingested=len(chunks),
                doc_id=doc_id,
                session_id=session_id,
                embed_provider=embed_provider,
            )

        chunks_and_src = await ctx.step.run("load_and_chunk", _load, output_type=RAGChunkAndSrc)
        ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
        return ingested.model_dump()

    @inngest_client.create_function(
        fn_id="RAG: Query Pdf",
        trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
    )
    async def rag_query_pdf_ai(ctx: inngest.Context):
        question = ctx.event.data["question"]
        top_k = int(ctx.event.data.get("top_k", 5))
        session_id = ctx.event.data.get("session_id")
        doc_ids = ctx.event.data.get("doc_ids")

        def _search() -> RAGSearchResult:
            vecs, _, dim = embed_texts_with_meta([question])
            store = QdrantStorage(dim=dim)
            found = store.search(vecs[0], top_k=top_k, session_id=session_id, doc_ids=doc_ids)
            return RAGSearchResult(
                contexts=found["contexts"],
                sources=found["sources"],
                scores=found.get("scores", []),
            )

        found = await ctx.step.run("embed_and_search", _search, output_type=RAGSearchResult)
        res = await ctx.step.run(
            "llm-answer",
            lambda: asdict(generate_grounded_answer(question, found.contexts, found.sources)),
        )
        return RAGQueryResult(
            answer=res["text"],
            sources=found.sources,
            num_contexts=len(found.contexts),
            provider=res["provider"],
            model=res["model"],
        ).model_dump()

    inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
