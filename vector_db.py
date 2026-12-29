import math
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchAny,
        MatchValue,
        PayloadSchemaType,
        PointStruct,
        VectorParams,
    )
except Exception:
    QdrantClient = None
    Distance = None
    FieldCondition = None
    Filter = None
    MatchAny = None
    MatchValue = None
    PayloadSchemaType = None
    PointStruct = None
    VectorParams = None


def _build_qdrant_filter(session_id: Optional[str], doc_ids: Optional[list[str]] = None):
    if Filter is None:
        return None
    must = []
    if session_id:
        must.append(FieldCondition(key="session_id", match=MatchValue(value=session_id)))
    if doc_ids:
        if len(doc_ids) == 1:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=doc_ids[0])))
        else:
            must.append(FieldCondition(key="doc_id", match=MatchAny(any=list(doc_ids))))
    return Filter(must=must) if must else None


class InMemoryVectorStorage:
    """Zero-downtime per-session vector store supporting strict metadata filtering and cosine search."""

    def __init__(self, collection: str = "session_docs", dim: int = 384):
        self.collection = f"{collection}_{dim}"
        self.dim = dim
        self._records: dict[str, dict] = {}
        self.is_memory = True

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        for pid, vec, payload in zip(ids, vectors, payloads):
            arr = [float(x) for x in vec]
            norm = math.sqrt(sum(v * v for v in arr))
            if norm > 0.0:
                inv = 1.0 / norm
                arr = [v * inv for v in arr]
            self._records[str(pid)] = {"id": str(pid), "vector": arr, "payload": dict(payload or {})}

    def _matches(self, payload: dict, session_id: Optional[str], doc_ids: Optional[list[str]]) -> bool:
        if session_id and payload.get("session_id") != session_id:
            return False
        if doc_ids and payload.get("doc_id") not in doc_ids:
            return False
        return True

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        session_id: Optional[str] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> dict:
        q = [float(x) for x in query_vector]
        q_norm = math.sqrt(sum(v * v for v in q))
        if q_norm > 0.0:
            inv = 1.0 / q_norm
            q = [v * inv for v in q]

        scored = []
        for rec in self._records.values():
            payload = rec["payload"]
            if not self._matches(payload, session_id, doc_ids):
                continue
            vec = rec["vector"]
            if len(vec) != len(q):
                continue
            sim = float(sum(a * b for a, b in zip(vec, q)))
            scored.append((sim, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        chosen = scored[: max(1, int(top_k))]

        contexts: list[str] = []
        sources: list[str] = []
        scores: list[float] = []
        payloads: list[dict] = []
        for sim, rec in chosen:
            pl = rec["payload"]
            text = pl.get("text", "")
            if text:
                contexts.append(text)
                sources.append(pl.get("source", "uploaded_doc"))
                scores.append(round(sim, 4))
                payloads.append(pl)

        return {"contexts": contexts, "sources": sources, "scores": scores, "payloads": payloads}

    def list_session_chunks(self, session_id: str, doc_ids: Optional[list[str]] = None) -> list[dict]:
        """Return all stored payloads matching session_id and optional doc_ids ordered by chunk_index."""
        matched = [
            rec["payload"]
            for rec in self._records.values()
            if self._matches(rec["payload"], session_id, doc_ids)
        ]
        matched.sort(key=lambda p: (p.get("source", ""), int(p.get("chunk_index", 0))))
        return matched

    def delete_document(self, session_id: str, doc_id: Optional[str] = None) -> int:
        to_delete = [
            pid
            for pid, rec in self._records.items()
            if rec["payload"].get("session_id") == session_id
            and (doc_id is None or rec["payload"].get("doc_id") == doc_id)
        ]
        for pid in to_delete:
            self._records.pop(pid, None)
        return len(to_delete)


class QdrantStorage:
    """Qdrant vector store with strict session/doc isolation and automatic dimension namespacing."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None, collection: str = "docs_v2", dim: int = 384):
        if QdrantClient is None:
            raise RuntimeError("qdrant-client package is not installed")

        raw_url = (url or os.getenv("QDRANT_URL", "")).strip().rstrip("/")
        self.api_key = (api_key or os.getenv("QDRANT_API_KEY", "")).strip() or None
        self.dim = int(dim)
        # Dimension suffix guarantees different embedding models never overwrite collections
        self.collection = f"{collection}_{self.dim}"
        self.is_memory = False

        if raw_url:
            if not raw_url.startswith("http://") and not raw_url.startswith("https://"):
                raw_url = f"https://{raw_url}"
            self.url = raw_url
        else:
            self.url = "http://localhost:6333"

        try:
            if self.api_key:
                self.client = QdrantClient(url=self.url, api_key=self.api_key, timeout=10)
            else:
                self.client = QdrantClient(url=self.url, timeout=10)

            self._ensure_collection()
        except Exception as e:
            raise RuntimeError(f"Could not connect to Qdrant at '{self.url}': {e}")

    def _ensure_collection(self) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists:
            info = self.client.get_collection(self.collection)
            current_dim = getattr(info.config.params.vectors, "size", None)
            if current_dim != self.dim:
                # Reconcile mismatched vector dimension only under its explicit keyed name
                self.client.delete_collection(self.collection)
                exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )

        # Ensure strict Qdrant Cloud keyword payload indexes exist for session_id and doc_id filtering
        for field_name in ("session_id", "doc_id"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        batch_size = 100
        for start in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[start : start + batch_size])

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        session_id: Optional[str] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> dict:
        query_filter = _build_qdrant_filter(session_id=session_id, doc_ids=doc_ids)
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=max(1, int(top_k)),
        )
        results = response.points

        contexts: list[str] = []
        sources: list[str] = []
        scores: list[float] = []
        payloads: list[dict] = []

        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text:
                contexts.append(text)
                sources.append(source)
                scores.append(round(float(getattr(r, "score", 0.0) or 0.0), 4))
                payloads.append(payload)

        return {"contexts": contexts, "sources": sources, "scores": scores, "payloads": payloads}

    def list_session_chunks(self, session_id: str, doc_ids: Optional[list[str]] = None, limit: int = 128) -> list[dict]:
        query_filter = _build_qdrant_filter(session_id=session_id, doc_ids=doc_ids)
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=query_filter,
            with_payload=True,
            with_vectors=False,
            limit=limit,
        )
        matched = [getattr(pt, "payload", None) or {} for pt in points if getattr(pt, "payload", None)]
        matched.sort(key=lambda p: (p.get("source", ""), int(p.get("chunk_index", 0))))
        return matched

    def delete_document(self, session_id: str, doc_id: Optional[str] = None) -> int:
        query_filter = _build_qdrant_filter(
            session_id=session_id,
            doc_ids=[doc_id] if doc_id else None,
        )
        if query_filter is not None:
            self.client.delete(collection_name=self.collection, points_selector=query_filter)
        return 1
