from typing import Optional
import pydantic


class RAGChunkAndSrc(pydantic.BaseModel):
    chunks: list[str]
    source_id: Optional[str] = None
    session_id: Optional[str] = None
    doc_id: Optional[str] = None


class RAGUpsertResult(pydantic.BaseModel):
    ingested: int
    doc_id: Optional[str] = None
    session_id: Optional[str] = None
    embed_provider: Optional[str] = None


class RAGSearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]
    scores: list[float] = []


class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
    provider: Optional[str] = None
    model: Optional[str] = None
