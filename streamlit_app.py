import asyncio
import base64
import importlib
import logging
import os
import sys
import uuid
import streamlit as st
from dotenv import load_dotenv

# Suppress verbose HTTP URL logs (e.g., httpx logging Inngest/API paths containing keys)
for _noisy_logger in ("httpx", "httpcore", "urllib3"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)


def _plural_chunks(count: int) -> str:
    return f"{count} chunk" if count == 1 else f"{count} chunks"

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Reload local modules if Streamlit hot-reloaded only streamlit_app.py after git pull
for _local_mod in ("custom_types", "data_loader", "llm_router", "vector_db", "rag_engine"):
    if _local_mod in sys.modules:
        try:
            importlib.reload(sys.modules[_local_mod])
        except Exception:
            pass

load_dotenv()

# Safely bridge Streamlit secrets into environment variables without overwriting explicit overrides
try:
    if hasattr(st, "secrets"):
        for key, val in st.secrets.items():
            if isinstance(val, str) and key not in os.environ:
                os.environ[key] = val
except Exception:
    pass

try:
    import inngest
except Exception:
    inngest = None

from data_loader import compute_doc_id
from llm_router import get_configured_llm_providers, get_secret_or_env
from rag_engine import ingest_document_bytes, query_scoped_documents
from vector_db import InMemoryVectorStorage

st.set_page_config(page_title="Resilient RAG Agent Portal", page_icon="⚡", layout="wide")


SAMPLE_DOC_NAME = "Atlas_Distributed_Cache_RFC.md"
SAMPLE_DOC_BYTES = b"""# RFC-042: Atlas Distributed Rate Limiter & Cache Architecture

## 1. Executive Summary
Atlas is a multi-region distributed token-bucket rate limiter and low-latency cache layer designed for high-throughput API gateways handling 120,000 requests per second across us-east, eu-west, and ap-south.

## 2. Core Engineering Decisions
- Consensus & State Store: Uses Redis Cluster with Lua atomic token-bucket scripts to enforce sub-2ms p99 quota checks, backed by asynchronous write-behind snapshots to PostgreSQL every 30 seconds.
- Fault Isolation & Fail-Open Policy: When a regional Redis shard becomes unreachable for more than 150ms, edge Envoy proxies smoothly degrade to local in-memory sliding-window limiters so client traffic is never blocked by telemetry failures.
- Cold-Start Mitigation: Pre-warms hot tenant keys using consistent hashing (Ketama ring with 160 virtual nodes per shard) before shifting ingress DNS weights.

## 3. Latency & Reliability Metrics
- Median (p50) gateway overhead: 0.9 ms.
- Tail (p99) overhead under failover: 4.1 ms.
- Cache hit ratio across production multi-tenant workloads: 94.6%.
- Zero cross-tenant key leaks enforced via mandatory `tenant_id:route_hash` key prefixes verified in CI chaos tests.
"""


def _init_session_state() -> None:
    if "rag_session_id" not in st.session_state:
        st.session_state["rag_session_id"] = uuid.uuid4().hex[:12]
    if "indexed_docs" not in st.session_state:
        # doc_id -> metadata dict
        st.session_state["indexed_docs"] = {}
    if "memory_stores" not in st.session_state:
        # dim -> InMemoryVectorStorage
        st.session_state["memory_stores"] = {}
    if "dismissed_doc_ids" not in st.session_state:
        st.session_state["dismissed_doc_ids"] = set()
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "active_scope" not in st.session_state:
        st.session_state["active_scope"] = "ALL"
    if "custom_keys" not in st.session_state:
        st.session_state["custom_keys"] = {}


def _emit_inngest_telemetry(event_name: str, payload: dict) -> str:
    """Optionally emit non-blocking workflow telemetry if Inngest keys or dev server are configured."""
    if inngest is None:
        return "Skipped (SDK not installed)"
    has_prod = bool(os.getenv("INNGEST_SIGNING_KEY") or os.getenv("INNGEST_EVENT_KEY")) and os.getenv("INNGEST_DEV", "0") != "1"
    is_dev = os.getenv("INNGEST_DEV", "0") == "1"
    if not (has_prod or is_dev):
        return "Inline Sync Mode (Inngest optional)"
    try:
        client = inngest.Inngest(app_id="rag-app", is_production=has_prod)

        async def _send():
            return await asyncio.wait_for(
                client.send(inngest.Event(name=event_name, data=payload)),
                timeout=2.5,
            )

        asyncio.run(_send())
        return "Dispatched to Inngest Cloud" if has_prod else "Dispatched to Local Inngest"
    except Exception:
        return "Inline Sync Fallback"


def _clear_session_workspace() -> None:
    sid = st.session_state["rag_session_id"]
    for store in st.session_state["memory_stores"].values():
        store.delete_document(sid)
    st.session_state["indexed_docs"] = {}
    st.session_state["chat_history"] = []
    st.session_state["dismissed_doc_ids"] = set()
    st.session_state["active_scope"] = "ALL"


def _index_file(file_bytes: bytes, filename: str) -> dict:
    sid = st.session_state["rag_session_id"]
    overrides = st.session_state["custom_keys"]
    result = ingest_document_bytes(
        file_bytes=file_bytes,
        filename=filename,
        session_id=sid,
        memory_stores=st.session_state["memory_stores"],
        key_overrides=overrides,
    )
    doc_id = result["doc_id"]
    st.session_state["indexed_docs"][doc_id] = result
    st.session_state["active_scope"] = doc_id

    if len(file_bytes) <= 2_000_000:
        _emit_inngest_telemetry(
            "rag/ingest_pdf",
            {
                "session_id": sid,
                "doc_id": doc_id,
                "source_id": filename,
                "pdf_base64": base64.b64encode(file_bytes).decode("utf-8"),
            },
        )
    return result


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    .main .block-container {
        font-family: 'Plus Jakarta Sans', sans-serif;
        max-width: 1080px;
        padding-top: 2rem;
    }
    .hero-title {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.3rem;
        margin-bottom: 0.25rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 1rem;
    }
    .pill {
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(148, 163, 184, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_init_session_state()

sid = st.session_state["rag_session_id"]
indexed_docs: dict[str, dict] = st.session_state["indexed_docs"]
configured_llms = get_configured_llm_providers(st.session_state["custom_keys"])
qdrant_configured = bool(get_secret_or_env("QDRANT_URL"))

with st.sidebar:
    st.markdown("### ⚡ System Telemetry")
    st.caption(f"Isolated Session ID: `{sid}`")

    if configured_llms:
        st.success(f"LLM Failover Ready: {' → '.join(configured_llms)}")
    else:
        st.warning("No cloud LLM API key detected — running in Extractive Grounded Mode unless a free key is added below.")

    if qdrant_configured:
        last_backend = next(reversed(indexed_docs.values())).get("storage_backend", "qdrant-cloud") if indexed_docs else "qdrant-ready"
        st.info(f"Vector Store: `{last_backend}` (Session Filtered)")
    else:
        st.info("Vector Store: `Session In-Memory Vector Index` (Zero External DB Required)")

    preferred_provider = st.selectbox(
        "LLM Provider Priority",
        options=["Auto", "Groq", "Gemini", "OpenRouter", "HuggingFace"],
        index=0,
        help="Auto cascades Groq -> Gemini -> OpenRouter -> HuggingFace -> Extractive Fallback automatically on rate limits.",
    )

    with st.expander("🔑 Optional Custom Free API Keys"):
        st.caption("Leave blank to use configured deployment secrets.")
        groq_in = st.text_input("GROQ_API_KEY", type="password", value=st.session_state["custom_keys"].get("GROQ_API_KEY", ""))
        gem_in = st.text_input("GEMINI_API_KEY", type="password", value=st.session_state["custom_keys"].get("GEMINI_API_KEY", ""))
        or_in = st.text_input("OPENROUTER_API_KEY", type="password", value=st.session_state["custom_keys"].get("OPENROUTER_API_KEY", ""))
        st.session_state["custom_keys"] = {
            k: v.strip()
            for k, v in {
                "GROQ_API_KEY": groq_in,
                "GEMINI_API_KEY": gem_in,
                "OPENROUTER_API_KEY": or_in,
            }.items()
            if v and v.strip()
        }

    st.divider()
    st.markdown("#### 🧪 Quick Judge Actions")
    if st.button("Load Sample RFC Document", use_container_width=True):
        try:
            meta = _index_file(SAMPLE_DOC_BYTES, SAMPLE_DOC_NAME)
            st.toast(f"Loaded {meta['filename']} ({_plural_chunks(meta['chunks'])})", icon="✅")
            st.rerun()
        except Exception as exc:
            st.error(f"Sample load failed: {exc}")

    if indexed_docs and st.button("Clear All Session Documents", use_container_width=True):
        _clear_session_workspace()
        st.rerun()

st.markdown('<p class="hero-title">Resilient Multi-Provider RAG Pipeline</p>', unsafe_allow_html=True)
st.caption(
    "Strictly session-isolated document ingestion and semantic + hybrid Q&A with multi-LLM failover "
    "(Groq · Gemini · OpenRouter) and zero cross-user data leakage."
)

tab_upload, tab_query = st.tabs(["📤 1. Upload & Index Documents", "💬 2. Ask Document Agent"])

with tab_upload:
    st.markdown("### Upload PDF, Markdown, or Text Documents")
    st.write(
        "Each upload is chunked, embedded, and tagged with your unique `session_id` + `doc_id` before indexing. "
        "Other visitors' documents can never appear in your search results."
    )

    uploaded_files = st.file_uploader(
        "Choose one or more files (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            candidate_doc_id = compute_doc_id(sid, uf.name, raw_bytes)
            if candidate_doc_id not in indexed_docs and candidate_doc_id not in st.session_state["dismissed_doc_ids"]:
                with st.spinner(f"Extracting, chunking & indexing `{uf.name}`..."):
                    try:
                        meta = _index_file(raw_bytes, uf.name)
                        st.success(
                            f"Indexed **{meta['filename']}** — {meta['pages']} page(s), "
                            f"{meta['chunks']} chunk(s) via `{meta['embed_provider']}` "
                            f"({meta['storage_backend']}) in {meta['elapsed_ms']} ms."
                        )
                        if meta.get("qdrant_warning"):
                            st.warning(
                                f"Cloud Qdrant unavailable (`{meta['qdrant_warning']}`); safely serving from isolated session memory."
                            )
                    except Exception as exc:
                        st.error(f"Could not ingest `{uf.name}`: {exc}")

    st.markdown("---")
    st.markdown(f"### 📚 Indexed Documents in Your Session ({len(indexed_docs)})")
    if not indexed_docs:
        st.info("No documents indexed yet in this session. Upload a file above or click below to test instantly:")
        if st.button("⚡ Load Sample RFC Document (1-Click Demo)", key="main_load_sample"):
            try:
                meta = _index_file(SAMPLE_DOC_BYTES, SAMPLE_DOC_NAME)
                st.toast(f"Loaded {meta['filename']} ({meta['chunks']} chunks)", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Sample load failed: {exc}")
    else:
        for doc_id, meta in list(indexed_docs.items()):
            col_info, col_btn = st.columns([5, 1])
            with col_info:
                st.markdown(
                    f"**📄 {meta['filename']}** · `{meta['pages']} page(s)` · `{_plural_chunks(meta['chunks'])}` · "
                    f"`{meta['embed_provider']}` · `{meta['storage_backend']}`"
                )
            with col_btn:
                if st.button("Remove", key=f"del_{doc_id}"):
                    for store in st.session_state["memory_stores"].values():
                        store.delete_document(sid, doc_id)
                    indexed_docs.pop(doc_id, None)
                    st.session_state["dismissed_doc_ids"].add(doc_id)
                    if st.session_state["active_scope"] == doc_id:
                        st.session_state["active_scope"] = next(reversed(indexed_docs), "ALL") if indexed_docs else "ALL"
                    st.rerun()

with tab_query:
    if not indexed_docs:
        st.warning(
            "No documents are indexed in your session yet. Upload a PDF/TXT/MD file in **1. Upload & Index Documents**, "
            "or load the built-in RFC sample below to start querying."
        )
        if st.button("⚡ Load Sample RFC Document Now", key="query_load_sample", type="primary"):
            try:
                meta = _index_file(SAMPLE_DOC_BYTES, SAMPLE_DOC_NAME)
                st.toast(f"Loaded {meta['filename']} ({meta['chunks']} chunks)", icon="✅")
                st.rerun()
            except Exception as exc:
                st.error(f"Sample load failed: {exc}")
    else:
        scope_options = ["ALL"] + list(indexed_docs.keys())
        default_idx = scope_options.index(st.session_state["active_scope"]) if st.session_state["active_scope"] in scope_options else 0

        def _fmt_scope(val: str) -> str:
            if val == "ALL":
                return f"All Session Documents ({len(indexed_docs)})"
            meta = indexed_docs.get(val, {})
            return f"{meta.get('filename', val)} ({_plural_chunks(meta.get('chunks', 0))})"

        col_scope, col_k = st.columns([3, 1])
        with col_scope:
            selected_scope = st.selectbox(
                "Document Scope (Strict Session Filter)",
                options=scope_options,
                index=default_idx,
                format_func=_fmt_scope,
            )
            st.session_state["active_scope"] = selected_scope
        with col_k:
            top_k = st.number_input("Chunks (top-k)", min_value=1, max_value=15, value=5, step=1)

        target_doc_ids = None if selected_scope == "ALL" else [selected_scope]
        scoped_metas = [indexed_docs[d] for d in (target_doc_ids or list(indexed_docs.keys())) if d in indexed_docs]
        active_dim = scoped_metas[-1]["dim"] if scoped_metas else 384
        prefer_local_embed = scoped_metas[-1]["embed_provider"].startswith("local") if scoped_metas else True

        local_cache = []
        for dm in scoped_metas:
            for idx, txt in enumerate(dm.get("chunk_texts", [])):
                local_cache.append({"doc_id": dm["doc_id"], "source": dm["filename"], "chunk_index": idx, "text": txt})

        q_cols = st.columns(3)
        quick_question = None
        if q_cols[0].button("Summarize this document", use_container_width=True):
            quick_question = "Summarize the key points, architecture decisions, and conclusions in this document."
        if q_cols[1].button("List key facts & metrics", use_container_width=True):
            quick_question = "List all specific technical details, numbers, and metrics explicitly stated in this document."
        if q_cols[2].button("Identify risks or gaps", use_container_width=True):
            quick_question = "What limitations, risks, or failure modes are discussed in this document?"

        with st.form("rag_query_form", clear_on_submit=False):
            typed_q = st.text_input(
                "Ask a question grounded in your selected document(s)",
                placeholder="e.g., Summarize this document or ask about a specific section...",
            )
            submitted = st.form_submit_button("Ask Agent", type="primary")

        active_question = quick_question or (typed_q.strip() if submitted and typed_q.strip() else "")

        if active_question:
            with st.spinner("Searching scoped document chunks & generating grounded answer..."):
                res = query_scoped_documents(
                    question=active_question,
                    session_id=sid,
                    top_k=int(top_k),
                    doc_ids=target_doc_ids,
                    expected_dim=active_dim,
                    expected_prefer_local_embed=prefer_local_embed,
                    memory_stores=st.session_state["memory_stores"],
                    preferred_provider=preferred_provider,
                    key_overrides=st.session_state["custom_keys"],
                    local_chunks_cache=local_cache,
                )
            st.session_state["chat_history"].insert(0, {"question": active_question, "result": res})

        for item in st.session_state["chat_history"]:
            res = item["result"]
            with st.container(border=True):
                st.markdown(f"**Q:** {item['question']}")
                st.caption(
                    f"Provider: **{res['provider']}** (`{res['model']}`) · Embed: `{res['embed_provider']}` · "
                    f"Store: `{res['storage_backend']}` · {res['elapsed_ms']} ms"
                )
                st.markdown(res["answer"])

                if res.get("contexts"):
                    with st.expander(f"🔍 Retrieved Evidence ({_plural_chunks(len(res['contexts']))})"):
                        for idx, (ctx_text, src, sc) in enumerate(zip(res["contexts"], res["sources"], res["scores"]), start=1):
                            st.markdown(f"**{idx}. `{src}`** (score `{sc:.3f}`)")
                            st.text(ctx_text[:900] + ("..." if len(ctx_text) > 900 else ""))
