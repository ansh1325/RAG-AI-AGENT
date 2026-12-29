import os
import re
from dataclasses import dataclass
from typing import Optional
import requests

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None


SYSTEM_PROMPT = (
    "You are a precise, context-grounded Retrieval-Augmented Generation (RAG) assistant. "
    "Answer the user's question using ONLY the provided document context chunks. "
    "Be strictly truthful to the uploaded document: never invent external people, projects, "
    "bios, or facts not present in the context. If the context does not contain enough information, "
    "explicitly state what is missing and quote the closest relevant details. "
    "Cite chunk references like [Doc | Chunk N] naturally when helpful, and format with clean Markdown."
)

GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

GEMINI_MODELS = [
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]

OPENROUTER_MODELS = [
    "openrouter/free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "z-ai/glm-5.3:free",
]

HF_MODELS = [
    "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
]

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def clean_model_output(raw: str) -> str:
    """Strip internal reasoning tags and normalize outer whitespace."""
    return _THINK_BLOCK_RE.sub("", raw or "").strip()


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    errors: list[str]


def get_secret_or_env(name: str, override: Optional[str] = None) -> str:
    """Resolve configuration value from override, environment, or Streamlit secrets."""
    if override and override.strip():
        return override.strip()
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if hasattr(st, "secrets"):
            val = st.secrets.get(name, "")
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    return ""


def get_configured_llm_providers(overrides: Optional[dict[str, str]] = None) -> list[str]:
    """Return ordered list of external LLM providers that have a key configured."""
    ov = overrides or {}
    configured = []
    if get_secret_or_env("GROQ_API_KEY", ov.get("GROQ_API_KEY")):
        configured.append("Groq")
    if get_secret_or_env("GEMINI_API_KEY", ov.get("GEMINI_API_KEY")):
        configured.append("Gemini")
    if get_secret_or_env("OPENROUTER_API_KEY", ov.get("OPENROUTER_API_KEY")):
        configured.append("OpenRouter")
    if get_secret_or_env("HF_TOKEN", ov.get("HF_TOKEN")):
        configured.append("HuggingFace")
    return configured


def _call_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    user_content: str,
    system_instruction: str,
    extra_headers: Optional[dict[str, str]] = None,
    timeout: int = 30,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
        "max_tokens": 1600,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:220]}")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Empty choices returned")
    content = clean_model_output((choices[0].get("message") or {}).get("content", ""))
    if not content:
        raise RuntimeError("Blank content returned")
    return content


def _call_gemini(api_key: str, model: str, user_content: str, system_instruction: str) -> str:
    if genai is None or genai_types is None:
        raise RuntimeError("google-genai SDK is not installed")
    client = genai.Client(api_key=api_key)
    res = client.models.generate_content(
        model=model,
        contents=user_content,
        config=genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=1600,
        ),
    )
    raw_text = ""
    candidates = getattr(res, "candidates", None) or []
    if candidates:
        parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
        non_thought = [getattr(p, "text", "") for p in parts if not getattr(p, "thought", False) and getattr(p, "text", None)]
        raw_text = "".join(non_thought)
    if not raw_text:
        raw_text = getattr(res, "text", None) or ""
    text = clean_model_output(raw_text)
    if not text:
        raise RuntimeError("Empty Gemini response")
    return text


def _extractive_fallback(contexts: list[str], question: str) -> str:
    """Deterministic grounded fallback when external LLM APIs are unavailable/rate-limited."""
    if not contexts:
        return "No relevant text excerpts were found in the selected document(s)."
    bullets = []
    for idx, chunk in enumerate(contexts[:5], start=1):
        clean = " ".join(chunk.split())
        snippet = clean[:340] + ("..." if len(clean) > 340 else "")
        bullets.append(f"- **Excerpt {idx}:** {snippet}")
    return (
        f"*(Extractive grounded fallback — live LLM APIs were unreachable or rate-limited. "
        f"Showing top retrieved evidence matching: `{question}`)*\n\n"
        + "\n".join(bullets)
    )


def generate_grounded_answer(
    question: str,
    contexts: list[str],
    sources: list[str],
    preferred_provider: str = "Auto",
    key_overrides: Optional[dict[str, str]] = None,
) -> LLMResult:
    """Generate a grounded RAG answer using a resilient multi-provider free API cascade."""
    if not contexts:
        return LLMResult(
            text="No relevant context was found in your selected session document(s). Upload a document or widen your scope.",
            provider="None",
            model="none",
            errors=[],
        )

    numbered_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        src = sources[idx - 1] if idx - 1 < len(sources) else "document"
        numbered_blocks.append(f"[{src} | Excerpt {idx}]\n{chunk}")
    context_block = "\n\n---\n\n".join(numbered_blocks)

    user_content = (
        "Answer the user question using ONLY the retrieved document excerpts below.\n"
        "If the question asks for a summary or key points, synthesize the excerpts clearly with Markdown headings or bullet points.\n\n"
        f"Retrieved Excerpts:\n{context_block}\n\n"
        f"Question: {question}"
    )

    ov = key_overrides or {}
    groq_key = get_secret_or_env("GROQ_API_KEY", ov.get("GROQ_API_KEY"))
    gemini_key = get_secret_or_env("GEMINI_API_KEY", ov.get("GEMINI_API_KEY"))
    openrouter_key = get_secret_or_env("OPENROUTER_API_KEY", ov.get("OPENROUTER_API_KEY"))
    hf_token = get_secret_or_env("HF_TOKEN", ov.get("HF_TOKEN"))

    attempts: list[tuple[str, str, callable]] = []

    if groq_key:
        for m in GROQ_MODELS:
            attempts.append(
                (
                    "Groq",
                    m,
                    lambda model_name=m: _call_openai_compatible(
                        "https://api.groq.com/openai/v1/chat/completions",
                        groq_key,
                        model_name,
                        user_content,
                        SYSTEM_PROMPT,
                    ),
                )
            )
    if gemini_key:
        for m in GEMINI_MODELS:
            attempts.append(
                (
                    "Gemini",
                    m,
                    lambda model_name=m: _call_gemini(gemini_key, model_name, user_content, SYSTEM_PROMPT),
                )
            )
    if openrouter_key:
        for m in OPENROUTER_MODELS:
            attempts.append(
                (
                    "OpenRouter",
                    m,
                    lambda model_name=m: _call_openai_compatible(
                        "https://openrouter.ai/api/v1/chat/completions",
                        openrouter_key,
                        model_name,
                        user_content,
                        SYSTEM_PROMPT,
                        extra_headers={"HTTP-Referer": "https://rag-pipeline-ai.streamlit.app", "X-Title": "Resilient-RAG-Agent"},
                    ),
                )
            )
    if hf_token:
        for m in HF_MODELS:
            attempts.append(
                (
                    "HuggingFace",
                    m,
                    lambda model_name=m: _call_openai_compatible(
                        "https://router.huggingface.co/v1/chat/completions",
                        hf_token,
                        model_name,
                        user_content,
                        SYSTEM_PROMPT,
                    ),
                )
            )

    if preferred_provider and preferred_provider != "Auto":
        preferred = [a for a in attempts if a[0].lower() == preferred_provider.lower()]
        others = [a for a in attempts if a[0].lower() != preferred_provider.lower()]
        attempts = preferred + others

    errors: list[str] = []
    for provider_name, model_name, fn in attempts:
        try:
            answer = fn()
            return LLMResult(text=answer, provider=provider_name, model=model_name, errors=errors)
        except Exception as exc:
            errors.append(f"{provider_name}/{model_name}: {exc}")

    return LLMResult(
        text=_extractive_fallback(contexts, question),
        provider="Extractive Fallback",
        model="context-grounded-local",
        errors=errors,
    )
