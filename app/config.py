"""Central configuration: loads secrets and settings from the environment.

This is the ONLY place the app reads raw environment variables. Every secret
comes from `.env` (local) or the host's secret store (HF Spaces / Render) — never
a hardcoded string. Import `settings` elsewhere instead of calling os.getenv.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env once at import time. In hosted environments (HF Spaces) there is no
# .env file and real env vars are used instead; load_dotenv is a no-op then.
load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _get(name: str, default: str | None = None) -> str | None:
    """Return an env var, treating empty/whitespace-only values as unset."""
    value = os.getenv(name, default)
    if value is not None:
        value = value.strip()
    return value or default


def _get_bool(name: str, default: bool) -> bool:
    """Return a boolean env var, accepting the usual truthy/falsy spellings."""
    raw = _get(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Typed view of all runtime configuration."""

    # --- Secrets (no defaults; required for the features that use them) ---
    groq_api_key: str | None = field(default_factory=lambda: _get("GROQ_API_KEY"))
    qdrant_url: str | None = field(default_factory=lambda: _get("QDRANT_URL"))
    qdrant_api_key: str | None = field(default_factory=lambda: _get("QDRANT_API_KEY"))
    tavily_api_key: str | None = field(default_factory=lambda: _get("TAVILY_API_KEY"))
    huggingface_token: str | None = field(
        default_factory=lambda: _get("HUGGINGFACE_TOKEN")
    )
    n8n_webhook_token: str | None = field(
        default_factory=lambda: _get("N8N_WEBHOOK_TOKEN")
    )
    # Unlocks destructive actions (deleting documents). Unset = deletion is
    # disabled everywhere: the knowledge base is shared by every visitor of the
    # public demo, so the safe default is that nobody can wipe it.
    admin_password: str | None = field(default_factory=lambda: _get("ADMIN_PASSWORD"))

    # --- Tunables (safe defaults) ---
    qdrant_collection: str = field(
        default_factory=lambda: _get("QDRANT_COLLECTION", "lumina_docs")
    )
    embedding_model: str = field(
        default_factory=lambda: _get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    groq_model: str = field(
        default_factory=lambda: _get("GROQ_MODEL", "openai/gpt-oss-120b")
    )

    # --- Ingestion / retrieval defaults ---
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    max_upload_mb: int = 25
    # Drop retrieved chunks whose cosine similarity is below this. all-MiniLM-L6-v2
    # scores relevant passages ~0.3+; anything under this is noise that would
    # otherwise be fed to the LLM as if it were grounding.
    min_relevance_score: float = 0.2

    # Turns of prior conversation fed to the follow-up condenser and the answer
    # prompt. Retrieval embeds the question alone, so a bare follow-up ("what
    # about its limits?") must be rewritten against this history first.
    condense_history_turns: int = 6

    # --- Hybrid retrieval + reranking ---
    # Dense embeddings match meaning but miss literal terms (error codes, rare
    # names). Hybrid search runs a lexical branch alongside the dense one and
    # fuses the two rankings server-side with Reciprocal Rank Fusion.
    hybrid_search: bool = field(
        default_factory=lambda: _get_bool("HYBRID_SEARCH", True)
    )
    # Name of the sparse vector column in Qdrant. Collections created before
    # hybrid retrieval lack it, and Qdrant cannot add one in place — such
    # collections fall back to dense-only until migrated.
    sparse_vector_name: str = field(
        default_factory=lambda: _get("SPARSE_VECTOR_NAME", "lexical")
    )
    # A cross-encoder reads (query, chunk) together instead of comparing two
    # independent embeddings, so it ranks far better than either retrieval
    # branch — but it is too slow to run over the whole collection. Retrieve
    # this many candidates, rerank them, then keep top_k.
    rerank_enabled: bool = field(
        default_factory=lambda: _get_bool("RERANK_ENABLED", True)
    )
    rerank_model: str = field(
        default_factory=lambda: _get(
            "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )
    retrieval_candidates: int = 20
    # Reranked scores are relevance probabilities in [0, 1], a different scale
    # from cosine similarity. 0.0 keeps every candidate the reranker ordered.
    rerank_min_score: float = 0.0

    # --- Agent (Phase 2) ---
    web_search_results: int = 5
    agent_recursion_limit: int = 12
    # Groq's Llama models sometimes emit a malformed tool call (400
    # `tool_use_failed`); retry the LLM step this many times, perturbing the
    # temperature, before giving up.
    agent_tool_call_retries: int = 2

    # --- Workflow automation (Phase 3) ---
    digest_chunks_per_doc: int = 6  # chunks sampled per document when summarizing
    digest_max_docs: int = 25  # cap on documents included in a single digest

    def require(self, *names: str) -> None:
        """Raise ConfigError if any named secret attribute is unset.

        Call this at a feature's entry point so failures are explicit and early,
        with a clear message, instead of an opaque downstream API error.
        """
        missing = [n for n in names if not getattr(self, n, None)]
        if missing:
            env_names = {
                "groq_api_key": "GROQ_API_KEY",
                "qdrant_url": "QDRANT_URL",
                "qdrant_api_key": "QDRANT_API_KEY",
                "tavily_api_key": "TAVILY_API_KEY",
                "huggingface_token": "HUGGINGFACE_TOKEN",
                "n8n_webhook_token": "N8N_WEBHOOK_TOKEN",
                "admin_password": "ADMIN_PASSWORD",
            }
            pretty = ", ".join(env_names.get(n, n) for n in missing)
            raise ConfigError(
                f"Missing required configuration: {pretty}. "
                "Set it in your .env file (local) or host secrets."
            )


# Singleton imported across the app.
settings = Settings()
