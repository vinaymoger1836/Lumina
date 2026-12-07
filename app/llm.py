"""Shared Groq chat-model factory.

One place to construct the LLM so model name, retries, and key validation stay
consistent across the RAG pipeline and the agent. Import this instead of
instantiating ChatGroq directly.
"""

from __future__ import annotations

import groq
from langchain_groq import ChatGroq

from app.config import settings


def build_chat_model(temperature: float = 0.1) -> ChatGroq:
    """Return a configured Groq chat model, validating the API key first."""
    settings.require("groq_api_key")
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_retries=2,
    )


def _root_causes(exc: BaseException) -> list[BaseException]:
    """Return the exception and everything it was raised from, outermost first."""
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def describe_llm_failure(exc: BaseException, subject: str = "The language model") -> str:
    """Return a user-facing message that says whether retrying can help."""
    for cause in _root_causes(exc):
        if isinstance(cause, groq.AuthenticationError):
            return (
                f"{subject} is not configured correctly: the Groq API key was rejected "
                "(invalid or expired). Retrying won't help; the administrator needs "
                "to update GROQ_API_KEY."
            )
        if isinstance(cause, groq.RateLimitError):
            return f"{subject} is rate-limited right now. Please wait a minute and retry."
    return f"{subject} is currently unavailable. Please try again shortly."
