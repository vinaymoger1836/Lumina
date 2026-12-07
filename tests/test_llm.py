"""Tests for the shared LLM helpers' user-facing failure messages."""

from __future__ import annotations

import groq
import httpx

from app.llm import describe_llm_failure


def _groq_error(cls: type[groq.APIStatusError], status: int) -> groq.APIStatusError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return cls("boom", response=response, body=None)


def _wrapped(inner: BaseException) -> RuntimeError:
    """Wrap `inner` the way LangChain/LangGraph re-raise provider errors."""
    try:
        raise inner
    except BaseException as exc:  # noqa: BLE001 - building a chained exception
        try:
            raise RuntimeError("wrapper") from exc
        except RuntimeError as outer:
            return outer


def test_expired_key_says_retrying_wont_help() -> None:
    msg = describe_llm_failure(_wrapped(_groq_error(groq.AuthenticationError, 401)))
    assert "API key was rejected" in msg
    assert "try again" not in msg.lower()


def test_rate_limit_asks_to_wait() -> None:
    msg = describe_llm_failure(_groq_error(groq.RateLimitError, 429), "The agent")
    assert msg.startswith("The agent is rate-limited")


def test_unknown_error_is_generic() -> None:
    assert "currently unavailable" in describe_llm_failure(ValueError("x"))
