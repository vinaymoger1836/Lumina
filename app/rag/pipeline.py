"""RAG answer pipeline: retrieve -> build grounded prompt -> Groq LLM -> answer."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import settings
from app.llm import build_chat_model
from app.rag.retriever import RetrievedChunk, search

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are Lumina, a careful research assistant. Answer the user's question "
    "using ONLY the provided context. If the context does not contain the answer, "
    "say you don't know based on the available documents — do not invent facts. "
    "Cite the sources you used by their bracketed numbers, e.g. [1], [2]."
)

_CONDENSE_PROMPT = (
    "Rewrite the user's follow-up question into a standalone search query that "
    "makes sense without the conversation. Resolve pronouns and implicit "
    "references using the conversation. If the question already stands alone, "
    "return it unchanged. Reply with the query text only — no preamble, no quotes."
)

# A rewrite longer than this means the model explained itself instead of
# answering; fall back to the raw question rather than embedding an essay.
_MAX_CONDENSED_CHARS = 400


_NO_DOCS_MESSAGE = (
    "No documents have been ingested yet, so I can't answer from sources. "
    "Upload a PDF or add a URL first."
)


@dataclass(frozen=True)
class ChatTurn:
    """One prior turn of the conversation, used to resolve follow-up questions."""

    role: str  # 'user' or 'assistant'
    content: str


@dataclass(frozen=True)
class Answer:
    """An LLM answer plus the chunks that grounded it."""

    text: str
    sources: list[RetrievedChunk]


def _build_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a numbered context block for the prompt."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] (source: {c.citation()})\n{c.text}")
    return "\n\n".join(blocks)


def _recent(history: Sequence[ChatTurn] | None) -> list[ChatTurn]:
    """Return the last few conversation turns, per `condense_history_turns`."""
    turns = list(history or [])
    limit = settings.condense_history_turns
    return turns[-limit:] if limit > 0 else []


def _build_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: Sequence[ChatTurn] | None = None,
) -> list:
    """Assemble the system + prior-turn + grounded-user messages for a question."""
    context = _build_context(chunks)
    messages: list = [SystemMessage(content=_SYSTEM_PROMPT)]
    for turn in _recent(history):
        if turn.role == "user":
            messages.append(HumanMessage(content=turn.content))
        else:
            messages.append(AIMessage(content=turn.content))
    messages.append(
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")
    )
    return messages


def _llm(temperature: float = 0.1) -> ChatGroq:
    """Construct the Groq chat model, validating the API key first."""
    return build_chat_model(temperature=temperature)


def condense_question(question: str, history: Sequence[ChatTurn] | None = None) -> str:
    """Rewrite a follow-up question into a standalone query using the conversation.

    Retrieval embeds the query on its own, so a bare follow-up ("what about its
    limitations?") would embed to nothing useful. Falls back to the original
    question whenever the rewrite fails or looks implausible — a weaker query is
    better than failing the whole answer.
    """
    turns = _recent(history)
    if not turns:
        return question

    transcript = "\n".join(f"{t.role}: {t.content}" for t in turns)
    messages = [
        SystemMessage(content=_CONDENSE_PROMPT),
        HumanMessage(
            content=(
                f"Conversation:\n{transcript}\n\n"
                f"Follow-up: {question}\n\nStandalone query:"
            )
        ),
    ]
    try:
        response = _llm(temperature=0.0).invoke(messages)
    except Exception as exc:  # noqa: BLE001 - condensing is best-effort
        logger.warning("Question condensing failed; using the raw question: %s", exc)
        return question

    content = response.content if isinstance(response.content, str) else ""
    rewritten = content.strip().strip('"').strip()
    if not rewritten or len(rewritten) > _MAX_CONDENSED_CHARS:
        logger.warning("Discarding implausible condensed query; using the raw question")
        return question
    if rewritten != question:
        logger.info("Condensed a follow-up into a standalone query")
    return rewritten


def answer_question(
    question: str,
    top_k: int | None = None,
    sources: Sequence[str] | None = None,
    history: Sequence[ChatTurn] | None = None,
) -> Answer:
    """Answer a question grounded in the ingested documents."""
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    query = condense_question(question, history)
    chunks = search(query, top_k=top_k, sources=sources)
    if not chunks:
        return Answer(text=_NO_DOCS_MESSAGE, sources=[])

    messages = _build_messages(question, chunks, history)

    try:
        response = _llm().invoke(messages)
    except Exception as exc:
        logger.error("Groq LLM call failed: %s", exc)
        raise RuntimeError(
            "The language model is currently unavailable. Please try again shortly."
        ) from exc

    text = response.content if isinstance(response.content, str) else str(response.content)
    return Answer(text=text.strip(), sources=chunks)


def stream_answer(
    question: str,
    top_k: int | None = None,
    sources: Sequence[str] | None = None,
    history: Sequence[ChatTurn] | None = None,
) -> tuple[list[RetrievedChunk], Iterator[str]]:
    """Answer a question, streaming the LLM's text back token by token.

    Retrieval happens eagerly so the sources are known before the first token;
    the returned iterator yields answer text deltas as Groq produces them. Any
    ConfigError from key validation is raised here (before streaming begins).
    """
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    query = condense_question(question, history)
    chunks = search(query, top_k=top_k, sources=sources)
    if not chunks:
        return [], iter([_NO_DOCS_MESSAGE])

    messages = _build_messages(question, chunks, history)
    llm = _llm()  # validates the key up front, before we start streaming

    def _tokens() -> Iterator[str]:
        try:
            for part in llm.stream(messages):
                content = part.content
                if isinstance(content, str) and content:
                    yield content
        except Exception as exc:
            logger.error("Groq LLM stream failed: %s", exc)
            raise RuntimeError(
                "The language model is currently unavailable. Please try again shortly."
            ) from exc

    return chunks, _tokens()
