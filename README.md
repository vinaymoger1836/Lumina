---
title: Lumina
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.58.0
app_file: ui/streamlit_app.py
pinned: false
short_description: RAG over your PDFs and URLs, with citations and an agent
---

# Lumina — AI Research & Knowledge Agent

> The block above is Hugging Face Spaces configuration. It is ignored by GitHub
> rendering and required by HF to launch the Streamlit app.

An end-to-end AI app: **RAG** over your own PDFs/URLs, an **agentic layer** (LangGraph
tool use), and **workflow automation** (n8n). Built entirely on free-tier tools.
## What it does

1. **RAG (Phase 1)** — upload PDFs or paste URLs, ask questions, get answers grounded
   in those documents with source citations. Retrieval is **hybrid** (dense embeddings
   fused with lexical BM25-style matching) and the shortlist is **reranked by a
   cross-encoder**, so exact terms like error codes and rare names are found as
   reliably as paraphrases. Follow-up questions work: each one is
   rewritten into a standalone query against the conversation before retrieval, so
   "what about its limitations?" resolves to what you were actually discussing.
   Retrieval can be scoped to specific documents. Manage the knowledge base directly
   from the sidebar: see every ingested document with its chunk count and, once
   unlocked with the admin password, delete any of them.
2. **Agentic layer (Phase 2)** — an "Agent Mode" that autonomously chooses between
   searching your documents, searching the web (Tavily), and summarizing, chaining
   steps with a LangGraph state machine.
3. **Workflow automation (Phase 3)** — n8n watches a Google Drive folder and
   auto-ingests new PDFs, and emails a daily digest of all documents via Gmail.
4. **Evaluation** — a golden question set scored on retrieval (hit rate, precision,
   MRR) and generation (faithfulness, answer relevance, correctness via LLM-as-judge),
   so quality changes are measured rather than eyeballed. See below.

## Architecture

```
                    ┌──────────────────────── Streamlit UI (HF Spaces) ────────────────────────┐
                    │   PDF/URL upload · RAG Q&A · Agent Mode                                   │
                    └───────────────────────────────────┬──────────────────────────────────────┘
                                                         │ HTTP
                    ┌────────────────────────── FastAPI (AWS EC2) ─────────────────────────────┐
   PyMuPDF ────────►│  /ingest · /ask · /agent/ask · /documents · /webhooks/{ingest,digest}    │
   safe URL fetch   │      │            │            │                                          │
                    │      ▼            ▼            ▼                                          │
                    │  chunk+embed   retrieve    LangGraph agent (search_docs/web_search/…)     │
                    └──────┼────────────┼────────────┼──────────────────────────────────────────┘
                           ▼            ▼            ▼
                     Qdrant Cloud   Qdrant      Groq (gpt-oss-120b) · Tavily
                    (dense + sparse vectors, RRF fusion → cross-encoder rerank)

   n8n (AWS EC2, Docker) ── Drive poll ──► POST /ingest/pdf ──► auto-ingest
                        └── cron 15:00 ──► POST /webhooks/digest ──► Gmail digest email
```

## Tech stack

| Layer | Tool | Notes |
|-------|------|-------|
| LLM | Groq API (`openai/gpt-oss-120b`, set via `GROQ_MODEL`) | Fast, generous free tier |
| Orchestration | LangChain + LangGraph | Chains + agent state machine |
| Vector DB | Qdrant Cloud | 1 GB free cluster, cosine ANN |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | 384-dim, runs locally |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reorders the retrieval shortlist |
| Web search | Tavily | Agent web-search tool |
| UI | Streamlit | Deployed on Hugging Face Spaces |
| Backend | FastAPI | RAG + agent + webhook endpoints |
| Automation | n8n (self-hosted) | Google Drive + Gmail workflows |
| Doc parsing | PyMuPDF · BeautifulSoup | PDF text extraction · HTML to readable text |
| Deploy | Hugging Face Spaces (UI) · AWS EC2 (API + n8n) | Docker Compose on one t3.micro |

## Deployment

- **UI** → Hugging Face Spaces (Streamlit SDK, free CPU tier).
- **API + n8n** → one AWS EC2 `t3.micro` running both via `docker-compose.yml`. The
  n8n UI is reached over an SSH tunnel so Google OAuth works on a `localhost` redirect
  (no domain/TLS needed). Full runbook: [`DEPLOY_AWS.md`](./DEPLOY_AWS.md); workflow
  import + credentials: [`n8n/README.md`](./n8n/README.md).

## Quick start (local)

```bash
# 1. Create + activate a virtual environment (Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
copy .env.example .env            # then fill in your API keys

# 4. Run the UI
streamlit run ui/streamlit_app.py

# (optional) run the API
uvicorn app.main:app --reload
```

## Hybrid retrieval and reranking

A query runs down two paths at once and the results are combined:

1. **Dense** — the query embedding is compared against chunk embeddings (cosine).
   Good at meaning and paraphrase, blind to exact strings.
2. **Lexical** — a sparse vector of the query's terms, one dimension per word.
   Good at error codes, version numbers and rare names that embeddings smooth away.
3. **Fusion** — Qdrant combines the two rankings server-side with Reciprocal Rank
   Fusion, in a single round trip.
4. **Reranking** — a cross-encoder reads the query and each shortlisted chunk
   *together* (rather than comparing two independently-computed vectors) and
   reorders them. Too slow to run over a collection; ideal over ~20 candidates.

The sparse vectors need no extra dependency and no API: terms are hashed with CRC32
(not Python's `hash()`, which is salted per process and would not survive a restart),
weighted by BM25 term-frequency saturation, and the IDF half is applied by Qdrant
itself via the sparse column's `Modifier.IDF` — a corpus-wide statistic no single
ingest call could compute.

Every stage degrades instead of failing: a collection without a sparse column falls
back to dense-only search, and an unreachable reranker leaves the fused order intact.

### Measured effect

Against the 12-case golden set (`eval/dataset.json`), natural-language questions:

| Config | Precision | MRR | Correctness @ `top_k=1` |
|--------|----------:|----:|------------------------:|
| Dense only | 0.900 | 0.958 | 0.818 |
| Hybrid, no rerank | — | — | 0.800 |
| **Hybrid + rerank** | **0.982** | **1.000** | **0.909** |

Two honest caveats. **Fusion on its own is not an improvement** — at `top_k=1` it scored
slightly *below* plain dense search, because RRF promotes keyword matches that nothing
then demotes; it needs the reranker to pay off. And with 12 cases the correctness
column moves in steps of ~0.09, so it is one case flipping, not a trend.

**Re-measured after switching the LLM to `openai/gpt-oss-120b` (2026-12-07):** hybrid +
rerank at `top_k=5` scored faithfulness, relevance and correctness 1.000 (precision
0.982, MRR 1.000); at `top_k=1`, correctness was **0.917**. Quality held through the
model swap. The table above is from the Llama 3.3 70B runs.

The clearer win is the one prose questions cannot show. Searching for a literal string
that appears verbatim in exactly one document, and checking whether the retrieved
chunk actually contains it:

| Probe | Dense only | Hybrid |
|-------|-----------|--------|
| `Mendeleev` | **0 chunks returned** | rank 1 |
| `ribulose bisphosphate` | miss | rank 1 |
| `115200 baud` | miss | rank 1 |
| `esptool` | miss | rank 1 |
| *(7 probes total)* | **3/7** | **7/7** |

`Mendeleev` is the case worth internalising: the corpus contains "the Russian chemist
Dmitri Mendeleev", but no chunk cleared the 0.2 cosine floor, so dense search returned
*nothing at all* for a name that is right there in the text.

### Migrating an existing collection

Qdrant cannot add a sparse vector to a collection after creation, so an existing
knowledge base has to be copied into one that declares both vectors. The chunk text
is already stored in the payload, so this re-encodes rather than re-ingests — no
re-embedding, no re-uploading of PDFs:

```bash
python scripts/migrate_hybrid.py --target lumina_docs_hybrid
# then set QDRANT_COLLECTION=lumina_docs_hybrid
```

The source collection is left untouched, so the switch is reversible.

### Configuration

| Variable | Default | Effect |
|----------|---------|--------|
| `HYBRID_SEARCH` | `true` | Fuse the lexical branch with the dense one |
| `RERANK_ENABLED` | `true` | Cross-encoder reranking of the shortlist |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker weights (~90 MB) |

Reranking adds a model download on first use and a few hundred milliseconds per
query; set `RERANK_ENABLED=false` on very constrained hosts.

## Evaluating retrieval quality

Copy [`eval/dataset.example.json`](./eval/dataset.example.json) to `eval/dataset.json`,
replace the cases with questions about documents you have ingested, then:

```bash
python scripts/run_eval.py --dataset eval/dataset.json --out eval/report.md
python scripts/run_eval.py --no-judge          # retrieval metrics only (no LLM calls)
```

Each case is a `question`, plus an optional `ground_truth` and the
`expected_sources` it should be answered from. Retrieval metrics are computed
arithmetically; faithfulness, relevance, and correctness are graded by the LLM at
temperature 0 against a fixed rubric. A case that fails is recorded and the run
continues, so one bad question never costs you the report.

Because the retrieval knobs are environment variables, one dataset can be replayed
across configurations to compare them:

```bash
HYBRID_SEARCH=false RERANK_ENABLED=false python scripts/run_eval.py --out eval/report_dense.md
HYBRID_SEARCH=true  RERANK_ENABLED=true  python scripts/run_eval.py --out eval/report_hybrid.md
```

Document-level metrics saturate quickly on a small corpus of unrelated documents —
every question's answer lives in an obviously different file. `--top-k 1` is the
sharper test: with a single chunk retrieved, the *correctness* score reflects
whether ranking put the one right chunk on top.

## Security

- **URL ingestion can't reach private networks.** Fetching a URL is a request made
  by the server on the user's behalf, and whatever it fetches becomes answerable
  through Q&A. So `app/rag/safe_fetch.py` checks every hop, redirects included:
  http(s) on standard ports only, no embedded credentials, and every address the
  host resolves to must be publicly routable. That blocks cloud metadata
  (`169.254.169.254`), `localhost` services such as n8n, and RFC 1918 ranges.
  Responses are capped at 5 MB and must be HTML or plain text.
- **Deleting documents needs the admin password.** The knowledge base is shared by
  everyone using the demo. Set `ADMIN_PASSWORD` to enable deletion: the UI shows a
  "🔒 Admin" unlock, and `DELETE /documents/...` needs an `X-Admin-Token` header.
  When it is unset, deletion is disabled everywhere.
- **Webhooks are token-authenticated** (`X-Webhook-Token`, constant-time compare).
- **Secrets only live in the environment.** A rejected Groq key is reported as a
  configuration problem rather than as "try again shortly".

## Configuration

All secrets are read from environment variables (`.env` locally). See
[`.env.example`](./.env.example) for the full list. **Never commit `.env`.**

## Project layout

| Path | Purpose |
|------|---------|
| `app/config.py` | Central settings + secret loading (the only place env vars are read) |
| `app/auth.py` | Admin-password check guarding destructive actions |
| `app/rag/safe_fetch.py` | Fetches URLs for ingestion, blocking private and internal addresses |
| `app/rag/` | Ingestion, retrieval, and the RAG answer pipeline |
| `app/agent/` | LangGraph agent + tools (Phase 2) |
| `app/workflows/` | n8n webhook receivers + digest generator (Phase 3) |
| `app/rag/sparse.py` | Lexical sparse vectors (CRC32-hashed terms, BM25 weights) |
| `app/rag/rerank.py` | Cross-encoder reranking of retrieval candidates |
| `app/eval/` | Golden-set evaluation: dataset, metrics, judge, runner |
| `scripts/run_eval.py` | CLI to run the evaluation and write a Markdown report |
| `scripts/migrate_hybrid.py` | CLI to copy a collection into a hybrid-capable one |
| `ui/streamlit_app.py` | Streamlit frontend |
| `n8n/workflows/` | Exported n8n workflow JSON (Drive auto-ingest, daily digest) |
| `DEPLOY_AWS.md` | AWS EC2 deployment runbook |
| `tests/` | pytest suite |
