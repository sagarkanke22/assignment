# DocChat — Chat With Your Docs

A fullstack RAG application that lets you upload documents (PDF, TXT, Markdown, images) and ask questions about them in natural language. Answers are grounded strictly in the uploaded content, cite their sources, and include a faithfulness confidence score.

---

## Quick Setup

### Prerequisites
- Python 3.11+
- Node.js 18+
- An [Anthropic API key](https://console.anthropic.com/)
- *(Optional — for OCR on scanned PDFs/images)*: `sudo apt-get install tesseract-ocr tesseract-ocr-eng`

### One-command start (after creating `.env`)
```bash
echo "ANTHROPIC_API_KEY=your_key_here" > backend/.env
./start.sh
# App → http://localhost:5173   API → http://localhost:8000
```

### Manual start
```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Frontend (separate terminal)
cd frontend
npm install && npm run dev
```

### Docker
```bash
echo "ANTHROPIC_API_KEY=your_key_here" > .env
docker-compose up --build
# App → http://localhost:3000
```

### Run tests
```bash
cd backend
source .venv/bin/activate
pytest tests/ -v
```

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│                      Browser (React + Vite)                  │
│  DocumentUpload  ──►  SuggestedQuestions                     │
│  ChatPanel       ──►  ConfidenceBadge  ──►  SourceCard       │
└───────────────────────────┬──────────────────────────────────┘
                            │  REST / JSON  (Axios)
┌───────────────────────────▼──────────────────────────────────┐
│                    FastAPI Backend                            │
│                                                              │
│  POST /documents/upload                                      │
│    ├─ extract_text()    PyMuPDF + Tesseract OCR fallback      │
│    ├─ chunk_text()      auto strategy: semantic / markdown /  │
│    │                    recursive  (see Chunking section)     │
│    ├─ embed_texts()     sentence-transformers (local)         │
│    ├─ add_chunks() ───► ChromaDB  (vector store, cosine)      │
│    └─ add_to_index() ─► BM25 in-memory index                 │
│                                                              │
│  POST /chat/                                                 │
│    ├─ hybrid_search()   BM25 + semantic, fused via RRF        │
│    ├─ ask()         ──► Anthropic Claude API                  │
│    └─ validate()        faithfulness score + confidence       │
│                                                              │
│  GET  /health           uptime, config, vector store stats   │
│  POST /documents/suggest-questions    Claude-generated prompts│
└──────────────────────────────────────────────────────────────┘
         │                          │
  ChromaDB (disk)           BM25 (in-memory,
  vector embeddings         rebuilt from Chroma
                            on first query)
```

**Upload flow:** Text is extracted (with OCR for scanned pages/images), split by the auto-selected chunking strategy, embedded locally, and stored in ChromaDB. The BM25 index is updated in-memory simultaneously.

**Query flow:** The question is run through both a semantic (cosine ANN) and a keyword (BM25) search. Results are fused with Reciprocal Rank Fusion, then passed to Claude with a strict "answer only from context" system prompt. The response is validated for faithfulness before being returned.

---

## RAG & LLM Decisions

### Chunking — three strategies, auto-selected

| Strategy | Triggered for | How it works |
|---|---|---|
| **semantic** | PDFs, TXT *(default)* | Splits into sentences → embeds each → finds breakpoints where cosine distance spikes (topic shift) → merges between breakpoints. Threshold adapts to document variance. |
| **markdown** | `.md`, `.rst` | `MarkdownHeaderTextSplitter` preserves section hierarchy; large sections are sub-split |
| **recursive** | Short docs / fallback | `RecursiveCharacterTextSplitter` — chunk_size=1000, overlap=200 |

A final safety pass splits any chunk that exceeds 2× chunk_size. The strategy used is stored in each chunk's metadata and shown in the upload toast.

**Why not fixed-size only?** Fixed splits cut mid-sentence constantly. Semantic chunking respects topic boundaries, which means each chunk is self-contained — better for retrieval precision and for the LLM's ability to reason from it.

### Embedding Model
- **Choice**: `all-MiniLM-L6-v2` (sentence-transformers, runs entirely locally)
- **Why**: ~50ms/chunk inference, 384-dim embeddings, strong semantic accuracy for English, zero API cost. Anthropic has no embeddings API, so a local model was the correct choice to avoid a second vendor dependency.
- **Alternatives considered**: `text-embedding-3-small` (OpenAI — better accuracy, adds a dependency and cost), `all-mpnet-base-v2` (stronger but 3× slower — not worth it at this scale)

### Vector Database
- **Choice**: ChromaDB, cosine similarity, disk-persistent
- **Why**: Zero infrastructure overhead for a local/demo deployment. The cosine space is correct for normalised sentence embeddings (L2 magnitude is uninformative for semantic similarity).
- **Alternatives considered**: Qdrant (better for production multi-tenant), Pinecone (managed, API key required), pgvector (PostgreSQL extension — good for existing Postgres shops)

### LLM
- **Choice**: `claude-sonnet-4-6` via Anthropic SDK
- **Why**: Excellent instruction-following (critical for "stay on context" guardrails), large context window, strong citation behaviour. Produces structured answers well.

### Retrieval — Hybrid (Semantic + BM25 + RRF)

Pure semantic search misses exact-term matches: proper nouns, IDs, technical acronyms. Pure BM25 misses paraphrased or conceptually equivalent content. Hybrid gives both.

```
query ──► semantic search (ChromaDB ANN)  ──► ranked list A
      └─► keyword search  (BM25 Okapi)    ──► ranked list B
                                ↓
               Reciprocal Rank Fusion (k=60, α=0.7)
               score = α/(60+rank_A) + (1-α)/(60+rank_B)
                                ↓
                         top-k fused results
```

RRF was chosen over score normalisation because it requires no calibration and is robust to outliers in either ranking list.

### Prompt Engineering & Context Management
- System prompt forbids answering outside provided context and asks for source citation
- Retrieved chunks are formatted as numbered `[Source N — filename]` blocks
- Last 10 conversation turns are included as message history (bounded to stay within token budget)
- Context block is placed in the user turn (not the system prompt) so it participates in per-turn cache

### Guardrails

| Layer | What it does |
|---|---|
| Input validation | File type (allowlist), size (50 MB cap), empty-content check |
| Query validation | Empty query → 400, query > 2000 chars → 400 |
| Retrieval threshold | Chunks with similarity < 0.25 are dropped before LLM call |
| System prompt | Hard instruction: answer only from context, say so if not found |
| Non-answer detection | Regex patterns catch "I cannot find / not in context" responses |
| Faithfulness scorer | Embeds answer sentences, measures cosine similarity to sources — detects drift beyond context |

### Quality Controls
- **Confidence level** (`high / medium / low`): 50% faithfulness + 30% retrieval similarity + 20% hybrid coverage (% of sources found by both legs)
- **Per-source match badge**: `semantic + keyword` / `semantic only` / `keyword only` — shows users why each source was retrieved
- **Faithfulness score** (0–1): returned in the API response and shown as `"N% grounded"` in the UI

### Observability
- Structured JSON logging on every service layer: `ts`, `level`, `logger`, `msg` + typed fields (`latency_ms`, `input_tokens`, `faithfulness`, `confidence`, `flags`, …)
- `LoggingMiddleware` injects `X-Request-ID` and `X-Response-Time` headers on every response
- Enhanced `GET /health` endpoint: uptime, model config, total chunks indexed, collection count
- Swagger UI at `http://localhost:8000/docs` for live API exploration

---

## Key Technical Decisions

| Decision | Choice | Trade-off |
|---|---|---|
| Hybrid retrieval | BM25 + semantic + RRF | Better recall on exact terms; small latency overhead (~10ms) |
| Semantic chunking | Embedding-based breakpoints | Better chunk quality; requires embedding at index time |
| Local embeddings | sentence-transformers | No API cost or dependency; ~50ms/chunk on CPU |
| Persistent ChromaDB | On-disk (SQLite + HNSW) | Simple setup; not horizontally scalable |
| Output validation | Faithfulness score post-LLM | Catches hallucination drift; adds one embedding batch per response |
| OCR fallback | PyMuPDF + Tesseract | Handles scanned PDFs; requires system Tesseract install |
| FastAPI | Python | Best RAG ecosystem; async-native |
| React + Vite | TypeScript SPA | No SSR needed; strict TS catches errors early |

---

## Engineering Standards

**Followed:**
- Clean separation of concerns: `routes/` (HTTP), `services/` (domain logic), `models.py` (contracts)
- No hardcoded secrets — all config via `.env` + pydantic-settings
- Input validation at every system boundary (file upload, query, API responses)
- Containerised with Docker + docker-compose (ChromaDB data on a named volume)
- TypeScript strict mode on the frontend
- 37 automated tests: unit tests for document processor and output validator; integration tests for all API endpoints with isolated temp ChromaDB and mocked LLM
- Structured JSON logging throughout — every log line is machine-parseable

**Skipped (acknowledged):**
- Auth / multi-tenancy — all documents go into a single `default` collection; production would namespace by user/session
- Streaming responses — Claude supports SSE streaming; would improve perceived latency significantly
- Re-upload deduplication — uploading the same file twice creates duplicate chunks; a SHA-256 content hash check before indexing would fix this
- Frontend tests — Playwright/Vitest tests for upload and chat flows were deferred

---

## How I Used AI Tools

**Claude Code** (this CLI tool) was used throughout the build. My approach:

- **What I delegated to AI**: boilerplate (Dockerfiles, nginx config, TypeScript types, CSS layout), repetitive patterns (route handlers that follow a consistent shape), initial scaffolding of service files
- **What I reviewed line-by-line**: chunking and retrieval logic, the RRF implementation, the faithfulness scorer, the system prompt wording, the output validator regex patterns
- **What I wrote myself**: the architectural decisions and their justifications in this README, the system prompt, the confidence scoring formula and its weights

**Do's with AI coding assistants:**
- Give it precise context: "implement X using Y, not Z, because of constraint W"
- Review every generated file before moving on — AI writes plausible-looking bugs
- Use it to generate tests you then verify are actually testing the right thing
- Let it handle syntax; own the semantics

**Don'ts:**
- Don't accept generated README reasoning sections — they'll sound correct but won't reflect your actual trade-offs
- Don't skip reading the diff just because it compiled
- Don't let it choose the architecture — describe the architecture and let it implement it

---

## What I'd Do With More Time

1. **Streaming responses** — SSE endpoint + `EventSource` on the frontend so answers stream word-by-word
2. **Cross-encoder reranker** — `ms-marco-MiniLM` reranker after hybrid retrieval for better top-k precision
3. **Upload deduplication** — SHA-256 content hash in chunk metadata; skip re-indexing identical files
4. **Multi-collection workspaces** — namespace documents by project so users can switch context
5. **Async ingestion queue** — Celery + Redis worker for large PDF uploads (currently blocks the API request)
6. **OpenTelemetry tracing** — distributed traces across upload → embed → store → retrieve → LLM
7. **Playwright E2E tests** — automated browser tests for the upload and chat flows

---

## What Would Be Required to Productionize

### Scalability
- **Vector store**: Replace local ChromaDB with Qdrant Cloud or Pinecone for horizontal scaling and multi-tenancy. ChromaDB is single-node; it can't scale across multiple API instances.
- **Embedding workers**: Move `embed_texts()` to an async Celery queue backed by Redis. Today a large PDF blocks the API request for seconds.
- **Query caching**: Cache embeddings for repeated queries in Redis (TTL 1h). Identical questions on the same document set should not re-embed.
- **BM25 index**: Move to a persistent store (Elasticsearch or a Postgres FTS index) so it survives restarts and can be shared across API instances.

### Deployment on AWS
```
Route 53 → CloudFront → S3 (static React build)
                      → ALB → ECS Fargate (FastAPI, auto-scaling)
                                    │
                        ┌───────────┴────────────┐
                   Qdrant Cloud             ElastiCache Redis
                   (vector store)           (BM25 cache, session)
                        │
                 Secrets Manager (ANTHROPIC_API_KEY)
                 ECR (container images)
                 GitHub Actions CI/CD → ECR → ECS rolling deploy
```

### Auth & Multi-tenancy
- Cognito (or Auth0) for user authentication
- API Gateway JWT authoriser on every endpoint
- ChromaDB / Qdrant collections namespaced by `user_id`

### Observability
- CloudWatch Logs (structured JSON already emitted — zero change needed)
- AWS X-Ray for distributed tracing
- Grafana Cloud dashboard: p50/p99 LLM latency, retrieval hit rate, faithfulness score distribution, error rate
- PagerDuty alert on: p99 LLM latency > 5s, error rate > 1%, faithfulness score rolling average < 0.4
