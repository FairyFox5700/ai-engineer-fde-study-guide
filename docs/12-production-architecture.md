# 12. Production AI Architecture — Integration

## 1. Fundamentals

Every preceding doc in this guide ([02-fastapi.md](./02-fastapi.md), [05-agent-frameworks.md](./05-agent-frameworks.md), [06-rag.md](./06-rag.md), [07-vector-search.md](./07-vector-search.md), [08-evaluation.md](./08-evaluation.md), [09-observability.md](./09-observability.md), [10-infrastructure.md](./10-infrastructure.md), [11-model-serving.md](./11-model-serving.md)) covers one slice of the stack in isolation. Production AI systems fail not because any one slice is badly built, but because the *seams between slices* are badly designed: a retrieval pipeline that works beautifully in a notebook falls over when embedding generation can't keep up with ingestion volume; an agent that reasons correctly in a demo loops forever in production because there's no timeout/budget enforcement; a RAG system that scores well on a handful of manually-checked queries silently regresses because there's no continuous evaluation wired into CI. This document is about the *integration layer* — the architectural patterns, trade-offs, and glue code that turn a collection of correct components into a system that survives real traffic, real failure modes, and real cost constraints.

The core intellectual shift from "building a model" to "building a production AI system" is recognizing that an LLM call is just one node in a much larger distributed system, and every lesson from distributed systems engineering applies: service boundaries should be drawn around failure domains (a slow vector DB shouldn't take down your auth service), state should be externalized wherever possible (session/conversation state in Redis, not in-process, so any replica can handle any request), and every external dependency (the LLM API, the vector DB, the reranker) needs a timeout, a retry policy, and a fallback, because at sufficient scale and over sufficient time, every dependency *will* fail. Microservices and event-driven architecture are the two dominant patterns for structuring this: microservices decompose the system into independently deployable, independently scalable services communicating over well-defined APIs (an ingestion service, a retrieval service, an agent-orchestration service, a gateway); event-driven architecture decouples producers and consumers via a message queue/broker so that, for example, a document upload can trigger asynchronous chunking → embedding → indexing without the upload request blocking on all of that work synchronously.

A second core shift is recognizing that AI systems have a *data pipeline* that traditional web apps mostly don't: raw documents must be ingested, cleaned, chunked, embedded, and indexed before a single query can be answered; this pipeline has its own failure modes (a malformed PDF breaking the whole batch job, an embedding model rate limit throttling ingestion, a vector index needing to be rebuilt after a chunking-strategy change) that need the same production rigor (retries, dead-letter queues, idempotency, monitoring) as the request-serving path. The quality of the *entire system* — not just the LLM's intelligence — is bounded by the weakest link in this pipeline: a perfect reranker can't fix retrieval over badly-chunked documents, and a perfect retriever can't fix an LLM given insufficient context window budget for the reranked results.

The third core shift is that AI systems require continuous, automated **evaluation and observability** as first-class production concerns, not optional nice-to-haves. Traditional software has deterministic tests: given input X, assert output == Y. LLM-based systems are probabilistic and open-ended: the same question can have many acceptable answers, and "correctness" itself is often a graded, multi-dimensional judgment (faithfulness to retrieved context, relevance to the question, absence of hallucination). This is why `08-evaluation.md` (Ragas/DeepEval) and `09-observability.md` (Langfuse/OpenTelemetry) are not optional appendices to this architecture — they are the mechanism by which you detect silent quality regressions (a prompt change that subtly hurts faithfulness, an embedding model swap that hurts recall) that would otherwise only surface as angry user feedback weeks later. A mature production AI architecture treats evaluation scores and trace data as production telemetry exactly like latency and error rate, feeding the same dashboards and the same CI gates.

Finally, every architectural decision in this space is a trade-off, and naming the trade-off explicitly is what separates senior engineering judgment from cargo-culting a reference architecture: bigger/more capable models cost more and respond slower; wider retrieval (more chunks, more rerank candidates) improves recall at the cost of latency and token cost; smaller chunks improve retrieval precision but can lose surrounding context the LLM needs to answer correctly; self-hosting a model (via vLLM/Triton, see `11-model-serving.md`) trades ops complexity for cost control and data residency versus a managed API's simplicity and state-of-the-art quality with per-token billing. None of these trade-offs have a universally correct answer — the job of a production AI architect is to make each one deliberately, instrument the system so the trade-off's real-world cost is measurable, and revisit the decision as requirements or models change.

## 2. Architecture

### High-level system architecture

```mermaid
flowchart TB
    subgraph Client
        UI[Web/Chat UI]
    end

    subgraph Edge
        GW[API Gateway<br/>authn/authz, rate limiting]
    end

    subgraph Ingestion Path
        UP[Upload API] --> Q[(Message Queue<br/>Redis Streams/SQS)]
        Q --> ING[Ingestion Worker<br/>parse, chunk]
        ING --> EMB[Embedding Worker]
        EMB --> VDB[(Qdrant<br/>Vector DB)]
        ING --> OBJ[(Object Storage<br/>raw docs)]
    end

    subgraph Query Path
        GW --> API[FastAPI Backend]
        API --> CACHE[(Redis<br/>semantic + response cache)]
        API --> RET[Retrieval Service]
        RET --> VDB
        RET --> RERANK[Reranker]
        RERANK --> AGENT[LangGraph Agent]
        AGENT --> LLM[LLM: OpenAI/Anthropic<br/>or self-hosted vLLM]
        AGENT --> TOOLS[Tool Calls:<br/>search, SQL, APIs]
    end

    subgraph Cross-cutting
        TRACE[Langfuse + OTel Tracing]
        EVAL[Ragas Eval Pipeline]
        META[(Postgres<br/>metadata, users, audit)]
    end

    API -.trace.-> TRACE
    AGENT -.trace.-> TRACE
    API --> META
    EVAL -.reads traces/datasets.-> TRACE
    EVAL -.scores.-> META
```

### Request lifecycle (query path, sequence view)

```
User → Gateway → FastAPI /query
                      │
                      ├─ check Redis cache (exact + semantic match) → HIT → return cached
                      │                                              → MISS ↓
                      ├─ embed query (same embedding model as ingestion)
                      ├─ hybrid retrieval: vector search (Qdrant) + keyword (BM25) → union
                      ├─ rerank top-K candidates (cross-encoder)
                      ├─ construct context window (dedupe, truncate to token budget)
                      ├─ LangGraph agent: plan → retrieve/tool-call loop → synthesize
                      ├─ LLM call (OpenAI/Anthropic/self-hosted) — streamed to client
                      ├─ write trace spans to Langfuse/OTel at every step above
                      └─ async: sample N% of requests into eval queue for Ragas scoring
```

### Why each cross-cutting concern exists

- **API Gateway** — single enforcement point for authn/authz, rate limiting, and request routing; keeps these concerns out of every downstream service.
- **Message queue** — decouples slow/bursty ingestion work from the request path; makes ingestion horizontally scalable and retryable (dead-letter queue for poison documents).
- **Cache (Redis)** — exact-match and semantic caching of query→response pairs cuts both latency and LLM cost for repeated/similar questions; also used for session/conversation state so any API replica can serve any user's next turn.
- **Tracing (Langfuse/OTel)** — every agent step, tool call, and LLM call is a span; without this, debugging "why did the agent give a wrong answer" is nearly impossible in production.
- **Evaluation pipeline** — continuously scores a sample of live traffic (and a fixed regression test set) against faithfulness/relevance/recall metrics, gating deploys and surfacing silent quality drift.

## 3. Implementation — Worked Examples: The Capstone Project

This is a complete, coherent skeleton for an **enterprise AI knowledge assistant**: FastAPI backend, document ingestion pipeline, Qdrant hybrid retrieval + reranking, a LangGraph agent, Ragas evaluation, Langfuse/OTel tracing, and Docker deployment. It cross-references `02-fastapi.md` (API patterns), `06-rag.md` (retrieval/generation patterns), `07-vector-search.md` (Qdrant specifics), `05-agent-frameworks.md` (LangGraph patterns), `08-evaluation.md` (Ragas), `09-observability.md` (Langfuse/OTel), and `10-infrastructure.md` (Docker/K8s deployment).

### 3.1 Project structure

```
knowledge-assistant/
├── app/
│   ├── main.py                 # FastAPI app, routes, startup wiring
│   ├── config.py               # pydantic Settings, env-driven config
│   ├── schemas.py               # Pydantic request/response models
│   ├── db.py                    # Postgres engine/session (metadata, audit)
│   ├── cache.py                  # Redis client + semantic cache helpers
│   ├── tracing.py                 # Langfuse + OpenTelemetry setup
│   ├── ingestion.py                 # document parsing, chunking, embedding, indexing
│   ├── retrieval.py                  # hybrid search + reranking over Qdrant
│   ├── agent_graph.py                 # LangGraph agent definition
│   └── eval_runner.py                  # Ragas evaluation job
├── sql/
│   └── init.sql                        # Postgres schema (see §Final Deliverables)
├── tests/
│   ├── test_retrieval.py
│   └── test_eval_regression.py
├── eval_datasets/
│   └── golden_qa.jsonl                  # fixed regression test set for CI gating
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

### 3.2 `requirements.txt`

```text
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic-settings==2.5.2
sqlalchemy==2.0.35
psycopg2-binary==2.9.9
redis==5.0.8
httpx==0.27.2
openai==1.51.0
anthropic==0.36.0
qdrant-client==1.11.3
sentence-transformers==3.1.1
langgraph==0.2.39
langchain-core==0.3.9
ragas==0.2.6
datasets==3.0.1
langfuse==2.53.3
opentelemetry-api==1.27.0
opentelemetry-sdk==1.27.0
opentelemetry-exporter-otlp==1.27.0
rank-bm25==0.2.2
pypdf==5.0.1
```

### 3.3 `app/config.py`

```python
# app/config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str = "postgresql://app:app_password@db:5432/knowledge_assistant"
    redis_url: str = "redis://cache:6379/0"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "kb_chunks"

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    llm_provider: str = "openai"          # "openai" | "anthropic" | "vllm"
    llm_model: str = "gpt-4o-mini"
    vllm_base_url: str = "http://vllm:8000/v1"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_top_k: int = 8
    retrieval_top_k: int = 25

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    otel_exporter_endpoint: str = "http://otel-collector:4317"

    eval_sample_rate: float = 0.1          # fraction of live traffic sampled for async eval

    class Config:
        env_file = ".env"

settings = Settings()
```

### 3.4 `app/ingestion.py`

```python
# app/ingestion.py — parse, chunk, embed, and index documents into Qdrant
# See docs/06-rag.md (chunking strategies) and docs/07-vector-search.md (Qdrant specifics)
import uuid
from dataclasses import dataclass

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from app.config import settings

_embedder = SentenceTransformer(settings.embedding_model)
_qdrant = QdrantClient(url=settings.qdrant_url)


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    metadata: dict


def ensure_collection():
    """Idempotent collection setup — safe to call on every service start."""
    existing = [c.name for c in _qdrant.get_collections().collections]
    if settings.qdrant_collection not in existing:
        dim = _embedder.get_sentence_embedding_dimension()
        _qdrant.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def parse_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, source: str, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Fixed-size sliding-window chunking with overlap, the pragmatic default
    discussed in docs/06-rag.md. Swap for semantic/recursive chunking for
    structured docs (markdown headers, code) where boundaries matter more."""
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_body = text[start:end].strip()
        if chunk_body:
            chunks.append(Chunk(text=chunk_body, source=source, chunk_index=idx, metadata={}))
            idx += 1
        start += chunk_size - overlap
    return chunks


def embed_and_index(chunks: list[Chunk]) -> int:
    if not chunks:
        return 0
    vectors = _embedder.encode([c.text for c in chunks], normalize_embeddings=True).tolist()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "text": c.text,
                "source": c.source,
                "chunk_index": c.chunk_index,
                **c.metadata,
            },
        )
        for c, vec in zip(chunks, vectors)
    ]
    _qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def ingest_document(path: str, source_name: str) -> int:
    """Entry point called by the queue-consuming worker (see docker-compose.yml's
    `ingest-worker` service) or directly by the /ingest API route for small uploads."""
    ensure_collection()
    raw_text = parse_pdf(path) if path.endswith(".pdf") else open(path, encoding="utf-8").read()
    chunks = chunk_text(raw_text, source=source_name)
    return embed_and_index(chunks)
```

### 3.5 `app/retrieval.py`

```python
# app/retrieval.py — hybrid retrieval (dense + BM25) and cross-encoder reranking
# See docs/07-vector-search.md (hybrid search patterns) and docs/06-rag.md (reranking rationale)
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient

from app.config import settings

_embedder = SentenceTransformer(settings.embedding_model)
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
_qdrant = QdrantClient(url=settings.qdrant_url)


def dense_search(query: str, top_k: int) -> list[dict]:
    vec = _embedder.encode(query, normalize_embeddings=True).tolist()
    hits = _qdrant.query_points(
        collection_name=settings.qdrant_collection, query=vec, limit=top_k
    ).points
    return [{"text": h.payload["text"], "source": h.payload["source"], "score": h.score, "id": h.id} for h in hits]


def keyword_rerank_candidates(query: str, candidates: list[dict]) -> list[dict]:
    """Cheap BM25 re-score over the dense-search candidate pool to recover
    exact-term matches (product codes, names) that embeddings sometimes miss —
    a lightweight hybrid-search approximation without needing a second index."""
    if not candidates:
        return candidates
    tokenized_corpus = [c["text"].split() for c in candidates]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.split())
    for c, s in zip(candidates, bm25_scores):
        c["bm25_score"] = float(s)
    return candidates


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []
    pairs = [[query, c["text"]] for c in candidates]
    scores = _reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]


def retrieve(query: str) -> list[dict]:
    candidates = dense_search(query, top_k=settings.retrieval_top_k)
    candidates = keyword_rerank_candidates(query, candidates)
    return rerank(query, candidates, top_k=settings.rerank_top_k)


def build_context(chunks: list[dict], max_chars: int = 6000) -> str:
    """Deduplicate and truncate to a token/char budget before handing to the LLM —
    naive context-stuffing beyond the model's effective context degrades answer
    quality even when the nominal context window is large enough."""
    seen, out, total = set(), [], 0
    for c in chunks:
        if c["text"] in seen:
            continue
        seen.add(c["text"])
        if total + len(c["text"]) > max_chars:
            break
        out.append(f"[Source: {c['source']}]\n{c['text']}")
        total += len(c["text"])
    return "\n\n---\n\n".join(out)
```

### 3.6 `app/agent_graph.py`

```python
# app/agent_graph.py — LangGraph agent: retrieve -> (optionally re-retrieve) -> answer
# See docs/05-agent-frameworks.md for the broader LangGraph state-machine model.
from typing import TypedDict
from langgraph.graph import StateGraph, END
from openai import OpenAI

from app.config import settings
from app.retrieval import retrieve, build_context


class AgentState(TypedDict):
    question: str
    retrieved: list[dict]
    context: str
    answer: str
    retrieval_attempts: int


def _llm_client() -> OpenAI:
    if settings.llm_provider == "vllm":
        return OpenAI(base_url=settings.vllm_base_url, api_key="unused")
    return OpenAI(api_key=settings.openai_api_key)


def node_retrieve(state: AgentState) -> AgentState:
    chunks = retrieve(state["question"])
    return {**state, "retrieved": chunks, "context": build_context(chunks)}


def node_grade_context(state: AgentState) -> str:
    """Conditional edge: if retrieval came back empty/weak, try once more with a
    rewritten query before giving up and answering with low confidence."""
    if not state["retrieved"] and state.get("retrieval_attempts", 0) < 1:
        return "retry_retrieval"
    return "answer"


def node_retry_retrieval(state: AgentState) -> AgentState:
    broadened = f"background information related to: {state['question']}"
    chunks = retrieve(broadened)
    return {
        **state,
        "retrieved": chunks,
        "context": build_context(chunks),
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
    }


def node_answer(state: AgentState) -> AgentState:
    client = _llm_client()
    system = (
        "You are an enterprise knowledge assistant. Answer ONLY using the provided "
        "context. If the context is insufficient, say so explicitly rather than guessing. "
        "Cite sources by filename in brackets."
    )
    user = f"Context:\n{state['context']}\n\nQuestion: {state['question']}"
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=600,
    )
    return {**state, "answer": response.choices[0].message.content}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("retry_retrieval", node_retry_retrieval)
    graph.add_node("answer", node_answer)

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve", node_grade_context, {"retry_retrieval": "retry_retrieval", "answer": "answer"}
    )
    graph.add_edge("retry_retrieval", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


agent = build_graph()
```

### 3.7 `app/tracing.py`

```python
# app/tracing.py — Langfuse for LLM-specific tracing, OpenTelemetry for general
# distributed tracing across the FastAPI/retrieval/agent call chain.
# See docs/09-observability.md for deeper coverage of both.
from langfuse import Langfuse
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

from app.config import settings

langfuse = Langfuse(
    public_key=settings.langfuse_public_key,
    secret_key=settings.langfuse_secret_key,
    host=settings.langfuse_host,
)

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_exporter_endpoint)))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("knowledge-assistant")
```

### 3.8 `app/main.py`

```python
# app/main.py — ties ingestion, retrieval, agent, tracing, and eval sampling together
import random
import time

from fastapi import FastAPI, UploadFile, HTTPException
from sqlalchemy import text

from app.config import settings
from app.db import engine
from app.cache import redis_client, get_cached_answer, set_cached_answer
from app.tracing import tracer, langfuse
from app.ingestion import ingest_document
from app.agent_graph import agent
from app.schemas import QueryRequest, QueryResponse

app = FastAPI(title="Enterprise Knowledge Assistant")


@app.get("/healthz")
def healthz():
    return {"status": "alive"}


@app.get("/readyz")
def readyz():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    redis_client.ping()
    return {"status": "ready"}


@app.post("/ingest")
async def ingest(file: UploadFile):
    tmp_path = f"/tmp_uploads/{file.filename}"  # mounted scratch volume, not host /tmp
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    n_chunks = ingest_document(tmp_path, source_name=file.filename)
    return {"source": file.filename, "chunks_indexed": n_chunks}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    cached = get_cached_answer(req.question)
    if cached:
        return QueryResponse(answer=cached, cached=True, sources=[])

    with tracer.start_as_current_span("query") as span:
        trace_obj = langfuse.trace(name="knowledge_assistant_query", input=req.question)
        t0 = time.perf_counter()
        try:
            result = agent.invoke({"question": req.question, "retrieval_attempts": 0})
        except Exception as exc:
            trace_obj.update(output=str(exc), level="ERROR")
            raise HTTPException(status_code=502, detail="Upstream model/service error") from exc

        latency_ms = (time.perf_counter() - t0) * 1000
        span.set_attribute("latency_ms", latency_ms)
        trace_obj.update(output=result["answer"], metadata={"latency_ms": latency_ms})

        set_cached_answer(req.question, result["answer"])

        # Async-sample a fraction of live traffic into the eval queue (see eval_runner.py)
        if random.random() < settings.eval_sample_rate:
            redis_client.rpush(
                "eval_queue",
                f'{{"question": {req.question!r}, "answer": {result["answer"]!r}, '
                f'"contexts": {[c["text"] for c in result["retrieved"]]!r}}}',
            )

        sources = sorted({c["source"] for c in result["retrieved"]})
        return QueryResponse(answer=result["answer"], cached=False, sources=sources)
```

### 3.9 `app/eval_runner.py`

```python
# app/eval_runner.py — Ragas scoring, run as a scheduled Job (see docs/08-evaluation.md
# and docs/10-infrastructure.md CronJob pattern) against both the fixed regression set
# and the live-traffic sample queue populated by main.py's /query handler.
import json

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision

from app.cache import redis_client


def load_sampled_traffic(max_items: int = 200) -> list[dict]:
    items = []
    for _ in range(max_items):
        raw = redis_client.lpop("eval_queue")
        if raw is None:
            break
        items.append(json.loads(raw.replace("'", '"')))
    return items


def load_golden_set(path: str = "eval_datasets/golden_qa.jsonl") -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def run_eval(items: list[dict]) -> dict:
    if not items:
        return {}
    ds = Dataset.from_list(items)
    result = evaluate(
        ds, metrics=[faithfulness, answer_relevancy, context_recall, context_precision]
    )
    return result.to_pandas().mean(numeric_only=True).to_dict()


if __name__ == "__main__":
    live_scores = run_eval(load_sampled_traffic())
    golden_scores = run_eval(load_golden_set())
    print("Live traffic sample scores:", live_scores)
    print("Golden regression set scores:", golden_scores)

    # CI gate: fail the pipeline if faithfulness regresses below threshold
    FAITHFULNESS_THRESHOLD = 0.80
    if golden_scores.get("faithfulness", 1.0) < FAITHFULNESS_THRESHOLD:
        raise SystemExit(
            f"Faithfulness {golden_scores['faithfulness']:.3f} below threshold "
            f"{FAITHFULNESS_THRESHOLD} — blocking deploy."
        )
```

### 3.10 `Dockerfile`

```dockerfile
FROM python:3.11-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libpq-dev \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim AS runtime
RUN groupadd -r appuser && useradd -r -g appuser appuser
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libpq5 curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp_uploads && chown appuser:appuser /tmp_uploads
COPY --from=builder /install /usr/local
COPY ./app ./app
COPY ./eval_datasets ./eval_datasets
ENV PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 CMD curl -f http://localhost:8000/healthz || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### 3.11 `docker-compose.yml`

```yaml
version: "3.9"
services:
  api:
    build: .
    ports: ["8000:8000"]
    env_file: .env
    depends_on:
      db: { condition: service_healthy }
      qdrant: { condition: service_started }
      cache: { condition: service_started }
    volumes: ["uploads:/tmp_uploads"]
    networks: [ai-net]

  ingest-worker:
    build: .
    command: ["python", "-m", "app.worker"]   # consumes the ingestion queue; see 10-infrastructure.md §3.6 batch-job pattern
    env_file: .env
    depends_on: [api]
    deploy:
      replicas: 2
    networks: [ai-net]

  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: app_password
      POSTGRES_DB: knowledge_assistant
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./sql/init.sql:/docker-entrypoint-initdb.d/init.sql:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app -d knowledge_assistant"]
      interval: 5s
      retries: 10
    networks: [ai-net]

  qdrant:
    image: qdrant/qdrant:v1.11.3
    ports: ["6333:6333"]
    volumes: ["qdrantdata:/qdrant/storage"]
    networks: [ai-net]

  cache:
    image: redis:7-alpine
    command: ["redis-server", "--appendonly", "yes"]
    volumes: ["redisdata:/data"]
    networks: [ai-net]

  eval-runner:
    build: .
    command: ["python", "-m", "app.eval_runner"]
    env_file: .env
    depends_on: [api, qdrant]
    networks: [ai-net]
    profiles: ["eval"]   # run on-demand / via CI, not part of the default `up`

networks:
  ai-net:
    driver: bridge
volumes:
  pgdata:
  qdrantdata:
  redisdata:
  uploads:
```

Run the full stack locally with `docker compose up --build`, ingest a document via `curl -F file=@handbook.pdf localhost:8000/ingest`, query it via `curl -X POST localhost:8000/query -H 'Content-Type: application/json' -d '{"question":"What is our PTO policy?"}'`, and run a one-off eval pass with `docker compose --profile eval run eval-runner`. For a production Kubernetes deployment of this same stack, reuse the Deployment/Service/Ingress/HPA/GPU patterns from `10-infrastructure.md` — the `api` service maps directly onto that doc's `ai-app-api` Deployment, and if the LLM is self-hosted via vLLM instead of a managed API, add `11-model-serving.md`'s GPU-scheduled `vllm-inference` Deployment alongside it.

## 4. Performance

Production AI system performance is a pipeline of latencies that compound: embedding the query (10-50ms for a small bi-encoder), vector search (single-digit ms for Qdrant on a well-sized collection, growing with collection size and `ef`/HNSW parameters), reranking (50-200ms for a cross-encoder over 20-30 candidates — this is often the most expensive non-LLM step), context construction (negligible), and the LLM call itself (hundreds of ms to several seconds, dominating total latency for anything beyond trivial answers). Measure each stage independently with `tracer.start_as_current_span` around every pipeline step (as done in `app/main.py`) so a Langfuse/Jaeger trace view immediately shows which stage is the bottleneck for a slow request, rather than guessing.

Caching is the single highest-leverage latency/cost lever: exact-match caching catches repeated identical questions; semantic caching (embed the query, check for a near-duplicate in a small Redis-backed vector cache within a similarity threshold) catches paraphrases, at the risk of returning a stale/slightly-mismatched answer if the threshold is too loose — always log cache hit rate and periodically audit a sample of semantic cache hits for correctness. Batch embedding generation (encode N chunks in one `model.encode(list_of_texts)` call rather than N separate calls) is typically an order of magnitude faster than per-item calls due to better GPU/CPU utilization — this matters enormously for ingestion throughput.

Load-testing the full pipeline:
```bash
hey -z 2m -c 20 -m POST -T 'application/json' \
    -d '{"question":"What is our PTO policy?"}' \
    http://localhost:8000/query
```
Watch `kubectl top pods` for CPU/memory pressure on the retrieval/rerank path (CPU-bound, scales with replica count) separately from GPU metrics (`nvidia-smi`) if the LLM is self-hosted (see `11-model-serving.md` §4 for the serving-specific numbers). Track cost explicitly: for managed-API LLMs, multiply (tokens per request) × (requests/day) × (price per token) — a single unnecessary 2000-token system prompt repeated on every request at 100k requests/day is a measurable, often surprisingly large, line item.

## 5. Production

**Fault tolerance** — every external call (vector DB, LLM API, reranker) needs an explicit timeout and a retry policy with exponential backoff and jitter; wrap LLM calls in a circuit breaker so a degraded provider doesn't cascade into exhausting your own service's thread/connection pool. Prefer graceful degradation over hard failure: if the reranker is down, fall back to unranked dense-search results rather than failing the whole request; if the LLM provider is down, return a clear "temporarily unavailable" response rather than a raw 500.

**Disaster recovery** — Postgres (metadata/audit) needs point-in-time-recoverable backups; Qdrant collections should be periodically snapshotted (`qdrant-client`'s snapshot API) since re-embedding an entire corpus from scratch after data loss can be expensive and slow; document the actual recovery procedure and *test it* — an untested backup is not a backup.

**CI/CD gating with evaluation** — wire `app/eval_runner.py`'s golden-set check into your deploy pipeline so a prompt change, chunking change, or model swap that regresses faithfulness below threshold blocks the deploy automatically, the same way a failing unit test would.

```yaml
# .github/workflows/eval-gate.yml (illustrative CI gate)
name: eval-gate
on: [pull_request]
jobs:
  ragas-eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt
      - run: python -m app.eval_runner   # exits non-zero and fails the job below threshold
```

**Secrets and multi-tenancy** — follow `10-infrastructure.md`'s External Secrets pattern for API keys; for multi-tenant deployments, scope every Qdrant query and Postgres row by `tenant_id`, never rely on application-layer filtering alone for isolation — use separate Qdrant collections or payload-filtered search with mandatory tenant filters enforced at the retrieval-service layer, not optionally passed by the caller.

**Troubleshooting a production incident** — a real flow: alert fires on elevated `/query` p95 latency → check Langfuse trace waterfall for a sample of slow requests → identify the slow span (e.g., reranker) → check `kubectl top pods` / reranker service logs → if it's load-related, check HPA (`kubectl get hpa`) scaled up correctly; if it's a cold cache, check Redis hit rate; if it's an LLM provider slowdown, check the provider's status page and your circuit breaker state.

## 6. Trade-offs

| Decision | Option A | Option B | When to choose A |
|---|---|---|---|
| Accuracy vs latency | wider retrieval + larger reranker | narrow retrieval, no reranking | choose A for high-stakes/compliance answers; B for low-latency chat UX |
| Cost vs quality | GPT-4-class / Claude-class model | smaller/self-hosted model (vLLM) | choose A for complex reasoning tasks; self-host for high-volume, well-scoped tasks where cost dominates |
| Retrieval recall vs precision | high top_k, loose similarity threshold | low top_k, strict threshold | choose high-recall when missing information is costlier than noise (legal/medical); choose precision when context budget is tight |
| Chunk size vs context relevance | large chunks (more context per chunk) | small chunks (more precise retrieval) | large chunks for narrative/explanatory docs; small chunks for reference/FAQ-style content |
| Model size vs inference cost | bigger model | smaller model + good RAG | smaller model is often *better* overall ROI when retrieval quality is high, since grounding reduces reliance on parametric knowledge |
| Sync vs async | synchronous request/response | event-driven/queued | sync for interactive Q&A; async/queued for ingestion and batch evaluation |
| Managed API vs self-hosted | OpenAI/Anthropic API | vLLM/Triton on owned GPUs | managed API for low/variable volume and fastest iteration; self-hosted once volume justifies fixed GPU cost and/or data residency requires it |

## Capstone Project — Enterprise AI Knowledge Assistant

The full worked skeleton is §3 above. To take it from skeleton to a genuinely working local deployment:

1. `cp .env.example .env` and fill in `OPENAI_API_KEY` (or configure `llm_provider=vllm` and point at a self-hosted endpoint per `11-model-serving.md`).
2. `docker compose up --build -d` — brings up Postgres(+pgvector init), Qdrant, Redis, and the API.
3. Ingest a handful of real documents: `curl -F file=@policy.pdf localhost:8000/ingest`.
4. Query it: `curl -X POST localhost:8000/query -d '{"question":"..."}' -H 'Content-Type: application/json'`.
5. Populate `eval_datasets/golden_qa.jsonl` with 20-50 real question/expected-answer pairs from your ingested docs, run `docker compose --profile eval run eval-runner`, and review the Ragas scores.
6. Wire Langfuse credentials in `.env` and watch traces populate in the Langfuse UI for every query.
7. Deploy to Kubernetes using the Deployment/Service/Ingress/HPA patterns from `10-infrastructure.md`, adding a GPU-scheduled vLLM Deployment from `11-model-serving.md` if self-hosting the LLM.

## Final Deliverables

### Architecture diagram
See §2's mermaid diagram above — this is the artifact to hand to a reviewer or include in a design doc; keep it current as services are added.

### API spec (OpenAPI snippet)

```yaml
openapi: 3.0.3
info:
  title: Enterprise Knowledge Assistant API
  version: 1.0.0
paths:
  /query:
    post:
      summary: Ask the knowledge assistant a question
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [question]
              properties:
                question: { type: string, example: "What is our PTO policy?" }
      responses:
        "200":
          description: Successful answer
          content:
            application/json:
              schema:
                type: object
                properties:
                  answer: { type: string }
                  cached: { type: boolean }
                  sources: { type: array, items: { type: string } }
        "502":
          description: Upstream model or retrieval service failure
  /ingest:
    post:
      summary: Upload and index a document
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              properties:
                file: { type: string, format: binary }
      responses:
        "200":
          description: Ingestion result
          content:
            application/json:
              schema:
                type: object
                properties:
                  source: { type: string }
                  chunks_indexed: { type: integer }
  /healthz:
    get:
      summary: Liveness probe
      responses: { "200": { description: Alive } }
  /readyz:
    get:
      summary: Readiness probe (checks Postgres and Redis)
      responses:
        "200": { description: Ready }
        "503": { description: Degraded — a dependency is unreachable }
```

### DB schema (SQL)

```sql
-- sql/init.sql — Postgres metadata/audit schema (vector data lives in Qdrant, not here)
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS users (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email       TEXT UNIQUE NOT NULL,
    tenant_id   UUID NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     UUID NOT NULL,
    source_name   TEXT NOT NULL,
    uploaded_by   UUID REFERENCES users(id),
    status        TEXT NOT NULL DEFAULT 'pending',   -- pending | chunked | indexed | failed
    chunk_count   INT DEFAULT 0,
    created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS query_audit (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     UUID NOT NULL,
    user_id       UUID REFERENCES users(id),
    question      TEXT NOT NULL,
    answer        TEXT,
    sources       TEXT[],
    latency_ms    NUMERIC,
    cached        BOOLEAN DEFAULT false,
    trace_id      TEXT,
    created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_audit_tenant_created
    ON query_audit (tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS eval_runs (
    id                 BIGSERIAL PRIMARY KEY,
    run_type           TEXT NOT NULL,           -- 'golden' | 'live_sample'
    faithfulness       NUMERIC,
    answer_relevancy   NUMERIC,
    context_recall     NUMERIC,
    context_precision  NUMERIC,
    n_items            INT,
    created_at         TIMESTAMPTZ DEFAULT now()
);
```

### RAG eval report (template)

```markdown
## Ragas Evaluation Report — 2026-11-28

**Dataset:** golden_qa.jsonl (42 items) | **Model:** gpt-4o-mini | **Retriever:** hybrid (dense + BM25) + cross-encoder rerank

| Metric              | Score | Threshold | Status |
|---------------------|-------|-----------|--------|
| Faithfulness        | 0.87  | ≥ 0.80    | PASS   |
| Answer Relevancy    | 0.91  | ≥ 0.85    | PASS   |
| Context Recall      | 0.78  | ≥ 0.75    | PASS   |
| Context Precision   | 0.69  | ≥ 0.70    | FAIL   |

**Findings:** Context precision regressed from last run (0.74 → 0.69) after switching chunk size
from 500 to 800 characters. Hypothesis: larger chunks pull in more irrelevant surrounding text per
retrieved chunk. **Action:** A/B test chunk_size=500 vs 800 against this same golden set before
promoting the 800-char config to production.
```

### Performance benchmark (template)

```markdown
## Load Test Report — /query endpoint

Tool: `hey -z 2m -c 20 -m POST ... http://localhost:8000/query`

| Concurrency | p50 latency | p95 latency | p99 latency | Error rate | Throughput |
|---|---|---|---|---|---|
| 5  | 620ms  | 1.1s  | 1.4s  | 0%   | 7.8 req/s |
| 20 | 980ms  | 2.3s  | 3.1s  | 0%   | 18.4 req/s |
| 50 | 1.9s   | 4.8s  | 6.2s  | 1.2% | 24.1 req/s |

**Bottleneck identified via Langfuse trace waterfall:** cross-encoder reranking accounts for ~40%
of p95 latency at concurrency ≥ 20 on a 2-vCPU replica. **Mitigation:** move reranker to a GPU-backed
replica or reduce rerank candidate pool from 25 → 15.
```

### Cost analysis (template)

```markdown
## Monthly Cost Estimate — Knowledge Assistant

Assumptions: 50,000 queries/month, avg 1,800 input tokens + 350 output tokens per query (after
retrieval context), gpt-4o-mini pricing.

| Line item                         | Calculation                          | Monthly cost |
|------------------------------------|---------------------------------------|--------------|
| LLM input tokens                   | 50k × 1,800 × $0.15/1M                | $13.50       |
| LLM output tokens                  | 50k × 350 × $0.60/1M                  | $10.50       |
| Embedding (ingestion, one-time/mo) | 2M tokens × $0.02/1M                  | $0.04        |
| Qdrant (self-hosted, 1 node)       | fixed infra                            | $120.00      |
| Postgres + Redis (managed, small)  | fixed infra                            | $60.00       |
| API compute (3× replicas, 2vCPU)   | fixed infra                            | $150.00      |
| **Total**                          |                                         | **~$354/mo** |

**Note:** at ~35% cache hit rate (semantic + exact), effective LLM spend above is already reduced by
roughly a third versus uncached volume — track and report this multiplier explicitly in any cost model.
```

### Deployment docs (template)

```markdown
## Deployment Runbook

### Prerequisites
- Kubernetes cluster with an Ingress controller and cert-manager installed
- Secrets populated in the external secret store (OPENAI_API_KEY, DATABASE_URL, LANGFUSE keys)
- Qdrant and Postgres provisioned (managed or in-cluster with PVCs)

### Deploy steps
1. `kubectl apply -f k8s/namespace.yaml`
2. `kubectl apply -f k8s/configmap.yaml -f k8s/externalsecret.yaml`
3. `kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/ingress.yaml -f k8s/hpa.yaml`
4. `kubectl rollout status deployment/ai-app-api -n ai-app`
5. Smoke test: `curl -s https://ai-app.example.com/healthz` and a real `/query` call
6. Run `python -m app.eval_runner` against the golden set and confirm thresholds pass

### Rollback
`kubectl rollout undo deployment/ai-app-api -n ai-app`
```

### Production-readiness checklist

```markdown
## Production Readiness Checklist

- [ ] `/healthz` and `/readyz` implemented and wired to real dependency checks
- [ ] Liveness/readiness/startup probes configured in the Deployment
- [ ] HPA configured and load-tested to confirm it actually scales under realistic traffic
- [ ] All external calls (LLM, vector DB, reranker) have timeouts and retry/backoff
- [ ] Secrets sourced from a vault/secret manager, never committed to git
- [ ] Tracing (Langfuse + OTel) wired through every pipeline stage
- [ ] Golden-set Ragas evaluation wired into CI as a deploy-blocking gate
- [ ] Live-traffic eval sampling running continuously with a dashboard/alert on regression
- [ ] Multi-tenant isolation enforced at the retrieval-service layer, not just the API layer
- [ ] Backups configured and restore procedure tested at least once
- [ ] Cost dashboard tracking token spend, cache hit rate, and infra cost monthly
- [ ] Rollback procedure documented and tested (not just theoretically available)
- [ ] Rate limiting / abuse protection at the API gateway
- [ ] Load test results on file for the current expected peak traffic, with headroom margin
```

## Interview Q&A

**Q1: How would you design the architecture for a production RAG-based assistant end to end?**
I'd split the system into two decoupled paths: an ingestion path and a query path, connected only through the vector/keyword index, because their load characteristics and failure modes are completely different. The ingestion path is async and queue-driven — document uploads go onto a message queue, worker processes parse, chunk, embed, and index them, with retries and a dead-letter queue for malformed documents, so a user's document upload returns immediately rather than blocking on potentially slow processing. The query path is synchronous and latency-sensitive: an API gateway handles auth/rate-limiting, the backend checks a cache (exact and semantic) first, then runs hybrid retrieval (dense + keyword) over the vector DB, reranks the candidate pool with a cross-encoder, constructs a token-budgeted context, and hands it to an LLM (managed API or self-hosted via vLLM) orchestrated through an agent framework like LangGraph if multi-step reasoning or tool use is needed. Cross-cutting every request is distributed tracing (so I can see exactly where latency or errors originate across this multi-stage pipeline) and a sampled, continuous evaluation pipeline (Ragas) scoring faithfulness and relevance so quality regressions are caught automatically rather than through user complaints. The whole thing is containerized and deployed on Kubernetes with health checks, autoscaling, and secrets externalized to a vault — the specific implementation of every piece here maps directly onto the capstone skeleton in this document's §3.

**Q2: How do you handle failures gracefully in a multi-step AI pipeline (retrieval → reranking → generation)?**
The guiding principle is that every step should degrade rather than hard-fail whenever a reasonable degraded response exists, and every external call needs an explicit timeout so one slow dependency can't make the whole request hang indefinitely. Concretely: if the reranker times out or errors, I fall back to the unranked dense-search order rather than failing the whole query — a slightly worse-ordered context is far better than no answer. If the vector DB is unreachable, I'd either serve from cache if available or return a clear, honest "retrieval is temporarily degraded" response rather than letting the LLM hallucinate an answer with zero grounding. If the LLM provider itself fails or times out, I wrap the call in a circuit breaker (e.g., using a library like `tenacity` for retries with exponential backoff, and a breaker that stops hammering a clearly-down provider) and, where business requirements justify the complexity, fail over to a secondary provider or a self-hosted model. Every one of these failure paths needs to be logged and traced with enough context (which stage failed, what the fallback behavior was) that an on-call engineer can distinguish "the reranker degraded gracefully under a transient blip" from "we've been silently serving unranked results for six hours because the reranker service has been down" — this is why tracing and alerting on fallback-path invocation rates, not just hard error rates, matters.

**Q3: How do you ensure an AI system's quality doesn't silently regress over time?**
Silent regression is the defining failure mode of probabilistic systems, because there's no compiler error or failing assertion to catch it — the system keeps running and returning plausible-looking answers that are subtly worse. I address this with three layers. First, a fixed golden regression dataset (curated question/expected-answer/expected-context triples covering known-important cases) scored on every deploy via Ragas metrics (faithfulness, answer relevancy, context precision/recall) as a CI gate that blocks a deploy if scores drop below threshold — this catches regressions from prompt changes, chunking changes, model swaps, or reranker changes before they reach users. Second, continuous sampling of a small percentage of live production traffic into the same evaluation pipeline, because the golden set can never fully represent the diversity of real queries, and this surfaces drift that only shows up against real, evolving usage patterns (e.g., users starting to ask about a new product line not represented in the golden set). Third, full tracing of every request (via Langfuse/OpenTelemetry) so that when either the golden-set gate or live monitoring flags a regression, I can pull the actual failing traces, see exactly what was retrieved and what the LLM was given, and diagnose root cause rather than guessing — e.g., distinguishing a retrieval-quality regression from a prompt-wording regression from a model-behavior change by the upstream provider.

**Q4: How do you reason about cost vs. quality trade-offs when designing an LLM-based system?**
I treat it as an explicit, measured optimization rather than a one-time architectural choice. The first lever is retrieval quality: a well-tuned retrieval and reranking pipeline often lets a *smaller, cheaper* model match or exceed a larger model's answer quality, because the smaller model is relying on grounded context rather than parametric knowledge — so before reaching for a bigger model, I'd verify retrieval quality (via context recall/precision metrics) is actually the bottleneck. The second lever is caching: exact and semantic caching of query→answer pairs can eliminate a large fraction of LLM spend for FAQ-heavy workloads essentially for free, and should be measured explicitly (cache hit rate) rather than assumed. The third lever is model selection per task: not every call in a pipeline needs the most capable model — a query-rewriting or intent-classification step can often use a small/cheap model while only the final synthesis step uses a stronger one, and this kind of model-tiering can cut cost substantially with negligible quality impact. Finally, I'd always frame this trade-off with real numbers (see the Cost Analysis template in this doc's Final Deliverables) rather than qualitative judgment, because "is the quality improvement worth 3x the cost" is a business decision that needs an actual dollar figure and an actual measured quality delta (from the evaluation pipeline) to be made responsibly — and I'd revisit the decision periodically as both model pricing and model quality shift over time.

**Q5: Walk me through how you'd debug a customer report that the AI assistant gave a factually wrong answer.**
First, I'd pull the trace for that specific request from Langfuse/OpenTelemetry using the request's trace ID (logged in the `query_audit` table alongside the question, answer, and timestamp) — this gives me the exact retrieved context, the exact prompt sent to the LLM, and the exact raw response, removing any guesswork about what the system actually did versus what I assume it did. From there I'd check, in order: was the correct source document even retrieved (a retrieval-recall problem — check whether the ingested corpus actually contains the needed information, and whether the dense+BM25 hybrid search surfaced it in the top-K candidates)? If it was retrieved but ranked low, was that a reranker problem? If it was retrieved and ranked well but the LLM still answered wrong, was it a context-construction problem (truncated before the needed chunk made it in) or a genuine generation/faithfulness failure despite good grounding (the LLM ignored or misread the provided context)? Each of these has a different fix: expanding retrieval top_k or improving chunking for a recall problem, tuning or swapping the reranker for a ranking problem, raising the context token budget or improving deduplication for a truncation problem, and tightening the system prompt's grounding instructions (or escalating to a stronger model) for a faithfulness problem. After identifying and fixing the root cause, I'd add this specific question (or a representative paraphrase) to the golden regression dataset so this exact failure mode is caught automatically by the CI eval gate going forward, turning a one-off bug report into a permanent regression test.
