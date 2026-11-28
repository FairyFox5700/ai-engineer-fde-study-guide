# Observability — Langfuse and OpenTelemetry

## 1. Fundamentals

Monitoring and observability are related but distinct ideas. **Monitoring** means watching predefined signals against predefined thresholds — "alert me if p95 latency exceeds 2 seconds." **Observability** means having enough instrumentation in your system that when something unexpected happens — a failure mode you never anticipated and therefore never built a dashboard for — you can still ask arbitrary questions of your telemetry data and find the answer. Traditional software observability rests on three pillars: **logs** (discrete timestamped events, usually unstructured or semi-structured text — "user 123 logged in at 10:02:15"), **metrics** (aggregated numeric time series — request count, error rate, latency percentiles, sampled at intervals), and **traces** (a request's full causal path through a distributed system, broken into timed spans showing what called what, how long each step took, and where errors occurred). Each pillar answers a different question: logs answer "what exactly happened," metrics answer "how is the system doing in aggregate, right now," traces answer "where, specifically, did this one request spend its time or fail."

LLM applications need all of this plus an entirely new layer, because the thing happening inside a "span" isn't just a database query or HTTP call — it's a model invocation with its own rich, expensive, and often non-deterministic internals: which prompt template was rendered, what exact text was sent to the model, how many input/output tokens were consumed (which is your actual dollar cost), what the model returned, whether a retrieval step ran first and what documents it found, whether the model decided to call a tool and what that tool returned, and ultimately whether the user found the response helpful. Standard APM (application performance monitoring) tools weren't built with "token count" or "prompt version" as first-class concepts — this is the gap that LLM-specific observability tools like Langfuse fill, usually built as either a dedicated LLM tracing layer or as an extension on top of general-purpose tracing standards like OpenTelemetry.

**Why this matters practically**: LLM calls are slow (hundreds of milliseconds to tens of seconds), expensive (fractions of a cent to dollars per call depending on model and context size), and non-deterministic (the same input can produce different latency, token counts, and even correctness across calls). Without tracing, a production incident like "users are complaining responses are slow" turns into guesswork — is it the retriever, the embedding call, the LLM provider, network latency, or a slow downstream tool? With proper tracing, you open the trace for a slow request and see immediately: embedding call 40ms, vector search 15ms, LLM call 4200ms — the bottleneck is obviously the model call, likely due to a large context window or provider-side slowdown, not your retrieval pipeline. This diagnostic speed difference — minutes vs hours — is the entire value proposition of LLM observability.

**Langfuse** is purpose-built for LLM/agent observability: it models traces as a tree of "observations" (generations = model calls, spans = arbitrary nested work, events = point-in-time occurrences), natively understands token usage and cost, supports prompt versioning/management, lets you attach user feedback scores to traces, and provides a UI specifically designed around reading LLM conversation flows rather than generic distributed-systems traces. **OpenTelemetry (OTel)** is the vendor-neutral industry standard for traces, metrics, and logs across *all* software, not just LLM apps — it defines a data model (traces/spans/attributes), an SDK/API for instrumenting code, and a protocol (OTLP) for shipping telemetry to any compatible backend (Jaeger, Tempo, Honeycomb, Datadog, or Langfuse itself, which can ingest OTel-formatted traces). In practice, mature teams use OpenTelemetry as the instrumentation backbone for the whole application (HTTP requests, database calls, queue processing) and layer Langfuse (or an OTel-native LLM semantic convention) specifically around the LLM/RAG/agent portions where cost, prompt, and token-level detail matter most.

Correlation IDs tie it all together across both paradigms: every incoming request gets a unique trace ID that's propagated through every log line, every span, and every downstream service call, so that when you see an error in a log, you can pivot directly to the full distributed trace for that exact request — without correlation IDs, logs and traces live in separate, un-joinable universes, which is the single most common reason teams struggle to debug distributed LLM pipelines (retriever service, LLM gateway, and application server all running as separate processes/containers).

## 2. Architecture

### The three pillars + LLM-specific layer

```
┌───────────────────────────────────────────────────────────────┐
│                     Application (traced)                        │
│                                                                  │
│  Logs              Metrics                Traces                │
│  ┌──────────┐      ┌──────────┐           ┌────────────────┐    │
│  │ "request  │      │ requests  │          │ trace_id: abc123 │   │
│  │  started, │      │  /sec     │          │ ┌─────────────┐ │   │
│  │  id=abc123│      │ latency   │          │ │ span: HTTP   │ │   │
│  │  ..."     │      │  p50/p95  │          │ │  req (120ms) │ │   │
│  └──────────┘      │ error rate│          │ │ ┌───────────┐│ │   │
│                      └──────────┘          │ │ │span: embed ││ │   │
│                                              │ │ │ (15ms)    ││ │   │
│                                              │ │ └───────────┘│ │   │
│                                              │ │ ┌───────────┐│ │   │
│                                              │ │ │span:vector ││ │   │
│                                              │ │ │search(8ms) ││ │   │
│                                              │ │ └───────────┘│ │   │
│                                              │ │ ┌───────────┐│ │   │
│                                              │ │ │GENERATION  ││ │   │ <- LLM-specific:
│                                              │ │ │span: LLM   ││ │   │    prompt, tokens,
│                                              │ │ │call(2100ms)││ │   │    cost, model name
│                                              │ │ └───────────┘│ │   │
│                                              │ └─────────────┘ │   │
│                                              └────────────────┘    │
└───────────────────────────────────────────────────────────────┘
          all correlated by trace_id=abc123 across every layer
```

### Langfuse trace hierarchy

```
Session (a user's multi-turn conversation)
 └── Trace (one request, e.g. one question)
      ├── Observation: SPAN "retrieve_context"
      │     └── Observation: SPAN "embed_query"
      │     └── Observation: SPAN "vector_search"
      ├── Observation: GENERATION "answer_generation"
      │     (model, prompt, completion, input/output tokens, cost, latency)
      ├── Observation: SPAN "tool_call: get_order_status"
      └── Score: "user_feedback" = 1 (thumbs up), attached post-hoc
```

### OpenTelemetry pipeline

```
┌──────────────┐     OTLP/gRPC or HTTP      ┌───────────────────┐     ┌─────────────┐
│ Instrumented  │ ─────────────────────────▶ │  OTel Collector    │────▶│  Backend     │
│ FastAPI app   │   (traces, metrics, logs)   │  (receive, batch,  │    │ (Jaeger,     │
│ (SDK + auto-  │                             │   filter, export)  │    │  Tempo,      │
│ instrumentation)                            └───────────────────┘    │  Langfuse,   │
└──────────────┘                                                       │  Prometheus) │
                                                                        └─────────────┘
```

## 3. Implementation — Worked Examples

### 3.1 Self-hosting Langfuse via docker-compose

```yaml
# docker-compose.yml (simplified — see Langfuse docs for the full production compose with Clickhouse/Redis/S3)
version: "3.8"
services:
  langfuse-db:
    image: postgres:16
    restart: unless-stopped
    environment:
      POSTGRES_USER: langfuse
      POSTGRES_PASSWORD: ${LANGFUSE_DB_PASSWORD}
      POSTGRES_DB: langfuse
    volumes: ["langfuse_db_data:/var/lib/postgresql/data"]

  langfuse-server:
    image: langfuse/langfuse:2
    restart: unless-stopped
    depends_on: [langfuse-db]
    ports: ["3000:3000"]
    environment:
      DATABASE_URL: postgresql://langfuse:${LANGFUSE_DB_PASSWORD}@langfuse-db:5432/langfuse
      NEXTAUTH_SECRET: ${LANGFUSE_NEXTAUTH_SECRET}
      SALT: ${LANGFUSE_SALT}
      NEXTAUTH_URL: http://localhost:3000
      TELEMETRY_ENABLED: "false"

volumes:
  langfuse_db_data:
```

```bash
docker compose up -d
# Open http://localhost:3000, create a project, generate a public/secret API key pair
```

### 3.2 Instrumenting a RAG pipeline with Langfuse's Python SDK

```python
# pip install langfuse openai
import os
from langfuse import Langfuse
from langfuse.decorators import observe, langfuse_context
from openai import OpenAI

os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-..."
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-..."
os.environ["LANGFUSE_HOST"] = "http://localhost:3000"  # or https://cloud.langfuse.com

langfuse = Langfuse()
oai = OpenAI()

@observe(as_type="generation")
def generate_answer(question: str, contexts: list[str]) -> str:
    prompt = f"Context:\n{chr(10).join(contexts)}\n\nQuestion: {question}\nAnswer:"
    resp = oai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    # Attach token usage and model metadata to this observation for cost tracking
    langfuse_context.update_current_observation(
        model="gpt-4o-mini",
        usage={
            "input": resp.usage.prompt_tokens,
            "output": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        },
    )
    return resp.choices[0].message.content

@observe(as_type="span")
def retrieve_context(question: str) -> list[str]:
    # pretend vector search call — swap in real Qdrant/pgvector call
    return [
        "Our refund policy allows returns within 30 days of purchase.",
        "Shipping typically takes 3-5 business days.",
    ]

@observe(name="rag_pipeline")
def rag_pipeline(question: str, user_id: str, session_id: str) -> str:
    langfuse_context.update_current_trace(user_id=user_id, session_id=session_id, tags=["rag", "prod"])
    contexts = retrieve_context(question)
    answer = generate_answer(question, contexts)
    return answer

answer = rag_pipeline(
    "What is your refund policy?",
    user_id="user_42",
    session_id="session_abc",
)
print(answer)

langfuse.flush()  # ensure all buffered events are sent before process exit (critical in short-lived scripts/lambdas)
```

The `@observe` decorator automatically nests child spans under their parent based on call stack, so `retrieve_context` and `generate_answer` both appear as children of the `rag_pipeline` trace in the Langfuse UI — no manual trace-ID plumbing required within a single process.

### 3.3 Attaching user feedback scores

```python
from langfuse import Langfuse

langfuse = Langfuse()

def record_user_feedback(trace_id: str, thumbs_up: bool, comment: str | None = None):
    langfuse.score(
        trace_id=trace_id,
        name="user_feedback",
        value=1 if thumbs_up else 0,
        comment=comment,
    )

# In your API layer, capture the trace_id returned when the request was handled:
# trace_id = langfuse_context.get_current_trace_id()
# ... later, when the user clicks thumbs down ...
# record_user_feedback(trace_id, thumbs_up=False, comment="Answer was factually wrong")
```

### 3.4 Prompt management with Langfuse

```python
# Create/version a prompt in Langfuse (via UI or SDK), then fetch it at runtime
# so prompt changes don't require a code deploy and are tracked/versioned.
prompt = langfuse.get_prompt("rag-answer-prompt", label="production")
compiled = prompt.compile(question="What is your refund policy?", context="30-day policy...")

resp = oai.chat.completions.create(
    model=prompt.config.get("model", "gpt-4o-mini"),
    messages=[{"role": "user", "content": compiled}],
)

# Link the generation back to the prompt version for traceability
langfuse_context.update_current_observation(prompt=prompt)
```

### 3.5 OpenTelemetry: manual span instrumentation

```python
# pip install opentelemetry-sdk opentelemetry-exporter-otlp
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

resource = Resource.create({"service.name": "rag-api", "service.version": "1.4.0"})
provider = TracerProvider(resource=resource)
exporter = OTLPSpanExporter(endpoint="http://localhost:4317", insecure=True)
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("rag-api")

def retrieve_context(question: str) -> list[str]:
    with tracer.start_as_current_span("retrieve_context") as span:
        span.set_attribute("retrieval.query", question)
        contexts = ["Our refund policy allows returns within 30 days."]  # real vector search here
        span.set_attribute("retrieval.num_results", len(contexts))
        return contexts

def generate_answer(question: str, contexts: list[str]) -> str:
    with tracer.start_as_current_span("llm_generation") as span:
        # Follow OTel semantic conventions for GenAI where possible (gen_ai.* attributes)
        span.set_attribute("gen_ai.system", "openai")
        span.set_attribute("gen_ai.request.model", "gpt-4o-mini")
        prompt = f"Context: {contexts}\nQuestion: {question}"
        # ... call model ...
        completion_tokens, prompt_tokens = 42, 128  # from real response.usage
        span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
        return "Our policy allows returns within 30 days."

def handle_request(question: str) -> str:
    with tracer.start_as_current_span("rag_pipeline") as span:
        span.set_attribute("user.question", question)
        try:
            contexts = retrieve_context(question)
            answer = generate_answer(question, contexts)
            span.set_status(trace.Status(trace.StatusCode.OK))
            return answer
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
            raise

print(handle_request("What is your refund policy?"))
```

### 3.6 Instrumenting FastAPI automatically

```python
# pip install fastapi opentelemetry-instrumentation-fastapi opentelemetry-instrumentation-requests uvicorn
from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry import trace

app = FastAPI()
FastAPIInstrumentor.instrument_app(app)   # auto-creates a span per incoming HTTP request
RequestsInstrumentor().instrument()       # auto-creates child spans for outbound `requests` calls

tracer = trace.get_tracer(__name__)

@app.post("/ask")
async def ask(payload: dict):
    question = payload["question"]
    with tracer.start_as_current_span("rag_handler") as span:
        span.set_attribute("user.question", question)
        contexts = retrieve_context(question)   # from 3.5, inherits parent span automatically
        answer = generate_answer(question, contexts)
        return {"answer": answer}

# Correlation IDs: propagate incoming `traceparent` header automatically (W3C Trace Context),
# or add a custom request ID for log correlation:
import uuid
from starlette.middleware.base import BaseHTTPMiddleware

class CorrelationIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        correlation_id = request.headers.get("x-correlation-id", str(uuid.uuid4()))
        current_span = trace.get_current_span()
        current_span.set_attribute("correlation_id", correlation_id)
        response = await call_next(request)
        response.headers["x-correlation-id"] = correlation_id
        return response

app.add_middleware(CorrelationIdMiddleware)
```

### 3.7 Structured logging correlated with trace IDs

```python
import logging
import json
from opentelemetry import trace

class JSONFormatter(logging.Formatter):
    def format(self, record):
        span = trace.get_current_span()
        span_context = span.get_span_context()
        payload = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
            "trace_id": format(span_context.trace_id, "032x") if span_context.is_valid else None,
            "span_id": format(span_context.span_id, "016x") if span_context.is_valid else None,
            "logger": record.name,
        }
        return json.dumps(payload)

logger = logging.getLogger("rag-api")
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)
logger.setLevel(logging.INFO)

logger.info("Starting retrieval for question")
# -> {"timestamp": "...", "level": "INFO", "message": "Starting retrieval for question",
#     "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736", "span_id": "...", "logger": "rag-api"}
```

Because the log line contains the same `trace_id` as the OTel span, you can jump from "I see an ERROR log line" directly to "show me the full trace for that request" in any backend that supports both (Grafana Tempo+Loki, Honeycomb, or Langfuse ingesting OTel traces).

### 3.8 OpenTelemetry Collector configuration

```yaml
# otel-collector-config.yaml
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318

processors:
  batch:
    timeout: 5s
    send_batch_size: 512
  attributes:
    actions:
      - key: environment
        value: production
        action: insert
  # Strip sensitive attributes before export (don't leak raw prompts to third-party backends if policy forbids it)
  attributes/redact:
    actions:
      - key: gen_ai.prompt
        action: delete

exporters:
  otlp/jaeger:
    endpoint: jaeger:4317
    tls:
      insecure: true
  prometheus:
    endpoint: 0.0.0.0:8889
  logging:
    loglevel: info

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch, attributes]
      exporters: [otlp/jaeger, logging]
    metrics:
      receivers: [otlp]
      processors: [batch]
      exporters: [prometheus]
```

```bash
docker run -d --name otel-collector \
  -p 4317:4317 -p 4318:4318 -p 8889:8889 \
  -v "$(pwd)/otel-collector-config.yaml:/etc/otelcol/config.yaml" \
  otel/opentelemetry-collector:0.108.0 \
  --config /etc/otelcol/config.yaml
```

### 3.9 Tracking per-user LLM cost

```python
from collections import defaultdict
from dataclasses import dataclass, field

# Keep this in sync with your provider's actual current pricing — hardcode intentionally
# so cost changes are reviewed, not silently recalculated from a drifting external source.
PRICING_PER_1K_TOKENS = {
    "gpt-4o-mini":  {"input": 0.00015, "output": 0.0006},
    "gpt-4o":       {"input": 0.0025,  "output": 0.01},
}

@dataclass
class UsageRecord:
    user_id: str
    model: str
    input_tokens: int
    output_tokens: int

def compute_cost(record: UsageRecord) -> float:
    prices = PRICING_PER_1K_TOKENS[record.model]
    return (record.input_tokens / 1000 * prices["input"]) + (record.output_tokens / 1000 * prices["output"])

class CostTracker:
    def __init__(self):
        self.per_user_cost: dict[str, float] = defaultdict(float)
        self.per_user_calls: dict[str, int] = defaultdict(int)

    def record(self, record: UsageRecord):
        cost = compute_cost(record)
        self.per_user_cost[record.user_id] += cost
        self.per_user_calls[record.user_id] += 1
        return cost

tracker = CostTracker()
tracker.record(UsageRecord(user_id="user_42", model="gpt-4o-mini", input_tokens=512, output_tokens=128))
tracker.record(UsageRecord(user_id="user_42", model="gpt-4o-mini", input_tokens=890, output_tokens=210))
tracker.record(UsageRecord(user_id="user_99", model="gpt-4o", input_tokens=1200, output_tokens=400))

for user, cost in tracker.per_user_cost.items():
    print(f"{user}: ${cost:.5f} across {tracker.per_user_calls[user]} calls")
```

```sql
-- Equivalent aggregation if usage is logged to a Postgres table instead of in-memory
CREATE TABLE llm_usage_log (
    id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INT NOT NULL,
    output_tokens INT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

SELECT
    user_id,
    SUM(input_tokens) AS total_input_tokens,
    SUM(output_tokens) AS total_output_tokens,
    SUM(
        (input_tokens / 1000.0) * CASE model WHEN 'gpt-4o-mini' THEN 0.00015 WHEN 'gpt-4o' THEN 0.0025 END +
        (output_tokens / 1000.0) * CASE model WHEN 'gpt-4o-mini' THEN 0.0006 WHEN 'gpt-4o' THEN 0.01 END
    ) AS estimated_cost_usd
FROM llm_usage_log
WHERE created_at > now() - interval '30 days'
GROUP BY user_id
ORDER BY estimated_cost_usd DESC
LIMIT 20;
```

### 3.10 Monitoring agent execution

```python
from langfuse.decorators import observe, langfuse_context

@observe(as_type="span")
def call_tool(tool_name: str, args: dict) -> dict:
    langfuse_context.update_current_observation(
        metadata={"tool_name": tool_name, "tool_args": args},
    )
    try:
        result = execute_tool(tool_name, args)  # your actual tool dispatch
        langfuse_context.update_current_observation(output=result)
        return result
    except Exception as e:
        langfuse_context.update_current_observation(level="ERROR", status_message=str(e))
        raise

@observe(name="agent_run")
def run_agent(goal: str) -> str:
    langfuse_context.update_current_trace(tags=["agent"], metadata={"goal": goal})
    steps_taken = []
    for step in plan_steps(goal):  # your planning/reasoning loop
        result = call_tool(step.tool_name, step.args)
        steps_taken.append((step.tool_name, result))
        if is_goal_satisfied(goal, steps_taken):
            break
    final_answer = synthesize_answer(goal, steps_taken)
    langfuse_context.update_current_observation(output=final_answer)
    return final_answer
```

Each `call_tool` invocation becomes its own observation nested under the `agent_run` trace, so in the Langfuse UI you can see the full chronological sequence of tool calls, their arguments, their results, and how long each took — essential for debugging "why did the agent take 8 steps when 3 should have sufficed."

## 4. Performance

### Key production metrics and realistic targets

| Metric | What it measures | Typical healthy range (varies heavily by model/use case) |
|---|---|---|
| P50 latency | Median request time | Sub-second for retrieval-only; 1-3s for a single small-model LLM call |
| P95 latency | Latency experienced by the slowest 5% | 2-4x the P50 is common for LLM-backed endpoints due to provider variance |
| P99 latency | Tail latency, often dominated by retries/timeouts/cold starts | Watch for a P99 that's 10x+ the P50 — indicates a long-tail bug, not just normal variance |
| Error rate | Failed requests / total requests | Target under 1% in steady state; investigate immediately above 5% |
| Token consumption | Input + output tokens per request | Track trend over time — context growth (long conversation history) silently increases cost/latency |
| Cost per request | Token usage × pricing | Track per endpoint/feature so you can attribute spend, not just a single global number |
| Rate-limit errors | 429s from the model provider | Any non-zero rate should trigger investigation of concurrency/backoff config |
| Retrieval quality drift | Online proxy for recall/precision (e.g. sampled judge scores) | Should remain within a few points of your offline eval baseline — bigger drift implies corpus or query distribution shift |

### Why P95/P99 matter more than averages for LLM apps

Average latency hides the experience of your worst-served users. If 95% of requests take 1 second but 5% take 15 seconds (e.g. due to provider throttling or large context re-processing), the average might look like "1.7 seconds — fine," while 1 in 20 users is having a clearly broken experience. LLM latency distributions are typically long-tailed (not normal/Gaussian) because of variable context lengths, provider-side queueing, and occasional retries — so always report and alert on percentiles, never just the mean.

### Benchmarking end-to-end latency breakdown

```python
import time
from dataclasses import dataclass, field

@dataclass
class LatencyBreakdown:
    stages: dict[str, float] = field(default_factory=dict)

    def record(self, name: str, duration_ms: float):
        self.stages[name] = duration_ms

    def total(self) -> float:
        return sum(self.stages.values())

def timed_rag_pipeline(question: str) -> tuple[str, LatencyBreakdown]:
    breakdown = LatencyBreakdown()

    t0 = time.perf_counter()
    query_vec = embed(question)
    breakdown.record("embedding", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    contexts = vector_search(query_vec)
    breakdown.record("vector_search", (time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    answer = call_llm(question, contexts)
    breakdown.record("llm_generation", (time.perf_counter() - t0) * 1000)

    return answer, breakdown

# answer, breakdown = timed_rag_pipeline("What is your refund policy?")
# print(breakdown.stages, "total_ms=", breakdown.total())
# Typical output pattern: {'embedding': 18.2, 'vector_search': 6.4, 'llm_generation': 1840.1}
# -> the LLM call dominates; optimize there first (smaller model, shorter context, streaming) before
#    micro-optimizing retrieval that's already a rounding error of total latency.
```

### Computing percentiles from collected traces

```python
import numpy as np

def latency_report(latencies_ms: list[float]):
    arr = np.array(latencies_ms)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "count": len(arr),
    }

# latencies = [t["llm_generation"] for t in collected_traces]
# print(latency_report(latencies))
```

## 5. Production

### Alerting rules (Prometheus Alertmanager style)

```yaml
# alerting_rules.yml
groups:
  - name: llm-api-alerts
    rules:
      - alert: HighErrorRate
        expr: |
          sum(rate(http_requests_total{job="rag-api", status=~"5.."}[5m]))
          / sum(rate(http_requests_total{job="rag-api"}[5m])) > 0.05
        for: 5m
        labels: { severity: critical }
        annotations:
          summary: "Error rate above 5% for rag-api"

      - alert: HighP99Latency
        expr: |
          histogram_quantile(0.99, sum(rate(http_request_duration_seconds_bucket{job="rag-api"}[5m])) by (le)) > 10
        for: 10m
        labels: { severity: warning }
        annotations:
          summary: "P99 latency above 10s for rag-api"

      - alert: LLMRateLimitErrors
        expr: sum(rate(llm_provider_errors_total{code="429"}[5m])) > 0
        for: 2m
        labels: { severity: warning }
        annotations:
          summary: "Receiving 429 rate-limit errors from LLM provider"

      - alert: DailyCostSpike
        expr: |
          sum(increase(llm_cost_usd_total[1d])) > 2 * avg_over_time(sum(increase(llm_cost_usd_total[1d]))[7d:1d])
        labels: { severity: warning }
        annotations:
          summary: "Daily LLM spend more than 2x the 7-day average"
```

### Troubleshooting runbook

**1. Investigating a slow RAG response**
```bash
# Pull the trace by correlation ID from logs
grep '"trace_id":"4bf92f35..."' app.log | jq .

# In Langfuse: open Traces, filter by trace ID, inspect the waterfall —
# look specifically at which observation has the largest duration.
```
```python
# Programmatic check via Langfuse API: pull the slowest traces from the last hour
from langfuse import Langfuse
langfuse = Langfuse()
traces = langfuse.get_traces(limit=50, order_by="latency.desc")
for t in traces.data:
    print(t.id, t.latency, t.name)
```
Typical root causes in order of frequency: (a) large context window sent to the model (check `gen_ai.usage.input_tokens`), (b) provider-side throttling/queueing (check for 429s or unusually variable latency on the same model/prompt size), (c) a slow downstream tool call inside an agent loop, (d) cold-start on a newly-scaled container, (e) network/region mismatch between app and model provider.

**2. Investigating failed tool calls**
```python
# Query Langfuse observations where level=ERROR within an agent trace
error_observations = langfuse.get_observations(trace_id="abc123", level="ERROR")
for obs in error_observations.data:
    print(obs.name, obs.status_message, obs.metadata)
```
Check: was the tool's input schema violated (model produced malformed arguments)? Was the downstream service down (check its own health/metrics)? Was there a timeout — and if so, is the timeout budget actually sufficient for that tool under load?

**3. Investigating retrieval failures**
```python
# Re-run retrieval for the failing query in isolation, inspect actual returned contexts
contexts = vector_search(embed("the failing query text"))
print(contexts)  # empty or irrelevant results point at embedding/index problems, not generation
```
Check payload filter selectivity (§ in vector search guide), check if the corpus was updated/reindexed recently, check if query phrasing is out-of-distribution for the embedding model.

**4. Investigating increased costs**
```sql
-- Find which feature/endpoint is driving a cost spike
SELECT endpoint, model, DATE(created_at) as day, SUM(input_tokens+output_tokens) as tokens, COUNT(*) as calls
FROM llm_usage_log
WHERE created_at > now() - interval '7 days'
GROUP BY endpoint, model, day
ORDER BY tokens DESC
LIMIT 20;
```
Common causes: a prompt change that increased system-prompt size across every call, a conversation-memory feature that keeps appending full history instead of summarizing, a retry loop firing more than expected, or a model upgrade to a pricier tier that wasn't cost-reviewed.

**5. Provider outages**
```python
import time

def call_llm_with_fallback(prompt: str, primary_model="gpt-4o-mini", fallback_model="claude-3-5-haiku"):
    for attempt, model in enumerate([primary_model, primary_model, fallback_model]):
        try:
            return call_model(model, prompt)
        except ProviderError as e:
            wait = min(2 ** attempt, 8)
            time.sleep(wait)  # exponential backoff before retry/fallback
    raise RuntimeError("All providers failed")
```
Monitor provider status pages programmatically or via webhook, and have automatic circuit-breaker / fallback-model logic (as above) rather than discovering an outage only through user complaints.

**6. Memory leaks / resource exhaustion**
```bash
# Check process memory growth over time inside the container
docker stats rag-api --no-stream

# Correlate with request volume — if memory grows monotonically regardless of load,
# suspect unbounded caches (e.g. an in-memory conversation history dict never evicted)
# rather than a per-request leak.
```

### Security for observability data

LLM traces often contain user PII and proprietary prompt content. Redact or hash sensitive fields before they leave your infrastructure (see the OTel Collector `attributes/redact` processor in §3.8), restrict Langfuse project access via its built-in RBAC, and if self-hosting, ensure trace storage (Postgres/Clickhouse) is encrypted at rest and only reachable from application/ops networks, not the public internet.

## 6. Trade-offs

| Aspect | Langfuse | Raw OpenTelemetry |
|---|---|---|
| Purpose-built for LLM concepts (tokens, cost, prompts) | Yes, first-class | No — requires manual `gen_ai.*` attribute conventions |
| Vendor neutrality | Open-source, self-hostable, but its own data model | Full vendor neutrality — same instrumentation ships to any OTel-compatible backend |
| Setup speed for LLM tracing | Fast — `@observe` decorator, minutes to first trace | Slower — manual span/attribute wiring, more boilerplate |
| General application tracing (HTTP, DB, queues) | Not its focus | Mature ecosystem of auto-instrumentation libraries |
| Prompt management/versioning | Built-in | Not provided — needs a separate tool |
| Best fit | Teams whose primary observability need is LLM/RAG/agent-specific insight | Teams needing unified tracing across LLM and non-LLM services, or avoiding vendor lock-in |

In practice these aren't mutually exclusive — many teams run OpenTelemetry as the backbone for general service tracing and either export OTel data into Langfuse (which has OTel-compatible ingestion) or run Langfuse's SDK alongside OTel instrumentation for the LLM-specific slices of the request.

## Practical Projects (fully worked)

### Project 1 — Instrument a FastAPI application
Fully worked in §3.6: `FastAPIInstrumentor.instrument_app(app)` plus the `CorrelationIdMiddleware`. Run `uvicorn main:app --reload`, hit `/ask`, and confirm spans arrive at your OTel Collector (`docker logs otel-collector` with the `logging` exporter enabled shows raw span output).

### Project 2 — Trace a complete RAG request with Langfuse
Fully worked in §3.2 (`rag_pipeline` decorated with `@observe`, nesting `retrieve_context` and `generate_answer`). After running it, open the Langfuse UI's Traces view — you should see a tree matching the hierarchy diagram in §2, with the `generate_answer` generation showing model, token usage, and cost automatically.

### Project 3 — Track LLM costs per user
Fully worked in §3.9 (`CostTracker` + equivalent SQL aggregation). Extend it into a scheduled job:
```python
# cost_report_job.py — run daily via cron/Airflow
def daily_cost_report(db_conn):
    cur = db_conn.cursor()
    cur.execute("""
        SELECT user_id, SUM(input_tokens) as in_tok, SUM(output_tokens) as out_tok
        FROM llm_usage_log WHERE created_at::date = CURRENT_DATE - 1
        GROUP BY user_id
    """)
    for user_id, in_tok, out_tok in cur.fetchall():
        cost = (in_tok / 1000 * 0.00015) + (out_tok / 1000 * 0.0006)
        if cost > 5.0:  # flag unusually high per-user daily spend
            print(f"ALERT: user {user_id} spent ${cost:.2f} yesterday")
```

### Project 4 — Monitor agent execution
Fully worked in §3.10 (`call_tool` + `run_agent` with Langfuse observations). Add a safety check that flags traces containing disallowed tool calls without confirmation:
```python
def audit_agent_trace(trace_id: str):
    observations = langfuse.get_observations(trace_id=trace_id)
    for obs in observations.data:
        if obs.metadata and obs.metadata.get("tool_name") in {"issue_refund", "delete_account"}:
            if not obs.metadata.get("tool_args", {}).get("confirmed"):
                print(f"SAFETY FLAG: trace {trace_id} called {obs.metadata['tool_name']} without confirmation")
```

### Project 5 — Create latency and error dashboards
Prometheus queries for a Grafana panel:
```promql
# P95 latency panel
histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{job="rag-api"}[5m])) by (le))

# Error rate panel
sum(rate(http_requests_total{job="rag-api", status=~"5.."}[5m]))
/ sum(rate(http_requests_total{job="rag-api"}[5m]))

# Token cost per hour panel
sum(increase(llm_cost_usd_total[1h]))
```
Grafana panel JSON snippet (latency panel):
```json
{
  "type": "timeseries",
  "title": "RAG API P95 Latency",
  "targets": [
    {
      "expr": "histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{job=\"rag-api\"}[5m])) by (le))",
      "legendFormat": "p95"
    }
  ],
  "fieldConfig": { "defaults": { "unit": "s" } }
}
```
Or, a lightweight pandas-based alternative without Grafana:
```python
import pandas as pd

def build_latency_error_dashboard(trace_log_df: pd.DataFrame):
    trace_log_df["minute"] = trace_log_df["timestamp"].dt.floor("min")
    summary = trace_log_df.groupby("minute").agg(
        p50=("latency_ms", lambda x: x.quantile(0.5)),
        p95=("latency_ms", lambda x: x.quantile(0.95)),
        error_rate=("status", lambda x: (x >= 500).mean()),
        request_count=("status", "count"),
    )
    return summary

# summary_df = build_latency_error_dashboard(trace_log_df)
# summary_df.to_csv("dashboard_summary.csv")
```

## Interview Q&A (with real answers)

**Q: What is distributed tracing, and why does it matter for LLM applications specifically?**
Distributed tracing is the practice of following a single logical request as it flows through multiple services, processes, or components, recording each unit of work as a timed "span," with child spans nested under parent spans to represent causality, and all spans sharing a common trace ID so they can be reassembled into a single coherent timeline. It matters enormously for LLM applications because a single user-facing request — "answer my question" — routinely fans out into an embedding call, a vector database query, a reranking step, one or more LLM calls, possibly tool/function calls to external APIs, and sometimes recursive agent loops repeating several of these steps. Without tracing, when a request is slow or wrong, you have no way to attribute that outcome to a specific component — was it the retriever returning bad documents, the model hallucinating despite good documents, or a tool call timing out? Tracing turns an opaque black box into an inspectable waterfall diagram where each stage's duration, inputs, and outputs are visible, which is the difference between a five-minute diagnosis and an hours-long guessing exercise, especially once agents introduce variable-length, non-deterministic execution paths that are impossible to reason about from logs alone.

**Q: What's the difference between logs, metrics, and traces, and when do you use each?**
Logs are discrete, timestamped records of specific events — "user authenticated," "retrieval returned 0 results," "exception raised in tool X" — typically rich in detail about one specific occurrence but expensive to query in aggregate and hard to correlate across services without a shared identifier. Metrics are numeric time series, usually pre-aggregated (counters, gauges, histograms) — "requests per second," "p95 latency," "error rate" — cheap to store and query over long time ranges, ideal for dashboards and threshold-based alerting, but they tell you *that* something is wrong in aggregate without telling you *which specific request* or *why*. Traces capture the causal, timed structure of one request's journey through a system, which is what lets you go from "the error rate is elevated" (a metric alert) to "here is the exact request that failed, and here is the exact span where it failed" (a trace). The practical workflow is: metrics tell you something is wrong and roughly how bad (dashboards, alerts); traces let you drill into a specific instance to find the root cause (debugging); logs give you the fine-grained detail within a specific span once you've narrowed down where to look (e.g. the exact exception message or the exact prompt that was sent). All three should share correlation IDs (trace ID, span ID) so you can pivot between them instead of treating them as three disconnected data sources.

**Q: Walk through how you'd investigate a slow RAG response in production.**
First, I'd pull the specific trace for the slow request — either by trace ID from a user-reported correlation ID, or by querying the tracing backend/Langfuse for the slowest traces in the relevant time window. I'd look at the span waterfall to see where time was actually spent: if the embedding and vector-search spans are both fast (single-digit to low double-digit milliseconds, which is typical) and the LLM generation span dominates (often 1-5+ seconds), the bottleneck is the model call itself, and I'd check the `gen_ai.usage.input_tokens` attribute — a ballooning context window (e.g. from retrieving too many or too-large chunks, or from unbounded conversation history) is the most common root cause of a slow-but-not-broken generation step. If instead the LLM call is normally fast but intermittently slow, I'd check for 429/5xx responses or unusually high latency variance from the provider, which points to provider-side throttling or an outage rather than something in my own pipeline. If the retrieval step itself is slow, I'd check the vector index configuration (ef_search, filter selectivity, whether the index fits in memory) and whether the slowdown correlates with a recent data/reindex change. Finally, I'd check for infrastructure-level causes unrelated to the LLM pipeline at all — container cold starts, network latency to the model provider's region, or connection pool exhaustion under load — by cross-referencing infrastructure metrics (CPU, memory, pool utilization) for the same time window as the slow trace.

**Q: How do you monitor LLM costs in production?**
Cost monitoring requires capturing token usage (input and output tokens separately, since they're usually priced differently) on every single model call, tagged with enough dimensions to slice the data meaningfully — at minimum by user/customer, by feature/endpoint, and by model, since a single application often calls multiple models at different price points for different tasks. I log this either via the model provider's response usage field (most APIs return `prompt_tokens`/`completion_tokens`) into a structured log or a dedicated usage table (as in §3.9), or by instrumenting it as attributes on tracing spans/Langfuse generations so cost is automatically correlated with the request that incurred it. From there, I build aggregate dashboards (daily/weekly cost trend overall and per-dimension) and set alerting thresholds for anomalies — e.g. a day's total spend more than some multiple of the trailing 7-day average, which catches issues like a prompt change that inflated system-prompt size across every call, a retry loop firing more than expected, or per-user abuse/runaway usage. I'd also track cost per successful outcome, not just raw cost — if cost per request doubles but task success rate also doubles because you switched to a better model, that might be a good trade, which is why cost metrics need to sit alongside quality/evaluation metrics, not in isolation.

**Q: What are P95 and P99 latencies, and why do they matter more than average latency for LLM systems?**
P95 latency is the value below which 95% of observed request latencies fall — equivalently, the slowest 5% of requests are slower than this number. P99 is the same concept at the 99th percentile, representing the tail — the slowest 1% of requests. These matter more than the mean because latency distributions for LLM-backed systems are typically long-tailed rather than symmetric: most requests complete quickly, but a meaningful minority take much longer due to variable context lengths, provider-side queueing, cold starts, or retries, and a simple average gets pulled only slightly by these outliers while completely hiding how bad the worst-served requests actually are. A system with a 1-second average but a 20-second P99 means 1% of your users — which can be a large absolute number at scale — are having a badly broken experience that the average entirely conceals. This is why production SLAs and alerting are almost always defined in terms of percentiles (e.g. "P95 latency must stay under 3 seconds") rather than averages, and why dashboards should always plot percentile lines, not just a mean, when visualizing latency over time.
