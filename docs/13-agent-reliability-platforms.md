# Agent Reliability Platforms — LangSmith, Guardrails AI and Temporal

> This guide covers the three platforms in the "credibility stack" for an AI-agent talk that don't yet have a dedicated deep-dive elsewhere in this repo: **LangSmith** (tracing/eval), **Guardrails AI** (structured output validation) and **Temporal** (durable execution). The other three — **LangGraph** (stateful agent workflows), **DeepEval** (automated evaluation) and **OpenTelemetry** (vendor-neutral traces/metrics/logs) — already have full guides at [`05-agent-frameworks.md`](05-agent-frameworks.md), [`08-evaluation.md`](08-evaluation.md) and [`09-observability.md`](09-observability.md) respectively. §7 below gives a short, talk-ready summary of those three plus a narrative arc for presenting all six together.

## 1. Fundamentals

An agent that runs once in a demo and an agent that runs in production are different engineering problems. The demo only has to work; production has to **keep working** — across model hiccups, flaky tools, crashed processes, bad inputs, and six months of nobody looking at it. Three failure categories show up over and over once agents leave the notebook: (1) you can't tell *what the agent actually did* when a user reports a bad answer — this is an **observability** gap; (2) the agent's output doesn't conform to what the downstream system expects (invalid JSON, a hallucinated field, leaked PII) — this is a **validation** gap; (3) a long-running, multi-step agent process dies partway through (pod eviction, provider timeout, deploy) and either silently loses work or duplicates it — this is a **durable-execution** gap. LangSmith, Guardrails AI and Temporal each solve one of these three gaps, and in practice you need all three plus eval (DeepEval) and orchestration (LangGraph) to call an agent "production-grade."

**LangSmith** is LangChain's managed observability and evaluation platform — the LLM-specific sibling of Langfuse (see `09-observability.md`), built by the same team that makes LangChain/LangGraph and therefore auto-instrumented with near-zero setup if you're already using those libraries. It captures nested traces of every chain/tool/LLM call, lets you build datasets from production traces, run offline evaluations against those datasets, and A/B test prompts — all from the same UI.

**Guardrails AI** is an open-source Python framework that wraps an LLM call with declared *output validators* — JSON schema conformance, regex/format checks, PII detection, profanity/toxicity filters, "is this grounded in the provided source text" checks — and defines what happens when a validation fails: raise, filter the bad field out, or automatically re-ask the model with the validation error appended to the prompt. It turns "I hope the model returns valid JSON" into an enforced contract with automatic retry.

**Temporal** is a durable execution platform originally built for general distributed-systems orchestration (it predates the LLM wave — it's used for payment processing, order fulfillment, CI/CD pipelines) and has become popular for agents because its core guarantee — a *workflow* is automatically checkpointed after every step so it can resume from exactly where it left off after a crash, with built-in retry policies — maps perfectly onto "a multi-step agent loop that calls an LLM, calls a tool, waits for a human, calls another LLM, and must not lose state if any one of those steps fails or the process restarts."

## 2. Architecture

### How the three fit around an agent

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Temporal Workflow                           │
│   (durable, checkpointed, survives crashes/restarts/deploys)        │
│                                                                       │
│   Activity: call LLM ──▶ Activity: call tool ──▶ Activity: call LLM  │
│        │                       │                        │           │
│        ▼                       ▼                        ▼           │
│   ┌─────────────┐        ┌─────────────┐          ┌─────────────┐   │
│   │ Guardrails   │        │  (ordinary   │          │ Guardrails   │  │
│   │ validate     │        │   business   │          │ validate     │  │
│   │ output JSON  │        │   logic)     │          │ final answer │  │
│   │ → re-ask on  │        │              │          │ → re-ask on  │  │
│   │   failure    │        │              │          │   failure    │  │
│   └─────────────┘        └─────────────┘          └─────────────┘   │
│        │                                                   │        │
│        └───────────────────────┬───────────────────────────┘        │
│                                 ▼                                    │
│                    every call traced to LangSmith                    │
│              (prompt, completion, tokens, cost, latency, dataset)    │
└─────────────────────────────────────────────────────────────────────┘
```

Temporal owns *process* reliability (did the overall workflow complete, exactly once, despite crashes). Guardrails owns *payload* reliability (is each individual LLM response well-formed and safe). LangSmith owns *visibility* (what happened, how much did it cost, is it getting better or worse over time). They are complementary, not competing — a Temporal workflow activity typically wraps an LLM call that is itself Guardrails-validated and LangSmith-traced.

### LangSmith trace/dataset/eval model

```
Project (e.g. "support-agent-prod")
 └── Run (one request = root span)
      ├── Run: LLM call "classify_intent" (prompt, completion, tokens, $cost, latency)
      ├── Run: Tool call "lookup_order"
      ├── Run: LLM call "generate_reply"
      └── Feedback: "correctness" = 1 (attached by a user, a rule, or an LLM judge)

Dataset ("golden-support-queries")  ◀── built from production runs or curated by hand
 └── Example { inputs, reference_outputs }
      └── Experiment run: same dataset × new prompt version → compare scores across versions
```

### Guardrails validation/re-ask loop

```
Prompt + Pydantic/RAIL schema
        │
        ▼
   LLM call  ──▶  raw output
        │
        ▼
 ┌─────────────────────┐   fail   ┌───────────────────────────────┐
 │ Run validators       │ ───────▶│ on_fail="reask": append error  │
 │ (schema, PII, custom)│         │ to prompt, call LLM again      │
 └─────────────────────┘         │ (bounded retry count)           │
        │ pass                    └───────────────────────────────┘
        ▼
  Validated, typed object returned to caller
```

### Temporal workflow/activity model

```
Temporal Server (persists event history for every workflow execution)
        ▲  polls task queue              │ records every step
        │                                 ▼
┌───────────────┐   schedules    ┌─────────────────────┐
│  Worker process │◀─────────────│  Workflow definition  │ (deterministic orchestration code —
│  (your code)    │──────────────▶│  (e.g. AgentWorkflow) │  no direct I/O, just calls Activities)
└───────────────┘   executes     └─────────────────────┘
        │
        ▼
  Activities (LLM calls, tool calls, DB writes — all the actual I/O,
  each individually retried per its own RetryPolicy, each result
  recorded in history so a workflow replay never re-executes a
  completed activity — this is how a crash mid-workflow resumes
  exactly where it left off instead of restarting from scratch)
```

## 3. Implementation — Worked Examples

### 3.1 LangSmith: zero-config tracing + a custom span

```python
# pip install langsmith langchain-openai
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "ls__..."
os.environ["LANGCHAIN_PROJECT"] = "support-agent-prod"

from langsmith import traceable
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")  # auto-traced because tracing is enabled above

@traceable(name="lookup_order", run_type="tool")
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": "shipped"}

@traceable(name="handle_support_query")
def handle_support_query(question: str, order_id: str) -> str:
    order = lookup_order(order_id)
    response = llm.invoke(
        f"Order status: {order}. Answer the customer's question: {question}"
    )
    return response.content

handle_support_query("Where is my package?", "ORD-123")
# Every call above nests under one trace in the LangSmith UI:
# handle_support_query -> lookup_order (tool) -> ChatOpenAI (generation, tokens+cost shown)
```

### 3.2 LangSmith: build a dataset from production and run an offline eval

```python
from langsmith import Client
from langsmith.evaluation import evaluate

client = Client()

# Curate a dataset from real traces that got positive user feedback
dataset = client.create_dataset("golden-support-queries")
client.create_examples(
    inputs=[{"question": "Where is my package?", "order_id": "ORD-123"}],
    outputs=[{"expected": "shipped"}],
    dataset_id=dataset.id,
)

def correctness(run, example) -> dict:
    predicted = run.outputs["output"]
    expected = example.outputs["expected"]
    return {"key": "correctness", "score": float(expected in predicted)}

results = evaluate(
    lambda inputs: {"output": handle_support_query(**inputs)},
    data="golden-support-queries",
    evaluators=[correctness],
    experiment_prefix="prompt-v2",
)
# Compare experiment_prefix "prompt-v1" vs "prompt-v2" scores side by side in the UI
# before promoting a prompt change — this is the regression-testing story.
```

### 3.3 Guardrails AI: enforce a structured, validated output with auto re-ask

```python
# pip install guardrails-ai
# guardrails hub install hub://guardrails/valid_json hub://guardrails/detect_pii
from pydantic import BaseModel, Field
from guardrails import Guard
from guardrails.hub import DetectPII

class SupportTicket(BaseModel):
    category: str = Field(description="billing | shipping | technical")
    priority: str = Field(description="low | medium | high")
    summary: str

guard = Guard.for_pydantic(
    output_class=SupportTicket,
    validators=[DetectPII(pii_entities=["EMAIL_ADDRESS", "PHONE_NUMBER"], on_fail="fix")],
)

result = guard(
    llm_api=openai_chat_completion,  # your model call function
    prompt="Classify this ticket: 'My package never arrived, call me at 555-0199'",
)
print(result.validated_output)
# {"category": "shipping", "priority": "medium", "summary": "Package never arrived"}
# the phone number is stripped/masked by DetectPII before it reaches downstream systems,
# and if the model had returned malformed JSON, Guardrails would have automatically
# re-prompted with the validation error instead of raising to the caller.
```

### 3.4 Temporal: a durable multi-step agent workflow

```python
# pip install temporalio
from datetime import timedelta
from temporalio import workflow, activity
from temporalio.common import RetryPolicy

@activity.defn
async def call_llm(prompt: str) -> str:
    # any transient provider error here is retried per the policy below
    # without the workflow losing its place
    return await my_llm_client.complete(prompt)

@activity.defn
async def call_tool(order_id: str) -> dict:
    return await my_tool_client.lookup_order(order_id)

@workflow.defn
class AgentWorkflow:
    @workflow.run
    async def run(self, question: str, order_id: str) -> str:
        retry = RetryPolicy(maximum_attempts=3, backoff_coefficient=2.0)

        order = await workflow.execute_activity(
            call_tool, order_id,
            start_to_close_timeout=timedelta(seconds=10), retry_policy=retry,
        )
        # if the worker process crashes right here, Temporal replays history,
        # sees call_tool already completed, and resumes at the next line —
        # call_tool is NOT re-executed.
        answer = await workflow.execute_activity(
            call_llm, f"Order: {order}. Question: {question}",
            start_to_close_timeout=timedelta(seconds=30), retry_policy=retry,
        )
        return answer

# Starting it:
# handle = await client.start_workflow(AgentWorkflow.run, "Where's my order?", "ORD-123",
#                                       id="support-ORD-123", task_queue="agents")
```

### 3.5 Temporal: human-in-the-loop via signals

```python
@workflow.defn
class ApprovalWorkflow:
    def __init__(self) -> None:
        self._approved: bool | None = None

    @workflow.signal
    def approve(self, decision: bool) -> None:
        self._approved = decision  # external system calls this when a human responds

    @workflow.run
    async def run(self, draft_refund: dict) -> str:
        await workflow.wait_condition(lambda: self._approved is not None)
        # the workflow can sit here paused for minutes, hours, or days —
        # no process needs to stay alive blocking on it; Temporal persists
        # the wait and wakes the workflow when the signal arrives
        return "refund issued" if self._approved else "refund denied"
```

## 4. Performance

LangSmith trace ingestion is async and batched client-side, so instrumenting it adds single-digit milliseconds of overhead per call in the hot path — the real cost to watch is the volume of trace data at high QPS, which is why production deployments sample (trace 100% of errors/slow requests, a percentage of the rest) rather than tracing every single call at full fidelity forever. Guardrails adds the latency of however many validators you run (schema checks are near-free; LLM-based validators like "is this grounded" or PII-detection models add tens to hundreds of ms) plus, on failure, a full extra LLM round trip per re-ask — bound this with a `max_reasks` so a persistently malformed response fails fast instead of silently burning cost and latency in a retry loop. Temporal's overhead is per-activity: each activity completion is a durable write to Temporal's event history (backed by Cassandra/PostgreSQL/MySQL under the hood), which is why workflows are designed around coarse-grained activities ("call the LLM," "call the tool") rather than wrapping every line of code — too many tiny activities inflates history size and history replay time, which is Temporal's main scaling knob to watch (use Continue-As-New to reset history for very long-running workflows).

## 5. Production

Run LangSmith (or Langfuse) and Guardrails together rather than choosing one: LangSmith tells you *that* 2% of responses are failing validation and lets you inspect exactly which ones and why; Guardrails is the thing actually preventing those 2% from reaching users unvalidated. Alert on Guardrails re-ask rate climbing — a sudden jump usually means a prompt regression or a model version change broke your output format, and you want that page before users notice broken JSON downstream, not after. For Temporal, run workers behind the same deploy pipeline as everything else but remember that in-flight workflows survive worker restarts/redeploys by design — a bad deploy of workflow *code* (not activity code) is the one thing that can't safely roll forward without a compatibility strategy (Temporal's "workflow versioning" / patching APIs exist specifically for this: never change deployed workflow logic in a way that changes its deterministic execution path without a version gate, or in-flight workflows can fail replay). Combine all three with OpenTelemetry at the infrastructure layer (HTTP, DB, queue spans) so LLM-specific traces (LangSmith) and general service traces (OTel) can be correlated by trace/request ID when an incident spans both (see `09-observability.md` §5 for correlation-ID patterns).

## 6. Trade-offs

**LangSmith vs Langfuse vs raw OpenTelemetry**: LangSmith has the tightest integration if your stack is already LangChain/LangGraph and the best built-in dataset/eval workflow; Langfuse is framework-agnostic, self-hostable (important for data residency), and OTel-compatible; raw OTel with a generic backend is the most vendor-neutral but requires you to build LLM-specific views (cost, tokens, prompt) yourself. Pick LangSmith when you're committed to the LangChain ecosystem and want the fastest path to prompt-level regression testing; pick Langfuse/OTel when you need self-hosting or multi-framework support.

**Guardrails AI vs "just ask the model for JSON" vs provider-native structured output (OpenAI/Anthropic JSON mode or function calling)**: Native structured-output modes are cheaper (no extra validator latency, often no re-ask needed) and should be your first line of defense when the provider supports them well. Guardrails earns its place on top for checks native modes don't cover — PII/toxicity/grounding validation, custom business-rule validators, and provider portability (same validation logic regardless of which model generated the output) — and as a safety net that catches the cases where even "JSON mode" occasionally still drifts.

**Temporal vs a simple retry decorator vs a task queue (Celery/RQ) vs LangGraph's own persistence**: A retry decorator handles single-step transient failures but loses all state if the *process* dies mid-multi-step-workflow. A task queue gives you distributed execution but not automatic resumption of a multi-step sequence from its exact last completed step. LangGraph has its own checkpointing (via a checkpointer like Postgres/SQLite) which covers "resume an agent's graph state after an interruption" for many single-service deployments — simpler to adopt if you're already all-in on LangGraph and don't need cross-language workers, long human-in-the-loop waits spanning days, or Temporal's stronger exactly-once/versioning guarantees. Reach for Temporal specifically when workflows are long-running (minutes to days), must survive full redeploys without losing progress, involve human-in-the-loop waits, or need strict retry/versioning semantics that a lighter checkpointer doesn't guarantee.

## 7. The other three, in brief (for the talk's narrative arc)

- **LangGraph** — full guide: [`05-agent-frameworks.md`](05-agent-frameworks.md). Graph-based orchestration for stateful agents: nodes are steps, edges carry control flow (including cycles for ReAct-style loops), and a shared state object flows through the graph. This is where you *build* the agent's reasoning structure.
- **DeepEval** — full guide: [`08-evaluation.md`](08-evaluation.md). "pytest for LLMs" — asserts on metrics like hallucination, answer relevancy, faithfulness and bias, runs in CI, and gates deploys on regression. This is where you *prove* the agent still behaves after a change, before it ships.
- **OpenTelemetry** — full guide: [`09-observability.md`](09-observability.md). The vendor-neutral traces/metrics/logs standard underlying most LLM observability backends (including how Langfuse and increasingly LangSmith ingest telemetry). This is the instrumentation backbone that ties the LLM-specific tools to the rest of your infrastructure's monitoring.

**Suggested narrative arc for the talk:** build the agent's reasoning with **LangGraph** → enforce its output contract with **Guardrails AI** → observe every call with **LangSmith** (or Langfuse/OTel) → prove it doesn't regress with **DeepEval** in CI → run it reliably and resumably in production with **Temporal**. Five tools, five distinct failure modes they each close.

## Practical Projects (fully worked)

### Project 1 — Instrument an existing agent with LangSmith in under 10 minutes
Take any LangChain/LangGraph agent, set the three `LANGCHAIN_*` environment variables from §3.1, run one request, and open the LangSmith UI. Identify the single most expensive span (usually the final generation call) and the single slowest span, and write one sentence on what you'd optimize first and why.

### Project 2 — Build a 20-example golden dataset and compare two prompts
Export 20 real or synthetic question/answer pairs for your agent's domain, load them as a LangSmith dataset (§3.2), write a correctness evaluator function, and run the same dataset against two prompt versions. Report which version scores higher and whether the difference is large enough to be meaningful versus noise from a handful of examples.

### Project 3 — Add Guardrails validation to an agent that currently returns raw JSON via string parsing
Replace a `json.loads(response)` call (which throws on any malformed output) with a Guardrails `Guard` using a Pydantic schema and `on_fail="reask"`. Deliberately lower the model's temperature to provoke occasional malformed output, and confirm the re-ask recovers automatically, logging how many requests needed a re-ask out of 50 attempts.

### Project 4 — Add a PII-detection validator and verify it catches a leak
Using `DetectPII` from Guardrails Hub, feed the agent five prompts that would naturally cause it to echo back a phone number or email address, and confirm the validator masks or strips them before the response is returned. Document the trade-off: how much latency did the added validator cost per call?

### Project 5 — Convert a linear multi-step agent script into a Temporal workflow
Take a plain Python script that calls an LLM, then a tool, then the LLM again, and restructure it into a `@workflow.defn` with two `@activity.defn` calls (§3.4). Kill the worker process mid-execution (after the first activity completes but before the second starts) and restart it; confirm in the Temporal UI that the workflow resumed without re-running the completed activity.

### Project 6 — Add a human-in-the-loop approval step with a Temporal signal
Extend Project 5's workflow so that before the final tool call (e.g., "issue a refund"), it pauses using `workflow.wait_condition` and a `@workflow.signal` handler (§3.5). Send the approval signal manually via the Temporal CLI or SDK after a delay, and confirm the workflow resumes exactly where it paused.

## Interview Q&A (with real answers)

**Q: What's the difference between LangSmith and Langfuse, and when would you pick one over the other?**
A: Both provide LLM-specific tracing (nested spans for chains/tools/generations), token/cost tracking, and dataset-based evaluation. LangSmith is tightest when you're already using LangChain/LangGraph — it's built by the same team and auto-instruments those libraries with almost no setup. Langfuse is framework-agnostic, open-source and self-hostable, which matters if you have data-residency requirements or use multiple agent frameworks across teams. I'd pick LangSmith for a LangChain-committed stack prioritizing fast prompt-regression workflows, and Langfuse when self-hosting or framework neutrality is a hard requirement.

**Q: How does Guardrails AI actually enforce structure — does it just reject bad output?**
A: It wraps the LLM call in a declared schema (Pydantic model or RAIL spec) plus a list of validators. On the first response, each validator runs against the parsed output; if one fails, the configured `on_fail` behavior decides what happens — `exception` raises to the caller, `fix`/`filter` programmatically corrects or strips the offending field, and `reask` automatically sends a new request to the model with the validation error appended, bounded by a max retry count. So it's not just rejection — the default pattern in production is auto-correction via re-ask, which is why it reduces malformed-output rates without requiring manual intervention on every failure.

**Q: Why would you use Temporal instead of just retrying failed steps in your application code?**
A: A retry decorator only survives failures within the same process and the same execution attempt — if the process itself crashes or gets redeployed mid-workflow, all in-memory state is gone and you either restart from scratch or need to build your own persistence layer to resume. Temporal persists an event history of every workflow after each completed step, so when a worker crashes and a new one picks up the task, it replays the history, recognizes which activities already completed, and resumes exactly where execution left off — without re-running completed steps. That's a stronger guarantee than retry logic alone, and it comes with built-in per-activity retry policies, timeouts, and human-in-the-loop waiting via signals, which would otherwise be a substantial amount of custom infrastructure to build.

**Q: In a production agent system, which of LangSmith, Guardrails, and Temporal would you add first, and why?**
A: Observability first — you can't safely add validation or durability guarantees to a system you can't see into, and in early production you need to know what's actually going wrong before deciding how to fix it structurally. So: LangSmith/Langfuse tracing first to characterize failure modes, Guardrails next once you've identified which output-shape failures are actually happening and costing you (not speculative ones), and Temporal once workflows are long-running or complex enough that process crashes and partial-completion are a real, observed source of lost work — adding Temporal to a single stateless request/response agent that completes in under a second is usually unnecessary complexity.

**Q: What's a failure mode specific to the "re-ask" pattern in Guardrails that you need to guard against?**
A: Unbounded re-ask loops — if a model consistently can't satisfy a validator (e.g., the schema is ambiguous or the model is simply bad at the task), re-asking indefinitely burns latency and cost on every single request without ever succeeding. Always set a `max_reasks` bound, and treat "exhausted re-asks" as its own observable failure mode (log/alert on it) rather than letting it silently degrade to raising an exception or returning a default after several expensive, slow attempts per request.
