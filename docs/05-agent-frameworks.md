# Agent Frameworks — OpenAI Agents SDK and LangGraph

## 1. Fundamentals

An **LLM call** takes input, produces output, and stops — it has no concept of "did this actually work," no ability
to take a second action based on the result, and no persistent state across calls unless you build that yourself. An
**agent** is a system that wraps an LLM in a loop: the model observes the current state (including results of prior
actions), decides whether it needs to take an action (usually by calling a tool), the application executes that
action, feeds the result back, and the loop continues until the model decides the task is complete or a stopping
condition is hit. The entire discipline of "agent frameworks" exists to manage the bookkeeping this loop requires:
tracking conversation/tool-call state, deciding when to stop, handling tool failures, coordinating multiple
specialized models/roles, and making the whole thing debuggable and auditable — none of which the raw LLM API gives
you for free.

The simplest and most influential agent pattern is **ReAct** (Reason + Act): at each step the model emits a
"thought" (reasoning about what to do next), an "action" (a tool call), observes the "observation" (the tool's
result), and loops. This interleaving of explicit reasoning with action is what lets an LLM solve multi-step tasks
like "find the current exchange rate, then convert $500" — the model can't do currency lookups itself, but it can
reason about *when* it needs to, call a tool to do it, and reason about the result. More sophisticated variants
exist: **plan-and-execute** separates planning (produce a full multi-step plan upfront) from execution (carry out
each step, replanning only if something goes wrong) — this is more token-efficient and more predictable than
re-reasoning from scratch at every single step, but less adaptive to surprises. **Reflection** adds a self-critique
step where the model reviews its own output before finalizing it, which measurably improves quality on tasks like
code generation and writing at the cost of extra latency and tokens.

**State management and memory** are where naive agent implementations break down in production. "Short-term memory"
is the current conversation/task context — the running list of messages, tool calls, and observations in the
current session. "Long-term memory" is information that needs to persist *across* sessions: user preferences, facts
learned in a previous conversation, or a running summary of a long-running task that's too large to keep verbatim in
context. Frameworks like LangGraph make this explicit via **checkpointing** (persisting the full graph state to a
database after every step) so that a conversation can be resumed exactly where it left off — even after a process
restart — and so that you can implement human-in-the-loop approval without losing state while waiting for a human.

**Multi-agent systems** exist because a single model instance juggling "search the web," "write code," "review the
code," and "talk to the user" in one undifferentiated prompt tends to perform worse than specialized sub-agents each
with a narrow system prompt and toolset — this mirrors the software engineering principle of separation of concerns.
The two dominant multi-agent topologies are **supervisor/orchestrator** (a coordinating agent decides which
specialist to delegate to and synthesizes their outputs) and **handoff/routing** (control is explicitly transferred
from one agent to another, which then owns the conversation until it hands off again or finishes) — OpenAI's Agents
SDK is built explicitly around the handoff primitive, while LangGraph is general enough to express both supervisor
and handoff patterns as graphs. **Hierarchical agents** nest this recursively: a top-level supervisor delegates to
mid-level supervisors, which delegate to worker agents — useful for genuinely large, decomposable tasks, but adds
latency and cost at every level, so it should be reserved for tasks that actually need that decomposition.

Why does this matter practically? Because naive "just let the LLM call tools in a while loop" code has real failure
modes you must engineer around: infinite loops (the model keeps calling the same tool with no termination
condition), tool call hallucination (the model invents arguments or calls a tool that doesn't exist), state
corruption in multi-turn conversations, non-idempotent side effects (calling "send_email" twice because of a retry),
runaway cost (an agent loop that takes 40 LLM calls to answer a question that should take 3), and the need for human
oversight before consequential actions (deleting data, sending money, publishing content). OpenAI's Agents SDK and
LangGraph both exist to give you first-class primitives — guardrails, interrupts, checkpointing, tracing — to manage
these failure modes rather than hand-rolling them per project.

## 2. Architecture

### The basic agent loop

```
┌──────────────────────────────────────────────────────────┐
│                       Agent Loop                          │
│                                                             │
│   ┌─────────┐    ┌──────────┐    ┌───────────────────┐   │
│   │  State   │───▶│   LLM     │──▶│ Decision: respond   │   │
│   │ (history,│    │ (reason)  │    │  OR call a tool     │   │
│   │  memory) │    └──────────┘    └──────────┬──────────┘   │
│   └────▲────┘                                 │              │
│        │                        tool call?     │ final answer│
│        │                      ┌────────────────┘             │
│        │                      ▼                              │
│        │              ┌──────────────┐                       │
│        │              │  Execute tool │                       │
│        │              │ (search, code,│                       │
│        │              │  API, etc.)   │                       │
│        │              └──────┬───────┘                       │
│        │                     │ observation                   │
│        └─────────────────────┘                                │
└──────────────────────────────────────────────────────────┘
                              │
                        exit condition:
                        - model returns final answer
                        - max iterations reached
                        - guardrail trips
```

### OpenAI Agents SDK architecture

The SDK's core primitives map directly onto this loop with three key additions: **Agents** (an LLM configuration:
model, instructions, tools, and optionally sub-agents it can hand off to), **Handoffs** (a typed mechanism for one
agent to transfer control — and conversation ownership — to another agent, used for routing: a triage agent hands
off to a billing agent or a technical-support agent), and **Guardrails** (input/output validation functions that run
in parallel with the main agent and can halt execution early — e.g., rejecting a request before the expensive main
agent even runs, or blocking a response before it reaches the user). A **Runner** executes the loop; **Sessions**
provide automatic conversation-history persistence across `Runner.run()` calls; **Tracing** captures every step
(LLM calls, tool calls, handoffs) for a visual debugging timeline.

```
   Triage Agent (instructions + guardrail)
        │
        ├── handoff ──▶ Billing Agent (tools: get_invoice, issue_refund)
        │
        └── handoff ──▶ Tech Support Agent (tools: restart_service, check_status)
```

### LangGraph architecture

LangGraph models the agent as an explicit **graph**: **nodes** are functions (often an LLM call or a tool-execution
step) that take the current **state** (a typed object, usually a `TypedDict` or Pydantic model) and return a partial
state update; **edges** connect nodes, and **conditional edges** route based on the state (e.g., "if the last message
has tool calls, go to the tool-execution node; otherwise go to END"). This is strictly more general than a fixed
loop — you can express branching, parallel fan-out/fan-in, cycles (the agent loop itself is a cycle: LLM → tools →
LLM → ...), and subgraphs (a whole graph embedded as a single node in a larger graph, which is how you compose
multi-agent systems). A **checkpointer** persists the state after every node execution, which is what enables
pausing for human approval (`interrupt`) and resuming later, potentially from a different process entirely.

```mermaid
graph TD
    START --> Agent[LLM node: reason / decide]
    Agent -->|tool_calls present| Tools[Tool execution node]
    Agent -->|no tool_calls| END
    Tools --> Agent
```

## 3. Implementation — Worked Examples

### 3.1 OpenAI Agents SDK — basic agent with tools

```python
# pip install openai-agents
import asyncio
from agents import Agent, Runner, function_tool

@function_tool
def get_stock_price(ticker: str) -> str:
    """Look up the current price for a stock ticker."""
    # In reality, call a real market-data API.
    prices = {"MSFT": 441.58, "AAPL": 227.63, "GOOGL": 171.05}
    return f"{ticker}: ${prices.get(ticker.upper(), 'unknown')}"

agent = Agent(
    name="Market Assistant",
    instructions="You help users look up stock prices. Always use the tool; never guess a price.",
    tools=[get_stock_price],
)

async def main():
    result = await Runner.run(agent, "What's MSFT trading at right now?")
    print(result.final_output)

asyncio.run(main())
```

### 3.2 Handoffs — triage routing between specialist agents

```python
from agents import Agent, Runner, function_tool
import asyncio

@function_tool
def get_invoice(customer_id: str) -> str:
    return f"Invoice for {customer_id}: $129.99, due 2026-12-15"

@function_tool
def restart_service(service_name: str) -> str:
    return f"{service_name} restarted successfully"

billing_agent = Agent(
    name="Billing Agent",
    instructions="You handle billing questions: invoices, refunds, payment issues.",
    tools=[get_invoice],
)

tech_agent = Agent(
    name="Tech Support Agent",
    instructions="You handle technical issues: outages, errors, restarts.",
    tools=[restart_service],
)

triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "Determine whether the user's request is a billing question or a technical issue, "
        "and hand off to the appropriate specialist agent. Do not try to answer it yourself."
    ),
    handoffs=[billing_agent, tech_agent],
)

async def main():
    result = await Runner.run(triage_agent, "My invoice for customer C-4471 looks wrong, can you check it?")
    print(result.final_output)
    print("last agent:", result.last_agent.name)

asyncio.run(main())
```

### 3.3 Guardrails — rejecting unsafe or off-policy requests early

```python
from agents import Agent, Runner, GuardrailFunctionOutput, InputGuardrail
from pydantic import BaseModel
import asyncio

class OffTopicCheck(BaseModel):
    is_off_topic: bool
    reasoning: str

guardrail_agent = Agent(
    name="Off-topic checker",
    instructions="Decide if the user's message is about anything other than Acme Corp's products.",
    output_type=OffTopicCheck,
)

async def off_topic_guardrail(ctx, agent, input_text):
    result = await Runner.run(guardrail_agent, input_text, context=ctx.context)
    output = result.final_output_as(OffTopicCheck)
    return GuardrailFunctionOutput(
        output_info=output,
        tripwire_triggered=output.is_off_topic,
    )

support_agent = Agent(
    name="Acme Support Agent",
    instructions="Answer questions strictly about Acme Corp products.",
    input_guardrails=[InputGuardrail(guardrail_function=off_topic_guardrail)],
)

async def main():
    try:
        result = await Runner.run(support_agent, "Can you help me write a poem about the moon?")
        print(result.final_output)
    except Exception as e:
        print("guardrail tripped:", e)

asyncio.run(main())
```

### 3.4 Sessions — automatic multi-turn memory

```python
from agents import Agent, Runner, SQLiteSession
import asyncio

agent = Agent(name="Assistant", instructions="Be helpful and remember prior context in this session.")
session = SQLiteSession("user-42-session", "agent_sessions.db")  # persists to disk across process restarts

async def main():
    r1 = await Runner.run(agent, "My name is Priya and I work on the payments team.", session=session)
    print(r1.final_output)
    r2 = await Runner.run(agent, "What team do I work on?", session=session)
    print(r2.final_output)  # correctly recalls "payments team" from session history

asyncio.run(main())
```

### 3.5 LangGraph — minimal ReAct-style agent with StateGraph

```python
# pip install langgraph langchain-core langchain-openai
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def search_docs(query: str) -> str:
    """Search internal documentation for a query."""
    return f"Top result for '{query}': See runbook section 4.2 on database failover."

llm = ChatOpenAI(model="gpt-4o-mini").bind_tools([search_docs])

def call_model(state: AgentState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    return "tools" if getattr(last_message, "tool_calls", None) else END

graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", ToolNode([search_docs]))
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile()

result = app.invoke({"messages": [HumanMessage(content="How do I handle a database failover?")]})
print(result["messages"][-1].content)
```

### 3.6 LangGraph — checkpointing for persistence and resumability

```python
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)
app = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "conversation-77"}}
app.invoke({"messages": [HumanMessage(content="How do I handle a database failover?")]}, config=config)
# Later — even after a process restart — resuming with the same thread_id continues the conversation:
app.invoke({"messages": [HumanMessage(content="What section number was that again?")]}, config=config)
print(app.get_state(config).values["messages"][-1].content)
```

### 3.7 LangGraph — human-in-the-loop approval via `interrupt`

```python
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

class ApprovalState(TypedDict):
    messages: Annotated[list, add_messages]
    pending_action: str

def propose_action(state: ApprovalState):
    return {"pending_action": "DELETE production database backup older than 90 days"}

def human_approval(state: ApprovalState):
    decision = interrupt({"action": state["pending_action"], "question": "Approve this action?"})
    if decision != "approve":
        raise RuntimeError("Action rejected by human reviewer")
    return {"messages": [f"Approved and executed: {state['pending_action']}"]}

approval_graph = StateGraph(ApprovalState)
approval_graph.add_node("propose", propose_action)
approval_graph.add_node("approve_gate", human_approval)
approval_graph.set_entry_point("propose")
approval_graph.add_edge("propose", "approve_gate")
approval_graph.add_edge("approve_gate", END)

checkpointer = MemorySaver()
approval_app = approval_graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "deletion-request-1"}}
result = approval_app.invoke({"messages": []}, config=config)
print(result)  # execution pauses at the interrupt() call

# ... later, a human reviews and approves via a separate process/request:
final = approval_app.invoke(Command(resume="approve"), config=config)
print(final["messages"][-1].content)
```

### 3.8 LangGraph — supervisor + worker multi-agent system

```python
from langchain_core.messages import SystemMessage
from typing import Literal

class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next_worker: str

researcher_llm = ChatOpenAI(model="gpt-4o-mini")
writer_llm = ChatOpenAI(model="gpt-4o-mini")
supervisor_llm = ChatOpenAI(model="gpt-4o-mini")

def researcher_node(state: SupervisorState):
    resp = researcher_llm.invoke(
        [SystemMessage(content="You research facts and report findings concisely.")] + state["messages"]
    )
    return {"messages": [resp]}

def writer_node(state: SupervisorState):
    resp = writer_llm.invoke(
        [SystemMessage(content="You write a polished final answer from the research provided.")] + state["messages"]
    )
    return {"messages": [resp]}

def supervisor_node(state: SupervisorState) -> dict:
    decision_prompt = (
        "Given the conversation so far, decide the next step: "
        "'researcher' if more facts are needed, 'writer' if ready to produce the final answer, "
        "or 'done' if the writer has already produced a final answer. Reply with exactly one word."
    )
    resp = supervisor_llm.invoke(state["messages"] + [SystemMessage(content=decision_prompt)])
    choice = resp.content.strip().lower()
    return {"next_worker": choice if choice in ("researcher", "writer", "done") else "done"}

def route(state: SupervisorState) -> Literal["researcher", "writer", "__end__"]:
    return END if state["next_worker"] == "done" else state["next_worker"]

multi_agent_graph = StateGraph(SupervisorState)
multi_agent_graph.add_node("supervisor", supervisor_node)
multi_agent_graph.add_node("researcher", researcher_node)
multi_agent_graph.add_node("writer", writer_node)
multi_agent_graph.set_entry_point("supervisor")
multi_agent_graph.add_conditional_edges("supervisor", route, {"researcher": "researcher", "writer": "writer", END: END})
multi_agent_graph.add_edge("researcher", "supervisor")
multi_agent_graph.add_edge("writer", "supervisor")

multi_agent_app = multi_agent_graph.compile()
result = multi_agent_app.invoke({
    "messages": [HumanMessage(content="Write a short brief on why the CAP theorem matters for distributed databases.")],
    "next_worker": "",
})
print(result["messages"][-1].content)
```

## 4. Performance

Agent latency and cost are driven by **the number of LLM round-trips**, not just the size of each one — a ReAct
agent that needs 6 tool calls to answer a question makes 7 LLM calls (reasoning before each tool call plus the
final answer), each with its own TTFT and full prompt re-processed (since conversation history grows every turn).
This is why naive multi-agent systems can be 5-10x more expensive and slower than a single well-prompted agent for
tasks that don't actually need decomposition — always benchmark whether multi-agent decomposition earns its cost in
quality before shipping it.

```python
import time
from agents import Agent, Runner
import asyncio

async def benchmark_agent_run(agent, prompt: str):
    start = time.perf_counter()
    result = await Runner.run(agent, prompt)
    elapsed = time.perf_counter() - start
    num_llm_calls = len(result.raw_responses)
    print(f"elapsed: {elapsed:.2f}s | LLM calls: {num_llm_calls} | "
          f"avg per call: {elapsed/num_llm_calls:.2f}s")
    return result

# asyncio.run(benchmark_agent_run(agent, "Look up MSFT and AAPL prices and compare them."))
```

For LangGraph, instrument node-level timing by wrapping nodes:

```python
import functools
import time

def timed_node(name):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state):
            start = time.perf_counter()
            result = fn(state)
            print(f"[{name}] {time.perf_counter() - start:.2f}s")
            return result
        return wrapper
    return decorator

graph.add_node("agent", timed_node("agent")(call_model))
```

Key levers: **cap the loop** with an explicit max-iteration count (both SDKs support this — OpenAI Agents SDK via
`max_turns` on `Runner.run`, LangGraph via a recursion limit) so a misbehaving loop fails fast and cheaply rather
than running (and billing) indefinitely. Use **smaller/cheaper models for routing and tool-selection steps** (the
"should I call a tool" decision rarely needs a flagship model) and reserve the expensive model for the final
synthesis step. **Parallelize independent tool calls** — if an agent needs to look up three independent facts, issue
those tool calls concurrently rather than serially; both frameworks support parallel tool-call execution when the
model emits multiple tool calls in one turn.

## 5. Production

### Preventing infinite loops

```python
# OpenAI Agents SDK — bound iterations explicitly
result = await Runner.run(agent, user_input, max_turns=8)
# Raises MaxTurnsExceeded if the agent doesn't converge — catch and degrade gracefully.
```

```python
# LangGraph — set a recursion limit per invocation
try:
    app.invoke({"messages": [HumanMessage(content=user_input)]}, config={"recursion_limit": 15})
except Exception as e:
    if "Recursion limit" in str(e):
        print("Agent did not converge within budget; escalating to human review.")
```

### Tool failure handling — don't let one flaky tool kill the whole agent

```python
from langchain_core.tools import tool

@tool
def call_external_api(query: str) -> str:
    """Call a flaky external API with a bounded retry and a clear failure message the LLM can reason about."""
    import requests
    for attempt in range(3):
        try:
            resp = requests.get("https://api.example.com/search", params={"q": query}, timeout=5)
            resp.raise_for_status()
            return resp.json()["summary"]
        except Exception as e:
            if attempt == 2:
                # Return a structured error string rather than raising — lets the model decide
                # to retry differently, use another tool, or tell the user it couldn't complete the task.
                return f"ERROR: external API unavailable after 3 attempts ({e}). Try a different approach."
    return "ERROR: unreachable"
```

### Idempotency for side-effecting tools

```python
import hashlib

processed_actions = set()  # in production, back this with Redis/DB, not an in-process set

@tool
def issue_refund(order_id: str, amount: float, idempotency_key: str) -> str:
    """Issue a refund. Requires a caller-supplied idempotency_key to avoid double-refunding on retry."""
    if idempotency_key in processed_actions:
        return f"Refund for {order_id} was already processed (idempotency_key={idempotency_key}); skipping."
    processed_actions.add(idempotency_key)
    # ... actually call the payments API here ...
    return f"Refunded ${amount} for order {order_id}"
```

### Permissions and agent security

Never give an agent's tools more capability than the specific task requires — a "customer support agent" tool for
"look up order status" should hit a read-only, scoped API endpoint, not a general database connection. Validate and
sanitize all tool arguments the model produces before execution (the model can hallucinate or be manipulated via
prompt injection in retrieved/tool content into calling a tool with unintended arguments):

```python
@tool
def delete_file(path: str) -> str:
    """Delete a file. Restricted to the project's scratch directory only."""
    import os
    allowed_root = os.path.abspath("scratch_workspace")
    target = os.path.abspath(path)
    if not target.startswith(allowed_root):
        return f"ERROR: refused to delete '{path}' — outside allowed directory."
    os.remove(target)
    return f"Deleted {path}"
```

For any tool with real-world consequences (sending money, sending emails, deleting data, publishing content), require
a human-approval gate (section 3.7) rather than trusting fully autonomous execution, at least until the system has
a long track record and bounded blast radius.

### Tracing and observability

```python
# OpenAI Agents SDK has built-in tracing; view spans in the platform dashboard, or export them:
from agents import Runner, trace

with trace("customer_support_session"):
    result = await Runner.run(triage_agent, "My invoice looks wrong")
```

```python
# LangGraph — stream intermediate steps for debugging / live UI updates
for event in app.stream({"messages": [HumanMessage(content="How do I handle a database failover?")]}):
    for node_name, node_output in event.items():
        print(f"[{node_name}] -> {node_output}")
```

### Docker deployment for an agent service

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Mount a persistent volume for the checkpoint DB so conversations survive container restarts
VOLUME ["/app/data"]
ENV CHECKPOINT_DB_PATH=/app/data/checkpoints.db
CMD ["uvicorn", "agent_service:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
```

### Troubleshooting checklist

- **Agent loops forever**: check `max_turns`/recursion limit is set; check the tool's return format matches what
  the model expects (a malformed tool observation can make the model re-issue the same call repeatedly).
- **State appears lost between turns**: confirm you're passing the same `thread_id`/`session` consistently, and that
  your checkpointer backend (SQLite file, Postgres, Redis) is actually reachable and writable.
- **Wrong agent handles a request**: inspect the triage/supervisor's routing prompt; routing decisions from small
  models are noisier — consider few-shot examples in the routing instructions or a slightly larger routing model.
- **High latency**: use tracing to find whether time is in LLM calls (reduce turns, use smaller models for
  intermediate steps) or tool calls (profile/parallelize the tools themselves).

## 6. Trade-offs

| Dimension | OpenAI Agents SDK | LangGraph |
|---|---|---|
| Primary abstraction | Agents + Handoffs (conversation-ownership transfer) | Explicit state graph (nodes/edges) |
| Best fit | Conversational multi-agent systems, customer-facing routing/triage | Arbitrary workflow DAGs/cycles, complex branching logic, fine-grained control |
| Human-in-the-loop | Supported via custom guardrails/tool gating | First-class `interrupt`/`Command(resume=...)` primitive |
| Persistence | `Session` objects (SQLite/custom backends) | `Checkpointer` (memory/SQLite/Postgres), very mature |
| Provider lock-in | Primarily OpenAI models (though extensible) | Model-agnostic (works with any LangChain-compatible LLM) |
| Learning curve | Lower — fewer concepts, fast to prototype | Higher — graph/state modeling upfront, more power later |
| Debuggability | Built-in tracing dashboard | `stream()` events + LangSmith integration |
| Determinism / testability | Good for conversational flows | Excellent — graphs can be unit-tested node-by-node |

**When to use plain Python instead of either framework:** if your "agent" is really just "call tool A, then
unconditionally call tool B, then format the result" — i.e., there's no genuine LLM-driven branching — you don't
need an agent framework at all; a plain function with explicit control flow is simpler, faster, cheaper, and far
easier to test and reason about. Reach for an agent framework specifically when the *next action depends on the
model's judgment* in a way you can't hard-code, or when you need durable state/human-approval/multi-agent handoff
machinery the framework provides for free.

## Practical Projects (fully worked)

### Project 1: Research agent with a real web search tool
```python
# pip install openai-agents tavily-python
import os
from agents import Agent, Runner, function_tool
from tavily import TavilyClient
import asyncio

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

@function_tool
def web_search(query: str) -> str:
    """Search the web and return a short summary of top results."""
    results = tavily.search(query=query, max_results=3)
    return "\n".join(f"- {r['title']}: {r['content'][:200]}" for r in results["results"])

research_agent = Agent(
    name="Research Agent",
    instructions=(
        "You answer questions by searching the web when you don't already know the answer confidently. "
        "Cite which search result each fact came from."
    ),
    tools=[web_search],
)

async def main():
    result = await Runner.run(research_agent, "What was announced at the most recent major cloud provider conference?")
    print(result.final_output)

asyncio.run(main())
```

### Project 2: Agent using an external REST API
```python
from agents import Agent, Runner, function_tool
import requests
import asyncio

@function_tool
def get_github_repo_info(owner: str, repo: str) -> str:
    """Fetch star count and description for a public GitHub repository."""
    r = requests.get(f"https://api.github.com/repos/{owner}/{repo}", timeout=10)
    if r.status_code != 200:
        return f"ERROR: could not fetch {owner}/{repo} ({r.status_code})"
    data = r.json()
    return f"{owner}/{repo}: {data['stargazers_count']} stars — {data.get('description', 'no description')}"

github_agent = Agent(
    name="GitHub Info Agent",
    instructions="Answer questions about public GitHub repositories using the tool provided.",
    tools=[get_github_repo_info],
)

async def main():
    result = await Runner.run(github_agent, "How popular is the langgraph repo from langchain-ai?")
    print(result.final_output)

asyncio.run(main())
```

### Project 3: Multi-agent supervisor + worker workflow
See section 3.8 above (`multi_agent_app`) — a complete, runnable supervisor that routes between a researcher node
and a writer node in a loop until it decides the task is done, implemented as a real LangGraph `StateGraph`.

### Project 4: Human approval before consequential actions
See section 3.7 above (`approval_app`) — a complete, runnable graph that pauses execution via `interrupt()` before
executing a destructive action, and resumes only when a separate call supplies `Command(resume="approve")`,
demonstrating how a human reviewer (e.g., via a Slack approval button backed by a webhook) gates agent actions.

### Project 5: Stateful customer support agent with memory/checkpointing
```python
# Combines Sessions (OpenAI Agents SDK) for a simple durable support agent
from agents import Agent, Runner, SQLiteSession, function_tool
import asyncio

@function_tool
def lookup_order_status(order_id: str) -> str:
    orders = {"ORD-1001": "Shipped, arriving 2026-12-02", "ORD-1002": "Processing"}
    return orders.get(order_id, "Order not found")

support_agent = Agent(
    name="Support Agent",
    instructions=(
        "You are a customer support agent. Remember details the customer shares earlier in the "
        "conversation (like their order ID) and use lookup_order_status when asked about an order."
    ),
    tools=[lookup_order_status],
)

async def main():
    session = SQLiteSession("customer-8821", "support_sessions.db")
    await Runner.run(support_agent, "Hi, my order ID is ORD-1001.", session=session)
    r2 = await Runner.run(support_agent, "What's the status of my order?", session=session)
    print(r2.final_output)  # correctly resolves "my order" to ORD-1001 from session memory

asyncio.run(main())
```

## Interview Q&A (with real answers)

**Q: What's the difference between an agent and a simple LLM chain?**
A chain is a fixed, predetermined sequence of steps — step 1 always runs, then step 2, then step 3, regardless of
what the model or data says along the way; the control flow is written by the developer. An agent, by contrast, has
the model itself decide the control flow at runtime: whether to call a tool, which tool, with what arguments, how
many times, and when to stop. The practical test is "does the number and order of steps vary based on the input and
intermediate results, in a way the developer didn't hard-code?" — if yes, it's an agent; if the steps are the same
every time just with different data flowing through them, it's a chain (or just a pipeline) and doesn't need agent
machinery. This distinction matters for engineering effort: chains are deterministic and easy to test exhaustively;
agents require you to engineer around non-determinism — bounding loops, validating tool arguments, handling
unexpected branching — because you can't enumerate every path in advance.

**Q: When would you reach for LangGraph instead of just writing plain Python with a while loop and if-statements?**
Plain Python is perfectly adequate — and preferable — for a simple, linear ReAct loop: LLM call, check for tool
calls, execute, repeat, with a max-iteration cap. The case for LangGraph strengthens as complexity grows along
specific axes: you need **durable persistence** (resume a conversation after a process crash or across requests,
which means serializing state to a checkpointer rather than keeping it in a local variable); you need **human-in-
the-loop pausing** that can span an arbitrary amount of real time (minutes to days) without holding a process open,
which `interrupt`/checkpointing solves cleanly; your control flow is genuinely graph-shaped rather than a single
loop — multiple entry points, conditional branches to different subgraphs, parallel fan-out with fan-in merge
points; or you're building a multi-agent system where composing agents as subgraphs materially simplifies the code
versus manual orchestration. If none of those apply, a hand-rolled loop is simpler to read, debug, and onboard new
engineers to — don't adopt a framework's conceptual overhead (nodes, edges, typed state, checkpointers) for a
problem that doesn't need it.

**Q: How do you prevent infinite agent loops in production?**
Multiple layered defenses, because any single one can fail: (1) a hard iteration/turn cap enforced by the framework
(`max_turns` in the Agents SDK, `recursion_limit` in LangGraph) that raises an exception rather than looping forever
— always set this explicitly rather than trusting a default; (2) a cost/token budget cap tracked across the whole
run, independent of iteration count, since a few iterations with huge contexts can be as expensive as many small
ones; (3) detect repeated identical tool calls (same tool, same arguments, called twice in a row) and short-circuit
with an explicit message to the model like "you already called this with these exact arguments — the result was X,
do not repeat this call"; (4) design tool outputs to be maximally informative on failure, since vague error messages
are a common cause of the model retrying blindly rather than adapting its approach; (5) add a final fallback path —
if the loop hits its cap without reaching a natural stopping point, return a graceful "I wasn't able to complete this
within my step budget" response (possibly escalating to a human) rather than silently truncating or erroring
opaquely to the end user.

**Q: How do you manage agent state across a long-running or multi-turn interaction?**
Separate "what fits in the model's context window right now" from "what needs to persist beyond this single call."
For the current turn/task, state is the running message history (including tool calls and observations) — both
frameworks model this as a list that grows each step, and both let you truncate/summarize it once it gets too large
(e.g., replacing the oldest N turns with an LLM-generated summary, a common pattern for long support conversations).
For persistence across sessions or process restarts, use the framework's durable-state primitive — LangGraph's
checkpointer (backed by SQLite/Postgres/Redis in production, keyed by a `thread_id`) or the Agents SDK's `Session`
object — rather than keeping state in process memory, which is lost on restart and doesn't work across multiple
service replicas behind a load balancer. For information that should outlive even a single conversation thread
(user preferences, facts learned about a customer), store it in an explicit external data store (a user-profile
table, a vector store for semantic memory retrieval) that the agent reads from and writes to via its own tools,
rather than relying on it being present in any particular conversation's history.

**Q: When should you avoid a multi-agent architecture?**
Multi-agent systems add real costs — more LLM round-trips (hence latency and spend), more surface area for routing
errors (the supervisor/triage step can send a request to the wrong specialist), and more complexity to debug (a
failure could be in the supervisor's routing logic, a specific worker, or the hand-off/merge logic). They pay off
when the task genuinely decomposes into specialties that benefit from distinct system prompts, distinct toolsets, or
distinct context windows that shouldn't be mixed (e.g., a legal-review agent that must never see unrelated technical
context, for both quality and compliance reasons), or when you need clear audit boundaries ("which agent approved
this refund?"). They're the wrong choice when a single well-prompted agent with a good toolset already handles the
task reliably — in that case, multi-agent decomposition just adds latency and failure modes without quality upside.
The rule of thumb: prototype with a single agent first, measure where it fails (task confusion, context pollution,
inconsistent tone across very different sub-tasks), and only split into multiple agents when you can point to a
specific, measured failure mode that decomposition would fix — not as a default architectural choice.
