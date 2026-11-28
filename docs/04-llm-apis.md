# LLM APIs — OpenAI, Anthropic and Gemini

## 1. Fundamentals

A Large Language Model API is a remote inference service: you send text (and increasingly images, audio, and tool
definitions) over HTTP, the provider runs the model on GPU/TPU clusters you don't own or manage, and you get back
generated tokens. The reason this exists as a distinct engineering discipline — rather than "just call an API" — is
that LLM APIs have unusual failure modes and cost structures compared to typical REST services: latency is
proportional to output length (not fixed), costs are metered per token in both directions, responses are
non-deterministic even at temperature 0 in some cases, rate limits are measured in *both* requests-per-minute and
tokens-per-minute, and the "correctness" of a response is probabilistic rather than binary. Building reliable
software on top of this requires treating the model call itself as an unreliable, expensive, latency-variable
dependency — much like you'd treat a flaky third-party payment processor, not like a local function call.

**Tokens** are the atomic unit of billing and context accounting. Models don't see characters or words; they see
tokens produced by a byte-pair-encoding-style tokenizer (OpenAI uses `tiktoken`'s `cl100k_base`/`o200k_base`,
Anthropic and Google use their own comparable tokenizers). On average, 1 token ≈ 4 characters of English text ≈ ¾ of
a word. This matters enormously for engineering decisions: a 1,000-word document is roughly 1,300-1,500 tokens, and
every token in your prompt *and* every token in the response counts against the context window and the bill.

The **context window** is the maximum number of tokens (input + output combined, in most providers' accounting) the
model can attend to in a single call. As of late 2024/2025 generation models, context windows range from 128K
(GPT-4o) to 1M–2M tokens (Gemini 1.5/2.0 Pro, and some Claude configurations with extended context). A large context
window does not mean uniformly good recall across that window — the well-documented "lost in the middle" effect
means models are more reliable at using information near the start or end of a long context than buried in the
middle. This directly motivates RAG (retrieval-augmented generation, covered in `06-rag.md`): instead of stuffing
everything into context, you retrieve only the most relevant chunks.

**Sampling parameters** — `temperature` and `top_p` — control the randomness of token selection. The model produces
a probability distribution over the next token; temperature rescales that distribution before sampling (near 0 =
almost always pick the highest-probability token = deterministic-ish; higher values like 1.0–1.5 = flatter
distribution = more random/creative). `top_p` (nucleus sampling) instead truncates the distribution to the smallest
set of tokens whose cumulative probability exceeds `p`, then samples from that truncated set. Providers generally
recommend tuning one or the other, not both simultaneously, because they interact non-linearly. For deterministic,
structured-output, or code-generation tasks you want `temperature=0` (or very low) and `top_p` left at default; for
creative writing or brainstorming you want higher temperature.

The **system prompt vs user prompt** distinction is a deliberate architectural choice that all three major providers
share: the system prompt sets persistent behavior, persona, constraints, and tool-use policy; the user prompt (and
subsequent user/assistant turns) carries the actual task. Models are trained to weight system instructions more
heavily and to resist attempts by user-turn content to override system-level constraints — this is the basis of
"prompt injection" defenses. Getting this split right is one of the highest-leverage things you can do in production
prompt design: business logic and safety constraints belong in the system prompt; user-supplied or retrieved content
belongs in the user turn, ideally clearly delimited (e.g., inside XML tags or a fenced block) so the model can
distinguish "instructions" from "data to process."

Finally, understand the shift from **completion APIs to chat APIs**. Early OpenAI usage (`text-davinci-003` era) used
a raw completion API: you sent a single string and the model continued it. Every provider has since standardized on
a **chat/messages API**: a list of `{role, content}` turns (`system`/`developer`, `user`, `assistant`, and now `tool`).
This isn't cosmetic — chat-tuned models are trained with RLHF specifically on this turn structure, so sending
chat-formatted input to a completion-style model (or vice versa) degrades quality. All three providers below use the
chat/messages paradigm as their primary interface in 2025.

## 2. Architecture

```
┌─────────────┐      HTTPS/JSON       ┌───────────────────────────┐
│ Your Service │ ───────────────────▶ │  Provider API Gateway      │
│ (app logic)  │ ◀─────────────────── │  (auth, rate limiting,     │
└─────────────┘   SSE stream / JSON   │   routing to model shard)  │
                                       └──────────────┬────────────┘
                                                       │
                                        ┌──────────────▼────────────┐
                                        │  Model serving cluster     │
                                        │  (batching, KV-cache,      │
                                        │   speculative decoding)    │
                                        └──────────────┬────────────┘
                                                       │
                                        ┌──────────────▼────────────┐
                                        │  Safety / moderation layer │
                                        │  (input + output filters)  │
                                        └────────────────────────────┘
```

Request lifecycle, concretely:

1. **Auth & quota check** — your API key is mapped to an org/project; the gateway checks RPM/TPM quota before
   admission. This is why you get `429` errors even when the model itself is healthy.
2. **Routing** — the request is routed to a shard serving the requested model version. Multi-region providers may
   route based on your account's data-residency settings.
3. **Prefill** — the model processes your entire input prompt in parallel (this is why input tokens are cheaper and
   faster per-token than output tokens: prefill is parallelizable across the sequence, decode is not).
4. **Decode** — output tokens are generated autoregressively, one at a time, each depending on the previous one. This
   is the inherently serial, latency-dominant phase; it's why **time-to-first-token (TTFT)** and **tokens/sec during
   decode** are reported as separate metrics.
5. **Streaming** — tokens are pushed back to you via Server-Sent Events (SSE) as they're decoded, rather than
   waiting for the full response, which is essential for perceived latency in chat UIs.
6. **Safety layer** — input and output pass through moderation classifiers; this can reject or redact content
   independent of the base model's own behavior.

Function/tool calling adds a loop: the model can emit a structured "call this tool with these arguments" message
instead of (or in addition to) natural-language text; your application executes the tool and feeds the result back
as a new turn. This is the architectural seed of "agents" (see `05-agent-frameworks.md`).

## 3. Implementation — Worked Examples

### 3.1 Basic chat completion — OpenAI, Anthropic, Gemini

```python
# pip install openai anthropic google-generativeai
import os
from openai import OpenAI
from anthropic import Anthropic
import google.generativeai as genai

# --- OpenAI ---
openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
resp = openai_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a terse technical assistant."},
        {"role": "user", "content": "Explain tokenization in two sentences."},
    ],
    temperature=0.2,
    max_tokens=200,
)
print(resp.choices[0].message.content)
print("usage:", resp.usage.prompt_tokens, resp.usage.completion_tokens)

# --- Anthropic ---
anthropic_client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
resp = anthropic_client.messages.create(
    model="claude-3-5-sonnet-20241022",
    system="You are a terse technical assistant.",
    messages=[{"role": "user", "content": "Explain tokenization in two sentences."}],
    max_tokens=200,
    temperature=0.2,
)
print(resp.content[0].text)
print("usage:", resp.usage.input_tokens, resp.usage.output_tokens)

# --- Gemini ---
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel(
    "gemini-1.5-pro",
    system_instruction="You are a terse technical assistant.",
)
resp = model.generate_content(
    "Explain tokenization in two sentences.",
    generation_config=genai.GenerationConfig(temperature=0.2, max_output_tokens=200),
)
print(resp.text)
print("usage:", resp.usage_metadata.prompt_token_count, resp.usage_metadata.candidates_token_count)
```

Note the structural differences that trip people up: Anthropic takes `system` as a *top-level* parameter, not a
message in the `messages` list; Gemini takes it as `system_instruction` at model-construction time; only OpenAI
treats system as a regular message in the list (and increasingly recommends the `developer` role for o-series
reasoning models).

### 3.2 Tokenization — counting tokens before you send them

```python
# pip install tiktoken
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
text = "Large language models operate on tokens, not characters."
tokens = enc.encode(text)
print(f"{len(tokens)} tokens:", tokens[:10])
print("decoded back:", enc.decode(tokens))

def count_chat_tokens(messages: list[dict], model: str = "gpt-4o") -> int:
    """Approximate token count for a chat payload (OpenAI's documented formula)."""
    enc = tiktoken.encoding_for_model(model)
    tokens_per_message = 3  # <|start|>role/name\n...content...<|end|>
    total = 0
    for msg in messages:
        total += tokens_per_message
        for key, value in msg.items():
            total += len(enc.encode(value))
    total += 3  # priming tokens for the assistant reply
    return total

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize the French Revolution in 3 bullet points."},
]
print("estimated prompt tokens:", count_chat_tokens(messages))
```

Anthropic and Gemini don't expose a local tokenizer as conveniently — Anthropic offers a `count_tokens` API call
(`client.messages.count_tokens(...)`), and Gemini exposes `model.count_tokens(text)`. Use these before sending
large payloads to avoid silent truncation or context-length `400` errors, and to budget cost ahead of time.

### 3.3 Streaming responses

```python
from openai import OpenAI
client = OpenAI()

def stream_chat(prompt: str):
    with client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    ) as stream:
        full_text = []
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
                full_text.append(delta)
    return "".join(full_text)

stream_chat("Write a haiku about distributed systems.")
```

```python
# Anthropic streaming
from anthropic import Anthropic
client = Anthropic()

with client.messages.stream(
    model="claude-3-5-sonnet-20241022",
    max_tokens=300,
    messages=[{"role": "user", "content": "Write a haiku about distributed systems."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final_message = stream.get_final_message()
    print("\nstop_reason:", final_message.stop_reason)
```

```python
# Gemini streaming
import google.generativeai as genai
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-1.5-pro")
for chunk in model.generate_content("Write a haiku about distributed systems.", stream=True):
    print(chunk.text, end="", flush=True)
```

Streaming is not just a UX nicety — in production, the time between request-sent and first-token-received (TTFT)
directly determines whether a chat UI feels responsive. Measure TTFT separately from total completion time.

### 3.4 Tool / function calling

```python
import json
from openai import OpenAI
client = OpenAI()

def get_weather(city: str) -> dict:
    # In reality this would hit a weather API.
    return {"city": city, "temp_c": 18, "condition": "cloudy"}

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
]

messages = [{"role": "user", "content": "What's the weather in Lisbon right now?"}]
resp = client.chat.completions.create(model="gpt-4o", messages=messages, tools=tools, tool_choice="auto")
msg = resp.choices[0].message

if msg.tool_calls:
    messages.append(msg)  # the assistant's tool-call turn
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        result = get_weather(**args)
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result),
        })
    final = client.chat.completions.create(model="gpt-4o", messages=messages, tools=tools)
    print(final.choices[0].message.content)
```

```python
# Anthropic tool calling — note the content-block structure differs from OpenAI's tool_calls list
from anthropic import Anthropic
client = Anthropic()

tools = [{
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}]

messages = [{"role": "user", "content": "What's the weather in Lisbon right now?"}]
resp = client.messages.create(model="claude-3-5-sonnet-20241022", max_tokens=500, tools=tools, messages=messages)

if resp.stop_reason == "tool_use":
    tool_block = next(b for b in resp.content if b.type == "tool_use")
    result = get_weather(**tool_block.input)
    messages.append({"role": "assistant", "content": resp.content})
    messages.append({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_block.id, "content": json.dumps(result)}],
    })
    final = client.messages.create(model="claude-3-5-sonnet-20241022", max_tokens=500, tools=tools, messages=messages)
    print(final.content[0].text)
```

### 3.5 Structured outputs (JSON mode / schema-constrained generation)

OpenAI supports true schema-constrained decoding via `response_format` with `json_schema` (guarantees valid JSON
matching your schema, not just "best effort"):

```python
from pydantic import BaseModel
from openai import OpenAI
client = OpenAI()

class Invoice(BaseModel):
    vendor: str
    total_usd: float
    line_items: list[str]

resp = client.beta.chat.completions.parse(
    model="gpt-4o-2024-08-06",
    messages=[
        {"role": "system", "content": "Extract structured invoice data."},
        {"role": "user", "content": "Acme Corp billed us $1,204.50 for: 10x widgets, 2x gizmos, shipping."},
    ],
    response_format=Invoice,
)
invoice: Invoice = resp.choices[0].message.parsed
print(invoice.model_dump())
```

Anthropic doesn't have a native "guaranteed schema" mode (as of the current API) — the idiomatic workaround is to
force a tool call whose input schema *is* your desired structure:

```python
from anthropic import Anthropic
client = Anthropic()

schema = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "total_usd": {"type": "number"},
        "line_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["vendor", "total_usd", "line_items"],
}

resp = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=500,
    tools=[{"name": "record_invoice", "description": "Record parsed invoice data", "input_schema": schema}],
    tool_choice={"type": "tool", "name": "record_invoice"},  # force this tool, guaranteeing the shape
    messages=[{"role": "user", "content": "Acme Corp billed us $1,204.50 for: 10x widgets, 2x gizmos, shipping."}],
)
tool_block = next(b for b in resp.content if b.type == "tool_use")
print(tool_block.input)
```

Gemini supports `response_mime_type="application/json"` plus `response_schema`:

```python
import google.generativeai as genai
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

schema = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "total_usd": {"type": "number"},
        "line_items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["vendor", "total_usd", "line_items"],
}
model = genai.GenerativeModel("gemini-1.5-pro")
resp = model.generate_content(
    "Acme Corp billed us $1,204.50 for: 10x widgets, 2x gizmos, shipping.",
    generation_config=genai.GenerationConfig(response_mime_type="application/json", response_schema=schema),
)
print(resp.text)  # guaranteed valid JSON matching schema
```

### 3.6 Vision / multimodal input

```python
import base64
from openai import OpenAI
client = OpenAI()

with open("invoice.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's the total amount on this invoice?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
)
print(resp.choices[0].message.content)
```

```python
# Anthropic vision
from anthropic import Anthropic
client = Anthropic()
resp = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=500,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "text", "text": "What's the total amount on this invoice?"},
        ],
    }],
)
print(resp.content[0].text)
```

```python
# Gemini — supports direct file upload for larger media, including audio and video
import google.generativeai as genai
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
uploaded = genai.upload_file("invoice.png")
model = genai.GenerativeModel("gemini-1.5-pro")
resp = model.generate_content(["What's the total amount on this invoice?", uploaded])
print(resp.text)
```

### 3.7 Audio input/output (OpenAI `gpt-4o-audio-preview`)

```python
import base64
from openai import OpenAI
client = OpenAI()

with open("question.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

resp = client.chat.completions.create(
    model="gpt-4o-audio-preview",
    modalities=["text", "audio"],
    audio={"voice": "alloy", "format": "wav"},
    messages=[{
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        ],
    }],
)
print(resp.choices[0].message.content)
audio_out = resp.choices[0].message.audio.data  # base64 wav response
with open("answer.wav", "wb") as f:
    f.write(base64.b64decode(audio_out))
```

### 3.8 Batch processing (half-price, async, 24h SLA — OpenAI Batch API)

```python
import json
from openai import OpenAI
client = OpenAI()

# 1. Build a JSONL file of requests
requests = [
    {"custom_id": f"req-{i}", "method": "POST", "url": "/v1/chat/completions",
     "body": {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q}]}}
    for i, q in enumerate(["Summarize RAG in one sentence.", "Summarize agents in one sentence."])
]
with open("batch_input.jsonl", "w") as f:
    for r in requests:
        f.write(json.dumps(r) + "\n")

# 2. Upload and create the batch job
batch_file = client.files.create(file=open("batch_input.jsonl", "rb"), purpose="batch")
batch = client.batches.create(
    input_file_id=batch_file.id,
    endpoint="/v1/chat/completions",
    completion_window="24h",
)
print("batch id:", batch.id, "status:", batch.status)

# 3. Poll for completion (in production, do this via a scheduled job, not a busy loop)
import time
while True:
    batch = client.batches.retrieve(batch.id)
    if batch.status in ("completed", "failed", "expired"):
        break
    time.sleep(30)

if batch.status == "completed":
    content = client.files.content(batch.output_file_id).text
    for line in content.splitlines():
        print(json.loads(line))
```

### 3.9 Embeddings

```python
from openai import OpenAI
client = OpenAI()

resp = client.embeddings.create(model="text-embedding-3-small", input=["RAG improves grounding.", "Agents use tools."])
vectors = [d.embedding for d in resp.data]
print(len(vectors), len(vectors[0]))  # 2 vectors of 1536 dims
```

```python
# Gemini embeddings
import google.generativeai as genai
genai.configure(api_key=os.environ["GEMINI_API_KEY"])
resp = genai.embed_content(model="models/text-embedding-004", content="RAG improves grounding.")
print(len(resp["embedding"]))
```

Anthropic does not offer a first-party embeddings endpoint (as of this writing) — teams typically pair Claude for
generation with Voyage AI or OpenAI embeddings for the retrieval half of a RAG stack.

### 3.10 A provider-agnostic client

```python
# llm_client.py — a thin common interface over three SDKs
from dataclasses import dataclass
from typing import Literal
from openai import OpenAI
from anthropic import Anthropic
import google.generativeai as genai

@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str
    model: str

class LLMClient:
    def __init__(self):
        self._openai = OpenAI()
        self._anthropic = Anthropic()
        genai.configure()  # reads GEMINI_API_KEY / GOOGLE_API_KEY from env

    def complete(
        self,
        provider: Literal["openai", "anthropic", "gemini"],
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if provider == "openai":
            r = self._openai.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return LLMResponse(r.choices[0].message.content, r.usage.prompt_tokens,
                                r.usage.completion_tokens, "openai", model)

        if provider == "anthropic":
            r = self._anthropic.messages.create(
                model=model, system=system, max_tokens=max_tokens, temperature=temperature,
                messages=[{"role": "user", "content": user}],
            )
            return LLMResponse(r.content[0].text, r.usage.input_tokens, r.usage.output_tokens, "anthropic", model)

        if provider == "gemini":
            m = genai.GenerativeModel(model, system_instruction=system)
            r = m.generate_content(user, generation_config=genai.GenerationConfig(
                temperature=temperature, max_output_tokens=max_tokens))
            return LLMResponse(r.text, r.usage_metadata.prompt_token_count,
                                r.usage_metadata.candidates_token_count, "gemini", model)

        raise ValueError(f"unknown provider {provider}")


if __name__ == "__main__":
    client = LLMClient()
    for provider, model in [("openai", "gpt-4o-mini"), ("anthropic", "claude-3-5-haiku-20241022"),
                             ("gemini", "gemini-1.5-flash")]:
        resp = client.complete(provider, model, "Be concise.", "What is a KV cache?")
        print(f"[{provider}/{model}] {resp.text[:120]}... ({resp.input_tokens}in/{resp.output_tokens}out)")
```

## 4. Performance

Three numbers matter for production LLM calls: **TTFT** (time to first token — dominated by queueing + prefill),
**inter-token latency / decode throughput** (tokens/sec once generation starts), and **total wall-clock time**
(TTFT + output_tokens / throughput). Typical ranges in late-2025 production APIs for mid-size models: TTFT
200–800ms for short prompts, 1–3s for prompts near 50K+ tokens; decode throughput 30–100 tokens/sec per request for
flagship models (faster "mini"/"flash" tiers can exceed 150 tokens/sec). Prefill scales roughly linearly with input
length but is parallel, so doubling input tokens does *not* double TTFT the way doubling output tokens roughly
doubles total time.

```python
import time
from openai import OpenAI
client = OpenAI()

def benchmark_call(prompt: str, model: str = "gpt-4o-mini"):
    start = time.perf_counter()
    first_token_time = None
    tokens = 0
    with client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], stream=True,
    ) as stream:
        for chunk in stream:
            if chunk.choices[0].delta.content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                tokens += 1
    end = time.perf_counter()
    ttft = first_token_time - start
    total = end - start
    decode_time = end - first_token_time if first_token_time else 0
    print(f"TTFT: {ttft*1000:.0f}ms | total: {total:.2f}s | "
          f"approx {tokens/decode_time:.1f} tok/s decode" if decode_time else "no tokens")

benchmark_call("Explain the CAP theorem in 150 words.")
```

**Cost** scales with tokens, not requests — a single call with a 50K-token RAG context costs far more than 100 short
chat turns. Rough late-2025 pricing orders of magnitude (check current pricing pages, these move frequently):
flagship models ~$2–15 per million input tokens and $8–60 per million output tokens; "mini"/"flash"/"haiku" tiers are
typically 10–30x cheaper per token. Batch APIs (section 3.8) are commonly ~50% cheaper in exchange for async,
non-interactive delivery. Prompt caching (OpenAI automatic caching for repeated prefixes, Anthropic's explicit
`cache_control` breakpoints, Gemini's context caching) can cut input-token cost 50–90% for workloads that repeat a
large system prompt or document across many calls — always design for this when you have a large, stable prefix
(e.g., a long system prompt or retrieved document set reused across a session).

```python
# Anthropic explicit prompt caching — mark a large, reused block as cacheable
resp = client.messages.create(
    model="claude-3-5-sonnet-20241022",
    max_tokens=500,
    system=[
        {"type": "text", "text": "You are a support agent for Acme Corp."},
        {"type": "text", "text": large_policy_document, "cache_control": {"type": "ephemeral"}},
    ],
    messages=[{"role": "user", "content": "Can I return an item after 40 days?"}],
)
print(resp.usage.cache_creation_input_tokens, resp.usage.cache_read_input_tokens)
```

Memory/infra is the provider's problem, not yours, for hosted APIs — but your *client-side* memory matters when you
batch many concurrent requests: buffer streamed tokens efficiently (don't `+=` strings in a tight loop for large
outputs — use a list and `"".join()`), and bound your concurrency with a semaphore to avoid hitting connection or
rate limits simultaneously.

## 5. Production

### Retry with exponential backoff and jitter

```python
import random
import time
from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError

client = OpenAI(max_retries=0)  # disable SDK auto-retry so we control it explicitly

RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)

def call_with_retry(fn, *args, max_attempts=5, base_delay=1.0, max_delay=30.0, **kwargs):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except RETRYABLE as e:
            if attempt == max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += random.uniform(0, delay * 0.25)  # jitter avoids thundering herd
            print(f"attempt {attempt} failed ({type(e).__name__}); retrying in {delay:.1f}s")
            time.sleep(delay)

resp = call_with_retry(
    client.chat.completions.create,
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "hello"}],
)
```

### Token-bucket rate limiting (respect RPM + TPM simultaneously)

```python
import threading
import time

class TokenBucketLimiter:
    """Limits both requests/min and tokens/min, as most LLM APIs enforce both."""
    def __init__(self, rpm: int, tpm: int):
        self.rpm, self.tpm = rpm, tpm
        self.req_tokens = rpm
        self.tok_tokens = tpm
        self.lock = threading.Lock()
        self.last_refill = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.req_tokens = min(self.rpm, self.req_tokens + elapsed * (self.rpm / 60))
        self.tok_tokens = min(self.tpm, self.tok_tokens + elapsed * (self.tpm / 60))
        self.last_refill = now

    def acquire(self, estimated_tokens: int):
        while True:
            with self.lock:
                self._refill()
                if self.req_tokens >= 1 and self.tok_tokens >= estimated_tokens:
                    self.req_tokens -= 1
                    self.tok_tokens -= estimated_tokens
                    return
            time.sleep(0.05)

limiter = TokenBucketLimiter(rpm=500, tpm=200_000)
limiter.acquire(estimated_tokens=1200)
# ... now make the API call
```

### Response caching for repeated/similar queries

```python
import hashlib
import json
import redis

r = redis.Redis(host="localhost", port=6379, decode_responses=True)

def cache_key(model: str, messages: list[dict], temperature: float) -> str:
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True)
    return "llm_cache:" + hashlib.sha256(payload.encode()).hexdigest()

def cached_complete(client, model, messages, temperature=0.0, ttl_seconds=3600):
    key = cache_key(model, messages, temperature)
    if (cached := r.get(key)) is not None:
        return cached
    resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
    text = resp.choices[0].message.content
    r.setex(key, ttl_seconds, text)
    return text
```

Caching is only safe at `temperature=0` (or when you explicitly accept non-determinism) and for prompts without
time-sensitive content (don't cache "what's today's date").

### Model fallback chain

```python
def complete_with_fallback(prompt: str) -> str:
    chain = [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-3-5-sonnet-20241022"),
        ("gemini", "gemini-1.5-pro"),
    ]
    client = LLMClient()
    last_err = None
    for provider, model in chain:
        try:
            return call_with_retry(
                client.complete, provider, model, "You are a helpful assistant.", prompt,
                max_attempts=2,
            ).text
        except Exception as e:  # noqa: BLE001 — intentionally broad for a fallback chain
            last_err = e
            print(f"{provider}/{model} failed: {e}; falling back")
            continue
    raise RuntimeError(f"all providers failed, last error: {last_err}")
```

### Timeout handling

```python
from openai import OpenAI
client = OpenAI(timeout=30.0)  # seconds; also supports httpx.Timeout(connect=, read=, write=, pool=)

try:
    resp = client.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "..."}], timeout=10.0,
    )
except Exception as e:
    print(f"request timed out or failed: {e}")
```

### Prompt versioning

Treat prompts as code: store them in version control, not inline strings scattered through the codebase, and tag
each with a semantic version so you can A/B test and roll back.

```python
# prompts/support_agent/v3.yaml
"""
version: 3
model: gpt-4o
system: |
  You are Acme Corp's support agent. Policy:
  - Refunds allowed within 30 days of purchase.
  - Never promise a refund outside policy without escalation.
changelog: "v3: tightened refund window language after v2 caused over-promising."
"""
import yaml

def load_prompt(name: str, version: int) -> dict:
    with open(f"prompts/{name}/v{version}.yaml") as f:
        return yaml.safe_load(f)

prompt = load_prompt("support_agent", 3)
```

### Dockerized service with health checks

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV OPENAI_API_KEY="" ANTHROPIC_API_KEY="" GEMINI_API_KEY=""
HEALTHCHECK --interval=30s --timeout=5s CMD curl -f http://localhost:8080/health || exit 1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
```

```python
# app.py health check endpoint distinguishes "service up" from "LLM reachable"
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/health/deep")
def deep_health():
    try:
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "ping"}], max_tokens=1)
        return {"openai": "reachable"}
    except Exception as e:
        return {"openai": f"unreachable: {e}"}
```

### Monitoring and troubleshooting

Log, per request: provider, model, input/output token counts, latency (TTFT + total), HTTP status, and a
truncated prompt hash (never log full PII-bearing prompts to a shared log store). Alert on: 429 rate above a
threshold (quota needs raising or you need backpressure), p95 latency regression, and token-cost-per-day spikes.

```powershell
# Quick troubleshooting commands
curl -s -o nul -w "%{http_code}\n" https://api.openai.com/v1/models -H "Authorization: Bearer $env:OPENAI_API_KEY"
# A 401 means bad key, 429 means rate-limited, 200 means reachable and authorized.
```

## 6. Trade-offs

| Dimension | OpenAI | Anthropic | Gemini |
|---|---|---|---|
| Largest context (2025) | 128K (GPT-4o), 1M (GPT-4.1 line) | 200K standard (1M beta on some tiers) | 1M–2M (1.5/2.0 Pro) |
| Native JSON schema constrained output | Yes (`response_format=json_schema`) | No (use forced tool-call workaround) | Yes (`response_schema`) |
| Native embeddings | Yes | No (use Voyage/OpenAI) | Yes |
| Prompt caching | Automatic, implicit | Explicit `cache_control` breakpoints | Explicit context caching API |
| Batch API (~50% discount) | Yes | Yes (Message Batches API) | Limited/varies by tier |
| Native audio in/out | Yes (`gpt-4o-audio-preview`, Realtime API) | No | Yes (Gemini Live API) |
| Strongest at | Broad tool ecosystem, structured output guarantees, audio/voice | Long-form reasoning, careful instruction-following, coding | Massive context, native multimodal (video/audio), cost at scale |
| Typical weakness | Context window smaller than Gemini at comparable tiers | No embeddings/no vision-free tier parity; slower structured output path | Historically more variable tool-calling reliability; safety filters can be stricter/less configurable |

**When to choose which:** pick OpenAI when you need guaranteed-schema structured outputs, native embeddings, or
voice/audio in the same provider; pick Anthropic when the task is long-document reasoning, careful multi-step
instruction following, or code generation where Claude models are frequently benchmarked strongest; pick Gemini when
your input is enormous (multi-hour video transcripts, huge codebases) or you need the lowest-cost-per-token at
"good enough" quality for high volume. Many serious production systems are **multi-provider by design** — using the
fallback pattern above not for cost but for resilience against any single provider's outage or rate-limit event.

## Practical Projects (fully worked)

### Project 1: Provider-agnostic LLM client
See section 3.10 (`llm_client.py`) above — a complete, runnable common interface over all three SDKs with unified
`LLMResponse` objects exposing token usage for cost tracking regardless of provider.

### Project 2: Streaming responses
See section 3.3 — complete streaming implementations for all three providers with TTFT-aware printing.

### Project 3: Structured JSON extraction
See section 3.5 — three complete approaches (OpenAI Pydantic `.parse()`, Anthropic forced tool-call, Gemini
`response_schema`) all extracting the same `Invoice` shape from unstructured text.

### Project 4: Model fallback strategy
```python
# fallback_demo.py — full runnable demo combining retry + fallback + logging
import logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("fallback")

def robust_complete(prompt: str) -> str:
    client = LLMClient()
    chain = [("openai", "gpt-4o-mini"), ("anthropic", "claude-3-5-haiku-20241022"), ("gemini", "gemini-1.5-flash")]
    for provider, model in chain:
        try:
            log.info("trying %s/%s", provider, model)
            result = call_with_retry(
                client.complete, provider, model, "Answer concisely.", prompt, max_attempts=3, base_delay=0.5,
            )
            log.info("succeeded with %s/%s (%d+%d tokens)", provider, model, result.input_tokens, result.output_tokens)
            return result.text
        except Exception as e:
            log.warning("%s/%s exhausted retries: %s", provider, model, e)
    raise RuntimeError("all providers exhausted")

if __name__ == "__main__":
    print(robust_complete("What causes cache invalidation bugs?"))
```

### Project 5: Compare model quality and cost
```python
# bench.py — tiny benchmark comparing latency, token usage, and rough cost across providers/models
import time

PRICING_PER_MTOK = {  # illustrative, check current pricing pages before relying on these
    ("openai", "gpt-4o-mini"): (0.15, 0.60),
    ("anthropic", "claude-3-5-haiku-20241022"): (0.80, 4.00),
    ("gemini", "gemini-1.5-flash"): (0.075, 0.30),
}

TEST_PROMPTS = [
    "Explain the difference between TCP and UDP in 3 sentences.",
    "Write a SQL query to find the top 5 customers by revenue.",
    "What are the tradeoffs of eventual consistency?",
]

def run_benchmark():
    client = LLMClient()
    results = []
    for provider, model in [("openai", "gpt-4o-mini"), ("anthropic", "claude-3-5-haiku-20241022"),
                             ("gemini", "gemini-1.5-flash")]:
        for prompt in TEST_PROMPTS:
            start = time.perf_counter()
            r = client.complete(provider, model, "Be concise and accurate.", prompt)
            elapsed = time.perf_counter() - start
            in_price, out_price = PRICING_PER_MTOK[(provider, model)]
            cost = (r.input_tokens / 1_000_000) * in_price + (r.output_tokens / 1_000_000) * out_price
            results.append({"provider": provider, "model": model, "latency_s": round(elapsed, 2),
                             "tokens": r.input_tokens + r.output_tokens, "est_cost_usd": round(cost, 6)})
    for row in results:
        print(row)
    return results

if __name__ == "__main__":
    run_benchmark()
```

## Interview Q&A (with real answers)

**Q: How does temperature affect the output, and when would you set it to 0 vs 1.0+?**
Temperature rescales the logits (pre-softmax scores) the model produces for the next token before sampling: dividing
logits by a smaller temperature sharpens the distribution toward the single most likely token (approaching greedy
/argmax decoding as T→0), while dividing by a larger temperature flattens the distribution, giving lower-probability
tokens a meaningfully higher chance of being selected. At T=0 (or very close, since some providers don't allow
literally 0), output becomes close to deterministic and reproducible — this is what you want for code generation,
data extraction, classification, routing decisions, or anything where you'll be comparing/testing output
programmatically. At T≈0.7–1.0, you get useful variety for brainstorming, creative writing, or generating diverse
synthetic training examples. Above ~1.2, output quality typically degrades into incoherence because the model is
now sampling meaningfully low-probability continuations. Note temperature doesn't change *what the model knows* —
it changes how it samples among the knowledge-weighted options it already produced.

**Q: What's the relationship between context length and output tokens, and why does it matter for cost/latency?**
Most providers count context window as input + output combined (e.g., a 128K window means input_tokens +
output_tokens ≤ 128K), though a few report them as separate limits — always check the specific model's
documentation. This matters because a RAG system that stuffs 40K tokens of retrieved context leaves far less room
for a long generated answer, and because cost is almost always asymmetric: output tokens are priced several times
higher than input tokens (since prefill is parallelizable across the whole input in one pass, while decode is
serial, one token at a time, each requiring a full forward pass). Practically: (1) don't retrieve more context than
you need — more tokens doesn't reliably improve recall due to the "lost in the middle" effect and it costs more;
(2) if you need long outputs (e.g., generating a long report), budget your `max_tokens` parameter deliberately, both
to control cost and to avoid truncation mid-generation; (3) for genuinely huge documents, prefer a provider/model
with a large context window (Gemini) over chunked multi-call approaches, if staying within one call is important for
coherence — but weigh that against hybrid RAG approaches for cost efficiency at scale.

**Q: How do you handle rate limits in production?**
Layer defenses rather than relying on one. First, implement exponential backoff with jitter on 429/5xx responses
(shown in section 5) — never retry instantly in a tight loop, which worsens the thundering-herd problem across your
own fleet. Second, implement a client-side token-bucket rate limiter that proactively throttles your own request
rate to stay under both RPM and TPM limits *before* you even get a 429 — reactive retry alone wastes round-trips.
Third, request quota increases proactively from the provider once you understand your steady-state and peak usage;
most providers have tiered rate limits that scale with usage history and spend. Fourth, for bursty/non-interactive
workloads (nightly batch jobs, bulk classification), move to the provider's Batch API, which has separate,
much-higher-throughput quotas and a cost discount, specifically because it's async and non-latency-sensitive. Fifth,
build a fallback chain to a secondary provider so a rate-limit event on your primary doesn't fail user requests —
this doubles as general reliability engineering against outages, not just rate limits.

**Q: What are the main levers for reducing LLM API costs?**
In rough order of impact: (1) use the smallest/cheapest model that meets your quality bar for each specific task —
route simple classification/extraction to a "mini"/"flash"/"haiku" tier model and reserve flagship models for tasks
that actually need their reasoning depth (this is the single biggest lever, often 10-30x per-token cost difference);
(2) cache aggressively — both exact-response caching for repeated queries at temperature 0, and provider-level
prompt caching for large, reused prefixes like system prompts or RAG context, which can cut input-token cost
50-90%; (3) reduce prompt bloat — trim unnecessary context, avoid re-sending full conversation history when a
summary would do, and right-size RAG retrieval (don't retrieve top-20 chunks when top-5 answers the question); (4)
bound `max_tokens` and use stop sequences so you're not paying for runaway or redundant generation; (5) move
non-interactive workloads to Batch APIs for the ~50% discount; (6) monitor token usage per endpoint/feature in
production so cost regressions are caught by alerting rather than discovered at the monthly bill.

**Q: How do you choose between OpenAI, Anthropic, and Gemini for a given product?**
Start from the task's hard requirements, not vibes. If you need provider-guaranteed structured output (schema that
*cannot* be malformed), OpenAI or Gemini's native schema modes remove an entire class of parsing bugs that
Anthropic's forced-tool-call workaround only approximates. If the task is long-document or long-codebase reasoning
where the whole input doesn't fit in 128-200K tokens, Gemini's 1M+ context window is often the deciding factor. If
the task is nuanced multi-step reasoning, careful instruction adherence, or non-trivial code generation/review,
Claude models are frequently reported strongest in both internal evals and public benchmarks, though gaps are
narrow and change release-to-release — always run your own task-specific eval rather than trusting generic
leaderboards. If you need embeddings and generation from a single vendor's billing/infra, OpenAI or Gemini are
simpler than pairing Anthropic with a third-party embedding provider. Cost-sensitive, extremely high-volume
workloads (e.g., classifying millions of support tickets) often favor Gemini Flash or GPT-4o-mini/Haiku-tier models
purely on cost-per-token. In practice, mature production systems don't choose one provider exclusively — they build
the provider-agnostic abstraction shown in section 3.10, route by task type, and keep a fallback chain for
resilience, re-evaluating provider/model choice quarterly as pricing and benchmarks shift quickly in this space.
