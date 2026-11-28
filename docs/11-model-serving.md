# 11. Model Serving — vLLM and NVIDIA Triton

## 1. Fundamentals

Training a model and *serving* it are almost entirely different engineering problems. Training is throughput-oriented, offline, and tolerant of latency — you run for hours or days and only care about tokens processed per dollar. Inference is latency- and concurrency-oriented, online, and user-facing — a person or an agent is waiting on the other end of the request, and you have to serve potentially hundreds of simultaneous users on a small number of very expensive GPUs. Model serving frameworks like vLLM and NVIDIA Triton exist because naively calling `model.generate()` in a for-loop per incoming HTTP request is catastrophically inefficient for autoregressive LLMs, and naively loading a model once per request is unworkable for any model at all.

To understand why, you need to understand how autoregressive generation actually works. An LLM produces output one token at a time: it ingests the entire prompt in one forward pass (the **prefill** phase, which is compute-bound and highly parallelizable — the GPU can process all prompt tokens simultaneously), and then enters the **decode** phase, generating exactly one new token per forward pass, each conditioned on everything generated so far. Naively, decode would require recomputing attention over the entire growing sequence at every step, which is wasteful — instead, every serving engine maintains a **KV cache**: the key and value projections for every previous token, stored in GPU memory, so each decode step only computes attention for the *one new* query token against the cached keys/values of everything before it. This is what makes decode tractable, but it has a direct cost: the KV cache grows linearly with sequence length and is proportional to batch size, and it competes directly with model weights for scarce GPU HBM. A 7B model's weights might take ~14GB in fp16, but serving many concurrent long-context requests can easily require tens of additional GB of KV cache — this tension between model weights, KV cache, and batch size is *the* central resource-management problem in LLM serving.

The second fundamental problem is that naive request-level batching doesn't work for LLMs the way it does for, say, image classification. In a classic ML serving setup, you batch N fixed-size inputs, run one forward pass, and return N outputs simultaneously — easy, because every input takes the same amount of compute. With LLM generation, requests arrive at different times and finish at different times (a 20-token completion finishes in a fraction of the time a 2000-token completion takes), so a naive "wait for a batch to fill, run it, wait for all to finish" approach (static batching) wastes enormous GPU time: short requests sit idle waiting for the longest request in the batch to finish, and GPU utilization craters. This is the problem **continuous batching** (also called in-flight batching) solves — the serving engine admits and evicts requests from the active batch at every single decode step, so a GPU is always doing useful work for whichever requests are still in-flight, and a finished request's slot is immediately backfilled by a new one from the queue.

**vLLM** was built around exactly these two problems. Its signature contribution, **PagedAttention**, treats the KV cache like an operating system treats virtual memory: instead of allocating one large contiguous KV cache block per request (which causes massive fragmentation — you reserve for the worst case, e.g., max sequence length, even if the actual generation is short), PagedAttention allocates KV cache in small fixed-size "pages" on demand, non-contiguously, and maps them via a page table per sequence. This routinely cuts KV cache memory waste from 60-80% down to under 4%, which translates directly into being able to hold far more concurrent sequences in GPU memory at once — and more concurrent sequences in flight is what continuous batching needs to drive throughput up.

**NVIDIA Triton Inference Server** solves an adjacent but broader problem: it's a general-purpose, multi-framework, multi-model serving layer (not LLM-specific) that standardizes how *any* model — PyTorch, TensorFlow, ONNX, TensorRT, or an LLM backend — gets deployed with dynamic batching, concurrent model execution, multi-GPU scheduling, model versioning, and ensembles (chaining multiple models/pre/post-processing steps into one served pipeline) behind a single consistent gRPC/HTTP API. For LLM-specific inference, Triton integrates with the **TensorRT-LLM** backend (and has a vLLM backend) to get PagedAttention/continuous-batching-style benefits while staying inside Triton's broader operational ecosystem (metrics, model repository versioning, ensembles for pre/post-processing like tokenization, business-rule orchestration across heterogeneous models). Understanding when to reach for the simpler, LLM-native vLLM versus the more general but more complex Triton is one of the most practically important decisions in production AI infrastructure.

## 2. Architecture

### Prefill vs. decode, and the KV cache

```
Prompt: "The capital of France is"          (4 tokens)
                │
                ▼
┌─────────────────────────────────────────────────┐
│ PREFILL (compute-bound, parallel over all tokens) │
│  - one forward pass over all 4 prompt tokens      │
│  - computes & caches K,V for all 4 positions      │
│  - produces first output token: "Paris"           │
└─────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────┐
│ DECODE step 1 (memory-bandwidth bound)            │
│  - query = embedding of "Paris" only              │
│  - attends over cached K,V of all 5 tokens so far  │
│  - appends new K,V for "Paris" to the cache        │
│  - produces next token: "."                        │
└─────────────────────────────────────────────────┘
                │  (repeat decode step per output token)
                ▼
            ... until EOS or max_tokens
```

Prefill is compute-bound because it parallelizes across many tokens at once (good GPU utilization). Decode is memory-bandwidth bound because each step is a tiny matmul (1 new token) dominated by reading the entire KV cache and model weights from HBM — this is why decode throughput scales so well with *batching multiple sequences' decode steps together* (amortizing the weight/cache read over many sequences) but scales poorly with raw compute alone.

### PagedAttention memory layout

```
Traditional (contiguous) KV cache allocation:
  Request A: [reserved for max_len=2048] ███████████████████████░░░░░░░░░░ (60% wasted)
  Request B: [reserved for max_len=2048] ████████░░░░░░░░░░░░░░░░░░░░░░░░░ (85% wasted)

PagedAttention (paged, on-demand, non-contiguous):
  Physical KV cache pages (fixed size, e.g. 16 tokens each):
  [Page0][Page1][Page2][Page3][Page4][Page5][Page6]...
  Request A page table: → Page0, Page2, Page5          (only allocates what's actually used)
  Request B page table: → Page1, Page3                 (grows by 1 page as generation continues)
```

### Continuous batching scheduling loop

```
┌──────────────── vLLM / Triton scheduler ────────────────┐
│  Waiting queue: [req4, req5, req6]                       │
│  Running batch (this decode step): [req1, req2, req3]    │
│                                                            │
│  At every step:                                           │
│   1. req2 hits EOS → evict, free its KV pages             │
│   2. admit req4 from waiting queue into the freed slot     │
│   3. run ONE forward pass for [req1, req3, req4] together  │
│   4. repeat                                                │
└───────────────────────────────────────────────────────────┘
```

### Triton model repository and ensemble architecture

```
model_repository/
├── tokenizer/
│   ├── config.pbtxt
│   └── 1/model.py
├── llm_backend/              (TensorRT-LLM or vLLM backend)
│   ├── config.pbtxt
│   └── 1/
├── detokenizer/
│   ├── config.pbtxt
│   └── 1/model.py
└── ensemble/                  (chains the three above into one served pipeline)
    ├── config.pbtxt
    └── 1/
```

```
client request → [ensemble] → tokenizer → llm_backend → detokenizer → response
                      (Triton routes tensors between steps automatically)
```

## 3. Implementation — Worked Examples

### 3.1 Serving an open-source LLM with vLLM

```bash
# Install (CUDA 12.x environment, Python 3.10+)
pip install vllm==0.6.3

# Serve an OpenAI-API-compatible endpoint for an open model
vllm serve mistralai/Mistral-7B-Instruct-v0.3 \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    --served-model-name mistral-7b \
    --api-key dev-local-key

# Equivalent for a bigger model split across 2 GPUs via tensor parallelism
vllm serve Qwen/Qwen2.5-14B-Instruct \
    --host 0.0.0.0 --port 8000 \
    --tensor-parallel-size 2 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --served-model-name qwen2.5-14b
```

What each flag does: `--gpu-memory-utilization` caps the fraction of GPU HBM vLLM is allowed to pre-allocate for weights + KV cache (leave headroom for CUDA context/fragmentation — 0.90 is a safe default, push higher only after benchmarking). `--tensor-parallel-size` shards each weight matrix across N GPUs (needs NVLink/fast interconnect to avoid becoming communication-bound) — use this when the model doesn't fit on one GPU or you need more throughput than one GPU gives. `--enable-prefix-caching` reuses KV cache across requests that share a common prefix (e.g., a long system prompt reused across many user turns) — this can be a huge win for RAG/agent workloads with large, repeated system prompts.

### 3.2 OpenAI-compatible client code against the vLLM server

```python
# client.py — vLLM exposes the *exact* OpenAI API shape, so the official SDK just works
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dev-local-key",   # must match --api-key passed to `vllm serve`
)

# Standard chat completion
response = client.chat.completions.create(
    model="mistral-7b",
    messages=[
        {"role": "system", "content": "You are a concise technical assistant."},
        {"role": "user", "content": "Explain PagedAttention in two sentences."},
    ],
    temperature=0.2,
    max_tokens=200,
)
print(response.choices[0].message.content)

# Streaming (critical for perceived latency in chat UIs)
stream = client.chat.completions.create(
    model="mistral-7b",
    messages=[{"role": "user", "content": "Write a haiku about GPUs."}],
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### 3.3 Benchmarking concurrent requests against vLLM

```python
# bench_concurrency.py — real asyncio+httpx load generator measuring TTFT and throughput
import asyncio
import time
import httpx

URL = "http://localhost:8000/v1/chat/completions"
HEADERS = {"Authorization": "Bearer dev-local-key", "Content-Type": "application/json"}
PROMPT = "Summarize the causes of the French Revolution in 150 words."

async def one_request(client: httpx.AsyncClient, concurrency_slot: int):
    payload = {
        "model": "mistral-7b",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 200,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first_token = None
    n_tokens = 0
    async with client.stream("POST", URL, json=payload, headers=HEADERS, timeout=60) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            if t_first_token is None:
                t_first_token = time.perf_counter()
            n_tokens += 1
    t_end = time.perf_counter()
    return {
        "slot": concurrency_slot,
        "ttft_s": t_first_token - t_start if t_first_token else None,
        "total_s": t_end - t_start,
        "tokens": n_tokens,
        "tok_per_s": n_tokens / (t_end - t_start) if t_end > t_start else 0,
    }

async def run_benchmark(concurrency: int, n_requests: int):
    async with httpx.AsyncClient() as client:
        tasks = [one_request(client, i % concurrency) for i in range(n_requests)]
        results = await asyncio.gather(*tasks)
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"]]
    totals = [r["total_s"] for r in results]
    total_tokens = sum(r["tokens"] for r in results)
    wall_clock = max(totals)  # approximation since requests overlap
    print(f"Concurrency={concurrency}  N={n_requests}")
    print(f"  avg TTFT: {sum(ttfts)/len(ttfts):.3f}s   p95 TTFT: {sorted(ttfts)[int(len(ttfts)*0.95)]:.3f}s")
    print(f"  avg total latency: {sum(totals)/len(totals):.3f}s")
    print(f"  aggregate throughput: {total_tokens/wall_clock:.1f} tokens/s across all requests")

if __name__ == "__main__":
    for c in (1, 4, 16, 64):
        asyncio.run(run_benchmark(concurrency=c, n_requests=c * 3))
```

vLLM also ships a built-in benchmarking CLI that's more rigorous for apples-to-apples comparisons:

```bash
# Official throughput/latency benchmark (synthetic ShareGPT-style workload)
python -m vllm.entrypoints.cli.benchmark serve \
    --backend vllm \
    --base-url http://localhost:8000 \
    --model mistral-7b \
    --dataset-name sharegpt \
    --dataset-path ./ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts 200 \
    --request-rate 10   # requests/sec arrival rate, Poisson-distributed
```

### 3.4 Comparing batch sizes / concurrency levels

| Concurrency | Avg TTFT | Avg total latency | Aggregate throughput (tok/s) | GPU util |
|---|---|---|---|---|
| 1 | 0.08s | 2.1s | ~95 | ~35% |
| 4 | 0.09s | 2.3s | ~340 | ~65% |
| 16 | 0.15s | 3.0s | ~780 | ~92% |
| 64 | 0.40s | 5.8s | ~910 | ~98% |

(Illustrative numbers from a 7B model on a single L4/A10-class GPU — always regenerate this table for your actual model/hardware/prompt distribution.) The pattern to look for: throughput keeps climbing with concurrency until the GPU is compute-saturated, after which TTFT and per-request latency start degrading noticeably while throughput plateaus — that inflection point is your practical `max concurrency` setting for an SLA-bound service. Run the benchmark script above at several concurrency levels and plot latency vs. throughput to find your own knee of the curve rather than trusting any pasted numbers.

### 3.5 Monitoring GPU utilization

```bash
# Live utilization/memory, refreshed every 1s
nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw \
  --format=csv -l 1

# Per-process GPU memory attribution (which container/pid is using how much)
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

# Continuous dashboard-style view
nvidia-smi dmon -s mu -d 1
```

```yaml
# dcgm-exporter.yaml — cluster-wide GPU metrics exported to Prometheus
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: dcgm-exporter
  namespace: monitoring
spec:
  selector:
    matchLabels: { app: dcgm-exporter }
  template:
    metadata:
      labels: { app: dcgm-exporter }
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "9400"
    spec:
      nodeSelector:
        cloud.google.com/gke-accelerator: nvidia-l4
      containers:
        - name: dcgm-exporter
          image: nvcr.io/nvidia/k8s/dcgm-exporter:3.3.5-3.4.1-ubuntu22.04
          ports:
            - containerPort: 9400
          securityContext:
            runAsNonRoot: false
            capabilities: { add: ["SYS_ADMIN"] }
```

With DCGM-exporter + Prometheus, you get `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_SM_CLOCK`, and (critically for cost justification) `DCGM_FI_DEV_POWER_USAGE` — plot GPU utilization against request rate in Grafana to answer "are we over- or under-provisioned."

### 3.6 Quantized model serving (AWQ / GPTQ / bitsandbytes)

```bash
# Serve an AWQ-quantized model with vLLM — ~4x smaller weights, modest throughput cost
vllm serve TheBloke/Mistral-7B-Instruct-v0.2-AWQ \
    --quantization awq \
    --dtype half \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85

# GPTQ variant
vllm serve TheBloke/Mistral-7B-Instruct-v0.2-GPTQ \
    --quantization gptq \
    --max-model-len 8192

# bitsandbytes on-the-fly 4-bit quantization (no pre-quantized checkpoint needed,
# good for quick experiments; generally lower throughput than AWQ/GPTQ for serving)
vllm serve mistralai/Mistral-7B-Instruct-v0.3 \
    --quantization bitsandbytes \
    --load-format bitsandbytes
```

Why quantize: a 7B model in fp16 needs ~14GB just for weights; in 4-bit (AWQ/GPTQ) it needs ~4GB, freeing the remainder of GPU memory for KV cache (more concurrent sequences) or letting the model fit on a smaller/cheaper GPU entirely. The cost is a small accuracy degradation (usually under 1-2 percentage points on standard benchmarks for well-calibrated AWQ/GPTQ at 4-bit) and sometimes a modest decode throughput hit versus full-precision on hardware with strong fp16/bf16 tensor cores, because dequantization adds compute overhead — always benchmark the actual quantized checkpoint against your workload rather than assuming "4-bit = 4x faster."

### 3.7 NVIDIA Triton — model repository layout and config.pbtxt

```
model_repository/
└── mistral_7b_trtllm/
    ├── config.pbtxt
    └── 1/
        └── (TensorRT-LLM engine files built via trtllm-build)
```

```protobuf
# model_repository/mistral_7b_trtllm/config.pbtxt
name: "mistral_7b_trtllm"
backend: "tensorrtllm"
max_batch_size: 64

model_transaction_policy {
  decoupled: true   # required for streaming token-by-token responses
}

input [
  { name: "input_ids", data_type: TYPE_INT32, dims: [-1] },
  { name: "input_lengths", data_type: TYPE_INT32, dims: [1] },
  { name: "request_output_len", data_type: TYPE_INT32, dims: [1] }
]
output [
  { name: "output_ids", data_type: TYPE_INT32, dims: [-1] }
]

# Dynamic batching: Triton itself groups concurrently-arriving requests
dynamic_batching {
  preferred_batch_size: [8, 16, 32]
  max_queue_delay_microseconds: 5000   # wait up to 5ms to form a bigger batch
}

instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }
]

parameters: {
  key: "gpt_model_type"
  value: { string_value: "inflight_fused_batching" }  # TRT-LLM's continuous batching mode
}
parameters: {
  key: "max_tokens_in_paged_kv_cache"
  value: { string_value: "100000" }
}
```

A simpler example for a plain ONNX classification model, to show Triton's generality beyond LLMs:

```protobuf
# model_repository/intent_classifier/config.pbtxt
name: "intent_classifier"
platform: "onnxruntime_onnx"
max_batch_size: 32
input [
  { name: "input_ids", data_type: TYPE_INT64, dims: [128] },
  { name: "attention_mask", data_type: TYPE_INT64, dims: [128] }
]
output [
  { name: "logits", data_type: TYPE_FP32, dims: [5] }
]
dynamic_batching {
  preferred_batch_size: [8, 16, 32]
  max_queue_delay_microseconds: 2000
}
instance_group [
  { count: 2, kind: KIND_GPU }   # two concurrent model instances on the GPU for higher throughput
]
```

```bash
# Run Triton with this model repository
docker run --rm --gpus all \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.09-trtllm-python-py3 \
  tritonserver --model-repository=/models --strict-model-config=false

# HTTP (8000), gRPC (8001), metrics (8002) all exposed. Check readiness:
curl -s localhost:8000/v2/health/ready
curl -s localhost:8000/v2/models/intent_classifier | python -m json.tool
```

### 3.8 Triton ensemble (tokenizer → model → detokenizer pipeline)

```protobuf
# model_repository/ensemble/config.pbtxt
name: "ensemble"
platform: "ensemble"
max_batch_size: 32
input [ { name: "TEXT", data_type: TYPE_STRING, dims: [1] } ]
output [ { name: "GENERATED_TEXT", data_type: TYPE_STRING, dims: [1] } ]

ensemble_scheduling {
  step [
    {
      model_name: "tokenizer"
      model_version: -1
      input_map { key: "TEXT", value: "TEXT" }
      output_map { key: "INPUT_IDS", value: "input_ids" }
    },
    {
      model_name: "mistral_7b_trtllm"
      model_version: -1
      input_map { key: "input_ids", value: "input_ids" }
      output_map { key: "output_ids", value: "output_ids" }
    },
    {
      model_name: "detokenizer"
      model_version: -1
      input_map { key: "output_ids", value: "output_ids" }
      output_map { key: "TEXT", value: "GENERATED_TEXT" }
    }
  ]
}
```

This lets a client send raw text and get raw text back in one call, with Triton internally routing tensors between the tokenizer (a Python backend model), the LLM engine, and the detokenizer — useful when you want pre/post-processing versioned and scaled as part of the same served pipeline rather than hand-rolled in a separate app-layer service.

## 4. Performance

Key metrics and what drives them:

- **Time to first token (TTFT)**: dominated by prefill compute time (scales with prompt length) plus queueing delay if the GPU is busy with other requests' decode steps. Long system prompts without prefix caching directly hurt TTFT for every request.
- **Inter-token latency (ITL) / tokens-per-second per request**: dominated by decode step time, which depends on model size, quantization, and — critically — how many *other* sequences are being decoded in the same batch step (more concurrent sequences per step = better aggregate throughput but slightly higher per-request ITL due to shared compute).
- **Aggregate throughput (tokens/sec across all requests)**: this is what continuous batching and PagedAttention primarily optimize. It climbs with concurrency up to a GPU-compute-bound ceiling.
- **GPU memory**: `weights + KV cache + activation memory + CUDA overhead ≤ gpu_memory_utilization × total HBM`. If you see `CUDA out of memory` at startup, lower `--gpu-memory-utilization`, `--max-model-len`, or switch to a quantized checkpoint. If OOM happens *during* serving under load, it usually means too many concurrent long-context requests are admitted — tune `--max-num-seqs` / Triton's `max_batch_size` down, or enable PagedAttention's preemption (vLLM will swap/recompute lower-priority sequences rather than crash, but this costs latency).
- **Tensor parallelism overhead**: splitting a model across N GPUs adds an all-reduce communication step after every attention/MLP block; this is why TP only pays off with fast interconnects (NVLink/NVSwitch) — over plain PCIe or across nodes without InfiniBand, TP's communication overhead can dominate and *reduce* throughput versus a smaller model on fewer GPUs.
- **Pipeline parallelism** instead splits layers across GPUs sequentially (GPU 1 does layers 1-10, GPU 2 does layers 11-20); it has lower communication overhead than TP but introduces "bubble" idle time unless you have enough concurrent requests in flight to keep every stage busy — generally used in combination with TP for very large models across many GPUs/nodes.
- **Speculative decoding**: use a small, fast "draft" model to propose several tokens, then verify them in a single forward pass of the large target model, accepting the longest correct prefix. This reduces the number of expensive full-model decode steps per generated token and is pure win when the draft model agrees with the target often enough — a net latency improvement with identical output distribution (when used correctly, it's provably equivalent to sampling from the target model alone).
- **FlashAttention**: a fused, memory-efficient exact-attention kernel (used under the hood by vLLM and modern Triton backends) that avoids materializing the full attention matrix in HBM, trading extra recomputation for drastically reduced memory traffic — this is what makes long-context prefill tractable at all on modern GPUs.

```bash
# Quick sanity commands
nvidia-smi --query-gpu=memory.used,memory.total --format=csv   # headroom check before raising concurrency
curl -s localhost:8000/metrics | grep vllm:num_requests_running   # vLLM's own Prometheus metrics endpoint
curl -s localhost:8002/metrics | grep nv_inference_queue_duration  # Triton's queueing-latency metric
```

## 5. Production

**Deployment pattern**: run the serving engine as a Kubernetes Deployment (see `10-infrastructure.md` §3.6 for the GPU-scheduling YAML), front it with a Service/Ingress, and put a lightweight API gateway (auth, rate limiting, request routing to the right model) in front of that — don't expose vLLM/Triton directly to the internet.

**Load balancing across replicas**: standard L4/L7 load balancing (round-robin via a K8s Service) works reasonably for LLM serving *if* each replica's continuous batching queue is roughly equally loaded, but because request cost varies wildly (short vs. long generations), a smarter gateway that tracks each replica's current queue depth / in-flight request count and routes to the least-loaded one meaningfully reduces tail latency versus naive round-robin.

**Request queuing**: both vLLM and Triton queue excess requests internally rather than rejecting them outright, up to configurable limits (`--max-num-seqs` in vLLM, `max_queue_delay_microseconds` + instance count in Triton) — but you still need an application-level timeout and backpressure signal (HTTP 429) once queue depth exceeds a threshold, otherwise clients wait indefinitely during a traffic spike.

**Model versioning and canary deployments**: Triton natively supports multiple model versions in the same repository (`1/`, `2/`, ...) with policies to serve the latest, a specific pinned version, or all versions simultaneously — useful for canarying a fine-tuned checkpoint against a small percentage of traffic before full rollout. With vLLM, canarying is typically done at the Kubernetes/gateway layer: run two Deployments (`stable` and `canary`) behind one Service, and weight traffic between them via an Ingress/service-mesh traffic-split rule (e.g., Istio VirtualService with `weight: 95`/`weight: 5`), monitoring latency/error-rate/eval-score deltas before shifting more traffic.

**OOM troubleshooting checklist**:
```bash
kubectl logs <pod> -n ai-app | grep -i "CUDA out of memory"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv   # confirm actual usage vs. configured utilization cap
# Mitigations in priority order:
#  1. lower --gpu-memory-utilization slightly (leave more headroom for fragmentation)
#  2. lower --max-model-len (if you don't need very long context, don't reserve for it)
#  3. lower --max-num-seqs (cap concurrent sequences admitted into the batch)
#  4. switch to a quantized checkpoint (AWQ/GPTQ) to shrink weight footprint
#  5. scale out horizontally (more replicas) instead of cramming more into one GPU
```

**Monitoring dashboard essentials** (Grafana panels backed by Prometheus scraping vLLM's `/metrics` or Triton's `/metrics`): GPU utilization and memory (via DCGM), requests running / waiting, TTFT p50/p95/p99, tokens/sec throughput, cache hit rate (if prefix caching is enabled), and request error rate.

## 6. Trade-offs

| Dimension | vLLM | NVIDIA Triton (+ TensorRT-LLM) |
|---|---|---|
| Primary focus | LLM-native serving, simplicity | general multi-framework, multi-model serving |
| Setup complexity | low — one `vllm serve` command | higher — build TRT engines, write config.pbtxt, manage model repo |
| OpenAI-API compatibility | native, built-in | requires an adapter layer or the vLLM backend |
| Non-LLM model support | none (LLM/VLM focused) | yes — ONNX, TensorRT, PyTorch, custom Python backends |
| Ensembles/pipelines | no native concept | yes — first-class ensemble scheduling |
| Raw throughput ceiling (well-tuned) | excellent, PagedAttention-driven | excellent, often best-in-class with compiled TensorRT engines |
| Build/compile step | none — load HF checkpoints directly | TensorRT-LLM requires an engine build step per model/GPU arch |
| Best fit | startups/teams serving 1-3 LLMs, fast iteration | enterprises standardizing serving across many heterogeneous models, need ensembles/strict SLAs with compiled engines |
| Operational maturity needed | lower | higher (dedicated MLOps/platform investment pays off at scale) |

Choose **vLLM** when you're serving one or a few open-weight LLMs, want the fastest path from "model on Hugging Face Hub" to "OpenAI-compatible endpoint," and don't need to standardize serving across many non-LLM model types. Choose **Triton** when you already have (or are building) a multi-model platform spanning classifiers, embedding models, rerankers, and LLMs that all need to share an operational story (metrics, versioning, A/B/canary, ensembles), or when you need the extra throughput/latency headroom that a compiled TensorRT-LLM engine can provide and you have the engineering capacity to maintain the build pipeline for those engines.

## Practical Projects (fully worked)

### Project 1 — Deploy an open-source LLM with vLLM
Solution: §3.1. Also works unmodified for Llama and Qwen checkpoints:
```bash
vllm serve meta-llama/Meta-Llama-3.1-8B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.9
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.9
```

### Project 2 — Expose an OpenAI-compatible endpoint
Solution: §3.1 (`vllm serve`) + §3.2 (`client.py`). Confirm compatibility by pointing LangChain/LlamaIndex's `ChatOpenAI`/`OpenAI` classes at `base_url="http://localhost:8000/v1"` unmodified — this is exactly how `06-rag.md` and `05-agent-frameworks.md` LLM integrations can be swapped to a self-hosted model with zero code changes, only a base URL change.

### Project 3 — Benchmark concurrent requests
Solution: §3.3 (`bench_concurrency.py`) plus the official `vllm bench serve` CLI command shown in the same section. Run both and compare TTFT/throughput numbers to sanity-check your own harness.

### Project 4 — Compare batch sizes
Solution: run `bench_concurrency.py` at concurrency `[1, 4, 16, 64]`, record the table in §3.4, and plot aggregate throughput (y) vs. concurrency (x) — the inflection point where the curve flattens is your practically-useful max concurrency for this model/hardware.

### Project 5 — Monitor GPU utilization
Solution: §3.5 (`nvidia-smi` one-liners + `dcgm-exporter.yaml` DaemonSet). Wire the Prometheus scrape target into Grafana and build a panel plotting `DCGM_FI_DEV_GPU_UTIL` against `vllm:num_requests_running` to visually correlate load with utilization.

### Project 6 — Experiment with quantized models
Solution: §3.6. Run the same `bench_concurrency.py` harness against the fp16 and AWQ-quantized variants of the same model on the same GPU and compare memory footprint (`nvidia-smi`), max concurrency before OOM, and throughput — record all three in a table to make the quantization trade-off concrete rather than theoretical.

## Interview Q&A

**Q1: What is the KV cache and why does it matter?**
During autoregressive generation, each new token's attention computation needs the key and value vectors of every previous token in the sequence. Without caching, generating token N would require recomputing the key/value projections for all N-1 prior tokens from scratch at every single step — an O(N²) waste, since those projections never change once a token has been processed. The KV cache stores these key/value tensors in GPU memory as they're computed, so each decode step only computes the new token's own query/key/value and then does attention against the cached keys/values of everything before it — reducing each decode step to roughly O(N) work instead of O(N²) for the sequence. The cost is memory: KV cache size scales with `2 × num_layers × num_heads × head_dim × sequence_length × batch_size × dtype_size`, meaning long contexts and large batch sizes directly consume GPU memory that would otherwise go to weights or to serving more concurrent users — this is precisely the resource-management tension that techniques like PagedAttention, prefix caching, and quantization are designed to relieve.

**Q2: What is PagedAttention?**
PagedAttention is vLLM's technique for managing the KV cache using an approach borrowed from operating-system virtual memory: instead of reserving one large contiguous block of GPU memory per sequence sized for the worst case (e.g., the maximum possible sequence length), it divides the KV cache into small fixed-size "pages" (blocks of, say, 16 tokens), allocates pages on demand as a sequence actually grows, and maintains a per-sequence "page table" mapping logical token positions to physical, potentially non-contiguous, memory pages. This eliminates the two major sources of waste in naive KV cache allocation: internal fragmentation (reserving for a max length that's rarely reached) and external fragmentation (fixed-size reservations leaving unusable gaps between sequences of different lengths). The practical effect is that far more concurrent sequences fit in the same GPU memory budget, which directly increases the batch size continuous batching can sustain, which directly increases serving throughput — benchmarks in the original vLLM paper showed 2-4x throughput improvements over prior serving systems largely attributable to this memory efficiency gain. PagedAttention also enables efficient prefix sharing (multiple sequences with a common prompt prefix can literally share the same physical pages for that prefix) which is the mechanism underlying vLLM's prefix caching feature.

**Q3: Why does continuous batching improve throughput over static batching?**
Static batching groups a fixed set of requests, runs the forward pass repeatedly until *every* request in that batch finishes, and only then admits a new batch — meaning a batch's total duration is dictated by its longest-running request, during which GPU slots for already-finished shorter requests sit completely idle rather than doing useful work, and new incoming requests must wait for the entire batch to drain even if GPU capacity is free. Continuous batching (in-flight batching) instead treats the batch as a dynamic set that's re-evaluated at every single decode step: the moment any sequence in the batch finishes (hits EOS or its max token limit), its slot is immediately freed and backfilled with the next waiting request, so the GPU is doing useful decode work for some live sequence in essentially every slot at every step, with no coordination required across request completion times. Because LLM request durations vary enormously (tens of tokens to thousands), this difference compounds: static batching's effective GPU utilization is bounded by the variance in request lengths within each batch, while continuous batching decouples per-request completion from the scheduling granularity entirely, which is why production vLLM/TensorRT-LLM deployments report multiples of the throughput achievable with naive batching under realistic, length-varying traffic.

**Q4: What's the difference between latency and throughput, and how do you reason about the trade-off in LLM serving?**
Latency is how long a single request takes to get its response (often split into TTFT — time to first token — and inter-token latency for subsequent tokens, since streaming UIs care about both independently). Throughput is the aggregate rate of useful work the system produces across all concurrent requests, usually measured in tokens/sec summed across every in-flight request. These two metrics are in direct tension in LLM serving because the mechanism that improves throughput — batching more sequences' decode steps together into one GPU forward pass — necessarily makes each individual step slightly slower (since the matmul now has a larger effective batch dimension), which raises per-request inter-token latency even as aggregate throughput rises. The practical implication is that you don't pick one setting globally; you pick a target operating point on the latency-throughput curve (e.g., §3.4's table) based on your product's actual SLA — a conversational chat UI needs low TTFT and low inter-token latency even at the cost of some throughput headroom (so you'd cap `--max-num-seqs` conservatively), while a background batch-summarization job cares only about aggregate tokens/sec and should be run at the highest concurrency the GPU can sustain, since no human is waiting on any single response.

**Q5: How do you optimize GPU memory usage for LLM serving?**
I'd work through the GPU memory budget systematically: weights (fixed by model size and precision — quantize to AWQ/GPTQ 4-bit if weight footprint is the bottleneck and the accuracy hit is acceptable for the use case), KV cache (bounded by `--max-model-len` and `--max-num-seqs`/`--gpu-memory-utilization` in vLLM — don't reserve for a max context length far longer than what your actual traffic uses, since every unused token-slot of headroom is memory that could otherwise serve more concurrent users), and activation/CUDA overhead (generally small and mostly fixed, but leave realistic headroom — `gpu_memory_utilization` of 0.95+ often causes fragmentation-related OOMs under bursty load even if steady-state usage fits). Beyond those direct levers, PagedAttention and prefix caching both reduce *effective* KV cache consumption without touching any config knob, by eliminating fragmentation and reusing cache across requests sharing a prefix (e.g., a long shared system prompt in a RAG/agent pipeline) — enabling `--enable-prefix-caching` is close to a free win whenever your workload has repeated prefixes. Finally, if a single model genuinely needs more memory than one GPU provides, tensor parallelism shards the weights (and proportionally the KV cache) across multiple GPUs — but I'd only reach for that once I'd verified it's actually a weight-capacity problem and not a configuration problem, since adding GPUs is the most expensive lever available.

**Q6: When would you use Triton instead of vLLM?**
I'd reach for Triton over vLLM in a few concrete situations: first, when the serving platform needs to host multiple *kinds* of models under one consistent operational story — e.g., an embedding model, a cross-encoder reranker, a classification model, and an LLM all served with the same metrics format, versioning scheme, and deployment tooling, which vLLM (LLM-only) simply doesn't address. Second, when the workload genuinely benefits from a compiled TensorRT-LLM engine's extra throughput/latency headroom and the team has the engineering capacity to own the engine-build pipeline (building, validating, and redeploying compiled engines per model/GPU architecture is real ongoing work that vLLM's "just load the Hugging Face checkpoint" model avoids entirely). Third, when I need Triton's ensemble scheduling to compose a served pipeline — e.g., tokenization, retrieval-augmented pre-processing, the model call, and post-processing — as one versioned, horizontally-scalable unit rather than hand-wiring those stages across separate app-layer services. Conversely, if the task is "stand up an OpenAI-compatible endpoint for one or two open-weight LLMs as fast as possible, with minimal ongoing engine-maintenance overhead," vLLM is almost always the better starting point, and many teams only migrate parts of their stack to Triton once they've outgrown a single-framework, single-model-type serving story.
