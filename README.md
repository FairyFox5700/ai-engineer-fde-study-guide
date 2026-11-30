# AI Engineer & FDE — Complete Technology Study Guide

A comprehensive, self-study curriculum for becoming a production-grade AI Engineer / Forward Deployed Engineer (FDE). Covers Python, APIs, ML fundamentals, LLM integration, agents, RAG, vector search, evaluation, observability, infrastructure, and model serving — with practical projects and interview questions for every topic.

This README is the curriculum outline (topics, projects, and interview questions to know). For **real, runnable, hands-on guides** — actual code, Dockerfiles, Kubernetes YAML, SQL, and worked project solutions for every single topic below — see the full practical guides in [`docs/`](docs/):

| # | Guide | What's inside |
|---|---|---|
| 1 | [Python](docs/01-python.md) | Async, concurrency, GIL, NumPy/Pandas, testing — with runnable code |
| 2 | [FastAPI](docs/02-fastapi.md) | Streaming/SSE/WebSockets, auth, rate limiting — full API examples |
| 3 | [ML — PyTorch & Hugging Face](docs/03-ml-pytorch-huggingface.md) | Backprop, transformers, LoRA fine-tuning, quantization code |
| 4 | [LLM APIs — OpenAI/Anthropic/Gemini](docs/04-llm-apis.md) | Provider-agnostic client, streaming, fallback, structured output |
| 5 | [Agent Frameworks — OpenAI Agents SDK & LangGraph](docs/05-agent-frameworks.md) | ReAct, StateGraph, human-in-the-loop, multi-agent code |
| 6 | [RAG — LlamaIndex & Haystack](docs/06-rag.md) | Chunking strategies, hybrid search, reranking, real pipelines |
| 7 | [Vector Search — Qdrant & pgvector](docs/07-vector-search.md) | HNSW internals, filtering, benchmarks, SQL + Python code |
| 8 | [Evaluation — Ragas/DeepEval](docs/08-evaluation.md) | Retrieval metrics from scratch, golden datasets, CI gates |
| 9 | [Observability — Langfuse & OpenTelemetry](docs/09-observability.md) | Tracing, cost tracking, dashboards, runbooks |
| 10 | [Infrastructure — Docker & Kubernetes](docs/10-infrastructure.md) | Dockerfiles, HPA, GPU scheduling, health checks |
| 11 | [Model Serving — vLLM & NVIDIA Triton](docs/11-model-serving.md) | PagedAttention, benchmarking, quantization commands |
| 12 | [Production Architecture — Capstone](docs/12-production-architecture.md) | Full enterprise RAG assistant skeleton tying everything together |
| 13 | [Agent Reliability Platforms — LangSmith, Guardrails AI & Temporal](docs/13-agent-reliability-platforms.md) | Tracing/eval, structured output validation, durable execution — worked code |

Each guide follows the same structure: **Fundamentals → Architecture → Implementation (worked code) → Performance → Production → Trade-offs → Practical Projects (fully solved) → Interview Q&A (real answers)**.

## Table of Contents

- [How to study each technology](#how-to-study-each-technology)
- [1. Python — Programming Language](#1-python--programming-language)
- [2. FastAPI — API Development](#2-fastapi--api-development)
- [3. Machine Learning — PyTorch and Hugging Face](#3-machine-learning--pytorch-and-hugging-face)
- [4. LLM APIs — OpenAI, Anthropic and Gemini](#4-llm-apis--openai-anthropic-and-gemini)
- [5. Agent Frameworks — OpenAI Agents SDK and LangGraph](#5-agent-frameworks--openai-agents-sdk-and-langgraph)
- [6. RAG — LlamaIndex and Haystack](#6-rag--llamaindex-and-haystack)
- [7. Vector Search — Qdrant and pgvector](#7-vector-search--qdrant-and-pgvector)
- [8. Evaluation — Ragas, DeepEval and Custom Evals](#8-evaluation--ragas-deepeval-and-custom-evals)
- [9. Observability — Langfuse and OpenTelemetry](#9-observability--langfuse-and-opentelemetry)
- [10. Infrastructure — Docker and Kubernetes](#10-infrastructure--docker-and-kubernetes)
- [11. Model Serving — vLLM and NVIDIA Triton](#11-model-serving--vllm-and-nvidia-triton)
- [12. Production AI Architecture — Integration](#12-production-ai-architecture--integration)
- [13. Agent Reliability Platforms — LangSmith, Guardrails AI and Temporal](#13-agent-reliability-platforms--langsmith-guardrails-ai-and-temporal)
- [Final competency checklist](#final-competency-checklist)

---

## How to study each technology

For every topic, study these six dimensions:

1. **Fundamentals:** What is it? Why does it exist? What problem does it solve?
2. **Architecture:** How does it work internally? What are its components?
3. **Implementation:** How do I build something with it?
4. **Performance:** What affects latency, throughput, memory, cost and scalability?
5. **Production:** How do I deploy, secure, monitor and troubleshoot it?
6. **Trade-offs:** When should I use it, and when should I choose an alternative?

---

# 1. PYTHON — Programming Language

### Learning objectives
Become comfortable building production-grade AI applications in Python.

### Topics to study

**Python fundamentals**
- Variables, data types and collections
- Lists, dictionaries, sets and tuples
- List and dictionary comprehensions
- Functions, decorators and generators
- Classes, inheritance and composition
- Type hints and Pydantic
- Exception handling
- Context managers
- Iterators and generators

**Advanced Python**
- Asyncio and asynchronous programming
- Threads vs processes
- Concurrency and parallelism
- GIL and its implications
- Memory management
- Garbage collection
- Dependency management
- Virtual environments
- Packaging and modules

**Data handling**
- NumPy
- Pandas
- JSON and serialization
- CSV and Parquet
- Data validation
- Streaming data processing

**Engineering practices**
- Pytest
- Unit and integration testing
- Mocking
- Logging
- Debugging
- Ruff and formatting
- Project structure
- Environment variables
- Configuration management

### Practical projects
- Build an asynchronous API client.
- Process a large JSON dataset.
- Build a document ingestion pipeline.
- Implement concurrent API requests.
- Write unit and integration tests.

### Interview questions
- What is the difference between async and threading?
- How does Python manage memory?
- What happens when you use `await`?
- What is a generator and why is it useful?
- How would you process one million records efficiently?

---

# 2. FASTAPI — API Development

### Learning objectives
Build scalable backend services for AI applications.

### Topics to study

**HTTP fundamentals**
- HTTP methods: GET, POST, PUT, PATCH, DELETE
- HTTP status codes
- Headers and query parameters
- Request and response bodies
- REST architecture
- JSON serialization
- Authentication and authorization

**FastAPI fundamentals**
- Routes and endpoints
- Path and query parameters
- Pydantic models
- Request validation
- Response models
- Dependency injection
- Middleware
- Exception handling
- OpenAPI and Swagger

**Advanced API development**
- Async endpoints
- Background tasks
- Streaming responses
- Server-Sent Events (SSE)
- WebSockets
- File uploads
- Pagination
- Rate limiting
- Caching
- API versioning

**Security**
- OAuth2
- JWT
- API keys
- CORS
- Input validation
- Secrets management

**Production**
- Connection pooling
- Database integration
- Redis
- Logging
- Health checks
- Docker deployment
- Load testing

### Practical projects
- Create an LLM chat API.
- Build a streaming endpoint.
- Implement authentication.
- Create a document upload API.
- Implement rate limiting and caching.

### Interview questions
- What happens when an HTTP request reaches FastAPI?
- What is dependency injection?
- What is the difference between async and sync endpoints?
- How would you handle 1,000 concurrent requests?
- How would you secure an AI API?

---

# 3. MACHINE LEARNING — PyTorch and Hugging Face

### Learning objectives
Understand how ML models work instead of treating them as black boxes.

### Topics to study

**Machine learning fundamentals**
- Supervised learning
- Unsupervised learning
- Reinforcement learning
- Classification and regression
- Training, validation and test datasets
- Overfitting and underfitting
- Bias and variance
- Feature engineering
- Loss functions
- Optimization

**Deep learning**
- Neural networks
- Perceptrons
- Activation functions
- Forward propagation
- Backpropagation
- Gradient descent
- Optimizers
- Batch normalization
- Dropout

**PyTorch**
- Tensors
- Tensor operations
- Autograd
- Computational graphs
- nn.Module
- DataLoader
- Training loops
- GPU acceleration
- Model checkpoints
- Mixed precision

**Transformers**
- Tokenization
- Embeddings
- Positional encoding
- Attention mechanism
- Self-attention
- Multi-head attention
- Encoder and decoder
- Transformer architecture

**Hugging Face**
- Transformers library
- Model Hub
- Tokenizers
- Pipelines
- Datasets
- Fine-tuning
- PEFT
- LoRA
- Quantization

### Practical projects
- Train a basic neural network.
- Use a pretrained transformer.
- Fine-tune a small language model.
- Compare inference on CPU and GPU.
- Experiment with quantization.

### Interview questions
- Explain backpropagation.
- What is the attention mechanism?
- What is the difference between training and inference?
- What is LoRA?
- What happens when a model overfits?
- How does quantization reduce memory usage?

---

# 4. LLM APIs — OpenAI, Anthropic and Gemini

### Learning objectives
Understand how to integrate commercial LLMs into real applications.

### Topics to study

**LLM fundamentals**
- Tokens and tokenization
- Context windows
- Temperature
- Top-p
- System and user prompts
- Completion vs chat APIs
- Structured outputs
- JSON mode
- Stop sequences

**API capabilities**
- Text generation
- Streaming
- Tool calling
- Function calling
- Vision and image inputs
- Audio inputs and outputs
- Multimodal models
- Batch processing
- Embeddings

**Provider comparison**
- OpenAI API
- Anthropic API
- Gemini API

Study differences in:
- Model capabilities
- Context windows
- Tool calling
- Structured outputs
- Streaming
- Rate limits
- Pricing
- Reliability
- Safety mechanisms

**Production engineering**
- Retry policies
- Exponential backoff
- Rate limiting
- Token budgeting
- Prompt versioning
- Model fallback
- Caching
- Cost optimization
- Timeout handling

### Practical projects
- Create a provider-agnostic LLM client.
- Implement streaming responses.
- Implement structured JSON extraction.
- Build a model fallback strategy.
- Compare model quality and cost.

### Interview questions
- How does temperature affect output?
- What is the difference between context length and output tokens?
- How do you handle rate limits?
- How would you reduce LLM API costs?
- How do you choose between different LLM providers?

---

# 5. AGENT FRAMEWORKS — OpenAI Agents SDK and LangGraph

### Learning objectives
Build reliable agents that can reason, use tools and execute workflows.

### Topics to study

**Agent fundamentals**
- What is an AI agent?
- LLM vs agent
- Agent loop
- Planning and execution
- Tool calling
- Function calling
- State management
- Short-term and long-term memory
- Multi-agent systems

**Agent architecture**
- ReAct
- Plan-and-execute
- Reflection
- Routing
- Orchestration
- Handoffs
- Supervisor architecture
- Hierarchical agents
- Human-in-the-loop

**OpenAI Agents SDK**
- Agents
- Tools
- Handoffs
- Guardrails
- Sessions
- Tracing
- Agent orchestration

**LangGraph**
- Graph-based workflows
- Nodes and edges
- StateGraph
- Conditional routing
- Checkpointing
- Persistence
- Interrupts
- Human approval
- Subgraphs

**Production concerns**
- Infinite loops
- Tool failures
- State corruption
- Retry strategies
- Permissions
- Agent security
- Idempotency
- Cost and latency
- Deterministic workflows

### Practical projects
- Build a research agent.
- Build an agent that uses external APIs.
- Create a multi-agent workflow.
- Implement human approval before actions.
- Build a stateful customer support agent.

### Interview questions
- What makes an agent different from an LLM chain?
- When would you use LangGraph instead of a simple Python workflow?
- How do you prevent infinite agent loops?
- How do you manage agent state?
- When should you avoid multi-agent architecture?

---

# 6. RAG — LlamaIndex and Haystack

### Learning objectives
Understand how to build retrieval-augmented generation systems with reliable answers.

### Topics to study

**RAG fundamentals**
- What is RAG?
- Why use RAG?
- RAG vs fine-tuning
- Retrieval pipeline
- Generation pipeline
- Grounded generation

**Document ingestion**
- Data sources
- Document loaders
- File parsing
- PDF extraction
- HTML and Markdown
- Metadata extraction
- Data cleaning
- Deduplication
- Chunking

**Chunking strategies**
- Fixed-size chunking
- Recursive chunking
- Semantic chunking
- Sentence-based chunking
- Parent-child chunking
- Overlapping chunks
- Contextual retrieval

**Indexing**
- Embedding generation
- Vector indexing
- Metadata indexing
- Sparse indexing
- Hybrid indexing
- Incremental indexing
- Index updates and deletion

**Retrieval**
- Semantic search
- Keyword search
- BM25
- Hybrid search
- Metadata filtering
- Query rewriting
- Multi-query retrieval
- HyDE
- Reranking
- Top-K retrieval

**Generation**
- Context construction
- Prompt templates
- Context window management
- Citation generation
- Grounded answers
- Handling missing information
- Hallucination reduction

**Advanced RAG**
- Graph RAG
- Agentic RAG
- Multi-hop retrieval
- Self-query retrieval
- Hierarchical retrieval
- Parent-document retrieval
- Query decomposition

**Frameworks**
- LlamaIndex
- Haystack

### Practical projects
- Build an end-to-end PDF RAG system.
- Compare chunking strategies.
- Implement hybrid retrieval.
- Add a reranker.
- Build a metadata-filtered RAG system.
- Implement incremental document updates.

### Interview questions
- What data should be indexed and what should not?
- How does chunk size affect retrieval?
- What is the difference between semantic and keyword search?
- Why would you use a reranker?
- How do you debug poor retrieval?
- How would you build RAG for millions of documents?

---

# 7. VECTOR SEARCH — Qdrant and pgvector

### Learning objectives
Understand vector databases, similarity search and retrieval performance.

### Topics to study

**Vector fundamentals**
- Vectors
- Embeddings
- Vector dimensions
- Cosine similarity
- Euclidean distance
- Dot product
- Distance metrics
- Similarity vs distance

**Vector database architecture**
- Collections
- Points
- IDs
- Payloads
- Metadata
- Indexes
- Storage
- Filtering
- Replication
- Sharding

**Indexing algorithms**
- HNSW
- IVF
- Flat search
- Approximate nearest neighbor
- Exact nearest neighbor
- Quantization
- Scalar quantization
- Product quantization

**Qdrant**
- Collections
- Points
- Payload indexing
- Filters
- Search
- Hybrid search
- Sparse vectors
- Dense vectors
- Reranking integration
- HNSW configuration
- Quantization
- Distributed deployment

**pgvector**
- Vector data type
- PostgreSQL integration
- HNSW indexes
- IVFFlat indexes
- SQL filtering
- Hybrid search with PostgreSQL
- Transactions

**Performance**
- Index build time
- Search latency
- Recall
- Throughput
- Memory consumption
- Storage
- Filter selectivity
- Dataset size
- Embedding dimensions

### Practical projects
- Store embeddings in Qdrant.
- Build semantic search.
- Compare HNSW and exact search.
- Implement metadata filtering.
- Compare Qdrant and pgvector.
- Benchmark retrieval at different dataset sizes.

### Interview questions
- What is HNSW?
- What is the difference between ANN and exact search?
- How do filters affect vector search?
- How does vector dimension affect performance?
- When would you choose pgvector over Qdrant?

---

# 8. EVALUATION — Ragas, DeepEval and Custom Evals

### Learning objectives
Measure whether an AI application actually works.

### Topics to study

**Evaluation fundamentals**
- Why evaluate LLM applications?
- Offline vs online evaluation
- Golden datasets
- Test datasets
- Evaluation metrics
- Deterministic vs probabilistic tests
- Regression testing
- A/B testing

**RAG evaluation**
- Context precision
- Context recall
- Faithfulness
- Answer relevancy
- Context relevancy
- Retrieval precision
- Retrieval recall
- Hit rate
- MRR
- NDCG

**Agent evaluation**
- Task completion
- Tool selection accuracy
- Tool execution correctness
- Workflow completion
- Trajectory evaluation
- State correctness
- Safety evaluation

**Frameworks**
- Ragas
- DeepEval
- Custom evaluation pipelines

**LLM-as-a-judge**
- Judge models
- Rubrics
- Pairwise evaluation
- Scoring
- Judge reliability
- Calibration
- Human evaluation

**Production evaluation**
- Evaluation datasets
- CI/CD integration
- Regression detection
- Thresholds
- Failure analysis
- Continuous evaluation
- Human feedback

### Practical projects
- Build a golden dataset of 100 questions.
- Evaluate RAG retrieval separately from generation.
- Compare two embedding models.
- Build an automated evaluation pipeline.
- Create regression tests for an agent.
- Build a dashboard of evaluation results.

### Interview questions
- How do you know whether your RAG system is good?
- What is the difference between faithfulness and answer relevancy?
- Why is LLM-as-a-judge unreliable?
- How do you evaluate an agent?
- How do you prevent regressions after changing prompts?

---

# 9. OBSERVABILITY — Langfuse and OpenTelemetry

### Learning objectives
Understand what happens inside an AI application after deployment.

### Topics to study

**Observability fundamentals**
- Logs
- Metrics
- Traces
- Distributed tracing
- Correlation IDs
- Structured logging
- Monitoring vs observability

**LLM observability**
- Prompt tracing
- Model calls
- Token usage
- Latency
- Cost
- Retrieval traces
- Tool calls
- Agent steps
- Errors
- User feedback

**Langfuse**
- Traces
- Observations
- Sessions
- Prompt management
- Scores
- Datasets
- Evaluations
- Cost tracking

**OpenTelemetry**
- Traces
- Spans
- Attributes
- Context propagation
- Instrumentation
- Collectors
- Exporters
- Semantic conventions

**Production monitoring**
- P50, P95 and P99 latency
- Error rates
- Throughput
- Token consumption
- Cost per request
- Rate-limit errors
- Timeouts
- Retrieval quality degradation

**Troubleshooting**
- Slow model responses
- Failed tool calls
- Retrieval failures
- Increased costs
- Provider outages
- Memory leaks
- Bottleneck identification

### Practical projects
- Instrument a FastAPI application.
- Trace a complete RAG request.
- Track LLM costs per user.
- Monitor agent execution.
- Create latency and error dashboards.

### Interview questions
- What is distributed tracing?
- What is the difference between logs, metrics and traces?
- How do you investigate a slow RAG response?
- How do you monitor LLM costs?
- What are P95 and P99 latencies?

---

# 10. INFRASTRUCTURE — Docker and Kubernetes

### Learning objectives
Deploy AI applications reliably and understand how they scale.

### Topics to study

**Docker fundamentals**
- Containers
- Images
- Dockerfiles
- Layers
- Volumes
- Networks
- Environment variables
- Docker Compose
- Multi-stage builds
- Container security

**Kubernetes fundamentals**
- Cluster architecture
- Nodes
- Pods
- Deployments
- Services
- Ingress
- ConfigMaps
- Secrets
- Namespaces
- Persistent volumes

**Scaling**
- Horizontal Pod Autoscaler
- Vertical Pod Autoscaler
- Cluster autoscaling
- Load balancing
- Resource requests
- Resource limits
- CPU and memory management

**Production**
- Health checks
- Readiness probes
- Liveness probes
- Rolling deployments
- Rollbacks
- Monitoring
- Secrets management
- Networking
- Service discovery

**AI infrastructure**
- GPU scheduling
- GPU memory
- Model storage
- Distributed inference
- Queue-based processing
- Batch workers
- Autoscaling inference services

### Practical projects
- Dockerize a FastAPI application.
- Run an API and database using Docker Compose.
- Deploy an AI application to Kubernetes.
- Configure autoscaling.
- Deploy an application with health checks.

### Interview questions
- What is the difference between a container and a virtual machine?
- What happens when a Kubernetes pod crashes?
- What is the difference between a Deployment and a Service?
- How does autoscaling work?
- How would you deploy an AI application with GPU requirements?

---

# 11. MODEL SERVING — vLLM and NVIDIA Triton

### Learning objectives
Understand how models are deployed and served efficiently.

### Topics to study

**Inference fundamentals**
- Training vs inference
- Prefill and decode
- Autoregressive generation
- KV cache
- GPU memory
- Throughput
- Latency
- Batch inference
- Streaming inference

**LLM inference optimization**
- Continuous batching
- PagedAttention
- Prefix caching
- KV cache management
- Quantization
- Tensor parallelism
- Pipeline parallelism
- Speculative decoding
- FlashAttention

**vLLM**
- OpenAI-compatible API
- PagedAttention
- Continuous batching
- KV cache
- Tensor parallelism
- Model loading
- Quantization
- Serving configuration
- Benchmarking

**NVIDIA Triton**
- Model repository
- Model configuration
- Inference server
- Dynamic batching
- Model ensembles
- Concurrent execution
- GPU acceleration
- Metrics

**Production serving**
- Model deployment
- Load balancing
- Autoscaling
- GPU utilization
- OOM troubleshooting
- Request queuing
- Model versioning
- Canary deployments

### Practical projects
- Deploy an open-source LLM with vLLM.
- Expose an OpenAI-compatible endpoint.
- Benchmark concurrent requests.
- Compare batch sizes.
- Monitor GPU utilization.
- Experiment with quantized models.

### Interview questions
- What is the KV cache?
- What is PagedAttention?
- Why does continuous batching improve throughput?
- What is the difference between latency and throughput?
- How do you optimize GPU memory usage?
- When would you use Triton instead of vLLM?

---

# 12. PRODUCTION AI ARCHITECTURE — Integration

### Learning objectives
Connect all the technologies into one production-grade AI application.

### Architecture concepts
- Microservices
- API gateways
- Event-driven architecture
- Message queues
- Redis caching
- SQL and NoSQL databases
- Object storage
- Authentication
- Authorization
- Multi-tenancy
- Secrets management
- CI/CD
- Fault tolerance
- Disaster recovery

### AI system design
- Model selection
- Data ingestion
- Embedding generation
- Vector indexing
- Retrieval
- Reranking
- Context construction
- LLM orchestration
- Agent execution
- Evaluation
- Observability
- Deployment

### Production trade-offs
- Accuracy vs latency
- Cost vs quality
- Retrieval recall vs precision
- Chunk size vs context relevance
- Model size vs inference cost
- Synchronous vs asynchronous processing
- Managed APIs vs self-hosted models

### Capstone project

Build an enterprise AI knowledge assistant with:

1. FastAPI backend.
2. OpenAI or Anthropic integration.
3. Document ingestion pipeline.
4. Qdrant vector database.
5. Hybrid retrieval.
6. Reranking.
7. Agent workflow using LangGraph.
8. Evaluation using Ragas or custom evaluations.
9. Langfuse and OpenTelemetry tracing.
10. Docker deployment.

### Final deliverables
- Architecture diagram.
- API specification.
- Database schema.
- RAG evaluation report.
- Performance benchmark.
- Cost analysis.
- Deployment documentation.
- Production-readiness checklist.

---

# 13. AGENT RELIABILITY PLATFORMS — LangSmith, Guardrails AI and Temporal

### Learning objectives
Close the three gaps a demo agent hits in production: you can't see what it did, its output isn't guaranteed to be well-formed, and a crash mid-task loses state. See the full guide: [`docs/13-agent-reliability-platforms.md`](docs/13-agent-reliability-platforms.md).

### Core concepts
- LangSmith: trace/dataset/evaluation model, zero-config LangChain/LangGraph instrumentation
- Guardrails AI: declared output validators, schema enforcement, PII/toxicity checks, re-ask on failure
- Temporal: workflows vs activities, durable event history, retry policies, human-in-the-loop signals
- How these three combine with LangGraph (orchestration), DeepEval (eval/CI gates) and OpenTelemetry (cross-stack correlation)

### Practical projects
1. Instrument an agent with LangSmith and identify its slowest/costliest span.
2. Build a golden dataset and compare two prompt versions via offline evaluation.
3. Add Guardrails schema validation with automatic re-ask to an agent's JSON output.
4. Add a PII-detection validator and verify it masks a leaked value.
5. Convert a linear agent script into a resumable Temporal workflow.
6. Add a human-in-the-loop approval step using a Temporal signal.

### Interview questions to know
- LangSmith vs Langfuse — when do you pick one over the other?
- How does Guardrails AI enforce structure, and what happens on validation failure?
- Why use Temporal instead of a retry decorator or a task queue?
- Which of the three would you add first to a production agent, and why?
- What failure mode is specific to the Guardrails re-ask pattern, and how do you guard against it?

---

## Final competency checklist

By the end, you should be able to:

- [ ] Build production Python applications.
- [ ] Design and implement REST APIs.
- [ ] Understand transformer architectures.
- [ ] Integrate multiple LLM providers.
- [ ] Build reliable AI agents.
- [ ] Design RAG pipelines.
- [ ] Optimize vector search.
- [ ] Evaluate retrieval and generation independently.
- [ ] Instrument and monitor AI systems.
- [ ] Deploy applications using Docker and Kubernetes.
- [ ] Serve open-source models.
- [ ] Design end-to-end production AI architectures.

**The ultimate goal:** Be able to independently design, build, evaluate, deploy, and troubleshoot an AI system rather than just connect existing AI libraries.
