# RAG — LlamaIndex and Haystack

## 1. Fundamentals

**Retrieval-Augmented Generation (RAG)** is the pattern of retrieving relevant external documents at query time and
inserting them into the LLM's context before generation, rather than relying solely on what the model memorized
during pretraining. It exists to solve three concrete problems that pure prompting and even fine-tuning don't solve
well: **freshness** (a model trained months ago can't know about yesterday's product update unless you tell it),
**grounding** (you need the model's answer to be traceable to a specific source document, both for correctness and
for citations/auditability), and **private/proprietary knowledge** (your internal wiki, contracts, and support
tickets were never in the training data and never should be — you don't want to fine-tune a model on sensitive data
and risk it leaking that data to other users).

**RAG vs fine-tuning** is a common point of confusion worth being precise about. Fine-tuning changes model *weights*
to shift behavior, style, or latent knowledge — it's appropriate when you want the model to reliably follow a
specific output format, adopt a tone, or get better at a narrow task pattern it's seen many examples of. It is a
poor tool for injecting *facts* you want the model to recall precisely and cite, because fine-tuning on
Q&A-style facts produces a model that approximately remembers the training distribution, not one that reliably
retrieves and quotes a specific source — and it cannot be updated by adding one new document; you'd have to
retrain. RAG, by contrast, is naturally update-able (add a document to the index, it's queryable moments later),
naturally traceable (you kept the retrieved chunk, you know what the answer was grounded in), and works with any
off-the-shelf model, including models you can't fine-tune. In practice, serious production systems use both:
fine-tuning for behavior/format/tone, RAG for facts/freshness/grounding — they are complementary, not competing.

The RAG pipeline has two conceptually separate halves. The **retrieval pipeline** runs offline (indexing: load →
parse → clean → chunk → embed → store) and online (at query time: embed the query → search the index → optionally
rerank → return top-K chunks). The **generation pipeline** takes those retrieved chunks, constructs a prompt that
clearly separates "retrieved context" from "the user's question" and "instructions," and asks the LLM to answer
*using only* the provided context — critically, a well-designed RAG prompt explicitly instructs the model to say "I
don't know" or "the provided documents don't cover this" rather than falling back on parametric knowledge, which is
one of the main levers for reducing hallucination.

**Chunking** is the single highest-leverage design decision in a RAG system, and it's commonly under-engineered.
Chunk too large and you dilute relevance (a 2000-token chunk about five different topics means embedding similarity
search can't distinguish which part of it is relevant, and you waste context-window budget on irrelevant text within
the "relevant" chunk). Chunk too small and you lose context (a 50-token chunk might contain a pronoun with no
antecedent, or a number with no label). The chunking strategy must match the document structure and the retrieval
granularity you need — a sentence-level question ("what's the return policy window?") wants small, precise chunks;
a summarization task wants larger, more complete chunks. This is why production systems increasingly use **parent-
child** or **hierarchical** chunking: embed and search over small, precise child chunks, but when one matches,
return its larger parent chunk (or surrounding context) to the LLM — getting precise retrieval *and* sufficient
context simultaneously.

**Hybrid search** (combining dense vector similarity with sparse keyword search like BM25) exists because dense
embeddings and keyword matching fail in complementary ways: embeddings excel at semantic/paraphrase matching ("how
do I cancel my subscription" matching a document that says "terminating your plan") but can miss exact-match
requirements like product codes, error codes, acronyms, or rare proper nouns that weren't well-represented in the
embedding model's training data. BM25 is the opposite — perfect for exact terms, poor at paraphrase. Combining both
(typically via reciprocal rank fusion or a weighted score blend) consistently outperforms either alone on real-world
query distributions, which is why both LlamaIndex and Haystack ship first-class hybrid retrievers.

**Reranking** exists because the embedding model used for the initial retrieval (a "bi-encoder" — query and document
embedded independently, then compared via cosine similarity) is fast but less accurate than a "cross-encoder" that
jointly processes the query and a candidate document together and directly scores relevance. Bi-encoders must work
at index-build time without knowing the query in advance, so they necessarily lose some precision; cross-encoders
can't be used to search millions of documents (too slow, one inference per candidate), but they're cheap to apply to
just the top 20-50 candidates a bi-encoder already narrowed down. The standard production pattern — retrieve top-50
with a fast bi-encoder, rerank with a cross-encoder, keep top-5 for the LLM — reliably improves answer quality over
retrieval alone, often the single highest-ROI addition to a mediocre RAG system.

## 2. Architecture

```
                         OFFLINE: INDEXING
┌──────────┐   ┌───────┐   ┌────────┐   ┌─────────┐   ┌──────────────┐
│ Raw docs │──▶│ Parse  │──▶│ Clean/  │──▶│ Chunk   │──▶│ Embed + store │
│(PDF/HTML/│   │(loader)│   │ dedupe  │   │(strategy)│   │ (vector DB +  │
│ Markdown)│   └───────┘   └────────┘   └─────────┘   │  metadata)    │
└──────────┘                                           └──────────────┘

                         ONLINE: QUERY TIME
┌────────┐   ┌───────────┐   ┌───────────────┐   ┌──────────┐   ┌────────────┐
│ User   │──▶│ Query      │──▶│ Retrieve       │──▶│ Rerank    │──▶│ Construct   │
│ query  │   │ rewrite/   │   │ (dense + BM25  │   │ (cross-   │   │ prompt with │
└────────┘   │ HyDE/      │   │  hybrid, top-K)│   │ encoder,  │   │ context +   │
             │ decompose  │   └───────────────┘   │ top-N)    │   │ citations   │
             └───────────┘                         └──────────┘   └──────┬─────┘
                                                                           │
                                                                     ┌─────▼─────┐
                                                                     │   LLM      │
                                                                     │ generation │
                                                                     └───────────┘
```

**Metadata filtering** sits alongside the vector search as a pre- or post-filter: e.g., "only search documents where
`department == 'legal'` and `date > 2025-01-01`" — vector databases (Pinecone, Weaviate, Qdrant, Chroma) support
this natively as part of the ANN query, which is far more efficient than retrieving broadly and filtering after.
**Self-query retrieval** is the pattern where an LLM parses the user's natural-language query into both a semantic
search string *and* structured metadata filters (e.g., "support tickets from last month about billing" becomes
`query="billing issue"` + `filter: created_at > last_month AND category == 'billing'`).

**Multi-hop / agentic RAG** extends the single retrieve-then-generate pass into a loop: the model retrieves, decides
the result is insufficient to answer, reformulates or decomposes the query, retrieves again, and repeats — this is
RAG composed with the agent loop from `05-agent-frameworks.md`, useful for questions that require synthesizing facts
from multiple, non-co-located documents ("compare the Q1 and Q3 earnings reports"). **GraphRAG** builds a knowledge
graph (entities and relationships extracted from documents) alongside or instead of a flat vector index, enabling
retrieval that follows relationships ("who reports to the person who approved this contract?") that pure vector
similarity cannot express.

## 3. Implementation — Worked Examples

### 3.1 End-to-end PDF RAG with LlamaIndex

```python
# pip install llama-index llama-index-llms-openai llama-index-embeddings-openai
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# 1. Load — SimpleDirectoryReader auto-detects PDF, .md, .html, .txt, .docx, etc.
documents = SimpleDirectoryReader(input_dir="./docs_corpus").load_data()
print(f"Loaded {len(documents)} document(s)")

# 2. Chunk + embed + index — VectorStoreIndex handles node-splitting and embedding internally
index = VectorStoreIndex.from_documents(documents)

# 3. Persist to disk so you don't re-embed on every run
index.storage_context.persist(persist_dir="./storage")

# 4. Query
query_engine = index.as_query_engine(similarity_top_k=5)
response = query_engine.query("What is the warranty period for enterprise customers?")
print(response.response)
for node in response.source_nodes:
    print(f"  source: {node.metadata.get('file_name')} (score={node.score:.3f})")
```

```python
# Reloading a persisted index without re-embedding
from llama_index.core import StorageContext, load_index_from_storage

storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)
query_engine = index.as_query_engine(similarity_top_k=5)
print(query_engine.query("What is the warranty period for enterprise customers?").response)
```

### 3.2 End-to-end PDF RAG with Haystack

```python
# pip install haystack-ai pypdf
from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter, DocumentCleaner
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.builders import PromptBuilder
from haystack.components.generators import OpenAIGenerator

document_store = InMemoryDocumentStore()

# Indexing pipeline
indexing = Pipeline()
indexing.add_component("converter", PyPDFToDocument())
indexing.add_component("cleaner", DocumentCleaner())
indexing.add_component("splitter", DocumentSplitter(split_by="sentence", split_length=5, split_overlap=1))
indexing.add_component("embedder", OpenAIDocumentEmbedder(model="text-embedding-3-small"))
indexing.add_component("writer", DocumentWriter(document_store=document_store))
indexing.connect("converter", "cleaner")
indexing.connect("cleaner", "splitter")
indexing.connect("splitter", "embedder")
indexing.connect("embedder", "writer")
indexing.run({"converter": {"sources": ["warranty_policy.pdf"]}})

# Query pipeline
template = """
Answer the question using only the context below. If the context doesn't contain the answer, say so.
Context:
{% for doc in documents %}
{{ doc.content }}
{% endfor %}
Question: {{ question }}
Answer:
"""
query_pipeline = Pipeline()
query_pipeline.add_component("text_embedder", OpenAITextEmbedder(model="text-embedding-3-small"))
query_pipeline.add_component("retriever", InMemoryEmbeddingRetriever(document_store=document_store, top_k=5))
query_pipeline.add_component("prompt_builder", PromptBuilder(template=template))
query_pipeline.add_component("llm", OpenAIGenerator(model="gpt-4o-mini"))
query_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
query_pipeline.connect("retriever.documents", "prompt_builder.documents")
query_pipeline.connect("prompt_builder", "llm")

result = query_pipeline.run({
    "text_embedder": {"text": "What is the warranty period for enterprise customers?"},
    "prompt_builder": {"question": "What is the warranty period for enterprise customers?"},
})
print(result["llm"]["replies"][0])
```

### 3.3 Comparing chunking strategies

```python
# pip install llama-index sentence-transformers
from llama_index.core.node_parser import (
    SentenceSplitter,
    SemanticSplitterNodeParser,
    TokenTextSplitter,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Document

sample_text = """
RAG systems combine retrieval with generation. The retrieval component finds relevant documents
using vector similarity search. Dense embeddings capture semantic meaning, unlike keyword search.
However, keyword search excels at exact-match queries like product codes or error IDs.
Hybrid search combines both approaches using reciprocal rank fusion to merge rankings.
Reranking with a cross-encoder further improves precision on the top candidates before generation.
"""
doc = Document(text=sample_text)

# Fixed-size (token count based) — fast, naive, can split mid-sentence
fixed_splitter = TokenTextSplitter(chunk_size=40, chunk_overlap=5)
fixed_chunks = fixed_splitter.split_text(sample_text)

# Recursive/sentence-aware — respects sentence boundaries, standard default
sentence_splitter = SentenceSplitter(chunk_size=40, chunk_overlap=5)
sentence_chunks = [n.text for n in sentence_splitter.get_nodes_from_documents([doc])]

# Semantic — splits where embedding similarity between adjacent sentences drops (topic shift detection)
semantic_splitter = SemanticSplitterNodeParser(
    buffer_size=1, breakpoint_percentile_threshold=85, embed_model=OpenAIEmbedding()
)
semantic_chunks = [n.text for n in semantic_splitter.get_nodes_from_documents([doc])]

print("FIXED-SIZE CHUNKS:")
for c in fixed_chunks:
    print(" -", repr(c[:80]))
print("\nSENTENCE-AWARE CHUNKS:")
for c in sentence_chunks:
    print(" -", repr(c[:80]))
print("\nSEMANTIC CHUNKS:")
for c in semantic_chunks:
    print(" -", repr(c[:80]))
```

Fixed-size splitting will frequently cut a sentence in half ("Reranking with a cross-encoder further improves" |
"precision on the top candidates..."), hurting embedding quality since the embedding model sees an incomplete
thought. Sentence-aware splitting fixes that while staying close to your target chunk size. Semantic splitting goes
further, grouping sentences by actual topical coherence — in this sample it would tend to group the two
hybrid-search sentences together and separate the reranking sentence, since reranking is a related-but-distinct
subtopic.

### 3.4 Parent-child (hierarchical) retrieval

```python
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine

# Build a 3-level hierarchy: large parent chunks -> medium -> small leaf chunks
node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])
nodes = node_parser.get_nodes_from_documents(documents)
leaf_nodes = get_leaf_nodes(nodes)

docstore = SimpleDocumentStore()
docstore.add_documents(nodes)  # store ALL levels so parents can be resolved
storage_context = StorageContext.from_defaults(docstore=docstore)

# Index only the leaf (smallest, most precise) nodes for search
index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)

# AutoMergingRetriever: if enough leaf children of a parent match, return the parent chunk instead,
# giving the LLM fuller context without losing the precision of leaf-level matching.
base_retriever = index.as_retriever(similarity_top_k=6)
retriever = AutoMergingRetriever(base_retriever, storage_context, verbose=True)
query_engine = RetrieverQueryEngine.from_args(retriever)

response = query_engine.query("What is the enterprise warranty policy and how does it differ from standard?")
print(response.response)
```

### 3.5 Hybrid retrieval — dense + BM25

```python
# pip install rank_bm25 llama-index
from rank_bm25 import BM25Okapi
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
import numpy as np

class HybridRetriever(BaseRetriever):
    """Combines a dense vector retriever with BM25 keyword search via reciprocal rank fusion."""

    def __init__(self, vector_retriever, nodes, k_rrf: int = 60, top_k: int = 5):
        self.vector_retriever = vector_retriever
        self.nodes = nodes
        self.corpus = [n.text.split() for n in nodes]
        self.bm25 = BM25Okapi(self.corpus)
        self.k_rrf = k_rrf
        self.top_k = top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle):
        query_str = query_bundle.query_str

        dense_results = self.vector_retriever.retrieve(query_str)
        dense_ranks = {r.node.node_id: rank for rank, r in enumerate(dense_results)}

        bm25_scores = self.bm25.get_scores(query_str.split())
        bm25_order = np.argsort(bm25_scores)[::-1][: self.top_k * 4]
        bm25_ranks = {self.nodes[i].node_id: rank for rank, i in enumerate(bm25_order)}

        all_ids = set(dense_ranks) | set(bm25_ranks)
        fused_scores = {}
        for node_id in all_ids:
            score = 0.0
            if node_id in dense_ranks:
                score += 1.0 / (self.k_rrf + dense_ranks[node_id])
            if node_id in bm25_ranks:
                score += 1.0 / (self.k_rrf + bm25_ranks[node_id])
            fused_scores[node_id] = score

        node_lookup = {n.node_id: n for n in self.nodes}
        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[: self.top_k]
        return [NodeWithScore(node=node_lookup[node_id], score=score) for node_id, score in ranked]

vector_retriever = index.as_retriever(similarity_top_k=20)
hybrid = HybridRetriever(vector_retriever, leaf_nodes, top_k=5)
results = hybrid.retrieve("error code E-4471 billing issue")
for r in results:
    print(f"{r.score:.4f} — {r.node.text[:100]}")
```

Haystack ships hybrid retrieval more directly via a joiner component:

```python
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever, InMemoryEmbeddingRetriever
from haystack.components.joiners import DocumentJoiner

hybrid_pipeline = Pipeline()
hybrid_pipeline.add_component("text_embedder", OpenAITextEmbedder(model="text-embedding-3-small"))
hybrid_pipeline.add_component("bm25_retriever", InMemoryBM25Retriever(document_store=document_store, top_k=20))
hybrid_pipeline.add_component("embedding_retriever", InMemoryEmbeddingRetriever(document_store=document_store, top_k=20))
hybrid_pipeline.add_component("joiner", DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=5))
hybrid_pipeline.connect("text_embedder.embedding", "embedding_retriever.query_embedding")
hybrid_pipeline.connect("bm25_retriever.documents", "joiner.documents")
hybrid_pipeline.connect("embedding_retriever.documents", "joiner.documents")

result = hybrid_pipeline.run({
    "text_embedder": {"text": "error code E-4471 billing issue"},
    "bm25_retriever": {"query": "error code E-4471 billing issue"},
})
for doc in result["joiner"]["documents"]:
    print(f"{doc.score:.4f} — {doc.content[:100]}")
```

### 3.6 Adding a cross-encoder reranker

```python
# pip install sentence-transformers
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, candidates: list[str], top_n: int = 5):
    pairs = [(query, c) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]

candidates = [r.node.text for r in results]  # from the hybrid retriever above
query = "error code E-4471 billing issue"
for text, score in rerank(query, candidates):
    print(f"{score:.3f} — {text[:100]}")
```

```python
# LlamaIndex has a built-in postprocessor wrapping sentence-transformers cross-encoders
from llama_index.core.postprocessor import SentenceTransformerRerank

rerank_postprocessor = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=5
)
query_engine = index.as_query_engine(
    similarity_top_k=20,  # retrieve broadly...
    node_postprocessors=[rerank_postprocessor],  # ...then rerank down to 5
)
response = query_engine.query("What's the enterprise warranty policy?")
print(response.response)
```

```python
# Haystack has an equivalent TransformersSimilarityRanker component
from haystack.components.rankers import TransformersSimilarityRanker

ranker = TransformersSimilarityRanker(model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_k=5)
ranker.warm_up()
result = ranker.run(query="error code E-4471 billing issue", documents=result["joiner"]["documents"])
for doc in result["documents"]:
    print(f"{doc.score:.3f} — {doc.content[:100]}")
```

### 3.7 Metadata-filtered RAG

```python
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator

docs = [
    Document(text="Legal: contract termination requires 60 days notice.",
             metadata={"department": "legal", "year": 2025}),
    Document(text="Engineering: deploy freezes occur during the last week of December.",
             metadata={"department": "engineering", "year": 2025}),
    Document(text="Legal: NDAs expire after 3 years unless renewed.",
             metadata={"department": "legal", "year": 2023}),
]
index = VectorStoreIndex.from_documents(docs)

filters = MetadataFilters(filters=[
    MetadataFilter(key="department", value="legal", operator=FilterOperator.EQ),
    MetadataFilter(key="year", value=2024, operator=FilterOperator.GTE),
])
query_engine = index.as_query_engine(filters=filters, similarity_top_k=5)
response = query_engine.query("What's the notice period for terminating a contract?")
print(response.response)  # only considers the 2025 legal document, not the 2023 one
```

### 3.8 Incremental indexing — upsert and delete

```python
from llama_index.core import Document

# Upsert: re-indexing a document with the same doc_id replaces the old version's nodes
updated_doc = Document(
    text="Updated policy: enterprise warranty is now 5 years, up from 3.",
    doc_id="warranty-policy-v2",
    metadata={"version": 2, "updated_at": "2026-11-28"},
)
index.update_ref_doc(updated_doc)  # removes old nodes for this doc_id, inserts new ones

# Delete a document entirely (e.g., it was retracted)
index.delete_ref_doc("outdated-policy-v1", delete_from_docstore=True)

index.storage_context.persist(persist_dir="./storage")  # persist the change
```

```python
# Haystack — delete by filter, then re-write updated documents
document_store.delete_documents(document_ids=[doc.id for doc in stale_docs])
indexing.run({"converter": {"sources": ["warranty_policy_v2.pdf"]}})
```

### 3.9 Query rewriting, multi-query retrieval, and HyDE

```python
# Multi-query retrieval: generate several reformulations of the user's question,
# retrieve for each, and merge/deduplicate results — improves recall for ambiguous phrasing.
from llama_index.core.retrievers import QueryFusionRetriever

base_retriever = index.as_retriever(similarity_top_k=10)
fusion_retriever = QueryFusionRetriever(
    [base_retriever],
    similarity_top_k=5,
    num_queries=4,  # generates 3 reformulations + the original
    mode="reciprocal_rerank",
    use_async=False,
)
nodes = fusion_retriever.retrieve("warranty coverage")
for n in nodes:
    print(f"{n.score:.3f} — {n.text[:100]}")
```

```python
# HyDE (Hypothetical Document Embeddings): have the LLM write a hypothetical answer first,
# then embed THAT (not the raw question) for retrieval — often more semantically aligned
# with real documents than a short question is.
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine

hyde = HyDEQueryTransform(include_original=True)
hyde_query_engine = TransformQueryEngine(index.as_query_engine(), query_transform=hyde)
response = hyde_query_engine.query("warranty coverage")
print(response.response)
```

### 3.10 Query decomposition for multi-hop questions

```python
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.tools import QueryEngineTool, ToolMetadata

legal_tool = QueryEngineTool(
    query_engine=index.as_query_engine(filters=MetadataFilters(filters=[
        MetadataFilter(key="department", value="legal", operator=FilterOperator.EQ)])),
    metadata=ToolMetadata(name="legal_docs", description="Legal department policies and contracts"),
)
engineering_tool = QueryEngineTool(
    query_engine=index.as_query_engine(filters=MetadataFilters(filters=[
        MetadataFilter(key="department", value="engineering", operator=FilterOperator.EQ)])),
    metadata=ToolMetadata(name="engineering_docs", description="Engineering processes and deploy schedules"),
)

sub_question_engine = SubQuestionQueryEngine.from_defaults(query_engine_tools=[legal_tool, engineering_tool])
response = sub_question_engine.query(
    "If we need 60 days notice to terminate a contract, and there's a deploy freeze in late December, "
    "what's the last date in 2026 we could send a termination notice to avoid the freeze affecting the transition?"
)
print(response.response)  # decomposes into a legal sub-question and an engineering sub-question, then synthesizes
```

## 4. Performance

Retrieval latency has three components: **query embedding** (one model call, typically 20-100ms for a short query),
**vector search** (ANN search over your index — sub-10ms for small indices with HNSW, growing with index size and
`ef_search`/`nprobe` tuning for larger ones), and **reranking** (a cross-encoder forward pass per candidate — the
dominant cost once you add it, since it's O(candidates) inference calls, not O(1)).

```python
import time

def benchmark_rag_pipeline(query_engine, query: str, n_runs: int = 5):
    times = {"retrieve": [], "total": []}
    for _ in range(n_runs):
        start = time.perf_counter()
        response = query_engine.query(query)
        total = time.perf_counter() - start
        times["total"].append(total)
    import statistics
    print(f"mean: {statistics.mean(times['total']):.3f}s | "
          f"p95: {sorted(times['total'])[int(n_runs*0.95)-1]:.3f}s")

benchmark_rag_pipeline(query_engine, "What's the enterprise warranty policy?")
```

**Chunk size directly affects retrieval quality metrics.** Measure retrieval quality with standard IR metrics —
**recall@K** (did the correct chunk appear anywhere in the top K?) and **MRR** (mean reciprocal rank — how high up
was the first correct chunk?) — against a labeled eval set of (query, expected_chunk_id) pairs:

```python
def evaluate_retrieval(retriever, eval_set: list[dict], k: int = 5) -> dict:
    """eval_set: [{"query": ..., "expected_doc_id": ...}, ...]"""
    hits, reciprocal_ranks = 0, []
    for item in eval_set:
        results = retriever.retrieve(item["query"])[:k]
        retrieved_ids = [r.node.ref_doc_id for r in results]
        if item["expected_doc_id"] in retrieved_ids:
            hits += 1
            rank = retrieved_ids.index(item["expected_doc_id"]) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)
    return {
        "recall_at_k": hits / len(eval_set),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }

eval_set = [
    {"query": "warranty length for enterprise", "expected_doc_id": "warranty-policy-v2"},
    {"query": "NDA expiration", "expected_doc_id": "legal-nda-policy"},
]
print(evaluate_retrieval(index.as_retriever(similarity_top_k=10), eval_set, k=5))
```

**Memory and cost at index-build time** scale with corpus size × embedding dimensionality: 1M documents × 1536-dim
float32 embeddings ≈ 6.1 GB just for the raw vectors (before HNSW graph overhead, which typically adds 20-50%
further). This is why production systems at scale move from in-memory stores (fine up to roughly hundreds of
thousands of chunks) to a dedicated vector database (Pinecone, Weaviate, Qdrant, pgvector) with disk-backed indices,
sharding, and approximate-search tuning. Embedding generation cost is a one-time (plus incremental) cost: embedding
1M chunks of ~200 tokens each at $0.02/M tokens (OpenAI `text-embedding-3-small` pricing order of magnitude) is
roughly $4 — cheap relative to query-time LLM generation costs, so don't be afraid to re-embed when you change
chunking strategy during development.

## 5. Production

### Dockerized RAG service with a persistent vector store

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
VOLUME ["/app/storage"]
ENV LLAMA_INDEX_STORAGE_DIR=/app/storage
EXPOSE 8080
CMD ["uvicorn", "rag_service:app", "--host", "0.0.0.0", "--port", "8080"]
```

```yaml
# docker-compose.yml — RAG service + a real vector DB for production scale
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
    volumes: ["qdrant_data:/qdrant/storage"]
  rag-service:
    build: .
    depends_on: [qdrant]
    environment:
      QDRANT_URL: "http://qdrant:6333"
      OPENAI_API_KEY: "${OPENAI_API_KEY}"
    ports: ["8080:8080"]
volumes:
  qdrant_data:
```

```python
# Using Qdrant as the production vector store instead of an in-memory index
# pip install llama-index-vector-stores-qdrant qdrant-client
import qdrant_client
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import StorageContext, VectorStoreIndex

client = qdrant_client.QdrantClient(url="http://localhost:6333")
vector_store = QdrantVectorStore(client=client, collection_name="docs_prod")
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
```

### Caching repeated queries and embeddings

```python
import hashlib, json, redis
r = redis.Redis(decode_responses=True)

def cached_query(query_engine, query: str, ttl=3600):
    key = "rag_cache:" + hashlib.sha256(query.encode()).hexdigest()
    if cached := r.get(key):
        return json.loads(cached)
    response = query_engine.query(query)
    payload = {"answer": response.response,
               "sources": [n.metadata.get("file_name") for n in response.source_nodes]}
    r.setex(key, ttl, json.dumps(payload))
    return payload
```

### Grounded answers with citations and hallucination guardrails

```python
from llama_index.core import PromptTemplate

GROUNDED_QA_TEMPLATE = PromptTemplate(
    "You must answer ONLY using the context below. If the answer isn't in the context, "
    "respond exactly with: 'I don't have enough information in the provided documents to answer this.'\n"
    "Cite the source file name for every claim in square brackets, e.g. [warranty_policy.pdf].\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}\n"
    "Answer:"
)
query_engine = index.as_query_engine(text_qa_template=GROUNDED_QA_TEMPLATE, similarity_top_k=5)
response = query_engine.query("What's the maximum refund window?")
print(response.response)
```

### Monitoring and debugging poor retrieval

```python
# Log retrieval diagnostics on every query — essential for debugging "why did it answer wrong"
import logging
log = logging.getLogger("rag")

def diagnosed_query(query_engine, query: str):
    response = query_engine.query(query)
    log.info("query=%r | n_sources=%d | top_score=%.3f | sources=%s",
              query, len(response.source_nodes),
              response.source_nodes[0].score if response.source_nodes else 0.0,
              [n.metadata.get("file_name") for n in response.source_nodes])
    if not response.source_nodes or response.source_nodes[0].score < 0.5:
        log.warning("LOW CONFIDENCE retrieval for query=%r — consider reindexing or query rewriting", query)
    return response
```

Troubleshooting steps when retrieval quality is poor in production: (1) pull the actual retrieved chunks for a
failing query and read them — is the right information even in the index? If not, it's an indexing/chunking
problem, not a retrieval algorithm problem. (2) Check chunk boundaries — is the answer split across two chunks,
neither of which alone contains enough context? Move to larger chunks or parent-child retrieval. (3) Check whether
the query uses vocabulary absent from the documents (acronyms, codenames) — add hybrid/BM25 search or a synonym-
expansion step. (4) Check embedding model recall on your own eval set (section 4) before assuming the LLM generation
step is at fault — many "hallucination" bug reports are actually retrieval failures where the LLM correctly used
irrelevant context it was given.

### Incremental re-indexing pipeline (cron/event-driven)

```python
import schedule
import time

def reindex_changed_documents():
    changed_docs = fetch_documents_modified_since(get_last_index_timestamp())
    for doc in changed_docs:
        index.update_ref_doc(doc)
    index.storage_context.persist(persist_dir="./storage")
    set_last_index_timestamp(time.time())
    log.info("reindexed %d changed documents", len(changed_docs))

schedule.every(15).minutes.do(reindex_changed_documents)
while True:
    schedule.run_pending()
    time.sleep(10)
```

## 6. Trade-offs

| Dimension | LlamaIndex | Haystack |
|---|---|---|
| Core abstraction | Index + QueryEngine (opinionated, RAG-first) | Pipeline + Component (general DAG, RAG is one use case) |
| Best fit | Fast RAG prototyping, rich built-in retrievers (auto-merging, sub-question, HyDE) | Production pipelines needing explicit composability, custom component chaining, non-RAG NLP tasks too |
| Hierarchical/parent-child retrieval | First-class (`HierarchicalNodeParser` + `AutoMergingRetriever`) | Possible but more manual composition |
| Hybrid search | Custom retriever composition (shown above) or vector-store-native hybrid | Built-in `DocumentJoiner` with RRF out of the box |
| Learning curve | Lower for "I want RAG now" | Slightly higher, but pays off for complex/custom pipelines |
| Vector store integrations | Very broad (20+ backends) | Broad, slightly fewer niche integrations |
| Evaluation tooling | `llama-index-evaluation` modules | Haystack evaluation components, strong for pipeline-level eval |

**When to choose which:** LlamaIndex is the faster path when you're building a fairly standard RAG system and want
batteries-included retrievers (hierarchical, sub-question, fusion) without writing them yourself. Haystack is the
better fit when your pipeline is unusual — combining RAG with non-generation NLP tasks (classification, NER,
extraction) in the same pipeline, or when you want maximal control over exactly how each component connects, since
its DAG abstraction is more general-purpose than LlamaIndex's RAG-centric design. Many teams use both: LlamaIndex
for rapid retrieval-strategy prototyping, Haystack (or a custom pipeline) for the final production service once the
retrieval design is validated.

## Practical Projects (fully worked)

### Project 1: End-to-end PDF RAG system
See sections 3.1 (LlamaIndex) and 3.2 (Haystack) above — both are complete, runnable pipelines: load a PDF, chunk,
embed, index, persist, and query with source attribution.

### Project 2: Compare chunking strategies
See section 3.3 — a runnable script comparing fixed-size, sentence-aware, and semantic chunking on the same text,
printing the resulting chunks so you can inspect exactly where each strategy draws boundaries. Extend this by running
`evaluate_retrieval` (section 4) with each chunking strategy against the same eval set to get a quantitative recall@5
comparison, not just a qualitative one.

### Project 3: Hybrid retrieval (dense + BM25)
See section 3.5 — a complete custom `HybridRetriever` using reciprocal rank fusion for LlamaIndex, plus the
equivalent built-in `DocumentJoiner` approach in Haystack.

### Project 4: Add a reranker
See section 3.6 — three complete approaches: raw `sentence-transformers` `CrossEncoder`, LlamaIndex's
`SentenceTransformerRerank` postprocessor, and Haystack's `TransformersSimilarityRanker` component.

### Project 5: Metadata-filtered RAG system
See section 3.7 — a complete example filtering by `department` and `year` metadata fields so retrieval only
considers documents matching structured constraints alongside the semantic query.

### Project 6: Incremental document updates (upsert/delete)
See section 3.8 for the core upsert/delete API calls, and section 5's `reindex_changed_documents` for a complete,
schedulable production job that detects changed source documents and incrementally updates the index without a full
rebuild.

## Interview Q&A (with real answers)

**Q: How do you decide what to index and what to leave out?**
Index content that is (a) likely to be *asked about* by real users, (b) *authoritative* — you want the system citing
your official policy doc, not a stale draft or an old email thread with outdated numbers, and (c) at an appropriate
granularity for retrieval — a 200-page PDF with mixed topics should be split and possibly summarized per-section
before indexing, not dumped in whole. Explicitly exclude: duplicate or near-duplicate documents (dedupe by content
hash or embedding similarity before indexing — redundant near-identical chunks waste retrieval slots and can
confuse ranking), boilerplate/navigation chrome scraped from HTML (headers, footers, cookie banners — these pollute
embeddings with repeated, non-informative text), deprecated/superseded documents (use metadata like `status:
archived` to filter them out rather than physically deleting, preserving an audit trail), and anything containing
sensitive data the retrieval system shouldn't surface to users without appropriate access control — RAG retrieval
bypasses your application's normal UI-level permission checks unless you explicitly add metadata-based access
filtering (section 3.7) tied to the querying user's actual permissions.

**Q: How does chunk size affect retrieval quality, concretely?**
Chunk size trades off precision against context-completeness along the retrieval axis, and against information
density along the generation axis. Smaller chunks (50-150 tokens) produce more precise embeddings — the vector
represents a single, focused idea, so cosine similarity against a specific query is a cleaner signal, which
typically improves recall@K for fact-lookup queries. But smaller chunks risk losing surrounding context the LLM
needs to actually answer (a chunk saying "it expires after 3 years" with no antecedent for "it" is useless alone).
Larger chunks (500-1000+ tokens) preserve more context per chunk but dilute the embedding — a chunk covering five
subtopics produces a vector that's an average-ish blend, less sharply similar to any single-topic query, hurting
retrieval precision, and wastes context-window budget when passed to the LLM since much of the chunk may be
irrelevant to the specific question. This is precisely why parent-child/hierarchical chunking (section 3.4) exists:
it decouples the two concerns, searching over small precise chunks while supplying larger context to the LLM only
for chunks that actually matched. In practice, 200-500 token chunks with 10-20% overlap between adjacent chunks is a
reasonable default starting point, then measure and tune against your own eval set — document structure varies
enough that "one correct chunk size" doesn't exist in general.

**Q: What's the difference between semantic search and keyword search, and why would you use both?**
Semantic (dense vector) search embeds both the query and documents into a shared vector space using a neural
embedding model, then finds nearest neighbors by cosine/dot-product similarity — it captures *meaning*, so a query
like "how do I stop my subscription" can match a document saying "cancel your plan" even though they share almost no
words. Keyword (sparse) search — classically BM25 — scores documents by term frequency and inverse document
frequency: it directly rewards exact term overlap and is unbeaten for queries containing specific identifiers
(error codes, SKUs, legal clause numbers, acronyms) that an embedding model may not represent distinctly, especially
for rare terms under-represented in its training data. Neither dominates the other across all query types in a real
production corpus — hybrid search (section 3.5) combines both result rankings, typically via reciprocal rank fusion
or a tunable weighted blend, and empirically outperforms either alone across most real-world enterprise query
distributions, which is why it's the standard default in mature RAG systems rather than an optional add-on.

**Q: Why use a reranker when you already have vector similarity scores?**
The embedding model used for initial retrieval is a bi-encoder: it must produce a fixed-size vector for a document
*without knowing the query in advance* (since you embed documents once at index time, long before any query exists),
and a fixed-size vector for the query independently — then compares them with a cheap similarity function. This is
necessary for speed (you can search millions of pre-computed document vectors in milliseconds) but it's an
information bottleneck: squeezing an entire document's meaning into one vector loses nuance relevant to any
*specific* query. A cross-encoder reranker instead takes the query and a candidate document *together* as joint
input to a transformer, attending between them directly — this produces a much more accurate relevance judgment
because it isn't constrained to pre-computed, query-agnostic representations. The catch is cost: cross-encoder
inference scales with the number of candidates scored, so it's infeasible to run over millions of documents
directly — but applying it to just the top 20-50 candidates a bi-encoder already narrowed down is cheap (tens of
milliseconds) and reliably improves precision, pushing the truly best-matching chunks into the final top-5 sent to
the LLM, rather than leaving that decision entirely to the less-precise initial similarity score.

**Q: How do you debug poor retrieval quality in a RAG system?**
Follow a structured elimination process rather than guessing. First, verify the ground truth is actually *in the
index at all* — retrieve the specific document manually (by ID or exact-text search) and confirm it was chunked and
embedded as expected; many "retrieval bugs" are actually ingestion bugs (a PDF parser silently dropped a table, a
loader skipped a file type, a chunker produced empty or malformed chunks). Second, run the failing query directly
against the retriever (bypassing the LLM entirely) and inspect the actual returned chunks and their scores — is the
correct chunk present but ranked low (a ranking/reranking problem), or absent entirely (a recall problem, likely
chunking or embedding-model mismatch)? Third, build a small labeled eval set of (query, expected_doc_id) pairs
(section 4) so you can measure recall@K and MRR quantitatively rather than eyeballing individual failures — this
turns "it feels worse" into a number you can regression-test. Fourth, check for vocabulary mismatch (the query uses
words absent from the documents) — hybrid search or query rewriting typically fixes this class of failure. Fifth, if
retrieval is confirmed correct but the LLM's *answer* is still wrong, the bug has moved from retrieval to the
generation prompt — check whether the context was actually included in the final prompt (truncation from context-
window overflow is a common silent failure) and whether the prompt clearly separates context from instructions.

**Q: How would you scale a RAG system to millions of documents?**
Move from an in-memory or single-node vector store to a distributed, disk-backed vector database (Pinecone,
Weaviate, Qdrant, Milvus, or pgvector with appropriate indexing) that supports sharding and approximate nearest
neighbor search (HNSW or IVF-based indices) — exact brute-force search doesn't scale past roughly hundreds of
thousands of vectors with acceptable latency. Tune the ANN index's recall/speed trade-off parameters (`ef_search`/
`ef_construction` for HNSW, `nprobe` for IVF) against your own query distribution and latency budget rather than
using defaults. Use metadata filtering (section 3.7) aggressively to narrow the search space before the vector
search runs, when your queries naturally have structured constraints (department, date range, document type) — this
turns a search over millions of vectors into a search over thousands. Partition/shard the index logically (e.g., by
tenant in a multi-tenant system, or by document type) so a single query never needs to search the entire corpus
unnecessarily. Invest in incremental indexing (section 3.8) rather than periodic full reindexing, since reindexing
millions of documents from scratch is expensive and creates long windows of staleness. Finally, add a caching layer
(section 5) for repeated/similar queries, since at scale a meaningful fraction of production query traffic is
exact or near-exact repeats, and serving those from cache avoids both the vector search and the LLM generation cost
entirely.
