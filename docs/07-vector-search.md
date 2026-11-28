# Vector Search — Qdrant and pgvector

## 1. Fundamentals

Vector search exists because modern AI systems represent meaning numerically. An embedding model (e.g. `text-embedding-3-small`, `bge-large-en`, or `all-MiniLM-L6-v2`) takes a piece of text, an image, or audio and projects it into a fixed-length vector of floating point numbers — typically 384, 768, 1024, or 1536 dimensions. Two pieces of content that are semantically similar end up close together in this high-dimensional space, even if they share no words in common ("a dog ran across the yard" and "a canine sprinted through the garden" will be near neighbors). Traditional keyword search (BM25, inverted indexes) cannot capture this — it matches tokens, not meaning. Vector search is the retrieval mechanism that makes semantic search, RAG (retrieval-augmented generation), recommendation systems, deduplication, and anomaly detection possible.

The core operation is **nearest neighbor search**: given a query vector, find the `k` vectors in a (potentially huge) collection that are closest to it under some distance metric. The naive approach — compute distance to every vector, sort, take top-k — is **exact search** (a.k.a. "flat" or "brute force"). It gives perfect recall but scales linearly with the number of vectors; at 10M+ vectors with 1536 dimensions, this becomes too slow for interactive applications (hundreds of milliseconds to seconds per query). This is why **Approximate Nearest Neighbor (ANN)** algorithms exist — they trade a small amount of recall for orders-of-magnitude speedup by building an index that prunes the search space.

Choosing a distance metric matters. **Cosine similarity** measures the angle between two vectors (ignoring magnitude) — it's the default for most text embeddings because models are typically trained so that direction, not length, encodes meaning. **Euclidean (L2) distance** measures straight-line distance and is sensitive to magnitude — useful when vector norms carry information (e.g. some image embeddings). **Dot product** is cosine similarity without normalization — faster to compute, and correct when vectors are pre-normalized to unit length (many embedding APIs already return normalized vectors, making dot product and cosine equivalent but dot product cheaper). Getting the metric wrong doesn't crash anything — it silently degrades the quality of your search in a way that's hard to notice until users complain "the search results don't make sense."

In production, a vector database is more than an ANN index. You need: **persistence** (don't lose vectors on restart), **payload/metadata storage** (attach source document, timestamp, permissions, tags to each vector so you can filter), **CRUD operations** (update/delete individual vectors as source data changes), **filtering combined with search** (e.g. "find similar documents, but only ones the user has access to, from the last 30 days"), **horizontal scaling** (sharding/replication when a single node can't hold or serve the dataset), and **hybrid search** (combining dense vector similarity with sparse/keyword signals like BM25 for better precision on exact terms, names, and IDs that embeddings blur together).

Qdrant and pgvector represent two different philosophies for solving this. Qdrant is a **purpose-built vector database** written in Rust, optimized from the ground up for ANN search, payload filtering, quantization, and distributed vector workloads. pgvector is a **Postgres extension** that adds a `vector` data type and ANN indexes (HNSW, IVFFlat) to an existing relational database, letting you keep vectors next to your relational data and use SQL, joins, transactions, and existing Postgres tooling. Neither is universally "better" — the right choice depends on your existing stack, scale, and operational constraints, which this guide covers in depth.

## 2. Architecture

### Conceptual data model

```
Collection (Qdrant) / Table (pgvector)
 └── Point / Row
      ├── id            (uint64 / uuid / serial)
      ├── vector[]       (dense embedding, e.g. 1536 floats)
      ├── sparse_vector   (optional, for hybrid search — term_id: weight pairs)
      └── payload / columns (metadata: source, tags, timestamp, ACL, text)
```

### HNSW (Hierarchical Navigable Small World) — how it actually works

HNSW builds a multi-layer graph. The top layer has very few nodes with long-range links (like an "express lane"); each layer below has progressively more nodes and shorter links, with the bottom layer containing every vector.

```
Layer 2:        A ------------------- F
                 |                     |
Layer 1:        A ---- C ---- D ----- F
                 |      |      |       |
Layer 0:  A - B - C - D - E -  F - G - H   (all points, densely connected)
```

Search starts at the top layer's entry point, greedily walks toward the query using long edges to cover large distances quickly, drops a layer once no closer neighbor is found, and repeats until it reaches layer 0, where it performs a bounded best-first search (controlled by the `ef` parameter) to refine the final candidate list. This gives **logarithmic-ish search complexity** instead of linear, at the cost of extra memory for the graph structure and non-trivial index build time.

Key HNSW parameters you will tune in both Qdrant and pgvector:

| Parameter | Meaning | Effect |
|---|---|---|
| `m` (max connections per node) | Graph degree | Higher `m` → better recall, more memory, slower build |
| `ef_construct` | Candidate list size during index build | Higher → better graph quality, slower build |
| `ef_search` (Qdrant: `hnsw_ef`, pgvector: `hnsw.ef_search`) | Candidate list size during query | Higher → better recall, slower query |

### IVF (Inverted File Index)

IVF clusters the vector space into `nlist` Voronoi cells (via k-means at index build time). At query time, it only searches the `nprobe` cells nearest to the query vector instead of the whole dataset.

```
Full space divided into clusters:
  [Cluster 1: centroid c1] -- contains vectors {v3, v7, v12, ...}
  [Cluster 2: centroid c2] -- contains vectors {v1, v9, ...}
  [Cluster 3: centroid c3] -- contains vectors {v2, v5, v8, ...}
  ...
Query vector q:
  1. Find nearest `nprobe` centroids to q (e.g. nprobe=8 out of nlist=1000)
  2. Exhaustively search only vectors in those 8 clusters
```

IVF has cheaper memory overhead than HNSW (no graph) and faster index builds, but generally lower recall at the same speed, and requires periodic re-clustering as data distribution shifts. pgvector supports `ivfflat`; Qdrant primarily uses HNSW (plus a "flat"/exact mode and quantization layered on top).

### Qdrant architecture

```
┌─────────────────────────────────────────────┐
│                 Qdrant Node                  │
│  ┌───────────┐   ┌───────────┐               │
│  │ Collection │   │ Collection │   ...        │
│  │  "docs"    │   │  "images"  │               │
│  └─────┬─────┘   └───────────┘               │
│        │  shards (1..N)                      │
│   ┌────┴────┬────────┐                        │
│   │ Shard 0 │ Shard 1│ ... (distributed       │
│   └─────────┴────────┘      across nodes)     │
│   each shard: HNSW index + payload storage    │
│               + WAL for durability            │
└─────────────────────────────────────────────┘
        gRPC (6334) / REST (6333)
```

Each collection is split into shards; each shard can be replicated for availability. Qdrant stores the HNSW graph, raw vectors (optionally memory-mapped to disk for large datasets), and a payload index (useful for pre-filtering) per shard. Qdrant uses Raft consensus for distributed cluster metadata.

### pgvector architecture

pgvector is a Postgres extension — vectors live in a regular Postgres table as a column of type `vector(n)`. The HNSW/IVFFlat index is a Postgres index type (like `btree` or `gin`), managed by Postgres's own storage engine, WAL, and query planner. This means you inherit Postgres's transactional guarantees, replication (streaming replication, logical replication), connection pooling (via `pgbouncer`), and backup tooling — but ANN performance is bounded by what a general-purpose RDBMS index implementation can do, and large HNSW indexes consume significant `shared_buffers`/RAM just like any other Postgres index.

## 3. Implementation — Worked Examples

### 3.1 Running Qdrant locally

```bash
docker run -d --name qdrant \
  -p 6333:6333 -p 6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant:v1.11.0
```

Check it's alive:

```bash
curl http://localhost:6333/readyz
# -> {"status":"ok"} (or similar 200 response)
```

### 3.2 Qdrant client setup and collection creation

```python
# requirements: qdrant-client>=1.11.0, numpy
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition,
    MatchValue, Range, SparseVectorParams, SparseVector, NamedVector,
    ScalarQuantization, ScalarQuantizationConfig, ScalarType,
    HnswConfigDiff, OptimizersConfigDiff,
)

client = QdrantClient(url="http://localhost:6333")  # or QdrantClient(":memory:") for tests

COLLECTION = "documents"

client.recreate_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(
        size=1536,                 # must match your embedding model's output dim
        distance=Distance.COSINE,  # COSINE | EUCLID | DOT
        hnsw_config=HnswConfigDiff(m=16, ef_construct=128),
    ),
    # Enable sparse vectors alongside dense for hybrid search
    sparse_vectors_config={
        "bm25_sparse": SparseVectorParams()
    },
    optimizers_config=OptimizersConfigDiff(default_segment_number=2),
)
print(client.get_collection(COLLECTION))
```

### 3.3 Storing embeddings with payload/metadata

```python
import numpy as np
from datetime import datetime, timezone

def fake_embed(text: str, dim: int = 1536) -> list[float]:
    # Replace with a real embedding model call, e.g.:
    # from openai import OpenAI
    # client = OpenAI()
    # resp = client.embeddings.create(model="text-embedding-3-small", input=text)
    # return resp.data[0].embedding
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    v = rng.normal(size=dim)
    return (v / np.linalg.norm(v)).tolist()

documents = [
    {"id": 1, "text": "Qdrant is a vector database written in Rust.",
     "source": "qdrant_docs", "tags": ["database", "rust"], "created_at": "2026-01-10"},
    {"id": 2, "text": "pgvector adds vector similarity search to PostgreSQL.",
     "source": "pg_docs", "tags": ["database", "postgres"], "created_at": "2026-02-02"},
    {"id": 3, "text": "HNSW builds a multi-layer graph for approximate nearest neighbor search.",
     "source": "ann_paper", "tags": ["algorithm", "hnsw"], "created_at": "2025-11-20"},
]

points = [
    PointStruct(
        id=doc["id"],
        vector=fake_embed(doc["text"]),
        payload={
            "text": doc["text"],
            "source": doc["source"],
            "tags": doc["tags"],
            "created_at": doc["created_at"],
        },
    )
    for doc in documents
]

client.upsert(collection_name=COLLECTION, points=points, wait=True)
print(f"Upserted {len(points)} points")
```

### 3.4 Payload indexing (critical for filter performance)

Without a payload index, every filtered query must scan payload values linearly. With one, Qdrant can pre-filter candidates before/while traversing the HNSW graph.

```python
from qdrant_client.models import PayloadSchemaType

client.create_payload_index(
    collection_name=COLLECTION,
    field_name="source",
    field_schema=PayloadSchemaType.KEYWORD,
)
client.create_payload_index(
    collection_name=COLLECTION,
    field_name="created_at",
    field_schema=PayloadSchemaType.DATETIME,
)
```

### 3.5 Semantic search with metadata filtering

```python
query_vec = fake_embed("What database stores vectors efficiently?")

results = client.query_points(
    collection_name=COLLECTION,
    query=query_vec,
    query_filter=Filter(
        must=[
            FieldCondition(key="tags", match=MatchValue(value="database")),
        ]
    ),
    limit=5,
    with_payload=True,
    search_params={"hnsw_ef": 128, "exact": False},  # exact=True forces brute force
)

for point in results.points:
    print(point.score, point.payload["text"])
```

### 3.6 Hybrid search (dense + sparse) with Qdrant

```python
# Sparse vector example: a simple BM25-like term-weight representation.
# In production use fastembed's SparseTextEmbedding or a BM25 encoder.
def fake_sparse(text: str) -> SparseVector:
    terms = text.lower().split()
    indices, values = [], []
    for t in set(terms):
        indices.append(abs(hash(t)) % 30000)
        values.append(terms.count(t) / len(terms))
    return SparseVector(indices=indices, values=values)

client.upsert(
    collection_name=COLLECTION,
    points=[
        PointStruct(
            id=4,
            vector={"": fake_embed("Vector databases support ANN search.")},
            payload={"text": "Vector databases support ANN search."},
        )
    ],
)

from qdrant_client.models import Prefetch, FusionQuery, Fusion

hybrid_results = client.query_points(
    collection_name=COLLECTION,
    prefetch=[
        Prefetch(query=fake_embed("ann search database"), using="", limit=20),
        Prefetch(query=fake_sparse("ann search database"), using="bm25_sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),  # Reciprocal Rank Fusion merges both rankings
    limit=5,
)
```

### 3.7 Reranking integration (cross-encoder after ANN retrieval)

```python
# pip install sentence-transformers
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

query = "What database stores vectors efficiently?"
candidates = client.query_points(collection_name=COLLECTION, query=fake_embed(query), limit=20)

pairs = [(query, p.payload["text"]) for p in candidates.points]
scores = reranker.predict(pairs)

reranked = sorted(zip(candidates.points, scores), key=lambda x: x[1], reverse=True)[:5]
for point, score in reranked:
    print(f"{score:.3f}  {point.payload['text']}")
```

This two-stage pattern (fast ANN recall of ~20-100 candidates, then precise cross-encoder rerank down to top 5) is standard in production RAG — ANN alone optimizes for recall/speed, cross-encoders optimize for precision but are too slow to run against the full collection.

### 3.8 Scalar and product quantization (memory/speed trade-off)

```python
from qdrant_client.models import ProductQuantization, ProductQuantizationConfig, CompressionRatio

client.update_collection(
    collection_name=COLLECTION,
    quantization_config=ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,   # float32 -> int8, ~4x memory reduction
            quantile=0.99,
            always_ram=True,        # keep quantized vectors in RAM even if raw vectors are on disk
        )
    ),
)

# For more aggressive compression (8x-64x), use product quantization instead:
# quantization_config=ProductQuantization(
#     product=ProductQuantizationConfig(compression=CompressionRatio.X16, always_ram=True)
# )
```

Scalar quantization (INT8) typically keeps 95-99% of original recall with ~4x memory savings and faster distance computation (integer ops vs float ops). Product quantization compresses further (8x-64x) but at a steeper recall cost — tune `quantile`/`compression` and measure recall on your own data (see §4).

### 3.9 Distributed Qdrant (sharding + replication)

```python
client.recreate_collection(
    collection_name="docs_distributed",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    shard_number=6,          # split across up to 6 nodes
    replication_factor=2,    # each shard has 2 copies for HA
    write_consistency_factor=1,
)
```

```yaml
# docker-compose.yml for a 3-node Qdrant cluster
version: "3.8"
services:
  qdrant-node1:
    image: qdrant/qdrant:v1.11.0
    command: ["./qdrant", "--uri", "http://qdrant-node1:6335"]
    environment:
      QDRANT__CLUSTER__ENABLED: "true"
    ports: ["6333:6333", "6334:6334", "6335:6335"]
    volumes: ["./storage1:/qdrant/storage"]
  qdrant-node2:
    image: qdrant/qdrant:v1.11.0
    command: ["./qdrant", "--bootstrap", "http://qdrant-node1:6335", "--uri", "http://qdrant-node2:6335"]
    environment:
      QDRANT__CLUSTER__ENABLED: "true"
    volumes: ["./storage2:/qdrant/storage"]
  qdrant-node3:
    image: qdrant/qdrant:v1.11.0
    command: ["./qdrant", "--bootstrap", "http://qdrant-node1:6335", "--uri", "http://qdrant-node3:6335"]
    environment:
      QDRANT__CLUSTER__ENABLED: "true"
    volumes: ["./storage3:/qdrant/storage"]
```

### 3.10 pgvector: setup, schema, and indexes

```bash
docker run -d --name pg-vector \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

```sql
-- Enable the extension (once per database)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id          BIGSERIAL PRIMARY KEY,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL,
    tags        TEXT[] NOT NULL DEFAULT '{}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    embedding   VECTOR(1536) NOT NULL
);

-- HNSW index (Postgres 16+, pgvector 0.5+). Build parameters tune recall/build-time trade-off.
CREATE INDEX documents_embedding_hnsw_idx
    ON documents
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- Alternative: IVFFlat (cheaper to build, needs ANALYZE after bulk load, needs `lists` tuned to row count)
-- CREATE INDEX documents_embedding_ivf_idx
--     ON documents
--     USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 100);

-- B-tree index to make metadata filters fast too
CREATE INDEX documents_source_idx ON documents (source);
CREATE INDEX documents_created_at_idx ON documents (created_at);
CREATE INDEX documents_tags_gin_idx ON documents USING gin (tags);
```

### 3.11 pgvector inserts and queries with psycopg2

```python
# requirements: psycopg2-binary, pgvector, numpy
import psycopg2
from pgvector.psycopg2 import register_vector
import numpy as np

conn = psycopg2.connect(
    host="localhost", port=5432, dbname="postgres", user="postgres", password="postgres"
)
register_vector(conn)  # teaches psycopg2 to adapt numpy arrays <-> vector type
cur = conn.cursor()

def fake_embed(text: str, dim: int = 1536) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v)

rows = [
    ("Qdrant is a vector database written in Rust.", "qdrant_docs", ["database", "rust"]),
    ("pgvector adds vector similarity search to PostgreSQL.", "pg_docs", ["database", "postgres"]),
    ("HNSW builds a multi-layer graph for approximate nearest neighbor search.", "ann_paper", ["algorithm", "hnsw"]),
]

for text, source, tags in rows:
    cur.execute(
        """
        INSERT INTO documents (text, source, tags, embedding)
        VALUES (%s, %s, %s, %s)
        """,
        (text, source, tags, fake_embed(text)),
    )
conn.commit()

# Cosine distance search with metadata filter and transaction-safe read
query_vec = fake_embed("What database stores vectors efficiently?")
cur.execute(
    """
    SELECT id, text, source, 1 - (embedding <=> %s) AS cosine_similarity
    FROM documents
    WHERE 'database' = ANY(tags)
      AND created_at > now() - interval '365 days'
    ORDER BY embedding <=> %s      -- <=> is cosine distance operator (needs vector_cosine_ops index)
    LIMIT 5;
    """,
    (query_vec, query_vec),
)
for row in cur.fetchall():
    print(row)

cur.close()
conn.close()
```

Operators pgvector provides: `<->` (L2 distance), `<=>` (cosine distance), `<#>` (negative inner product — use `-(embedding <#> query)` for dot-product similarity). Always build the index using the matching `vector_*_ops` operator class for the operator you query with — using `<=>` against an index built with `vector_l2_ops` falls back to a sequential scan silently.

### 3.12 pgvector with asyncpg (async web services)

```python
import asyncpg
import numpy as np

async def search(pool: asyncpg.Pool, query_vec: np.ndarray, k: int = 5):
    async with pool.acquire() as conn:
        await conn.execute("SET hnsw.ef_search = 100;")  # per-session recall/speed tuning
        rows = await conn.fetch(
            """
            SELECT id, text, 1 - (embedding <=> $1::vector) AS score
            FROM documents
            ORDER BY embedding <=> $1::vector
            LIMIT $2
            """,
            list(query_vec), k,
        )
        return [dict(r) for r in rows]

# pool = await asyncpg.create_pool(dsn="postgresql://postgres:postgres@localhost/postgres")
# results = await search(pool, fake_embed("vector search"))
```

### 3.13 Transactional consistency with pgvector

Because pgvector lives inside Postgres, you get ACID transactions for free — e.g. atomically updating a document's text, re-embedding it, and updating relational foreign keys in one transaction:

```sql
BEGIN;

UPDATE documents
SET text = 'Updated: pgvector supports HNSW and IVFFlat indexes.',
    embedding = '[0.012, -0.045, ...]'::vector,  -- re-embedded vector
    created_at = now()
WHERE id = 2;

UPDATE document_audit_log (document_id, action, changed_at)
VALUES (2, 'embedding_refresh', now());

COMMIT;
```

Qdrant has no equivalent cross-collection transaction — updates are per-collection and eventually-consistent across replicas (tunable via `write_consistency_factor`), which is a meaningful trade-off if your vectors must stay transactionally synced with relational state.

## 4. Performance

### What drives performance

| Factor | Effect |
|---|---|
| Vector dimension | Higher dims → more memory per vector, slower distance computation, slower index build. 1536-dim vectors use ~3x the memory/compute of 512-dim ones for the same count. |
| Dataset size | HNSW build time grows roughly `O(n log n)`; IVFFlat clustering is `O(n * nlist * iterations)`. |
| `m` / `ef_construct` (HNSW) | Higher → better recall, slower build, more RAM (graph edges). |
| `ef_search` / `hnsw.ef_search` | Higher → better recall, slower query. This is the main per-query knob. |
| Filter selectivity | A filter that excludes 99% of points can force the ANN index to over-fetch and re-filter, sometimes degenerating toward near-exact search. Pre-built payload/column indexes mitigate this. |
| Quantization | INT8 scalar quantization: ~4x memory reduction, 95-99% recall retention, faster SIMD distance ops. Product quantization: 8x-64x reduction, bigger recall drop (test empirically). |
| Replication/sharding | Improves throughput and availability, doesn't improve single-query latency unless scatter-gather parallelism exceeds coordination overhead. |

Rough reference numbers from community benchmarks (ANN-benchmarks style, single node, 768-1536 dims, will vary by hardware): a well-tuned HNSW index on 1M vectors typically achieves single-query latency in the 1-5ms range at ef_search≈64-128 with recall@10 above 0.95; exact/flat search on the same 1M vectors commonly costs 50-200ms+ depending on dimension and hardware (no index, pure linear scan). At 100M+ vectors, exact search becomes impractical for interactive use (seconds per query), which is precisely the regime ANN indexes are built for. Treat these as starting points to validate on your own data, not guarantees.

### Benchmarking recall and latency yourself

```python
import time
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

client = QdrantClient(":memory:")
DIM, N = 768, 20_000

client.recreate_collection("bench", vectors_config=VectorParams(size=DIM, distance=Distance.COSINE))

rng = np.random.default_rng(42)
vectors = rng.normal(size=(N, DIM)).astype(np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

client.upsert("bench", points=[
    PointStruct(id=i, vector=vectors[i].tolist()) for i in range(N)
])

queries = rng.normal(size=(50, DIM)).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

def ground_truth(q, k=10):
    sims = vectors @ q
    return set(np.argsort(-sims)[:k].tolist())

def ann_result(q, k=10, ef=64):
    res = client.query_points("bench", query=q.tolist(), limit=k,
                               search_params={"hnsw_ef": ef})
    return set(p.id for p in res.points)

for ef in [16, 64, 128, 256]:
    recalls, latencies = [], []
    for q in queries:
        t0 = time.perf_counter()
        approx = ann_result(q, ef=ef)
        latencies.append((time.perf_counter() - t0) * 1000)
        truth = ground_truth(q)
        recalls.append(len(approx & truth) / len(truth))
    print(f"ef={ef:4d}  recall@10={np.mean(recalls):.3f}  "
          f"p50={np.percentile(latencies,50):.2f}ms  p95={np.percentile(latencies,95):.2f}ms")
```

This script computes **ground-truth exact top-k via brute-force numpy matrix multiply** and compares it against Qdrant's ANN results at different `ef_search` values, giving you a real recall-vs-latency curve for your own data/dimension/hardware instead of trusting generic benchmark numbers.

### Measuring pgvector index build time and query latency

```sql
-- Time index build
\timing on
CREATE INDEX CONCURRENTLY documents_embedding_hnsw_idx
    ON documents USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);
-- CONCURRENTLY avoids locking the table for writes during build (slower, but non-blocking)

-- Inspect query plan to confirm the index is actually used (not a sequential scan)
EXPLAIN ANALYZE
SELECT id FROM documents ORDER BY embedding <=> '[0.1, 0.2, ...]'::vector LIMIT 10;
-- Look for "Index Scan using documents_embedding_hnsw_idx" not "Seq Scan"
```

## 5. Production

### Docker Compose: Qdrant + app

```yaml
version: "3.8"
services:
  qdrant:
    image: qdrant/qdrant:v1.11.0
    restart: unless-stopped
    ports: ["6333:6333"]
    volumes: ["qdrant_data:/qdrant/storage"]
    environment:
      QDRANT__SERVICE__API_KEY: ${QDRANT_API_KEY}
      QDRANT__LOG_LEVEL: INFO
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/readyz"]
      interval: 10s
      timeout: 5s
      retries: 5
  app:
    build: .
    depends_on:
      qdrant:
        condition: service_healthy
    environment:
      QDRANT_URL: http://qdrant:6333
      QDRANT_API_KEY: ${QDRANT_API_KEY}
volumes:
  qdrant_data:
```

### Security

- Always set `QDRANT__SERVICE__API_KEY` (or TLS client certs) in production — an unauthenticated Qdrant instance is a full read/write data exposure.
- Put Qdrant/Postgres behind a private network/VPC; never expose port 6333/5432 directly to the internet.
- For pgvector, use row-level security (RLS) if different tenants share a table, and scope the application's Postgres role to only the schemas it needs (`GRANT SELECT, INSERT ON documents TO app_role;`).
- Encrypt backups and snapshots at rest; both Qdrant snapshots and `pg_dump` outputs contain raw vector data which can sometimes be partially inverted to recover sensitive source text.

### Monitoring and alerting

```python
# Qdrant exposes Prometheus metrics at /metrics
# Example Prometheus scrape config:
"""
scrape_configs:
  - job_name: qdrant
    static_configs:
      - targets: ["qdrant:6333"]
    metrics_path: /metrics
"""

# Key Qdrant metrics to alert on:
# - qdrant_collection_vector_count       (unexpected drops indicate data loss)
# - qdrant_rest_responses_duration_seconds (p95 latency)
# - qdrant_cluster_peers                 (expected node count in cluster mode)
```

```sql
-- Postgres: track index bloat and HNSW/IVFFlat index size over time
SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS index_size
FROM pg_stat_user_indexes
WHERE relname = 'documents';

-- Alert if sequential scans spike (index not being used, e.g. after a bad migration)
SELECT relname, seq_scan, idx_scan
FROM pg_stat_user_tables
WHERE relname = 'documents';
```

### Troubleshooting checklist

1. **Search returns irrelevant results** → verify the distance metric matches how the embedding model was trained/normalized (cosine vs dot vs L2 mismatch is the #1 cause).
2. **Query latency suddenly increased** → check `ef_search`/`hnsw.ef_search`, check if a new restrictive filter is forcing index over-fetch, check for missing payload/column index on filtered fields, check disk I/O if vectors are memory-mapped rather than RAM-resident.
3. **Postgres sequential scan instead of index scan** → run `EXPLAIN ANALYZE`; often caused by operator class mismatch (`<=>` needs `vector_cosine_ops`) or Postgres planner deciding the index isn't selective enough on small tables (test with realistic data volume).
4. **Qdrant collection growing unexpectedly large on disk** → check for duplicate upserts under different IDs, check if quantization is disabled, check segment/optimizer config (`default_segment_number`, `indexing_threshold`).
5. **Recall dropped after enabling quantization** → lower compression ratio, increase `oversampling`, or disable `always_ram=False` fallback to re-scoring against raw vectors.

## 6. Trade-offs

| Dimension | Qdrant | pgvector |
|---|---|---|
| Best for | Pure vector workloads, large-scale ANN, hybrid dense+sparse search | Apps already on Postgres wanting vectors + relational data + transactions |
| Max practical scale | Billions of vectors with sharding/replication | Tens of millions of rows per node realistically; scales with Postgres HW |
| Filtering | Native payload index, filter-aware HNSW traversal | Standard Postgres indexes + planner, very mature but less filter-aware ANN tuning |
| Transactions | No cross-collection ACID transactions | Full ACID, joins, foreign keys |
| Hybrid search | Built-in sparse+dense fusion (RRF) | Requires combining with `tsvector`/`ts_rank` manually |
| Operational overhead | New system to run/monitor/back up | Reuses existing Postgres ops knowledge/tooling |
| Quantization | Built-in scalar/product/binary quantization | Limited — mostly relies on `halfvec` (pgvector 0.7+) for 2x reduction |
| Ecosystem fit | Standalone microservice architecture | Monolith / data-colocated architecture |

## Practical Projects (fully worked)

### Project 1 — Store embeddings in Qdrant (real code)
See §3.2–§3.3 above: collection creation with `VectorParams`, payload index creation, and `upsert()` with real payload metadata. Run it against a local Qdrant container and verify with:
```python
print(client.count(collection_name=COLLECTION, exact=True))
```

### Project 2 — Build semantic search end to end
```python
import openai  # pip install openai
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

oai = openai.OpenAI()
client = QdrantClient(":memory:")
COLLECTION = "kb"
client.recreate_collection(COLLECTION, vectors_config=VectorParams(size=1536, distance=Distance.COSINE))

def embed(text: str) -> list[float]:
    return oai.embeddings.create(model="text-embedding-3-small", input=text).data[0].embedding

corpus = [
    "Our refund policy allows returns within 30 days of purchase.",
    "Shipping takes 3-5 business days within the continental US.",
    "You can reset your password from the account settings page.",
]
client.upsert(COLLECTION, points=[
    PointStruct(id=i, vector=embed(t), payload={"text": t}) for i, t in enumerate(corpus)
])

def semantic_search(query: str, k: int = 2):
    hits = client.query_points(COLLECTION, query=embed(query), limit=k)
    return [(h.score, h.payload["text"]) for h in hits.points]

print(semantic_search("How long until my order arrives?"))
```

### Project 3 — Compare HNSW vs exact search (benchmark with timing)
Use the `ann_result` vs `ground_truth` script from §4; additionally time Qdrant's `exact=True` mode directly:
```python
import time
t0 = time.perf_counter()
exact = client.query_points("bench", query=queries[0].tolist(), limit=10, search_params={"exact": True})
exact_ms = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
approx = client.query_points("bench", query=queries[0].tolist(), limit=10, search_params={"hnsw_ef": 64})
approx_ms = (time.perf_counter() - t0) * 1000

print(f"exact: {exact_ms:.2f}ms   approx(ef=64): {approx_ms:.2f}ms  speedup={exact_ms/approx_ms:.1f}x")
```

### Project 4 — Implement metadata filtering
Combine §3.4's payload index with a complex filter (`must`, `should`, `must_not`, ranges):
```python
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Range, DatetimeRange

results = client.query_points(
    collection_name=COLLECTION,
    query=fake_embed("database comparison"),
    query_filter=Filter(
        must=[FieldCondition(key="source", match=MatchAny(any=["qdrant_docs", "pg_docs"]))],
        must_not=[FieldCondition(key="tags", match=MatchValue(value="deprecated"))],
    ),
    limit=5,
)
```

### Project 5 — Compare Qdrant vs pgvector (code for both + comparison)
Run identical queries against both and compare latency for the same 20K-vector dataset:
```python
import time

def bench_qdrant(query_vec, k=10):
    t0 = time.perf_counter()
    client.query_points("bench", query=query_vec.tolist(), limit=k)
    return (time.perf_counter() - t0) * 1000

def bench_pgvector(cur, query_vec, k=10):
    t0 = time.perf_counter()
    cur.execute("SELECT id FROM documents ORDER BY embedding <=> %s LIMIT %s", (list(query_vec), k))
    cur.fetchall()
    return (time.perf_counter() - t0) * 1000

# qdrant_latencies = [bench_qdrant(q) for q in queries]
# pg_latencies = [bench_pgvector(cur, q) for q in queries]
# print("qdrant p50:", np.percentile(qdrant_latencies, 50))
# print("pgvector p50:", np.percentile(pg_latencies, 50))
```
Typical finding on small-to-mid datasets (hundreds of thousands of rows): both systems are competitive when properly indexed; Qdrant tends to pull ahead at very large scale and under heavy filtering due to purpose-built filter-aware ANN traversal, while pgvector wins on operational simplicity and transactional guarantees when vectors need to stay consistent with relational data.

### Project 6 — Benchmark retrieval at different dataset sizes
```python
import time
sizes = [1_000, 10_000, 100_000]
for n in sizes:
    # reset collection, insert n vectors (reuse insertion code from §4's benchmark script)
    # ... insert n vectors ...
    latencies = []  # collect per-query latency over 50 queries
    # ... run queries, record latencies ...
    # Expected qualitative trend (will vary with hardware/dims):
    # n=1K     -> sub-millisecond to low single-digit ms
    # n=10K    -> still low single-digit ms with HNSW
    # n=100K   -> a few ms with HNSW, tens-hundreds of ms if forced to exact search
    print(f"n={n}: (fill in measured p50/p95 from your run)")
```

## Interview Q&A (with real answers)

**Q: What is HNSW and why is it used for vector search?**
HNSW (Hierarchical Navigable Small World) is a graph-based ANN algorithm. It builds multiple layers of a proximity graph: the top layer is sparse with long-range connections acting like highways, and each layer below is progressively denser, with the bottom layer connecting every point to its nearest neighbors. A search starts at an entry point in the top layer and greedily moves to the closest neighbor at each step; when no closer node exists in the current layer, it descends to the next layer, repeating until it reaches layer 0, where it performs a bounded best-first search controlled by the `ef` parameter to collect the final candidate set. This gives search complexity that scales much better than linear with dataset size (empirically close to logarithmic for typical embedding distributions), at the cost of index build time and graph memory overhead (each point stores `m` to `2m` edges). It's used because it offers one of the best recall-vs-latency trade-offs among ANN algorithms, has no need for a training/clustering phase (unlike IVF, which requires k-means), and supports efficient incremental inserts, making it well suited for dynamic, frequently-updated collections typical in production AI applications.

**Q: ANN vs exact search — when do you need which?**
Exact (brute-force/flat) search computes distance to every vector and guarantees the true top-k nearest neighbors — 100% recall by definition, but cost grows linearly with dataset size and vector dimension. It's appropriate for small collections (low thousands to tens of thousands of vectors), as a ground-truth baseline for measuring ANN recall, or when correctness requirements are absolute (e.g. certain compliance/audit use cases). ANN search (HNSW, IVF) trades a small, tunable amount of recall for dramatic speedups — often 10-100x or more at scale — by building an index that prunes the search space instead of scanning everything. The decision point in practice: if your collection is small enough that exact search already meets your latency SLA, don't add ANN complexity. Once latency becomes unacceptable (typically starting in the hundreds-of-thousands to millions of vectors range, earlier with high dimensionality or tight SLAs), move to ANN and validate the resulting recall against your use case's tolerance using a recall@k script like the one in §4 — don't just trust default settings.

**Q: How do filters affect vector search?**
Filtering (e.g. "only documents the user has access to," "only from the last 30 days") interacts with ANN indexes in a tricky way. Naive **post-filtering** — run ANN search for top-k, then discard results that fail the filter — can return fewer than k results, or none, if the filter is highly selective (e.g. only 0.1% of vectors match) because the ANN graph traversal wasn't aware of the filter and may not have surfaced any matching candidates within its search budget. **Pre-filtering** — restrict the candidate set to matching vectors before or during graph traversal — avoids this but can degrade ANN index structure if implemented naively (the graph was built assuming all vectors are reachable; filtering removes nodes and can break the "small world" navigability property). Qdrant addresses this with payload indexes integrated into the HNSW traversal itself (it can estimate filter cardinality and switch to exact search over the filtered subset when the subset is small enough), while pgvector relies on Postgres's query planner to decide between an index scan with a filter condition and a full table scan — this is why creating a B-tree/GIN index on your filtered columns (in addition to the vector index) and running `EXPLAIN ANALYZE` is essential to confirm the planner is doing the efficient thing, not silently falling back to exact search on a large table.

**Q: How does vector dimension affect performance?**
Higher dimensionality increases memory footprint linearly (a 1536-dim float32 vector is 6KB; a 384-dim vector is 1.5KB — 4x less), increases the cost of each individual distance computation (more multiply-adds per comparison), and tends to make ANN index build slower since more work happens per edge/candidate evaluation. There's also the "curse of dimensionality" effect: in very high dimensions, distances between points become less discriminative (the ratio between nearest and farthest neighbor distances shrinks), which can make ANN recall harder to achieve at the same `ef`/`m` settings, though well-trained embedding models mitigate this by concentrating semantically meaningful variance along fewer effective dimensions than the nominal size suggests. Practically: smaller embedding models (384-768 dims) are cheaper to store and search but may encode less nuance; larger ones (1536+) capture more semantic detail at higher infrastructure cost. Many teams apply dimensionality reduction (PCA, Matryoshka embeddings which support native truncation) or scalar/product quantization to reclaim some of that cost without fully giving up embedding quality — see §3.8.

**Q: When should you choose pgvector over Qdrant?**
Choose pgvector when: (1) your application is already built on Postgres and the vector use case is secondary to relational data — e.g. a SaaS app storing user records, orders, and occasionally searching product descriptions semantically; (2) you need strict transactional consistency between vectors and relational rows (e.g. atomically updating a document and its embedding together, or using foreign keys to tie vectors to access-control records); (3) your scale is moderate (up to tens of millions of vectors per node) and your team wants to avoid operating a second specialized database with its own backup/monitoring/scaling story; (4) you want to leverage existing Postgres tooling — connection pooling, read replicas, point-in-time recovery, ORMs. Choose Qdrant instead when vector search is the primary workload, you need scale beyond what a single Postgres instance comfortably handles (hundreds of millions to billions of vectors via sharding), you need advanced features like built-in hybrid dense+sparse fusion, fine-grained quantization control, or filter-aware ANN traversal, or when you're building a dedicated retrieval microservice decoupled from your transactional database for independent scaling.
