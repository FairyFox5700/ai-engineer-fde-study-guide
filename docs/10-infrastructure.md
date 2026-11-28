# 10. Infrastructure — Docker and Kubernetes

## 1. Fundamentals

Every AI application eventually has to leave your laptop. The moment it does, you inherit a new set of problems that have nothing to do with model quality: "it works on my machine" dependency drift, inconsistent Python/CUDA versions across environments, the need to run the same artifact on a laptop, a CI runner, and a GPU node in a cloud cluster, and the need to scale a slow, GPU-bound inference service independently from a fast, stateless API gateway. Docker and Kubernetes exist to solve exactly these problems, and for an AI Engineer/FDE they are not "ops trivia" — they are the substrate that determines whether your RAG pipeline, agent, or fine-tuned model can actually serve real traffic.

**Containers** solve the dependency and reproducibility problem. A container packages your application code together with its exact runtime (interpreter version, system libraries, CUDA/cuDNN versions, Python packages) into a single filesystem image that runs identically regardless of the host OS. Unlike a virtual machine, a container does not virtualize hardware or boot a separate kernel — it uses Linux kernel features (namespaces for isolation, cgroups for resource limits, union filesystems for layered images) to give a process the *illusion* of owning the whole machine while sharing the host kernel with every other container. This is why containers start in milliseconds instead of minutes and why you can run dozens of them on a single host without the memory overhead of dozens of guest operating systems.

**Docker** is the tool that made containers usable by normal engineers: a declarative `Dockerfile` format for building images, a layered caching model so rebuilds are fast, a registry protocol (Docker Hub, GHCR, ECR, ACR) for distributing images, and `docker-compose` for describing multi-container applications (an API + a database + a cache) as a single YAML file. For an AI stack, this means your FastAPI app, your Postgres/pgvector instance, your Redis cache, and even a local vLLM server can all be declared, built, and started with one `docker compose up`.

**Kubernetes (K8s)** exists because one host running `docker-compose` doesn't scale, doesn't self-heal, and doesn't give you rolling deployments, load balancing, or multi-node GPU scheduling. Kubernetes is a distributed control system: you declare the *desired state* ("I want 3 replicas of this inference service, each with 1 GPU, exposed behind a load balancer, auto-scaled between 2 and 10 replicas based on queue depth") and a set of controllers continuously reconcile the *actual* cluster state to match it. If a node dies, Kubernetes reschedules the pods elsewhere. If a deployment is updated, Kubernetes rolls it out gradually and rolls it back automatically if health checks fail. This reconciliation loop is the single most important mental model in the entire system.

Why does this matter specifically for AI workloads? Because AI infrastructure has unusual constraints that generic "deploy a web app" tutorials don't cover: GPUs are scarce, expensive, and must be explicitly requested as a schedulable resource; large model weights (tens of GB) must be cached on fast local storage rather than pulled from an image registry every pod restart; inference requests have wildly variable latency (a 50-token completion vs. a 4000-token completion), which breaks naive CPU-based autoscaling; and a single GPU-backed replica often needs to serve many concurrent requests via batching rather than one-request-per-pod. Understanding Docker and Kubernetes deeply — not just copy-pasting YAML — is what separates an engineer who can prototype a model from one who can run it in production.

## 2. Architecture

### Docker image/container architecture

```
┌─────────────────────────────────────────────┐
│                Docker Image                  │
│  Layer 4: COPY app/ (your code)              │ ← changes often, cheap rebuild
│  Layer 3: RUN pip install -r requirements.txt│ ← changes sometimes
│  Layer 2: RUN apt-get install build-essential│ ← rarely changes
│  Layer 1: FROM python:3.11-slim (base image) │ ← rarely changes
└─────────────────────────────────────────────┘
          │ docker build
          ▼
┌─────────────────────────────────────────────┐
│     Container = Image + writable layer       │
│  Isolated via: namespaces (pid/net/mnt/uts)  │
│  Limited via: cgroups (cpu/memory/io)        │
│  Networked via: bridge/overlay virtual NICs  │
└─────────────────────────────────────────────┘
```

Layers are cached and shared: if only your application code changes, Docker reuses the cached `pip install` layer and rebuilds in seconds instead of minutes. This is why Dockerfile *ordering* matters — put things that change rarely (base image, system deps) first, things that change often (your source code) last.

### Kubernetes cluster architecture

```
                    ┌─────────────────── Control Plane ───────────────────┐
                    │  API Server  │  etcd  │  Scheduler  │  Controller   │
                    │  (REST/gRPC)│ (state)│ (placement) │   Manager     │
                    └──────────────────────┬────────────────────────────┘
                                           │ watch/reconcile
          ┌────────────────────────────────┼────────────────────────────────┐
          ▼                                ▼                                ▼
   ┌─────────────┐                 ┌─────────────┐                 ┌─────────────┐
   │  Node 1      │                 │  Node 2 (GPU)│                 │  Node 3      │
   │ kubelet      │                 │ kubelet      │                 │ kubelet      │
   │ kube-proxy   │                 │ kube-proxy   │                 │ kube-proxy   │
   │ container    │                 │ container    │                 │ container    │
   │  runtime     │                 │  runtime     │                 │  runtime     │
   │ ┌─────────┐  │                 │ ┌─────────┐  │                 │ ┌─────────┐  │
   │ │ Pod: api │  │                 │ │Pod: vllm │  │                 │ │Pod: api  │  │
   │ │ (1 ctr)  │  │                 │ │(1 GPU)   │  │                 │ │ (1 ctr)  │  │
   │ └─────────┘  │                 │ └─────────┘  │                 │ └─────────┘  │
   └─────────────┘                 └─────────────┘                 └─────────────┘
```

Key objects and what they actually do:

- **Pod** — the smallest deployable unit; one or more containers that share a network namespace and storage volumes. Usually 1 container per pod for AI services.
- **Deployment** — manages a ReplicaSet of pods, handles rolling updates/rollbacks, and self-heals (recreates pods that die).
- **Service** — a stable virtual IP + DNS name (`my-svc.namespace.svc.cluster.local`) that load-balances traffic across the pods matching a label selector, even as pods are replaced.
- **Ingress** — an L7 HTTP(S) router (backed by an Ingress Controller like nginx or Traefik) that maps external hostnames/paths to internal Services, and terminates TLS.
- **ConfigMap / Secret** — externalized configuration and sensitive values, injected as env vars or mounted files, decoupling config from image builds.
- **PersistentVolume / PersistentVolumeClaim** — durable storage (e.g., an EBS/Azure Disk volume) that survives pod restarts, used for model weight caches or database data directories.
- **Namespace** — a logical partition of the cluster (e.g., `dev`, `staging`, `prod`) for RBAC, quota, and resource isolation.
- **HPA (HorizontalPodAutoscaler)** — watches a metric (CPU%, memory%, or a custom metric like queue depth) and adjusts `replicas` on a Deployment.
- **Scheduler** — decides which node each pod runs on, based on resource requests, node selectors/affinity, taints/tolerations (e.g., only schedule GPU pods onto GPU-tainted nodes).

## 3. Implementation — Worked Examples

### 3.1 Dockerfile — multi-stage build for a FastAPI app

```dockerfile
# ---------- Stage 1: build dependencies in an isolated layer ----------
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps needed only to *build* some Python wheels (e.g. psycopg2, tokenizers)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install into a local prefix we can copy into the final stage (keeps final image slim)
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: minimal runtime image ----------
FROM python:3.11-slim AS runtime

# Create a non-root user — never run production containers as root
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Only runtime system deps (no compilers in the final image = smaller + safer)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY ./app ./app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

```text
# requirements.txt
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
sqlalchemy==2.0.35
psycopg2-binary==2.9.9
redis==5.0.8
httpx==0.27.2
openai==1.51.0
```

Why multi-stage: the `builder` stage contains a C compiler and dev headers needed only to build wheels like `psycopg2`. None of that ends up in the final `runtime` image — the final image only has the installed packages and your code, which cuts image size roughly in half and removes a whole category of attack surface (no compiler = harder to build exploits inside the container).

**Container security checklist applied above:**
- Non-root `USER appuser` — if the app is compromised, the attacker doesn't get root in the container.
- `--no-cache-dir` and `rm -rf /var/lib/apt/lists/*` — no stale package caches bloating the image or leaking version info.
- Pinned versions in `requirements.txt` — reproducible builds, no supply-chain surprises from `latest`.
- `HEALTHCHECK` — Docker (and Kubernetes via the equivalent probe) can detect a hung process, not just a crashed one.

### 3.2 docker-compose.yml — API + Postgres/pgvector + Redis

```yaml
# docker-compose.yml
version: "3.9"

services:
  api:
    build:
      context: .
      dockerfile: Dockerfile
    image: ai-app:dev
    ports:
      - "8000:8000"
    environment:
      DATABASE_URL: postgresql://app:app_password@db:5432/ai_app
      REDIS_URL: redis://cache:6379/0
      OPENAI_API_KEY: ${OPENAI_API_KEY}
    depends_on:
      db:
        condition: service_healthy
      cache:
        condition: service_started
    networks:
      - ai-net
    restart: unless-stopped
    volumes:
      - ./app:/app/app:ro   # live-reload source in dev; omit in prod images

  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: app
      POSTGRES_PASSWORD: app_password
      POSTGRES_DB: ai_app
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./sql/init.sql:/docker-entrypoint-initdb.d/init.sql:ro
    ports:
      - "5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app -d ai_app"]
      interval: 5s
      timeout: 3s
      retries: 10
    networks:
      - ai-net

  cache:
    image: redis:7-alpine
    command: ["redis-server", "--appendonly", "yes"]
    volumes:
      - redisdata:/data
    networks:
      - ai-net

networks:
  ai-net:
    driver: bridge

volumes:
  pgdata:
  redisdata:
```

```sql
-- sql/init.sql — runs once on first DB start
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    content     TEXT NOT NULL,
    embedding   VECTOR(1536),
    metadata    JSONB DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON documents USING hnsw (embedding vector_cosine_ops);
```

Run it with `docker compose up --build`, then verify: `docker compose ps`, `docker compose logs -f api`, `curl http://localhost:8000/healthz`. The `depends_on.condition: service_healthy` ensures the API container doesn't start accepting traffic until Postgres has actually passed its healthcheck — a very common source of "connection refused" flakiness in compose stacks if omitted.

### 3.3 Kubernetes — Deployment, Service, Ingress for the same app

```yaml
# k8s/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: ai-app
---
# k8s/configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: ai-app-config
  namespace: ai-app
data:
  REDIS_URL: "redis://ai-app-redis:6379/0"
  LOG_LEVEL: "info"
---
# k8s/secret.yaml  (in real life: created via `kubectl create secret` or a vault operator,
# NEVER committed to git in plaintext — this is shown only to illustrate the shape)
apiVersion: v1
kind: Secret
metadata:
  name: ai-app-secrets
  namespace: ai-app
type: Opaque
stringData:
  DATABASE_URL: "postgresql://app:app_password@ai-app-db:5432/ai_app"
  OPENAI_API_KEY: "sk-REPLACE_ME"
---
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-app-api
  namespace: ai-app
  labels:
    app: ai-app-api
spec:
  replicas: 3
  revisionHistoryLimit: 5
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0   # never drop below desired replica count during rollout
  selector:
    matchLabels:
      app: ai-app-api
  template:
    metadata:
      labels:
        app: ai-app-api
    spec:
      containers:
        - name: api
          image: ghcr.io/myorg/ai-app:1.4.2
          ports:
            - containerPort: 8000
          envFrom:
            - configMapRef:
                name: ai-app-config
            - secretRef:
                name: ai-app-secrets
          resources:
            requests:
              cpu: "250m"
              memory: "256Mi"
            limits:
              cpu: "1"
              memory: "512Mi"
          readinessProbe:
            httpGet:
              path: /readyz
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 10
            failureThreshold: 3
          livenessProbe:
            httpGet:
              path: /healthz
              port: 8000
            initialDelaySeconds: 15
            periodSeconds: 20
            failureThreshold: 3
          startupProbe:
            httpGet:
              path: /healthz
              port: 8000
            failureThreshold: 30
            periodSeconds: 2
---
# k8s/service.yaml
apiVersion: v1
kind: Service
metadata:
  name: ai-app-api
  namespace: ai-app
spec:
  selector:
    app: ai-app-api
  ports:
    - port: 80
      targetPort: 8000
  type: ClusterIP
---
# k8s/ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: ai-app-ingress
  namespace: ai-app
  annotations:
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  ingressClassName: nginx
  tls:
    - hosts: ["ai-app.example.com"]
      secretName: ai-app-tls
  rules:
    - host: ai-app.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: ai-app-api
                port:
                  number: 80
```

Apply with `kubectl apply -f k8s/` and verify with `kubectl get pods -n ai-app -w`, `kubectl describe deployment ai-app-api -n ai-app`, `kubectl logs -n ai-app deploy/ai-app-api --tail=100 -f`.

### 3.4 FastAPI health endpoints that back the probes above

```python
# app/main.py
from fastapi import FastAPI, Response, status
from sqlalchemy import text
from app.db import engine
from app.cache import redis_client

app = FastAPI()

@app.get("/healthz")
def healthz():
    """Liveness: is the process itself alive? Keep this cheap — no external calls."""
    return {"status": "alive"}

@app.get("/readyz")
def readyz(response: Response):
    """Readiness: can this pod actually serve traffic right now?
    Checks real dependencies — DB and cache. If either is down, return 503 so
    Kubernetes removes this pod from the Service's load-balanced endpoints
    without killing it (that's the liveness probe's job, not readiness's)."""
    checks = {}
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc}"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    try:
        redis_client.ping()
        checks["cache"] = "ok"
    except Exception as exc:
        checks["cache"] = f"error: {exc}"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {"status": "ready" if response.status_code == 200 else "degraded", "checks": checks}
```

The distinction matters: a **liveness** failure causes Kubernetes to *restart* the container (use for true deadlocks/hangs). A **readiness** failure causes Kubernetes to *stop sending traffic* to the pod without killing it (use when a dependency like the DB is temporarily unavailable — restarting your app won't fix a down database, so don't thrash the pod).

### 3.5 HorizontalPodAutoscaler

```yaml
# k8s/hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: ai-app-api-hpa
  namespace: ai-app
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: ai-app-api
  minReplicas: 3
  maxReplicas: 20
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 65
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 75
  behavior:
    scaleUp:
      stabilizationWindowSeconds: 30
      policies:
        - type: Pods
          value: 4
          periodSeconds: 60
    scaleDown:
      stabilizationWindowSeconds: 300   # avoid flapping — wait 5 min before scaling down
      policies:
        - type: Pods
          value: 1
          periodSeconds: 120
```

Verify with `kubectl get hpa -n ai-app -w` and generate load with `hey -z 2m -c 50 https://ai-app.example.com/` to watch replicas climb.

### 3.6 GPU scheduling for AI inference workloads

GPUs are modeled in Kubernetes as an **extended resource** (`nvidia.com/gpu`) exposed by the **NVIDIA device plugin** DaemonSet, which must be installed on GPU nodes first:

```yaml
# nvidia-device-plugin.yaml (install once per GPU-enabled cluster)
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: nvidia-device-plugin-daemonset
  namespace: kube-system
spec:
  selector:
    matchLabels:
      name: nvidia-device-plugin-ds
  template:
    metadata:
      labels:
        name: nvidia-device-plugin-ds
    spec:
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      priorityClassName: system-node-critical
      containers:
        - image: nvcr.io/nvidia/k8s-device-plugin:v0.16.2
          name: nvidia-device-plugin-ctr
          securityContext:
            allowPrivilegeEscalation: false
            capabilities:
              drop: ["ALL"]
          volumeMounts:
            - name: device-plugin
              mountPath: /var/lib/kubelet/device-plugins
      volumes:
        - name: device-plugin
          hostPath:
            path: /var/lib/kubelet/device-plugins
```

```yaml
# k8s/inference-deployment.yaml — a GPU-backed vLLM inference pod
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-inference
  namespace: ai-app
spec:
  replicas: 2
  selector:
    matchLabels:
      app: vllm-inference
  template:
    metadata:
      labels:
        app: vllm-inference
    spec:
      # Only schedule onto nodes explicitly labeled/tainted for GPU workloads
      nodeSelector:
        cloud.google.com/gke-accelerator: nvidia-l4
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
      containers:
        - name: vllm
          image: vllm/vllm-openai:v0.6.3
          args:
            - "--model=mistralai/Mistral-7B-Instruct-v0.3"
            - "--gpu-memory-utilization=0.90"
            - "--max-model-len=8192"
          ports:
            - containerPort: 8000
          resources:
            requests:
              nvidia.com/gpu: 1          # extended resource — scheduler finds a GPU node
              memory: "24Gi"
              cpu: "4"
            limits:
              nvidia.com/gpu: 1          # GPUs are never overcommitted/fractional by default
              memory: "32Gi"
              cpu: "8"
          volumeMounts:
            - name: model-cache
              mountPath: /root/.cache/huggingface   # persist downloaded weights across restarts
      volumes:
        - name: model-cache
          persistentVolumeClaim:
            claimName: model-cache-pvc
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-cache-pvc
  namespace: ai-app
spec:
  accessModes: ["ReadWriteOnce"]
  resources:
    requests:
      storage: 100Gi
  storageClassName: fast-ssd
```

Notes specific to AI infra:
- GPUs are **not shareable** by default — a `limits.nvidia.com/gpu: 1` pod gets exclusive access to a whole physical GPU. Fractional/shared GPU access requires NVIDIA MIG (Multi-Instance GPU) partitioning or time-slicing configs on the device plugin.
- `model-cache` as a PVC means a pod restart doesn't re-download 15GB of weights from Hugging Face Hub — critical for both cost (egress) and cold-start latency.
- For distributed inference across multiple GPUs/nodes (tensor/pipeline parallelism), see `11-model-serving.md` — the Kubernetes piece is just making sure the pod gets `nvidia.com/gpu: N` co-located on a single multi-GPU node (for tensor parallelism within a node) or using a framework-aware operator (e.g., LeaderWorkerSet, Ray on K8s) for true multi-node inference.
- For bursty/batch workloads (e.g., nightly embedding regeneration), prefer a `Job`/`CronJob` + a message queue (Redis/SQS/RabbitMQ) over a long-lived Deployment, so you only pay for GPU time while work exists in the queue.

```yaml
# k8s/batch-worker-job.yaml — queue-driven batch embedding worker
apiVersion: batch/v1
kind: Job
metadata:
  name: embedding-backfill
  namespace: ai-app
spec:
  parallelism: 4          # 4 worker pods pulling from the same queue concurrently
  completions: 4
  backoffLimit: 2
  template:
    spec:
      restartPolicy: OnFailure
      containers:
        - name: worker
          image: ghcr.io/myorg/embedding-worker:1.0.0
          env:
            - name: QUEUE_URL
              value: "redis://ai-app-redis:6379/1"
          resources:
            requests: { cpu: "500m", memory: "1Gi" }
            limits: { cpu: "2", memory: "2Gi" }
```

## 4. Performance

Container/orchestration performance work revolves around four axes: resource sizing, scheduling latency, network overhead, and storage I/O.

- **CPU/memory requests vs limits**: `requests` is what the scheduler uses to find a node with enough capacity; `limits` is the hard ceiling enforced by cgroups. Setting `requests` too low causes overcommitment and noisy-neighbor CPU throttling (visible as `container_cpu_cfs_throttled_seconds_total` in Prometheus); setting `limits` too low for memory causes OOMKills (`kubectl describe pod` shows `Last State: Terminated, Reason: OOMKilled`). Rule of thumb: set `requests` to your p50 steady-state usage and `limits` to roughly 1.5–2× that for bursty workloads, measured via `kubectl top pods -n ai-app` over a real traffic window, not guessed.
- **GPU utilization**: `nvidia-smi dmon -s u` or `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 2` gives a live view. For AI inference, under 100% utilization is actually extremely common if you aren't batching — a single request often doesn't saturate a GPU's compute, only its memory bandwidth. This is the entire motivation for continuous batching (see `11-model-serving.md`).
- **Cold start latency**: pulling a 5–20GB image and then downloading 15GB of model weights can add minutes to pod startup. Mitigate with: a `startupProbe` with a generous `failureThreshold` so Kubernetes doesn't kill a slow-starting pod; pre-pulling images onto nodes (`DaemonSet` with `imagePullPolicy: IfNotPresent` warmers, or node image pre-baking); and PVC-backed model caches as shown above.
- **Scheduling/reconciliation latency**: `kubectl get events -n ai-app --sort-by=.lastTimestamp` shows how long a pod sat `Pending` before being scheduled — usually a sign of insufficient node capacity or a misconfigured node selector/taint.
- **Network overhead**: `Service` → `Ingress` → pod adds a few hops; for latency-sensitive inference, co-locate the gateway and inference service in the same zone/region and consider `ClusterIP` direct service-to-service calls instead of round-tripping through the public ingress for internal traffic.
- **Load testing commands**:

```bash
# Simple concurrent load test against the Ingress-exposed API
hey -z 2m -c 50 -m POST -T 'application/json' \
    -d '{"query":"what is the refund policy?"}' \
    https://ai-app.example.com/api/query

# Watch resource usage live during the test
kubectl top pods -n ai-app --sort-by=cpu
watch -n 2 nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv

# Inspect HPA decisions in real time
kubectl get hpa -n ai-app -w
```

Typical numbers to sanity-check against: a well-tuned FastAPI CRUD endpoint on 2 vCPU / 512Mi should sustain 500–1500+ req/s for trivial payloads; a GPU-backed 7B-parameter LLM inference pod with continuous batching typically sustains tens of concurrent requests per GPU with a shared KV cache, but only single-digit concurrent requests without batching — this delta is why serving framework choice (vLLM/Triton) matters more than Kubernetes config for inference throughput.

## 5. Production

**Health checks** — always implement three distinct endpoints conceptually (even if `/healthz` serves double duty for simple apps): liveness (process alive, no deps), readiness (dependencies reachable), and startup (slow-booting apps like model loaders get extra grace time via `startupProbe` before liveness/readiness even begin evaluating).

**Rolling deployments and rollbacks**:
```bash
# Ship a new version
kubectl set image deployment/ai-app-api api=ghcr.io/myorg/ai-app:1.5.0 -n ai-app
kubectl rollout status deployment/ai-app-api -n ai-app

# Something's wrong — roll back instantly to the previous revision
kubectl rollout undo deployment/ai-app-api -n ai-app

# Roll back to a specific revision
kubectl rollout history deployment/ai-app-api -n ai-app
kubectl rollout undo deployment/ai-app-api -n ai-app --to-revision=3
```

**Secrets management** — never bake secrets into images or commit them to git. In order of maturity: Kubernetes `Secret` objects (base64-encoded, not encrypted at rest by default — enable encryption-at-rest on etcd or use a KMS provider), then external secret stores (HashiCorp Vault, AWS Secrets Manager, Azure Key Vault) synced via the External Secrets Operator so secrets never live in your Git repo or your `kubectl apply` manifests at all:

```yaml
# external-secret.yaml (requires the External Secrets Operator installed)
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata:
  name: ai-app-secrets
  namespace: ai-app
spec:
  refreshInterval: 1h
  secretStoreRef:
    name: aws-secrets-manager
    kind: ClusterSecretStore
  target:
    name: ai-app-secrets
  data:
    - secretKey: OPENAI_API_KEY
      remoteRef:
        key: prod/ai-app/openai-api-key
```

**Monitoring and troubleshooting commands you will actually use**:
```bash
kubectl get pods -n ai-app -o wide                        # which node, which IP, restart count
kubectl describe pod <pod> -n ai-app                       # events: scheduling failures, probe failures
kubectl logs <pod> -n ai-app --previous                    # logs from the crashed instance, not the restarted one
kubectl exec -it <pod> -n ai-app -- /bin/sh                # shell into a running container
kubectl top nodes                                          # cluster-wide resource pressure
kubectl get events -n ai-app --sort-by=.lastTimestamp | tail -30
```

A classic troubleshooting flow for "pods keep restarting": `kubectl get pods` shows `CrashLoopBackOff` → `kubectl logs --previous` reveals the actual exception → if it's an OOM, `kubectl describe pod` shows `OOMKilled` and you raise `resources.limits.memory` or fix a memory leak → if it's a failed readiness probe during startup, check whether `startupProbe.failureThreshold` is high enough for model loading time.

**Networking/service discovery**: within a cluster, pods reach each other via `Service` DNS names (`ai-app-db.ai-app.svc.cluster.local`), resolved by CoreDNS — this is why `DATABASE_URL` in the examples above just uses `ai-app-db` as the hostname, not an IP.

## 6. Trade-offs

| Dimension | Docker Compose | Kubernetes | Serverless (e.g. Cloud Run/Lambda) |
|---|---|---|---|
| Best for | local dev, single-host demos | multi-node production, GPU scheduling, autoscaling | spiky, stateless, short-lived workloads |
| Operational complexity | very low | high (cluster to manage) | very low (fully managed) |
| GPU support | via `--gpus` flag, single host only | native, multi-node, device-plugin ecosystem | limited/non-existent on most providers |
| Self-healing | no (process restarts only) | yes (reschedule, rolling updates) | yes (platform-managed) |
| Cost model | pay for the VM | pay for cluster + nodes (idle capacity costs money) | pay per invocation/duration |
| Cold start | none (always running) | none if min replicas > 0 | can be significant (100ms–seconds) |
| Long-running GPU inference | fine for single-box prototypes | the standard choice | generally a poor fit |

Use Docker Compose for local development and demos. Use Kubernetes once you need multi-node scaling, GPU scheduling across a fleet, zero-downtime rollouts, or multi-tenant isolation. Use serverless for bursty, stateless, CPU-only components (e.g., a webhook receiver or a lightweight API gateway) where you don't want to manage a cluster at all — but almost never for GPU inference, where cold starts and lack of persistent GPU attachment make serverless a poor fit today.

## Practical Projects (fully worked)

### Project 1 — Dockerize a FastAPI app
Solution: see §3.1 (`Dockerfile` + `requirements.txt`). Build and run:
```bash
docker build -t ai-app:dev .
docker run -p 8000:8000 --env-file .env ai-app:dev
curl http://localhost:8000/healthz
```

### Project 2 — Run API + DB with Docker Compose
Solution: see §3.2 (`docker-compose.yml` + `sql/init.sql`). Run and verify:
```bash
docker compose up --build -d
docker compose exec db psql -U app -d ai_app -c "\dx"   # confirm pgvector extension loaded
curl -X POST http://localhost:8000/api/query -d '{"query":"test"}' -H 'Content-Type: application/json'
```

### Project 3 — Deploy an AI app to Kubernetes
Solution: see §3.3 (`namespace.yaml`, `configmap.yaml`, `secret.yaml`, `deployment.yaml`, `service.yaml`, `ingress.yaml`).
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
kubectl get pods -n ai-app -w
kubectl get ingress -n ai-app
```

### Project 4 — Configure autoscaling
Solution: see §3.5 (`hpa.yaml`). Validate under load:
```bash
kubectl apply -f k8s/hpa.yaml
hey -z 3m -c 80 https://ai-app.example.com/
kubectl get hpa -n ai-app -w
```

### Project 5 — Deploy with health checks
Solution: see §3.3 (probes in `deployment.yaml`) + §3.4 (`/healthz`, `/readyz` FastAPI code). Validate a bad deploy auto-recovers:
```bash
kubectl set image deployment/ai-app-api api=ghcr.io/myorg/ai-app:broken-tag -n ai-app
kubectl rollout status deployment/ai-app-api -n ai-app   # will stall/fail on readiness
kubectl rollout undo deployment/ai-app-api -n ai-app     # automatic recovery path
```

## Interview Q&A

**Q1: What is the difference between a container and a VM?**
A VM virtualizes hardware: a hypervisor runs multiple full guest operating systems, each with its own kernel, on top of a host OS or bare metal. This gives strong isolation but costs you a full OS boot (seconds to minutes), a large memory footprint per instance (hundreds of MB to GBs for the guest kernel and OS alone), and slower start times. A container virtualizes only the *process environment*: it shares the host kernel and uses Linux namespaces (PID, network, mount, UTS, IPC) to make a process believe it has its own filesystem, network stack, and process tree, and cgroups to cap its CPU/memory/IO usage. Because there's no second kernel to boot, containers start in milliseconds and have minimal memory overhead (just the app + its writable layer), which is why you can run dozens of containers per host versus a handful of VMs. The trade-off is isolation strength: a container escape can potentially reach the shared host kernel, whereas a VM escape requires a hypervisor-level vulnerability, which is rarer and harder. In practice, production systems often use both: VMs (or managed node pools) provide the hardware-level isolation boundary between tenants/clusters, and containers provide fast, dense packing of workloads within that boundary.

**Q2: What happens when a pod crashes in Kubernetes?**
First, the kubelet on that node detects the container process exited (or a liveness probe failed enough times to trigger a restart) and, per the pod's `restartPolicy` (default `Always` for Deployment-managed pods), restarts the *same* pod on the *same* node, incrementing its `restartCount`. Kubernetes applies an exponential backoff between successive restarts if it keeps failing — this is the `CrashLoopBackOff` state you see in `kubectl get pods`. If the restart policy and local retries don't resolve it (e.g., the whole node becomes unreachable, not just the container), the node's controller eventually marks the node `NotReady`, and after a grace period, the ReplicaSet controller (owned transitively by the Deployment) notices the pod is missing from its desired count and schedules a brand-new pod — potentially on a different node entirely. Throughout this, the `Service` object's endpoint list is updated by the endpoint controller so traffic is never routed to the dead pod; readiness probes additionally ensure a pod that's up but not yet ready (e.g., still loading a model) doesn't receive traffic even before it's considered "crashed." The practical debugging path is `kubectl describe pod` (to see events: OOMKilled, probe failures, scheduling issues) and `kubectl logs <pod> --previous` (to see the stdout/stderr of the crashed instance, since a fresh restart wipes the live log stream).

**Q3: What is the difference between a Deployment and a Service?**
A Deployment is a *workload* controller: it owns a template for pods (the container image, resources, env, probes) and a desired replica count, and it continuously reconciles the actual running pods to match that spec — creating pods, replacing unhealthy ones, and managing rolling updates/rollbacks via an underlying ReplicaSet. A Service is a *networking* abstraction: it's a stable virtual IP and DNS name that doesn't run any code itself but instead maintains a dynamically-updated list of endpoints (pod IPs) matching a label selector, and load-balances traffic across them. The key insight is that pods are ephemeral and get new IPs every time they're recreated, so nothing should ever hardcode a pod IP; a Deployment guarantees *some* set of healthy pods exists, and a Service gives you a stable address to reach whichever pods currently exist. They're complementary and almost always used together: you create a Deployment to run your app and a Service in front of it so other things in the cluster (or an Ingress) have a consistent way to reach it regardless of which specific pods are currently alive.

**Q4: How does autoscaling work in Kubernetes?**
There are three distinct autoscaling mechanisms that are often conflated. The HorizontalPodAutoscaler (HPA) watches a metric — CPU/memory utilization by default via the metrics-server, or custom/external metrics (e.g., queue depth, requests-per-second) via the Prometheus Adapter or KEDA — averaged across the pods of a target Deployment, and adjusts the `replicas` count up or down to drive that metric toward a target value, with configurable stabilization windows to avoid flapping (rapid scale up/down cycles). The VerticalPodAutoscaler (VPA) instead adjusts the CPU/memory *requests and limits* of existing pods based on historical usage, which is useful for right-sizing but typically requires pod restarts to apply (and conflicts with HPA if both target CPU/memory on the same workload — commonly solved by using VPA in "recommendation only" mode alongside HPA). Cluster Autoscaler operates one level up: when pods are `Pending` because no node has enough free capacity, it provisions new nodes from the cloud provider; when nodes are underutilized for a sustained period, it drains and removes them. For AI inference specifically, naive CPU-based HPA is often a poor signal — a GPU-bound inference pod can show low CPU usage while the GPU and its request queue are saturated — so production setups usually drive the HPA off a custom metric like in-flight request count or queue depth (e.g., scraped from vLLM's or Triton's own metrics endpoint) rather than CPU.

**Q5: How would you deploy an AI app with GPU requirements?**
First, ensure the cluster has GPU-enabled nodes and the NVIDIA device plugin DaemonSet installed (it exposes `nvidia.com/gpu` as a schedulable extended resource via the kubelet). Then I'd label/taint the GPU node pool so only GPU workloads land there (avoiding non-GPU pods wasting expensive GPU-node capacity), and in the Deployment spec request `resources.requests/limits: {nvidia.com/gpu: 1}` along with a matching `nodeSelector` and `toleration` for the GPU taint, as shown in §3.6. I'd mount a PersistentVolumeClaim for the model weight cache directory so pod restarts don't force a multi-GB re-download from Hugging Face Hub, set a generous `startupProbe` to accommodate model-loading time before liveness/readiness checks kick in, and choose a serving framework (vLLM or Triton — see `11-model-serving.md`) that does continuous batching so a single GPU pod can serve many concurrent requests instead of one-request-per-GPU. For autoscaling, I'd avoid plain CPU-based HPA and instead scale on a custom metric like request queue depth or GPU utilization scraped via DCGM-exporter into Prometheus. Finally, since GPUs are expensive and not fractionally shareable by default, I'd keep `minReplicas` as low as the latency SLA allows and rely on fast autoscaling (with a pre-warmed node pool or a small always-on buffer) rather than over-provisioning GPUs that sit idle.
