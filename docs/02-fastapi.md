# FastAPI — API Development

## 1. Fundamentals

FastAPI is a modern Python web framework for building APIs, built on top of **Starlette** (ASGI toolkit for the networking/HTTP layer) and **Pydantic** (data validation and serialization layer). It was created by Sebastián Ramírez in 2018 specifically to combine three things that no prior Python framework offered together: native `async`/`await` support, automatic request/response validation from type hints, and automatic OpenAPI (Swagger) schema generation with zero extra code.

Compare this to the alternatives. **Flask** is a WSGI (synchronous) micro-framework — it has no native async support (Flask 2.x added limited async view support, but the underlying WSGI server still serializes requests through worker processes/threads, not an event loop), and it has no built-in validation or schema generation — you bolt on Marshmallow or Flask-RESTX yourself. **Django REST Framework (DRF)** is powerful and batteries-included but is built on Django's synchronous ORM and request cycle (Django only got partial async support in 3.1+, and DRF itself is still mostly sync-oriented), and it carries the weight of the full Django stack (admin, sessions, templating) even when you only want a JSON API. Both require you to hand-write serializers/schemas separately from your business logic, which drifts out of sync over time.

FastAPI solves this by using Python type hints as the single source of truth: a Pydantic model class *is* your validation schema, *is* your serialization schema, *is* your OpenAPI schema, and *is* your IDE's autocomplete source. You write it once. Combined with being built on ASGI (Asynchronous Server Gateway Interface) instead of WSGI, FastAPI can run thousands of concurrent I/O-bound requests (database calls, HTTP calls to other services, calls to LLM providers) on a single process using an event loop, rather than needing one OS thread/process per concurrent request.

This matters enormously for AI/LLM-serving APIs specifically. LLM inference calls (whether to OpenAI, Anthropic, or a self-hosted vLLM server) are long-lived, I/O-bound operations — a single chat completion can take 2-30 seconds, and a big chunk of that is waiting on the network/GPU, not consuming local CPU. If you serve these behind a synchronous WSGI framework, each in-flight LLM call ties up an entire worker thread/process doing nothing but waiting, so your concurrency ceiling is bounded by your process/thread count (typically tens). With FastAPI's async model, a single process can have thousands of LLM calls in flight simultaneously because the event loop just parks the coroutine while awaiting the network response and serves other requests in the meantime. FastAPI also natively supports **Server-Sent Events** and **streaming responses**, which is exactly the mechanism used to stream LLM tokens back to a client as they're generated — this is a first-class FastAPI use case, not a workaround.

Finally, FastAPI's automatic OpenAPI/Swagger UI generation (`/docs`, `/redoc`) is a big productivity win for AI platform teams: every endpoint, request schema, and response schema is self-documenting and testable in the browser with zero extra tooling, which matters when you're iterating quickly on prompt/response contracts for internal LLM tooling.

## 2. Architecture

FastAPI itself is a thin layer of routing/dependency-injection sugar on top of Starlette, which implements the ASGI spec. ASGI (unlike WSGI) is a callable `async def app(scope, receive, send)` protocol that supports HTTP, WebSockets, and lifespan events natively. Pydantic (v2, which wraps a Rust core called `pydantic-core` for speed) handles all data coercion/validation/serialization.

Request lifecycle, end to end:

```
Client
  │  HTTP/1.1 or WebSocket request
  ▼
┌─────────────────────────────────────────────┐
│ ASGI Server (uvicorn / hypercorn)            │   <- event loop lives here
│  - accepts TCP connection, parses HTTP       │
│  - builds ASGI `scope` dict                  │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Starlette Middleware Stack (onion layers)     │
│  CORSMiddleware -> GZipMiddleware -> Custom   │
│  (each layer can short-circuit or wrap)       │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Routing (Starlette Router)                    │
│  matches path + method -> endpoint function   │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Dependency Resolution (FastAPI)               │
│  - resolves Depends() graph (topological)     │
│  - runs sync deps in threadpool,              │
│    async deps on event loop                   │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Pydantic Validation                           │
│  - path/query/header/body params coerced      │
│    & validated against type hints             │
│  - raises 422 RequestValidationError on fail  │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Endpoint function body executes               │
│  (async def -> event loop; def -> threadpool) │
└───────────────────┬───────────────────────────┘
                    ▼
┌─────────────────────────────────────────────┐
│ Response serialization                        │
│  - response_model filters/shapes output       │
│  - Pydantic -> dict -> JSON (orjson/ujson opt) │
└───────────────────┬───────────────────────────┘
                    ▼
       back up through middleware stack
                    ▼
                 ASGI Server -> Client
```

The event loop (provided by `asyncio`, usually running `uvloop` under uvicorn for speed) is a single thread that cooperatively schedules coroutines. When your endpoint is `async def` and it does `await some_io()`, control returns to the event loop immediately, which can then process other requests' coroutines. **If you call a blocking function (e.g., `requests.get()`, `time.sleep()`, synchronous DB driver calls) inside an `async def` endpoint without awaiting an async-native call, you block the entire event loop** — every other concurrent request on that worker process stalls until that call returns. This is the single most common FastAPI production bug.

For `def` (non-async) endpoints, FastAPI automatically runs them in a separate **threadpool** (via `anyio.to_thread.run_sync`, default pool size tied to `AnyIO`'s limiter, often effectively unbounded but practically bounded by the `ThreadPoolExecutor`). This is why calling a blocking/sync library (like `psycopg2` or `requests`) from a plain `def` endpoint is actually *safer* than calling it from an `async def` endpoint — it won't block the event loop, it just consumes a thread. The rule of thumb: use `async def` only when everything inside truly awaits (async DB drivers, `httpx.AsyncClient`, `aioredis`); otherwise use plain `def` and let FastAPI offload it to a thread.

## 3. Implementation — Worked Examples

Install the baseline stack used throughout this section:

```bash
pip install "fastapi[standard]" uvicorn[standard] pydantic-settings \
    sqlalchemy[asyncio] asyncpg aiosqlite redis httpx \
    python-jose[cryptography] passlib[bcrypt] python-multipart \
    slowapi prometheus-fastapi-instrumentator
```

### 3.1 HTTP methods, status codes, headers, REST CRUD

```python
# app/routers/items.py
from fastapi import APIRouter, HTTPException, Response, status
from pydantic import BaseModel

router = APIRouter(prefix="/items", tags=["items"])

class Item(BaseModel):
    id: int
    name: str
    price: float

_DB: dict[int, Item] = {}

@router.get("/", response_model=list[Item])
def list_items():
    return list(_DB.values())

@router.get("/{item_id}", response_model=Item)
def get_item(item_id: int):
    if item_id not in _DB:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")
    return _DB[item_id]

@router.post("/", response_model=Item, status_code=status.HTTP_201_CREATED)
def create_item(item: Item, response: Response):
    _DB[item.id] = item
    response.headers["Location"] = f"/items/{item.id}"
    return item

@router.put("/{item_id}", response_model=Item)
def replace_item(item_id: int, item: Item):
    _DB[item_id] = item
    return item

@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_item(item_id: int):
    _DB.pop(item_id, None)
    return None
```

This demonstrates REST semantics directly: `GET` is idempotent/safe, `POST` creates with `201 Created` + a `Location` header, `PUT` fully replaces, `DELETE` returns `204 No Content`. `HTTPException` is FastAPI's standard way to short-circuit with a proper status code and JSON `{"detail": "..."}` body.

### 3.2 Path/query params with validation, nested Pydantic models

```python
from typing import Annotated
from fastapi import FastAPI, Path, Query
from pydantic import BaseModel, Field

app = FastAPI()

class Address(BaseModel):
    city: str
    zip_code: str = Field(pattern=r"^\d{5}$")

class User(BaseModel):
    name: str = Field(min_length=1, max_length=50)
    age: int = Field(ge=0, le=130)
    address: Address | None = None

@app.get("/users/{user_id}")
def get_user(
    user_id: Annotated[int, Path(ge=1, description="Positive user ID")],
    q: Annotated[str | None, Query(max_length=20)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
):
    return {"user_id": user_id, "q": q, "limit": limit}

@app.post("/users")
def create_user(user: User):
    return user
```

`Path(ge=1)` and `Query(ge=1, le=100)` enforce numeric constraints at the validation layer — invalid values never reach your handler; FastAPI returns `422 Unprocessable Entity` with a structured error body automatically.

### 3.3 `field_validator` / `model_validator` (Pydantic v2)

```python
from pydantic import BaseModel, field_validator, model_validator

class SignupRequest(BaseModel):
    username: str
    password: str
    password_confirm: str

    @field_validator("username")
    @classmethod
    def username_alnum(cls, v: str) -> str:
        if not v.isalnum():
            raise ValueError("username must be alphanumeric")
        return v.lower()

    @model_validator(mode="after")
    def passwords_match(self) -> "SignupRequest":
        if self.password != self.password_confirm:
            raise ValueError("passwords do not match")
        return self
```

`field_validator` runs per-field (with `@classmethod`, as required in v2); `model_validator(mode="after")` runs once all fields are individually valid, giving you access to `self` for cross-field checks.

### 3.4 Response models, error-case schemas, JSON encoding of datetime/UUID

```python
import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

app = FastAPI()

class OrderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    created_at: datetime
    total: float | None = None

class ErrorOut(BaseModel):
    code: str
    message: str

@app.get(
    "/orders/{order_id}",
    response_model=OrderOut,
    response_model_exclude_none=True,
    responses={404: {"model": ErrorOut}},
)
def get_order(order_id: uuid.UUID):
    if str(order_id) == "00000000-0000-0000-0000-000000000000":
        raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": "no such order"})
    return OrderOut(id=order_id, created_at=datetime.utcnow(), total=None)
```

Pydantic v2 natively serializes `uuid.UUID` and `datetime` to JSON-correct strings (ISO-8601, hex UUID) with no custom encoder needed — `model_dump(mode="json")` or FastAPI's response serializer handles it. `response_model_exclude_none=True` strips `total: null` from the wire payload. The `responses={404: {"model": ErrorOut}}` entry documents the error shape in OpenAPI without affecting runtime behavior.

### 3.5 Dependency injection: DB session, reusable auth, nested dependencies

```python
from typing import Annotated, AsyncGenerator
from fastapi import Depends, FastAPI, HTTPException, Header
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

app = FastAPI()
engine = create_async_engine("postgresql+asyncpg://user:pass@localhost/db", pool_size=10, max_overflow=5)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

# yield-dependency: setup before yield, teardown after (even on exception)
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

DbDep = Annotated[AsyncSession, Depends(get_db)]

async def get_api_key(x_api_key: Annotated[str | None, Header()] = None) -> str:
    if x_api_key != "expected-secret-key":
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

# nested dependency: depends on get_api_key, and is itself depended on by endpoints
async def get_current_tenant(api_key: Annotated[str, Depends(get_api_key)], db: DbDep) -> str:
    # look up tenant by api_key in db...
    return "tenant-123"

@app.get("/me")
async def read_me(tenant: Annotated[str, Depends(get_current_tenant)]):
    return {"tenant": tenant}
```

`Depends()` resolution is cached **per request** by default — if two different parameters depend on `get_db`, FastAPI resolves it once and reuses the result within that single request (unless you pass `Depends(fn, use_cache=False)`). Yield-dependencies are the canonical pattern for anything needing cleanup (DB sessions, file handles, locks): code before `yield` runs on entry, code after `yield` runs on exit, and exceptions raised in the endpoint propagate into the `try/except` around the `yield`.

### 3.6 Custom middleware: timing + logging

```python
import time
import uuid
import logging
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger("api")

class TimingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        return response

class RequestIdLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        logger.info("request_start", extra={"request_id": request_id, "path": request.url.path})
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info("request_end", extra={"request_id": request_id, "status": response.status_code})
        return response

# app.add_middleware(RequestIdLoggingMiddleware)
# app.add_middleware(TimingMiddleware)
```

Middleware order matters: the **last** `add_middleware()` call is the **outermost** layer (runs first on request, last on response).

### 3.7 Exception handling

```python
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

class InsufficientCreditsError(Exception):
    def __init__(self, user_id: str, needed: int, available: int):
        self.user_id, self.needed, self.available = user_id, needed, available

@app.exception_handler(InsufficientCreditsError)
async def credits_exception_handler(request: Request, exc: InsufficientCreditsError):
    return JSONResponse(
        status_code=402,
        content={
            "error": "insufficient_credits",
            "user_id": exc.user_id,
            "needed": exc.needed,
            "available": exc.available,
        },
    )

@app.get("/charge/{user_id}")
async def charge(user_id: str):
    raise InsufficientCreditsError(user_id, needed=100, available=20)
```

Custom exception classes + `@app.exception_handler` keep business-logic error signaling out of your endpoint code (no `if/else` HTTPException sprinkled everywhere) while still producing a precise HTTP response.

### 3.8 OpenAPI/Swagger customization

```python
from fastapi import FastAPI, Body

app = FastAPI(
    title="LLM Platform API",
    description="Internal API for LLM-backed services",
    version="1.3.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

@app.post("/summarize", tags=["llm"], summary="Summarize text")
async def summarize(
    text: str = Body(..., examples=["The quick brown fox jumps over the lazy dog."]),
):
    return {"summary": text[:20] + "..."}
```

`tags` group endpoints in the Swagger UI sidebar; `examples=` on `Body`/`Field` populate the "Try it out" default value in `/docs`, which is invaluable when other teams are integrating against your LLM endpoints.

### 3.9 Async endpoint calling async DB + async HTTP

```python
import httpx
from fastapi import FastAPI

app = FastAPI()

@app.get("/weather-proxy/{city}")
async def weather_proxy(city: str):
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"https://api.example.com/weather/{city}")
        resp.raise_for_status()
        return resp.json()
```

Because `httpx.AsyncClient.get` is truly async (non-blocking socket I/O under the hood), the event loop is free to serve other requests while this one waits on the network — this is the pattern to use for calling out to LLM provider APIs too.

### 3.10 Background tasks

```python
from fastapi import BackgroundTasks, FastAPI

app = FastAPI()

def send_notification(email: str, message: str):
    # blocking call (e.g. SMTP) — fine here, runs after response is sent
    print(f"Sending email to {email}: {message}")

@app.post("/orders/{order_id}/complete")
async def complete_order(order_id: str, email: str, background_tasks: BackgroundTasks):
    background_tasks.add_task(send_notification, email, f"Order {order_id} complete!")
    return {"status": "completed"}  # response returns immediately; task runs after
```

`BackgroundTasks` runs *after* the HTTP response has been sent to the client, in the same process — good for fire-and-forget side effects (notifications, cache invalidation, audit logging) that shouldn't delay the response. It is **not** a durable queue — for guaranteed delivery use Celery/RQ/an actual message broker.

### 3.11 Streaming responses (file/content) and SSE (LLM token streaming)

```python
import asyncio
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

def iter_large_file():
    with open("large_report.csv", "rb") as f:
        while chunk := f.read(64 * 1024):
            yield chunk

@app.get("/download/report")
def download_report():
    return StreamingResponse(iter_large_file(), media_type="text/csv")

async def fake_llm_token_stream(prompt: str):
    tokens = ["The ", "quick ", "brown ", "fox ", "jumps."]
    for token in tokens:
        await asyncio.sleep(0.2)  # simulate model latency per token
        payload = {"token": token}
        yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"

@app.get("/chat/stream")
async def chat_stream(prompt: str):
    return StreamingResponse(fake_llm_token_stream(prompt), media_type="text/event-stream")
```

`text/event-stream` with the `data: <json>\n\n` framing is the SSE wire format; browsers' `EventSource` API (and most LLM frontend libraries) parse this natively. This is literally how OpenAI/Anthropic-compatible streaming chat endpoints are implemented.

### 3.12 WebSockets

```python
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI()

@app.websocket("/ws/chat")
async def chat_echo(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_text(f"echo: {data}")
    except WebSocketDisconnect:
        print("client disconnected")
```

WebSockets are full-duplex and better suited than SSE when the client also needs to send mid-stream messages (e.g., a user interrupting/cancelling an in-progress generation).

### 3.13 File uploads with validation

```python
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI()
MAX_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_TYPES = {"application/pdf", "text/plain"}

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported type: {file.content_type}")
    contents = await file.read()
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="File too large")
    dest = f"./uploads/{file.filename}"
    with open(dest, "wb") as f:
        f.write(contents)
    return {"filename": file.filename, "size": len(contents), "status": "stored"}
```

### 3.14 Pagination: offset-based and cursor-based

```python
from fastapi import FastAPI, Query
from typing import Annotated

app = FastAPI()
ITEMS = [{"id": i, "name": f"item-{i}"} for i in range(1, 501)]

@app.get("/items/offset")
def list_offset(offset: Annotated[int, Query(ge=0)] = 0, limit: Annotated[int, Query(ge=1, le=100)] = 20):
    return {"items": ITEMS[offset: offset + limit], "offset": offset, "limit": limit, "total": len(ITEMS)}

@app.get("/items/cursor")
def list_cursor(cursor: int = 0, limit: Annotated[int, Query(ge=1, le=100)] = 20):
    page = [item for item in ITEMS if item["id"] > cursor][:limit]
    next_cursor = page[-1]["id"] if page else None
    return {"items": page, "next_cursor": next_cursor}
```

Offset pagination is simple but degrades on large tables (`OFFSET 100000` still scans 100000 rows) and is unstable under concurrent inserts. Cursor pagination (keyed off a monotonic/indexed column like `id` or `created_at`) is O(1) per page and stable — preferred for large or frequently-mutated datasets.

### 3.15 Rate limiting (slowapi, Redis-backed)

```python
from fastapi import FastAPI, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address, storage_uri="redis://localhost:6379")
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.get("/search")
@limiter.limit("10/minute")
async def search(request: Request, q: str):
    return {"results": [], "q": q}
```

A hand-rolled Redis token-bucket alternative, useful when you need per-API-key (not per-IP) limits:

```python
import time
import redis.asyncio as redis
from fastapi import Depends, FastAPI, HTTPException, Header

app = FastAPI()
r = redis.Redis(host="localhost", port=6379, decode_responses=True)

async def token_bucket_limiter(x_api_key: str = Header(...), capacity: int = 20, refill_per_sec: float = 0.5):
    key = f"bucket:{x_api_key}"
    now = time.time()
    data = await r.hgetall(key)
    tokens = float(data.get("tokens", capacity))
    last = float(data.get("ts", now))
    tokens = min(capacity, tokens + (now - last) * refill_per_sec)
    if tokens < 1:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    tokens -= 1
    await r.hset(key, mapping={"tokens": tokens, "ts": now})
    await r.expire(key, 3600)

@app.get("/protected", dependencies=[Depends(token_bucket_limiter)])
async def protected_route():
    return {"ok": True}
```

### 3.16 Caching with Redis

```python
import json
import redis.asyncio as redis
from fastapi import FastAPI

app = FastAPI()
r = redis.Redis(host="localhost", port=6379, decode_responses=True)

@app.get("/expensive-report/{report_id}")
async def expensive_report(report_id: str):
    cache_key = f"report:{report_id}"
    cached = await r.get(cache_key)
    if cached:
        return json.loads(cached)
    # simulate expensive computation
    result = {"report_id": report_id, "data": [i**2 for i in range(1000)]}
    await r.set(cache_key, json.dumps(result), ex=300)  # 5 min TTL
    return result
```

### 3.17 API versioning: URL-path and header-based

```python
from fastapi import FastAPI, APIRouter, Header, HTTPException

app = FastAPI()

v1 = APIRouter(prefix="/api/v1")
v2 = APIRouter(prefix="/api/v2")

@v1.get("/users/{user_id}")
def get_user_v1(user_id: int):
    return {"id": user_id, "name": "Jane"}  # legacy shape

@v2.get("/users/{user_id}")
def get_user_v2(user_id: int):
    return {"id": user_id, "full_name": "Jane Doe", "roles": ["admin"]}  # new shape

app.include_router(v1)
app.include_router(v2)

# Header-based alternative (single route, version selected via header)
@app.get("/users/{user_id}/header-versioned")
def get_user_header_versioned(user_id: int, api_version: str = Header(default="1")):
    if api_version == "2":
        return {"id": user_id, "full_name": "Jane Doe", "roles": ["admin"]}
    elif api_version == "1":
        return {"id": user_id, "name": "Jane"}
    raise HTTPException(status_code=400, detail="Unsupported API-Version header")
```

URL-path versioning (`/api/v1/...`) is explicit, cache-friendly, and visible in logs/docs — the default choice for public APIs. Header-based versioning keeps URLs stable but is harder to browse/test/cache and requires every client to remember to send the header — better suited for tightly-coupled internal services.

### 3.18 OAuth2 password flow + JWT + password hashing

```python
# app/auth.py
from datetime import datetime, timedelta, timezone
from typing import Annotated
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

SECRET_KEY = "change-me-use-env-var"  # see 3.20 for proper secrets handling
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
app = FastAPI()

FAKE_USERS_DB = {
    "alice": {"username": "alice", "hashed_password": pwd_context.hash("wonderland"), "disabled": False}
}

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: str | None = None

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]):
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if username is None:
            raise credentials_exc
    except JWTError:
        raise credentials_exc
    user = FAKE_USERS_DB.get(username)
    if user is None:
        raise credentials_exc
    return user

@app.post("/token", response_model=Token)
async def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]):
    user = FAKE_USERS_DB.get(form_data.username)
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_access_token({"sub": user["username"]})
    return Token(access_token=token, token_type="bearer")

@app.get("/users/me")
async def read_users_me(current_user: Annotated[dict, Depends(get_current_user)]):
    return {"username": current_user["username"]}
```

This is the canonical **authn** (authentication — who are you, proven by a valid JWT) implementation. **authz** (authorization — what are you allowed to do) is a separate concern layered on top, typically via a role/scope check in a dependency:

```python
def require_role(required_role: str):
    async def checker(current_user: Annotated[dict, Depends(get_current_user)]):
        if required_role not in current_user.get("roles", []):
            raise HTTPException(status_code=403, detail="Forbidden: insufficient role")
        return current_user
    return checker

@app.delete("/admin/users/{user_id}", dependencies=[Depends(require_role("admin"))])
async def delete_user(user_id: str):
    return {"deleted": user_id}
```

### 3.19 API key authentication (header-based)

```python
from fastapi import FastAPI, Security, HTTPException, status
from fastapi.security import APIKeyHeader

app = FastAPI()
api_key_header = APIKeyHeader(name="X-API-Key")
VALID_KEYS = {"sk-live-abc123"}

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key not in VALID_KEYS:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
    return api_key

@app.get("/internal/stats", dependencies=[Security(verify_api_key)])
async def internal_stats():
    return {"active_users": 42}
```

### 3.20 CORS

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://app.example.com"],  # never "*" with credentials in prod
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
```

### 3.21 Secrets management with `pydantic-settings`

```python
# app/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
    database_url: str
    redis_url: str = "redis://localhost:6379"
    jwt_secret_key: str
    openai_api_key: str

settings = Settings()  # raises ValidationError at startup if required vars are missing
```

```bash
# .env (never committed; add to .gitignore)
DATABASE_URL=postgresql+asyncpg://user:pass@localhost/db
JWT_SECRET_KEY=generate-with-openssl-rand-hex-32
OPENAI_API_KEY=sk-...
```

Never hardcode secrets in source. `BaseSettings` fails fast at process startup (not at first request) if a required secret is missing, which is exactly the behavior you want in CI/CD.

### 3.22 SQLAlchemy 2.0 async ORM: model, session, CRUD

```python
# app/db.py
from sqlalchemy import String
from sqlalchemy.ext.asyncio import AsyncAttrs, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(AsyncAttrs, DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True)

engine = create_async_engine(
    "postgresql+asyncpg://user:pass@localhost/db",
    pool_size=10,          # steady-state connections per worker process
    max_overflow=5,        # burst capacity above pool_size
    pool_timeout=30,       # seconds to wait for a free connection before erroring
    pool_recycle=1800,     # recycle connections every 30 min (avoids stale TCP conns)
)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)
```

```python
# app/routers/users.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db import SessionLocal, User

router = APIRouter(prefix="/users", tags=["users"])

async def get_db():
    async with SessionLocal() as session:
        yield session

@router.post("/")
async def create_user(email: str, db: AsyncSession = Depends(get_db)):
    user = User(email=email)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return {"id": user.id, "email": user.email}

@router.get("/{user_id}")
async def get_user(user_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": user.id, "email": user.email}
```

### 3.23 Structured logging with request IDs

```python
import logging
import sys
from pythonjsonlogger import jsonlogger  # pip install python-json-logger

def configure_logging():
    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(request_id)s"
    )
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
```

Combined with the `RequestIdLoggingMiddleware` from 3.6, every log line in a request's lifecycle can be correlated by `request_id` — essential for debugging a specific user's LLM request across multiple log statements in a high-concurrency service.

### 3.24 Health checks

```python
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from app.db import engine
import redis.asyncio as redis

app = FastAPI()
r = redis.Redis(host="localhost", port=6379)

@app.get("/healthz")
async def healthz():
    # liveness: is the process itself alive? no external deps checked
    return {"status": "alive"}

@app.get("/readyz")
async def readyz():
    # readiness: can this instance actually serve traffic?
    checks = {}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:
        checks["database"] = f"error: {e}"
    try:
        await r.ping()
        checks["redis"] = "ok"
    except Exception as e:
        checks["redis"] = f"error: {e}"
    healthy = all(v == "ok" for v in checks.values())
    status_code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=status_code, content=checks)
```

### 3.25 Docker deployment

```dockerfile
FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### 3.26 Load testing: locust

```bash
pip install locust
locust -f locustfile.py --host http://localhost:8000 --users 200 --spawn-rate 20 --run-time 2m --headless
```

```python
# locustfile.py
from locust import HttpUser, task, between

class ApiUser(HttpUser):
    wait_time = between(0.1, 1)

    @task(3)
    def list_items(self):
        self.client.get("/items/")

    @task(1)
    def create_item(self):
        self.client.post("/items/", json={"id": 1, "name": "widget", "price": 9.99})
```

An equivalent quick one-off with `hey` (no Python script needed): `hey -z 30s -c 50 http://localhost:8000/items/`.

## 4. Performance

**Sync vs async, concretely.** For a purely I/O-bound endpoint (e.g., `await asyncpg_conn.fetch(...)` taking ~5ms), a single `async def` uvicorn worker can sustain several thousand requests/sec because the event loop overlaps the wait time of many requests. A `def` endpoint doing the equivalent blocking `psycopg2` call is bound by the threadpool size (`AnyIO`'s default capacity limiter is 40 threads) — beyond ~40 concurrent blocking calls, requests queue waiting for a free thread. In benchmarks on a 4-core box, a correctly-written async endpoint typically handles **3-5x** the throughput of the equivalent sync-blocking-in-async-def anti-pattern (where someone mistakenly calls a blocking library inside `async def`), because that anti-pattern serializes *all* requests on the single event loop thread.

**Threadpool tuning.** If you have many sync dependencies/endpoints, raise the limiter: `anyio.to_thread.current_default_thread_limiter().total_tokens = 100` at startup (the limiter is shared process-wide, not per-request). Don't over-raise it — each thread has real OS memory/scheduling cost; size it to your actual blocking-call concurrency need.

**Uvicorn worker count.** Each uvicorn worker is a separate OS process running its own event loop (and GIL), so CPU-bound work parallelizes across workers but not within one. Standard guidance: `workers = (2 * num_cores) + 1` for mixed I/O/CPU workloads, or simply `workers = num_cores` when the workload is almost purely async I/O-bound (since one event loop per core already saturates I/O concurrency, and extra workers just add memory overhead without extra throughput). Always benchmark — for an LLM-proxy service that's 95% waiting on upstream HTTP calls, even `workers = num_cores` is often overprovisioned; 2-4 workers behind a load balancer across multiple pods is usually plenty.

**gunicorn + uvicorn workers:**

```bash
gunicorn app.main:app -k uvicorn.workers.UvicornWorker --workers 5 --bind 0.0.0.0:8000 --timeout 60
```

Gunicorn supervises/restarts uvicorn worker processes (health, graceful reload, crash recovery) — recommended over bare `uvicorn --workers N` for production because gunicorn's process management is more battle-tested.

**Connection pool sizing.** Rule of thumb: `pool_size * num_worker_processes <= max_connections_your_db_allows * 0.8` (leave headroom for migrations/admin tools). For Postgres with `max_connections=100` and 5 uvicorn workers, a `pool_size=10, max_overflow=5` per worker (worst case 15*5=75) stays under budget. Undersized pools cause request queuing/timeouts under load; oversized pools can exhaust the DB's connection limit and cause *other* services to fail to connect.

**Profiling with py-spy.** `py-spy top --pid <uvicorn_pid>` shows a live, low-overhead flame-graph-style view of where CPU time goes without needing to instrument code — invaluable for finding an accidental synchronous call hiding inside an `async def` (it shows up as the event-loop thread stuck in native/blocking code). `py-spy record -o profile.svg --pid <pid> --duration 30` captures a flamegraph over a load-test window.

**Realistic expectations.** A well-written async FastAPI service doing lightweight JSON CRUD against a local/low-latency Postgres typically sustains **2,000-8,000 req/sec per core** depending on payload size and serialization cost (Pydantic v2's Rust core serialization is ~5-20x faster than v1's pure-Python validator, which is a major reason to be on v2). Payload size matters linearly — serializing a 500-field nested model costs meaningfully more CPU than a flat 5-field one; for very hot paths, consider `response_model=None` + manually returning a pre-serialized `ORJSONResponse` to skip redundant validation when you trust the data. CPU-bound work (e.g., local embedding computation, image processing) does **not** benefit from async at all — it blocks the event loop in `async def` and only parallelizes via extra processes/workers or by offloading into a process pool (`concurrent.futures.ProcessPoolExecutor` via `loop.run_in_executor`).

## 5. Production

**Multi-stage Dockerfile:**

```dockerfile
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --target=/deps -r requirements.txt

FROM python:3.12-slim
WORKDIR /app
RUN useradd --no-create-home --uid 1000 appuser
COPY --from=builder /deps /usr/local/lib/python3.12/site-packages
COPY app ./app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1
CMD ["gunicorn", "app.main:app", "-k", "uvicorn.workers.UvicornWorker", "--workers", "4", "--bind", "0.0.0.0:8000"]
```

**docker-compose.yml (FastAPI + Postgres + Redis):**

```yaml
version: "3.9"
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      DATABASE_URL: postgresql+asyncpg://postgres:postgres@db:5432/appdb
      REDIS_URL: redis://cache:6379
    depends_on:
      db: {condition: service_healthy}
      cache: {condition: service_started}
  db:
    image: postgres:16-alpine
    environment:
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: appdb
    volumes: ["pgdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 5s
      retries: 5
  cache:
    image: redis:7-alpine
volumes:
  pgdata:
```

**Kubernetes readiness/liveness probes:**

```yaml
livenessProbe:
  httpGet: {path: /healthz, port: 8000}
  initialDelaySeconds: 5
  periodSeconds: 10
readinessProbe:
  httpGet: {path: /readyz, port: 8000}
  initialDelaySeconds: 5
  periodSeconds: 5
  failureThreshold: 3
```

Liveness restarts the pod if it fails (process is wedged); readiness only pulls the pod out of the load-balancer rotation (temporary dependency outage) without restarting it — using `/healthz` for liveness and `/readyz` for readiness (as defined in 3.24) avoids a restart loop just because the database had a brief blip.

**GitHub Actions CI/CD:**

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install -r requirements.txt -r requirements-dev.txt
      - run: pytest --maxfail=1 -q
      - run: pip-audit  # dependency vulnerability scan
  build-and-push:
    needs: test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: docker/login-action@v3
        with: {registry: ghcr.io, username: "${{ github.actor }}", password: "${{ secrets.GITHUB_TOKEN }}"}
      - uses: docker/build-push-action@v5
        with: {push: true, tags: "ghcr.io/org/api:${{ github.sha }}"}
```

**Security checklist:** lock `CORSMiddleware.allow_origins` to explicit domains (never `"*"` with `allow_credentials=True`); apply rate limiting (3.15) on every public/auth-adjacent endpoint; load all secrets via `pydantic-settings`/env vars, never in source or Docker image layers; run `pip-audit`/`safety`/Dependabot in CI for known-CVE dependencies; terminate TLS at the ingress/proxy (nginx, ALB, or a Kubernetes Ingress) rather than in uvicorn itself; run containers as a non-root user (see Dockerfile above); set `max_request_size`/body-size limits at the proxy layer to prevent oversized-payload DoS.

**Monitoring.** Expose Prometheus metrics with one line: `from prometheus_fastapi_instrumentator import Instrumentator; Instrumentator().instrument(app).expose(app)` — this gives you request count/latency histograms per route/status code out of the box, scrapeable at `/metrics`. Emit structured JSON logs to stdout (3.23) so your log aggregator (Loki/ELK/Datadog) can index by `request_id`, `status`, `path`. For distributed tracing across the API -> DB -> LLM-provider-call chain, instrument with OpenTelemetry (`opentelemetry-instrumentation-fastapi`) to get span-level timing per request, which is essential once you have more than one service in the call chain.

**Troubleshooting commands:**

```bash
# tail uvicorn/gunicorn logs in a running container
docker logs -f --tail=200 <container_id>

# confirm the app is actually listening and healthy
curl -sv http://localhost:8000/healthz
curl -sv http://localhost:8000/readyz

# 502s behind nginx: check nginx error log for upstream timeouts
tail -f /var/log/nginx/error.log | grep -i upstream

# confirm uvicorn worker isn't wedged (CPU pegged / blocked event loop)
py-spy dump --pid <uvicorn_worker_pid>
```

A `502 Bad Gateway` behind nginx almost always means either (a) the upstream uvicorn process crashed/restarted mid-request, or (b) the upstream didn't respond within nginx's `proxy_read_timeout` (often because the event loop is blocked by a synchronous call) — check `py-spy dump` first to rule out (b) before assuming a crash.

## 6. Trade-offs

| Dimension | FastAPI | Flask | Django REST Framework | Node/Express | NestJS |
|---|---|---|---|---|---|
| Async support | Native (ASGI, async/await first-class) | Bolted-on, limited (WSGI-based) | Partial (Django 3.1+ async views, ORM still mostly sync) | Native (Node event loop) | Native (built on Node) |
| Raw performance | Very high (near Starlette/Node tier) | Moderate (sync, thread/process bound) | Moderate-low (heavier framework overhead) | Very high | High (more overhead than raw Express) |
| Validation | Built-in (Pydantic, from type hints) | Manual / Marshmallow add-on | Built-in (DRF serializers, verbose) | Manual / Zod, Joi, Yup add-ons | Built-in (class-validator, decorators) |
| OpenAPI generation | Automatic, zero config | Manual (flask-smorest, apispec) | Manual (drf-spectacular) | Manual (swagger-jsdoc) | Automatic (via decorators) |
| Ecosystem maturity | Young but very active, huge adoption | Very mature, huge ecosystem | Very mature, huge Django ecosystem | Extremely mature | Mature, Angular-inspired |
| Learning curve | Low-moderate (type hints + decorators) | Very low | Moderate-high (Django conventions) | Low | Moderate-high (DI, decorators, modules) |
| Best use cases | AI/LLM APIs, microservices, high-concurrency I/O APIs | Small apps, prototypes, simple sync APIs | Content-heavy apps already on Django, admin-heavy CRUD | Real-time apps, same-language full stack with frontend | Large enterprise Node apps needing structure |

**When FastAPI is the right choice:** building AI/LLM-serving APIs (streaming token responses, high-concurrency calls to inference backends, auto-generated docs for fast-moving internal contracts), greenfield microservices where type-safety and validation reduce bugs, any service where I/O-bound concurrency (DB, HTTP, LLM calls) dominates and you want async without hand-rolling it.

**When it isn't:** you already have a mature Django monolith with admin panels, auth, and ORM migrations deeply embedded — rewriting onto FastAPI just for a few new endpoints isn't worth it (add DRF or a FastAPI sidecar instead); your team's existing stack and hiring pool is Node/TypeScript and the API needs to share code/types with a Node frontend; the workload is genuinely CPU-bound (heavy local computation) where async buys you nothing and a simpler sync framework with a process pool is equally effective and simpler to reason about.

## Practical Projects (fully worked)

### Project 1: LLM Chat API

```python
# project1_chat_api.py
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="LLM Chat API")

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=4096)

class ChatResponse(BaseModel):
    reply: str
    model: str
    prompt_tokens: int
    completion_tokens: int

def mock_llm_call(messages: list[ChatMessage], temperature: float, max_tokens: int) -> str:
    last_user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return f"(mock reply, temp={temperature}) You said: {last_user_msg[:100]}"

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    reply = mock_llm_call(req.messages, req.temperature, req.max_tokens)
    prompt_tokens = sum(len(m.content.split()) for m in req.messages)
    return ChatResponse(
        reply=reply,
        model="mock-llm-v1",
        prompt_tokens=prompt_tokens,
        completion_tokens=len(reply.split()),
    )
```

Run: `uvicorn project1_chat_api:app --reload` then `curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello!"}]}'`. Swap `mock_llm_call` for a real `openai.AsyncOpenAI().chat.completions.create(...)` await call (and change the endpoint to `async def`) to go live.

### Project 2: Streaming token endpoint (SSE)

```python
# project2_streaming.py
import asyncio
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()

class StreamRequest(BaseModel):
    prompt: str

async def token_generator(prompt: str):
    fake_response = f"Here is a response to: {prompt}".split()
    for i, word in enumerate(fake_response):
        await asyncio.sleep(0.15)
        done = i == len(fake_response) - 1
        yield f"data: {json.dumps({'token': word + ' ', 'done': done})}\n\n"

@app.post("/chat/stream")
async def chat_stream(req: StreamRequest):
    return StreamingResponse(token_generator(req.prompt), media_type="text/event-stream")
```

Test with: `curl -N -X POST localhost:8000/chat/stream -H "Content-Type: application/json" -d '{"prompt":"tell me a joke"}'` — the `-N` disables curl's output buffering so you see tokens arrive incrementally.

### Project 3: Full OAuth2 + JWT auth flow

Use the complete code from section 3.18 as `project3_auth.py` directly — it already implements `/token` (login, returns JWT) and `/users/me` (protected, requires JWT). Walkthrough:

```bash
# 1. get a token
curl -X POST localhost:8000/token -d "username=alice&password=wonderland"
# -> {"access_token": "eyJ...", "token_type": "bearer"}

# 2. call protected endpoint with it
curl localhost:8000/users/me -H "Authorization: Bearer eyJ..."
# -> {"username": "alice"}

# 3. without/with a bad token -> 401
curl -i localhost:8000/users/me
```

Passwords are never stored or compared in plaintext (`pwd_context.hash`/`verify` use bcrypt with a per-password salt); the JWT itself carries `sub` (subject = username) and `exp` (expiry), so `get_current_user` can validate statelessly without a DB round-trip for every request.

### Project 4: Document upload API with processing status

```python
# project4_upload.py
import uuid
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel

app = FastAPI()
MAX_SIZE = 10 * 1024 * 1024
ALLOWED_TYPES = {"application/pdf", "text/plain", "text/markdown"}
JOBS: dict[str, dict] = {}

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    uploaded_at: datetime

def process_document(document_id: str):
    # simulate OCR/parsing/embedding generation
    JOBS[document_id]["status"] = "processed"
    JOBS[document_id]["chunks"] = 12

@app.post("/documents", response_model=UploadResponse, status_code=201)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {file.content_type}")
    contents = await file.read()
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 10MB limit")
    document_id = str(uuid.uuid4())
    JOBS[document_id] = {
        "filename": file.filename,
        "status": "queued",
        "uploaded_at": datetime.utcnow(),
    }
    background_tasks.add_task(process_document, document_id)
    return UploadResponse(
        document_id=document_id,
        filename=file.filename,
        status="queued",
        uploaded_at=JOBS[document_id]["uploaded_at"],
    )

@app.get("/documents/{document_id}/status")
def get_status(document_id: str):
    job = JOBS.get(document_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document_id": document_id, **job}
```

### Project 5: Rate limiting + caching combined

```python
# project5_rate_cache.py
import json
import time
from fastapi import Depends, FastAPI, Header, HTTPException
import redis.asyncio as redis

app = FastAPI()
r = redis.Redis(host="localhost", port=6379, decode_responses=True)

async def rate_limit(x_api_key: str = Header(...), limit: int = 30, window_sec: int = 60):
    bucket_key = f"rl:{x_api_key}:{int(time.time() // window_sec)}"
    count = await r.incr(bucket_key)
    if count == 1:
        await r.expire(bucket_key, window_sec)
    if count > limit:
        raise HTTPException(status_code=429, detail="Too many requests")

@app.get("/catalog/{category}", dependencies=[Depends(rate_limit)])
async def get_catalog(category: str):
    cache_key = f"catalog:{category}"
    cached = await r.get(cache_key)
    if cached:
        return {"source": "cache", **json.loads(cached)}
    # simulate expensive catalog lookup
    result = {"category": category, "items": [f"{category}-item-{i}" for i in range(5)]}
    await r.set(cache_key, json.dumps(result), ex=60)
    return {"source": "computed", **result}
```

This combines a fixed-window Redis rate limiter (per API key, per 60s window) as a `Depends()` guard with a Redis-cached response — exactly the pattern used in front of expensive or externally-rate-limited resources (including LLM provider calls, where you want to both protect your own budget and shield the upstream from repeated identical calls).

## Interview Q&A (with real answers)

**1. Explain the full request lifecycle in FastAPI.**

A request arrives at the ASGI server (uvicorn), which parses the raw HTTP bytes into an ASGI `scope`/`receive`/`send` triplet and invokes the Starlette application callable. The application runs the request through the middleware stack in order (outermost-registered middleware first), where each middleware can inspect/modify the request, short-circuit with its own response (e.g., CORS preflight), or call `await call_next(request)` to continue inward. After middleware, Starlette's router matches the request's method + path against registered routes (including path converters like `{item_id:int}`). Once a route matches, FastAPI resolves its dependency graph: it walks all `Depends()` parameters (and their own nested `Depends()`), executing each — async dependencies run on the event loop, sync dependencies run in a threadpool — and caching each unique dependency's result for the duration of the request. In parallel with/after dependency resolution, FastAPI validates and coerces path, query, header, cookie, and body parameters against the function's type hints using Pydantic; any failure raises `RequestValidationError`, which FastAPI's default exception handler turns into a `422` response with a structured error list. If validation passes, the endpoint function itself executes (async on the loop, sync in a thread). Its return value is matched against `response_model` (if declared) — extra fields are stripped, defaults filled in, `exclude_none`/`exclude_unset` applied — then serialized to JSON (Pydantic v2's fast core, or `ORJSONResponse` if configured). The resulting `Response` object travels back out through the middleware stack (each layer's post-`call_next` code runs, e.g., adding headers, logging status/duration), and finally the ASGI server writes the HTTP response bytes to the socket.

**2. Explain dependency injection in FastAPI — `Depends()`, per-request caching, sub-dependencies, yield-dependencies.**

`Depends(callable)` tells FastAPI "before running this endpoint, call this function (which may itself declare parameters, including its own `Depends()`), and inject its return value as this parameter." FastAPI builds this into a full dependency graph and resolves it via topological execution order, so a dependency can depend on other dependencies arbitrarily deep (sub-dependencies) — e.g., `get_current_user` depends on `oauth2_scheme` which extracts the bearer token, and `get_current_active_user` depends on `get_current_user` plus an "is not disabled" check. Within a single request, FastAPI caches each dependency's result the first time it's resolved and reuses that cached value for every other parameter in that same request that also needs it — so if both your auth dependency and your logging dependency need `get_db`, the DB session is created exactly once per request, not twice (`use_cache=False` on `Depends()` opts a specific usage out of this). Dependencies declared via a generator function (`def dep(): ... yield value ... # cleanup`) are "yield-dependencies": FastAPI runs everything before `yield` as setup, injects the yielded value, runs the endpoint, and then — regardless of whether the endpoint raised an exception — resumes the generator after `yield` to run teardown code (typically wrapped in `try/except/finally` for commit/rollback/close semantics). This is the standard mechanism for DB sessions, file handles, and any other resource needing guaranteed cleanup, and it composes: a yield-dependency can itself depend on another yield-dependency, and FastAPI manages the full nested teardown order correctly (reverse of setup order, like a context manager stack).

**3. Async vs sync endpoints — when does FastAPI run which, and what's the implication for blocking calls?**

If you declare an endpoint (or a dependency) with `async def`, FastAPI assumes it is non-blocking and runs it directly on the single-threaded event loop alongside every other concurrent request's coroutines. If you declare it with plain `def`, FastAPI assumes it *might* block and automatically offloads its execution to a worker thread in a threadpool (via AnyIO's `to_thread.run_sync`), so it doesn't stall the event loop even if it does something blocking — at the cost of thread-switching overhead and a bounded concurrency ceiling (the threadpool's size). The critical implication: if you write `async def endpoint(): time.sleep(5)` or call a synchronous driver (`requests.get`, `psycopg2`, blocking file I/O) directly inside an `async def` without wrapping it, you block the *entire* event loop for that duration — every other concurrent request on that process (not just this one) stalls, because there's only one event loop thread per process. The fix is either: (a) use a genuinely async-native library (`httpx.AsyncClient`, `asyncpg`, `aioredis`) and truly `await` it, (b) declare the endpoint as plain `def` so FastAPI threads it off automatically, or (c) explicitly offload a specific blocking call with `await anyio.to_thread.run_sync(blocking_fn)` from inside an otherwise-async endpoint. The decision isn't "async is always faster" — it's "async for genuinely non-blocking I/O, sync-in-threadpool for blocking calls you can't avoid, and never blocking calls inside `async def` directly."

**4. How would you design a FastAPI service to handle 1000 concurrent requests?**

First, make every I/O operation in the hot path genuinely async: async DB driver (`asyncpg`/SQLAlchemy async engine), async HTTP client (`httpx.AsyncClient`) for any upstream calls, async Redis client — this lets a single event loop multiplex thousands of in-flight requests because they're mostly just *waiting*, not consuming CPU. Second, size connection pools correctly: a DB pool that's too small becomes the actual bottleneck even if the app layer can handle 1000 concurrent requests — size `pool_size + max_overflow` per worker such that `(pool_size+max_overflow) * num_workers` stays safely under the DB's `max_connections`, and do the same for any downstream HTTP service's connection limits. Third, run multiple worker processes (gunicorn + uvicorn workers, sized per the CPU-core formula from section 4) so you get both event-loop-level concurrency within each process and multi-core parallelism across processes — then put a load balancer (nginx, an ALB, or a Kubernetes Service) in front to distribute requests across multiple pod/replica instances horizontally, which is how you actually scale past what a single machine's cores can provide. Fourth, audit for any accidental blocking call sitting inside `async def` code (the single most common way a service collapses under load despite "being async") — profile with `py-spy` under load-test conditions to confirm the event loop isn't stalling. Fifth, add backpressure/protection: a rate limiter so one noisy client can't starve the other 999, and sensible per-call timeouts on every outbound dependency (DB, Redis, upstream APIs) so a slow dependency doesn't pile up unbounded in-flight requests and exhaust memory. Finally, cache aggressively (Redis) for any read-heavy, slowly-changing data so a chunk of those 1000 requests never reach the DB at all.

**5. How would you secure an AI-serving API?**

Authentication first: every request must prove identity via OAuth2/JWT (for user-facing clients) or API keys (for service-to-service/internal callers), validated via a `Depends()` guard on every route (or router-wide via `dependencies=[...]` on an `APIRouter`/`FastAPI` instance so you can't forget it on a new endpoint). Authorization next: role/scope checks (e.g., `require_role("admin")` pattern from 3.18) ensure an authenticated user can only hit the endpoints/data their role permits — critical for multi-tenant LLM platforms where tenant A must never see tenant B's conversation history. Rate limiting per identity (not just per IP) is essential specifically for LLM APIs because upstream inference cost scales directly with request volume — a per-API-key or per-user token-bucket limiter (section 3.15) protects both your infra budget and prevents one client from starving others; consider a *separate*, stricter limit on token/cost-weighted usage (not just request count) since a single request can vary wildly in LLM cost by `max_tokens`/prompt length. Input validation matters beyond just "does this match my Pydantic schema" — for prompt-accepting endpoints, enforce length limits (`max_length` on prompt fields) to bound cost and reduce the surface for prompt-injection-style abuse at the API boundary (full prompt-injection defense is a model/application-layer concern, but the API layer should still reject obviously-oversized or malformed payloads before they reach the model, and should never blindly concatenate untrusted user input into system-level prompts server-side without clear boundaries). Secrets (API keys to OpenAI/Anthropic/internal services, JWT signing keys) must load from environment/secret-manager via `pydantic-settings`, never hardcoded or logged. Logging needs explicit care: log request metadata (request ID, user ID, token counts, latency) but do **not** log raw prompt/response bodies by default, since those routinely contain PII or sensitive business content — if you need prompt logging for debugging, make it opt-in, redact/hash where possible, and apply retention limits. Finally, network-level protections — TLS termination at the proxy, CORS locked to known frontend origins, and putting the service behind a WAF/API gateway that can apply its own coarse-grained abuse detection — round out defense in depth above and beyond what the application code itself enforces.
