# Python — Programming Language

## 1. Fundamentals

Python is a dynamically typed, garbage-collected, interpreted (bytecode-compiled) general-purpose language created by Guido van Rossum and first released in 1991. Its defining design goal, codified in `import this` (the "Zen of Python"), is readability over cleverness: explicit is better than implicit, flat is better than nested, there should be one obvious way to do it. This is not just a style preference — it is why Python became the default language for data science, machine learning, scripting, and backend glue code. When a team needs to move from a research notebook to a working prototype in hours instead of weeks, Python's low ceremony (no mandatory type declarations, no compilation step, a REPL for immediate feedback) wins every time.

Python solves the "time to working code" problem at the cost of raw execution speed. It trades compile-time guarantees for runtime flexibility: you can monkey-patch classes, inspect and modify objects at runtime, and treat functions as first-class values passed around like any other data. This dynamism is what makes libraries like Pydantic, Django, and pytest possible — they rely on introspection, metaclasses, and decorators to generate huge amounts of functionality from small amounts of user code.

For an AI/FDE (Field/Forward Deployed Engineer) role, Python is the connective tissue of the entire stack: it is the language of PyTorch/TensorFlow training loops, the language of data pipelines (pandas, Polars, PySpark drivers), the language of API glue (FastAPI, Flask), the language of orchestration (Airflow, Prefect, LangChain), and the language customers expect you to read and modify live during a deployment. You are rarely writing Python because it's the fastest option — you're writing it because it lets you iterate against ambiguous, changing requirements faster than any statically typed alternative, and because the ecosystem of data/ML tooling is overwhelmingly Python-first.

The language ships as CPython (the reference implementation, C-based), but alternatives exist: PyPy (JIT-compiled, often 3-5x faster for pure Python loops), Jython (JVM), IronPython (.NET), and increasingly GraalPy. In production you will almost always be running CPython 3.10+, so this guide focuses there. Since 3.11, CPython got a "Faster CPython" initiative (specializing adaptive interpreter, zero-cost exceptions) that gave 10-60% speedups with no code changes; 3.12 continued this and introduced a per-interpreter GIL (PEP 684) and immortal objects; 3.13 introduced an experimental free-threaded build (no-GIL) and a basic JIT — know these exist because they change the performance conversation you'll have with customers running CPU-bound Python at scale.

Python's standard library philosophy is "batteries included" — `json`, `csv`, `asyncio`, `multiprocessing`, `logging`, `unittest`, `pathlib`, `dataclasses`, and `typing` ship with every install. This matters operationally: you can write a reasonably complete service (HTTP client, JSON parsing, logging, concurrency) with zero third-party dependencies, which is often exactly what you want in a locked-down customer environment where `pip install` is restricted.

## 2. Architecture

### Source → AST → Bytecode → Interpreter

CPython never executes your `.py` text directly. It compiles source to an Abstract Syntax Tree, then to bytecode (a sequence of stack-machine instructions), which the interpreter's evaluation loop (`ceval.c`, specifically `_PyEval_EvalFrameDefault`) executes instruction by instruction. Compiled bytecode is cached in `__pycache__/*.pyc` files so re-imports skip the parse+compile step.

```mermaid
flowchart LR
    A[source .py file] --> B[Tokenizer]
    B --> C[Parser -> AST]
    C --> D[Compiler -> Bytecode .pyc]
    D --> E[CPython Eval Loop\nceval.c]
    E --> F[Frame objects\n+ Value stack]
    E --> G[C-level objects\nPyObject*]
```

You can inspect every stage yourself:

```python
import dis
import ast

src = "x = 1\ny = x + 2\nprint(y)"

print(ast.dump(ast.parse(src), indent=2))

def add(a, b):
    return a + b

dis.dis(add)
# Output looks like:
#   2           0 RESUME                   0
#               2 LOAD_FAST                0 (a)
#               4 LOAD_FAST                1 (b)
#               6 BINARY_OP                0 (+)
#              10 RETURN_VALUE
```

Each bytecode instruction is a stack operation: `LOAD_FAST` pushes a local variable's reference onto the frame's value stack, `BINARY_OP` pops two, computes, pushes the result. There is no register allocation — this stack-machine simplicity is why CPython is "slow" compared to JIT-compiled languages, but it is also why CPython is easy to embed, extend in C, and reason about.

### Object Model and Reference Counting

Every Python value is a `PyObject*` — a C struct with (at minimum) a reference count and a pointer to its type object. `type(x)` is itself an object (an instance of `type`), which is why Python supports metaclasses.

```
PyObject layout (CPython, simplified):
+----------------+
| ob_refcnt      |  <- incremented/decremented on every assignment, arg pass, etc.
| ob_type        |  <- pointer to the type object (defines __add__, __repr__, etc.)
| ... payload ...|  <- for int: digits; for list: pointer to array of PyObject*
+----------------+
```

Reference counting means memory is usually freed the instant the last reference disappears — deterministic, unlike a tracing-only GC. But reference cycles (`a.ref = b; b.ref = a`) can't be freed by refcounting alone, so CPython adds a generational cycle-detecting garbage collector (the `gc` module) that runs periodically to sweep up cycles. You can watch refcounts directly:

```python
import sys

a = []
print(sys.getrefcount(a))  # 2: one for 'a', one for the getrefcount() arg itself
b = a
print(sys.getrefcount(a))  # 3: now 'b' also refers to it
```

### The GIL

CPython has a single Global Interpreter Lock that only one thread may hold while executing Python bytecode. This exists because CPython's reference-counting memory management is *not* thread-safe by default — without the GIL, two threads incrementing the same object's refcount concurrently would race and corrupt memory. The GIL is released periodically (every ~100 bytecode instructions, or on I/O calls, or inside C extensions like NumPy that explicitly release it) so other threads get a turn.

```
Thread scheduling under the GIL (simplified):
Time -->
Thread A: [--- holds GIL, runs bytecode ---][released, blocked on I/O]......[reacquires GIL]
Thread B: ......[waiting]......................[acquires GIL, runs]........[released]
```

Practical consequence: CPU-bound multithreading in pure Python does **not** parallelize (see Section 3's GIL benchmark). I/O-bound multithreading (network calls, file reads) *does* benefit, because the GIL is released while waiting on the OS. Python 3.13's free-threaded build (`python3.13t`) removes the GIL entirely but is still experimental and most C-extension wheels don't yet support it.

### The Import System

`import foo` triggers: check `sys.modules` cache → if absent, find a loader via `sys.meta_path` finders → locate the file via `sys.path` → compile/execute the module body once → cache the resulting module object in `sys.modules`. This is why top-level code in a module only runs once no matter how many times it's imported, and why circular imports can partially fail (the module exists in `sys.modules` before its body has finished executing).

## 3. Implementation — Worked Examples

### Variables, Types, Collections

```python
# Scalars are objects too; everything is a reference.
name: str = "Ada"
age: int = 37
pi: float = 3.14159
is_admin: bool = False

# list: ordered, mutable, allows duplicates
users = ["ada", "grace", "linus"]
users.append("margaret")

# tuple: ordered, immutable — good for fixed records / dict keys
point = (3, 4)
x, y = point  # unpacking

# dict: insertion-ordered (3.7+ guaranteed), hash-based O(1) average lookup
user_ages = {"ada": 37, "grace": 85}
user_ages["linus"] = 54

# set: unordered, unique elements, O(1) average membership test
roles = {"admin", "editor"}
roles.add("viewer")
print("admin" in roles)  # True — O(1), vs O(n) for `in` on a list
```

### Comprehensions (list, dict, nested, conditional)

```python
nums = range(20)

squares = [n * n for n in nums if n % 2 == 0]          # conditional filter
lookup = {n: n * n for n in nums}                       # dict comprehension
unique_lengths = {len(w) for w in ["cat", "dog", "fox"]} # set comprehension

matrix = [[1, 2, 3], [4, 5, 6]]
flattened = [val for row in matrix for val in row]       # nested comprehension
# -> [1, 2, 3, 4, 5, 6]

# ternary inside comprehension
labels = ["even" if n % 2 == 0 else "odd" for n in range(5)]
```

### Functions, Decorators, Generators

```python
import functools
import time


def retry(times: int = 3, delay: float = 0.5):
    """Decorator factory: retries a function on exception."""
    def decorator(func):
        @functools.wraps(func)  # preserves __name__, __doc__, signature for introspection
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    print(f"attempt {attempt} failed: {exc}")
                    time.sleep(delay)
            raise last_exc
        return wrapper
    return decorator


@retry(times=2, delay=0.1)
def flaky_call(fail_times: list[int]):
    if fail_times:
        fail_times.pop()
        raise ValueError("simulated failure")
    return "ok"


def fibonacci_gen(n: int):
    """Generator: yields values lazily instead of building a full list."""
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b


fib_list = list(fibonacci_gen(10))
squares_gen = (n * n for n in range(1_000_000))  # generator expression — no memory blowup
print(next(squares_gen), next(squares_gen))
```

### Classes, Inheritance, Composition (Plugin System)

```python
from abc import ABC, abstractmethod


class DataSource(ABC):
    """Abstract base — defines the contract every plugin must satisfy."""

    @abstractmethod
    def fetch(self) -> list[dict]:
        ...


class CsvSource(DataSource):
    def __init__(self, path: str):
        self.path = path

    def fetch(self) -> list[dict]:
        import csv
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))


class ApiSource(DataSource):
    def __init__(self, url: str):
        self.url = url

    def fetch(self) -> list[dict]:
        import httpx
        return httpx.get(self.url, timeout=10).json()


class Pipeline:
    """Composition over inheritance: Pipeline *has a* DataSource, doesn't extend one."""

    def __init__(self, source: DataSource, transforms: list):
        self.source = source
        self.transforms = transforms

    def run(self) -> list[dict]:
        records = self.source.fetch()
        for transform in self.transforms:
            records = [transform(r) for r in records]
        return records


# Usage:
# pipeline = Pipeline(CsvSource("data.csv"), [lambda r: {**r, "seen": True}])
# results = pipeline.run()
```

### Type Hints & Pydantic v2

```python
from datetime import datetime
from pydantic import BaseModel, ConfigDict, field_validator, EmailStr


class Customer(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    id: int
    email: EmailStr
    signup_date: datetime
    plan: str = "free"

    @field_validator("plan")
    @classmethod
    def plan_must_be_known(cls, v: str) -> str:
        allowed = {"free", "pro", "enterprise"}
        if v not in allowed:
            raise ValueError(f"plan must be one of {allowed}, got {v!r}")
        return v


try:
    c = Customer(id=1, email="ada@example.com", signup_date="2024-01-15T00:00:00", plan="pro")
    print(c.model_dump())
except Exception as exc:
    print("validation error:", exc)
```

### Exception Handling

```python
class InsufficientFundsError(Exception):
    def __init__(self, balance: float, requested: float):
        super().__init__(f"balance {balance} < requested {requested}")
        self.balance = balance
        self.requested = requested


def withdraw(balance: float, amount: float) -> float:
    if amount > balance:
        raise InsufficientFundsError(balance, amount)
    return balance - amount


def process_transaction(balance: float, amount: float) -> float:
    try:
        new_balance = withdraw(balance, amount)
    except InsufficientFundsError as exc:
        # exception chaining: preserves original traceback context
        raise RuntimeError("transaction rejected") from exc
    else:
        print("withdrawal succeeded")
        return new_balance
    finally:
        print("transaction attempt logged")  # always runs


try:
    process_transaction(balance=50, amount=100)
except RuntimeError as exc:
    print(exc, "| caused by:", exc.__cause__)
```

### Context Managers (class-based and `@contextmanager`)

```python
import time
from contextlib import contextmanager


class Timer:
    """Class-based context manager using __enter__/__exit__."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.perf_counter() - self.start
        print(f"elapsed: {self.elapsed:.4f}s")
        return False  # don't suppress exceptions


@contextmanager
def db_transaction(conn):
    """Generator-based context manager — everything before yield is __enter__,
    everything after is __exit__, wrapped in try/finally for cleanup safety."""
    try:
        yield conn
        conn.commit() if hasattr(conn, "commit") else None
    except Exception:
        conn.rollback() if hasattr(conn, "rollback") else None
        raise
    finally:
        print("transaction closed")


with Timer() as t:
    sum(range(1_000_000))
```

### Iterators and `itertools`

```python
import itertools


class CountdownIterator:
    """Manual iterator protocol: __iter__ returns self, __next__ advances state."""

    def __init__(self, start: int):
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current <= 0:
            raise StopIteration
        self.current -= 1
        return self.current + 1


for n in CountdownIterator(3):
    print(n)  # 3, 2, 1

# itertools: composable, lazy building blocks
evens = itertools.islice((n for n in itertools.count(0) if n % 2 == 0), 5)
print(list(evens))  # [0, 2, 4, 6, 8]

grouped = itertools.groupby(sorted(["a", "ab", "b", "bc", "c"], key=len), key=len)
print({k: list(v) for k, v in grouped})
```

### Asyncio (async/await, gather, httpx)

```python
import asyncio
import httpx


async def fetch_json(client: httpx.AsyncClient, url: str) -> dict:
    resp = await client.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


async def fetch_all(urls: list[str]) -> list[dict]:
    async with httpx.AsyncClient() as client:
        tasks = [fetch_json(client, url) for url in urls]
        # gather runs all coroutines concurrently on the single-threaded event loop
        return await asyncio.gather(*tasks, return_exceptions=True)


# asyncio.run(fetch_all(["https://httpbin.org/get", "https://httpbin.org/uuid"]))
```

### Threads vs Processes

```python
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


def io_bound_task(n: int) -> int:
    time.sleep(0.2)  # simulates network/disk wait — GIL is released during sleep
    return n * 2


def cpu_bound_task(n: int) -> int:
    total = 0
    for i in range(10_000_000):
        total += i * n
    return total


# I/O-bound: ThreadPoolExecutor gives real speedup because threads release the GIL during I/O
with ThreadPoolExecutor(max_workers=5) as pool:
    results = list(pool.map(io_bound_task, range(5)))

# CPU-bound: ProcessPoolExecutor gives real speedup because each process has its own GIL
if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(cpu_bound_task, range(4)))
```

Rule of thumb: **threads for I/O-bound** (network calls, file reads, DB queries — the wait, not the CPU, dominates), **processes for CPU-bound** (number crunching, image processing, ML preprocessing without NumPy/releasing-the-GIL libraries), **asyncio for high-fan-out I/O** (thousands of concurrent connections where thread-per-connection overhead would be too high).

### Concurrency vs Parallelism

```python
import threading
import time

# Concurrency: tasks interleave, possibly on one core (e.g., asyncio, or threads under the GIL)
def concurrent_demo():
    def worker(name, n):
        for i in range(n):
            print(f"{name}: step {i}")
            time.sleep(0.01)  # yields control, allowing interleaving
    t1 = threading.Thread(target=worker, args=("A", 3))
    t2 = threading.Thread(target=worker, args=("B", 3))
    t1.start(); t2.start()
    t1.join(); t2.join()
    # Output interleaves A/B steps — concurrent, but NOT parallel (one GIL, one core at a time)

# Parallelism: tasks run simultaneously on separate CPU cores (true multiprocessing)
# See cpu_bound_task with ProcessPoolExecutor above — that is genuine parallelism.
```

Concurrency is about *structure* (dealing with many things at once); parallelism is about *execution* (doing many things at the same physical instant). Python threads give you concurrency without parallelism for CPU work; processes give you both.

### GIL Implications — Measured

```python
import time
import threading
from concurrent.futures import ProcessPoolExecutor


def burn(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
    return total


def run_threads(n_threads: int, work: int):
    threads = [threading.Thread(target=burn, args=(work,)) for _ in range(n_threads)]
    start = time.perf_counter()
    for t in threads: t.start()
    for t in threads: t.join()
    return time.perf_counter() - start


def run_processes(n_procs: int, work: int):
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_procs) as pool:
        list(pool.map(burn, [work] * n_procs))
    return time.perf_counter() - start


if __name__ == "__main__":
    WORK = 20_000_000
    print("4 threads :", run_threads(4, WORK))     # ~ same as 1 thread x4 work — NO speedup
    print("4 processes:", run_processes(4, WORK))  # ~1/4 the wall time on a 4+ core machine
```

On a typical 4-core machine this prints something like `4 threads: 4.1s` vs `4 processes: 1.3s` — concrete proof the GIL serializes CPU-bound bytecode execution regardless of thread count.

### Memory Management & Garbage Collection

```python
import sys
import gc
import weakref


class Node:
    def __init__(self, name):
        self.name = name
        self.ref = None


a = Node("a")
b = Node("b")
a.ref = b
b.ref = a  # reference cycle — refcounting alone can never free this

print(sys.getrefcount(a))  # baseline refcount

del a, b
gc.collect()  # generational cycle collector reclaims the cycle

# weakref: reference that does NOT keep an object alive — useful for caches
class Cache:
    pass

obj = Cache()
weak = weakref.ref(obj)
print(weak())  # <Cache object> while obj is alive
del obj
print(weak())  # None once the real object is collected

print(gc.get_stats())  # per-generation collection counts/thresholds
```

CPython's GC is generational (3 generations by default): new objects start in gen0; objects surviving a gen0 collection are promoted to gen1, then gen2. Most objects die young (short-lived temporaries), so scanning gen0 frequently and gen2 rarely is a good cost/benefit trade. Small objects (ints, short strings) are also allocated via `pymalloc`, an arena-based allocator that avoids calling `malloc()` for every tiny object.

### Dependency Management & Virtual Environments

```bash
# venv: standard library, zero extra install
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install httpx pydantic
pip freeze > requirements.txt

# uv: a much faster drop-in (Rust-based) replacement for pip/venv/pip-tools
uv venv
uv pip install httpx pydantic
uv pip compile pyproject.toml -o requirements.lock

# Poetry: dependency + packaging manager with lockfile
poetry init
poetry add httpx pydantic
poetry install
```

```toml
# pyproject.toml — modern standard (PEP 621) replacing setup.py/requirements.txt
[project]
name = "ingestion-service"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "httpx>=0.27",
    "pydantic>=2.6",
    "pandas>=2.2",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.4", "pytest-mock"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

`requirements.txt` is a flat, unpinned-by-default list meant for `pip install -r`; it has no dependency resolution metadata and no build-system declaration. `pyproject.toml` is the PEP 621-standard, tool-agnostic project manifest — it declares metadata, dependencies, optional extras, and which build backend to use, and is what Poetry/uv/Hatch/setuptools all consume.

### Packaging / Modules — Minimal Real Layout

```
ingestion_service/
├── pyproject.toml
├── src/
│   └── ingestion_service/
│       ├── __init__.py
│       ├── sources.py
│       └── pipeline.py
└── tests/
    └── test_pipeline.py
```

```python
# src/ingestion_service/__init__.py
from .pipeline import Pipeline
from .sources import CsvSource

__all__ = ["Pipeline", "CsvSource"]
__version__ = "0.1.0"
```

This "src layout" (package code under `src/`, not at repo root) prevents accidentally importing the *uninstalled* local directory instead of the properly installed package during tests — a classic, hard-to-debug packaging bug.

### NumPy — Vectorization and Broadcasting

```python
import numpy as np
import time

arr = np.arange(1_000_000, dtype=np.float64)

# Vectorized op: single C loop under the hood, no per-element Python overhead
start = time.perf_counter()
result_vec = arr * 2 + 1
vec_time = time.perf_counter() - start

# Pure python loop equivalent
start = time.perf_counter()
result_loop = [x * 2 + 1 for x in arr.tolist()]
loop_time = time.perf_counter() - start

print(f"vectorized: {vec_time:.5f}s   loop: {loop_time:.5f}s   speedup: {loop_time/vec_time:.1f}x")
# Typical result: vectorized ~0.002s, loop ~0.08s -> ~30-50x speedup

# Broadcasting: operations between differently-shaped arrays without explicit loops
matrix = np.ones((3, 4))          # shape (3, 4)
row_bias = np.array([1, 2, 3, 4]) # shape (4,) broadcasts across each row
print(matrix + row_bias)          # each row gets row_bias added, no reshape needed
```

### Pandas — DataFrames, groupby, merge

```python
import pandas as pd
import io

csv_text = """order_id,customer,amount,region
1,Ada,120.50,west
2,Grace,75.00,east
3,Ada,45.25,west
4,Linus,200.00,east
"""

orders = pd.read_csv(io.StringIO(csv_text))

customers = pd.DataFrame({
    "customer": ["Ada", "Grace", "Linus"],
    "tier": ["gold", "silver", "gold"],
})

# groupby + aggregation
totals_by_region = orders.groupby("region")["amount"].agg(["sum", "mean", "count"])
print(totals_by_region)

# merge (SQL-style join)
enriched = orders.merge(customers, on="customer", how="left")
print(enriched)

# vectorized filter + derived column
enriched["amount_with_tax"] = enriched["amount"] * 1.08
high_value = enriched[enriched["amount_with_tax"] > 100]
print(high_value)
```

### JSON / Serialization

```python
import json
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class Event:
    name: str
    timestamp: datetime
    payload: dict


class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


evt = Event("signup", datetime.now(), {"user_id": 42})
json_str = json.dumps(asdict(evt), cls=DateTimeEncoder, indent=2)
print(json_str)

parsed = json.loads(json_str)
print(parsed["name"], parsed["payload"]["user_id"])
```

### CSV / Parquet

```python
import csv
import pandas as pd

# stdlib csv — streaming row-by-row, no dependency needed
with open("users.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "name"])
    writer.writeheader()
    writer.writerow({"id": 1, "name": "Ada"})

# pandas + pyarrow — columnar, compressed, fast for analytics workloads
df = pd.DataFrame({"id": [1, 2, 3], "name": ["Ada", "Grace", "Linus"]})
df.to_parquet("users.parquet", engine="pyarrow", compression="snappy")
loaded = pd.read_parquet("users.parquet", engine="pyarrow")
print(loaded)
```

Parquet stores data column-wise with embedded schema and compression — for analytics (selecting a few columns from millions of rows), it is dramatically faster and smaller than CSV, which is row-wise, uncompressed, and schema-less.

### Data Validation Pipeline (Pydantic)

```python
from pydantic import BaseModel, ValidationError, field_validator

class RawRecord(BaseModel):
    user_id: str
    age: int

    @field_validator("age")
    @classmethod
    def reasonable_age(cls, v: int) -> int:
        if not (0 <= v <= 130):
            raise ValueError("age out of plausible range")
        return v

raw_rows = [{"user_id": "u1", "age": 34}, {"user_id": "u2", "age": 999}]
valid, invalid = [], []
for row in raw_rows:
    try:
        valid.append(RawRecord(**row))
    except ValidationError as exc:
        invalid.append({"row": row, "errors": exc.errors()})

print(f"{len(valid)} valid, {len(invalid)} invalid")
```

### Streaming Data Processing

```python
import json
from typing import Iterator


def stream_jsonl(path: str) -> Iterator[dict]:
    """Yields one parsed JSON object per line — never holds the whole file in memory."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def aggregate_streaming(path: str) -> dict:
    totals = {}
    count = 0
    for record in stream_jsonl(path):  # generator pipeline — constant memory
        region = record.get("region", "unknown")
        totals[region] = totals.get(region, 0) + record.get("amount", 0)
        count += 1
    return {"totals": totals, "rows_processed": count}
```

### Pytest — Fixtures and Parametrize

```python
# tests/test_math_ops.py
import pytest


def divide(a: float, b: float) -> float:
    if b == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return a / b


@pytest.fixture
def sample_pairs():
    return [(10, 2), (9, 3), (7, 1)]


def test_divide_basic():
    assert divide(10, 2) == 5


@pytest.mark.parametrize("a,b,expected", [(10, 2, 5), (9, 3, 3), (7, 1, 7)])
def test_divide_parametrized(a, b, expected):
    assert divide(a, b) == expected


def test_divide_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        divide(1, 0)


def test_with_fixture(sample_pairs):
    results = [divide(a, b) for a, b in sample_pairs]
    assert all(r > 0 for r in results)
```

### Unit vs Integration Testing

```python
# Unit test: isolates one function, no external dependencies
def test_format_currency_unit():
    def format_currency(amount: float) -> str:
        return f"${amount:,.2f}"
    assert format_currency(1234.5) == "$1,234.50"


# Integration test: exercises multiple components together (real DB, real HTTP, etc.)
import httpx

def test_api_health_integration():
    # Hits an actual running service — slower, more brittle, but catches wiring bugs
    # that unit tests structurally cannot catch (serialization mismatches, auth, routing).
    resp = httpx.get("http://localhost:8000/health", timeout=5)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
```

### Mocking

```python
from unittest.mock import patch, MagicMock
import httpx


def get_weather(city: str) -> str:
    resp = httpx.get(f"https://api.weather.test/v1/{city}")
    resp.raise_for_status()
    return resp.json()["condition"]


def test_get_weather_mocked():
    fake_response = MagicMock()
    fake_response.json.return_value = {"condition": "sunny"}
    fake_response.raise_for_status.return_value = None

    with patch("httpx.get", return_value=fake_response) as mock_get:
        result = get_weather("austin")
        assert result == "sunny"
        mock_get.assert_called_once_with("https://api.weather.test/v1/austin")
```

### Logging

```python
import logging
import json

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
        }
        return json.dumps(payload)

logger = logging.getLogger("ingestion_service")
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setFormatter(JsonFormatter())
logger.addHandler(console_handler)

file_handler = logging.FileHandler("service.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logger.addHandler(file_handler)

logger.info("pipeline started", extra={"run_id": "abc123"})
logger.error("fetch failed for source=%s", "csv_a")
```

### Debugging

```python
def buggy_total(items: list[dict]) -> float:
    total = 0
    for item in items:
        # breakpoint()  # drops into pdb right here; type `n` to step, `p item` to inspect
        total += item["amount"]
    return total
```

```bash
# Run with pdb from the start
python -m pdb script.py

# Common pdb commands once stopped:
#   n        next line (step over)
#   s        step into function call
#   c        continue until next breakpoint
#   p expr   print expression value
#   l        list source around current line
#   q        quit debugger
```

### Ruff & Formatting

```toml
# pyproject.toml
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]  # pyflakes, isort, pyupgrade, bugbear, simplify
ignore = ["E501"]

[tool.ruff.format]
quote-style = "double"
```

```bash
ruff check .          # lint
ruff check . --fix    # autofix safe issues
ruff format .         # format (replaces black for most teams)
```

### Realistic Project Structure

```
my-service/
├── pyproject.toml
├── README.md
├── .env.example
├── src/
│   └── my_service/
│       ├── __init__.py
│       ├── api.py
│       ├── config.py
│       ├── models.py
│       └── services/
│           ├── __init__.py
│           └── ingestion.py
├── tests/
│   ├── unit/
│   └── integration/
└── .github/
    └── workflows/
        └── ci.yml
```

### Env Vars & Config Management

```python
# config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_")

    database_url: str
    api_key: str
    debug: bool = False
    max_workers: int = 4

settings = Settings()  # auto-reads APP_DATABASE_URL, APP_API_KEY, etc. from env or .env
```

```python
# alternative: python-dotenv for simple scripts
from dotenv import load_dotenv
import os

load_dotenv()  # loads .env into os.environ
db_url = os.environ["DATABASE_URL"]
```

## 4. Performance

**Microbenchmarking with `timeit`:**

```python
import timeit

loop_time = timeit.timeit("sum(x*2 for x in range(10000))", number=1000)
builtin_time = timeit.timeit("sum(range(10000)) * 2", number=1000)
print(f"generator approach: {loop_time:.4f}s  builtin approach: {builtin_time:.4f}s")
```

**Profiling with `cProfile`:**

```bash
python -m cProfile -s cumulative my_script.py
```

Typical output columns: `ncalls` (times called), `tottime` (time in the function itself, excluding sub-calls), `cumtime` (time including sub-calls). Sort by `cumtime` to find your hottest call *trees*; sort by `tottime` to find the hottest single function. A function with high `ncalls` and low per-call `tottime` but a huge aggregate is usually your target for vectorization (e.g., replace with NumPy) rather than micro-optimization.

**Memory profiling with `tracemalloc`:**

```python
import tracemalloc

tracemalloc.start()
data = [str(i) * 100 for i in range(100_000)]
snapshot = tracemalloc.take_snapshot()
top_stats = snapshot.statistics("lineno")
for stat in top_stats[:3]:
    print(stat)
```

**GIL impact, quantified:** in the GIL benchmark earlier, 4 CPU-bound threads gave *zero* improvement over 1 thread doing 4x the work (often slightly *worse* due to context-switch and lock-acquisition overhead), while 4 processes gave close to a 4x wall-clock improvement on a 4-core machine. The crossover point where `ProcessPoolExecutor` overhead (pickling, IPC, process startup ~10-50ms) becomes worth it is roughly: per-task work taking more than ~10-50ms of pure CPU time with results that are cheap to serialize.

**NumPy vectorization speedups** are typically 10-100x for simple arithmetic across large arrays because: (1) a single C loop replaces millions of Python bytecode dispatches, (2) data lives in a contiguous memory buffer (cache-friendly), (3) SIMD instructions operate on multiple elements per CPU cycle. The breakeven array size where vectorization starts winning is usually only a few hundred elements — below that, Python object-creation overhead for wrapping the NumPy call can dominate.

## 5. Production

**Multi-stage Dockerfile:**

```dockerfile
# Stage 1: build dependencies in an isolated layer
FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir build && pip wheel --no-cache-dir --wheel-dir /wheels .

# Stage 2: minimal runtime image, no build tools
FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home appuser
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
COPY src/ ./src/
USER appuser
EXPOSE 8000
CMD ["uvicorn", "my_service.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**docker-compose.yml:**

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - APP_DATABASE_URL=postgresql://postgres:postgres@db:5432/appdb
    depends_on:
      - db
  db:
    image: postgres:16
    environment:
      - POSTGRES_PASSWORD=postgres
      - POSTGRES_DB=appdb
    volumes:
      - pgdata:/var/lib/postgresql/data
volumes:
  pgdata:
```

**systemd service:**

```ini
[Unit]
Description=My Python Service
After=network.target

[Service]
Type=simple
User=appuser
WorkingDirectory=/opt/my-service
Environment="APP_DATABASE_URL=postgresql://localhost/appdb"
ExecStart=/opt/my-service/.venv/bin/uvicorn my_service.api:app --host 0.0.0.0 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

**GitHub Actions CI (lint + test):**

```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e ".[dev]"
      - run: ruff check .
      - run: pytest --cov=src --cov-report=term-missing
      - run: pip-audit
```

**Security practices:** never hardcode API keys/DB passwords in source — use env vars or a secrets manager (Azure Key Vault, AWS Secrets Manager). Run `pip-audit` or `safety check` in CI to catch known CVEs in dependencies. Pin dependency versions (lockfiles) so a compromised upstream release can't silently ship into production. Run containers as a non-root user (see Dockerfile above).

**Monitoring/logging in production:** emit structured JSON logs (see logging section) so they're queryable in Azure Monitor/Datadog/ELK without regex parsing. Export metrics (request latency, error rate, queue depth) via `prometheus_client` and scrape with Prometheus/Grafana. Use OpenTelemetry (`opentelemetry-instrumentation-fastapi`) for distributed tracing across service calls.

**Troubleshooting commands:**

```bash
py-spy top --pid 12345            # live CPU flamegraph-style view of a running process, no restart needed
py-spy dump --pid 12345           # one-shot stack trace of all threads — great for "why is this hung?"
python -m memory_profiler script.py  # line-by-line memory usage (requires @profile decorator)
strace -c -p 12345                # Linux: see which syscalls dominate (I/O-bound diagnosis)
```

## 6. Trade-offs

| Dimension | Python | Go | Rust | Java |
|---|---|---|---|---|
| Raw execution speed | Slow (interpreted bytecode) | Fast (compiled, simple GC) | Fastest (compiled, no GC) | Fast (JIT, mature) |
| Concurrency model | GIL-limited threads; asyncio for I/O; multiprocessing for CPU | Goroutines + channels, cheap, built-in | Fearless concurrency via ownership/borrow checker; async/await | Threads + mature concurrent collections; virtual threads (21+) |
| Memory safety | GC, safe but GC pauses possible | GC, safe | Compile-time guaranteed, no GC | GC, safe |
| Ecosystem for AI/ML | Dominant (PyTorch, HF, pandas, scikit-learn) | Minimal ML ecosystem | Growing (candle, tch) but immature | Limited (DL4J, minimal adoption) |
| Dev speed / iteration | Very fast — dynamic typing, REPL | Fast — simple language, fast compiles | Slower — borrow checker learning curve | Moderate — verbose but tooling-rich |
| Typical use cases | Data science, ML, scripting, glue/orchestration | Networked services, CLIs, infra tooling | Systems programming, perf-critical services, WASM | Enterprise backends, Android, big legacy systems |
| Deployment footprint | Needs interpreter + deps (or heavier container) | Single static binary | Single static binary, minimal | Needs JVM, larger memory footprint |

**Choose Python** when the project centers on ML/data workflows, needs to move fast against changing requirements, or must integrate with the Python-first AI ecosystem (model training, LangChain-style orchestration, notebook-to-production handoff). **Avoid Python as the primary choice** when you need predictable low-latency hot paths (sub-millisecond, high-throughput network services), true CPU-bound parallelism without the multiprocessing/IPC tax, or a single statically-linked deployable binary with no runtime dependency surface — Go or Rust fit those better. In practice, FDE work is often polyglot: Python for the data/ML layer, Go or Rust for the performance-critical service layer, talking to each other over HTTP/gRPC.

## Practical Projects (fully worked)

### 1. Async API Client with Retries and Concurrent Requests

```python
import asyncio
import httpx


class ApiClient:
    def __init__(self, base_url: str, max_retries: int = 3):
        self.base_url = base_url
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(base_url=base_url, timeout=10)

    async def get(self, path: str) -> dict:
        last_exc = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await self._client.get(path)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                last_exc = exc
                await asyncio.sleep(0.5 * attempt)  # exponential-ish backoff
        raise RuntimeError(f"failed after {self.max_retries} attempts") from last_exc

    async def close(self):
        await self._client.aclose()


async def main():
    client = ApiClient("https://httpbin.org")
    try:
        paths = ["/get", "/uuid", "/headers"]
        results = await asyncio.gather(*(client.get(p) for p in paths), return_exceptions=True)
        for path, result in zip(paths, results):
            print(path, "->", "ERROR" if isinstance(result, Exception) else "OK")
    finally:
        await client.close()

# asyncio.run(main())
```

### 2. Process a Large JSON Dataset Efficiently

```python
import ijson  # pip install ijson — incremental JSON parser, never loads whole doc in memory


def stream_large_json_array(path: str):
    """Streams items out of a huge top-level JSON array without loading the file."""
    with open(path, "rb") as f:
        for item in ijson.items(f, "item"):
            yield item


def aggregate_large_file(path: str) -> dict:
    region_totals: dict[str, float] = {}
    row_count = 0
    for record in stream_large_json_array(path):
        region = record.get("region", "unknown")
        region_totals[region] = region_totals.get(region, 0.0) + record.get("amount", 0.0)
        row_count += 1
        if row_count % 100_000 == 0:
            print(f"processed {row_count} rows so far")
    return {"rows": row_count, "totals": region_totals}

# result = aggregate_large_file("huge_orders.json")
```

For newline-delimited JSON (JSONL), prefer the simpler `stream_jsonl` generator from Section 3 — no extra dependency needed, and it's the far more common large-dataset format in practice (one record per line, append-friendly, trivially resumable).

### 3. Document Ingestion Pipeline for RAG

```python
from pathlib import Path
from dataclasses import dataclass, asdict
import json


@dataclass
class Chunk:
    source_file: str
    chunk_index: int
    text: str


def extract_text(path: Path) -> str:
    """Minimal extractor — swap in pypdf/python-docx readers for real formats."""
    if path.suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"unsupported file type: {path.suffix}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Simple sliding-window chunker — good enough baseline before upgrading to
    token-aware or semantic chunking."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap  # overlap preserves context across chunk boundaries
    return chunks


def ingest_directory(input_dir: str, output_path: str) -> int:
    total_chunks = 0
    with open(output_path, "w", encoding="utf-8") as out:
        for file_path in Path(input_dir).rglob("*.txt"):
            text = extract_text(file_path)
            for idx, chunk_body in enumerate(chunk_text(text)):
                chunk = Chunk(source_file=str(file_path), chunk_index=idx, text=chunk_body)
                out.write(json.dumps(asdict(chunk)) + "\n")  # JSONL output, streamable downstream
                total_chunks += 1
    return total_chunks

# n = ingest_directory("./docs", "chunks.jsonl")
# print(f"wrote {n} chunks")
```

### 4. Concurrent API Requests: Sequential vs Threads vs Asyncio

```python
import time
import httpx
import asyncio
from concurrent.futures import ThreadPoolExecutor

URLS = ["https://httpbin.org/delay/1"] * 5


def sequential(urls):
    start = time.perf_counter()
    with httpx.Client() as client:
        for url in urls:
            client.get(url, timeout=10)
    return time.perf_counter() - start


def threaded(urls):
    start = time.perf_counter()
    with httpx.Client() as client, ThreadPoolExecutor(max_workers=len(urls)) as pool:
        list(pool.map(lambda u: client.get(u, timeout=10), urls))
    return time.perf_counter() - start


async def _async_fetch_all(urls):
    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(client.get(u, timeout=10) for u in urls))


def asyncio_version(urls):
    start = time.perf_counter()
    asyncio.run(_async_fetch_all(urls))
    return time.perf_counter() - start


if __name__ == "__main__":
    print("sequential:", sequential(URLS))     # ~5s (1s * 5, fully serial)
    print("threaded:  ", threaded(URLS))       # ~1-1.2s (overlapped waits)
    print("asyncio:   ", asyncio_version(URLS))# ~1-1.2s, lower overhead than threads at scale
```

Sequential pays the full sum of latencies. Threaded and asyncio both overlap the waits and land near the single-request latency, but asyncio scales further with far less per-connection overhead once you go from 5 to 5,000 concurrent requests — thread stacks cost real memory (typically ~8MB reserved each on many platforms), coroutines cost only a small heap object.

### 5. Unit + Integration Tests for a Small Module

```python
# src/my_service/orders.py
import httpx


class OrderService:
    def __init__(self, api_base: str):
        self.api_base = api_base

    def calculate_total(self, items: list[dict]) -> float:
        return round(sum(i["price"] * i["qty"] for i in items), 2)

    def submit_order(self, items: list[dict]) -> dict:
        total = self.calculate_total(items)
        resp = httpx.post(f"{self.api_base}/orders", json={"items": items, "total": total})
        resp.raise_for_status()
        return resp.json()
```

```python
# tests/test_orders.py
import pytest
from unittest.mock import patch, MagicMock
from my_service.orders import OrderService


@pytest.fixture
def service():
    return OrderService(api_base="https://api.test")


@pytest.fixture
def sample_items():
    return [{"price": 10.0, "qty": 2}, {"price": 5.5, "qty": 3}]


# --- Unit tests: pure logic, no network involved ---
def test_calculate_total_unit(service, sample_items):
    assert service.calculate_total(sample_items) == 36.5


def test_calculate_total_empty(service):
    assert service.calculate_total([]) == 0.0


# --- Mocked "integration-shaped" test: verifies the HTTP wiring without a real server ---
def test_submit_order_mocked(service, sample_items):
    fake_response = MagicMock()
    fake_response.json.return_value = {"order_id": "o-123", "status": "accepted"}
    fake_response.raise_for_status.return_value = None

    with patch("httpx.post", return_value=fake_response) as mock_post:
        result = service.submit_order(sample_items)
        assert result["status"] == "accepted"
        called_json = mock_post.call_args.kwargs["json"]
        assert called_json["total"] == 36.5


# --- True integration test: requires a real running instance (mark + skip by default in CI) ---
@pytest.mark.integration
def test_submit_order_real_server(service, sample_items):
    result = service.submit_order(sample_items)
    assert "order_id" in result
```

## Interview Q&A

**1. Async vs threading — when to use which and why?**

Both exist to let a program make progress on more than one thing "at once," but they solve different bottlenecks. Threading gives you OS-level preemptive concurrency: the OS scheduler can interrupt a thread at (almost) any bytecode boundary and hand the GIL to another thread. This is useful when you have blocking calls you don't control (a C extension doing file I/O, a database driver without async support) — the thread blocks, the GIL releases, another thread runs. The cost is real OS thread overhead (memory for each stack, context-switch cost) and the GIL still prevents genuine CPU parallelism.

Asyncio gives you single-threaded cooperative concurrency: there is one event loop, and coroutines voluntarily yield control at `await` points. This scales to tens of thousands of concurrent operations with far less memory and switching overhead than threads, because there's no OS-level context switch — just the interpreter picking the next ready coroutine from a queue. The catch is that *every* I/O call in the chain must be async-aware (async DB drivers, `httpx.AsyncClient` not `requests`), and a single accidentally-blocking call (a synchronous `time.sleep()` or CPU-heavy loop inside a coroutine) stalls the *entire* event loop, not just one task.

Practical rule: use asyncio for high-fan-out I/O (API gateways, web scraping thousands of URLs, WebSocket servers) where the ecosystem (httpx, asyncpg, aioredis) is async-native. Use threads when integrating with blocking, synchronous libraries you can't change, or when the fan-out is modest (tens, not thousands, of concurrent operations). Never use either for CPU-bound work expecting parallelism — that's what `multiprocessing`/`ProcessPoolExecutor` is for.

**2. How does Python memory management actually work?**

Three layers work together. First, **reference counting**: every `PyObject` carries a count of active references; when it hits zero, the object is freed immediately and deterministically (this is why closing a file via `with` or dropping the last reference to a large list frees memory right away, not "eventually"). Second, a **generational cycle-detecting garbage collector** handles the one thing refcounting can't: reference cycles (object A references B, B references A, neither refcount ever reaches zero on its own). The `gc` module periodically scans "container" objects (anything that can hold references — lists, dicts, class instances) across three generations, promoting survivors to older generations that are scanned less often, since most garbage dies young. Third, **pymalloc**, CPython's internal small-object allocator: for objects under ~512 bytes, CPython manages its own pools/arenas on top of `malloc()`, avoiding the overhead of a system call for every tiny int or short string allocation — this is a major reason Python can create millions of small objects per second without the OS allocator becoming the bottleneck. You can observe all three: `sys.getrefcount()` for the first, `gc.collect()`/`gc.get_stats()` for the second, and `sys.getsizeof()`/`tracemalloc` for inspecting the result of the third.

**3. What actually happens when you `await` something?**

`await expr` requires `expr` to be an *awaitable* (a coroutine, a Task, or a Future-like object implementing `__await__`). Mechanically: the current coroutine function is a generator-like object under the hood; calling `await` on a sub-awaitable suspends the *current* coroutine's execution at that exact point and returns control to the event loop, passing along whatever the awaited object yields (typically "I'm waiting on this I/O, wake me when it's ready"). The event loop's core job is a single infinite `select`/`epoll`-style loop: it tracks pending I/O operations (socket reads, timers) and, when the OS reports one is ready, it resumes exactly the coroutine that was waiting on it, pushing it back onto the "ready to run" queue. No other code runs during the actual wait — the OS does the waiting at the kernel level (via epoll/kqueue/IOCP), and the single Python thread just efficiently multiplexes between "ready" coroutines. This is why `asyncio.gather(*coros)` is concurrent rather than parallel: there's one thread, one call stack active at any instant, but many logical tasks are each parked at an `await`, letting the loop interleave them as their I/O completes — none of this uses multiple CPU cores.

**4. What are generators and why are they useful?**

A generator is a function containing `yield` that, when called, doesn't execute its body immediately — it returns a generator object implementing the iterator protocol (`__iter__`/`__next__`). Each call to `next()` runs the function body until the next `yield`, pauses there (preserving all local state: variables, the instruction pointer, the call stack frame), and returns the yielded value. The function resumes exactly where it left off on the next `next()` call. This gives three concrete benefits. **Memory**: `(x*x for x in range(10_000_000))` uses constant memory regardless of range size, versus a list comprehension which materializes all 10 million values up front — critical when processing files/datasets larger than RAM. **Laziness**: you only pay the computation cost for values you actually consume — `itertools.islice(infinite_generator(), 5)` computes exactly 5 values even though the source is conceptually infinite. **Pipelines**: generators compose — `(transform(x) for x in (parse(line) for line in open(file)))` builds a streaming pipeline where each line flows through parse→transform without ever holding the whole file or an intermediate list in memory, which is exactly the pattern used in the streaming-CSV/JSONL examples above.

**5. How would you efficiently process 1 million records in Python?**

Layer the approach by where the cost actually lives. First, **don't load everything into memory** — read the source as a stream (generator over file lines, `ijson` for huge JSON, chunked reads for CSV via `pd.read_csv(path, chunksize=50_000)`) so peak memory stays flat regardless of total size. Second, **avoid needless object creation in the hot loop** — building a new dict/class instance per record is much more expensive than operating on primitive values or, better, pushing the whole batch into a NumPy array/pandas DataFrame and using vectorized operations (a single `.sum()`/`.groupby()` call replaces a million Python-level function calls with one C-level loop). Third, **choose the right concurrency model for the bottleneck**: if the per-record work is I/O (calling an external API per record), use asyncio or a ThreadPoolExecutor to overlap waits; if it's pure CPU transformation that can't be vectorized, partition the 1M records into chunks and use `ProcessPoolExecutor` to spread them across cores (watch the pickling/IPC cost — chunk size should be large enough that per-chunk overhead is negligible relative to the work). Fourth, **batch I/O operations** — one bulk database insert of 10,000 rows beats 10,000 individual `INSERT` round trips by orders of magnitude; the same applies to API calls (batch endpoints) and file writes (buffered writes, not per-record `flush()`). In practice, a typical efficient pipeline looks like: stream-read in chunks → vectorize/transform with pandas or NumPy per chunk → batch-write results — this single pattern handles the overwhelming majority of "process N million records" problems without needing exotic tooling.
