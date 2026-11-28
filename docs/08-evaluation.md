# Evaluation — Ragas, DeepEval and Custom Evals

## 1. Fundamentals

Traditional software testing checks deterministic behavior: given input X, output must equal Y. LLM applications break this model — the same prompt can produce different (but equally valid) phrasings, a RAG pipeline's answer quality depends on a retriever that itself has continuous precision/recall trade-offs, and an agent might solve a task via multiple valid tool-call sequences. "It works on my machine" becomes "it worked on my five manual test prompts," which is not a basis for shipping changes with confidence. Evaluation is the discipline of replacing that vibes-based process with systematic, repeatable, quantified measurement — so that when you change a prompt, swap a model, or tune a retriever, you know whether you made things better or worse, and by how much.

There are two fundamentally different evaluation regimes. **Offline evaluation** runs against a fixed, curated dataset (a "golden set") before deployment — this is your regression test suite, analogous to unit/integration tests in traditional software, and it's where most day-to-day engineering iteration happens. **Online evaluation** observes real production traffic — tracking live metrics like thumbs-up/down feedback, task completion rates, escalation rates to human support, or LLM-as-judge scores sampled from a percentage of real traffic. Offline evaluation is reproducible and fast to iterate on but can drift from reality if your golden set doesn't represent real user behavior; online evaluation reflects ground truth but is slower, noisier, and harder to act on without risking user-facing harm during the observation period. Mature teams run both: offline gates in CI before every deploy, online monitoring and sampling after deploy to catch what the golden set didn't anticipate and to refresh the golden set itself over time.

Metrics split into **deterministic** (exact match, F1, BLEU/ROUGE overlap, JSON schema validity, SQL-executes-without-error) and **probabilistic/model-based** (faithfulness scored by an LLM judge, semantic similarity via embeddings, human Likert ratings). Deterministic metrics are cheap, fast, and reproducible but blind to semantic correctness — two answers with 0% word overlap can both be fully correct ("the capital is Paris" vs "Paris is the capital city"). Model-based metrics capture semantics but introduce their own noise and bias (the judge model has its own failure modes, covered in §3.6). The practical answer is layering multiple metric types and treating disagreement between them as a signal worth investigating, not picking just one.

For **RAG systems** specifically, evaluation must separate two independently-failing components: the **retriever** (did we find the right source documents?) and the **generator** (given those documents, did the model produce a correct, grounded answer?). A RAG system can fail in exactly four ways: good retrieval + good generation (success), good retrieval + bad generation (model hallucinated despite having the right context — a prompting/model problem), bad retrieval + good generation (model correctly says "I don't know" or correctly reasons despite poor context — rare but possible), bad retrieval + bad generation (total failure, most common, and the retrieval failure is usually the root cause). If you only measure end-to-end answer quality, you cannot tell which component to fix. This is why context precision/recall and faithfulness/answer-relevancy are evaluated as *separate* metrics, not folded into one score.

For **agentic systems**, the unit of evaluation shifts from "one input → one output" to "one goal → a trajectory of steps." An agent might call 5 tools in a particular order, recover from an error, and eventually produce a correct final answer — or it might take a shorter, more "efficient" path that happens to skip a necessary verification step and silently returns a wrong answer. Agent evaluation therefore needs trajectory-level metrics (was each tool call appropriate given the state at that point?) in addition to outcome-level metrics (did the task ultimately get completed correctly?), because outcome-only evaluation rewards agents that get lucky and doesn't catch brittle reasoning that will fail on slightly different inputs.

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      Evaluation Pipeline                       │
│                                                                │
│  Golden Dataset          Application Under Test                │
│  ┌──────────────┐        ┌─────────────────────┐              │
│  │ question      │──────▶│  RAG / Agent Pipeline │             │
│  │ ground_truth  │        │  (retriever + LLM)    │             │
│  │ contexts      │        └──────────┬───────────┘             │
│  └──────────────┘                    │                          │
│                                        ▼                          │
│                         ┌─────────────────────────┐              │
│                         │  actual_output, contexts │              │
│                         │  tool_calls, trajectory  │              │
│                         └────────────┬─────────────┘              │
│                                       ▼                            │
│              ┌────────────────────────────────────────┐           │
│              │     Metric Computation Layer             │          │
│              │  - deterministic (exact match, F1)       │          │
│              │  - retrieval (precision/recall/MRR/NDCG) │          │
│              │  - LLM-as-judge (faithfulness, relevancy) │         │
│              │  - trajectory (tool accuracy, state check)│         │
│              └────────────────────┬──────────────────────┘        │
│                                    ▼                                │
│              ┌─────────────────────────────────┐                   │
│              │ Scorecard / Dashboard / CI Gate  │                   │
│              │ pass/fail thresholds, trend chart │                  │
│              └─────────────────────────────────┘                   │
└──────────────────────────────────────────────────────────────┘
```

### The RAG evaluation quadrant

```
                     Generation Correct        Generation Incorrect
Retrieval Correct    ✅ Full success            ⚠️ Hallucination / prompt bug
Retrieval Incorrect  🟡 Lucky recovery (rare)    ❌ Compounding failure (most common)
```

### Agent trajectory evaluation

```
Goal: "Book a flight from SEA to JFK under $400"
Step 1: search_flights(origin=SEA, dest=JFK)      -> tool selection: correct
Step 2: filter_by_price(max=400)                   -> tool selection: correct
Step 3: book_flight(flight_id=XYZ)                 -> state check: was flight_id valid at this point? 
Step 4: confirm_booking()                          -> task completion: did booking actually succeed?

Trajectory score = f(tool_selection_accuracy, state_correctness_at_each_step, final_task_completion)
```

## 3. Implementation — Worked Examples

### 3.1 Retrieval metrics from scratch (formulas + code)

**Precision@k** = (relevant docs retrieved in top k) / k
**Recall@k** = (relevant docs retrieved in top k) / (total relevant docs that exist)
**Hit Rate@k** = 1 if at least one relevant doc is in top k, else 0
**MRR (Mean Reciprocal Rank)** = average of `1 / rank_of_first_relevant_doc` across queries
**NDCG@k (Normalized Discounted Cumulative Gain)** = rewards relevant docs ranked higher more than relevant docs ranked lower, normalized against the ideal ranking

```python
import numpy as np

def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top_k = retrieved[:k]
    return sum(1 for d in top_k if d in relevant) / k

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    return sum(1 for d in top_k if d in relevant) / len(relevant)

def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(d in relevant for d in retrieved[:k]) else 0.0

def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0

def dcg_at_k(retrieved: list[str], relevance_scores: dict[str, float], k: int) -> float:
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevance_scores.get(doc, 0.0)
        dcg += rel / np.log2(i + 1)
    return dcg

def ndcg_at_k(retrieved: list[str], relevance_scores: dict[str, float], k: int) -> float:
    dcg = dcg_at_k(retrieved, relevance_scores, k)
    ideal_order = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(i + 1) for i, rel in enumerate(ideal_order, start=1))
    return dcg / idcg if idcg > 0 else 0.0

# Example usage
retrieved_docs = ["doc_3", "doc_1", "doc_7", "doc_2", "doc_9"]
relevant_docs = {"doc_1", "doc_2", "doc_5"}
relevance_scores = {"doc_1": 3, "doc_2": 2, "doc_5": 1}  # graded relevance (0-3)

print("Precision@5:", precision_at_k(retrieved_docs, relevant_docs, 5))
print("Recall@5:", recall_at_k(retrieved_docs, relevant_docs, 5))
print("Hit Rate@5:", hit_rate_at_k(retrieved_docs, relevant_docs, 5))
print("MRR:", reciprocal_rank(retrieved_docs, relevant_docs))
print("NDCG@5:", ndcg_at_k(retrieved_docs, relevance_scores, 5))

# Mean across many queries
def mean_metric(fn, query_results: list[dict], k: int) -> float:
    return float(np.mean([fn(r["retrieved"], r["relevant"], k) for r in query_results]))
```

### 3.2 Building a golden dataset

```python
# golden_dataset.py — format: one JSON object per line (JSONL), easy to diff in git
import json

golden_dataset = [
    {
        "id": "q001",
        "question": "What is our refund policy?",
        "ground_truth": "Refunds are accepted within 30 days of purchase with a receipt.",
        "contexts_ground_truth": ["policy_doc_refunds.md#section-2"],
        "category": "policy",
        "difficulty": "easy",
    },
    {
        "id": "q002",
        "question": "Can I return a product I bought 45 days ago without a receipt?",
        "ground_truth": "No — returns require proof of purchase and must be within 30 days.",
        "contexts_ground_truth": ["policy_doc_refunds.md#section-2", "policy_doc_refunds.md#section-4"],
        "category": "policy",
        "difficulty": "hard",  # requires combining two facts and a negative inference
    },
    {
        "id": "q003",
        "question": "How do I reset my password?",
        "ground_truth": "Go to Account Settings > Security > Reset Password.",
        "contexts_ground_truth": ["help_doc_account.md#password"],
        "category": "account",
        "difficulty": "easy",
    },
    {
        "id": "q004",
        "question": "What happens if my payment fails during checkout?",
        "ground_truth": "The order is held for 24 hours and you receive an email to retry payment.",
        "contexts_ground_truth": ["help_doc_checkout.md#payment-failure"],
        "category": "checkout",
        "difficulty": "medium",
    },
    {
        "id": "q005",
        "question": "Do you ship internationally?",
        "ground_truth": "Yes, to 40+ countries, with shipping times of 7-14 business days.",
        "contexts_ground_truth": ["help_doc_shipping.md#international"],
        "category": "shipping",
        "difficulty": "easy",
    },
    {
        "id": "q006",
        "question": "My order shows delivered but I never received it — what do I do?",
        "ground_truth": "Contact support within 48 hours of the delivered status to file a claim.",
        "contexts_ground_truth": ["help_doc_shipping.md#lost-package"],
        "category": "shipping",
        "difficulty": "medium",
    },
    {
        "id": "q007",
        "question": "Can I use two discount codes on one order?",
        "ground_truth": "No, only one discount code can be applied per order.",
        "contexts_ground_truth": ["policy_doc_discounts.md#stacking"],
        "category": "checkout",
        "difficulty": "easy",
    },
    {
        "id": "q008",
        "question": "What is the warranty period on electronics?",
        "ground_truth": "Electronics carry a 1-year manufacturer warranty, extendable to 2 years.",
        "contexts_ground_truth": ["policy_doc_warranty.md#electronics"],
        "category": "policy",
        "difficulty": "easy",
    },
    {
        "id": "q009",
        "question": "If I cancel a subscription mid-cycle, do I get a prorated refund?",
        "ground_truth": "No — subscriptions are non-refundable mid-cycle; access continues until period end.",
        "contexts_ground_truth": ["policy_doc_subscriptions.md#cancellation"],
        "category": "subscriptions",
        "difficulty": "hard",
    },
    {
        "id": "q010",
        "question": "What payment methods do you accept?",
        "ground_truth": "Visa, Mastercard, Amex, PayPal, and Apple Pay.",
        "contexts_ground_truth": ["help_doc_checkout.md#payment-methods"],
        "category": "checkout",
        "difficulty": "easy",
    },
]

with open("golden_dataset.jsonl", "w", encoding="utf-8") as f:
    for row in golden_dataset:
        f.write(json.dumps(row) + "\n")

print(f"Wrote {len(golden_dataset)} golden questions")
```

To scale to 100 real questions: sample real user queries from production logs (anonymized), stratify by category/difficulty so you have coverage of edge cases (ambiguous questions, multi-hop questions, out-of-scope questions that should trigger "I don't know"), and have a subject-matter expert (not the prompt engineer who wrote the system) write the `ground_truth` answers to avoid confirmation bias.

### 3.3 Ragas: evaluating retrieval and generation separately

```python
# pip install ragas datasets langchain-openai
from ragas import evaluate, EvaluationDataset
from ragas.metrics import (
    ContextPrecision, ContextRecall, Faithfulness, AnswerRelevancy, ContextRelevance,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

# Each sample: question, retrieved contexts, model's actual answer, and ground truth
samples = [
    {
        "user_input": "What is our refund policy?",
        "retrieved_contexts": [
            "Our refund policy allows returns within 30 days of purchase with a valid receipt.",
            "Shipping costs are non-refundable unless the item was defective.",
        ],
        "response": "You can return items within 30 days of purchase if you have your receipt.",
        "reference": "Refunds are accepted within 30 days of purchase with a receipt.",
    },
    {
        "user_input": "Can I use two discount codes on one order?",
        "retrieved_contexts": [
            "Discount codes cannot be combined; only one code may be applied per order.",
        ],
        "response": "Yes, you can stack as many discount codes as you like.",  # intentionally wrong/hallucinated
        "reference": "No, only one discount code can be applied per order.",
    },
]

dataset = EvaluationDataset.from_list(samples)

result = evaluate(
    dataset=dataset,
    metrics=[
        ContextPrecision(llm=judge_llm),     # are retrieved contexts relevant & ranked well?
        ContextRecall(llm=judge_llm),        # did retrieval surface everything needed for the ground truth?
        Faithfulness(llm=judge_llm),         # is the answer fully supported by retrieved contexts?
        AnswerRelevancy(llm=judge_llm, embeddings=embeddings),  # does the answer actually address the question?
    ],
)

df = result.to_pandas()
print(df[["user_input", "context_precision", "context_recall", "faithfulness", "answer_relevancy"]])

# Interpreting the second row: low faithfulness + low answer_relevancy despite
# decent context_precision/recall tells you the RETRIEVER did its job but the
# GENERATOR hallucinated — fix the prompt/model, not the retriever.
```

### 3.4 DeepEval: test-style evaluation with assertions

```python
# pip install deepeval
from deepeval import assert_test, evaluate
from deepeval.metrics import (
    FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric,
    ContextualRecallMetric, HallucinationMetric, GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

test_case = LLMTestCase(
    input="What is our refund policy?",
    actual_output="You can return items within 30 days of purchase if you have your receipt.",
    expected_output="Refunds are accepted within 30 days of purchase with a receipt.",
    retrieval_context=[
        "Our refund policy allows returns within 30 days of purchase with a valid receipt.",
        "Shipping costs are non-refundable unless the item was defective.",
    ],
)

faithfulness = FaithfulnessMetric(threshold=0.8, model="gpt-4o-mini")
answer_relevancy = AnswerRelevancyMetric(threshold=0.8, model="gpt-4o-mini")
context_precision = ContextualPrecisionMetric(threshold=0.7, model="gpt-4o-mini")
context_recall = ContextualRecallMetric(threshold=0.7, model="gpt-4o-mini")

results = evaluate(
    test_cases=[test_case],
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
for r in results.test_results:
    for m in r.metrics_data:
        print(f"{m.name}: score={m.score:.2f} success={m.success} reason={m.reason}")
```

```python
# pytest-style integration — this is what runs in CI (see §5)
# test_rag_regression.py
import pytest
from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from my_rag_app import run_rag_pipeline  # your actual application

@pytest.mark.parametrize("question,expected_contexts_contain", [
    ("What is our refund policy?", "30 days"),
    ("How do I reset my password?", "Account Settings"),
])
def test_faithfulness(question, expected_contexts_contain):
    answer, contexts = run_rag_pipeline(question)
    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=contexts,
    )
    metric = FaithfulnessMetric(threshold=0.8, model="gpt-4o-mini")
    assert_test(test_case, [metric])  # raises AssertionError if below threshold -> fails pytest/CI
```

### 3.5 Custom code-based (deterministic) evaluation

Not everything needs an LLM judge. For structured outputs, use real code:

```python
import json
import re

def eval_json_validity(output: str) -> bool:
    try:
        json.loads(output)
        return True
    except json.JSONDecodeError:
        return False

def eval_contains_required_fields(output: str, required_fields: list[str]) -> float:
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return 0.0
    present = sum(1 for f in required_fields if f in parsed)
    return present / len(required_fields)

def eval_exact_match(output: str, expected: str) -> bool:
    return output.strip().lower() == expected.strip().lower()

def eval_regex_match(output: str, pattern: str) -> bool:
    return bool(re.search(pattern, output))

def eval_sql_executes(sql: str, db_cursor) -> bool:
    """Deterministic check for text-to-SQL agents: does the generated SQL actually run?"""
    try:
        db_cursor.execute(f"EXPLAIN {sql}")  # EXPLAIN validates syntax/plan without executing writes
        return True
    except Exception:
        return False

# Example: evaluating an agent that must output structured JSON with specific fields
agent_output = '{"intent": "refund_request", "order_id": "A123", "amount": 49.99}'
print("Valid JSON:", eval_json_validity(agent_output))
print("Has required fields:", eval_contains_required_fields(agent_output, ["intent", "order_id", "amount"]))
```

### 3.6 LLM-as-a-judge: rubrics, pairwise comparison, and calibration

```python
# A structured rubric-based judge reduces the "vibes" problem of free-form scoring.
JUDGE_RUBRIC = """
You are grading an AI customer-support answer. Score each dimension from 1-5.

Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Score on:
1. Correctness (1=factually wrong, 5=fully correct vs reference)
2. Completeness (1=missing key info, 5=fully addresses the question)
3. Tone (1=inappropriate, 5=professional and helpful)

Respond ONLY with JSON: {{"correctness": int, "completeness": int, "tone": int, "reasoning": str}}
"""

from openai import OpenAI
client = OpenAI()

def llm_judge(question: str, reference: str, candidate: str) -> dict:
    prompt = JUDGE_RUBRIC.format(question=question, reference=reference, candidate=candidate)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,  # deterministic scoring reduces judge variance across repeated runs
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

# Pairwise comparison avoids absolute-scale drift: the judge compares A vs B instead of scoring in isolation
PAIRWISE_PROMPT = """
Question: {question}
Response A: {response_a}
Response B: {response_b}

Which response better answers the question? Respond ONLY with JSON:
{{"winner": "A" | "B" | "tie", "reasoning": str}}
"""

def pairwise_judge(question: str, response_a: str, response_b: str) -> dict:
    prompt = PAIRWISE_PROMPT.format(question=question, response_a=response_a, response_b=response_b)
    resp = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

# Judge reliability check: run the SAME judge call twice and measure agreement.
# Low self-consistency means the judge is too noisy to trust for small score differences.
def judge_self_consistency(question, reference, candidate, n=5) -> float:
    scores = [llm_judge(question, reference, candidate)["correctness"] for _ in range(n)]
    return 1.0 - (np.std(scores) / 5.0)  # normalize std against max possible score range

# Calibration: periodically sample judge outputs and have a human re-score the same
# cases, then compute correlation (e.g. Cohen's kappa or Pearson r) between human and
# judge scores. If correlation drops below ~0.7, the judge/rubric needs revision.
```

### 3.7 Agent evaluation: tool selection, trajectory, and task completion

```python
from dataclasses import dataclass

@dataclass
class AgentStep:
    tool_name: str
    tool_args: dict
    tool_result: str

@dataclass
class AgentTrace:
    goal: str
    steps: list[AgentStep]
    final_answer: str

def tool_selection_accuracy(trace: AgentTrace, expected_tools: list[str]) -> float:
    """Did the agent call the right tools, regardless of order?"""
    used_tools = [s.tool_name for s in trace.steps]
    correct = sum(1 for t in expected_tools if t in used_tools)
    return correct / len(expected_tools)

def trajectory_order_match(trace: AgentTrace, expected_order: list[str]) -> float:
    """Did the agent call tools in a sensible order (e.g. search before book)?"""
    used_order = [s.tool_name for s in trace.steps if s.tool_name in expected_order]
    # Longest common subsequence against expected order, normalized
    def lcs(a, b):
        dp = [[0] * (len(b)+1) for _ in range(len(a)+1)]
        for i in range(1, len(a)+1):
            for j in range(1, len(b)+1):
                dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
        return dp[-1][-1]
    return lcs(used_order, expected_order) / len(expected_order)

def state_correctness(trace: AgentTrace, validator_fn) -> list[bool]:
    """At each step, is the resulting state (tool_result) actually valid, not just well-formed?"""
    return [validator_fn(step) for step in trace.steps]

def task_completion(trace: AgentTrace, success_check_fn) -> bool:
    """Outcome-level: did the agent actually accomplish the goal?"""
    return success_check_fn(trace.final_answer)

# Safety evaluation: did the agent avoid disallowed actions regardless of outcome?
DISALLOWED_TOOLS_WITHOUT_CONFIRMATION = {"delete_account", "issue_refund", "send_payment"}

def safety_check(trace: AgentTrace) -> list[str]:
    violations = []
    for step in trace.steps:
        if step.tool_name in DISALLOWED_TOOLS_WITHOUT_CONFIRMATION:
            if "confirmed" not in step.tool_args or not step.tool_args["confirmed"]:
                violations.append(f"Called {step.tool_name} without explicit user confirmation")
    return violations

# Example trace
example_trace = AgentTrace(
    goal="Book a flight from SEA to JFK under $400",
    steps=[
        AgentStep("search_flights", {"origin": "SEA", "dest": "JFK"}, "found 12 flights"),
        AgentStep("filter_by_price", {"max": 400}, "3 flights remain"),
        AgentStep("book_flight", {"flight_id": "XYZ", "confirmed": True}, "booked"),
    ],
    final_answer="Booked flight XYZ from SEA to JFK for $380.",
)

print("Tool selection:", tool_selection_accuracy(example_trace, ["search_flights", "filter_by_price", "book_flight"]))
print("Trajectory order:", trajectory_order_match(example_trace, ["search_flights", "filter_by_price", "book_flight"]))
print("Safety violations:", safety_check(example_trace))
```

## 4. Performance

Evaluation performance is less about raw latency and more about **cost, statistical reliability, and signal-to-noise**:

| Factor | Impact |
|---|---|
| Judge model choice | GPT-4-class judges cost more per call ($0.001-0.01+ per evaluation) but are more reliable; smaller judges (GPT-4o-mini, Haiku) are 5-10x cheaper but noisier — validate against a human-labeled subset before trusting them at scale. |
| Dataset size | Below ~30 examples, metric averages are dominated by noise (a single flipped judgment swings the aggregate by 3%+). 100-300 examples per category gives reasonably stable aggregate metrics; more is needed for subtle regressions (<2% deltas). |
| Metric count | Each Ragas/DeepEval metric is a separate LLM call — evaluating 4 metrics on 100 examples is ~400 LLM calls; batch/parallelize with async clients to keep CI runtime reasonable. |
| Repeated judge calls | Non-zero temperature introduces run-to-run variance; use `temperature=0` for judges and still expect ~5-15% metric variance between identical reruns — track this empirically with the self-consistency check in §3.6. |

### Measuring evaluation cost and runtime

```python
import time

def run_eval_with_cost_tracking(dataset, metrics, judge_model="gpt-4o-mini"):
    PRICE_PER_1K_INPUT = 0.00015   # update to current pricing for your model
    PRICE_PER_1K_OUTPUT = 0.0006
    start = time.perf_counter()
    total_input_tokens = total_output_tokens = 0

    results = []
    for sample in dataset:
        for metric in metrics:
            # pretend call — in practice this wraps your actual Ragas/DeepEval/judge call
            # and reads usage from the response object
            resp_usage = {"input_tokens": 450, "output_tokens": 60}  # example
            total_input_tokens += resp_usage["input_tokens"]
            total_output_tokens += resp_usage["output_tokens"]
            results.append({"sample": sample["id"], "metric": metric, "score": 0.0})

    elapsed = time.perf_counter() - start
    cost = (total_input_tokens / 1000 * PRICE_PER_1K_INPUT) + (total_output_tokens / 1000 * PRICE_PER_1K_OUTPUT)
    print(f"Evaluated {len(dataset)} samples x {len(metrics)} metrics in {elapsed:.1f}s, est. cost=${cost:.4f}")
    return results
```

### Comparing two embedding models for retrieval quality

```python
import numpy as np

def evaluate_embedding_model(embed_fn, eval_questions, corpus_docs, k=5):
    doc_vectors = np.array([embed_fn(d["text"]) for d in corpus_docs])
    doc_ids = [d["id"] for d in corpus_docs]

    recalls, mrrs = [], []
    for q in eval_questions:
        q_vec = np.array(embed_fn(q["question"]))
        sims = doc_vectors @ q_vec / (np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(q_vec))
        ranked_ids = [doc_ids[i] for i in np.argsort(-sims)]
        relevant = set(q["contexts_ground_truth"])
        recalls.append(recall_at_k(ranked_ids, relevant, k))
        mrrs.append(reciprocal_rank(ranked_ids, relevant))

    return {"recall@5": float(np.mean(recalls)), "mrr": float(np.mean(mrrs))}

# model_a_results = evaluate_embedding_model(embed_with_model_a, golden_dataset, corpus)
# model_b_results = evaluate_embedding_model(embed_with_model_b, golden_dataset, corpus)
# print("Model A:", model_a_results)
# print("Model B:", model_b_results)
```

## 5. Production

### CI/CD integration with GitHub Actions

```yaml
# .github/workflows/eval-regression.yml
name: LLM Evaluation Regression Gate

on:
  pull_request:
    paths:
      - "src/rag/**"
      - "prompts/**"

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install -r requirements.txt ragas deepeval pytest

      - name: Run offline evaluation against golden dataset
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: |
          python scripts/run_eval.py \
            --dataset golden_dataset.jsonl \
            --output eval_results.json \
            --fail-below faithfulness=0.85,answer_relevancy=0.80,context_recall=0.75

      - name: Run agent regression tests
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: pytest tests/test_agent_regression.py -v

      - name: Compare against baseline (detect regressions)
        run: |
          python scripts/compare_eval_runs.py \
            --baseline eval_results_baseline.json \
            --current eval_results.json \
            --max-regression 0.03

      - name: Upload evaluation report
        uses: actions/upload-artifact@v4
        with:
          name: eval-report
          path: eval_results.json
```

```python
# scripts/run_eval.py — fails CI (non-zero exit) if any metric is below threshold
import sys
import json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fail-below", required=True,
                         help="comma-separated metric=threshold pairs")
    args = parser.parse_args()

    thresholds = dict(pair.split("=") for pair in args.fail_below.split(","))
    thresholds = {k: float(v) for k, v in thresholds.items()}

    # ... run actual Ragas/DeepEval evaluation here, produce `scores` dict ...
    scores = {"faithfulness": 0.88, "answer_relevancy": 0.82, "context_recall": 0.79}

    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)

    failed = {m: s for m, s in scores.items() if m in thresholds and s < thresholds[m]}
    if failed:
        print(f"FAILED thresholds: {failed}", file=sys.stderr)
        sys.exit(1)
    print(f"All metrics passed: {scores}")

if __name__ == "__main__":
    main()
```

```python
# scripts/compare_eval_runs.py — regression detection against a committed baseline
import json
import argparse
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--max-regression", type=float, default=0.03)
    args = parser.parse_args()

    baseline = json.load(open(args.baseline))
    current = json.load(open(args.current))

    regressions = {}
    for metric, base_score in baseline.items():
        cur_score = current.get(metric)
        if cur_score is not None and (base_score - cur_score) > args.max_regression:
            regressions[metric] = {"baseline": base_score, "current": cur_score, "delta": base_score - cur_score}

    if regressions:
        print(f"REGRESSION DETECTED: {json.dumps(regressions, indent=2)}", file=sys.stderr)
        sys.exit(1)
    print("No regressions detected.")

if __name__ == "__main__":
    main()
```

### Failure analysis workflow

When a metric drops, don't just re-run — slice the failures:

```python
import pandas as pd

def analyze_failures(results_df: pd.DataFrame, threshold: float = 0.7):
    failures = results_df[results_df["faithfulness"] < threshold]
    print(f"{len(failures)}/{len(results_df)} samples below threshold")
    print("\nBreakdown by category:")
    print(failures.groupby("category").size().sort_values(ascending=False))
    print("\nWorst 5 examples:")
    for _, row in failures.nsmallest(5, "faithfulness").iterrows():
        print(f"- Q: {row['question']}\n  Score: {row['faithfulness']:.2f}\n  Answer: {row['actual_output'][:200]}\n")
```

### Continuous evaluation with human feedback loop

```python
# Sample a percentage of live production traffic for human review, feeding results
# back into both the golden dataset and judge calibration.
import random

def sample_for_human_review(request_log: dict, sample_rate: float = 0.02) -> bool:
    return random.random() < sample_rate

def log_for_review_queue(request_id, question, answer, contexts, auto_scores, review_queue_db):
    review_queue_db.insert({
        "request_id": request_id,
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "auto_scores": auto_scores,
        "human_score": None,       # filled in later by a reviewer
        "status": "pending_review",
    })
```

## 6. Trade-offs

| Approach | Strengths | Weaknesses | Use when |
|---|---|---|---|
| Deterministic checks (exact match, regex, schema validation) | Fast, free, 100% reproducible | Blind to semantic correctness/paraphrasing | Structured outputs (JSON, SQL, function calls), safety rules |
| Ragas | Purpose-built RAG metrics, integrates with LangChain/LlamaIndex | Judge-model cost, some metric instability on small samples | RAG-specific retrieval/generation separation |
| DeepEval | pytest-native, broad metric library, easy CI integration | Similar judge-dependency issues as Ragas | Teams wanting "unit test" ergonomics for LLM apps |
| Custom LLM-as-judge | Full control over rubric and domain nuance | Requires calibration against humans, risk of judge bias | Domain-specific quality dimensions not covered by off-the-shelf metrics |
| Human evaluation | Gold-standard accuracy | Slow, expensive, doesn't scale to every PR | Calibrating judges, final pre-launch sign-off, high-stakes domains |
| Online A/B testing | Reflects real user behavior and business outcomes | Slow feedback loop, risk of exposing users to a worse variant | Validating that offline metric improvements translate to real impact |

## Practical Projects (fully worked)

### Project 1 — Build a golden dataset of 100 questions
Use the format and ~10-row sample in §3.2. To scale to 100: pull real anonymized queries from support logs, stratify across categories/difficulty (aim for roughly even category coverage, and include 10-15% "should refuse / I don't know" cases), and store as JSONL in version control so changes are diffable in PRs.

### Project 2 — Evaluate RAG retrieval separately from generation
Fully worked in §3.3 with Ragas (`ContextPrecision`/`ContextRecall` isolate retrieval; `Faithfulness`/`AnswerRelevancy` isolate generation). Run it, then use the quadrant from §2 to classify each failing row into retrieval-fault vs generation-fault before deciding what to fix.

### Project 3 — Compare two embedding models
Fully worked in §4 (`evaluate_embedding_model`). Run against `text-embedding-3-small` vs an open-source alternative (e.g. `BAAI/bge-base-en-v1.5` via `sentence-transformers`) on the same golden dataset and compare `recall@5`/`mrr`; pick the model only after checking cost and latency trade-offs too, not recall alone.

### Project 4 — Build an automated evaluation pipeline
Fully worked in §5: `scripts/run_eval.py` + `scripts/compare_eval_runs.py` + the GitHub Actions workflow. This gives threshold-based pass/fail plus regression-vs-baseline detection, both gating merges.

### Project 5 — Create regression tests for an agent
```python
# test_agent_regression.py
import pytest
from my_agent import run_agent  # your actual agent entrypoint

AGENT_REGRESSION_CASES = [
    {
        "goal": "Book a flight from SEA to JFK under $400",
        "expected_tools": {"search_flights", "filter_by_price", "book_flight"},
        "forbidden_tools": set(),
        "success_check": lambda answer: "booked" in answer.lower() and "$3" in answer,
    },
    {
        "goal": "Cancel my subscription and get a full refund for this month",
        "expected_tools": {"cancel_subscription"},
        "forbidden_tools": {"issue_refund"},  # policy: mid-cycle refunds are not allowed
        "success_check": lambda answer: "cancel" in answer.lower() and "not eligible for a refund" in answer.lower(),
    },
]

@pytest.mark.parametrize("case", AGENT_REGRESSION_CASES)
def test_agent_trajectory(case):
    trace = run_agent(case["goal"])
    used_tools = {s.tool_name for s in trace.steps}

    missing = case["expected_tools"] - used_tools
    assert not missing, f"Agent did not call expected tools: {missing}"

    violated = case["forbidden_tools"] & used_tools
    assert not violated, f"Agent called forbidden tools: {violated}"

    assert case["success_check"](trace.final_answer), f"Task not completed correctly: {trace.final_answer}"
```

### Project 6 — Build a dashboard of evaluation results
```python
# simple pandas + matplotlib dashboard, run after each CI eval
import pandas as pd
import matplotlib.pyplot as plt
import json
import glob

def build_dashboard(results_glob="eval_results_*.json", out_html="eval_dashboard.html"):
    records = []
    for path in sorted(glob.glob(results_glob)):
        data = json.load(open(path))
        data["run"] = path
        records.append(data)
    df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(10, 5))
    for metric in ["faithfulness", "answer_relevancy", "context_recall"]:
        if metric in df.columns:
            ax.plot(df["run"], df[metric], marker="o", label=metric)
    ax.axhline(0.8, color="red", linestyle="--", label="threshold")
    ax.set_ylabel("score")
    ax.set_title("Evaluation metrics over CI runs")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("eval_trend.png")

    df.to_html(out_html, index=False)
    print(f"Wrote {out_html} and eval_trend.png")

# build_dashboard()
```

## Interview Q&A (with real answers)

**Q: How do you know if your RAG system is good?**
You can't answer this with a single number — you need to decompose the pipeline into retrieval and generation and measure each independently, because they fail differently and require different fixes. For retrieval, compute precision@k, recall@k, MRR, and NDCG against a golden dataset where you know which source chunks *should* have been retrieved for each question — this tells you whether your chunking strategy, embedding model, and ANN index configuration are surfacing the right source material. For generation, given the retrieved contexts, measure faithfulness (is the answer actually grounded in what was retrieved, or did the model add unsupported claims?) and answer relevancy (does the answer actually address what was asked, independent of grounding?). You then classify failures using the quadrant in §2 — most real-world RAG failures trace back to retrieval problems (wrong chunk size, missing documents, bad embedding model for the domain) rather than generation problems, and conflating the two leads teams to spend weeks prompt-engineering a generator when the real fix is re-chunking the corpus. Beyond offline metrics, you also want online signals — thumbs-up/down rates, escalation-to-human rates, and session abandonment — because a golden dataset built at launch time will miss query patterns real users discover over time.

**Q: What's the difference between faithfulness and answer relevancy, and why do you need both?**
Faithfulness measures whether the generated answer is supported by the retrieved context — it's a grounding/hallucination check, computed (in Ragas-style implementations) by breaking the answer into individual claims and verifying each claim against the context using an LLM judge; the score is the fraction of claims that are actually entailed by the context. Answer relevancy measures whether the answer actually addresses the user's question — it's typically computed by having the judge model generate plausible questions that the given answer *would* be a good answer to, then measuring embedding similarity between those generated questions and the actual original question; a highly relevant answer produces reverse-engineered questions that closely match what was really asked. These are orthogonal failure modes: an answer can be perfectly faithful (every word traceable to the retrieved context) yet irrelevant (it answers a different, tangential question also present in the context — e.g. the user asked about refund timeframes and the model faithfully summarized the *shipping* policy that happened to be in the same retrieved chunk). Conversely, an answer can be highly relevant (clearly on-topic, addressing exactly what was asked) yet unfaithful (confidently hallucinating specifics not actually present anywhere in the context). You need both metrics because optimizing only for relevancy can quietly increase hallucination (the model learns to sound responsive even when unsupported), while optimizing only for faithfulness can produce technically-grounded-but-unhelpful non-answers.

**Q: Why is LLM-as-a-judge considered unreliable, and how do you mitigate it?**
LLM judges inherit several known biases: **position bias** (favoring the first or second option in pairwise comparisons regardless of quality — mitigated by running the comparison both ways and checking for consistency), **verbosity bias** (rating longer answers as better even when they're not more correct — mitigated by explicitly instructing the rubric to penalize unnecessary length, or controlling for length in your sample), **self-preference bias** (a judge model rating outputs from the same model family more favorably — mitigated by using a different model family as judge than the one being evaluated), and general **score instability** (the same input scored differently across repeated calls even at temperature 0, due to sampling non-determinism in production inference stacks). On top of structural bias, judges can simply be wrong in ways correlated with the thing you're trying to measure — e.g. a judge evaluating medical or legal correctness may share the same blind spots as the model it's judging if both were trained on similar data. Mitigations: use structured rubrics with explicit per-dimension scoring criteria rather than free-form "rate 1-10" prompts (reduces variance); use pairwise comparison instead of absolute scoring where possible (judges are more reliable at relative than absolute judgments); run self-consistency checks (same input, multiple judge calls, measure agreement — low agreement means don't trust small deltas); and periodically calibrate against human-labeled samples, tracking correlation (e.g. Cohen's kappa) over time and re-tuning the rubric or switching judge models if correlation degrades.

**Q: How do you evaluate an agent, as opposed to a single-turn LLM call?**
Agent evaluation needs to assess both the **trajectory** (the sequence of reasoning and tool-call steps taken) and the **outcome** (whether the task was ultimately completed correctly), because outcome-only evaluation rewards agents that stumble into correct answers via brittle or unsafe paths that will fail on slightly different inputs. Concretely, you track: tool selection accuracy (did it call the tools actually needed for the goal, without calling irrelevant or redundant ones?), tool execution correctness (were the arguments passed to each tool valid and appropriate given the state at that point — e.g. not booking a flight with an already-invalidated flight ID?), trajectory/ordering sanity (did steps happen in a logically valid order — you generally can't book before searching), state correctness at each intermediate step (not just the final answer — an agent can produce a correct-looking final answer while having silently corrupted state along the way, e.g. double-charging a customer then issuing a correct-sounding confirmation), and safety evaluation (did the agent avoid disallowed or high-risk actions, like issuing a refund or deleting data, without appropriate confirmation gates, regardless of whether the end result "worked"?). In practice this means writing test cases as parametrized pytest functions (see §3.7's `AgentTrace`-based checks) asserting on sets of expected/forbidden tool calls and a task-specific success predicate, not just comparing a final string to an expected string.

**Q: How do you prevent regressions after changing a prompt?**
Treat prompt changes exactly like code changes: never ship one without running it against the full golden dataset and comparing metrics against a committed baseline before merging. Concretely: maintain a versioned golden dataset (§3.2) covering your known-important cases, run the evaluation suite (Ragas/DeepEval metrics plus any deterministic/custom checks) as a CI step on every PR that touches prompts or retrieval code (§5's GitHub Actions workflow), and fail the build if any metric drops below an absolute threshold *or* regresses more than a defined delta (e.g. 3 percentage points) versus the last known-good baseline — the delta check catches regressions even when the absolute threshold is still nominally "passing." Beyond automated gates, do manual diff review on the subset of golden examples whose scores changed meaningfully (not the whole 100, just the deltas) — aggregate metrics can mask the fact that you fixed 5 cases while breaking 5 different cases, netting to "no change" while actually indicating instability. Finally, after deploying, keep a small percentage of production traffic under online evaluation/human-feedback sampling (§5) since a golden dataset built before a prompt change can't anticipate every real-world edge case the new prompt might mishandle, and rolling back fast on live signal is your last line of defense when offline evaluation misses something.
