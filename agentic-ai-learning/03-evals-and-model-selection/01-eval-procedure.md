# 01 — Evaluation Procedure

## 📖 Concept

Evaluation is the process of systematically testing LLMs to determine which model best fits your use case. Without proper evals, you're guessing — and guessing is expensive.

> *"If you can't measure it, you can't improve it."*

### The 5-Step Evaluation Process

```
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│ 1. DEFINE    │──▶│ 2. DATASET  │──▶│ 3. METRICS  │──▶│ 4. RUN      │──▶│ 5. ANALYZE  │
│ Objectives   │   │ Create test │   │ Choose 3-5  │   │ Same test   │   │ Compare &   │
│ & targets    │   │ cases       │   │ metrics     │   │ all models  │   │ decide      │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
```

---

## Step 1: Define Objectives

Before testing anything, answer these questions:

| Question | Example Answer |
|----------|----------------|
| What task will the model do? | Customer support classification |
| What does "good" look like? | 95%+ accuracy, <500ms latency |
| What are hard requirements? | Must handle 10k queries/day |
| What's the budget? | Max $500/month |
| What's the latency tolerance? | Under 2 seconds per response |

```python
# Define your evaluation config
eval_config = {
    "task": "Customer support ticket classification",
    "categories": ["billing", "shipping", "technical", "account", "general"],
    "targets": {
        "accuracy": 0.95,      # 95% minimum
        "latency_p95_ms": 2000, # 2 seconds
        "cost_per_1k": 0.50,   # 50 cents per 1000 queries
    },
    "models_to_test": [
        "gpt-4o-mini",
        "gpt-4o",
        "claude-sonnet-4-20250514",
        "claude-haiku",
        "gemini-2.0-flash",
    ]
}
```

---

## Step 2: Create Evaluation Dataset

Your eval dataset should **mirror real production inputs**. Not public benchmarks.

```python
# Example: Classification eval dataset
eval_dataset = [
    {
        "input": "I was charged $50 twice for the same order",
        "expected_category": "billing",
        "difficulty": "easy"
    },
    {
        "input": "My package tracking says delivered but I didn't receive it",
        "expected_category": "shipping",
        "difficulty": "easy"
    },
    {
        "input": "The app crashes when I try to upload a photo in my profile settings",
        "expected_category": "technical",
        "difficulty": "medium"
    },
    {
        "input": "I want to change my payment method and also my delivery address",
        "expected_category": "billing",  # Primary intent
        "difficulty": "hard"  # Multi-intent queries are harder
    },
    # ... aim for 50-200 test cases
]
```

### Dataset Best Practices

| Practice | Why |
|----------|-----|
| Use REAL data from production logs | Reflects actual usage patterns |
| Include edge cases | Tests robustness |
| Balance across categories | Prevents bias in evaluation |
| Include "hard" cases | Differentiates strong from weak models |
| Include adversarial cases | Tests safety boundaries |
| Label with ground truth | Enables automated scoring |
| Minimum 50 test cases | Statistical significance |

---

## Step 3: Select Metrics

Choose **3-5 metrics** maximum. More metrics = harder to decide.

### Common LLM Metrics

```python
# Accuracy-based
accuracy = correct / total                    # For classification
f1_score = 2 * (precision * recall) / (precision + recall)  # For imbalanced classes

# Quality-based
relevance = llm_judge_score(response, query)  # LLM-as-judge (1-10)
faithfulness = fact_check(response, source)   # Are claims supported?

# Performance-based
latency_p50 = median(latencies)               # Typical response time
latency_p95 = percentile(latencies, 95)       # Worst case (5%)
tokens_per_second = output_tokens / time      # Throughput

# Cost-based
cost_per_query = (input_tokens * input_price + output_tokens * output_price)
monthly_cost = cost_per_query * queries_per_month
```

### Metric Selection Guide

| Task Type | Key Metrics |
|-----------|-------------|
| Classification | Accuracy, F1, Latency |
| Generation | LLM-judge score, Faithfulness, Latency |
| Summarization | ROUGE, LLM-judge, Compression ratio |
| Code generation | Pass@k, Test pass rate, Latency |
| RAG | Relevance, Faithfulness, Context precision |
| Chat | User satisfaction, Task completion rate |

---

## Step 4: Run Evaluations

```python
import time
import json
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# Models to evaluate
models = {
    "gpt-4o-mini": ChatOpenAI(model="gpt-4o-mini", temperature=0),
    "gpt-4o": ChatOpenAI(model="gpt-4o", temperature=0),
    "claude-sonnet": ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0),
}

SYSTEM_PROMPT = """Classify this customer support query into exactly one category:
billing, shipping, technical, account, general

Respond with ONLY the category name, nothing else."""

def evaluate_model(model_name: str, model, dataset: list) -> dict:
    results = []

    for item in dataset:
        start = time.time()

        response = model.invoke([
            ("system", SYSTEM_PROMPT),
            ("human", item["input"])
        ])

        latency = (time.time() - start) * 1000  # ms
        predicted = response.content.strip().lower()
        correct = predicted == item["expected_category"]

        results.append({
            "input": item["input"],
            "expected": item["expected_category"],
            "predicted": predicted,
            "correct": correct,
            "latency_ms": latency,
            "difficulty": item["difficulty"],
        })

    # Calculate metrics
    accuracy = sum(r["correct"] for r in results) / len(results)
    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    p95_latency = sorted([r["latency_ms"] for r in results])[int(len(results) * 0.95)]

    # Accuracy by difficulty
    for diff in ["easy", "medium", "hard"]:
        subset = [r for r in results if r["difficulty"] == diff]
        if subset:
            diff_acc = sum(r["correct"] for r in subset) / len(subset)
            print(f"  {model_name} accuracy ({diff}): {diff_acc:.1%}")

    return {
        "model": model_name,
        "accuracy": accuracy,
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "total_tests": len(results),
        "details": results,
    }

# Run all evaluations
all_results = {}
for name, model in models.items():
    print(f"\nEvaluating {name}...")
    all_results[name] = evaluate_model(name, model, eval_dataset)
    print(f"  Accuracy: {all_results[name]['accuracy']:.1%}")
    print(f"  Avg Latency: {all_results[name]['avg_latency_ms']:.0f}ms")
```

---

## Step 5: Analyze & Decide

```python
def print_comparison(results: dict):
    print(f"\n{'Model':<20} {'Accuracy':>10} {'Avg Latency':>12} {'P95 Latency':>12}")
    print("=" * 56)
    for name, data in results.items():
        print(f"{name:<20} {data['accuracy']:>9.1%} {data['avg_latency_ms']:>10.0f}ms {data['p95_latency_ms']:>10.0f}ms")

print_comparison(all_results)

# Output:
# Model                Accuracy  Avg Latency  P95 Latency
# ========================================================
# gpt-4o-mini              92.0%       320ms        580ms
# gpt-4o                   97.0%       890ms       1450ms
# claude-sonnet            96.0%       650ms       1100ms
```

### Decision Framework

```python
def recommend_model(results: dict, targets: dict) -> str:
    """Score each model against targets and recommend the best."""
    scores = {}
    for name, data in results.items():
        score = 0
        # Meets accuracy target?
        if data["accuracy"] >= targets["accuracy"]:
            score += 3  # High weight
        # Meets latency target?
        if data["p95_latency_ms"] <= targets["latency_p95_ms"]:
            score += 2  # Medium weight
        # Cost efficiency (lower is better)
        score += 1  # Placeholder — add real cost calculation

        scores[name] = score

    best = max(scores, key=scores.get)
    return best
```

---

## 🧪 Exercises

1. **Build an Eval Dataset**: Create 30 test cases for a task of your choice (classification, summarization, or Q&A). Include easy, medium, and hard cases.

2. **Run a Comparison**: Test 3 models on your dataset. Measure accuracy, latency, and identify where each model fails.

3. **Error Analysis**: For the worst-performing model, analyze its errors. What types of queries does it fail on? Can better prompting fix it?

---

## 🔑 Key Takeaways

- **Define targets first** — accuracy, latency, cost before testing
- **Use YOUR data** — public benchmarks ≠ your production workload
- **3-5 metrics max** — focus on what matters
- **Test on same conditions** — same prompts, same hardware, same time
- **Break down by difficulty** — easy accuracy means nothing if hard cases fail
- **Cost is a metric too** — the best model might be too expensive

---

## 🔗 References

- [LLM Evaluation Frameworks Guide 2026](https://www.mlaidigital.com/blogs/llm-model-evaluation-frameworks-a-complete-guide-for-2026)
- [LangSmith: Evaluations](https://docs.smith.langchain.com/evaluation)
- [Artificial Analysis Methodology](https://artificialanalysis.ai/methodology)

---

**Next:** [02 — Speed, Intelligence & Cost →](02-speed-intelligence-cost.md)
