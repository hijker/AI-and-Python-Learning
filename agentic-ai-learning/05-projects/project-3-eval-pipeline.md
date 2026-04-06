# Project 3 — LLM Evaluation Pipeline

## 🎯 Goal

Build an **automated evaluation pipeline** that tests multiple LLM models on your dataset and generates a comparison report with **intelligence vs speed vs cost** tradeoff curves — putting Phase 3 knowledge into code.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   Eval Pipeline                            │
│                                                            │
│  ┌─────────────┐                                          │
│  │  EVAL CONFIG │  Models, dataset, metrics, targets       │
│  └──────┬──────┘                                          │
│         │                                                  │
│         ▼                                                  │
│  ┌─────────────┐                                          │
│  │  DATASET     │  Load/create evaluation test cases       │
│  │  LOADER      │                                          │
│  └──────┬──────┘                                          │
│         │                                                  │
│         ▼  For each model...                               │
│  ┌─────────────────────────────────────────┐              │
│  │  MODEL EVALUATOR (parallel per model)    │              │
│  │                                           │              │
│  │  For each test case:                      │              │
│  │    → Send prompt                          │              │
│  │    → Measure latency                      │              │
│  │    → Track tokens                         │              │
│  │    → Score correctness                    │              │
│  └──────┬──────────────────────────────────┘              │
│         │                                                  │
│         ▼                                                  │
│  ┌─────────────┐                                          │
│  │  METRICS     │  Accuracy, latency, cost, breakdowns     │
│  │  CALCULATOR  │                                          │
│  └──────┬──────┘                                          │
│         │                                                  │
│         ▼                                                  │
│  ┌─────────────┐                                          │
│  │  REPORT      │  Markdown tables, recommendations        │
│  │  GENERATOR   │  Tradeoff analysis                       │
│  └─────────────┘                                          │
└──────────────────────────────────────────────────────────┘
```

---

## Starter Code

```python
"""
LLM Evaluation Pipeline — Capstone Project 3
=============================================
Tests N models on your dataset → generates comparison report

Run: python eval_pipeline.py
Requires: pip install langchain langchain-openai langchain-anthropic tabulate
"""

import time
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class ModelConfig:
    name: str
    provider: str       # "openai" or "anthropic"
    model_id: str
    input_price: float  # $ per 1M input tokens
    output_price: float # $ per 1M output tokens

MODELS = [
    ModelConfig("gpt-4o-mini", "openai", "gpt-4o-mini", 0.15, 0.60),
    ModelConfig("gpt-4o", "openai", "gpt-4o", 2.50, 10.00),
    ModelConfig("claude-sonnet", "anthropic", "claude-sonnet-4-20250514", 3.00, 15.00),
    # Add more models here
]

SYSTEM_PROMPT = """You are a customer support classifier.
Classify the query into exactly ONE category: billing, shipping, technical, account, general.
Respond with ONLY the category name, nothing else."""

# ============================================================
# 2. EVALUATION DATASET
# ============================================================

EVAL_DATASET = [
    # Easy
    {"input": "I was charged twice for my subscription", "expected": "billing", "difficulty": "easy"},
    {"input": "Where is my package?", "expected": "shipping", "difficulty": "easy"},
    {"input": "The app keeps crashing", "expected": "technical", "difficulty": "easy"},
    {"input": "How do I reset my password?", "expected": "account", "difficulty": "easy"},
    {"input": "What are your store hours?", "expected": "general", "difficulty": "easy"},
    {"input": "I need a refund", "expected": "billing", "difficulty": "easy"},
    {"input": "My order hasn't been shipped yet", "expected": "shipping", "difficulty": "easy"},
    {"input": "Error 500 when I try to checkout", "expected": "technical", "difficulty": "easy"},

    # Medium
    {"input": "Can I change the delivery address on my pending order?", "expected": "shipping", "difficulty": "medium"},
    {"input": "Why was I charged a different amount than shown?", "expected": "billing", "difficulty": "medium"},
    {"input": "The search feature returns no results even though products exist", "expected": "technical", "difficulty": "medium"},
    {"input": "I want to merge my two accounts into one", "expected": "account", "difficulty": "medium"},
    {"input": "Do you ship internationally?", "expected": "shipping", "difficulty": "medium"},

    # Hard (ambiguous, multi-intent)
    {"input": "I got charged for an item that was never delivered and I want a refund", "expected": "billing", "difficulty": "hard"},
    {"input": "My account was hacked and someone made purchases", "expected": "account", "difficulty": "hard"},
    {"input": "The mobile app is slow and draining my battery since the last update", "expected": "technical", "difficulty": "hard"},
    {"input": "I want to cancel my order that hasn't shipped and change my payment method for future orders", "expected": "billing", "difficulty": "hard"},

    # TODO: Add 30+ more test cases for statistical significance
]

# ============================================================
# 3. MODEL FACTORY
# ============================================================

def create_model(config: ModelConfig):
    if config.provider == "openai":
        return ChatOpenAI(model=config.model_id, temperature=0, timeout=30)
    elif config.provider == "anthropic":
        return ChatAnthropic(model=config.model_id, temperature=0, timeout=30)
    raise ValueError(f"Unknown provider: {config.provider}")

# ============================================================
# 4. EVALUATION ENGINE
# ============================================================

@dataclass
class TestResult:
    input_text: str
    expected: str
    predicted: str
    correct: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    difficulty: str
    error: str | None = None

def evaluate_single(model, system_prompt: str, test_case: dict) -> TestResult:
    """Run a single test case against a model."""
    start = time.time()

    try:
        response = model.invoke([
            ("system", system_prompt),
            ("human", test_case["input"])
        ])
        latency_ms = (time.time() - start) * 1000
        predicted = response.content.strip().lower()

        # Extract token usage
        usage = getattr(response, "usage_metadata", {}) or {}

        return TestResult(
            input_text=test_case["input"],
            expected=test_case["expected"],
            predicted=predicted,
            correct=predicted == test_case["expected"],
            latency_ms=latency_ms,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            difficulty=test_case["difficulty"],
        )
    except Exception as e:
        return TestResult(
            input_text=test_case["input"],
            expected=test_case["expected"],
            predicted="ERROR",
            correct=False,
            latency_ms=(time.time() - start) * 1000,
            input_tokens=0,
            output_tokens=0,
            difficulty=test_case["difficulty"],
            error=str(e),
        )

def evaluate_model(model_config: ModelConfig, dataset: list) -> list[TestResult]:
    """Evaluate a model on the full dataset."""
    model = create_model(model_config)
    results = []
    for item in dataset:
        result = evaluate_single(model, SYSTEM_PROMPT, item)
        results.append(result)
    return results

# ============================================================
# 5. METRICS
# ============================================================

@dataclass
class ModelMetrics:
    name: str
    accuracy: float
    accuracy_by_difficulty: dict
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    cost_per_1k_queries: float
    monthly_cost_at_10k_day: float
    error_count: int
    errors: list[dict]

def calculate_metrics(model_config: ModelConfig, results: list[TestResult]) -> ModelMetrics:
    """Calculate comprehensive metrics."""
    valid = [r for r in results if r.error is None]
    errors = [r for r in results if r.error is not None]

    accuracy = sum(r.correct for r in valid) / len(valid) if valid else 0

    # By difficulty
    acc_by_diff = {}
    for diff in ["easy", "medium", "hard"]:
        subset = [r for r in valid if r.difficulty == diff]
        acc_by_diff[diff] = sum(r.correct for r in subset) / len(subset) if subset else 0

    # Latency
    latencies = sorted([r.latency_ms for r in valid]) if valid else [0]
    avg_lat = statistics.mean(latencies)
    p50_lat = latencies[len(latencies) // 2]
    p95_lat = latencies[int(len(latencies) * 0.95)]

    # Tokens
    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)

    # Cost
    cost = (total_in / 1_000_000 * model_config.input_price) + \
           (total_out / 1_000_000 * model_config.output_price)
    cost_per_1k = (cost / len(results)) * 1000 if results else 0
    monthly = cost_per_1k * 10 * 30  # 10k/day × 30 days

    return ModelMetrics(
        name=model_config.name,
        accuracy=accuracy,
        accuracy_by_difficulty=acc_by_diff,
        avg_latency_ms=avg_lat,
        p50_latency_ms=p50_lat,
        p95_latency_ms=p95_lat,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        cost_per_1k_queries=cost_per_1k,
        monthly_cost_at_10k_day=monthly,
        error_count=len(errors),
        errors=[{"input": r.input_text, "expected": r.expected, "predicted": r.predicted}
                for r in valid if not r.correct],
    )

# ============================================================
# 6. REPORT GENERATOR
# ============================================================

def generate_report(all_metrics: list[ModelMetrics]) -> str:
    report = "# LLM Evaluation Report\n\n"
    report += f"**Dataset:** {len(EVAL_DATASET)} test cases\n"
    report += f"**Task:** Customer Support Classification\n\n"

    # Summary table
    report += "## Summary\n\n"
    report += "| Model | Accuracy | Easy | Med | Hard | Avg Latency | P95 Latency | Cost/1k | Monthly (10k/day) |\n"
    report += "|-------|----------|------|-----|------|-------------|-------------|---------|-------------------|\n"

    for m in sorted(all_metrics, key=lambda x: x.accuracy, reverse=True):
        d = m.accuracy_by_difficulty
        report += f"| {m.name} | {m.accuracy:.1%} | {d.get('easy',0):.0%} | {d.get('medium',0):.0%} | {d.get('hard',0):.0%} | {m.avg_latency_ms:.0f}ms | {m.p95_latency_ms:.0f}ms | ${m.cost_per_1k_queries:.4f} | ${m.monthly_cost_at_10k_day:.2f} |\n"

    # Winner by category
    report += "\n## Best By Category\n\n"
    best_acc = max(all_metrics, key=lambda x: x.accuracy)
    best_speed = min(all_metrics, key=lambda x: x.avg_latency_ms)
    best_cost = min(all_metrics, key=lambda x: x.cost_per_1k_queries)
    report += f"- **🧠 Best Accuracy:** {best_acc.name} ({best_acc.accuracy:.1%})\n"
    report += f"- **⚡ Best Speed:** {best_speed.name} ({best_speed.avg_latency_ms:.0f}ms)\n"
    report += f"- **💰 Best Cost:** {best_cost.name} (${best_cost.cost_per_1k_queries:.4f}/1k)\n"

    # Error analysis
    report += "\n## Error Analysis\n\n"
    for m in all_metrics:
        if m.errors:
            report += f"### {m.name} ({len(m.errors)} errors)\n"
            for err in m.errors[:5]:  # Show first 5
                report += f"- \"{err['input'][:60]}...\" → got: `{err['predicted']}`, expected: `{err['expected']}`\n"
            report += "\n"

    # Recommendation
    report += "## Recommendation\n\n"
    report += "| Priority | Recommended Model | Reason |\n"
    report += "|----------|-------------------|--------|\n"
    report += f"| Intelligence-first | {best_acc.name} | Highest accuracy ({best_acc.accuracy:.1%}) |\n"
    report += f"| Speed-first | {best_speed.name} | Lowest latency ({best_speed.avg_latency_ms:.0f}ms) |\n"
    report += f"| Cost-first | {best_cost.name} | Lowest cost (${best_cost.monthly_cost_at_10k_day:.2f}/mo) |\n"

    return report

# ============================================================
# 7. MAIN
# ============================================================

def main():
    print("=" * 60)
    print("LLM Evaluation Pipeline")
    print("=" * 60)

    all_metrics = []

    for model_config in MODELS:
        print(f"\n🔄 Evaluating {model_config.name}...", end=" ", flush=True)
        try:
            results = evaluate_model(model_config, EVAL_DATASET)
            metrics = calculate_metrics(model_config, results)
            all_metrics.append(metrics)
            print(f"✅ Accuracy: {metrics.accuracy:.1%} | Latency: {metrics.avg_latency_ms:.0f}ms")
        except Exception as e:
            print(f"❌ Failed: {e}")

    if not all_metrics:
        print("No models evaluated successfully!")
        return

    # Generate report
    report = generate_report(all_metrics)

    # Print report
    print("\n" + report)

    # Save report
    output_path = Path("eval_report.md")
    output_path.write_text(report)
    print(f"\n📄 Report saved to {output_path}")

    # Save raw data
    raw_path = Path("eval_raw.json")
    raw_data = [{
        "name": m.name,
        "accuracy": m.accuracy,
        "accuracy_by_difficulty": m.accuracy_by_difficulty,
        "avg_latency_ms": m.avg_latency_ms,
        "p95_latency_ms": m.p95_latency_ms,
        "cost_per_1k": m.cost_per_1k_queries,
        "monthly_cost": m.monthly_cost_at_10k_day,
    } for m in all_metrics]
    raw_path.write_text(json.dumps(raw_data, indent=2))
    print(f"📊 Raw data saved to {raw_path}")

if __name__ == "__main__":
    main()
```

---

## Extension Ideas

| Extension | Difficulty |
|-----------|------------|
| Add more models (Gemini, Llama, Mistral) | Easy |
| Expand dataset to 100+ test cases | Easy |
| Add LLM-as-judge for generation quality | Medium |
| Generate charts with matplotlib/plotly | Medium |
| Add async evaluation (faster parallel testing) | Medium |
| Integrate with LangSmith for eval storage | Medium |
| Add domain-specific eval (RAG, code gen) | Hard |
| Build a web UI for results | Hard |

---

## Checklist

- [ ] Test 3+ models on your dataset
- [ ] Track accuracy, latency, and cost
- [ ] Break down accuracy by difficulty
- [ ] Include error analysis
- [ ] Generate a recommendation based on priorities
- [ ] Save report as markdown
- [ ] Expand dataset to 50+ test cases
- [ ] Add at least one additional task type (not just classification)

---

## 🎓 Congratulations!

If you've completed all three projects, you've built:

1. **Research Agent** — Orchestrator-Worker + Tool Use + Reflection
2. **Code Review Agent** — Routing + Parallelization + Evaluator-Optimizer
3. **Eval Pipeline** — Model comparison with speed/intelligence/cost analysis

You now have hands-on experience with the **most important agentic AI patterns** and can build production-grade agent systems.

### What's Next?

- **Deploy** one of these agents as a web service (FastAPI + LangServe)
- **Contribute** to open-source agent frameworks
- **Build** a custom agent for your specific domain
- **Stay current** — the field moves fast, re-evaluate every 3-6 months

---

**🔙 Back to:** [README — Master Roadmap](../README.md)
