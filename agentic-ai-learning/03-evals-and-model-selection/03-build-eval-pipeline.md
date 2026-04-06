# 03 — Build Your Eval Pipeline

## 📖 Concept

An eval pipeline is an automated system that tests models on your data and produces a comparison report. Build once, reuse whenever new models launch or your requirements change.

---

## 🐍 Complete Eval Pipeline

```python
"""
LLM Evaluation Pipeline
========================
Tests multiple models on your dataset and generates a comparison report.

Usage:
    python eval_pipeline.py

Requirements:
    pip install langchain langchain-openai langchain-anthropic pandas tabulate
"""

import time
import json
import asyncio
from dataclasses import dataclass, field, asdict
from typing import Any
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class EvalConfig:
    task_name: str = "Customer Support Classification"
    system_prompt: str = """Classify this customer query into exactly one category:
billing, shipping, technical, account, general
Respond with ONLY the category name."""
    models: dict = field(default_factory=lambda: {
        "gpt-4o-mini": {"provider": "openai", "model": "gpt-4o-mini"},
        "gpt-4o": {"provider": "openai", "model": "gpt-4o"},
        "claude-sonnet": {"provider": "anthropic", "model": "claude-sonnet-4-20250514"},
    })
    # Approximate pricing ($/1M tokens)
    pricing: dict = field(default_factory=lambda: {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "claude-sonnet": {"input": 3.00, "output": 15.00},
    })


# ============================================================
# 2. EVALUATION DATASET
# ============================================================

EVAL_DATASET = [
    {"input": "I was charged twice for my subscription", "expected": "billing", "difficulty": "easy"},
    {"input": "Where is my package? Order #12345", "expected": "shipping", "difficulty": "easy"},
    {"input": "The app crashes when I upload photos", "expected": "technical", "difficulty": "easy"},
    {"input": "How do I reset my password?", "expected": "account", "difficulty": "easy"},
    {"input": "I need a refund for order #67890", "expected": "billing", "difficulty": "easy"},
    {"input": "My delivery address is wrong", "expected": "shipping", "difficulty": "medium"},
    {"input": "The website is very slow today", "expected": "technical", "difficulty": "medium"},
    {"input": "Can I change my email address?", "expected": "account", "difficulty": "medium"},
    {"input": "I want to cancel and get my money back for undelivered items",
     "expected": "billing", "difficulty": "hard"},
    {"input": "The tracking says delivered but I didn't get it and I want a refund",
     "expected": "shipping", "difficulty": "hard"},
    # Add more test cases for statistical significance (50+ recommended)
]


# ============================================================
# 3. MODEL FACTORY
# ============================================================

def create_model(config: dict):
    """Create a LangChain model from config."""
    if config["provider"] == "openai":
        return ChatOpenAI(model=config["model"], temperature=0)
    elif config["provider"] == "anthropic":
        return ChatAnthropic(model=config["model"], temperature=0)
    else:
        raise ValueError(f"Unknown provider: {config['provider']}")


# ============================================================
# 4. EVALUATION ENGINE
# ============================================================

@dataclass
class EvalResult:
    model_name: str
    input_text: str
    expected: str
    predicted: str
    correct: bool
    latency_ms: float
    difficulty: str
    input_tokens: int = 0
    output_tokens: int = 0

def run_single_eval(model, model_name: str, system_prompt: str, item: dict) -> EvalResult:
    """Evaluate a single test case."""
    start = time.time()

    response = model.invoke([
        ("system", system_prompt),
        ("human", item["input"])
    ])

    latency_ms = (time.time() - start) * 1000
    predicted = response.content.strip().lower()

    # Extract token usage if available
    usage = getattr(response, "usage_metadata", {}) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    return EvalResult(
        model_name=model_name,
        input_text=item["input"],
        expected=item["expected"],
        predicted=predicted,
        correct=predicted == item["expected"],
        latency_ms=latency_ms,
        difficulty=item["difficulty"],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def run_model_eval(model_name: str, model_config: dict, config: EvalConfig) -> list[EvalResult]:
    """Evaluate a single model on the full dataset."""
    model = create_model(model_config)
    results = []

    for item in EVAL_DATASET:
        result = run_single_eval(model, model_name, config.system_prompt, item)
        results.append(result)

    return results


# ============================================================
# 5. METRICS CALCULATOR
# ============================================================

@dataclass
class ModelMetrics:
    model: str
    accuracy: float
    accuracy_easy: float
    accuracy_medium: float
    accuracy_hard: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost_per_1k: float
    total_tests: int
    errors: list[dict] = field(default_factory=list)

def calculate_metrics(results: list[EvalResult], pricing: dict) -> ModelMetrics:
    """Calculate comprehensive metrics from eval results."""
    model_name = results[0].model_name

    # Accuracy
    accuracy = sum(r.correct for r in results) / len(results)

    # Accuracy by difficulty
    def acc_for(diff):
        subset = [r for r in results if r.difficulty == diff]
        return sum(r.correct for r in subset) / len(subset) if subset else 0

    # Latency
    latencies = sorted([r.latency_ms for r in results])
    avg_latency = sum(latencies) / len(latencies)
    p50_latency = latencies[len(latencies) // 2]
    p95_latency = latencies[int(len(latencies) * 0.95)]

    # Tokens
    total_input = sum(r.input_tokens for r in results)
    total_output = sum(r.output_tokens for r in results)

    # Cost estimate
    price = pricing.get(model_name, {"input": 0, "output": 0})
    cost = (total_input / 1_000_000 * price["input"]) + \
           (total_output / 1_000_000 * price["output"])
    cost_per_1k = (cost / len(results)) * 1000 if len(results) > 0 else 0

    # Error analysis
    errors = [
        {"input": r.input_text, "expected": r.expected, "predicted": r.predicted, "difficulty": r.difficulty}
        for r in results if not r.correct
    ]

    return ModelMetrics(
        model=model_name,
        accuracy=accuracy,
        accuracy_easy=acc_for("easy"),
        accuracy_medium=acc_for("medium"),
        accuracy_hard=acc_for("hard"),
        avg_latency_ms=avg_latency,
        p50_latency_ms=p50_latency,
        p95_latency_ms=p95_latency,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        estimated_cost_per_1k=cost_per_1k,
        total_tests=len(results),
        errors=errors,
    )


# ============================================================
# 6. REPORT GENERATOR
# ============================================================

def generate_report(all_metrics: list[ModelMetrics], config: EvalConfig) -> str:
    """Generate a markdown comparison report."""
    report = f"# Eval Report: {config.task_name}\n\n"
    report += f"Dataset size: {all_metrics[0].total_tests} test cases\n\n"

    # Summary table
    report += "## Summary\n\n"
    report += f"| Model | Accuracy | Easy | Med | Hard | Avg Latency | P95 Latency | Cost/1k |\n"
    report += f"|-------|----------|------|-----|------|-------------|-------------|----------|\n"

    for m in sorted(all_metrics, key=lambda x: x.accuracy, reverse=True):
        report += f"| {m.model} | {m.accuracy:.1%} | {m.accuracy_easy:.1%} | {m.accuracy_medium:.1%} | {m.accuracy_hard:.1%} | {m.avg_latency_ms:.0f}ms | {m.p95_latency_ms:.0f}ms | ${m.estimated_cost_per_1k:.4f} |\n"

    # Error analysis
    report += "\n## Error Analysis\n\n"
    for m in all_metrics:
        if m.errors:
            report += f"### {m.model} ({len(m.errors)} errors)\n"
            for err in m.errors:
                report += f"- [{err['difficulty']}] \"{err['input'][:60]}...\" → predicted: {err['predicted']}, expected: {err['expected']}\n"
            report += "\n"

    # Recommendation
    report += "## Recommendation\n\n"
    best_accuracy = max(all_metrics, key=lambda x: x.accuracy)
    best_speed = min(all_metrics, key=lambda x: x.avg_latency_ms)
    best_cost = min(all_metrics, key=lambda x: x.estimated_cost_per_1k)

    report += f"- **Best Accuracy**: {best_accuracy.model} ({best_accuracy.accuracy:.1%})\n"
    report += f"- **Best Speed**: {best_speed.model} ({best_speed.avg_latency_ms:.0f}ms avg)\n"
    report += f"- **Best Cost**: {best_cost.model} (${best_cost.estimated_cost_per_1k:.4f}/1k queries)\n"

    return report


# ============================================================
# 7. MAIN
# ============================================================

def main():
    config = EvalConfig()

    print(f"Starting evaluation: {config.task_name}")
    print(f"Models: {list(config.models.keys())}")
    print(f"Dataset: {len(EVAL_DATASET)} test cases\n")

    all_metrics = []

    for model_name, model_config in config.models.items():
        print(f"Evaluating {model_name}...", end=" ")
        results = run_model_eval(model_name, model_config, config)
        metrics = calculate_metrics(results, config.pricing)
        all_metrics.append(metrics)
        print(f"Accuracy: {metrics.accuracy:.1%}, Latency: {metrics.avg_latency_ms:.0f}ms")

    # Generate report
    report = generate_report(all_metrics, config)
    print("\n" + report)

    # Save report
    with open("eval_report.md", "w") as f:
        f.write(report)
    print("\nReport saved to eval_report.md")

if __name__ == "__main__":
    main()
```

---

## Using LangSmith for Evals (Production Approach)

```python
from langsmith import Client
from langsmith.evaluation import evaluate

client = Client()

# Create a dataset in LangSmith
dataset = client.create_dataset("support-classification-v1")
for item in EVAL_DATASET:
    client.create_example(
        dataset_id=dataset.id,
        inputs={"query": item["input"]},
        outputs={"category": item["expected"]},
    )

# Define evaluator
def accuracy_evaluator(run, example):
    predicted = run.outputs["output"].strip().lower()
    expected = example.outputs["category"]
    return {"score": 1.0 if predicted == expected else 0.0, "key": "accuracy"}

# Run eval
results = evaluate(
    lambda inputs: {"output": model.invoke(inputs["query"]).content},
    data="support-classification-v1",
    evaluators=[accuracy_evaluator],
    experiment_prefix="gpt-4o-mini-v1",
)
```

---

## 🧪 Exercises

1. **Build the Pipeline**: Copy the eval pipeline above. Add 40 more test cases and run it with 2-3 models.

2. **Add LLM-as-Judge**: For a generation task (not classification), add an LLM-judge evaluator that scores response quality 1-10.

3. **Automate Reporting**: Extend the pipeline to generate charts (using matplotlib) showing accuracy vs latency vs cost.

---

## 🔑 Key Takeaways

- Build eval pipelines **once**, reuse for every new model release
- Use **YOUR production data**, not public benchmarks
- Track **accuracy by difficulty** — easy accuracy is misleading
- Include **error analysis** to understand failure patterns
- **LangSmith** provides a production-grade eval platform with UI and versioning
- Save and version your eval datasets — they're as important as your code

---

## 🔗 References

- [LangSmith Evaluation Docs](https://docs.smith.langchain.com/evaluation)
- [LangChain: Evaluation How-To](https://python.langchain.com/docs/how_to/#evaluation)
- [OpenAI Evals Framework](https://github.com/openai/evals)

---

**Next:** [04 — Cost Optimization Strategies →](04-cost-optimization.md)
