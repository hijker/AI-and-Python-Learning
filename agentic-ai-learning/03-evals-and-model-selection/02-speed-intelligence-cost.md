# 02 — Speed, Intelligence & Cost

## 📖 The Three-Way Tradeoff

Every model selection is a tradeoff between three axes. You can optimize for two, but rarely all three.

```
        INTELLIGENCE
            ▲
            │      ★ GPT-4o / Claude Opus
            │         (Smart but slow & expensive)
            │
            │    ★ Claude Sonnet / GPT-4o
            │       (Good balance)
            │
            │  ★ GPT-4o-mini / Gemini Flash
            │     (Fast & cheap, less smart)
            │
            └──────────────────────────────▶ SPEED
           COST ◀───────────────────────────┘
            (increases toward INTELLIGENCE)
```

---

## The 4 Selection Criteria

| # | Criterion | Question | How to Measure |
|---|-----------|----------|----------------|
| 1 | **Intelligence** | Can it handle your task's complexity? | Accuracy on YOUR eval dataset |
| 2 | **Speed** | Does your UX tolerate the latency? | Tokens/second, Time-to-first-token |
| 3 | **Cost** | Can you afford the volume? | $/1M tokens (input & output) |
| 4 | **Context Window** | Can you fit the job in one request? | Max tokens supported |

---

## 2026 Model Landscape

### Intelligence Tier (Top reasoning)

| Model | Intelligence | Speed (t/s) | Cost ($/1M output) | Context |
|-------|-------------|-------------|---------------------|---------|
| Gemini 3.1 Pro | ⭐⭐⭐⭐⭐ | ~60 | $$$ | 1M+ |
| GPT-5.4 | ⭐⭐⭐⭐⭐ | ~50 | $$$$ | 128k |
| Claude Opus 4 | ⭐⭐⭐⭐⭐ | ~40 | $$$$ | 200k |
| Claude Sonnet 4 | ⭐⭐⭐⭐ | ~80 | $$ | 200k |

### Speed Tier (Fastest)

| Model | Speed (t/s) | Intelligence | Cost |
|-------|-------------|-------------|------|
| Mercury 2 | 760 t/s | ⭐⭐⭐ | $ |
| Granite 4.0 H Small | 395 t/s | ⭐⭐ | $ |
| Gemini 2.0 Flash | 300+ t/s | ⭐⭐⭐ | $ |

### Cost Tier (Cheapest)

| Model | Cost ($/1M blended) | Intelligence | Speed |
|-------|-------|-------------|-------|
| Qwen3.5 0.8B | $0.02 | ⭐ | Fast |
| Gemma 3n E4B | $0.03 | ⭐⭐ | Fast |
| GPT-4o-mini | ~$0.15-0.60 | ⭐⭐⭐ | Fast |

### The Key Insight

> **Output tokens cost 3-10x more than input tokens.** Most companies overpay because they don't optimize output length.

```python
# Example pricing (OpenAI GPT-4o, approximate)
input_cost_per_1m = 2.50    # $2.50 per 1M input tokens
output_cost_per_1m = 10.00  # $10.00 per 1M output tokens — 4x more!

# A typical query
input_tokens = 500
output_tokens = 200

cost = (input_tokens / 1_000_000 * input_cost_per_1m) + \
       (output_tokens / 1_000_000 * output_cost_per_1m)
# = $0.00125 + $0.002 = $0.00325 per query
# = $3.25 per 1,000 queries
# = $97.50 per 30,000 queries/day for a month
```

---

## Decision Framework

### Step 1: Filter by Hard Requirements

```python
def filter_models(models, requirements):
    """Eliminate models that don't meet hard requirements."""
    eligible = []
    for model in models:
        if model["context_window"] < requirements["min_context"]:
            continue  # Can't fit the job
        if model["p95_latency_ms"] > requirements["max_latency_ms"]:
            continue  # Too slow
        if model["cost_per_1k"] > requirements["max_cost_per_1k"]:
            continue  # Too expensive
        eligible.append(model)
    return eligible
```

### Step 2: Rank by Priority

```python
def rank_models(models, priority="balanced"):
    """Rank models based on your priority."""
    weights = {
        "intelligence_first": {"accuracy": 0.6, "speed": 0.1, "cost": 0.3},
        "speed_first":        {"accuracy": 0.2, "speed": 0.6, "cost": 0.2},
        "cost_first":         {"accuracy": 0.3, "speed": 0.1, "cost": 0.6},
        "balanced":           {"accuracy": 0.4, "speed": 0.3, "cost": 0.3},
    }

    w = weights[priority]
    for model in models:
        model["score"] = (
            model["accuracy"] * w["accuracy"] +
            model["speed_score"] * w["speed"] +
            model["cost_score"] * w["cost"]
        )

    return sorted(models, key=lambda m: m["score"], reverse=True)
```

### Step 3: The Decision Matrix

```python
def print_decision_matrix(eval_results):
    print(f"\n{'Model':<20} {'Accuracy':>8} {'Speed':>10} {'Cost/1k':>10} {'Score':>8}")
    print("=" * 58)
    for r in eval_results:
        print(f"{r['model']:<20} {r['accuracy']:>7.1%} {r['speed']:>8} t/s ${r['cost_per_1k']:>7.4f} {r['score']:>7.2f}")

# Example output:
# Model                Accuracy      Speed    Cost/1k    Score
# ==========================================================
# claude-sonnet            96.0%     80 t/s  $0.0030     0.87
# gpt-4o-mini              92.0%    150 t/s  $0.0006     0.85
# gpt-4o                   97.0%     50 t/s  $0.0050     0.78
# gemini-flash             91.0%    300 t/s  $0.0003     0.82
```

---

## Model Selection Recipes

### Recipe 1: Chat Application (Speed + Cost Priority)
```
Filter: latency < 1s, cost < $0.005/query
Best fit: GPT-4o-mini or Gemini Flash
Why: Users expect instant responses, volume is high
```

### Recipe 2: Medical/Legal Analysis (Intelligence Priority)
```
Filter: accuracy > 97% on domain eval
Best fit: GPT-4o or Claude Opus
Why: Errors are costly, speed is secondary
```

### Recipe 3: Internal Tool (Balanced)
```
Filter: accuracy > 90%, cost < $100/month
Best fit: Claude Sonnet or GPT-4o-mini
Why: Good enough accuracy, reasonable cost
```

### Recipe 4: High-Volume Classification (Cost Priority)
```
Filter: accuracy > 90%, 100k+ queries/day
Best fit: GPT-4o-mini or fine-tuned small model
Why: At 100k queries/day, cost dominates everything
```

---

## 🧪 Exercises

1. **Cost Calculator**: Build a function that calculates monthly cost for any model given: input/output token prices, average query size, and daily volume.

2. **Model Comparison**: Run the same 50-query eval on 3 models. Create a decision matrix with accuracy, latency, and cost.

3. **Priority Analysis**: For the same eval results, rank models using intelligence-first, speed-first, and cost-first weights. How does the winner change?

---

## 🔑 Key Takeaways

- **Context + Cost + Latency + Compatibility** predict fit better than just intelligence
- **Output tokens** cost 3-10x more than input tokens — optimize output length
- Filter by **hard requirements** first, then rank by **weighted priorities**
- The best model for YOUR use case may not be the best on public benchmarks
- **Speed tier** models (Gemini Flash, GPT-4o-mini) handle 80% of use cases
- Re-evaluate every 3-6 months — the landscape changes rapidly

---

## 🔗 References

- [Artificial Analysis Leaderboard](https://artificialanalysis.ai/leaderboards/models)
- [LLM Pricing Comparison 2026](https://www.cloudidr.com/blog/llm-pricing-comparison-2026)
- [LLM Stats Leaderboard](https://llm-stats.com/)
- [Price Per Token Trends](https://pricepertoken.com/trends)

---

**Next:** [03 — Build Your Eval Pipeline →](03-build-eval-pipeline.md)
