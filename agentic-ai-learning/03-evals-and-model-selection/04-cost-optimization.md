# 04 — Cost Optimization Strategies

## 📖 Concept

LLM costs can spiral fast. A naive implementation calling GPT-4o for every query at 100k queries/day = **$975/day**. With optimization, you can cut that by 70-90%.

### The Cost Optimization Stack

```
┌──────────────────────────────────────────────┐
│           Cost Optimization Layers            │
│                                                │
│  1. 🎯 Model Cascading (cheap → expensive)    │  ← Biggest impact
│  2. 💾 Prompt Caching (reuse common prefixes)  │
│  3. 📦 Batching (batch API for async work)     │
│  4. ✂️  Prompt Compression (shorter prompts)    │
│  5. 📏 Output Control (limit output tokens)    │
│  6. 🔄 Response Caching (cache repeat queries) │
└──────────────────────────────────────────────┘
```

---

## 1. Model Cascading (Biggest Savings)

Route easy queries to cheap models, hard queries to expensive ones:

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from enum import Enum

class Difficulty(str, Enum):
    EASY = "easy"
    HARD = "hard"

class DifficultyAssessment(BaseModel):
    difficulty: Difficulty
    reason: str

# Step 1: Cheap classifier (gpt-4o-mini ~ $0.15/1M input)
classifier = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(DifficultyAssessment)

# Step 2: Route to appropriate model
cheap_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # $0.60/1M output
expensive_model = ChatOpenAI(model="gpt-4o", temperature=0)    # $10.00/1M output

def cascade_respond(query: str) -> str:
    # Classify difficulty (very cheap)
    assessment = classifier.invoke([
        ("system", "Is this query easy (simple factual/classification) or hard (complex reasoning/analysis)?"),
        ("human", query)
    ])

    # Route to appropriate model
    if assessment.difficulty == Difficulty.EASY:
        response = cheap_model.invoke([("human", query)])
        # Cost: ~$0.0001 per query
    else:
        response = expensive_model.invoke([("human", query)])
        # Cost: ~$0.005 per query

    return response.content

# If 80% of queries are easy:
# Without cascading: 100k × $0.005 = $500/day
# With cascading:    80k × $0.0001 + 20k × $0.005 = $108/day (78% savings!)
```

---

## 2. Prompt Caching

Reuse common prompt prefixes to avoid reprocessing them. Supported natively by Anthropic and OpenAI.

```python
# Anthropic Prompt Caching
from langchain_anthropic import ChatAnthropic

# The system prompt + document context is cached
# Only the user's question varies between calls
model = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    # Prompt caching is automatic for repeated prefixes
    # First call: full price
    # Subsequent calls with same prefix: 90% cheaper for cached portion
)

# Example: RAG with large context
LARGE_CONTEXT = "..." * 5000  # 5000 words of documentation

# Call 1: Full price (caches the system prompt + context)
response1 = model.invoke([
    ("system", f"You are a support agent. Use this documentation:\n{LARGE_CONTEXT}"),
    ("human", "How do I reset my password?")
])

# Call 2: 90% cheaper for the cached prefix!
response2 = model.invoke([
    ("system", f"You are a support agent. Use this documentation:\n{LARGE_CONTEXT}"),
    ("human", "How do I update my billing info?")
])
```

### Prompt Caching Savings

| Scenario | Without Cache | With Cache | Savings |
|----------|--------------|------------|---------|
| 4k token system prompt, 100 queries | $1.00 | $0.14 | 86% |
| 10k token context, 500 queries | $12.50 | $1.87 | 85% |

---

## 3. Batch API (For Async Workloads)

Process requests in bulk at **50% discount**. Results available within 24 hours.

```python
from openai import OpenAI

client = OpenAI()

# Create batch file
requests = []
for i, item in enumerate(eval_dataset):
    requests.append({
        "custom_id": f"request-{i}",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Classify: billing/shipping/technical"},
                {"role": "user", "content": item["input"]}
            ]
        }
    })

# Write batch file
with open("batch_input.jsonl", "w") as f:
    for req in requests:
        f.write(json.dumps(req) + "\n")

# Submit batch
batch_file = client.files.create(file=open("batch_input.jsonl", "rb"), purpose="batch")
batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/chat/completions", completion_window="24h")

# Check status later
status = client.batches.retrieve(batch.id)
print(status.status)  # "completed"

# 50% cheaper than real-time API calls!
```

### When to Use Batch API

| Use Case | Real-time | Batch |
|----------|-----------|-------|
| User-facing chat | ✅ | ❌ |
| Nightly data processing | ❌ | ✅ |
| Eval pipeline | ❌ | ✅ |
| Content generation (bulk) | ❌ | ✅ |
| Classification backfill | ❌ | ✅ |

---

## 4. Prompt Compression

Shorter prompts = fewer tokens = lower cost.

```python
# BEFORE: Verbose prompt (150 tokens)
verbose_prompt = """
You are a helpful customer support assistant for our e-commerce platform.
Your role is to help customers with their queries about billing, shipping,
technical issues, and account management. When a customer asks a question,
you should carefully analyze their query and classify it into one of the
following categories: billing, shipping, technical, account, or general.
Please respond with only the category name and nothing else.
"""

# AFTER: Compressed prompt (40 tokens — 73% fewer!)
compressed_prompt = """Classify query into: billing, shipping, technical, account, general.
Output ONLY the category."""

# At 100k queries/day:
# Verbose: 100k × 150 tokens × $0.15/1M = $2.25/day in prompt costs
# Compressed: 100k × 40 tokens × $0.15/1M = $0.60/day (73% savings)
```

### Compression Techniques

| Technique | Example |
|-----------|---------|
| Remove filler words | "Please carefully" → (remove) |
| Use abbreviations | "for example" → "e.g." |
| Remove redundancy | Say it once, not three ways |
| Use structured format | Bullet points instead of paragraphs |
| Limit examples | 1-2 few-shot instead of 5 |

---

## 5. Output Length Control

```python
# Limit output tokens
model = ChatOpenAI(model="gpt-4o", max_tokens=100)  # Cap at 100 output tokens

# Use structured output (naturally shorter)
from pydantic import BaseModel

class Classification(BaseModel):
    category: str  # Forces short output
    confidence: float

# Output: {"category": "billing", "confidence": 0.95}
# vs free-form: "Based on my analysis, this query appears to be related to billing..."
```

---

## 6. Response Caching

Cache identical or similar queries to avoid redundant LLM calls:

```python
import hashlib
import json

class LLMCache:
    def __init__(self):
        self.cache = {}

    def _hash(self, messages: list) -> str:
        return hashlib.md5(json.dumps(messages, sort_keys=True).encode()).hexdigest()

    def get(self, messages: list) -> str | None:
        key = self._hash(messages)
        return self.cache.get(key)

    def set(self, messages: list, response: str):
        key = self._hash(messages)
        self.cache[key] = response

cache = LLMCache()

def cached_invoke(model, messages):
    # Check cache first
    cached = cache.get(messages)
    if cached:
        return cached  # Free!

    # Cache miss — call model
    response = model.invoke(messages)
    cache.set(messages, response.content)
    return response.content

# For FAQs, this can reduce costs by 30-60%
```

---

## Cost Optimization Cheat Sheet

| Strategy | Savings | Effort | Best For |
|----------|---------|--------|----------|
| Model Cascading | 60-80% | Medium | Variable complexity workloads |
| Prompt Caching | 80-90% | Low | Repeated long context |
| Batch API | 50% | Low | Async/offline processing |
| Prompt Compression | 30-70% | Low | Verbose system prompts |
| Output Control | 20-50% | Low | Classification, extraction |
| Response Caching | 30-60% | Medium | Repetitive queries (FAQs) |

---

## 🧪 Exercises

1. **Cost Calculator**: Build a tool that calculates the monthly cost of your LLM usage with and without each optimization strategy.

2. **Model Cascade**: Implement a cascade that classifies queries as easy/hard, routes to cheap/expensive models. Measure accuracy vs cost.

3. **Cache Hit Analysis**: Log 1000 queries and calculate how many would be cache hits with exact matching vs semantic similarity matching.

---

## 🔑 Key Takeaways

- **Model cascading** gives the biggest savings — route 80% of queries to cheap models
- **Output tokens** cost 3-10x more than input — control output length
- **Prompt caching** is nearly free savings for repeated context
- **Batch API** = 50% off for non-real-time workloads
- **Stack optimizations** — use multiple strategies together for 90%+ savings
- Always measure: cost per query, cost per day, cost per month

---

## 🔗 References

- [Anthropic: Prompt Caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
- [OpenAI: Batch API](https://platform.openai.com/docs/guides/batch)
- [LLM Pricing Comparison 2026](https://www.cloudidr.com/blog/llm-pricing-comparison-2026)

---

**Phase 3 Complete! Next:** [Phase 4: Production →](../04-production/01-guardrails-and-safety.md)
