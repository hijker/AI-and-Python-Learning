# 02 — Error Handling & Fallback Strategies

## 📖 Concept

LLM APIs fail. Models hallucinate. Tools break. Network timeouts happen. Production agents MUST handle all of these gracefully.

### The Error Landscape

```
┌──────────────────────────────────────────────┐
│            What Can Go Wrong                   │
│                                                │
│  API Errors:  429 Rate Limit, 500 Server,     │
│               503 Overloaded, Timeout          │
│                                                │
│  Model Errors: Hallucination, Refusal,         │
│                Wrong format, Infinite loop     │
│                                                │
│  Tool Errors:  Database down, API changed,     │
│                Permission denied, Timeout      │
│                                                │
│  Cost Errors:  Budget exceeded, Token limit    │
│                                                │
└──────────────────────────────────────────────┘
```

---

## 1. Retry with Exponential Backoff

```python
import time
import random
from functools import wraps

def retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=60.0, jitter=True):
    """Decorator for retrying LLM calls with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries:
                        raise  # Give up after max retries

                    # Exponential backoff: 1s, 2s, 4s, 8s...
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)

                    error_type = type(e).__name__
                    print(f"Attempt {attempt + 1} failed ({error_type}). Retrying in {delay:.1f}s...")
                    time.sleep(delay)
        return wrapper
    return decorator

@retry_with_backoff(max_retries=3, base_delay=1.0)
def call_llm(model, messages):
    return model.invoke(messages)
```

---

## 2. Model Fallback Cascade

If the primary model fails, fall back to alternatives:

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

class ModelCascade:
    """Try models in order until one succeeds."""

    def __init__(self):
        self.models = [
            ("gpt-4o", ChatOpenAI(model="gpt-4o", timeout=30)),
            ("claude-sonnet", ChatAnthropic(model="claude-sonnet-4-20250514", timeout=30)),
            ("gpt-4o-mini", ChatOpenAI(model="gpt-4o-mini", timeout=30)),  # Fallback
        ]

    def invoke(self, messages) -> tuple[str, str]:
        """Returns (response, model_used)."""
        errors = []

        for model_name, model in self.models:
            try:
                response = model.invoke(messages)
                return response.content, model_name
            except Exception as e:
                errors.append(f"{model_name}: {type(e).__name__}: {str(e)[:100]}")
                continue

        # All models failed
        raise RuntimeError(f"All models failed:\n" + "\n".join(errors))

# Usage
cascade = ModelCascade()
response, model_used = cascade.invoke([("human", "What is 2+2?")])
print(f"Response from {model_used}: {response}")
```

---

## 3. Graceful Degradation

When the agent can't fully complete a task, provide partial results:

```python
def resilient_agent(task: str) -> dict:
    """Agent that degrades gracefully on errors."""
    result = {
        "status": "success",
        "response": "",
        "warnings": [],
        "degraded": False,
    }

    # Step 1: Try full agent
    try:
        full_response = agent.invoke({"messages": [("human", task)]})
        result["response"] = full_response["messages"][-1].content
        return result
    except Exception as e:
        result["warnings"].append(f"Full agent failed: {e}")

    # Step 2: Try simpler approach (no tools)
    try:
        simple_llm = ChatOpenAI(model="gpt-4o-mini")
        response = simple_llm.invoke([("human", task)])
        result["response"] = response.content
        result["degraded"] = True
        result["warnings"].append("Responded without tools (degraded mode)")
        return result
    except Exception as e:
        result["warnings"].append(f"Simple LLM failed: {e}")

    # Step 3: Static fallback
    result["status"] = "failed"
    result["response"] = "I'm experiencing technical difficulties. Please try again later or contact support."
    result["degraded"] = True
    return result
```

---

## 4. Timeout Management

```python
import asyncio
from langchain_openai import ChatOpenAI

async def invoke_with_timeout(model, messages, timeout_seconds=30):
    """Call LLM with a strict timeout."""
    try:
        response = await asyncio.wait_for(
            model.ainvoke(messages),
            timeout=timeout_seconds
        )
        return response
    except asyncio.TimeoutError:
        return None  # Caller handles the timeout

# Sync version using model's built-in timeout
model = ChatOpenAI(
    model="gpt-4o",
    timeout=30,        # HTTP timeout in seconds
    max_retries=2,     # Built-in retry
)
```

---

## 5. Agent Loop Protection

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

class SafeState(TypedDict):
    messages: Annotated[list, operator.add]
    loop_count: int
    error_count: int

MAX_LOOPS = 10
MAX_ERRORS = 3

def agent_node(state: SafeState) -> dict:
    try:
        response = llm.invoke(state["messages"])
        return {
            "messages": [response],
            "loop_count": state.get("loop_count", 0) + 1,
        }
    except Exception as e:
        error_count = state.get("error_count", 0) + 1
        error_msg = f"Error (attempt {error_count}): {str(e)}"
        return {
            "messages": [AIMessage(content=error_msg)],
            "error_count": error_count,
        }

def should_continue(state: SafeState) -> str:
    # Loop protection
    if state.get("loop_count", 0) >= MAX_LOOPS:
        return "force_end"

    # Error threshold
    if state.get("error_count", 0) >= MAX_ERRORS:
        return "error_end"

    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END

def force_end(state: SafeState) -> dict:
    return {"messages": [AIMessage(content="I've reached my maximum number of steps. Here's what I found so far based on the information gathered.")]}

def error_end(state: SafeState) -> dict:
    return {"messages": [AIMessage(content="I encountered multiple errors and couldn't complete the task. Please try again or contact support.")]}
```

---

## Error Handling Cheat Sheet

| Error Type | Strategy | Example |
|------------|----------|---------|
| Rate limit (429) | Exponential backoff | Wait 1s, 2s, 4s, retry |
| Server error (500) | Retry 2-3 times | Quick retry, then fallback |
| Timeout | Reduce input, try faster model | Switch to gpt-4o-mini |
| Model refusal | Rephrase prompt | Remove triggering language |
| Wrong format | Retry with clearer instructions | Use structured output |
| Infinite loop | Max iteration cap | Stop after 10 loops |
| All models down | Static fallback | Pre-written response |
| Budget exceeded | Stop gracefully | "I've reached my limit" |

---

## 🧪 Exercises

1. **Cascade Test**: Implement ModelCascade and simulate the primary model failing. Verify fallback works.
2. **Graceful Degradation**: Build an agent that tries tools first, then direct LLM, then static response.
3. **Loop Breaker**: Create an agent that enters an infinite loop (intentionally). Verify your MAX_LOOPS protection stops it.

---

## 🔑 Key Takeaways

- **Retry with backoff** for transient errors (rate limits, server issues)
- **Model cascade** for provider outages — always have a backup model
- **Graceful degradation** — partial answer > no answer > crash
- **Timeout management** — never wait forever for a response
- **Loop protection** — always cap iterations to prevent runaway agents
- **Log everything** — you can't fix what you can't see

---

**Next:** [03 — Observability & Tracing →](03-observability-tracing.md)
