# 03 — Observability & Tracing

## 📖 Concept

You can't debug agents by reading code alone. An agent may take 8 steps with 4 tool calls — you need to see every step. Observability = seeing inside your agent's "brain" in real-time.

### What to Track

```
┌────────────────────────────────────────────────┐
│              Observability Stack                 │
│                                                  │
│  TRACES:  Full execution path with timing        │
│  ├─ Step 1: Agent thinks (450ms, 200 tokens)    │
│  ├─ Step 2: Tool: search("AI trends") (1200ms)  │
│  ├─ Step 3: Agent thinks (380ms, 150 tokens)    │
│  └─ Step 4: Final answer (320ms, 300 tokens)    │
│                                                  │
│  METRICS: Aggregated numbers                     │
│  ├─ Avg latency: 2.3s per query                 │
│  ├─ Cost: $0.12 per session                     │
│  ├─ Tool usage: search 45%, calculate 20%       │
│  └─ Error rate: 2.1%                            │
│                                                  │
│  LOGS: Detailed records                          │
│  ├─ Every prompt sent to LLM                     │
│  ├─ Every response received                      │
│  ├─ Every tool call and result                   │
│  └─ Every error and retry                        │
└────────────────────────────────────────────────┘
```

---

## LangSmith (Primary Tool)

LangSmith is LangChain's observability platform. It captures every LLM call, tool use, and state transition automatically.

### Setup

```bash
pip install langsmith
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY="lsv2_..."
export LANGCHAIN_PROJECT="my-agent-project"
```

### Automatic Tracing (Zero Code Changes)

```python
# Just set the env vars above — all LangChain/LangGraph calls are traced automatically!
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o"),
    tools=[search, calculate],
)

# This is automatically traced in LangSmith
result = agent.invoke({"messages": [("human", "What's 42 * 17?")]})

# Go to smith.langchain.com → your project → see the full trace!
```

### Manual Tracing (Custom Spans)

```python
from langsmith import traceable

@traceable(name="classify_query", tags=["classification", "v2"])
def classify_query(query: str) -> str:
    """This function is traced with custom name and tags."""
    model = ChatOpenAI(model="gpt-4o-mini")
    response = model.invoke([
        ("system", "Classify: billing, shipping, technical"),
        ("human", query)
    ])
    return response.content

@traceable(name="full_support_pipeline")
def support_pipeline(query: str) -> str:
    """Parent trace — child calls are nested automatically."""
    category = classify_query(query)  # Child trace
    response = generate_response(query, category)  # Child trace
    return response
```

### What LangSmith Shows

```
support_pipeline (2.3s, $0.003)
├── classify_query (0.4s, $0.0001)
│   └── ChatOpenAI.invoke (0.35s)
│       ├── Input: "I was charged twice..."
│       ├── Output: "billing"
│       └── Tokens: 45 in, 1 out
├── generate_response (1.9s, $0.0029)
│   └── ChatOpenAI.invoke (1.8s)
│       ├── Input: [system prompt + query]
│       ├── Output: "I understand you..."
│       └── Tokens: 200 in, 150 out
```

---

## LangFuse (Open-Source Alternative)

```bash
pip install langfuse
```

```python
from langfuse.callback import CallbackHandler

# Create handler
langfuse_handler = CallbackHandler(
    public_key="pk-...",
    secret_key="sk-...",
    host="https://cloud.langfuse.com"  # or self-hosted
)

# Pass as callback to any LangChain call
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o")
response = model.invoke(
    "What is AI?",
    config={"callbacks": [langfuse_handler]}
)

# Works with LangGraph too
result = agent.invoke(
    {"messages": [("human", "Search for Python")]},
    config={"callbacks": [langfuse_handler]}
)
```

---

## Custom Logging

```python
import logging
import json
from datetime import datetime

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)
logger = logging.getLogger("agent")

class AgentLogger:
    """Structured logging for agent execution."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.step = 0
        self.start_time = datetime.now()

    def log_step(self, step_type: str, data: dict):
        self.step += 1
        log_entry = {
            "session_id": self.session_id,
            "step": self.step,
            "type": step_type,
            "timestamp": datetime.now().isoformat(),
            "elapsed_ms": (datetime.now() - self.start_time).total_seconds() * 1000,
            **data
        }
        logger.info(json.dumps(log_entry))

    def log_llm_call(self, model: str, input_tokens: int, output_tokens: int, latency_ms: float):
        self.log_step("llm_call", {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
        })

    def log_tool_call(self, tool_name: str, args: dict, result: str, latency_ms: float):
        self.log_step("tool_call", {
            "tool": tool_name,
            "args": args,
            "result_length": len(result),
            "latency_ms": latency_ms,
        })

    def log_error(self, error: str, context: dict = None):
        self.log_step("error", {"error": error, "context": context or {}})

# Usage
log = AgentLogger(session_id="sess_abc123")
log.log_llm_call("gpt-4o", 200, 150, 890.5)
log.log_tool_call("search", {"query": "AI trends"}, "Results...", 1200.3)
```

---

## Key Metrics Dashboard

```python
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class SessionMetrics:
    total_sessions: int = 0
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    total_errors: int = 0
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    tool_usage: dict = None  # tool_name → count

    def summary(self) -> str:
        return f"""
=== Agent Metrics ===
Sessions: {self.total_sessions}
LLM Calls: {self.total_llm_calls}
Tool Calls: {self.total_tool_calls}
Total Tokens: {self.total_tokens:,}
Total Cost: ${self.total_cost:.4f}
Error Rate: {self.total_errors / max(self.total_sessions, 1):.1%}
Avg Latency: {self.avg_latency_ms:.0f}ms
P95 Latency: {self.p95_latency_ms:.0f}ms
"""
```

---

## LangSmith vs LangFuse Comparison

| Feature | LangSmith | LangFuse |
|---------|-----------|----------|
| Provider | LangChain (hosted) | Open-source (self-hostable) |
| Auto-tracing | ✅ (env var) | Via callback |
| Evals built-in | ✅ | ✅ |
| Cost tracking | ✅ | ✅ |
| Self-hosted | ❌ (cloud only) | ✅ |
| Free tier | ✅ (limited) | ✅ (generous) |
| Best for | LangChain/LangGraph users | Privacy-sensitive / self-hosted |

---

## 🧪 Exercises

1. **LangSmith Setup**: Set up LangSmith tracing, run 10 agent queries, and explore the traces in the dashboard.
2. **Custom Logger**: Build the AgentLogger and integrate it into a LangGraph agent. Log every node execution.
3. **Metrics Dashboard**: Track 100 agent sessions and generate a summary report with the metrics above.

---

## 🔑 Key Takeaways

- **You can't debug agents without tracing** — every step must be visible
- **LangSmith** = zero-config tracing for LangChain/LangGraph (just set env vars)
- **LangFuse** = open-source alternative, self-hostable
- Track: latency, tokens, cost, errors, tool usage per session
- **Structured logging** with JSON enables search and analysis
- Set up tracing **from day one** — retrofitting is painful

---

## 🔗 References

- [LangSmith Docs](https://docs.smith.langchain.com/)
- [LangFuse Docs](https://langfuse.com/docs)
- [LangGraph: Tracing](https://langchain-ai.github.io/langgraph/how-tos/tracing/)

---

**Next:** [04 — Memory & State Management →](04-memory-and-state.md)
