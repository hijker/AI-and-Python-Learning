# 04 — Routing & Intent Dispatch

## 📖 Concept

Routing is the **traffic cop** of agentic systems. It classifies incoming requests and routes them to the right specialist agent or handler. By separating **intent detection** from **task execution**, you get better control, faster responses, and clearer observability.

### The Architecture

```
                        ┌──────────────┐
                   ┌───▶│  Billing     │───┐
                   │    │  Agent       │   │
┌──────────┐   ┌──┴──┐ └──────────────┘   │   ┌──────────┐
│  User     │──▶│Route│ ┌──────────────┐   ├──▶│  Response │
│  Query    │   │  r  │─▶│  Technical   │───┤   │          │
└──────────┘   └──┬──┘ │  Agent       │   │   └──────────┘
                   │    └──────────────┘   │
                   │    ┌──────────────┐   │
                   └───▶│  Shipping    │───┘
                        │  Agent       │
                        └──────────────┘
```

### Why Routing Matters

| Without Routing | With Routing |
|-----------------|--------------|
| One giant agent handles everything | Specialized agents per domain |
| Slow (large prompt, many tools) | Fast (focused prompt, fewer tools) |
| Hard to debug | Clear observability per route |
| Hard to update | Update one agent without affecting others |
| One prompt must cover all cases | Each agent has optimized prompts |

---

## 🐍 Code: Routing Implementations

### Method 1: LLM-Based Router (Structured Output)

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from enum import Enum

class Department(str, Enum):
    BILLING = "billing"
    SHIPPING = "shipping"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    GENERAL = "general"

class RouteDecision(BaseModel):
    """Router's decision about where to send the query."""
    department: Department = Field(description="The department that should handle this query")
    confidence: float = Field(description="Confidence level 0.0 to 1.0", ge=0.0, le=1.0)
    reasoning: str = Field(description="Brief explanation of why this route was chosen")

router = ChatOpenAI(model="gpt-4o-mini").with_structured_output(RouteDecision)

ROUTER_PROMPT = """You are a query router for a customer support system.
Classify the user's query into the correct department:

- BILLING: Payments, charges, refunds, invoices, pricing
- SHIPPING: Delivery, tracking, addresses, returns, lost packages
- TECHNICAL: Product issues, bugs, how-to, feature requests
- ACCOUNT: Login, password, profile, settings, permissions
- GENERAL: Everything else

Be precise. If unsure, use GENERAL."""

def route_query(query: str) -> RouteDecision:
    return router.invoke([
        ("system", ROUTER_PROMPT),
        ("human", query)
    ])

# Test
result = route_query("I was charged twice for my subscription")
print(result.department)    # Department.BILLING
print(result.confidence)    # 0.95
print(result.reasoning)     # "Query about duplicate charge → billing issue"
```

### Method 2: Full Routing Agent in LangGraph

```python
from typing import TypedDict, Annotated, Literal
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# --- State ---
class RouterState(TypedDict):
    messages: Annotated[list, operator.add]
    route: str
    response: str

# --- Router Node ---
router_llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(RouteDecision)

def route_node(state: RouterState) -> dict:
    query = state["messages"][-1].content
    decision = router_llm.invoke([
        ("system", ROUTER_PROMPT),
        ("human", query)
    ])
    return {"route": decision.department.value}

# --- Specialist Nodes ---
def billing_agent(state: RouterState) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke([
        SystemMessage(content="""You are a billing specialist.
        Help with payments, refunds, charges, and invoices.
        Always ask for the account number or order ID."""),
        *state["messages"]
    ])
    return {"response": response.content, "messages": [response]}

def shipping_agent(state: RouterState) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke([
        SystemMessage(content="""You are a shipping specialist.
        Help with tracking, delivery, addresses, and returns.
        Always ask for the tracking number or order ID."""),
        *state["messages"]
    ])
    return {"response": response.content, "messages": [response]}

def technical_agent(state: RouterState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")  # Use a smarter model for technical issues
    response = llm.invoke([
        SystemMessage(content="""You are a technical support engineer.
        Help with product issues, bugs, and how-to questions.
        Ask for error messages, screenshots, and steps to reproduce."""),
        *state["messages"]
    ])
    return {"response": response.content, "messages": [response]}

def general_agent(state: RouterState) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke([
        SystemMessage(content="You are a helpful customer support agent."),
        *state["messages"]
    ])
    return {"response": response.content, "messages": [response]}

# --- Routing Function ---
def pick_route(state: RouterState) -> str:
    route_map = {
        "billing": "billing_agent",
        "shipping": "shipping_agent",
        "technical": "technical_agent",
        "account": "general_agent",
        "general": "general_agent",
    }
    return route_map.get(state["route"], "general_agent")

# --- Build Graph ---
graph = StateGraph(RouterState)

graph.add_node("router", route_node)
graph.add_node("billing_agent", billing_agent)
graph.add_node("shipping_agent", shipping_agent)
graph.add_node("technical_agent", technical_agent)
graph.add_node("general_agent", general_agent)

graph.add_edge(START, "router")
graph.add_conditional_edges("router", pick_route, {
    "billing_agent": "billing_agent",
    "shipping_agent": "shipping_agent",
    "technical_agent": "technical_agent",
    "general_agent": "general_agent",
})
graph.add_edge("billing_agent", END)
graph.add_edge("shipping_agent", END)
graph.add_edge("technical_agent", END)
graph.add_edge("general_agent", END)

app = graph.compile()

# --- Test ---
result = app.invoke({
    "messages": [HumanMessage(content="My package hasn't arrived and it's been 2 weeks")],
    "route": "",
    "response": ""
})
print(f"Route: {result['route']}")
print(f"Response: {result['response'][:200]}")
```

### Method 3: Semantic Router (Embedding-Based, No LLM)

Faster and cheaper — uses embeddings instead of an LLM call:

```python
from langchain_openai import OpenAIEmbeddings
import numpy as np

embeddings = OpenAIEmbeddings()

# Pre-compute route embeddings
ROUTES = {
    "billing": [
        "I was charged incorrectly",
        "I need a refund",
        "My invoice is wrong",
        "Cancel my subscription",
        "Payment failed",
    ],
    "shipping": [
        "Where is my package",
        "My delivery is late",
        "Wrong address on shipment",
        "I want to return this item",
        "Track my order",
    ],
    "technical": [
        "The app keeps crashing",
        "How do I use this feature",
        "I found a bug",
        "Error message when I login",
        "The website is slow",
    ],
}

# Pre-compute embeddings for each route
route_embeddings = {}
for route, examples in ROUTES.items():
    vecs = embeddings.embed_documents(examples)
    route_embeddings[route] = np.mean(vecs, axis=0)  # Average embedding per route

def semantic_route(query: str) -> str:
    """Route using cosine similarity — no LLM call needed!"""
    query_vec = np.array(embeddings.embed_query(query))

    best_route = None
    best_score = -1

    for route, route_vec in route_embeddings.items():
        score = np.dot(query_vec, route_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(route_vec))
        if score > best_score:
            best_score = score
            best_route = route

    return best_route

# Test — much faster than LLM routing!
print(semantic_route("My order never arrived"))  # "shipping"
print(semantic_route("I see an error code 500"))  # "technical"
```

---

## Routing Strategies Comparison

| Strategy | Speed | Cost | Accuracy | Best For |
|----------|-------|------|----------|----------|
| LLM Router | Slow (~500ms) | $$ | High | Complex routing with edge cases |
| Semantic (Embedding) | Fast (~50ms) | $ | Medium | High-volume, simple categories |
| Keyword/Regex | Instant | Free | Low | Very predictable inputs |
| Hybrid (Embedding + LLM fallback) | Mixed | $-$$ | High | Best of both worlds |

### Hybrid Approach

```python
def hybrid_route(query: str) -> str:
    """Try fast semantic routing first, fall back to LLM for low confidence."""
    # Step 1: Fast semantic routing
    route, confidence = semantic_route_with_score(query)

    if confidence > 0.85:
        return route  # High confidence → use fast route

    # Step 2: Low confidence → use LLM for accuracy
    decision = router.invoke([("system", ROUTER_PROMPT), ("human", query)])
    return decision.department.value
```

---

## 🧪 Exercises

1. **Build a Code Router**: Route programming questions to language-specific agents (Python, JavaScript, Rust, SQL). Use structured output.

2. **Semantic Router**: Implement the embedding-based router with 5 categories. Test with 20 queries. Compare accuracy to the LLM router.

3. **Hybrid Router**: Combine semantic + LLM routing. Log which method was used for each query. What percentage falls through to the LLM?

---

## ❓ Self-Check Questions

1. Why is separating intent detection from task execution important?
2. When would you choose semantic routing over LLM routing?
3. How does routing enable using different models for different tasks?
4. What happens if a query doesn't fit any category?
5. How would you handle a query that spans multiple categories?

---

## 🔑 Key Takeaways

- **Routing = traffic cop** — classify intent, dispatch to specialists
- **LLM routing** is accurate but slow; **Semantic routing** is fast but less precise
- **Hybrid** approach (embedding first, LLM fallback) gives best of both worlds
- Each specialist agent can have its **own model, tools, and prompt**
- Routing enables **independent scaling and updating** of each specialist
- Always include a **fallback/general** route for unclassified queries

---

## 🔗 References

- [LangGraph: Routing](https://langchain-ai.github.io/langgraph/how-tos/branching/)
- [Semantic Router Library](https://github.com/aurelio-labs/semantic-router)
- [Anthropic: Routing Workflows](https://www.anthropic.com/engineering/building-effective-agents)

---

**Next:** [05 — Parallelization →](05-parallelization.md)
