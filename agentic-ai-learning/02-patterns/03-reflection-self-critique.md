# 03 — Reflection / Self-Critique Pattern

## 📖 Concept

The Reflection pattern makes an agent **critique its own output** before returning a final answer. Instead of one-shot generation, the agent generates → evaluates → revises in a loop.

> *"Reflection is not for intelligence — it is for risk reduction."*

### The Flow

```
┌──────────────────────────────────────────────────┐
│              Reflection Pattern                    │
│                                                    │
│   ┌───────────┐     ┌───────────┐                 │
│   │  GENERATE  │────▶│  CRITIQUE  │                 │
│   │  (Draft)   │     │  (Review)  │                 │
│   └───────────┘     └─────┬─────┘                 │
│        ▲                   │                       │
│        │             Good enough?                   │
│        │              │       │                     │
│        │             No      Yes                    │
│        │              │       │                     │
│        └──────────────┘       ▼                     │
│                          ┌────────┐                │
│                          │ OUTPUT │                │
│                          └────────┘                │
└──────────────────────────────────────────────────┘
```

### What Gets Better with Reflection

| Metric | Without Reflection | With Reflection |
|--------|-------------------|-----------------|
| HumanEval (code) | ~80% | ~91% |
| Factual accuracy | Moderate | Higher (catches errors) |
| Instruction following | May miss requirements | Catches missed requirements |
| Edge cases | Often missed | More likely caught |

---

## 🐍 Code: Reflection Agent in LangGraph

### Basic Reflection (Generate → Critique → Revise)

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# --- State ---
class ReflectionState(TypedDict):
    messages: Annotated[list, operator.add]
    draft: str
    critique: str
    iteration: int

MAX_ITERATIONS = 3
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# --- Node 1: Generate ---
def generate(state: ReflectionState) -> dict:
    """Generate or revise the draft."""
    if state.get("iteration", 0) == 0:
        # First draft
        prompt = f"""Write a detailed response to the user's request.
Be thorough, accurate, and well-structured.

User request: {state['messages'][0].content}"""
    else:
        # Revision based on critique
        prompt = f"""Revise your previous draft based on this critique:

PREVIOUS DRAFT:
{state['draft']}

CRITIQUE:
{state['critique']}

Improve the draft to address ALL issues mentioned in the critique.
Keep what was good. Fix what was bad."""

    response = llm.invoke([SystemMessage(content=prompt)])
    return {
        "draft": response.content,
        "iteration": state.get("iteration", 0) + 1
    }

# --- Node 2: Critique ---
def critique(state: ReflectionState) -> dict:
    """Critique the current draft."""
    prompt = f"""You are a strict quality reviewer. Critique this draft:

USER'S ORIGINAL REQUEST:
{state['messages'][0].content}

DRAFT (Iteration {state['iteration']}):
{state['draft']}

Review for:
1. ACCURACY: Are there any factual errors or unsupported claims?
2. COMPLETENESS: Does it fully address the user's request?
3. CLARITY: Is it well-organized and easy to understand?
4. QUALITY: Is it production-ready? Any improvements needed?

If the draft is GOOD ENOUGH (8/10 or higher), respond with exactly: "APPROVED"
Otherwise, list specific issues that need fixing."""

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"critique": response.content}

# --- Routing ---
def should_continue(state: ReflectionState) -> str:
    # Stop if approved or max iterations reached
    if "APPROVED" in state.get("critique", ""):
        return "end"
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return "end"
    return "revise"

# --- Build Graph ---
graph = StateGraph(ReflectionState)
graph.add_node("generate", generate)
graph.add_node("critique", critique)

graph.add_edge(START, "generate")
graph.add_edge("generate", "critique")
graph.add_conditional_edges("critique", should_continue, {
    "revise": "generate",  # Loop back
    "end": END
})

reflection_agent = graph.compile()

# --- Run ---
result = reflection_agent.invoke({
    "messages": [HumanMessage(content="Explain how TCP/IP works in a way that a 10-year-old could understand.")],
    "draft": "",
    "critique": "",
    "iteration": 0
})

print("=== FINAL DRAFT ===")
print(result["draft"])
print(f"\n=== Iterations: {result['iteration']} ===")
print(f"=== Final Critique: {result['critique'][:200]} ===")
```

### Code Review Reflection

```python
class CodeReflectionState(TypedDict):
    messages: Annotated[list, operator.add]
    code: str
    review: str
    iteration: int

def generate_code(state: CodeReflectionState) -> dict:
    if state.get("iteration", 0) == 0:
        prompt = f"Write Python code for: {state['messages'][0].content}\n\nReturn ONLY code, no explanations."
    else:
        prompt = f"""Fix this code based on the review:

CODE:
```python
{state['code']}
```

REVIEW:
{state['review']}

Return the FIXED code only."""

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"code": response.content, "iteration": state.get("iteration", 0) + 1}

def review_code(state: CodeReflectionState) -> dict:
    prompt = f"""Review this Python code:

```python
{state['code']}
```

Check for:
1. BUGS: Logic errors, off-by-one, null checks
2. SECURITY: SQL injection, input validation, secrets
3. PERFORMANCE: Unnecessary loops, memory issues
4. STYLE: PEP 8, naming, documentation

If the code is PRODUCTION READY, respond with: "APPROVED"
Otherwise, list specific issues with line references."""

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"review": response.content}
```

### Self-Reflection with Structured Scoring

```python
from pydantic import BaseModel, Field

class QualityScore(BaseModel):
    accuracy: int = Field(description="Accuracy score 1-10", ge=1, le=10)
    completeness: int = Field(description="Completeness score 1-10", ge=1, le=10)
    clarity: int = Field(description="Clarity score 1-10", ge=1, le=10)
    overall: int = Field(description="Overall quality 1-10", ge=1, le=10)
    issues: list[str] = Field(description="List of specific issues to fix")
    approved: bool = Field(description="True if overall >= 8 and no critical issues")

scorer = ChatOpenAI(model="gpt-4o").with_structured_output(QualityScore)

def critique_with_score(state):
    prompt = f"""Score this draft on accuracy, completeness, clarity (1-10 each).
List specific issues. Approve if overall >= 8.

DRAFT:
{state['draft']}"""

    score = scorer.invoke([SystemMessage(content=prompt)])
    return {
        "critique": f"Score: {score.overall}/10. Issues: {score.issues}",
        "approved": score.approved
    }
```

---

## Reflection Variants

### 1. Self-Reflection (Same LLM)
The same model generates and critiques. Simple but less effective.

### 2. Cross-Model Reflection
Different model critiques. More expensive but catches more errors.

```python
generator = ChatOpenAI(model="gpt-4o-mini")  # Cheap, fast
critic = ChatOpenAI(model="gpt-4o")          # Expensive, thorough
```

### 3. Multi-Aspect Reflection
Multiple specialized critics review different aspects in parallel.

```python
# Parallel critics
accuracy_critic:  "Check factual accuracy only"
style_critic:     "Check writing quality only"
completeness_critic: "Check if all requirements are met"
```

---

## When to Use Reflection

| Use Reflection When | Don't Use When |
|--------------------|----------------|
| Output quality is critical | Speed is the priority |
| Errors are costly (legal, medical, financial) | Simple Q&A / chat |
| Complex multi-requirement tasks | User expects instant response |
| Code generation | Trivial transformations |
| Content that will be published | Internal/draft content |

### Cost Consideration

Each reflection loop = 2 extra LLM calls (generate + critique).

```
No reflection:    1 LLM call   = $X
1 iteration:      3 LLM calls  = $3X
2 iterations:     5 LLM calls  = $5X
3 iterations:     7 LLM calls  = $7X
```

Always set a MAX_ITERATIONS cap.

---

## 🧪 Exercises

1. **Essay Reflector**: Build a reflection agent that writes essays. Track how the quality score improves with each iteration. Does it converge?

2. **Cross-Model**: Use `gpt-4o-mini` as generator and `gpt-4o` as critic. Compare results vs same-model reflection.

3. **Multi-Critic**: Create three parallel critics (accuracy, style, completeness) and merge their feedback before revision.

---

## ❓ Self-Check Questions

1. Why is reflection described as "risk reduction, not intelligence"?
2. What's the danger of unlimited reflection iterations?
3. When should you use cross-model reflection vs self-reflection?
4. How does structured scoring improve the reflection loop?
5. What's the cost tradeoff of reflection?

---

## 🔑 Key Takeaways

- Reflection = **Generate → Critique → Revise** loop
- It's for **risk reduction** — catches errors before they reach the user
- Always set **MAX_ITERATIONS** (3 is usually enough)
- Use **structured scoring** (Pydantic) for consistent quality assessment
- **Cross-model** reflection is more expensive but catches more issues
- Cost: each iteration = 2 extra LLM calls. Use wisely.

---

## 🔗 References

- [Reflexion Paper: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
- [LangGraph: Reflection Tutorial](https://langchain-ai.github.io/langgraph/tutorials/reflection/reflection/)
- [Anthropic: Building Effective Agents — Self-Correction](https://www.anthropic.com/engineering/building-effective-agents)

---

**Next:** [04 — Routing & Intent Dispatch →](04-routing-intent-dispatch.md)
