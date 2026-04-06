# 09 — Evaluator-Optimizer Pattern

## 📖 Concept

The Evaluator-Optimizer pattern uses an **LLM-as-judge** to score outputs and conditionally route for improvement. It's a structured version of reflection with explicit scoring, thresholds, and iteration caps.

### The Flow

```
┌───────────┐     ┌───────────┐     ┌───────────────┐
│ Generator  │────▶│ Evaluator  │────▶│ Score >= 8?   │
│ (creates)  │     │ (scores)   │     │               │
└───────────┘     └───────────┘     │  Yes → OUTPUT  │
     ▲                               │  No  → Optimize│
     │                               └───────┬───────┘
     │                                       │
     │            ┌───────────┐              │
     └────────────│ Optimizer  │◀─────────────┘
                  │ (improves) │
                  └───────────┘
```

---

## 🐍 Code: LLM-as-Judge with Structured Scoring

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

# --- Evaluation Schema ---
class Evaluation(BaseModel):
    accuracy: int = Field(ge=1, le=10, description="Factual accuracy 1-10")
    completeness: int = Field(ge=1, le=10, description="Covers all requirements 1-10")
    clarity: int = Field(ge=1, le=10, description="Clear and well-structured 1-10")
    overall: int = Field(ge=1, le=10, description="Overall quality 1-10")
    issues: list[str] = Field(description="Specific issues found")
    strengths: list[str] = Field(description="What's working well")

QUALITY_THRESHOLD = 8
MAX_ITERATIONS = 3

# --- State ---
class EvalOptState(TypedDict):
    task: str
    output: str
    evaluation: dict
    iteration: int

# --- LLMs ---
generator = ChatOpenAI(model="gpt-4o-mini")
evaluator = ChatOpenAI(model="gpt-4o").with_structured_output(Evaluation)
optimizer = ChatOpenAI(model="gpt-4o")

# --- Node: Generate ---
def generate(state: EvalOptState) -> dict:
    if state.get("iteration", 0) == 0:
        response = generator.invoke([
            ("system", "You are an expert writer. Produce high-quality content."),
            ("human", state["task"])
        ])
    else:
        # Use evaluation feedback to improve
        eval_data = state["evaluation"]
        response = optimizer.invoke([
            ("system", f"""Improve this output based on the evaluation:

ISSUES TO FIX:
{chr(10).join(f'- {i}' for i in eval_data.get('issues', []))}

KEEP THESE STRENGTHS:
{chr(10).join(f'- {s}' for s in eval_data.get('strengths', []))}

Current scores: accuracy={eval_data.get('accuracy')}, completeness={eval_data.get('completeness')}, clarity={eval_data.get('clarity')}
Target: all scores >= {QUALITY_THRESHOLD}"""),
            ("human", f"Original task: {state['task']}\n\nCurrent output:\n{state['output']}")
        ])

    return {"output": response.content, "iteration": state.get("iteration", 0) + 1}

# --- Node: Evaluate ---
def evaluate(state: EvalOptState) -> dict:
    result = evaluator.invoke([
        ("system", f"""You are a strict quality evaluator. Score the output on a 1-10 scale.
Be critical but fair. An 8+ means production-ready quality.

Original task: {state['task']}"""),
        ("human", state["output"])
    ])
    return {"evaluation": result.model_dump()}

# --- Routing ---
def should_continue(state: EvalOptState) -> str:
    eval_data = state.get("evaluation", {})
    score = eval_data.get("overall", 0)

    if score >= QUALITY_THRESHOLD:
        return END  # Good enough!
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return END  # Max attempts reached
    return "generate"  # Try to improve

# --- Build Graph ---
graph = StateGraph(EvalOptState)
graph.add_node("generate", generate)
graph.add_node("evaluate", evaluate)

graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {
    "generate": "generate",
    END: END
})

app = graph.compile()

# --- Run ---
result = app.invoke({
    "task": "Write a technical blog post explaining Docker containers to junior developers. Include practical examples.",
    "output": "",
    "evaluation": {},
    "iteration": 0
})

print(f"Iterations: {result['iteration']}")
print(f"Final Score: {result['evaluation']['overall']}/10")
print(f"Output:\n{result['output'][:500]}...")
```

### Multi-Criteria Evaluation with Weighted Scores

```python
class WeightedEvaluation(BaseModel):
    criteria: dict[str, int] = Field(description="Score for each criterion (1-10)")
    weights: dict[str, float] = Field(description="Weight for each criterion (0-1)")

    @property
    def weighted_score(self) -> float:
        total = sum(
            self.criteria[k] * self.weights.get(k, 1.0)
            for k in self.criteria
        )
        weight_sum = sum(self.weights.get(k, 1.0) for k in self.criteria)
        return total / weight_sum

# Example weights for a code review:
# accuracy: 0.3 (most important)
# security: 0.25
# performance: 0.2
# readability: 0.15
# style: 0.1
```

---

## 🧪 Exercises

1. **Code Quality Optimizer**: Build an evaluator that scores generated code on correctness, readability, performance, and security. Optimize until all scores ≥ 7.

2. **A/B Evaluation**: Generate two versions of the same content. Have the evaluator compare them and pick the better one. Track which generation strategy wins more often.

3. **Human-in-the-Loop Eval**: Add a step where the evaluation is shown to the user, who can override the score or add feedback before the next optimization round.

---

## 🔑 Key Takeaways

- **LLM-as-judge** provides consistent, structured quality assessment
- Use **Pydantic models** for scoring to get reliable numerical scores
- Set a **quality threshold** (e.g., 8/10) and **iteration cap** (e.g., 3)
- **Separate evaluator from generator** — different models or at minimum different prompts
- Track scores across iterations to verify improvement
- Combine with other patterns (reflection, orchestrator-worker) for maximum quality

---

## 🔗 References

- [LLM-as-Judge Paper](https://arxiv.org/abs/2306.05685)
- [LangSmith: Evaluations](https://docs.smith.langchain.com/evaluation)
- [Anthropic: Evaluator-Optimizer](https://www.anthropic.com/engineering/building-effective-agents)

---

**Next:** [10 — Multi-Agent Collaboration →](10-multi-agent-collaboration.md)
