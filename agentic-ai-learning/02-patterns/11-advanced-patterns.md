# 11 — Advanced Patterns

## 📖 Overview

These are advanced/emerging patterns that build on the core patterns. Each solves a specific problem that the basic patterns don't address well.

---

## 1. Tree of Thoughts (ToT)

Explores **multiple reasoning branches in parallel**, evaluates each, and picks the best path. Like a chess player thinking several moves ahead.

```
                    ┌─ Thought A1 ─ Thought A2 ─ Score: 7
                    │
Question ──────────┼─ Thought B1 ─ Thought B2 ─ Score: 9  ← Best!
                    │
                    └─ Thought C1 ─ Thought C2 ─ Score: 4
```

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import asyncio

class ThoughtBranch(BaseModel):
    reasoning: str = Field(description="The reasoning chain")
    confidence: float = Field(ge=0, le=1, description="Confidence in this path")
    answer: str = Field(description="The proposed answer")

async def tree_of_thoughts(question: str, num_branches: int = 3) -> str:
    llm = ChatOpenAI(model="gpt-4o")
    evaluator = ChatOpenAI(model="gpt-4o").with_structured_output(ThoughtBranch)

    # Generate multiple reasoning branches in parallel
    async def generate_branch(i: int):
        return await evaluator.ainvoke([
            ("system", f"""Think about this problem from perspective #{i+1}.
Use a different approach than other perspectives.
Show your step-by-step reasoning. Rate your confidence."""),
            ("human", question)
        ])

    branches = await asyncio.gather(*[generate_branch(i) for i in range(num_branches)])

    # Pick the highest confidence branch
    best = max(branches, key=lambda b: b.confidence)
    return best.answer

# Use it
answer = asyncio.run(tree_of_thoughts("What number comes next: 2, 6, 14, 30, ?"))
```

**Best for:** Math, logic puzzles, strategic planning, ambiguous problems.

---

## 2. Ensemble Verification

Multiple agents **independently** process the same task. Outputs are aggregated to reduce single-model bias.

```
            ┌─── GPT-4o ──── Answer A ───┐
            │                              │
Question ───┼─── Claude ──── Answer B ────┼──▶ Majority Vote / Synthesis
            │                              │
            └─── Gemini ──── Answer C ───┘
```

```python
import asyncio
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

async def ensemble_verify(question: str) -> str:
    models = [
        ChatOpenAI(model="gpt-4o"),
        ChatAnthropic(model="claude-sonnet-4-20250514"),
        ChatGoogleGenerativeAI(model="gemini-2.0-flash"),
    ]

    # All models answer the same question
    tasks = [model.ainvoke([("human", question)]) for model in models]
    responses = await asyncio.gather(*tasks)
    answers = [r.content for r in responses]

    # Synthesize with a judge
    judge = ChatOpenAI(model="gpt-4o")
    synthesis = await judge.ainvoke([
        ("system", """You received answers from 3 different AI models.
Compare them. Identify consensus and disagreements.
Provide the most accurate, well-supported answer."""),
        ("human", f"Question: {question}\n\nModel 1: {answers[0]}\n\nModel 2: {answers[1]}\n\nModel 3: {answers[2]}")
    ])

    return synthesis.content
```

**Best for:** High-stakes decisions, fact-checking, reducing hallucination.

---

## 3. Sandbox / Pre-Execution Validation

**Simulate actions in a safe environment** before executing in production. Critical for irreversible operations.

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────┐
│  Agent    │────▶│  Sandbox     │────▶│  Validate    │────▶│  Execute   │
│  Plans    │     │  (Simulate)  │     │  (Check OK?) │     │  (For Real)│
│  Action   │     │  Safe env    │     │              │     │            │
└──────────┘     └──────────────┘     └──────────────┘     └────────────┘
```

```python
class SandboxState(TypedDict):
    action: dict          # What the agent wants to do
    sandbox_result: str   # Simulation result
    approved: bool        # Whether it's safe to execute

def sandbox_execute(state: SandboxState) -> dict:
    """Run the action in a sandboxed environment."""
    action = state["action"]

    # Simulate the action safely
    if action["type"] == "database_query":
        # Run against a read-only replica
        result = execute_on_replica(action["query"])
    elif action["type"] == "api_call":
        # Use staging environment
        result = call_staging_api(action["endpoint"], action["payload"])
    elif action["type"] == "file_write":
        # Write to temp directory
        result = write_to_temp(action["filename"], action["content"])

    return {"sandbox_result": result}

def validate(state: SandboxState) -> dict:
    """Check if sandbox result is safe."""
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        ("system", "Review this sandboxed execution result. Is it safe to run in production?"),
        ("human", f"Action: {state['action']}\nResult: {state['sandbox_result']}")
    ])
    approved = "SAFE" in response.content.upper()
    return {"approved": approved}
```

**Best for:** Financial transactions, database writes, API mutations, infrastructure changes.

---

## 4. Adaptive Tool Selection

The agent dynamically optimizes for **speed, cost, and accuracy** based on task complexity:

```
Simple question ──▶ Internal reasoning (fast, free)
Medium question ──▶ Cached tool call (medium, cheap)
Hard question   ──▶ Full search + reasoning (slow, expensive)
```

```python
from pydantic import BaseModel, Field
from enum import Enum

class Complexity(str, Enum):
    TRIVIAL = "trivial"    # Answer from knowledge
    MODERATE = "moderate"  # Quick tool call
    COMPLEX = "complex"    # Multiple tool calls + reasoning

class ComplexityAssessment(BaseModel):
    complexity: Complexity
    reasoning: str

classifier = ChatOpenAI(model="gpt-4o-mini").with_structured_output(ComplexityAssessment)

def adaptive_respond(question: str):
    # Step 1: Assess complexity (cheap, fast)
    assessment = classifier.invoke([
        ("system", "Classify question complexity: trivial (general knowledge), moderate (needs 1 lookup), complex (needs research)"),
        ("human", question)
    ])

    # Step 2: Route based on complexity
    if assessment.complexity == Complexity.TRIVIAL:
        # Use cheap model, no tools
        llm = ChatOpenAI(model="gpt-4o-mini")
        return llm.invoke([("human", question)]).content

    elif assessment.complexity == Complexity.MODERATE:
        # Use medium model with one tool
        llm = ChatOpenAI(model="gpt-4o-mini").bind_tools([search])
        return run_single_tool_agent(llm, question)

    else:
        # Use powerful model with full tool suite
        llm = ChatOpenAI(model="gpt-4o").bind_tools([search, calculate, analyze])
        return run_full_agent(llm, question)
```

**Best for:** Cost optimization, high-volume systems, variable complexity workloads.

---

## 5. Human-in-the-Loop (HITL)

Agent pauses at critical decision points for human approval:

```python
from langgraph.checkpoint.memory import MemorySaver

# Compile with interrupt points
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["execute_action"]  # Pause before risky actions
)

# Run until interrupt
config = {"configurable": {"thread_id": "user-123"}}
result = app.invoke({"messages": [("human", "Delete all inactive users")]}, config)

# Show user what the agent wants to do
print("Agent wants to execute:", result["pending_action"])
# User approves or rejects...

# Resume if approved
app.invoke(None, config)  # Continue from checkpoint
```

---

## Pattern Decision Tree

```
Start
  │
  ├── Is it a single-step task?
  │     ├── Yes → Tool Use or direct LLM
  │     └── No ↓
  │
  ├── Are steps known upfront?
  │     ├── Yes → Planning or Parallelization
  │     └── No ↓
  │
  ├── Do you need dynamic subtask creation?
  │     ├── Yes → Orchestrator-Worker
  │     └── No ↓
  │
  ├── Is output quality the primary concern?
  │     ├── Yes → Evaluator-Optimizer or Reflection
  │     └── No ↓
  │
  ├── Do you need multiple perspectives?
  │     ├── Yes → Multi-Agent or Ensemble
  │     └── No ↓
  │
  ├── Is it a high-stakes / irreversible action?
  │     ├── Yes → Sandbox + HITL
  │     └── No → ReAct (default)
  │
  └── When in doubt → Start with ReAct. Add complexity as needed.
```

---

## 🧪 Exercises

1. **Tree of Thoughts**: Implement ToT for a logic puzzle. Compare answer quality vs single-shot response.

2. **Ensemble**: Build a fact-checking ensemble with 3 models. Test with 5 true and 5 false statements. Measure accuracy improvement.

3. **Adaptive Router**: Build a cost-aware router that uses cheap models for easy queries and expensive models for hard ones. Track cost savings.

---

## 🔑 Key Takeaways

- **Tree of Thoughts** = parallel reasoning branches, pick the best
- **Ensemble** = multiple models, aggregate results, reduce bias
- **Sandbox** = simulate before executing, critical for safety
- **Adaptive Selection** = match model/tool complexity to task difficulty
- **HITL** = pause for human approval at critical points
- Most production systems **combine 4-6 patterns** — start simple, add as needed

---

## 🔗 References

- [Tree of Thoughts Paper](https://arxiv.org/abs/2305.10601)
- [LangGraph: Human-in-the-Loop](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- [29 Agentic Design Patterns (GitHub)](https://github.com/zeljkoavramovic/agentic-design-patterns)

---

**Phase 2 Complete! Next:** [Phase 3: Evals & Model Selection →](../03-evals-and-model-selection/01-eval-procedure.md)
