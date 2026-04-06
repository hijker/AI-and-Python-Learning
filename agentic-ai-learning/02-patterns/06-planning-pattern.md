# 06 — Planning Pattern

## 📖 Concept

The Planning pattern lets an LLM **decompose a complex task into a structured plan of sub-tasks** before executing anything. Plan first, execute second.

### The Flow

```
┌──────────────────────────────────────────────────────┐
│                   Planning Pattern                     │
│                                                        │
│   ┌──────────┐     ┌──────────────────────────────┐  │
│   │  TASK     │────▶│  PLANNER (LLM)                │  │
│   │  (Input)  │     │  Decompose into sub-tasks     │  │
│   └──────────┘     └──────────┬───────────────────┘  │
│                                │                       │
│                    ┌───────────┼───────────┐           │
│                    ▼           ▼           ▼           │
│               ┌────────┐ ┌────────┐ ┌────────┐       │
│               │Step 1  │ │Step 2  │ │Step 3  │       │
│               │Research│ │Analyze │ │Write   │       │
│               └───┬────┘ └───┬────┘ └───┬────┘       │
│                   │          │          │              │
│                   ▼          ▼          ▼              │
│               ┌──────────────────────────────┐        │
│               │  EXECUTOR (Sequential/Parallel)│       │
│               │  Execute each sub-task         │       │
│               └──────────────┬───────────────┘        │
│                              │                        │
│                              ▼                        │
│                        ┌──────────┐                   │
│                        │  OUTPUT   │                   │
│                        └──────────┘                   │
└──────────────────────────────────────────────────────┘
```

### Planning vs Other Patterns

| Pattern | Who plans? | When? |
|---------|-----------|-------|
| **Chain** | Developer | Design time (fixed) |
| **ReAct** | LLM | Step-by-step (emergent) |
| **Planning** | LLM | Upfront (before execution) |
| **Orchestrator-Worker** | LLM | Dynamic (during execution) |

---

## 🐍 Code: Planning Agent

### Step 1: Plan Generation

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class Step(BaseModel):
    """A single step in the plan."""
    step_number: int
    description: str = Field(description="What this step does")
    tool_needed: str | None = Field(description="Tool to use, or null if no tool needed")
    depends_on: list[int] = Field(default=[], description="Step numbers this depends on")

class Plan(BaseModel):
    """A structured plan to accomplish the task."""
    goal: str = Field(description="The overall goal")
    steps: list[Step] = Field(description="Ordered list of steps")
    estimated_complexity: str = Field(description="low, medium, or high")

planner = ChatOpenAI(model="gpt-4o").with_structured_output(Plan)

PLANNER_PROMPT = """You are a task planner. Break down the user's request into
a clear, actionable plan with numbered steps.

Rules:
- Each step should be atomic (one clear action)
- Identify which tools are needed for each step
- Mark dependencies (which steps must complete before others can start)
- Independent steps can run in parallel
- Keep plans to 3-7 steps

Available tools: search, calculate, write_file, send_email"""

def create_plan(task: str) -> Plan:
    return planner.invoke([
        ("system", PLANNER_PROMPT),
        ("human", task)
    ])

# Test
plan = create_plan("Research the top 3 AI frameworks in 2026, compare their features, and write a recommendation report")
print(f"Goal: {plan.goal}")
print(f"Complexity: {plan.estimated_complexity}")
for step in plan.steps:
    deps = f" (after step {step.depends_on})" if step.depends_on else ""
    tool = f" [{step.tool_needed}]" if step.tool_needed else ""
    print(f"  {step.step_number}. {step.description}{tool}{deps}")
```

### Step 2: Plan Execution

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, SystemMessage

class PlanExecuteState(TypedDict):
    task: str
    plan: list[dict]       # The plan steps
    current_step: int      # Which step we're on
    results: Annotated[list[str], operator.add]  # Results from each step
    final_output: str

llm = ChatOpenAI(model="gpt-4o")

# --- Node: Create Plan ---
def plan_node(state: PlanExecuteState) -> dict:
    plan = create_plan(state["task"])
    return {
        "plan": [s.model_dump() for s in plan.steps],
        "current_step": 0
    }

# --- Node: Execute Current Step ---
def execute_step(state: PlanExecuteState) -> dict:
    step = state["plan"][state["current_step"]]

    prompt = f"""Execute this step of the plan:

Overall task: {state['task']}

Previous results:
{chr(10).join(f'Step {i+1}: {r}' for i, r in enumerate(state['results']))}

Current step ({step['step_number']}): {step['description']}
Tool to use: {step.get('tool_needed', 'none')}

Execute this step and provide the result."""

    response = llm.invoke([SystemMessage(content=prompt)])

    return {
        "results": [response.content],
        "current_step": state["current_step"] + 1
    }

# --- Node: Compile Final Output ---
def compile_output(state: PlanExecuteState) -> dict:
    all_results = "\n\n".join(
        f"## Step {i+1}: {state['plan'][i]['description']}\n{result}"
        for i, result in enumerate(state["results"])
    )
    prompt = f"""Compile these step results into a final, polished output:

Task: {state['task']}

Results:
{all_results}

Create a well-structured final response."""

    response = llm.invoke([SystemMessage(content=prompt)])
    return {"final_output": response.content}

# --- Routing ---
def should_continue(state: PlanExecuteState) -> str:
    if state["current_step"] >= len(state["plan"]):
        return "compile"
    return "execute"

# --- Build Graph ---
graph = StateGraph(PlanExecuteState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_step)
graph.add_node("compile", compile_output)

graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges("execute", should_continue, {
    "execute": "execute",   # More steps → loop
    "compile": "compile"    # All done → compile
})
graph.add_edge("compile", END)

app = graph.compile()

# --- Run ---
result = app.invoke({
    "task": "Compare Python and Rust for building web APIs",
    "plan": [],
    "current_step": 0,
    "results": [],
    "final_output": ""
})

print(result["final_output"])
```

### Advanced: Plan with Replanning

Sometimes the plan needs adjustment mid-execution:

```python
def replan_node(state: PlanExecuteState) -> dict:
    """Check if the plan still makes sense given results so far."""
    prompt = f"""You are a plan reviewer. Given the results so far, should the remaining plan be adjusted?

Original task: {state['task']}

Results so far:
{chr(10).join(f'Step {i+1}: {r[:100]}' for i, r in enumerate(state['results']))}

Remaining steps:
{chr(10).join(f'{s["step_number"]}. {s["description"]}' for s in state['plan'][state['current_step']:])}

If the plan is still good, respond with "CONTINUE".
If it needs changes, provide the updated remaining steps."""

    response = llm.invoke([SystemMessage(content=prompt)])

    if "CONTINUE" in response.content:
        return {}  # No changes

    # Replan — regenerate remaining steps
    new_plan = create_plan(f"{state['task']}\n\nContext from previous steps: {state['results']}")
    remaining = [s.model_dump() for s in new_plan.steps]

    # Replace remaining steps
    completed = state["plan"][:state["current_step"]]
    return {"plan": completed + remaining}
```

---

## Plan Visualization

```python
def visualize_plan(plan: Plan):
    """Print a visual representation of the plan."""
    print(f"\n{'='*50}")
    print(f"PLAN: {plan.goal}")
    print(f"Complexity: {plan.estimated_complexity}")
    print(f"{'='*50}")

    for step in plan.steps:
        deps = f" ← depends on [{', '.join(str(d) for d in step.depends_on)}]" if step.depends_on else ""
        tool = f" 🔧 {step.tool_needed}" if step.tool_needed else " 🧠 (thinking)"
        print(f"  [{step.step_number}]{tool} {step.description}{deps}")

    # Show parallel opportunities
    independent = [s for s in plan.steps if not s.depends_on]
    if len(independent) > 1:
        print(f"\n  ⚡ Steps {[s.step_number for s in independent]} can run in parallel!")
```

---

## When to Use Planning

| Use Planning When | Don't Use When |
|-------------------|----------------|
| Complex multi-step tasks | Simple single-step tasks |
| Steps can be defined upfront | Steps emerge dynamically (use Orchestrator-Worker) |
| Need predictable execution | Need flexible, adaptive behavior |
| Want to show plan to user first | Speed is critical |
| Want human approval of plan | Fully autonomous operation |

---

## 🧪 Exercises

1. **Travel Planner**: Build a planning agent that takes "Plan a 5-day trip to Japan" and generates a structured day-by-day plan with activities, restaurants, and transport.

2. **Plan with Parallel Detection**: Extend the planner to detect which steps can run in parallel (no dependencies) and execute them concurrently.

3. **Replanning**: Build a plan-execute-replan loop. After each step, check if the plan needs adjustment based on results.

---

## ❓ Self-Check Questions

1. How does Planning differ from ReAct's step-by-step approach?
2. Why is structured output (Pydantic) important for planning?
3. When would you add replanning to your plan-execute loop?
4. How do dependencies between steps affect execution?
5. Can planning and parallelization be combined? How?

---

## 🔑 Key Takeaways

- **Plan first, execute second** — decompose complex tasks into atomic steps
- Use **structured output** (Pydantic) for reliable plan generation
- Mark **dependencies** to identify parallel execution opportunities
- **Replanning** adds adaptability — adjust the plan based on intermediate results
- Planning works best when tasks are **well-defined** and steps are **predictable**
- Combine with parallelization for faster execution of independent steps

---

## 🔗 References

- [LangGraph: Plan-and-Execute](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/)
- [Plan-and-Solve Paper](https://arxiv.org/abs/2305.04091)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)

---

**Next:** [07 — Orchestrator-Worker ⭐ →](07-orchestrator-worker.md)
