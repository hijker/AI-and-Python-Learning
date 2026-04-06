# 08 — Orchestrator-Executor Pattern ⭐ Deep Dive

## 📖 Concept

The Orchestrator-Executor separates **planning** from **autonomous execution**. A **Designer/Planner agent** creates high-level plans, while an **Executor agent** autonomously carries them out — including making its own decisions, using tools, handling errors, and iterating.

Think of it as: **Architect (designs) + Builder (builds autonomously)**

### Orchestrator-Worker vs Orchestrator-Executor

```
ORCHESTRATOR-WORKER:                    ORCHESTRATOR-EXECUTOR:

Orchestrator: "Write section A"         Designer: "Build a REST API with
Worker A: "Here's section A" ✅          auth, CRUD, and tests"

Worker does ONE task, returns.          Executor: "Let me plan this..."
                                          → Creates files
                                          → Writes code
                                          → Runs tests
                                          → Fixes failures
                                          → Iterates until done ✅

                                        Executor is AUTONOMOUS.
```

### The Architecture

```
┌──────────────────────────────────────────────────────────┐
│               Orchestrator-Executor Pattern                │
│                                                            │
│  ┌────────────────────────────┐                           │
│  │     DESIGNER / PLANNER      │                           │
│  │                              │                           │
│  │  • Understands the goal      │                           │
│  │  • Creates high-level plan   │                           │
│  │  • Defines success criteria  │                           │
│  │  • Does NOT implement        │                           │
│  └──────────┬─────────────────┘                           │
│             │ Plan + Specs                                  │
│             ▼                                               │
│  ┌────────────────────────────┐                           │
│  │     EXECUTOR (Autonomous)   │                           │
│  │                              │                           │
│  │  ┌──────────────────────┐  │                           │
│  │  │  Feasibility Check   │  │                           │
│  │  └──────────┬───────────┘  │                           │
│  │             ▼               │                           │
│  │  ┌──────────────────────┐  │                           │
│  │  │  Implementation      │  │                           │
│  │  │  (write code/content)│  │                           │
│  │  └──────────┬───────────┘  │                           │
│  │             ▼               │                           │
│  │  ┌──────────────────────┐  │                           │
│  │  │  Test / Validate     │  │                           │
│  │  └──────────┬───────────┘  │                           │
│  │             ▼               │                           │
│  │  ┌──────────────────────┐  │                           │
│  │  │  Fix if broken ──────┼──┼──▶ Loop back              │
│  │  └──────────┬───────────┘  │                           │
│  │             ▼               │                           │
│  │  ┌──────────────────────┐  │                           │
│  │  │  Report Results      │  │                           │
│  │  └──────────────────────┘  │                           │
│  └────────────────────────────┘                           │
│                                                            │
│  ┌────────────────────────────┐                           │
│  │     REVIEWER (Optional)     │                           │
│  │  Validates executor output  │                           │
│  │  Can send back for fixes    │                           │
│  └────────────────────────────┘                           │
└──────────────────────────────────────────────────────────┘
```

---

## 🐍 Code: Full Implementation

### Step 1: The Designer Agent

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class TaskSpec(BaseModel):
    """Specification for the executor."""
    title: str = Field(description="Task title")
    description: str = Field(description="Detailed description of what to build")
    requirements: list[str] = Field(description="Specific requirements that must be met")
    success_criteria: list[str] = Field(description="How to verify the task is complete")
    constraints: list[str] = Field(default=[], description="Limitations or rules to follow")

class ExecutionPlan(BaseModel):
    """High-level plan created by the designer."""
    goal: str
    tasks: list[TaskSpec]
    execution_order: str = Field(description="sequential or parallel")

designer_llm = ChatOpenAI(model="gpt-4o").with_structured_output(ExecutionPlan)

def designer_agent(task: str) -> ExecutionPlan:
    return designer_llm.invoke([
        ("system", """You are a software architect / designer.
Your job is to create detailed specifications, NOT to implement.

For each task:
1. Break it into clear, implementable units
2. Define SPECIFIC requirements (not vague)
3. Define success criteria (how to verify it works)
4. Set constraints (what NOT to do)

Be precise. The executor will implement based on YOUR specs."""),
        ("human", task)
    ])
```

### Step 2: The Executor Agent (Autonomous)

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# --- Executor Tools ---
@tool
def write_code(filename: str, content: str) -> str:
    """Write code to a file.

    Args:
        filename: The file path to write to
        content: The code content to write
    """
    # In production, actually write the file
    return f"Successfully wrote {len(content)} chars to {filename}"

@tool
def run_tests(test_file: str) -> str:
    """Run tests and return results.

    Args:
        test_file: Path to the test file to run
    """
    # In production, actually run pytest
    return "All 5 tests passed ✅"

@tool
def lint_code(filename: str) -> str:
    """Run linting on a code file.

    Args:
        filename: Path to the file to lint
    """
    return "No linting errors found"

@tool
def read_file(filename: str) -> str:
    """Read the contents of a file.

    Args:
        filename: Path to the file to read
    """
    return f"Contents of {filename}: ..."

# --- Executor Agent ---
executor = create_react_agent(
    model=ChatOpenAI(model="gpt-4o"),
    tools=[write_code, run_tests, lint_code, read_file],
)

def run_executor(task_spec: TaskSpec) -> str:
    """Run the executor agent on a single task specification."""
    prompt = f"""You are an autonomous executor. Implement this task completely:

TASK: {task_spec.title}
DESCRIPTION: {task_spec.description}

REQUIREMENTS:
{chr(10).join(f'- {r}' for r in task_spec.requirements)}

SUCCESS CRITERIA:
{chr(10).join(f'- {c}' for c in task_spec.success_criteria)}

CONSTRAINTS:
{chr(10).join(f'- {c}' for c in task_spec.constraints)}

Your process:
1. Plan your implementation approach
2. Write the code using write_code tool
3. Run tests using run_tests tool
4. If tests fail, fix and re-test
5. Run linting to ensure code quality
6. Report final status

Do NOT stop until all success criteria are met or you've exhausted 10 iterations."""

    result = executor.invoke({"messages": [("human", prompt)]})
    return result["messages"][-1].content
```

### Step 3: The Full Pipeline

```python
class PipelineState(TypedDict):
    user_request: str
    plan: dict | None
    task_results: Annotated[list[str], operator.add]
    review_feedback: str
    final_output: str
    iteration: int

# --- Node: Design ---
def design_node(state: PipelineState) -> dict:
    plan = designer_agent(state["user_request"])
    return {"plan": plan.model_dump(), "iteration": 0}

# --- Node: Execute All Tasks ---
def execute_node(state: PipelineState) -> dict:
    plan = ExecutionPlan(**state["plan"])
    results = []

    for task_spec in plan.tasks:
        spec = TaskSpec(**task_spec) if isinstance(task_spec, dict) else task_spec
        result = run_executor(spec)
        results.append(f"### {spec.title}\n{result}")

    return {"task_results": results, "iteration": state.get("iteration", 0) + 1}

# --- Node: Review ---
def review_node(state: PipelineState) -> dict:
    reviewer = ChatOpenAI(model="gpt-4o")

    all_results = "\n\n".join(state["task_results"])
    response = reviewer.invoke([
        ("system", """You are a code reviewer. Review the executor's output:
1. Do the results meet all requirements from the plan?
2. Are there any bugs, security issues, or missing features?
3. Is the code quality acceptable?

If everything is good, respond with "APPROVED".
If not, list specific issues to fix."""),
        ("human", f"Plan: {state['plan']}\n\nResults:\n{all_results}")
    ])

    return {"review_feedback": response.content}

# --- Routing ---
def should_continue(state: PipelineState) -> str:
    if "APPROVED" in state.get("review_feedback", ""):
        return "finalize"
    if state.get("iteration", 0) >= 3:
        return "finalize"  # Max iterations reached
    return "execute"  # Re-execute with feedback

# --- Node: Finalize ---
def finalize_node(state: PipelineState) -> dict:
    all_results = "\n\n".join(state["task_results"])
    return {"final_output": f"# Execution Complete\n\n{all_results}\n\n## Review: {state['review_feedback']}"}

# --- Build Graph ---
graph = StateGraph(PipelineState)

graph.add_node("design", design_node)
graph.add_node("execute", execute_node)
graph.add_node("review", review_node)
graph.add_node("finalize", finalize_node)

graph.add_edge(START, "design")
graph.add_edge("design", "execute")
graph.add_edge("execute", "review")
graph.add_conditional_edges("review", should_continue, {
    "execute": "execute",    # Not approved → re-execute
    "finalize": "finalize"   # Approved → done
})
graph.add_edge("finalize", END)

pipeline = graph.compile()

# --- Run ---
result = pipeline.invoke({
    "user_request": "Build a Python REST API with FastAPI that has user authentication (JWT), CRUD operations for a todo list, and comprehensive tests.",
    "plan": None,
    "task_results": [],
    "review_feedback": "",
    "final_output": "",
    "iteration": 0
})

print(result["final_output"])
```

---

## The Review Loop (Self-Healing)

The power of this pattern is the **feedback loop**: if the reviewer finds issues, the executor tries again with the feedback:

```
┌────────┐    ┌─────────┐    ┌────────┐
│Designer│───▶│Executor │───▶│Reviewer│
└────────┘    └─────────┘    └───┬────┘
                   ▲              │
                   │    Not OK    │
                   └──────────────┘
                        │
                       OK
                        │
                        ▼
                   ┌────────┐
                   │ Done ✅│
                   └────────┘
```

This is the **Reflexion** pattern combined with Orchestrator-Executor — making it **self-healing**.

---

## Real-World Applications

| Application | Designer Creates | Executor Does |
|-------------|-----------------|---------------|
| **Coding Agents** (Devin-style) | Architecture specs | Writes, tests, debugs code |
| **Content Pipeline** | Content brief + outline | Writes, edits, formats content |
| **Data Pipeline** | ETL specification | Builds, tests, deploys pipeline |
| **DevOps Automation** | Infrastructure plan | Provisions, configures, validates |

---

## 🧪 Exercises

1. **Documentation Generator**: Designer analyzes code and creates doc specs. Executor writes documentation for each module. Reviewer checks completeness.

2. **Self-Healing Code**: Build the full Design → Execute → Review loop for a simple Python utility. Make the executor actually fix issues found by the reviewer.

3. **Multi-Executor**: Send different task specs to different executor types (code executor with code tools, content executor with writing tools, test executor with testing tools).

---

## ❓ Self-Check Questions

1. How does Orchestrator-Executor differ from Orchestrator-Worker?
2. Why is the reviewer/feedback loop important?
3. What makes the executor "autonomous" compared to a worker?
4. When would you choose this pattern over simple planning?
5. How does this pattern relate to real coding agents like Devin?

---

## 🔑 Key Takeaways

- **Designer** creates specs and success criteria — does NOT implement
- **Executor** is an autonomous agent that implements, tests, and iterates
- The **review loop** enables self-healing — executor fixes its own mistakes
- This is the pattern behind **coding agents** (Devin, Cursor Agent, etc.)
- More expensive than orchestrator-worker (executor runs multiple LLM calls)
- Best for complex tasks that need **autonomous multi-step implementation**

---

## 🔗 References

- [ComposioHQ Agent Orchestrator](https://github.com/ComposioHQ/agent-orchestrator)
- [Reflexion: Self-Healing Agents](https://arxiv.org/abs/2303.11366)
- [LangGraph: Multi-Agent Architectures](https://langchain-ai.github.io/langgraph/concepts/multi_agent/)
- [Building Self-Healing AI (Stevens)](https://online.stevens.edu/blog/building-self-healing-ai-orchestrator-reflexion-patterns/)

---

**Next:** [09 — Evaluator-Optimizer →](09-evaluator-optimizer.md)
