# 07 — Orchestrator-Worker Pattern ⭐ Deep Dive

## 📖 Concept

The Orchestrator-Worker pattern has a **central orchestrator LLM** that dynamically breaks a task into subtasks at runtime and dispatches them to specialized **worker agents**. Unlike planning (where steps are fixed upfront) or parallelization (where tasks are hardcoded), the orchestrator **decides what workers to create and what to send them** based on the input.

> *"If subtasks emerge dynamically during execution, reach for Orchestrator-Worker."*

### The Architecture

```
┌────────────────────────────────────────────────────────┐
│                  Orchestrator-Worker                     │
│                                                          │
│   ┌──────────────────────────────────────┐              │
│   │         ORCHESTRATOR (LLM)            │              │
│   │                                       │              │
│   │  1. Analyze the task                  │              │
│   │  2. Decide what workers are needed    │              │
│   │  3. Create subtasks dynamically       │              │
│   │  4. Dispatch to workers               │              │
│   │  5. Collect & synthesize results      │              │
│   └───────────┬───────────────────────────┘              │
│               │                                          │
│       ┌───────┼───────┬───────────┐                      │
│       │       │       │           │                      │
│       ▼       ▼       ▼           ▼                      │
│   ┌──────┐┌──────┐┌──────┐  ┌──────┐                   │
│   │Worker││Worker││Worker│  │Worker│  ← Created         │
│   │  A   ││  B   ││  C   │  │  D   │    dynamically!    │
│   └──┬───┘└──┬───┘└──┬───┘  └──┬───┘                   │
│      │       │       │          │                        │
│      └───────┴───────┴──────────┘                        │
│               │                                          │
│               ▼                                          │
│   ┌──────────────────────────────────────┐              │
│   │         SYNTHESIZER                    │              │
│   │  Combine all worker results into       │              │
│   │  a cohesive final output               │              │
│   └──────────────────────────────────────┘              │
└────────────────────────────────────────────────────────┘
```

### How It Differs from Other Patterns

| | Parallelization | Planning | Orchestrator-Worker |
|---|---|---|---|
| Tasks decided | By developer | By LLM (upfront) | By LLM (dynamically) |
| # of tasks | Fixed | Fixed after planning | Can change at runtime |
| Adaptability | None | Limited (replan) | High |
| LangGraph feature | Parallel edges | Sequential nodes | `Send()` API |

---

## 🐍 Code: Full Orchestrator-Worker Implementation

### The Key: LangGraph's `Send()` API

`Send()` lets the orchestrator **dynamically create worker nodes at runtime**:

```python
from langgraph.types import Send

# Instead of fixed edges, the orchestrator creates workers on-the-fly:
def orchestrate(state):
    # LLM decides what sections to write
    sections = ["Introduction", "Market Analysis", "Technical Deep Dive", "Conclusion"]
    # Dynamically send each section to a worker!
    return [Send("worker", {"section": s, "context": state["task"]}) for s in sections]
```

### Complete Example: Report Writer

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# --- Schemas ---
class Section(BaseModel):
    title: str = Field(description="Section title")
    description: str = Field(description="What this section should cover")
    research_needed: bool = Field(description="Whether this section needs research")

class ReportPlan(BaseModel):
    sections: list[Section] = Field(description="Sections to include in the report")

# --- State ---
class OrchestratorState(TypedDict):
    task: str
    sections: list[dict]                          # Planned sections
    completed_sections: Annotated[list[str], operator.add]  # Worker outputs
    final_report: str

class WorkerState(TypedDict):
    section: str       # Section title
    description: str   # What to write
    context: str       # Overall task context

# --- LLMs ---
orchestrator_llm = ChatOpenAI(model="gpt-4o").with_structured_output(ReportPlan)
worker_llm = ChatOpenAI(model="gpt-4o-mini")
synthesizer_llm = ChatOpenAI(model="gpt-4o")

# --- Node: Orchestrator ---
def orchestrator(state: OrchestratorState) -> dict:
    """Analyze the task and decide what sections/workers are needed."""
    plan = orchestrator_llm.invoke([
        ("system", """You are a report planner. Analyze the task and decide what
        sections the report should have. Each section will be written by a
        specialized worker. Create 3-6 sections."""),
        ("human", state["task"])
    ])
    return {"sections": [s.model_dump() for s in plan.sections]}

# --- Dynamic Dispatch: Send to Workers ---
def dispatch_workers(state: OrchestratorState):
    """Dynamically create a worker for each section using Send()."""
    return [
        Send("worker", {
            "section": section["title"],
            "description": section["description"],
            "context": state["task"]
        })
        for section in state["sections"]
    ]

# --- Node: Worker ---
def worker(state: WorkerState) -> dict:
    """Write one section of the report."""
    response = worker_llm.invoke([
        ("system", f"""You are a specialist writer. Write the following section
        of a report. Be detailed, use specific data points where possible.

        Overall report topic: {state['context']}"""),
        ("human", f"Write the section: {state['section']}\nDescription: {state['description']}")
    ])
    return {"completed_sections": [f"## {state['section']}\n\n{response.content}"]}

# --- Node: Synthesizer ---
def synthesizer(state: OrchestratorState) -> dict:
    """Combine all section outputs into a cohesive report."""
    all_sections = "\n\n---\n\n".join(state["completed_sections"])

    response = synthesizer_llm.invoke([
        ("system", """You are a report editor. Combine these sections into a
        cohesive, well-structured report. Add an executive summary at the top.
        Ensure smooth transitions between sections. Fix any inconsistencies."""),
        ("human", f"Task: {state['task']}\n\nSections:\n{all_sections}")
    ])
    return {"final_report": response.content}

# --- Build Graph ---
graph = StateGraph(OrchestratorState)

graph.add_node("orchestrator", orchestrator)
graph.add_node("worker", worker)
graph.add_node("synthesizer", synthesizer)

# Flow: START → Orchestrator → Dynamic Workers → Synthesizer → END
graph.add_edge(START, "orchestrator")
graph.add_conditional_edges("orchestrator", dispatch_workers)  # Dynamic Send()!
graph.add_edge("worker", "synthesizer")
graph.add_edge("synthesizer", END)

app = graph.compile()

# --- Run ---
result = app.invoke({
    "task": "Write a comprehensive report on the state of AI agents in 2026, covering technology, market trends, and future predictions.",
    "sections": [],
    "completed_sections": [],
    "final_report": ""
})

print(result["final_report"])
```

### Example: Code Generation with Orchestrator-Worker

```python
class CodeOrchestratorState(TypedDict):
    task: str
    modules: list[dict]
    completed_modules: Annotated[list[str], operator.add]
    final_code: str

class ModulePlan(BaseModel):
    modules: list[dict] = Field(description="Code modules to implement")

def code_orchestrator(state: CodeOrchestratorState):
    """Plan what code modules are needed."""
    planner = ChatOpenAI(model="gpt-4o").with_structured_output(ModulePlan)
    plan = planner.invoke([
        ("system", """Plan the code modules needed for this project.
        Each module should be a separate file/class with clear responsibility.
        Return module name, description, and dependencies."""),
        ("human", state["task"])
    ])
    return {"modules": plan.modules}

def dispatch_coders(state: CodeOrchestratorState):
    """Send each module to a worker coder."""
    return [
        Send("code_worker", {
            "module": mod["name"],
            "spec": mod["description"],
            "context": state["task"]
        })
        for mod in state["modules"]
    ]

def code_worker(state) -> dict:
    """Write code for one module."""
    coder = ChatOpenAI(model="gpt-4o")
    response = coder.invoke([
        ("system", "You are an expert Python developer. Write clean, well-documented code."),
        ("human", f"Implement module: {state['module']}\nSpec: {state['spec']}\nProject: {state['context']}")
    ])
    return {"completed_modules": [f"# === {state['module']} ===\n{response.content}"]}
```

---

## Orchestrator-Worker vs Orchestrator-Executor

| Feature | Orchestrator-Worker | Orchestrator-Executor |
|---------|--------------------|-----------------------|
| Workers are | Simple, focused tasks | Autonomous agents |
| Worker autonomy | Low (execute one task) | High (plan + execute) |
| Communication | One-shot (task → result) | May involve back-and-forth |
| Example | Write a section | Build & test a feature |
| Complexity | Medium | High |

---

## Production Considerations

### 1. Worker Failure Handling

```python
def worker_with_retry(state: WorkerState) -> dict:
    """Worker with error handling and retry."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = worker_llm.invoke([...])
            return {"completed_sections": [response.content]}
        except Exception as e:
            if attempt == max_retries - 1:
                return {"completed_sections": [f"[ERROR in {state['section']}]: {str(e)}"]}
```

### 2. Dynamic Worker Count

```python
def dispatch_workers(state):
    """Limit max workers to control cost."""
    MAX_WORKERS = 5
    sections = state["sections"][:MAX_WORKERS]
    return [Send("worker", {...}) for section in sections]
```

### 3. Worker Specialization

```python
def dispatch_to_specialists(state):
    """Route to different worker types based on section needs."""
    sends = []
    for section in state["sections"]:
        if section.get("research_needed"):
            sends.append(Send("research_worker", {...}))  # Has search tools
        else:
            sends.append(Send("writing_worker", {...}))   # Writing only
    return sends
```

---

## 🧪 Exercises

1. **Blog Post Generator**: Build an orchestrator that takes a topic, plans sections (intro, key points, examples, conclusion), dispatches workers for each section, and synthesizes into a blog post.

2. **Test Generator**: Orchestrator analyzes code → creates test cases per function → workers write each test → synthesizer creates the test file.

3. **Multi-Specialist**: Create an orchestrator with 3 types of workers: researchers (with search tools), writers (text generation), and reviewers (critique). Route tasks to the appropriate specialist.

---

## ❓ Self-Check Questions

1. What makes orchestrator-worker different from simple parallelization?
2. What is `Send()` in LangGraph and why is it essential for this pattern?
3. How does the orchestrator decide how many workers to create?
4. What happens if one worker fails? How should you handle it?
5. When would you choose orchestrator-worker over planning?

---

## 🔑 Key Takeaways

- **Orchestrator** = LLM brain that dynamically plans and dispatches tasks
- **Workers** = focused agents that execute one specific subtask
- **`Send()` API** in LangGraph enables dynamic worker creation at runtime
- Unlike parallelization, the number and type of workers is **decided at runtime**
- Always add **error handling**, **max worker limits**, and **synthesis** steps
- This is the pattern behind most **production orchestration frameworks** (LangGraph, AutoGen)

---

## 🔗 References

- [LangGraph: Send() API — Dynamic Dispatch](https://langchain-ai.github.io/langgraph/how-tos/send/)
- [Orchestrator-Worker in LangGraph (ML Pills)](https://mlpills.substack.com/p/extra-1-orchestrator-worker-pattern)
- [Anthropic: Orchestrator-Workers](https://www.anthropic.com/engineering/building-effective-agents)
- [Building Self-Healing AI: Orchestrator-Workers](https://online.stevens.edu/blog/building-self-healing-ai-orchestrator-reflexion-patterns/)

---

**Next:** [08 — Orchestrator-Executor ⭐ →](08-orchestrator-executor.md)
