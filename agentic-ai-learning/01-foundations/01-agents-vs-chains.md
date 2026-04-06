# 01 — Agents vs Chains vs Workflows

## 📖 Concept

Before building agentic systems, you need to understand three fundamentally different architectures:

### The Mental Model

> *"LLMs are CPUs. Agents are processes. Frameworks are operating systems."*

### 1. Chains (Sequential Pipelines)

A **chain** is a fixed sequence of steps. The output of step 1 becomes the input to step 2, and so on. There's no decision-making — it always follows the same path.

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Input    │───▶│  Step 1   │───▶│  Step 2   │───▶│  Output   │
│  (Query)  │    │ (Retrieve)│    │ (Generate)│    │ (Answer)  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
```

**Characteristics:**
- Deterministic — same input → same path every time
- No branching or loops
- Fast and predictable
- DAG (Directed Acyclic Graph) — no cycles

**Example:** Simple RAG = Retrieve documents → Stuff into prompt → Generate answer

### 2. Workflows (Conditional Pipelines)

A **workflow** adds decision points. Based on conditions, different paths are taken. Still largely predetermined, but with branching logic.

```
                    ┌──────────────┐
                ┌──▶│  Path A      │──┐
┌──────────┐   │   │  (Simple Q)  │  │   ┌──────────┐
│  Input    │───┤   └──────────────┘  ├──▶│  Output   │
│  (Query)  │   │   ┌──────────────┐  │   │  (Answer) │
└──────────┘   └──▶│  Path B      │──┘   └──────────┘
                    │  (Complex Q) │
                    └──────────────┘
```

**Characteristics:**
- Conditional branching (if/else logic)
- Still follows pre-defined routes
- More flexible than chains, but paths are known at design time

### 3. Agents (Autonomous Decision Makers)

An **agent** is an LLM that decides its own path at runtime. It chooses which tools to call, in what order, and when to stop. The path is NOT predetermined.

```
┌──────────┐    ┌─────────────────────────────────────┐
│  Input    │───▶│           AGENT (LLM)                │
│  (Task)   │    │                                       │
└──────────┘    │   Think ──▶ Act ──▶ Observe ──┐      │
                │     ▲                          │      │
                │     └──────────────────────────┘      │
                │          (Loop until done)             │
                │                                       │
                │   Tools: [search, calculate, code]    │
                └───────────────┬───────────────────────┘
                                │
                          ┌──────────┐
                          │  Output   │
                          │  (Answer) │
                          └──────────┘
```

**Characteristics:**
- Non-deterministic — different runs may take different paths
- Self-directed — LLM decides what to do next
- Can use tools dynamically
- Contains loops (cyclic graph)
- More powerful but less predictable

### Comparison Table

| Feature          | Chain           | Workflow        | Agent             |
|-----------------|-----------------|-----------------|-------------------|
| Path            | Fixed           | Branching       | Dynamic           |
| Decision maker  | Developer       | Developer       | LLM               |
| Deterministic   | Yes             | Mostly          | No                |
| Loops           | No (DAG)        | Rarely          | Yes (Cyclic)      |
| Tool use        | Hardcoded       | Conditional     | Dynamic           |
| Predictability  | High            | Medium          | Low               |
| Complexity      | Low             | Medium          | High              |
| Debug ease      | Easy            | Medium          | Hard              |
| Use when...     | Path is known   | Branches known  | Path is unknown   |

### Stateful vs Stateless

| Aspect      | Stateless                           | Stateful                              |
|-------------|-------------------------------------|---------------------------------------|
| Memory      | None — each call is independent     | Maintains history across calls        |
| Use case    | Simple Q&A, classification          | Conversations, multi-step tasks       |
| LangChain   | Single `invoke()` call              | With `ConversationBufferMemory`       |
| LangGraph   | Not typical                         | `StateGraph` with checkpointing       |

### DAGs vs Cyclic Graphs

This is the KEY architectural difference between LangChain (LCEL) and LangGraph:

```
DAG (LangChain/LCEL):              Cyclic Graph (LangGraph):

A ──▶ B ──▶ C ──▶ D                A ──▶ B ──▶ C
                                         ▲      │
No going back.                           └──────┘
One direction only.                  Can loop back!
                                    Agent decides when to stop.
```

- **LangChain LCEL** = DAGs = Chains and Workflows
- **LangGraph** = Cyclic Graphs = Agents (with loops, decisions, state)

---

## 🐍 Code Example: Chain vs Agent

### A Simple Chain (LangChain)

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# A chain: Prompt → LLM → Parse (always the same path)
chain = (
    ChatPromptTemplate.from_template("Explain {topic} in 2 sentences.")
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)

result = chain.invoke({"topic": "quantum computing"})
print(result)
```

### A Simple Agent (LangGraph)

```python
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from typing import TypedDict, Annotated
import operator

# Define state
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

# Define a tool
@tool
def search(query: str) -> str:
    """Search the web for information."""
    return f"Search results for: {query}"

# Create LLM with tools
llm = ChatOpenAI(model="gpt-4o-mini").bind_tools([search])

# Agent node — LLM decides what to do
def agent(state: AgentState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# Should we continue or stop?
def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"  # LLM wants to use a tool → loop back
    return END          # LLM is done → stop

# Build the graph (cyclic!)
graph = StateGraph(AgentState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([search]))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")  # After tool → back to agent (THE LOOP!)

app = graph.compile()

# Run it
result = app.invoke({"messages": [("human", "What is the capital of France?")]})
print(result["messages"][-1].content)
```

Notice the difference:
- **Chain**: `Prompt → LLM → Parser` (straight line, always 3 steps)
- **Agent**: `Agent → Tool → Agent → Tool → ... → Agent → END` (loop, LLM decides how many steps)

---

## 🧪 Exercises

1. **Convert a chain to an agent**: Take the simple chain above and add a tool (e.g., a calculator). Make the LLM decide when to use it.

2. **Draw the graph**: For a customer support system that (a) classifies the query, (b) routes to billing OR technical support, (c) generates a response — is this a chain, workflow, or agent? Draw the graph.

3. **Identify the pattern**: You have a system that takes a research question, searches 3 databases in parallel, and combines results. Chain, workflow, or agent? Why?

---

## ❓ Self-Check Questions

1. What is the key difference between a workflow and an agent?
2. Why is LangGraph needed if LangChain already exists?
3. When would you choose a chain over an agent?
4. What makes a graph "cyclic"?
5. Is a RAG pipeline typically a chain, workflow, or agent?

---

## 🔑 Key Takeaways

- **Chains** = fixed path, deterministic, simple
- **Workflows** = branching paths, conditional, developer-controlled
- **Agents** = dynamic path, LLM-controlled, non-deterministic
- **LangChain LCEL** = DAGs (no loops) — great for chains & workflows
- **LangGraph** = Cyclic graphs (with loops) — required for agents
- **Start with chains. Add agent behavior only when the task demands it.**

---

## 🔗 References

- [LangGraph: Why LangGraph?](https://langchain-ai.github.io/langgraph/concepts/why-langgraph/)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Google Cloud: Choose a Design Pattern for Agentic AI](https://cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

---

**Next:** [02 — Prompt Engineering for Agents →](02-prompt-engineering-for-agents.md)
