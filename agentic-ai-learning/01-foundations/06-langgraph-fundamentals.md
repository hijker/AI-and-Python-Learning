# 06 — LangGraph Fundamentals

## 📖 Concept

LangGraph is the **agent framework** built on top of LangChain. While LangChain handles chains (straight pipelines), LangGraph handles **cycles, state, and decision-making** — the three things agents need.

### Why LangGraph Exists

```
LangChain (LCEL):                    LangGraph:
A ──▶ B ──▶ C ──▶ D                 A ──▶ B ──▶ C
                                          ▲      │
Chains. One direction.                    └──────┘
No loops. No decisions.              Loops! Decisions! State!
                                     The agent decides when to stop.
```

**LangChain** = good for pipelines (RAG, translation, etc.)
**LangGraph** = required for agents (reasoning loops, tool use, multi-step tasks)

### Core Concepts

```
┌──────────────────────────────────────────────────┐
│                   StateGraph                      │
│                                                    │
│  ┌─────────┐         ┌─────────┐                  │
│  │  Node A  │────────▶│  Node B  │                  │
│  │ (agent)  │         │ (tools)  │                  │
│  └─────────┘         └────┬────┘                  │
│       ▲                    │                       │
│       │    Conditional     │                       │
│       └────Edge───────────┘                       │
│                                                    │
│  State: { messages: [...], data: {...} }          │
│  (Shared state flows through every node)          │
└──────────────────────────────────────────────────┘
```

| Concept | What It Is |
|---------|------------|
| **StateGraph** | The graph definition — your agent's "blueprint" |
| **State** | A TypedDict/Pydantic model shared across all nodes |
| **Node** | A function that takes state, does work, returns state updates |
| **Edge** | Connects nodes (A → B) |
| **Conditional Edge** | Routes to different nodes based on state (if/else) |
| **START / END** | Special nodes — entry and exit points |
| **Checkpointing** | Saves state at each step (enables persistence, time travel) |

---

## 🐍 Building Blocks

### 1. Define State

```python
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    # `Annotated[list, operator.add]` means: append new items, don't replace
    messages: Annotated[list, operator.add]

    # Regular fields get replaced on each update
    current_step: str
    final_answer: str
```

**The `Annotated[list, operator.add]` trick:**
```python
# Without annotation: new value REPLACES old value
state["data"] = "new"  # old value gone

# With operator.add: new value is APPENDED to old value
state["messages"] = [new_msg]  # appended to existing messages
```

### 2. Define Nodes

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

llm = ChatOpenAI(model="gpt-4o-mini")

def agent_node(state: AgentState) -> dict:
    """The 'thinking' node — LLM decides what to do."""
    system = SystemMessage(content="You are a helpful assistant with tools.")
    response = llm.invoke([system] + state["messages"])
    return {"messages": [response]}  # Appended to state["messages"]

def tool_node(state: AgentState) -> dict:
    """The 'acting' node — executes tool calls."""
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        # Execute the tool and collect results
        result = execute_tool(tool_call)
        results.append(result)
    return {"messages": results}
```

### 3. Define Edges (Including Conditional)

```python
from langgraph.graph import StateGraph, START, END

def should_continue(state: AgentState) -> str:
    """Decide: should we use tools or finish?"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"    # LLM wants to use tools → go to tool_node
    return END            # LLM is done → finish

# Build the graph
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# Add edges
graph.add_edge(START, "agent")                    # Start → agent
graph.add_conditional_edges("agent", should_continue, {
    "tools": "tools",   # If tools needed → tool_node
    END: END             # If done → end
})
graph.add_edge("tools", "agent")                  # After tools → back to agent (THE LOOP!)

# Compile
app = graph.compile()
```

### The Graph Visualized

```
        ┌─────────┐
        │  START   │
        └────┬────┘
             │
             ▼
        ┌─────────┐
   ┌───▶│  agent   │───┐
   │    └─────────┘   │
   │         │         │
   │    tool_calls?    no tool_calls?
   │         │         │
   │         ▼         ▼
   │    ┌─────────┐  ┌─────┐
   │    │  tools   │  │ END │
   │    └────┬────┘  └─────┘
   │         │
   └─────────┘
    (loop back!)
```

---

## Complete Working Example

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

# --- 1. DEFINE TOOLS ---
@tool
def search(query: str) -> str:
    """Search the web for information."""
    # Simulated search
    data = {
        "python": "Python is a programming language created by Guido van Rossum in 1991.",
        "langchain": "LangChain is a framework for building LLM applications.",
    }
    for key, value in data.items():
        if key in query.lower():
            return value
    return f"No results found for: {query}"

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression. Input should be a valid Python expression."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

# --- 2. DEFINE STATE ---
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]

# --- 3. DEFINE MODEL ---
llm = ChatOpenAI(model="gpt-4o-mini").bind_tools([search, calculate])

# --- 4. DEFINE NODES ---
def agent(state: AgentState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):
    last = state["messages"][-1]
    if last.tool_calls:
        return "tools"
    return END

# --- 5. BUILD GRAPH ---
graph = StateGraph(AgentState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([search, calculate]))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

app = graph.compile()

# --- 6. RUN IT ---
result = app.invoke({
    "messages": [HumanMessage(content="Search for Python and tell me what year it was created. Then calculate 2026 minus that year.")]
})

# Print all messages
for msg in result["messages"]:
    print(f"{msg.type}: {msg.content[:100] if msg.content else '[tool_call]'}")
```

---

## Checkpointing (Persistence)

Checkpointing saves the state after each node. This enables:
- **Persistence**: Resume conversations across sessions
- **Time travel**: Go back to any previous state
- **Human-in-the-loop**: Pause, get human approval, resume

```python
from langgraph.checkpoint.memory import MemorySaver

# In-memory checkpointer (for development)
memory = MemorySaver()

# Compile with checkpointer
app = graph.compile(checkpointer=memory)

# Each conversation needs a unique thread_id
config = {"configurable": {"thread_id": "conversation-1"}}

# First message
result = app.invoke(
    {"messages": [HumanMessage(content="My name is Alice")]},
    config=config
)

# Second message — remembers the first!
result = app.invoke(
    {"messages": [HumanMessage(content="What's my name?")]},
    config=config
)
# LLM responds: "Your name is Alice"
```

### Persistent Checkpointing (SQLite)

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Persists across restarts!
with SqliteSaver.from_conn_string("checkpoints.db") as memory:
    app = graph.compile(checkpointer=memory)
    # Now conversations survive server restarts
```

---

## Human-in-the-Loop

Pause execution, wait for human approval, then continue:

```python
# Compile with an interrupt point
app = graph.compile(
    checkpointer=memory,
    interrupt_before=["tools"]  # Pause BEFORE executing tools
)

config = {"configurable": {"thread_id": "thread-1"}}

# Run until the interrupt
result = app.invoke(
    {"messages": [HumanMessage(content="Delete all files in /tmp")]},
    config=config
)

# At this point, execution is PAUSED before the "tools" node
# You can inspect what tool the LLM wants to call:
print(result["messages"][-1].tool_calls)  # Shows the pending tool call

# Human reviews and approves → resume
result = app.invoke(None, config=config)  # Pass None to continue from checkpoint
```

---

## Prebuilt Agents (Quick Start)

LangGraph provides prebuilt agent functions for common patterns:

```python
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Sunny, 72°F in {city}"

# One-liner ReAct agent!
agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o-mini"),
    tools=[get_weather],
)

result = agent.invoke({
    "messages": [("human", "What's the weather in Tokyo?")]
})
print(result["messages"][-1].content)
```

---

## Streaming

```python
# Stream events (see every step as it happens)
for event in app.stream(
    {"messages": [HumanMessage(content="Search for LangChain")]},
    stream_mode="updates"  # Only state updates
):
    for node_name, state_update in event.items():
        print(f"\n--- {node_name} ---")
        for msg in state_update.get("messages", []):
            print(f"  {msg.type}: {msg.content[:80] if msg.content else '[tool call]'}")

# Stream tokens (for real-time UI)
for event in app.stream(
    {"messages": [HumanMessage(content="Explain quantum computing")]},
    stream_mode="messages"  # Token-level streaming
):
    # event is (message_chunk, metadata)
    print(event[0].content, end="", flush=True)
```

---

## Graph Visualization

```python
# Print the graph structure as Mermaid diagram
print(app.get_graph().draw_mermaid())

# Save as PNG (requires graphviz)
from IPython.display import Image
img = app.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(img)
```

---

## 🧪 Exercises

1. **Basic Agent**: Build a LangGraph agent with two tools: `wikipedia_search` and `calculator`. Ask it: "How old was Einstein when he published the theory of relativity?" (needs both tools).

2. **Add Checkpointing**: Add `MemorySaver` to your agent. Have a multi-turn conversation where you reference earlier messages.

3. **Human-in-the-Loop**: Add `interrupt_before=["tools"]` to your agent. Print the pending tool call, then resume execution.

4. **Custom State**: Add a `step_count: int` field to your state. Increment it in each node. Add a condition: if `step_count > 5`, force the agent to stop (prevent infinite loops).

---

## ❓ Self-Check Questions

1. What's the difference between `add_edge` and `add_conditional_edges`?
2. Why does state use `Annotated[list, operator.add]` for messages?
3. What happens when you compile with `interrupt_before=["tools"]`?
4. What's the purpose of `thread_id` in the config?
5. How is `ToolNode` different from writing your own tool execution node?

---

## 🔑 Key Takeaways

- **LangGraph** = LangChain + cycles + state + persistence
- **StateGraph** defines the blueprint: nodes, edges, conditional routing
- **State** is a `TypedDict` shared across all nodes — use `Annotated[list, operator.add]` for append-only fields
- **Conditional edges** let the LLM control the flow (tools → loop, no tools → end)
- **Checkpointing** enables persistence, time travel, and human-in-the-loop
- **`create_react_agent`** is the quickest way to build a basic agent
- **Streaming** works at both the state-update and token level

---

## 🔗 References

- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [LangGraph Quickstart](https://langchain-ai.github.io/langgraph/tutorials/introduction/)
- [LangGraph Concepts](https://langchain-ai.github.io/langgraph/concepts/)
- [LangGraph Checkpointing](https://langchain-ai.github.io/langgraph/concepts/persistence/)

---

**Phase 1 Complete! Next:** [Phase 2: Agentic Patterns →](../02-patterns/01-react-pattern.md)
