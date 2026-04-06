# 01 — ReAct Pattern (Reasoning + Acting)

## 📖 Concept

ReAct is the **cornerstone of modern agent design**. It combines **Reasoning** (thinking about what to do) with **Acting** (using tools) in an alternating loop. It mirrors how humans solve problems: think, act, observe, repeat.

### The Loop

```
┌──────────────────────────────────────────────┐
│                  ReAct Loop                    │
│                                                │
│   ┌──────────┐                                │
│   │ THOUGHT  │ "I need to find X..."          │
│   └────┬─────┘                                │
│        │                                       │
│        ▼                                       │
│   ┌──────────┐                                │
│   │  ACTION  │  search("X")                   │
│   └────┬─────┘                                │
│        │                                       │
│        ▼                                       │
│   ┌──────────┐                                │
│   │OBSERVATION│ "X was founded in 2020..."    │
│   └────┬─────┘                                │
│        │                                       │
│        ▼                                       │
│   Enough info?──No──▶ Back to THOUGHT          │
│        │                                       │
│       Yes                                      │
│        │                                       │
│        ▼                                       │
│   ┌──────────┐                                │
│   │  ANSWER  │  "X was founded in 2020."      │
│   └──────────┘                                │
└──────────────────────────────────────────────┘
```

### Why ReAct Works

| Without ReAct | With ReAct |
|---------------|------------|
| LLM guesses from training data | LLM searches for real data |
| No self-correction | Observes results and adjusts |
| One-shot answer | Iterative refinement |
| Can hallucinate | Grounded in tool results |

### Real-World Example Flow

```
User: "What's the market cap of NVIDIA and how does it compare to Apple?"

THOUGHT 1: I need current market cap data for both companies. Let me search.
ACTION 1:  search("NVIDIA market cap 2026")
OBSERVATION 1: "NVIDIA market cap is $3.2 trillion as of April 2026."

THOUGHT 2: Got NVIDIA. Now I need Apple's market cap.
ACTION 2:  search("Apple market cap 2026")
OBSERVATION 2: "Apple market cap is $3.8 trillion as of April 2026."

THOUGHT 3: Now I can compare. Let me calculate the difference.
ACTION 3:  calculate("3.8 - 3.2")
OBSERVATION 3: "0.6"

THOUGHT 4: I have all the information I need.
ANSWER: "NVIDIA's market cap is $3.2T and Apple's is $3.8T.
         Apple is larger by $0.6T (about 19% more)."
```

---

## 🐍 Code: Build a ReAct Agent from Scratch

### Method 1: Using LangGraph's Prebuilt Agent

```python
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Search the web for current information."""
    # Simulated — replace with real search
    data = {
        "nvidia market cap": "NVIDIA market cap is $3.2 trillion (April 2026)",
        "apple market cap": "Apple market cap is $3.8 trillion (April 2026)",
        "python creator": "Python was created by Guido van Rossum in 1991",
    }
    for key, val in data.items():
        if key in query.lower():
            return val
    return f"No results for: {query}"

@tool
def calculate(expression: str) -> str:
    """Calculate a math expression. Input: valid Python math like '3.8 - 3.2'"""
    try:
        return str(round(eval(expression), 4))
    except Exception as e:
        return f"Error: {e}"

# Create ReAct agent in ONE line
agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o"),
    tools=[search, calculate],
)

# Run it
result = agent.invoke({
    "messages": [("human", "Compare NVIDIA and Apple market caps. Which is bigger and by how much?")]
})

# Print the full trace
for msg in result["messages"]:
    if msg.type == "human":
        print(f"\n👤 USER: {msg.content}")
    elif msg.type == "ai" and msg.content:
        print(f"\n🤖 AGENT: {msg.content}")
    elif msg.type == "ai" and msg.tool_calls:
        for tc in msg.tool_calls:
            print(f"\n🔧 TOOL CALL: {tc['name']}({tc['args']})")
    elif msg.type == "tool":
        print(f"📋 RESULT: {msg.content}")
```

### Method 2: Build from Scratch (Understanding the Internals)

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool

# --- Tools ---
@tool
def search(query: str) -> str:
    """Search for information on the web."""
    return f"[Search result for '{query}': Some relevant information...]"

@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    return str(eval(expression))

TOOLS = [search, calculate]
TOOL_MAP = {t.name: t for t in TOOLS}

# --- State ---
class State(TypedDict):
    messages: Annotated[list, operator.add]

# --- LLM with tools ---
llm = ChatOpenAI(model="gpt-4o").bind_tools(TOOLS)

SYSTEM_PROMPT = """You are a research assistant.
Think step by step. Use tools to find information.
Never guess — always search for facts."""

# --- Node: Agent (Think + Decide) ---
def agent_node(state: State) -> dict:
    """LLM thinks and decides whether to use tools or answer."""
    system = SystemMessage(content=SYSTEM_PROMPT)
    messages = [system] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# --- Node: Tool Executor ---
def tool_node(state: State) -> dict:
    """Execute the tools the LLM requested."""
    last_message = state["messages"][-1]
    results = []
    for tool_call in last_message.tool_calls:
        tool_fn = TOOL_MAP[tool_call["name"]]
        result = tool_fn.invoke(tool_call["args"])
        results.append(ToolMessage(
            content=str(result),
            tool_call_id=tool_call["id"]
        ))
    return {"messages": results}

# --- Routing: Tools or End? ---
def should_continue(state: State) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END

# --- Build the Graph ---
graph = StateGraph(State)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {
    "tools": "tools",
    END: END
})
graph.add_edge("tools", "agent")  # THE LOOP: tools → back to agent

app = graph.compile()

# --- Run ---
result = app.invoke({
    "messages": [HumanMessage(content="What is 42 * 17?")]
})

for msg in result["messages"]:
    print(f"{msg.type}: {msg.content[:120] if msg.content else f'[tool_calls: {msg.tool_calls}]'}")
```

### Method 3: ReAct with Max Iterations (Safety)

```python
class SafeState(TypedDict):
    messages: Annotated[list, operator.add]
    iterations: int

MAX_ITERATIONS = 5

def agent_node(state: SafeState) -> dict:
    response = llm.invoke(state["messages"])
    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1
    }

def should_continue(state: SafeState) -> str:
    # Safety: stop after MAX_ITERATIONS
    if state.get("iterations", 0) >= MAX_ITERATIONS:
        return END

    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END
```

---

## When to Use ReAct

| Use ReAct When | Don't Use ReAct When |
|----------------|----------------------|
| Task requires external data | Answer is in LLM's training data |
| Multi-step reasoning needed | Single-step transformation |
| Tool use is required | No tools needed |
| Answer needs to be factual | Creative writing / brainstorming |
| You need audit trail | Speed is critical (each loop = latency) |

---

## 🧪 Exercises

1. **Wikipedia Agent**: Build a ReAct agent with a `wikipedia_search` tool and a `calculate` tool. Ask it: "How many years passed between the founding of Google and the founding of OpenAI?"

2. **Add Logging**: Modify the "from scratch" example to print each Thought/Action/Observation as the agent executes (use streaming or print in each node).

3. **Max Iterations**: Add a `max_iterations` check that stops the agent after 5 loops and returns "I couldn't find a complete answer."

---

## ❓ Self-Check Questions

1. What are the three phases of a ReAct loop?
2. How does ReAct reduce hallucination compared to standard LLM responses?
3. What role does the `should_continue` function play?
4. Why is a max iteration limit important?
5. What is the difference between `create_react_agent` and building from scratch?

---

## 🔑 Key Takeaways

- **ReAct = Thought + Action + Observation** in a loop until the answer is found
- It's the **most widely used** agent pattern in production (2026)
- Grounds LLM responses in **real data** from tools
- Always add a **max iteration limit** to prevent infinite loops
- `create_react_agent` for quick setup, manual `StateGraph` for full control
- Each loop iteration = one LLM call = latency + cost. Keep loops minimal.

---

## 🔗 References

- [ReAct Paper: Synergizing Reasoning and Acting in LLMs](https://arxiv.org/abs/2210.03629)
- [LangGraph: create_react_agent](https://langchain-ai.github.io/langgraph/reference/prebuilt/)
- [LangGraph Tutorials](https://langchain-ai.github.io/langgraph/tutorials/)

---

**Next:** [02 — Tool Use & MCP →](02-tool-use-and-mcp.md)
