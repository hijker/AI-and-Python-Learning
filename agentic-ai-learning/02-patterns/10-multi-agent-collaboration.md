# 10 — Multi-Agent Collaboration

## 📖 Concept

Multi-Agent Collaboration uses **multiple specialized agents** working together to solve complex problems. Each agent has a clear role, expertise, and tools. They communicate, debate, delegate, and coordinate.

### Topologies

```
1. HIERARCHICAL                    2. FLAT / PEER-TO-PEER
   ┌──────────┐                    ┌────┐   ┌────┐
   │Supervisor│                    │ A  │◀─▶│ B  │
   └─┬──┬──┬─┘                    └─┬──┘   └──┬─┘
     │  │  │                         │         │
     ▼  ▼  ▼                         ▼         ▼
   ┌──┐┌──┐┌──┐                   ┌────┐   ┌────┐
   │A ││B ││C │                    │ C  │◀─▶│ D  │
   └──┘└──┘└──┘                    └────┘   └────┘

3. DEBATE / ADVERSARIAL           4. SEQUENTIAL HANDOFF
   ┌────────┐  ┌────────┐         ┌──┐   ┌──┐   ┌──┐
   │Agent A │◀▶│Agent B │         │A │──▶│B │──▶│C │
   │(For)   │  │(Against)│         └──┘   └──┘   └──┘
   └───┬────┘  └───┬────┘
       └────┬──────┘
            ▼
       ┌─────────┐
       │  Judge   │
       └─────────┘
```

---

## 🐍 Code: Supervisor Pattern (Hierarchical)

```python
from typing import TypedDict, Annotated, Literal
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# --- State ---
class TeamState(TypedDict):
    messages: Annotated[list, operator.add]
    next_agent: str

# --- Supervisor ---
class SupervisorDecision(BaseModel):
    next: Literal["researcher", "writer", "reviewer", "FINISH"] = Field(
        description="Which agent should act next, or FINISH if task is complete"
    )
    reason: str = Field(description="Why this agent should go next")

supervisor_llm = ChatOpenAI(model="gpt-4o").with_structured_output(SupervisorDecision)

def supervisor(state: TeamState) -> dict:
    decision = supervisor_llm.invoke([
        ("system", """You are a team supervisor managing: researcher, writer, reviewer.

Researcher: Gathers information and data
Writer: Creates content based on research
Reviewer: Checks quality and accuracy

Decide who should act next based on the conversation. Choose FINISH when done.
Typical flow: researcher → writer → reviewer → FINISH"""),
        *state["messages"]
    ])
    return {"next_agent": decision.next}

# --- Specialist Agents ---
def researcher(state: TeamState) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini")
    response = llm.invoke([
        SystemMessage(content="You are a research specialist. Gather key facts, data, and insights on the topic. Be thorough and cite sources."),
        *state["messages"]
    ])
    return {"messages": [response]}

def writer(state: TeamState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        SystemMessage(content="You are a skilled writer. Use the research provided to create compelling, well-structured content. Build on what the researcher found."),
        *state["messages"]
    ])
    return {"messages": [response]}

def reviewer(state: TeamState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        SystemMessage(content="You are a quality reviewer. Check for accuracy, completeness, and clarity. If improvements needed, specify exactly what to fix. If quality is good, say APPROVED."),
        *state["messages"]
    ])
    return {"messages": [response]}

# --- Routing ---
def route_to_agent(state: TeamState) -> str:
    return state["next_agent"]

# --- Build Graph ---
graph = StateGraph(TeamState)

graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_to_agent, {
    "researcher": "researcher",
    "writer": "writer",
    "reviewer": "reviewer",
    "FINISH": END
})

# After each agent, go back to supervisor for next decision
graph.add_edge("researcher", "supervisor")
graph.add_edge("writer", "supervisor")
graph.add_edge("reviewer", "supervisor")

app = graph.compile()

# --- Run ---
result = app.invoke({
    "messages": [HumanMessage(content="Create a comprehensive analysis of remote work trends in 2026")],
    "next_agent": ""
})
```

### Debate Pattern (Adversarial)

```python
class DebateState(TypedDict):
    messages: Annotated[list, operator.add]
    topic: str
    round: int
    verdict: str

def advocate_for(state: DebateState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        SystemMessage(content=f"""You are debating FOR the proposition: '{state['topic']}'
Present strong arguments supported by evidence. Address counter-arguments."""),
        *state["messages"]
    ])
    return {"messages": [response], "round": state.get("round", 0) + 1}

def advocate_against(state: DebateState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        SystemMessage(content=f"""You are debating AGAINST the proposition: '{state['topic']}'
Present strong counter-arguments. Challenge the opposing side's evidence."""),
        *state["messages"]
    ])
    return {"messages": [response]}

def judge(state: DebateState) -> dict:
    llm = ChatOpenAI(model="gpt-4o")
    response = llm.invoke([
        SystemMessage(content="""You are an impartial judge. Evaluate both sides of the debate.
Consider the strength of arguments, evidence quality, and logical consistency.
Declare a winner and explain your reasoning. Provide a balanced final verdict."""),
        *state["messages"]
    ])
    return {"verdict": response.content}

def should_continue_debate(state: DebateState) -> str:
    if state.get("round", 0) >= 2:  # 2 rounds of debate
        return "judge"
    return "against"

# Build debate graph
debate = StateGraph(DebateState)
debate.add_node("for", advocate_for)
debate.add_node("against", advocate_against)
debate.add_node("judge", judge)

debate.add_edge(START, "for")
debate.add_conditional_edges("for", should_continue_debate, {
    "against": "against",
    "judge": "judge"
})
debate.add_edge("against", "for")  # Debate loop
debate.add_edge("judge", END)

debate_app = debate.compile()
```

---

## Agent Communication Patterns

| Pattern | How | When |
|---------|-----|------|
| **Shared State** | All agents read/write same state | Simple, few agents |
| **Message Passing** | Agents send messages to each other | Complex interactions |
| **Blackboard** | Central data store, agents add/read | Knowledge building |
| **Supervisor** | Central agent coordinates all others | Clear hierarchy |

---

## 🧪 Exercises

1. **Coding Team**: Build a 3-agent team: Architect (designs), Developer (codes), Tester (tests). Supervisor coordinates.

2. **Debate Agent**: Implement the debate pattern for "Should companies adopt AI agents for customer support?" Have 3 rounds and a judge.

3. **Peer Review**: 3 agents each review the same code independently, then a synthesizer combines their feedback into one report.

---

## 🔑 Key Takeaways

- **Specialized agents** outperform one general-purpose agent on complex tasks
- **Supervisor pattern** = central coordinator routes to specialists
- **Debate pattern** = adversarial reasoning for better-quality conclusions
- Agents communicate via **shared state** (LangGraph) or **messages**
- Start with **2-3 agents** — more agents = more complexity and cost
- Each agent should have a **clear role, tools, and system prompt**

---

## 🔗 References

- [LangGraph: Multi-Agent Systems](https://langchain-ai.github.io/langgraph/concepts/multi_agent/)
- [AutoGen: Multi-Agent Conversations](https://microsoft.github.io/autogen/)
- [CrewAI: Role-Based Agents](https://docs.crewai.com/)

---

**Next:** [11 — Advanced Patterns →](11-advanced-patterns.md)
