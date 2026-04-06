# 05 — Other Frameworks (CrewAI, AutoGen, A2A)

## 📖 Overview

LangChain/LangGraph is the most popular, but not the only option. Here's how the major frameworks compare and when to use each.

---

## 1. CrewAI — Role-Based Multi-Agent

CrewAI makes multi-agent systems easy with a **role-playing** metaphor. You define agents with roles, goals, and tools — then assign them tasks.

```python
# pip install crewai crewai-tools

from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool

# --- Define Agents with Roles ---
researcher = Agent(
    role="Senior Research Analyst",
    goal="Find comprehensive information about {topic}",
    backstory="You are an expert researcher with 10 years of experience in technology analysis.",
    tools=[SerperDevTool()],
    verbose=True,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Write engaging, accurate articles based on research",
    backstory="You are a skilled technical writer who transforms research into compelling content.",
    verbose=True,
)

reviewer = Agent(
    role="Quality Assurance Editor",
    goal="Ensure content is accurate, complete, and well-structured",
    backstory="You are a meticulous editor who catches errors others miss.",
    verbose=True,
)

# --- Define Tasks ---
research_task = Task(
    description="Research the current state of {topic}. Find key trends, statistics, and expert opinions.",
    expected_output="A detailed research report with sources",
    agent=researcher,
)

writing_task = Task(
    description="Write a blog post based on the research. Make it engaging and informative.",
    expected_output="A polished 800-word blog post",
    agent=writer,
)

review_task = Task(
    description="Review the blog post for accuracy, clarity, and completeness.",
    expected_output="Final approved blog post or revision notes",
    agent=reviewer,
)

# --- Create Crew ---
crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,  # or Process.hierarchical
    verbose=True,
)

# --- Run ---
result = crew.kickoff(inputs={"topic": "AI agents in 2026"})
print(result)
```

### CrewAI Key Features

| Feature | Description |
|---------|-------------|
| Role-based agents | Natural metaphor: researcher, writer, reviewer |
| Sequential/Hierarchical | Two built-in process types |
| Memory | Built-in short/long-term memory |
| Delegation | Agents can delegate to each other |
| Tools | Built-in tool integration |

---

## 2. AutoGen — Microsoft's Multi-Agent Conversations

AutoGen models agents as **participants in a conversation**. Agents talk to each other to solve problems.

```python
# pip install autogen-agentchat autogen-ext

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

# --- Define Model ---
model = OpenAIChatCompletionClient(model="gpt-4o")

# --- Define Agents ---
planner = AssistantAgent(
    name="Planner",
    model_client=model,
    system_message="You are a project planner. Break tasks into steps and assign to team members.",
)

coder = AssistantAgent(
    name="Coder",
    model_client=model,
    system_message="You are a Python developer. Write clean, well-tested code.",
)

reviewer = AssistantAgent(
    name="Reviewer",
    model_client=model,
    system_message="You review code for bugs and improvements. Say 'APPROVE' when satisfied.",
)

# --- Create Team ---
termination = TextMentionTermination("APPROVE")

team = RoundRobinGroupChat(
    participants=[planner, coder, reviewer],
    termination_condition=termination,
    max_turns=10,
)

# --- Run ---
import asyncio

async def main():
    result = await team.run(task="Build a Python function that calculates Fibonacci numbers efficiently")
    print(result)

asyncio.run(main())
```

### AutoGen Key Features

| Feature | Description |
|---------|-------------|
| Conversation-based | Agents talk to solve problems |
| Code execution | Built-in sandboxed code executor |
| Group chat | Multiple agents in one conversation |
| Human proxy | Human can join as an agent |
| Termination | Flexible stopping conditions |

---

## 3. Google A2A — Agent-to-Agent Protocol

A2A is an **open protocol** (like MCP, but for agent-to-agent communication) that lets agents from different frameworks discover and interact with each other.

```
┌──────────────┐     A2A Protocol     ┌──────────────┐
│  LangGraph   │◀───────────────────▶│  CrewAI      │
│  Agent       │    Discover, Task,  │  Agent       │
│              │    Status, Result   │              │
└──────────────┘                     └──────────────┘
        │                                    │
        │           A2A Protocol             │
        │                                    │
        ▼                                    ▼
┌──────────────┐                     ┌──────────────┐
│  AutoGen     │                     │  Custom      │
│  Agent       │                     │  Agent       │
└──────────────┘                     └──────────────┘
```

### A2A Concepts

| Concept | Description |
|---------|-------------|
| **Agent Card** | JSON metadata describing an agent's capabilities |
| **Task** | A unit of work sent between agents |
| **Artifact** | Output produced by a task (text, file, data) |
| **Push Notifications** | Real-time updates between agents |

### A2A Agent Card Example

```json
{
    "name": "Research Agent",
    "description": "Searches the web and synthesizes research reports",
    "url": "https://my-agent.example.com/a2a",
    "capabilities": {
        "streaming": true,
        "pushNotifications": true
    },
    "skills": [
        {
            "id": "web-research",
            "name": "Web Research",
            "description": "Search the web and compile research on any topic"
        }
    ]
}
```

---

## Framework Comparison

| Feature | LangGraph | CrewAI | AutoGen |
|---------|-----------|--------|---------|
| **Core metaphor** | State machine | Role-playing team | Conversation |
| **Best for** | Custom agent architectures | Quick multi-agent setup | Coding agents |
| **Flexibility** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Ease of use** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Production ready** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **State management** | Built-in (checkpoints) | Basic | Moderate |
| **Human-in-the-loop** | Built-in | Limited | Built-in |
| **Code execution** | Via tools | Via tools | Built-in sandbox |
| **Streaming** | ✅ | Limited | ✅ |
| **LangSmith integration** | Native | Via callback | Via callback |

### When to Use Each

```
Use LangGraph when:
  ✅ You need fine-grained control over agent flow
  ✅ Complex state management is required
  ✅ Production deployment with persistence
  ✅ Human-in-the-loop at specific steps
  ✅ You're already using LangChain

Use CrewAI when:
  ✅ You want multi-agent up and running in minutes
  ✅ Role-based agents make sense (researcher, writer, etc.)
  ✅ You don't need complex state management
  ✅ Prototyping and experimentation

Use AutoGen when:
  ✅ Agents need to have back-and-forth conversations
  ✅ Code generation and execution is central
  ✅ You want human-in-the-loop as a "participant"
  ✅ Microsoft ecosystem integration
```

---

## 🧪 Exercises

1. **Same Task, Three Frameworks**: Build a "research and write" agent in LangGraph, CrewAI, and AutoGen. Compare code complexity and output quality.

2. **CrewAI Team**: Create a 3-agent crew for a task in your domain (data analysis, content creation, code review).

3. **Framework Selection**: For these scenarios, pick the best framework and justify:
   - Customer support chatbot with routing
   - Code generation with testing
   - Research report generation

---

## 🔑 Key Takeaways

- **LangGraph** = most flexible, best for production, steeper learning curve
- **CrewAI** = easiest multi-agent setup, role-based metaphor, great for prototyping
- **AutoGen** = conversation-based, great for coding tasks, Microsoft ecosystem
- **A2A Protocol** = emerging standard for agent-to-agent communication (like MCP for agents)
- **No single framework wins** — choose based on your specific needs
- Master **LangGraph** first (most transferable skills), then explore others

---

## 🔗 References

- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [CrewAI Docs](https://docs.crewai.com/)
- [AutoGen Docs](https://microsoft.github.io/autogen/)
- [Google A2A Protocol](https://github.com/google/A2A)

---

**Phase 4 Complete! Next:** [Phase 5: Capstone Projects →](../05-projects/project-1-research-agent.md)
