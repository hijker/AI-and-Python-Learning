# Project 1 — Research Agent

## 🎯 Goal

Build a fully functional **Research Agent** that takes a topic, autonomously researches it from multiple sources, and produces a structured report — combining **Orchestrator-Worker + Tool Use + Reflection** patterns.

---

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                     Research Agent                           │
│                                                              │
│  ┌──────────────────────────────┐                           │
│  │     ORCHESTRATOR              │                           │
│  │  "Plan what to research"      │                           │
│  │  Creates research sections    │                           │
│  └───────────┬──────────────────┘                           │
│              │ Send()                                        │
│     ┌────────┼────────┬─────────┐                           │
│     ▼        ▼        ▼         ▼                           │
│  ┌──────┐┌──────┐┌──────┐ ┌──────┐                        │
│  │Worker││Worker││Worker│ │Worker│ (Dynamic count)          │
│  │Intro ││Market││Tech  │ │Future│                          │
│  │🔧srch││🔧srch││🔧srch│ │🔧srch│                          │
│  └──┬───┘└──┬───┘└──┬───┘ └──┬───┘                        │
│     └───────┴───────┴────────┘                              │
│              │                                               │
│     ┌────────▼────────┐                                     │
│     │   SYNTHESIZER    │                                     │
│     │  Combine all     │                                     │
│     │  sections        │                                     │
│     └────────┬────────┘                                     │
│              │                                               │
│     ┌────────▼────────┐                                     │
│     │   REFLECTOR      │                                     │
│     │  Critique report │──── Not good enough ──▶ Back to    │
│     │  Score quality   │                         Synthesizer │
│     └────────┬────────┘                                     │
│              │ Approved                                      │
│              ▼                                               │
│     ┌────────────────┐                                      │
│     │  FINAL REPORT   │                                      │
│     └────────────────┘                                      │
└────────────────────────────────────────────────────────────┘

Patterns Used:
  ⭐ Orchestrator-Worker (dynamic section planning + parallel workers)
  ⭐ Tool Use (search tool in each worker)
  ⭐ Reflection (quality check + revision loop)
```

---

## Starter Code

```python
"""
Research Agent — Capstone Project 1
====================================
Patterns: Orchestrator-Worker + Tool Use + Reflection

Run: python research_agent.py
Requires: pip install langgraph langchain langchain-openai tavily-python
"""

from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# ============================================================
# 1. TOOLS
# ============================================================

@tool
def web_search(query: str) -> str:
    """Search the web for current information on any topic.

    Args:
        query: A clear, specific search query
    """
    # TODO: Replace with real search (Tavily, Serper, etc.)
    # For now, simulated
    return f"[Search results for '{query}']: Key findings include..."

    # Real implementation with Tavily:
    # from tavily import TavilyClient
    # client = TavilyClient(api_key="tvly-...")
    # results = client.search(query, max_results=5)
    # return "\n".join(r["content"] for r in results["results"])

# ============================================================
# 2. SCHEMAS
# ============================================================

class ResearchSection(BaseModel):
    """A section of the research report."""
    title: str = Field(description="Section title")
    research_queries: list[str] = Field(description="2-3 search queries for this section")

class ResearchPlan(BaseModel):
    """Plan for the research report."""
    sections: list[ResearchSection] = Field(description="3-6 sections for the report")

class QualityScore(BaseModel):
    """Quality assessment of the report."""
    accuracy: int = Field(ge=1, le=10)
    completeness: int = Field(ge=1, le=10)
    clarity: int = Field(ge=1, le=10)
    overall: int = Field(ge=1, le=10)
    issues: list[str] = Field(default=[])
    approved: bool = Field(description="True if overall >= 8")

# ============================================================
# 3. STATE
# ============================================================

class ResearchState(TypedDict):
    topic: str
    plan: list[dict]
    section_drafts: Annotated[list[str], operator.add]
    report: str
    quality_score: dict
    revision_count: int

class WorkerState(TypedDict):
    section_title: str
    queries: list[str]
    topic: str

# ============================================================
# 4. LLMs
# ============================================================

planner_llm = ChatOpenAI(model="gpt-4o").with_structured_output(ResearchPlan)
worker_llm = ChatOpenAI(model="gpt-4o-mini")  # Cheaper for parallel workers
synthesizer_llm = ChatOpenAI(model="gpt-4o")
reflector_llm = ChatOpenAI(model="gpt-4o").with_structured_output(QualityScore)

# ============================================================
# 5. NODES
# ============================================================

def orchestrator(state: ResearchState) -> dict:
    """Plan what sections the report needs."""
    plan = planner_llm.invoke([
        ("system", """You are a research planner. Given a topic, decide what
        sections the report should have. Each section needs 2-3 specific
        search queries. Create 3-6 sections."""),
        ("human", f"Plan a research report on: {state['topic']}")
    ])
    return {"plan": [s.model_dump() for s in plan.sections]}


def dispatch_workers(state: ResearchState):
    """Dynamically create workers for each section."""
    return [
        Send("worker", {
            "section_title": section["title"],
            "queries": section["research_queries"],
            "topic": state["topic"]
        })
        for section in state["plan"]
    ]


def worker(state: WorkerState) -> dict:
    """Research and write one section."""
    # Step 1: Search for each query
    search_results = []
    for query in state["queries"]:
        result = web_search.invoke({"query": query})
        search_results.append(f"Query: {query}\nResults: {result}")

    all_research = "\n\n".join(search_results)

    # Step 2: Write the section based on research
    response = worker_llm.invoke([
        ("system", f"""You are writing a section of a research report on: {state['topic']}
        Use the search results to write an informative, well-structured section.
        Include specific data points and cite findings."""),
        ("human", f"Section: {state['section_title']}\n\nResearch:\n{all_research}")
    ])

    return {"section_drafts": [f"## {state['section_title']}\n\n{response.content}"]}


def synthesizer(state: ResearchState) -> dict:
    """Combine all sections into a cohesive report."""
    all_sections = "\n\n---\n\n".join(state["section_drafts"])

    if state.get("revision_count", 0) > 0:
        # Include feedback for revision
        issues = state.get("quality_score", {}).get("issues", [])
        feedback = f"\n\nPREVIOUS REVIEW FEEDBACK:\n" + "\n".join(f"- {i}" for i in issues)
    else:
        feedback = ""

    response = synthesizer_llm.invoke([
        ("system", """Combine these research sections into a polished, cohesive report.
Add an executive summary at the top. Ensure smooth transitions.
Fix any inconsistencies between sections."""),
        ("human", f"Topic: {state['topic']}\n\nSections:\n{all_sections}{feedback}")
    ])

    return {"report": response.content}


def reflector(state: ResearchState) -> dict:
    """Critique the report quality."""
    score = reflector_llm.invoke([
        ("system", """Score this research report on accuracy, completeness,
        clarity (1-10 each). List specific issues. Approve if overall >= 8."""),
        ("human", f"Topic: {state['topic']}\n\nReport:\n{state['report']}")
    ])

    return {
        "quality_score": score.model_dump(),
        "revision_count": state.get("revision_count", 0) + 1
    }


def should_revise(state: ResearchState) -> str:
    """Check if report needs revision."""
    score = state.get("quality_score", {})
    if score.get("approved", False):
        return END
    if state.get("revision_count", 0) >= 2:  # Max 2 revisions
        return END
    return "synthesizer"

# ============================================================
# 6. BUILD GRAPH
# ============================================================

graph = StateGraph(ResearchState)

graph.add_node("orchestrator", orchestrator)
graph.add_node("worker", worker)
graph.add_node("synthesizer", synthesizer)
graph.add_node("reflector", reflector)

graph.add_edge(START, "orchestrator")
graph.add_conditional_edges("orchestrator", dispatch_workers)
graph.add_edge("worker", "synthesizer")
graph.add_edge("synthesizer", "reflector")
graph.add_conditional_edges("reflector", should_revise, {
    "synthesizer": "synthesizer",
    END: END
})

research_agent = graph.compile()

# ============================================================
# 7. RUN
# ============================================================

if __name__ == "__main__":
    result = research_agent.invoke({
        "topic": "The state of AI agents in 2026: technology, adoption, and future predictions",
        "plan": [],
        "section_drafts": [],
        "report": "",
        "quality_score": {},
        "revision_count": 0,
    })

    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(result["report"])
    print(f"\nQuality Score: {result['quality_score'].get('overall', 'N/A')}/10")
    print(f"Revisions: {result['revision_count']}")
```

---

## Extension Ideas

| Extension | Pattern Added | Difficulty |
|-----------|---------------|------------|
| Add real search (Tavily API) | Tool Use | Easy |
| Add citation tracking | Tool Use | Medium |
| Add parallel worker execution | Parallelization | Medium |
| Add human approval before final report | Human-in-the-Loop | Medium |
| Compare multiple models for worker quality | Evals | Hard |
| Add long-term memory of past research | Memory | Hard |

---

## Checklist

- [ ] Orchestrator creates 3-6 sections dynamically
- [ ] Workers search and write each section independently
- [ ] Synthesizer combines sections into cohesive report
- [ ] Reflector scores quality and triggers revision if needed
- [ ] Max revision cap prevents infinite loops
- [ ] Replace simulated search with real API
- [ ] Add error handling for failed searches
- [ ] Add cost tracking

---

**Next:** [Project 2 — Code Review Agent →](project-2-code-review-agent.md)
