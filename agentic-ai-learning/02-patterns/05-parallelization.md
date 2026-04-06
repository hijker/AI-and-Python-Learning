# 05 — Parallelization (Fan-Out / Fan-In)

## 📖 Concept

Parallelization runs multiple tasks **simultaneously** instead of sequentially. Fan-out to many workers, fan-in to collect results. This dramatically reduces latency when tasks are independent.

### The Architecture

```
                    Fan-Out                          Fan-In
                 ┌──────────┐                    ┌──────────┐
            ┌───▶│ Worker A  │───┐              │          │
            │    │ Sentiment │   │              │          │
┌────────┐  │    └──────────┘   │  ┌────────┐  │  ┌────────┐
│ Input   │──┤   ┌──────────┐   ├─▶│Combine │─▶│  │ Output │
│         │  │   │ Worker B  │   │  │Results │  │  │        │
└────────┘  ├───▶│ Keywords  │───┤  └────────┘  │  └────────┘
            │    └──────────┘   │              │          │
            │    ┌──────────┐   │              │          │
            └───▶│ Worker C  │───┘              │          │
                 │ Category  │                  └──────────┘
                 └──────────┘

Sequential: A → B → C = 3 seconds (1s each)
Parallel:   A + B + C = 1 second (all at once)
```

### Key Difference from Orchestrator-Worker

| Feature | Parallelization | Orchestrator-Worker |
|---------|-----------------|---------------------|
| Tasks known | At design time (hardcoded) | At runtime (dynamic) |
| Who decides tasks | Developer | LLM orchestrator |
| Flow | Fixed fan-out/fan-in | Dynamic routing |
| Complexity | Simple | Complex |

---

## 🐍 Code Examples

### Method 1: LangGraph Parallel Nodes

```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

# --- State ---
class ParallelState(TypedDict):
    text: str
    sentiment: str
    keywords: str
    category: str
    summary: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- Parallel Workers ---
def analyze_sentiment(state: ParallelState) -> dict:
    response = llm.invoke([
        SystemMessage(content="Analyze the sentiment of this text. Respond with: POSITIVE, NEGATIVE, or NEUTRAL and a brief explanation."),
        ("human", state["text"])
    ])
    return {"sentiment": response.content}

def extract_keywords(state: ParallelState) -> dict:
    response = llm.invoke([
        SystemMessage(content="Extract the top 5 keywords from this text. Return as a comma-separated list."),
        ("human", state["text"])
    ])
    return {"keywords": response.content}

def categorize(state: ParallelState) -> dict:
    response = llm.invoke([
        SystemMessage(content="Categorize this text into one of: TECHNOLOGY, BUSINESS, SCIENCE, POLITICS, ENTERTAINMENT, SPORTS. Respond with just the category."),
        ("human", state["text"])
    ])
    return {"category": response.content}

# --- Combiner (Fan-In) ---
def combine_results(state: ParallelState) -> dict:
    summary = f"""Analysis Complete:
- Sentiment: {state['sentiment']}
- Keywords: {state['keywords']}
- Category: {state['category']}"""
    return {"summary": summary}

# --- Build Graph with Parallel Execution ---
graph = StateGraph(ParallelState)

# Add nodes
graph.add_node("sentiment", analyze_sentiment)
graph.add_node("keywords", extract_keywords)
graph.add_node("categorize", categorize)
graph.add_node("combine", combine_results)

# Fan-out: START → all three workers (parallel!)
graph.add_edge(START, "sentiment")
graph.add_edge(START, "keywords")
graph.add_edge(START, "categorize")

# Fan-in: all three → combiner
graph.add_edge("sentiment", "combine")
graph.add_edge("keywords", "combine")
graph.add_edge("categorize", "combine")

graph.add_edge("combine", END)

app = graph.compile()

# --- Run ---
result = app.invoke({
    "text": "Apple announced the new iPhone 17 with revolutionary AI features. Stock prices surged 5% following the keynote.",
    "sentiment": "", "keywords": "", "category": "", "summary": ""
})

print(result["summary"])
```

### Method 2: LCEL RunnableParallel

```python
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

# Define parallel chains
sentiment_chain = (
    ChatPromptTemplate.from_template("Analyze sentiment of: {text}\nRespond: POSITIVE/NEGATIVE/NEUTRAL")
    | llm | parser
)

keywords_chain = (
    ChatPromptTemplate.from_template("Extract top 5 keywords from: {text}\nReturn comma-separated list")
    | llm | parser
)

category_chain = (
    ChatPromptTemplate.from_template("Categorize this text: {text}\nChoose: TECH/BUSINESS/SCIENCE/POLITICS")
    | llm | parser
)

# Run all three in parallel
parallel = RunnableParallel(
    sentiment=sentiment_chain,
    keywords=keywords_chain,
    category=category_chain,
)

result = parallel.invoke({"text": "NVIDIA's new GPU breaks all AI benchmarks..."})
print(result)
# {"sentiment": "POSITIVE", "keywords": "NVIDIA, GPU, AI, benchmarks...", "category": "TECH"}
```

### Method 3: Async Parallel (For I/O-Bound Tasks)

```python
import asyncio
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

async def analyze_text(text: str):
    """Run multiple analyses in parallel using asyncio."""

    async def get_sentiment():
        return await llm.ainvoke([("system", "Classify sentiment: POSITIVE/NEGATIVE/NEUTRAL"), ("human", text)])

    async def get_keywords():
        return await llm.ainvoke([("system", "Extract 5 keywords, comma-separated"), ("human", text)])

    async def get_category():
        return await llm.ainvoke([("system", "Categorize: TECH/BUSINESS/SCIENCE"), ("human", text)])

    # All three run concurrently!
    sentiment, keywords, category = await asyncio.gather(
        get_sentiment(),
        get_keywords(),
        get_category()
    )

    return {
        "sentiment": sentiment.content,
        "keywords": keywords.content,
        "category": category.content
    }

# Run
result = asyncio.run(analyze_text("SpaceX launched 60 Starlink satellites today..."))
```

### Pattern: Map-Reduce with Parallelization

Process a list of items in parallel, then combine:

```python
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

class MapReduceState(TypedDict):
    documents: list[str]
    summaries: Annotated[list[str], operator.add]
    final_summary: str

llm = ChatOpenAI(model="gpt-4o-mini")

def map_summarize(state: MapReduceState) -> dict:
    """Summarize each document (runs in parallel for each doc)."""
    summaries = []
    for doc in state["documents"]:
        response = llm.invoke([
            ("system", "Summarize this document in 2 sentences."),
            ("human", doc)
        ])
        summaries.append(response.content)
    return {"summaries": summaries}

def reduce_combine(state: MapReduceState) -> dict:
    """Combine all summaries into one."""
    all_summaries = "\n".join(f"- {s}" for s in state["summaries"])
    response = llm.invoke([
        ("system", "Combine these summaries into a single coherent summary."),
        ("human", all_summaries)
    ])
    return {"final_summary": response.content}

graph = StateGraph(MapReduceState)
graph.add_node("map", map_summarize)
graph.add_node("reduce", reduce_combine)
graph.add_edge(START, "map")
graph.add_edge("map", "reduce")
graph.add_edge("reduce", END)
app = graph.compile()
```

---

## Patterns of Parallelization

### 1. Sectioning (Different task per worker)
```
Input → [Sentiment] + [Keywords] + [Category] → Combine
```
Each worker does a DIFFERENT task on the SAME input.

### 2. Voting (Same task, multiple perspectives)
```
Input → [Model A] + [Model B] + [Model C] → Majority vote
```
Multiple models answer the SAME question, take the majority.

### 3. Map-Reduce (Same task, different data)
```
[Doc1] → Summary1 ─┐
[Doc2] → Summary2 ──┤→ Combined Summary
[Doc3] → Summary3 ─┘
```
Same task on DIFFERENT inputs, then combine.

---

## 🧪 Exercises

1. **Parallel Review**: Build a code review system with 3 parallel reviewers: Security, Performance, Style. Each reviews the same code, then combine feedback.

2. **Voting System**: Send the same question to GPT-4o-mini, Claude Sonnet, and Gemini Flash. Implement majority voting for the answer.

3. **Map-Reduce**: Take 5 long documents, summarize each in parallel, then create a final combined summary.

---

## ❓ Self-Check Questions

1. What's the difference between fan-out/fan-in and orchestrator-worker?
2. When does parallelization NOT help?
3. How does LangGraph execute nodes in parallel?
4. What's the difference between sectioning, voting, and map-reduce?
5. Why use `asyncio.gather` vs LangGraph parallel edges?

---

## 🔑 Key Takeaways

- **Fan-out / Fan-in** = split into parallel tasks, combine results
- Works when tasks are **independent** (no dependency between workers)
- **Sectioning**: different tasks, same data
- **Voting**: same task, different models (ensemble)
- **Map-Reduce**: same task, different data
- LangGraph: multiple edges from START = automatic parallel execution
- LCEL: `RunnableParallel` for simple cases

---

## 🔗 References

- [LangGraph: Parallel Node Execution](https://langchain-ai.github.io/langgraph/how-tos/branching/)
- [LangChain: RunnableParallel](https://python.langchain.com/docs/how_to/parallel/)
- [Anthropic: Parallelization](https://www.anthropic.com/engineering/building-effective-agents)

---

**Next:** [06 — Planning Pattern →](06-planning-pattern.md)
