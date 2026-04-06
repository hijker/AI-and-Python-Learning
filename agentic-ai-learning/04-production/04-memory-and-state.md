# 04 — Memory & State Management

## 📖 Concept

Memory lets agents remember past interactions. Without memory, every conversation starts from zero. With memory, agents build context over time.

### Memory Types

```
┌──────────────────────────────────────────────────────┐
│                    Memory Types                        │
│                                                        │
│  SHORT-TERM (Within a session)                        │
│  ├── Buffer: Store all messages                       │
│  ├── Window: Store last K messages                    │
│  └── Summary: Compress old messages                   │
│                                                        │
│  LONG-TERM (Across sessions)                          │
│  ├── Vector Store: Semantic search over past data     │
│  ├── Knowledge Graph: Structured relationships        │
│  └── Database: User profiles, preferences             │
│                                                        │
│  EPISODIC (Task outcomes)                             │
│  ├── What worked last time                            │
│  ├── Common error patterns                            │
│  └── Successful strategies                            │
└──────────────────────────────────────────────────────┘
```

---

## LangGraph State (Recommended for Agents)

### Basic: In-Memory Checkpointing

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

# Create agent with memory
memory = MemorySaver()

agent = create_react_agent(
    model=ChatOpenAI(model="gpt-4o"),
    tools=[],
    checkpointer=memory,
)

# Conversation with memory — use thread_id to track sessions
config = {"configurable": {"thread_id": "user-alice-001"}}

# Turn 1
result = agent.invoke(
    {"messages": [("human", "My name is Alice and I work at Acme Corp")]},
    config=config
)
# "Nice to meet you, Alice!"

# Turn 2 — remembers Alice!
result = agent.invoke(
    {"messages": [("human", "Where do I work?")]},
    config=config
)
# "You work at Acme Corp."

# Different thread = different conversation
config2 = {"configurable": {"thread_id": "user-bob-001"}}
result = agent.invoke(
    {"messages": [("human", "Where do I work?")]},
    config=config2
)
# "I don't know where you work."
```

### Persistent: SQLite Checkpointing

```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Survives server restarts!
with SqliteSaver.from_conn_string("agent_memory.db") as memory:
    agent = create_react_agent(
        model=ChatOpenAI(model="gpt-4o"),
        tools=[],
        checkpointer=memory,
    )

    config = {"configurable": {"thread_id": "user-alice-001"}}

    # This conversation persists across server restarts
    result = agent.invoke(
        {"messages": [("human", "Remember: my favorite color is blue")]},
        config=config
    )
```

### Persistent: PostgreSQL (Production)

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:pass@localhost:5432/agent_memory"

with PostgresSaver.from_conn_string(DB_URI) as memory:
    agent = create_react_agent(
        model=ChatOpenAI(model="gpt-4o"),
        tools=[],
        checkpointer=memory,
    )
    # Scales to millions of conversations
```

---

## Conversation Window (Limit Token Usage)

```python
from langchain_core.messages import trim_messages

def manage_conversation_window(messages, max_tokens=4000):
    """Keep conversation within token budget."""
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",              # Keep most recent messages
        token_counter=ChatOpenAI(model="gpt-4o-mini"),
        include_system=True,          # Always keep system message
        start_on="human",             # Start with a human message
    )

# Usage in a node
def agent_node(state):
    # Trim messages to fit context window
    trimmed = manage_conversation_window(state["messages"])
    response = llm.invoke(trimmed)
    return {"messages": [response]}
```

---

## Conversation Summary Memory

```python
from langchain_openai import ChatOpenAI

async def summarize_if_long(messages, max_messages=20):
    """Summarize old messages when conversation gets too long."""
    if len(messages) <= max_messages:
        return messages

    # Split: old messages to summarize + recent to keep
    old_messages = messages[:-10]  # All but last 10
    recent_messages = messages[-10:]  # Keep last 10 verbatim

    # Summarize old messages
    llm = ChatOpenAI(model="gpt-4o-mini")
    summary = await llm.ainvoke([
        ("system", "Summarize this conversation history concisely. Preserve key facts, names, decisions, and context."),
        *old_messages
    ])

    # Return: summary + recent messages
    return [
        ("system", f"Previous conversation summary: {summary.content}"),
        *recent_messages
    ]
```

---

## Long-Term Memory with Vector Store

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

class LongTermMemory:
    """Store and retrieve past interactions using semantic search."""

    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.store = FAISS.from_texts(["init"], self.embeddings)
        self.memories = []

    def save(self, user_id: str, content: str, metadata: dict = None):
        """Save a memory."""
        meta = {"user_id": user_id, **(metadata or {})}
        self.store.add_texts([content], metadatas=[meta])

    def recall(self, query: str, user_id: str, k: int = 5) -> list[str]:
        """Recall relevant memories."""
        results = self.store.similarity_search(
            query,
            k=k,
            filter={"user_id": user_id}
        )
        return [doc.page_content for doc in results]

# Usage
ltm = LongTermMemory()

# Save memories over time
ltm.save("alice", "Alice's favorite color is blue")
ltm.save("alice", "Alice works at Acme Corp as a data scientist")
ltm.save("alice", "Alice prefers Python over JavaScript")

# Recall relevant memories
memories = ltm.recall("What programming language does Alice like?", "alice")
# Returns: ["Alice prefers Python over JavaScript"]

# Inject into agent prompt
def agent_with_long_memory(state, user_id):
    relevant_memories = ltm.recall(state["messages"][-1].content, user_id)
    memory_context = "\n".join(f"- {m}" for m in relevant_memories)

    system = f"""You are a personal assistant.
Known facts about this user:
{memory_context}

Use this context to personalize your responses."""

    response = llm.invoke([("system", system), *state["messages"]])
    return {"messages": [response]}
```

---

## Memory Strategy Decision Guide

| Scenario | Memory Type | Why |
|----------|-------------|-----|
| Simple chatbot | Buffer + Window | Keep last N messages |
| Long conversations | Summary | Compress old messages |
| Multi-session assistant | LangGraph Checkpoint (Postgres) | Persist across restarts |
| Personalized assistant | Vector Store | Semantic recall across all interactions |
| Task-oriented agent | Episodic (log outcomes) | Learn from past successes/failures |

---

## 🧪 Exercises

1. **Persistent Chat**: Build a chatbot with SQLite checkpointing. Close and restart the program. Verify the conversation persists.
2. **Summary Memory**: Implement conversation summarization that triggers when messages exceed 20. Verify important facts survive the summary.
3. **Personal Memory**: Build an assistant with vector-store long-term memory. Save user preferences over 5 sessions, then verify recall in session 6.

---

## 🔑 Key Takeaways

- **LangGraph Checkpointing** is the standard for agent memory in 2026
- Use **thread_id** to separate conversations
- **SQLite** for development, **PostgreSQL** for production
- **Window/Summary** for managing token costs in long conversations
- **Vector stores** for long-term semantic memory across sessions
- Always consider: How much memory do you need? More ≠ better.

---

**Next:** [05 — Other Frameworks →](05-other-frameworks.md)
