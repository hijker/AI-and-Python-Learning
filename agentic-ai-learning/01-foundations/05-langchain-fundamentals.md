# 05 — LangChain Fundamentals

## 📖 Concept

LangChain is the most popular framework for building LLM applications. Think of it as the **standard library for LLM development** — it provides building blocks (prompts, models, parsers, tools, memory) that you compose together.

### Architecture Overview

```
┌──────────────────────────────────────────────────────────┐
│                     LangChain Ecosystem                   │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  langchain-core     ← Base abstractions (Messages,        │
│                        Prompts, Output Parsers)           │
│                                                           │
│  langchain          ← Chains, Agents, Memory              │
│                                                           │
│  langchain-openai   ← OpenAI integration                  │
│  langchain-anthropic← Anthropic integration               │
│  langchain-google   ← Google integration                  │
│                                                           │
│  langgraph          ← Stateful agents (covered next)      │
│                                                           │
│  langsmith          ← Observability & tracing             │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

### LCEL — LangChain Expression Language

The core idea: **compose components using the `|` (pipe) operator**, like Unix pipes.

```python
chain = prompt | model | parser
#         ↓        ↓       ↓
#    Format    Generate   Parse
#    input      text     output
```

---

## Core Building Blocks

### 1. Chat Models

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# All share the same interface
openai = ChatOpenAI(model="gpt-4o", temperature=0)
anthropic = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
google = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

# Universal invoke
response = openai.invoke("What is 2+2?")
print(response.content)  # "4"
print(type(response))    # <class 'langchain_core.messages.ai.AIMessage'>
```

### 2. Messages

```python
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is Python?"),
    AIMessage(content="Python is a programming language."),
    HumanMessage(content="What's it used for?"),
]

# Or use tuples (shorthand)
messages = [
    ("system", "You are a helpful assistant."),
    ("human", "What is Python?"),
]

response = openai.invoke(messages)
```

### 3. Prompt Templates

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Simple template
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} to a {audience} in {sentences} sentences."
)

# With message history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Always respond in {language}."),
    MessagesPlaceholder("chat_history"),  # Insert previous messages here
    ("human", "{input}"),
])

# Partial application — fix some variables
english_prompt = prompt.partial(language="English")
```

### 4. Output Parsers

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel

# String parser (most common)
str_parser = StrOutputParser()

# JSON parser
class Movie(BaseModel):
    title: str
    year: int
    genre: str

json_parser = JsonOutputParser(pydantic_object=Movie)

# Usage in a chain
chain = prompt | openai | str_parser
result = chain.invoke({"topic": "AI", "audience": "beginners", "sentences": "3"})
print(type(result))  # <class 'str'>
```

### 5. LCEL Chains (Composing Everything)

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# The classic chain: Prompt → Model → Parser
chain = (
    ChatPromptTemplate.from_template("Write a haiku about {topic}")
    | ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    | StrOutputParser()
)

# Invoke
result = chain.invoke({"topic": "programming"})
print(result)

# Batch (process multiple inputs)
results = chain.batch([
    {"topic": "programming"},
    {"topic": "coffee"},
    {"topic": "mountains"},
])

# Stream (token by token)
for chunk in chain.stream({"topic": "programming"}):
    print(chunk, end="", flush=True)
```

### 6. RunnablePassthrough & RunnableLambda

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# RunnablePassthrough — pass data through unchanged
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# RunnableLambda — custom transformation
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

### 7. Branching with RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

# Run multiple chains in parallel
parallel_chain = RunnableParallel(
    haiku=ChatPromptTemplate.from_template("Write a haiku about {topic}") | llm | StrOutputParser(),
    limerick=ChatPromptTemplate.from_template("Write a limerick about {topic}") | llm | StrOutputParser(),
    summary=ChatPromptTemplate.from_template("Summarize {topic} in one sentence") | llm | StrOutputParser(),
)

result = parallel_chain.invoke({"topic": "Python programming"})
print(result["haiku"])
print(result["limerick"])
print(result["summary"])
```

---

## Tools in LangChain

```python
from langchain_core.tools import tool

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together.

    Args:
        a: First number
        b: Second number
    """
    return a * b

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together.

    Args:
        a: First number
        b: Second number
    """
    return a + b

# Bind tools to model
llm_with_tools = ChatOpenAI(model="gpt-4o-mini").bind_tools([multiply, add])

response = llm_with_tools.invoke("What is 15 times 7?")
print(response.tool_calls)
# [{'name': 'multiply', 'args': {'a': 15.0, 'b': 7.0}, 'id': 'call_xxx'}]
```

---

## Memory (Conversation History)

### Method 1: Manual Message List

```python
from langchain_core.messages import HumanMessage, AIMessage

chat_history = []

def chat(user_input: str) -> str:
    chat_history.append(HumanMessage(content=user_input))
    response = llm.invoke(chat_history)
    chat_history.append(response)
    return response.content

print(chat("My name is Alice"))
print(chat("What's my name?"))  # "Your name is Alice"
```

### Method 2: LangChain Memory Classes

```python
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory

# Buffer Memory — stores all messages
buffer_memory = ConversationBufferMemory(return_messages=True)
buffer_memory.save_context(
    {"input": "My name is Alice"},
    {"output": "Nice to meet you, Alice!"}
)
print(buffer_memory.load_memory_variables({}))

# Summary Memory — summarizes old messages to save tokens
summary_memory = ConversationSummaryMemory(llm=llm, return_messages=True)
```

### Method 3: LangGraph State (Recommended for Agents)

```python
# This is the modern way — covered in detail in the next file
# LangGraph manages state (including chat history) as part of the graph
```

### Memory Comparison

| Type | Tokens Used | When to Use |
|------|-------------|-------------|
| Buffer | Grows forever | Short conversations (<20 messages) |
| Buffer Window | Fixed (last K) | Medium conversations |
| Summary | Fixed (summary) | Long conversations |
| Vector Store | Fixed (relevant) | Large knowledge + conversation |
| LangGraph State | Managed | Agents (recommended) |

---

## Real-World Example: RAG Chain

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Create vector store from documents
texts = [
    "LangChain is a framework for building LLM applications.",
    "LangGraph extends LangChain with stateful agent support.",
    "LCEL uses the pipe operator to compose chains.",
]
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(texts, embeddings)
retriever = vectorstore.as_retriever()

# 2. Format documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 3. RAG prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based ONLY on the following context:

{context}

Question: {question}

Answer:
""")

# 4. Build RAG chain
rag_chain = (
    {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)

# 5. Use it
answer = rag_chain.invoke("What is LCEL?")
print(answer)
```

---

## 🧪 Exercises

1. **Build a translation chain**: Create a chain that takes text and a target language, translates the text, then evaluates the translation quality (1-10) using a second LLM call. Use `RunnableParallel` to get both the translation and quality score.

2. **Multi-model comparison**: Create 3 chains using different models (gpt-4o-mini, claude-sonnet, gemini-flash). Send the same prompt to all three using `RunnableParallel` and compare responses.

3. **RAG with memory**: Extend the RAG example to include conversation history using `MessagesPlaceholder`. Make it support follow-up questions.

---

## ❓ Self-Check Questions

1. What does the `|` operator do in LCEL?
2. What's the difference between `invoke()`, `batch()`, and `stream()`?
3. When would you use `RunnablePassthrough` vs `RunnableLambda`?
4. Why is LangGraph State recommended over LangChain Memory for agents?
5. What are the three components of a basic LCEL chain?

---

## 🔑 Key Takeaways

- **LCEL** = compose with `|` pipe → `prompt | model | parser`
- **Chat Models** are provider-agnostic — same interface for OpenAI, Anthropic, Google
- **Prompt Templates** support variables, message history, and partial application
- **Tools** are defined with `@tool` decorator — docstrings become descriptions
- **Memory** for agents → use LangGraph State (not legacy LangChain Memory)
- **RunnableParallel** runs multiple chains concurrently

---

## 🔗 References

- [LangChain Docs](https://docs.langchain.com)
- [LCEL Conceptual Guide](https://python.langchain.com/docs/concepts/lcel/)
- [LangChain Tool Calling](https://python.langchain.com/docs/concepts/tool_calling/)
- [LangChain Chat Models](https://python.langchain.com/docs/concepts/chat_models/)

---

**Next:** [06 — LangGraph Fundamentals →](06-langgraph-fundamentals.md)
