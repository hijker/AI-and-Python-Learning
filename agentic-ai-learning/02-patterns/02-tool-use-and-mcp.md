# 02 — Tool Use & Model Context Protocol (MCP)

## 📖 Concept

Tool use extends LLMs beyond text generation. Instead of guessing, agents can **search the web, query databases, call APIs, run code, and interact with any external system**.

**MCP (Model Context Protocol)** is the 2025-2026 open standard that makes tool integration universal — like USB for AI tools.

### The Landscape

```
┌──────────────────────────────────────────────────────┐
│                    Tool Use Spectrum                    │
│                                                        │
│  Simple                                    Advanced    │
│  ┌─────────┐  ┌─────────┐  ┌──────────┐  ┌────────┐ │
│  │@tool    │  │ToolNode │  │ MCP      │  │Adaptive│ │
│  │decorator│  │(LangGrph)│  │ Protocol │  │Tool    │ │
│  │         │  │         │  │          │  │Select  │ │
│  │One-off  │  │Framework│  │Universal │  │LLM     │ │
│  │functions│  │managed  │  │standard  │  │chooses │ │
│  └─────────┘  └─────────┘  └──────────┘  └────────┘ │
└──────────────────────────────────────────────────────┘
```

---

## Part 1: Tool Use in LangChain/LangGraph

### Defining Tools

```python
from langchain_core.tools import tool
from typing import Optional

@tool
def search_web(query: str) -> str:
    """Search the web for current information.

    Use this when you need up-to-date facts, news, or data
    that may not be in your training data.

    Args:
        query: A clear, specific search query
    """
    # Your implementation (e.g., Tavily, Serper, etc.)
    return f"Results for: {query}"

@tool
def query_database(sql: str, database: str = "main") -> str:
    """Run a read-only SQL query against the database.

    Use this to look up customer data, orders, or product information.
    ONLY use SELECT statements. Never INSERT, UPDATE, or DELETE.

    Args:
        sql: A valid SQL SELECT query
        database: Which database to query (default: 'main')
    """
    return f"Query result: [{sql}] on {database}"

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a recipient.

    Use this ONLY when the user explicitly asks to send an email.
    Always confirm the recipient and content before sending.

    Args:
        to: Email address of the recipient
        subject: Email subject line
        body: Email body content
    """
    return f"Email sent to {to}"
```

### Tool Description Best Practices

```
GOOD description:
"Search the web for current information. Use this when you need up-to-date
facts, news, or data. Input should be a clear, specific search query."
  → Tells WHEN to use it and WHAT input to give

BAD description:
"A search tool."
  → LLM doesn't know when to use it or what input format to use
```

### Dynamic Tool Selection

```python
from langchain_openai import ChatOpenAI

# Give the LLM access to multiple tools
tools = [search_web, query_database, send_email]
llm = ChatOpenAI(model="gpt-4o").bind_tools(tools)

# The LLM decides which tool(s) to use based on the query
response = llm.invoke("Look up order #12345 in the database")
# → LLM calls query_database

response = llm.invoke("What's the latest news about AI?")
# → LLM calls search_web

response = llm.invoke("Send a thank you email to john@example.com")
# → LLM calls send_email
```

### Tool Error Handling

```python
@tool
def divide(a: float, b: float) -> str:
    """Divide two numbers. Returns the result as a string.

    Args:
        a: The numerator
        b: The denominator (must not be zero)
    """
    try:
        if b == 0:
            return "Error: Cannot divide by zero. Please provide a non-zero denominator."
        return str(round(a / b, 6))
    except Exception as e:
        return f"Error: {str(e)}. Please check your inputs."
```

---

## Part 2: Model Context Protocol (MCP)

### What is MCP?

MCP is an **open standard** (created by Anthropic, now widely adopted) that provides a universal way for LLMs to connect to external tools, data sources, and services.

```
Before MCP:                          With MCP:
┌──────┐  custom  ┌──────┐         ┌──────┐          ┌──────┐
│ LLM  │──code───▶│Tool A│         │ LLM  │──MCP────▶│Tool A│
│      │  custom  ┌──────┐         │      │  MCP     ┌──────┐
│      │──code───▶│Tool B│         │      │──────────▶│Tool B│
│      │  custom  ┌──────┐         │      │  MCP     ┌──────┐
│      │──code───▶│Tool C│         │      │──────────▶│Tool C│
└──────┘          └──────┘         └──────┘          └──────┘

Every tool needs custom           One protocol for ALL tools.
integration code.                 Like USB for AI.
```

### MCP Architecture

```
┌─────────────┐         ┌─────────────┐         ┌──────────────┐
│  MCP Client  │◀──────▶│  MCP Server  │◀───────▶│  Data Source  │
│  (your app)  │  JSON   │  (middleware)│  native │  (DB, API,   │
│              │  RPC    │              │  API    │   files)     │
└─────────────┘         └─────────────┘         └──────────────┘

Client: Your LLM application (LangChain, Claude Desktop, etc.)
Server: Exposes tools/resources/prompts via the MCP standard
Transport: stdio (local) or HTTP+SSE (remote)
```

### MCP provides three primitives:

| Primitive | Description | Example |
|-----------|-------------|---------|
| **Tools** | Functions the LLM can call | `search()`, `query_db()` |
| **Resources** | Data the LLM can read | Files, database tables, API docs |
| **Prompts** | Reusable prompt templates | "Summarize this document" |

### Using MCP with LangChain

```python
# Install the MCP adapter
# pip install langchain-mcp-adapters

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

# Connect to MCP servers
async with MultiServerMCPClient(
    {
        "filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            "transport": "stdio",
        },
        "weather": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http",
        }
    }
) as client:
    # Get tools from ALL MCP servers
    tools = client.get_tools()

    # Create agent with MCP tools
    agent = create_react_agent(
        model=ChatOpenAI(model="gpt-4o"),
        tools=tools,
    )

    result = await agent.ainvoke({
        "messages": [("human", "List all files in /tmp and check the weather in NYC")]
    })
```

### Building Your Own MCP Server

```python
# pip install mcp

from mcp.server.fastmcp import FastMCP

# Create an MCP server
mcp = FastMCP("My Custom Tools")

@mcp.tool()
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a given ticker symbol.

    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL', 'GOOGL')
    """
    # Your implementation
    prices = {"AAPL": 245.50, "GOOGL": 195.30, "NVDA": 980.75}
    price = prices.get(ticker.upper(), None)
    if price:
        return f"{ticker.upper()}: ${price}"
    return f"Ticker {ticker} not found"

@mcp.tool()
def search_company_docs(query: str, department: str = "all") -> str:
    """Search internal company documents.

    Args:
        query: Search query
        department: Filter by department (engineering, sales, hr, all)
    """
    return f"Found 3 documents matching '{query}' in {department}"

@mcp.resource("docs://company/handbook")
def get_handbook() -> str:
    """The company employee handbook."""
    return "Employee Handbook v2.0: ..."

@mcp.prompt()
def summarize_document(document: str) -> str:
    """Prompt template for summarizing documents."""
    return f"Please summarize the following document concisely:\n\n{document}"

# Run the server
if __name__ == "__main__":
    mcp.run(transport="stdio")  # For local use
    # mcp.run(transport="streamable-http", port=8000)  # For remote use
```

### MCP Server Configuration (for Claude Desktop / VS Code)

```json
{
  "mcpServers": {
    "my-tools": {
      "command": "python",
      "args": ["my_mcp_server.py"],
      "env": {
        "API_KEY": "your-key-here"
      }
    },
    "remote-tools": {
      "url": "https://my-server.com/mcp",
      "transport": "streamable-http"
    }
  }
}
```

---

## Part 3: Adaptive Tool Selection

The LLM decides in real-time whether to reason internally or reach for tools:

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def web_search(query: str) -> str:
    """Search the web. Use ONLY for current events, real-time data, or
    facts you're not confident about. Do NOT search for common knowledge."""
    return f"Search result: {query}..."

@tool
def code_executor(code: str) -> str:
    """Execute Python code. Use for calculations, data processing, or
    any task that requires precise computation."""
    try:
        result = eval(code)
        return str(result)
    except:
        return "Error executing code"

# System prompt guides WHEN to use tools vs think internally
SYSTEM = """You are an adaptive assistant. Choose your approach based on the task:

FOR FACTUAL QUESTIONS about current events → Use web_search
FOR CALCULATIONS or data processing → Use code_executor
FOR COMMON KNOWLEDGE or reasoning → Answer directly (no tools)
FOR CREATIVE TASKS → Answer directly (no tools)

Only use tools when they genuinely help. Don't search for things you know."""

llm = ChatOpenAI(model="gpt-4o").bind_tools([web_search, code_executor])

# These should trigger DIFFERENT behaviors:
# "What is 2+2?" → Answer directly (common knowledge)
# "What is 847 * 293?" → Use code_executor (complex math)
# "Who won the election?" → Use web_search (current events)
# "Write a poem about spring" → Answer directly (creative)
```

---

## 🧪 Exercises

1. **Multi-Tool Agent**: Build a ReAct agent with 4 tools: `search`, `calculate`, `get_time`, `translate`. Test with queries that require different tool combinations.

2. **Build an MCP Server**: Create an MCP server that exposes a `todo_list` with tools: `add_todo`, `list_todos`, `complete_todo`. Connect it to a LangGraph agent.

3. **Tool Selection Analysis**: Create an agent and test it with 10 different queries. Track which tool it chooses for each. Are the choices appropriate? How can you improve tool descriptions to guide better selection?

---

## ❓ Self-Check Questions

1. Why are tool descriptions so important for agent behavior?
2. What problem does MCP solve that LangChain's `@tool` doesn't?
3. What are the three MCP primitives?
4. When should an agent NOT use a tool?
5. What's the difference between `stdio` and `streamable-http` transport in MCP?

---

## 🔑 Key Takeaways

- **Tool descriptions are prompts** — they directly control when the LLM uses each tool
- **MCP** standardizes tool integration — "define once, use everywhere"
- MCP servers expose **Tools + Resources + Prompts** via a standard protocol
- **Adaptive tool selection** = teach the LLM WHEN to use tools vs think internally
- Always include **error handling** in tools — the LLM needs useful error messages
- MCP is the **industry standard** as of 2026 — supported by Claude, VS Code, LangChain, and more

---

## 🔗 References

- [Model Context Protocol Specification](https://modelcontextprotocol.io/)
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
- [LangChain MCP Adapters](https://github.com/langchain-ai/langchain-mcp-adapters)
- [Building MCP Servers (Anthropic)](https://docs.anthropic.com/en/docs/agents-and-tools/mcp)

---

**Next:** [03 — Reflection / Self-Critique →](03-reflection-self-critique.md)
