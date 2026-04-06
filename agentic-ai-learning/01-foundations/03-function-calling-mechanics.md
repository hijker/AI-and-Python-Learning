# 03 — Function Calling Mechanics

## 📖 Concept

Function calling (also called "tool calling") is the mechanism that lets LLMs interact with the real world. Instead of just generating text, the LLM outputs a **structured request** to call a specific function with specific arguments.

### How It Works

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   You send    │     │   LLM says   │     │   You run     │
│   message +   │────▶│  "Call this   │────▶│   the function│
│   tool defs   │     │   function    │     │   & return    │
│               │     │   with these  │     │   the result  │
│               │     │   args"       │     │               │
└──────────────┘     └──────────────┘     └──────────────┘
                                                  │
                      ┌──────────────┐            │
                      │  LLM uses    │◀───────────┘
                      │  result to   │
                      │  answer user │
                      └──────────────┘
```

**Key insight:** The LLM does NOT execute the function. It only says "I want to call function X with arguments Y." YOUR code executes it and feeds back the result.

### The Three Steps

1. **You define** the tools (function name, description, parameters as JSON Schema)
2. **LLM decides** which tool to call (or none) and generates the arguments
3. **You execute** the function and send the result back to the LLM

---

## Provider Comparison

### OpenAI Format

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City and state, e.g., San Francisco, CA"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["location"]
            }
        }
    }
]
```

### Anthropic Format

```python
tools = [
    {
        "name": "get_weather",
        "description": "Get the current weather in a given location",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City and state, e.g., San Francisco, CA"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["location"]
        }
    }
]
```

### Google (Gemini) Format

```python
tools = [
    {
        "function_declarations": [
            {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City and state"
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"]
                        }
                    },
                    "required": ["location"]
                }
            }
        ]
    }
]
```

### Key Differences

| Feature              | OpenAI              | Anthropic           | Google Gemini        |
|---------------------|---------------------|---------------------|----------------------|
| Tool wrapper        | `type: "function"`  | Flat structure      | `function_declarations` |
| Schema key          | `parameters`        | `input_schema`      | `parameters`         |
| Parallel tool calls | Yes                 | Yes                 | Yes                  |
| Force tool use      | `tool_choice`       | `tool_choice`       | `tool_config`        |
| Max tools           | 128                 | ~100                | Varies               |

---

## Forced vs Auto Tool Selection

You can control whether the LLM MUST use a tool or can choose not to:

```
┌─────────────────┐
│  tool_choice     │
│                  │
│  "auto"     ────▶  LLM decides (may or may not call a tool)
│  "required" ────▶  LLM MUST call at least one tool
│  "none"     ────▶  LLM cannot call any tools
│  {"name":X} ────▶  LLM MUST call specific tool X
└─────────────────┘
```

### When to Use Each

| Mode | Use When |
|------|----------|
| `auto` | Default. Let the LLM decide. Most common. |
| `required` | You NEED structured data (e.g., form filling, data extraction) |
| `none` | Force the LLM to respond in text only (e.g., final answer step) |
| `{"name": "X"}` | You know which tool is needed (e.g., always search first) |

---

## 🐍 Code Examples

### LangChain: The Unified Way

LangChain abstracts away provider differences with `@tool` decorator and `.bind_tools()`:

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# Define tools ONCE — works with any provider
@tool
def get_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather in a given location.

    Args:
        location: City and state, e.g., 'San Francisco, CA'
        unit: Temperature unit, either 'celsius' or 'fahrenheit'
    """
    # Your implementation
    return f"72°F and sunny in {location}"

@tool
def search_web(query: str) -> str:
    """Search the web for current information.

    Args:
        query: The search query string
    """
    return f"Results for: {query}"

# Same tools work with ANY provider
tools = [get_weather, search_web]

openai_llm = ChatOpenAI(model="gpt-4o").bind_tools(tools)
anthropic_llm = ChatAnthropic(model="claude-sonnet-4-20250514").bind_tools(tools)
google_llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash").bind_tools(tools)

# All three work the same way!
response = openai_llm.invoke("What's the weather in NYC?")
print(response.tool_calls)
# [{'name': 'get_weather', 'args': {'location': 'New York, NY'}, 'id': 'call_abc123'}]
```

### Handling Tool Call Results

```python
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

messages = [HumanMessage(content="What's the weather in Tokyo?")]

# Step 1: LLM decides to call a tool
response = openai_llm.invoke(messages)
messages.append(response)  # AIMessage with tool_calls

# Step 2: Execute the tool
for tool_call in response.tool_calls:
    if tool_call["name"] == "get_weather":
        result = get_weather.invoke(tool_call["args"])

        # Step 3: Send result back as ToolMessage
        messages.append(ToolMessage(
            content=result,
            tool_call_id=tool_call["id"]
        ))

# Step 4: LLM generates final answer using the result
final_response = openai_llm.invoke(messages)
print(final_response.content)
# "The weather in Tokyo is 72°F and sunny."
```

### Forced Tool Use

```python
# Force the LLM to ALWAYS call a tool
llm_forced = ChatOpenAI(model="gpt-4o").bind_tools(
    tools,
    tool_choice="required"  # MUST call a tool
)

# Force a SPECIFIC tool
llm_specific = ChatOpenAI(model="gpt-4o").bind_tools(
    tools,
    tool_choice={"type": "function", "function": {"name": "get_weather"}}
)

# Disable tools temporarily
llm_no_tools = ChatOpenAI(model="gpt-4o").bind_tools(
    tools,
    tool_choice="none"  # Text response only
)
```

### Parallel Tool Calls

Some models can call multiple tools at once:

```python
response = openai_llm.invoke(
    "What's the weather in Tokyo and NYC?"
)

print(response.tool_calls)
# [
#   {'name': 'get_weather', 'args': {'location': 'Tokyo'}, 'id': 'call_1'},
#   {'name': 'get_weather', 'args': {'location': 'New York, NY'}, 'id': 'call_2'}
# ]

# Execute BOTH and return results
for tc in response.tool_calls:
    result = get_weather.invoke(tc["args"])
    messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
```

### Pydantic-Based Tool Definitions

For complex argument validation:

```python
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

class WeatherInput(BaseModel):
    """Input for the weather tool."""
    location: str = Field(description="City and state, e.g., 'San Francisco, CA'")
    unit: str = Field(default="celsius", description="Temperature unit", enum=["celsius", "fahrenheit"])
    include_forecast: bool = Field(default=False, description="Include 5-day forecast")

def get_weather_impl(location: str, unit: str = "celsius", include_forecast: bool = False) -> str:
    result = f"72°F in {location}"
    if include_forecast:
        result += " | 5-day forecast: sunny, cloudy, rain, sunny, sunny"
    return result

weather_tool = StructuredTool.from_function(
    func=get_weather_impl,
    name="get_weather",
    description="Get weather information for a location",
    args_schema=WeatherInput
)
```

---

## JSON Schema Quick Reference

Tool parameters are defined using JSON Schema. Here are the most common patterns:

```python
# String with enum
{"type": "string", "enum": ["low", "medium", "high"]}

# Number with range
{"type": "number", "minimum": 0, "maximum": 100}

# Array of strings
{"type": "array", "items": {"type": "string"}}

# Optional field (not in "required" list)
# Required field (in "required" list)
{
    "type": "object",
    "properties": {
        "name": {"type": "string"},      # required
        "age": {"type": "integer"}        # optional
    },
    "required": ["name"]
}

# Nested object
{
    "type": "object",
    "properties": {
        "address": {
            "type": "object",
            "properties": {
                "street": {"type": "string"},
                "city": {"type": "string"}
            }
        }
    }
}
```

---

## 🧪 Exercises

1. **Define a tool**: Create a `search_database` tool with parameters: `table_name` (required string, enum of 3 tables), `query` (required string), `limit` (optional integer, default 10). Write it in both raw JSON Schema and LangChain `@tool` format.

2. **Multi-provider test**: Define a simple tool and test it with OpenAI, Anthropic, and Google. Do they all produce the same `tool_calls` structure?

3. **Force tool use**: Create a data extraction agent that MUST call a `extract_entities` tool for every user message (use `tool_choice="required"`).

---

## ❓ Self-Check Questions

1. Does the LLM execute the function? If not, who does?
2. What's the difference between `tool_choice="auto"` and `tool_choice="required"`?
3. Why do tool descriptions/docstrings matter so much?
4. How do you send tool results back to the LLM?
5. What is the role of `tool_call_id` in `ToolMessage`?

---

## 🔑 Key Takeaways

- LLMs DON'T execute tools — they REQUEST tool calls with structured arguments
- **JSON Schema** defines tool parameters across all providers
- **LangChain's `@tool`** abstracts provider differences — define once, use everywhere
- **Tool descriptions** are crucial — they're part of the prompt the LLM sees
- Use **`tool_choice`** to control when tools are used (auto/required/none/specific)
- **Parallel tool calls** let the LLM request multiple tools at once for efficiency

---

## 🔗 References

- [OpenAI: Function Calling](https://platform.openai.com/docs/guides/function-calling)
- [Anthropic: Tool Use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)
- [Google: Function Calling with Gemini](https://ai.google.dev/gemini-api/docs/function-calling)
- [LangChain: Tool Calling](https://python.langchain.com/docs/concepts/tool_calling/)

---

**Next:** [04 — Structured Outputs →](04-structured-outputs.md)
