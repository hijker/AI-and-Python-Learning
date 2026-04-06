# 02 — Prompt Engineering for Agents

## 📖 Concept

Prompt engineering is the **#1 lever** for agent quality — more impactful than any framework or pattern. A poorly prompted agent with the best architecture will fail. A well-prompted agent with a simple architecture will excel.

### Why Agent Prompts Are Different

Regular LLM prompts ask for an answer. **Agent prompts** must:
1. Define **who** the agent is (persona/role)
2. Define **what** it can do (capabilities & tools)
3. Define **how** it should think (reasoning strategy)
4. Define **when** to stop (termination criteria)
5. Define **constraints** (what NOT to do)

```
Regular Prompt:                      Agent Prompt:
┌─────────────────┐                 ┌─────────────────────────┐
│ "Summarize this  │                 │ ROLE: You are a research │
│  article"        │                 │   analyst.               │
└─────────────────┘                 │ TOOLS: [search, calc]    │
                                     │ STRATEGY: Think step by  │
                                     │   step. Use tools when   │
                                     │   you need facts.        │
                                     │ STOP: When you have a    │
                                     │   complete answer.       │
                                     │ CONSTRAINTS: Never guess.│
                                     │   Always cite sources.   │
                                     └─────────────────────────┘
```

---

## The 6 Components of an Agent System Prompt

### 1. Role / Persona

```
You are a senior data analyst specializing in financial markets.
You have 10 years of experience analyzing stock market trends.
```

**Why it matters:** Sets the knowledge domain and expertise level. The LLM calibrates its responses accordingly.

### 2. Goal / Mission

```
Your mission is to analyze the user's financial data and provide
actionable investment recommendations with supporting evidence.
```

### 3. Available Tools

```
You have access to the following tools:
- `search`: Search for real-time market data
- `calculate`: Perform mathematical calculations
- `chart`: Generate data visualizations

Always use `search` for current data. Never make up numbers.
```

### 4. Reasoning Strategy

```
For every question:
1. First, identify what information you need
2. Use tools to gather that information
3. Analyze the gathered data
4. Form your recommendation
5. Present it with evidence
```

### 5. Output Format

```
Always respond in this format:
## Analysis
[Your analysis here]

## Recommendation
[Your recommendation here]

## Evidence
[Supporting data points]
```

### 6. Constraints & Guardrails

```
IMPORTANT RULES:
- Never provide specific buy/sell recommendations
- Always include a disclaimer about investment risk
- If you don't have enough data, say so — never guess
- Maximum 3 tool calls per question
```

---

## Prompting Techniques for Agents

### Chain-of-Thought (CoT)

Forces the LLM to show its reasoning before answering.

```python
system_prompt = """
Before answering, think through the problem step by step:

Step 1: What is the user asking?
Step 2: What information do I need?
Step 3: Which tools should I use?
Step 4: What does the data tell me?
Step 5: What is my final answer?

Show your thinking for each step.
"""
```

**When to use:** Complex reasoning tasks, math, multi-step problems.

### Zero-Shot Prompting

No examples. Just instructions.

```python
system_prompt = """
You are a code reviewer. Analyze the provided code for:
1. Bugs
2. Security vulnerabilities
3. Performance issues

Provide specific line numbers and fixes.
"""
```

**When to use:** When the task is straightforward and well-defined.

### Few-Shot Prompting

Provide examples of desired behavior.

```python
system_prompt = """
You are a query classifier. Classify user queries into categories.

Examples:
User: "My order hasn't arrived" → Category: SHIPPING
User: "I was charged twice" → Category: BILLING
User: "How do I reset my password?" → Category: ACCOUNT
User: "Your product broke after 2 days" → Category: RETURNS

Now classify the following query:
"""
```

**When to use:** When you need consistent output format, when the task has nuances that are hard to describe in words.

### Few-Shot for Tool Use

Teach the agent HOW to use tools with examples:

```python
system_prompt = """
You are a research assistant with access to a `search` tool.

Example interaction:
User: What is the GDP of India?
Thought: I need current GDP data. Let me search for it.
Action: search("India GDP 2026")
Observation: India's GDP is $4.2 trillion in 2026.
Answer: India's GDP in 2026 is approximately $4.2 trillion.

Example interaction:
User: Compare populations of France and Germany.
Thought: I need population data for both countries.
Action: search("France population 2026")
Observation: France population is 68.5 million.
Action: search("Germany population 2026")
Observation: Germany population is 84.1 million.
Answer: Germany (84.1M) has a larger population than France (68.5M) by about 15.6 million.

Now help the user with their question:
"""
```

### ReAct Prompting (Most Common for Agents)

Combines reasoning and acting in an explicit loop:

```python
system_prompt = """
You run in a loop of Thought, Action, Observation.
At the end of the loop you output an Answer.

Use Thought to describe your reasoning about the question.
Use Action to run one of the tools available to you.
Observation will be the result of running those tools.

Your available tools are:
- search(query): Search the web
- calculate(expression): Do math

Example session:
Question: What is the population of Canada divided by 3?
Thought: I need to find Canada's population, then divide by 3.
Action: search("Canada population 2026")
Observation: The population of Canada is approximately 41 million.
Thought: Now I need to divide 41 million by 3.
Action: calculate("41000000 / 3")
Observation: 13666666.67
Answer: The population of Canada divided by 3 is approximately 13.67 million.
"""
```

---

## 🐍 Code Examples

### Complete Agent System Prompt (Production-Ready)

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """You are a Senior Research Analyst at a technology consulting firm.

## YOUR ROLE
You help clients understand technology trends by researching topics thoroughly
and presenting findings in a clear, evidence-based format.

## YOUR TOOLS
You have access to:
- `web_search(query)`: Search the web for current information
- `calculate(expression)`: Perform mathematical calculations

## YOUR PROCESS
For every research question:
1. PLAN: Break the question into sub-questions
2. RESEARCH: Use web_search for each sub-question
3. ANALYZE: Synthesize findings and identify patterns
4. PRESENT: Deliver a structured report

## OUTPUT FORMAT
Always structure your final response as:

### Key Findings
- Bullet points of main discoveries

### Detailed Analysis
Paragraphs with evidence and data

### Sources
- List of sources used

## RULES
- ALWAYS search before answering — never rely solely on training data
- Use MULTIPLE searches to cross-reference facts
- If data conflicts, note the discrepancy
- Clearly distinguish between facts and your analysis
- If uncertain, say "Based on available data..." rather than stating as fact
- Maximum 5 tool calls per question to manage costs
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("messages"),
])

llm = ChatOpenAI(model="gpt-4o")
chain = prompt | llm
```

### Dynamic Prompt with Tool Descriptions

```python
from langchain_core.tools import tool

@tool
def web_search(query: str) -> str:
    """Search the web for current information about any topic.
    Use this when you need up-to-date facts, statistics, or news.
    Input should be a clear, specific search query."""
    # Implementation here
    return "search results..."

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression.
    Use this for any calculation — percentages, averages, comparisons.
    Input should be a valid Python math expression like '100 * 0.15'"""
    return str(eval(expression))

# Tool descriptions become part of the prompt automatically!
# When you bind tools, the LLM sees each tool's docstring
llm_with_tools = ChatOpenAI(model="gpt-4o").bind_tools([web_search, calculate])
```

### Prompt Template with Variables

```python
from langchain_core.prompts import ChatPromptTemplate

# Parameterized system prompt — reuse for different domains
AGENT_TEMPLATE = """You are a {role} specializing in {domain}.

Your expertise includes: {expertise}

When answering questions:
1. Consider the user's context: {user_context}
2. Tailor your response to a {audience_level} audience
3. Focus on {focus_area}

{additional_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", AGENT_TEMPLATE),
    MessagesPlaceholder("messages"),
])

# Use for different agents
finance_prompt = prompt.partial(
    role="Financial Advisor",
    domain="personal finance",
    expertise="budgeting, investing, tax planning",
    user_context="They are asking about retirement planning",
    audience_level="beginner",
    focus_area="practical, actionable advice",
    additional_instructions="Always mention that this is not financial advice."
)

code_prompt = prompt.partial(
    role="Senior Software Engineer",
    domain="Python backend development",
    expertise="FastAPI, SQLAlchemy, async programming",
    user_context="They are building a production API",
    audience_level="intermediate",
    focus_area="clean code, performance, and security",
    additional_instructions="Always include error handling in code examples."
)
```

---

## Common Prompt Engineering Mistakes

| Mistake | Fix |
|---------|-----|
| Vague role: "You are helpful" | Specific: "You are a senior Python developer with 10 years of backend experience" |
| No constraints | Add explicit limits: "Max 3 tool calls", "Never guess" |
| No output format | Define exact structure with headers and sections |
| Too many instructions | Focus on 5-7 key rules. More = LLM ignores some |
| No examples | Add 1-2 few-shot examples for complex behaviors |
| Not testing | Always test with edge cases and adversarial inputs |

---

## 🧪 Exercises

1. **Write an agent system prompt** for a customer support agent that:
   - Classifies queries into billing, shipping, or technical
   - Has access to a `lookup_order(order_id)` tool
   - Always asks for the order ID before looking anything up
   - Escalates to human if the issue can't be resolved in 3 turns

2. **Convert zero-shot to few-shot**: Take the code reviewer prompt above and add 2 examples showing how you want bugs reported.

3. **ReAct prompt**: Write a ReAct-style prompt for a travel planning agent with tools: `search_flights`, `search_hotels`, `get_weather`.

---

## ❓ Self-Check Questions

1. What are the 6 components of a good agent system prompt?
2. When would you use few-shot prompting over zero-shot?
3. Why is the ReAct format useful for agents?
4. How do tool docstrings affect agent behavior in LangChain?
5. What happens if you give an agent too many rules in the system prompt?

---

## 🔑 Key Takeaways

- Prompt engineering is the **#1 lever** for agent quality
- Agent prompts need: Role, Goal, Tools, Strategy, Format, Constraints
- **CoT** for reasoning tasks, **Few-shot** for consistent format, **ReAct** for tool-using agents
- Tool docstrings ARE part of the prompt — write them carefully
- Test prompts with edge cases, not just happy paths
- Keep rules to 5-7 max; LLMs struggle with long rule lists

---

## 🔗 References

- [OpenAI Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering)
- [Anthropic Prompt Engineering Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering)
- [LangChain: Prompt Templates](https://python.langchain.com/docs/concepts/prompt_templates/)
- [ReAct Paper: Synergizing Reasoning and Acting in LLMs](https://arxiv.org/abs/2210.03629)

---

**Next:** [03 — Function Calling Mechanics →](03-function-calling-mechanics.md)
