# 04 — Structured Outputs

## 📖 Concept

LLMs generate text. But in production, you need **reliable JSON, Pydantic models, enums, and typed data** — not free-form text. Structured outputs solve this.

### The Problem

```
You: "Extract the name and age from: 'John is 30 years old'"

LLM (unstructured): "The name is John and the age is 30."     ← Can't parse this reliably
LLM (structured):   {"name": "John", "age": 30}               ← Parseable, typed, reliable
```

### Three Approaches

```
┌─────────────────────────────────────────────────────────┐
│                  Structured Output Methods                │
├──────────────────┬──────────────────┬───────────────────┤
│  1. Prompt-based │ 2. LangChain     │ 3. Instructor     │
│  "Return JSON"   │ with_structured_ │    Library         │
│                  │ output()         │                    │
│  ⚠️ Unreliable   │  ✅ Recommended   │  ✅ Alternative    │
│  LLM may not     │  Uses provider's │  Pydantic-first   │
│  comply          │  native support  │  approach          │
└──────────────────┴──────────────────┴───────────────────┘
```

---

## Method 1: Prompt-Based (Don't Do This in Production)

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
response = llm.invoke(
    "Extract name and age from 'John is 30'. Return as JSON: {\"name\": ..., \"age\": ...}"
)
print(response.content)
# Sometimes: {"name": "John", "age": 30}
# Sometimes: Here's the extracted data: {"name": "John", "age": 30}
# Sometimes: ```json\n{"name": "John", "age": 30}\n```
```

**Problem:** Output is inconsistent. Sometimes includes markdown, extra text, or wrong format. You'd need fragile parsing logic.

---

## Method 2: LangChain `with_structured_output()` (Recommended)

### Basic Usage with Pydantic

```python
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Define your output schema
class Person(BaseModel):
    """Extracted person information."""
    name: str = Field(description="The person's full name")
    age: int = Field(description="The person's age in years")
    occupation: str | None = Field(default=None, description="Their job, if mentioned")

llm = ChatOpenAI(model="gpt-4o-mini")

# Bind the schema — LLM MUST return this structure
structured_llm = llm.with_structured_output(Person)

result = structured_llm.invoke("John Smith is a 30-year-old software engineer.")

print(type(result))    # <class 'Person'>
print(result.name)     # "John Smith"
print(result.age)      # 30
print(result.occupation)  # "software engineer"
```

### Complex Nested Schemas

```python
from pydantic import BaseModel, Field
from enum import Enum

class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"

class Entity(BaseModel):
    """A named entity found in the text."""
    name: str = Field(description="The entity name")
    type: str = Field(description="Entity type: PERSON, ORG, LOCATION, PRODUCT")

class ReviewAnalysis(BaseModel):
    """Structured analysis of a product review."""
    sentiment: Sentiment = Field(description="Overall sentiment of the review")
    score: float = Field(description="Sentiment score from 0.0 to 1.0", ge=0.0, le=1.0)
    key_points: list[str] = Field(description="Main points made in the review")
    entities: list[Entity] = Field(description="Named entities found in the review")
    recommendation: bool = Field(description="Whether the reviewer recommends the product")

llm = ChatOpenAI(model="gpt-4o").with_structured_output(ReviewAnalysis)

review = """
I bought the iPhone 16 Pro from Apple Store in San Francisco.
The camera is incredible — best I've ever used! Battery life is great too.
The only downside is the price. Overall, I'd definitely recommend it to anyone
looking for a premium phone.
"""

result = llm.invoke(f"Analyze this review:\n{review}")
print(result.sentiment)       # Sentiment.POSITIVE
print(result.score)           # 0.85
print(result.key_points)      # ["Incredible camera", "Great battery life", "High price"]
print(result.entities[0])     # Entity(name="iPhone 16 Pro", type="PRODUCT")
print(result.recommendation)  # True
```

### Using TypedDict (Lighter Weight)

```python
from typing import TypedDict, Optional

class Person(TypedDict):
    name: str
    age: int
    occupation: Optional[str]

llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(Person)
result = llm.invoke("John is 30 and works as a teacher.")
print(result)  # {"name": "John", "age": 30, "occupation": "teacher"}
print(type(result))  # <class 'dict'>
```

### With Enums for Classification

```python
from pydantic import BaseModel, Field
from enum import Enum

class TicketCategory(str, Enum):
    BILLING = "billing"
    SHIPPING = "shipping"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    OTHER = "other"

class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"

class SupportTicket(BaseModel):
    """Classified support ticket."""
    category: TicketCategory
    priority: TicketPriority
    summary: str = Field(description="One-line summary of the issue")
    requires_human: bool = Field(description="Whether this needs human intervention")

classifier = ChatOpenAI(model="gpt-4o-mini").with_structured_output(SupportTicket)

ticket = classifier.invoke("I was charged $500 twice on my credit card and I need a refund NOW!")
print(ticket.category)        # TicketCategory.BILLING
print(ticket.priority)        # TicketPriority.URGENT
print(ticket.requires_human)  # True
```

---

## Method 3: Instructor Library

[Instructor](https://github.com/jxnl/instructor) is a Pydantic-first library that patches LLM clients directly:

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, Field

# Patch the OpenAI client
client = instructor.from_openai(OpenAI())

class Person(BaseModel):
    name: str
    age: int

# Use like normal, but get Pydantic objects back
person = client.chat.completions.create(
    model="gpt-4o-mini",
    response_model=Person,
    messages=[
        {"role": "user", "content": "John is 30 years old."}
    ]
)

print(person.name)  # "John"
print(person.age)   # 30
```

### Instructor with Anthropic

```python
import instructor
from anthropic import Anthropic

client = instructor.from_anthropic(Anthropic())

person = client.chat.completions.create(
    model="claude-sonnet-4-20250514",
    response_model=Person,
    messages=[
        {"role": "user", "content": "John is 30 years old."}
    ]
)
```

### Instructor with Validation & Retries

```python
from pydantic import BaseModel, Field, field_validator

class UserProfile(BaseModel):
    name: str
    email: str
    age: int = Field(ge=0, le=150)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v):
        if "@" not in v:
            raise ValueError("Invalid email format")
        return v

# Instructor automatically retries if validation fails!
profile = client.chat.completions.create(
    model="gpt-4o-mini",
    response_model=UserProfile,
    max_retries=3,  # Retry up to 3 times if Pydantic validation fails
    messages=[
        {"role": "user", "content": "Name: John, email: john@example.com, age: 30"}
    ]
)
```

---

## LangChain vs Instructor: When to Use Which

| Feature | LangChain `with_structured_output()` | Instructor |
|---------|---------------------------------------|------------|
| Integration | Part of LangChain ecosystem | Standalone library |
| Provider support | All LangChain-supported providers | OpenAI, Anthropic, Google, Ollama |
| Validation retries | Manual implementation | Built-in `max_retries` |
| Use with agents | Natural fit (same ecosystem) | Extra wiring needed |
| Streaming | Supported | Supported |
| Best for | Agent systems using LangChain/LangGraph | Standalone extraction tasks |

**Rule of thumb:** If you're using LangChain/LangGraph → use `with_structured_output()`. If you're building a standalone extraction pipeline → consider Instructor.

---

## 🧪 Exercises

1. **Product Extraction**: Create a Pydantic model for extracting product information (name, price, category, features list, rating) from product descriptions. Test with 3 different products.

2. **Multi-label Classification**: Build a structured output that classifies a news article into multiple categories (politics, sports, tech, etc.) using `list[Category]`.

3. **Instructor Retries**: Use Instructor with a strict Pydantic model that validates email format and phone numbers. Test with messy input and verify the retry mechanism works.

---

## ❓ Self-Check Questions

1. Why is prompt-based JSON extraction unreliable?
2. What's the difference between `with_structured_output(Person)` using Pydantic vs TypedDict?
3. When would you use `tool_choice="required"` vs `with_structured_output()`?
4. How does Instructor handle Pydantic validation failures?
5. Can structured outputs work with streaming?

---

## 🔑 Key Takeaways

- **Never parse LLM text output** for production data extraction — use structured outputs
- **`with_structured_output()`** is the LangChain standard — uses provider-native features
- **Pydantic models** give you types, validation, enums, nested objects, and documentation
- **Instructor** is great for standalone extraction with built-in retry logic
- **Field descriptions** help the LLM understand what each field means — always include them
- **Validation** catches errors at the schema level — use `ge`, `le`, `enum`, validators

---

## 🔗 References

- [LangChain: Structured Output](https://python.langchain.com/docs/concepts/structured_outputs/)
- [Instructor Library](https://github.com/jxnl/instructor)
- [OpenAI: Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)
- [Pydantic V2 Docs](https://docs.pydantic.dev/latest/)

---

**Next:** [05 — LangChain Fundamentals →](05-langchain-fundamentals.md)
