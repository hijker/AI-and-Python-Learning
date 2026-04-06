# Project 2 — Code Review Agent

## 🎯 Goal

Build a **Code Review Agent** that takes code as input, routes it to specialized reviewers (security, performance, style), runs them in parallel, and produces a unified review report — using **Routing + Parallelization + Evaluator-Optimizer** patterns.

---

## Architecture

```
┌────────────────────────────────────────────────────────┐
│                  Code Review Agent                       │
│                                                          │
│  ┌──────────────┐                                       │
│  │  CODE INPUT   │                                       │
│  └──────┬───────┘                                       │
│         │                                                │
│  ┌──────▼───────┐                                       │
│  │  CLASSIFIER   │  Detect language + complexity         │
│  └──────┬───────┘                                       │
│         │                                                │
│         │  Fan-Out (Parallel)                            │
│  ┌──────┼───────────────────┐                           │
│  │      │                   │                            │
│  ▼      ▼                   ▼                            │
│ ┌────┐ ┌──────────┐ ┌───────────┐                      │
│ │Bugs│ │Performance│ │Security   │                      │
│ │    │ │Reviewer   │ │Reviewer   │                      │
│ └─┬──┘ └────┬─────┘ └─────┬─────┘                      │
│   │         │              │                             │
│   └─────────┴──────────────┘                             │
│              │  Fan-In                                   │
│   ┌──────────▼──────────┐                               │
│   │  SYNTHESIZER         │                               │
│   │  Combine all reviews │                               │
│   └──────────┬──────────┘                               │
│              │                                           │
│   ┌──────────▼──────────┐                               │
│   │  EVALUATOR           │                               │
│   │  Score: Is the code  │──── Score < 7 ──▶ Suggest    │
│   │  production-ready?   │                    fixes      │
│   └──────────┬──────────┘                               │
│              │ Score >= 7                                 │
│              ▼                                           │
│   ┌──────────────────┐                                  │
│   │  FINAL REVIEW     │                                  │
│   └──────────────────┘                                  │
│                                                          │
│  Patterns Used:                                          │
│    ⭐ Routing (language detection)                       │
│    ⭐ Parallelization (3 reviewers at once)              │
│    ⭐ Evaluator-Optimizer (score + improve)              │
└────────────────────────────────────────────────────────┘
```

---

## Starter Code

```python
"""
Code Review Agent — Capstone Project 2
========================================
Patterns: Routing + Parallelization + Evaluator-Optimizer

Run: python code_review_agent.py
Requires: pip install langgraph langchain langchain-openai
"""

from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# ============================================================
# 1. SCHEMAS
# ============================================================

class CodeInfo(BaseModel):
    language: str = Field(description="Programming language")
    complexity: str = Field(description="low, medium, or high")
    has_security_concerns: bool = Field(description="Contains auth, DB, file ops, or network?")

class ReviewFinding(BaseModel):
    severity: str = Field(description="critical, warning, or info")
    line_hint: str = Field(description="Approximate location in code")
    issue: str = Field(description="Description of the issue")
    suggestion: str = Field(description="How to fix it")

class ReviewReport(BaseModel):
    findings: list[ReviewFinding]
    summary: str

class QualityScore(BaseModel):
    bugs_score: int = Field(ge=1, le=10, description="Bug-free score")
    security_score: int = Field(ge=1, le=10, description="Security score")
    performance_score: int = Field(ge=1, le=10, description="Performance score")
    style_score: int = Field(ge=1, le=10, description="Code quality/style score")
    overall: int = Field(ge=1, le=10, description="Overall score")
    production_ready: bool
    fix_suggestions: list[str] = Field(default=[])

# ============================================================
# 2. STATE
# ============================================================

class ReviewState(TypedDict):
    code: str
    language: str
    complexity: str
    bug_review: str
    performance_review: str
    security_review: str
    combined_review: str
    quality_score: dict
    final_report: str

# ============================================================
# 3. LLMs
# ============================================================

classifier_llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(CodeInfo)
review_llm = ChatOpenAI(model="gpt-4o", temperature=0)
scorer_llm = ChatOpenAI(model="gpt-4o").with_structured_output(QualityScore)

# ============================================================
# 4. NODES
# ============================================================

def classify_code(state: ReviewState) -> dict:
    """Detect language, complexity, and security concerns."""
    info = classifier_llm.invoke([
        ("system", "Analyze this code. Identify language, complexity, and security concerns."),
        ("human", state["code"])
    ])
    return {"language": info.language, "complexity": info.complexity}

# --- Parallel Reviewers ---

def bug_reviewer(state: ReviewState) -> dict:
    """Check for bugs, logic errors, and edge cases."""
    response = review_llm.invoke([
        ("system", f"""You are a senior {state['language']} developer specializing in bug detection.
Review this code for:
1. Logic errors and off-by-one mistakes
2. Null/undefined handling
3. Edge cases not covered
4. Type errors
5. Resource leaks (unclosed files, connections)

For each issue found, provide: severity (critical/warning/info), location, description, and fix."""),
        ("human", state["code"])
    ])
    return {"bug_review": response.content}

def performance_reviewer(state: ReviewState) -> dict:
    """Check for performance issues."""
    response = review_llm.invoke([
        ("system", f"""You are a performance engineer specializing in {state['language']}.
Review this code for:
1. Unnecessary loops or nested iterations (O(n²) when O(n) is possible)
2. Memory inefficiency (large copies, unused allocations)
3. Missing caching opportunities
4. Blocking operations that could be async
5. Database N+1 query patterns

For each issue, estimate impact: high/medium/low."""),
        ("human", state["code"])
    ])
    return {"performance_review": response.content}

def security_reviewer(state: ReviewState) -> dict:
    """Check for security vulnerabilities."""
    response = review_llm.invoke([
        ("system", f"""You are a security engineer specializing in {state['language']} applications.
Review this code for:
1. SQL injection vulnerabilities
2. XSS (Cross-Site Scripting)
3. Hardcoded secrets or credentials
4. Input validation gaps
5. Authentication/authorization flaws
6. Insecure data handling (PII, encryption)

Rate each finding: critical/high/medium/low severity."""),
        ("human", state["code"])
    ])
    return {"security_review": response.content}

# --- Synthesis ---

def synthesize_reviews(state: ReviewState) -> dict:
    """Combine all review findings into one report."""
    response = review_llm.invoke([
        ("system", """Combine these three code reviews into a single, organized report.
Group by severity (critical first). Remove duplicates. Add an overall summary.

Format:
## Critical Issues
## Warnings
## Suggestions
## Summary"""),
        ("human", f"""Code ({state['language']}):
```
{state['code'][:2000]}
```

BUG REVIEW:
{state['bug_review']}

PERFORMANCE REVIEW:
{state['performance_review']}

SECURITY REVIEW:
{state['security_review']}""")
    ])
    return {"combined_review": response.content}

# --- Evaluator ---

def evaluate_code(state: ReviewState) -> dict:
    """Score the code quality."""
    score = scorer_llm.invoke([
        ("system", "Score this code based on the review findings. Be honest and specific."),
        ("human", f"Code:\n```\n{state['code'][:2000]}\n```\n\nReview:\n{state['combined_review']}")
    ])
    return {"quality_score": score.model_dump()}

# --- Final Report ---

def generate_final_report(state: ReviewState) -> dict:
    """Generate the final report with score and suggestions."""
    score = state["quality_score"]
    report = f"""# Code Review Report

## Language: {state['language']} | Complexity: {state['complexity']}

## Scores
| Category    | Score |
|-------------|-------|
| Bugs        | {score.get('bugs_score', 'N/A')}/10 |
| Security    | {score.get('security_score', 'N/A')}/10 |
| Performance | {score.get('performance_score', 'N/A')}/10 |
| Style       | {score.get('style_score', 'N/A')}/10 |
| **Overall** | **{score.get('overall', 'N/A')}/10** |

## Production Ready: {'✅ Yes' if score.get('production_ready') else '❌ No'}

## Detailed Review
{state['combined_review']}

## Fix Suggestions
{chr(10).join(f'- {s}' for s in score.get('fix_suggestions', []))}
"""
    return {"final_report": report}

# ============================================================
# 5. BUILD GRAPH
# ============================================================

graph = StateGraph(ReviewState)

# Nodes
graph.add_node("classify", classify_code)
graph.add_node("bug_reviewer", bug_reviewer)
graph.add_node("performance_reviewer", performance_reviewer)
graph.add_node("security_reviewer", security_reviewer)
graph.add_node("synthesize", synthesize_reviews)
graph.add_node("evaluate", evaluate_code)
graph.add_node("report", generate_final_report)

# Edges
graph.add_edge(START, "classify")

# Fan-out: classify → 3 parallel reviewers
graph.add_edge("classify", "bug_reviewer")
graph.add_edge("classify", "performance_reviewer")
graph.add_edge("classify", "security_reviewer")

# Fan-in: all reviewers → synthesize
graph.add_edge("bug_reviewer", "synthesize")
graph.add_edge("performance_reviewer", "synthesize")
graph.add_edge("security_reviewer", "synthesize")

# Evaluate and report
graph.add_edge("synthesize", "evaluate")
graph.add_edge("evaluate", "report")
graph.add_edge("report", END)

review_agent = graph.compile()

# ============================================================
# 6. RUN
# ============================================================

if __name__ == "__main__":
    sample_code = '''
import sqlite3
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/users", methods=["GET"])
def get_users():
    query = request.args.get("search", "")
    conn = sqlite3.connect("app.db")
    cursor = conn.execute(f"SELECT * FROM users WHERE name LIKE '%{query}%'")
    users = cursor.fetchall()
    return jsonify(users)

@app.route("/login", methods=["POST"])
def login():
    username = request.json["username"]
    password = request.json["password"]
    conn = sqlite3.connect("app.db")
    cursor = conn.execute(
        f"SELECT * FROM users WHERE username='{username}' AND password='{password}'"
    )
    user = cursor.fetchone()
    if user:
        return jsonify({"token": "abc123", "user": user})
    return jsonify({"error": "Invalid credentials"}), 401
'''

    result = review_agent.invoke({
        "code": sample_code,
        "language": "",
        "complexity": "",
        "bug_review": "",
        "performance_review": "",
        "security_review": "",
        "combined_review": "",
        "quality_score": {},
        "final_report": "",
    })

    print(result["final_report"])
```

---

## Extension Ideas

| Extension | Difficulty |
|-----------|------------|
| Add a "fix" node that generates corrected code | Medium |
| Add style reviewer (PEP8, naming conventions) | Easy |
| Support multiple files (project-level review) | Hard |
| Add git diff review (only review changed lines) | Medium |
| Integrate with GitHub PRs | Hard |

---

**Next:** [Project 3 — Eval Pipeline →](project-3-eval-pipeline.md)
