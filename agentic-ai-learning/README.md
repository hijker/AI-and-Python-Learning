# Agentic AI Mastery — Complete Learning Path

> *"The expensive mistake is jumping to complex patterns prematurely. Start simple. Add complexity only when you encounter clear limitations."*

---

## Prerequisites

- Python 3.10+
- Basic understanding of LLMs (what they are, how prompting works)
- API keys for at least one provider (OpenAI / Anthropic / Google)

### Quick Setup

```bash
pip install langchain langchain-openai langchain-anthropic langchain-google-genai langgraph langsmith pydantic instructor
```

```bash
# Set your API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AI..."
```

---

## Study Roadmap (8-10 Weeks)

### Phase 1: Foundations (Week 1-2)
> *Understand the building blocks before building systems*

- [ ] [01 — Agents vs Chains vs Workflows](01-foundations/01-agents-vs-chains.md)
- [ ] [02 — Prompt Engineering for Agents](01-foundations/02-prompt-engineering-for-agents.md)
- [ ] [03 — Function Calling Mechanics](01-foundations/03-function-calling-mechanics.md)
- [ ] [04 — Structured Outputs](01-foundations/04-structured-outputs.md)
- [ ] [05 — LangChain Fundamentals](01-foundations/05-langchain-fundamentals.md)
- [ ] [06 — LangGraph Fundamentals](01-foundations/06-langgraph-fundamentals.md)

### Phase 2: Agentic Design Patterns (Week 3-5)
> *The 11 patterns every agent engineer must know*

- [ ] [01 — ReAct Pattern](02-patterns/01-react-pattern.md) ⭐ Start Here
- [ ] [02 — Tool Use & MCP](02-patterns/02-tool-use-and-mcp.md)
- [ ] [03 — Reflection / Self-Critique](02-patterns/03-reflection-self-critique.md)
- [ ] [04 — Routing & Intent Dispatch](02-patterns/04-routing-intent-dispatch.md)
- [ ] [05 — Parallelization](02-patterns/05-parallelization.md)
- [ ] [06 — Planning Pattern](02-patterns/06-planning-pattern.md)
- [ ] [07 — Orchestrator-Worker](02-patterns/07-orchestrator-worker.md) ⭐ Deep Dive
- [ ] [08 — Orchestrator-Executor](02-patterns/08-orchestrator-executor.md) ⭐ Deep Dive
- [ ] [09 — Evaluator-Optimizer](02-patterns/09-evaluator-optimizer.md)
- [ ] [10 — Multi-Agent Collaboration](02-patterns/10-multi-agent-collaboration.md)
- [ ] [11 — Advanced Patterns](02-patterns/11-advanced-patterns.md)

### Phase 3: Evals & Model Selection (Week 6)
> *Test all models → Pick based on Speed, Intelligence, Cost*

- [ ] [01 — Evaluation Procedure](03-evals-and-model-selection/01-eval-procedure.md)
- [ ] [02 — Speed, Intelligence & Cost](03-evals-and-model-selection/02-speed-intelligence-cost.md)
- [ ] [03 — Build Your Eval Pipeline](03-evals-and-model-selection/03-build-eval-pipeline.md)
- [ ] [04 — Cost Optimization Strategies](03-evals-and-model-selection/04-cost-optimization.md)

### Phase 4: Production (Week 7-8)
> *Ship agents that don't break*

- [ ] [01 — Guardrails & Safety](04-production/01-guardrails-and-safety.md)
- [ ] [02 — Error Handling & Fallbacks](04-production/02-error-handling-fallbacks.md)
- [ ] [03 — Observability & Tracing](04-production/03-observability-tracing.md)
- [ ] [04 — Memory & State Management](04-production/04-memory-and-state.md)
- [ ] [05 — Other Frameworks](04-production/05-other-frameworks.md)

### Phase 5: Capstone Projects (Week 9-10)
> *Build real systems combining multiple patterns*

- [ ] [Project 1 — Research Agent](05-projects/project-1-research-agent.md)
- [ ] [Project 2 — Code Review Agent](05-projects/project-2-code-review-agent.md)
- [ ] [Project 3 — Eval Pipeline](05-projects/project-3-eval-pipeline.md)

---

## How to Use This Material

1. **Study in order** — Each phase builds on the previous one
2. **Run the code** — Every file has copy-paste ready Python examples
3. **Do the exercises** — They reinforce the concepts
4. **Check yourself** — Answer the self-check questions before moving on
5. **Build the projects** — Phase 5 ties everything together

---

## Key Resources

| Resource | Link |
|----------|------|
| LangChain Docs | https://docs.langchain.com |
| LangGraph Docs | https://langchain-ai.github.io/langgraph/ |
| LangSmith | https://smith.langchain.com |
| Artificial Analysis | https://artificialanalysis.ai/leaderboards/models |
| 29 Agentic Patterns (GitHub) | https://github.com/zeljkoavramovic/agentic-design-patterns |
| Google Cloud Agentic Patterns | https://cloud.google.com/architecture/choose-design-pattern-agentic-ai-system |

---

**Total: 30 files | ~8-10 weeks | 2-3 hours/day**

*Check off items as you complete them. Happy building!*
