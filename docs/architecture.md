# MarketPulse Architecture

```mermaid
flowchart LR
    U[User] --> F[HTML / JS Frontend]
    F -->|POST /api/research or /stream| A[FastAPI Backend]
    A -->|Isolated AgentState| G[LangGraph Workflow]

    G --> P[Node A: Planner · Gemini]
    P --> X[Node B: Executor · Gemini Tool Choice]

    X --> T{Selected Tool}
    T -->|search| S[Tavily Web Search]
    T -->|fetch| W[Webpage Fetcher · HTTPX + BS4]
    T -->|calculator| C[Safe AST Calculator]

    S --> E[Node C: Evaluator · Gemini]
    W --> E
    C --> E

    X -->|Tool Error / Timeout| R[Node D: Recovery · Gemini]
    R -->|Retry within limit| X
    R -->|Retries exhausted| Q[Node E: Report Generator · Gemini]

    E -->|Need more evidence & budget remains| X
    E -->|Sufficient or budget reached| Q

    Q -->|Validated ResearchReport| A
    A -->|SSE Events & Report| F
```

## Notes
- Each request creates a fresh `AgentState` dictionary; no mutable state is shared across runs.
- Default safety limits are `MAX_TOOL_CALLS=10` and `MAX_RETRIES=3`, backed by LangGraph's `recursion_limit`.
- Retrieved webpage text is treated as untrusted evidence, and `fetch` only accepts URLs previously discovered by search.
