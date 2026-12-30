# Design decisions

**Custom kernel instead of LangGraph.** The control flow is a DAG with retries, budgets and one replan. Owning it keeps the dependency surface at Pydantic and makes every transition traceable. The cost: no built-in checkpointing or streaming. If you need durable, long-running workflows, a graph or workflow engine is the better base.

**Plans are validated, not trusted.** Unknown agents, cycles and missing required roles are rejected before anything runs.

**Wave scheduling.** Ready tasks run concurrently; the next wave waits for the whole wave. Simple and predictable, at some latency cost.

**Escalation.** Each retry moves up one model tier. Below 25% remaining budget, premium models are excluded; an unaffordable call falls to a cheaper tier.

**Replay.** Model replies are keyed by a hash of role, task and prompt. Deterministic checks execute again, so changed code or environment shows up as divergence instead of a silently wrong result. Sandbox output is normalised to keep prompts stable.

**Scoped context.** Agents see their direct dependencies, not the whole blackboard.

**Module boundaries.** `agents` decide what to produce and how to check it, `kernel` decides when and how often, `llm` decides which model. Keep it that way.
