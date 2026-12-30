# Hieros

A small hierarchical multi-agent system where work has to pass checks before it counts as done.

A supervisor breaks the goal into tasks and specialist agents carry them out. Each result must pass checks in code and then a separate critic.

> Status: alpha (0.1). The offline demos use scripted model replies and prove the machinery, not model quality.

## Architecture

```mermaid
flowchart TD
    G[Goal] --> S[Supervisor: plan / replan]
    S --> K[Kernel: schedule DAG, retry, escalate]
    K --> W[Specialists: testing, code, research, writer]
    W --> C[Deterministic checks]
    C -- fail --> K
    C -- pass --> V[Critic]
    V -- reject --> K
    V -- accept --> B[(Blackboard)]
    B --> R[Goal review] --> M[(Long-term memory)]
    W & V & S --> MR[Model router + cost governor]
    K & MR --> T[(Trace: metrics and replay)]
```

| OS idea | Hieros |
|---|---|
| Process | `Task` |
| Scheduler | `Orchestrator` |
| IPC | `Blackboard` |
| Resource quota | `CostGovernor` |
| System log | `Tracer` |

## Quick start

Python 3.11+.

```bash
pip install -e .
python examples/software_engineering.py   # offline, no API key
python examples/research_report.py        # offline
python evals/run_eval.py
python -m unittest discover -s tests
```

With real models (costs money):

```bash
pip install -e ".[all]"
export ANTHROPIC_API_KEY=...   # and/or OPENAI_API_KEY
python examples/research_report.py --live
python examples/software_engineering.py --live --allow-exec   # inside a container
hieros run "your goal" --sources docs/ --budget 0.50
hieros metrics traces/last.jsonl
hieros replay traces/last.jsonl --sources docs/
```

## The two examples

- **Software engineering:** the testing agent writes tests, the code agent's first attempt fails them for real, the retry passes.
- **Research report:** one research agent fabricates a quote, the grounding check catches it, and the writer can cite only verified sources.

## Reliability rules

1. The code author never writes its own tests.
2. Hard checks run first. The critic cannot overrule a failure.
3. The critic sees the work and evidence, never the author's reasoning, and prefers another provider.
4. Code cannot be verified without execution, so it fails closed.
5. A replan cannot drop the kind of work that failed.
6. Budget is reserved before each call, so parallel agents cannot jointly overspend (to the accuracy of the token estimate).
7. Memory is written only after verified success.

## Evaluation

Per run: success, first-pass rate, check and critic rejections, ungrounded citations, replans, calls, tokens, cost, wall time.

`evals/run_eval.py` also grades with **hidden tests** and reports the **false-accept rate**. The offline suite includes a deliberate false accept (weak generated tests), because verification is only as good as its checks.

## Add an agent

```python
class SecurityAgent(Agent):
    name = "security"
    description = "Reviews upstream code for vulnerabilities."
    system_prompt = "You audit Python code. " + SAFETY
    output_model = SecurityReport          # any Pydantic model
    requires = ("code",)

system.agents[SecurityAgent.name] = SecurityAgent()   # the supervisor now sees it
```

Override `check()` with a deterministic verifier wherever possible.

## Add a model provider

Implement `async complete(model, request) -> LLMResponse`, then pass `ModelSpec` rows to `ModelRouter(catalog=...)`. `OpenAICompatibleProvider` targets local servers such as Ollama or vLLM. Prices in `llm/catalog.py` are list prices as of December 2026; verify them.

## Security

- Generated code runs in a subprocess with a timeout, resource limits and no inherited environment variables. **This is not a sandbox against hostile code**: it can still read files and use the network. Use a container or VM.
- Traces contain full prompts and responses. Do not commit them.
- Prompts tell agents to treat documents as data, which reduces but does not remove prompt-injection risk.

## Limitations and roadmap

- Container-based executor
- Semantic embeddings (the default memory is lexical)
- Claim-entailment checks (quotes are verified; whether they support a claim is left to the critic)
- Editing existing repositories, not only new flat modules
- Resume from checkpoint; OpenTelemetry export
- A real benchmark comparing single agent, critic only, and full verification

See [docs/architecture.md](docs/architecture.md) for design decisions.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
