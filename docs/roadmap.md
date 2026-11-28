# Roadmap

[← Docs index](README.md)

- [x] Re-fit model skills from logged outcomes (`cmd/refit`: check results, user feedback; retries reported as
      reliability). → [Re-fitting skills](refit.md)
- [x] Check-and-escalate for non-streaming or background requests (a Jev yes/no on the answer).
      → [Check and escalate](check-and-escalate.md)
- [x] Laya sidecar (Python, MPS). → [Laya sidecar](laya-sidecar.md)
- [x] Optional fixed-length padding for Laya inputs (`--pad-buckets`, off by default: measured no steady-state
      latency gain on torch 2.14 / macOS 26 MPS; opt in and re-measure on other hardware).
- [ ] ~~Fine-tune Laya on logged Jev decisions~~: blocked, because TypeSafe's terms
      ([MCA §2.3(b)](https://typesafe.ai/legal/mca)) forbid distilling Jev. Alternative: fine-tune on our own labels
      (bench gold labels, check/feedback outcomes).
- [x] Benchmark other open decision models (Laya typed-decisions, Von 1.3, Kev-0.8B, Kev-4B, Clef-flash, VegaML 0.8B, Jev 1.14, LiquidAI d1) and per-provider confidence
      `temperature`. → [Other decision models](benchmark.md#other-decision-models)
- [ ] Fine-tune an open model on our own labels. Laya (`laya-train`, 0.3.28+) and Kev (`kev-finetune`) now ship a
      fine-tuning path; VegaML fits per-question heads from ~40 labelled prompts with no training run (held-out
      gold-route match 17.5% → 39%, see [VegaML](benchmark.md#vegaml)). The bench shows complexity and risk, not topic, are what the open models get wrong, so
      label those first. Needs a held-out set larger than the 80 bench prompts.
- [x] Anthropic Messages API endpoint, so Claude Code-style clients can use the gateway.
      → [Anthropic Messages API](anthropic-messages.md)
- [x] MCP server exposing `route` / `delegate` to agents. → [Claude Code & MCP](claude-code-mcp.md)
- [x] Dashboard over `decisions.jsonl` (cost per model, agreement, escalations). → [Dashboard](observability.md)
- [ ] Benchmarks started on 2026-11-28 and not finished: Kev-4B in 4-bit MLX, VegaML 0.20 few-shot heads, and OVHcloud's
      Olala mini (a chat model, read through option logits) as a separate "generative model" section on the same prompts.
