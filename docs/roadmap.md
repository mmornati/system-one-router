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
- [x] Benchmark other open decision models (Laya typed-decisions, Von 1.3, Kev-0.8B, Kev-4B, Clef-flash, VegaML 0.8B and 0.20, Jev 1.14, LiquidAI d1, Kev-4B 4-bit MLX), chat models read as decision models (Olala mini, Qwen3.5-4B) and per-provider confidence
      `temperature`. → [Other decision models](benchmark.md#other-decision-models)
- [x] Benchmark the hosted decision models on OpenRouter (25 of them, any slug works in `cmd/bench`), with controls
      ("always X", same models shuffled), a fitted temperature per provider, an option-order check and a second
      prompt set of 138 prompts. Also Laya 0.6.0, VegaML 0.20.8, GLiNER2.5-Decide, Strands Decider 2B and d1-Omni-2B.
      → [December 2026](benchmark.md#december-2026-hosted-decision-models-controls-a-second-prompt-set)
- [x] Six more hosted decision models on both prompt sets (Jev 1.16, `liquid/d1.3`, `gemini-decision-2`,
      `clef-2`, `drex-max-v2`, `nemotron-3.5-decision-8b`). → [2026-12-29](benchmark.md#2026-12-29-six-more-hosted-models)
- [ ] Move the pinned decision model from Jev 1.13 to 1.16 (better topic and complexity at half the price per
      decision; risk no better). Re-check `risk_offset` when doing so.
- [ ] Measure the eight hosted decision models still not run (listed under
      [2026-12-29](benchmark.md#2026-12-29-six-more-hosted-models)), Laya 0.7.1 (`score` from the vega engine is now
      the expected level, the most likely one moved to `level`) and Fastino's GLiDE 0.8B / 2B.
- [x] Price tiers for long prompts, `reasoning_effort: none` on trivial prompts and `min_reasoning_effort`, after
      measuring what cheap models spend on thinking (`bench/reasoning-check.ts`).
- [ ] Decide whether `liquid/d1.3-ultra` (T=0.33) replaces Jev as the default decision model. It leads on both
      prompt sets at half the price per decision, but it under-provisions more often; run it as `decision.shadow`
      first and compare on real traffic.
- [ ] Time-of-day prices. `deepseek/deepseek-v4.1-flash-1017` costs twice its base price on weekdays at 01:00–04:00
      and 06:00–10:00 UTC (`pricing.overrides` with `utc_days` / `utc_start` / `utc_end`). The gateway reads the base
      price only, so it under-estimates that model during those hours.
- [ ] Have a second person review the labels of `bench/heldout.json` (a first draft), then use it as the held-out
      set for the fine-tuning item below.
- [ ] Fine-tune an open model on our own labels. Laya (`laya-train`, 0.3.28+) and Kev (`kev-finetune`) now ship a
      fine-tuning path; VegaML fits per-question heads from ~40 labelled prompts with no training run (held-out
      gold-route match 17.5% → 39%, see [VegaML](benchmark.md#vegaml)). The bench shows complexity and risk, not topic, are what the open models get wrong, so
      label those first. Needs a held-out set larger than the 80 bench prompts.
- [x] Anthropic Messages API endpoint, so Claude Code-style clients can use the gateway.
      → [Anthropic Messages API](anthropic-messages.md)
- [x] MCP server exposing `route` / `delegate` to agents. → [Claude Code & MCP](claude-code-mcp.md)
- [x] Dashboard over `decisions.jsonl` (cost per model, agreement, escalations). → [Dashboard](observability.md)
