# Benchmark

[← Docs index](README.md) · [Live report](https://mmornati.github.io/system-one-router/)

`cmd/bench` runs the 80 labelled prompts in `bench/cases.json` through each decision provider. Groups: core dev
work, multilingual, inputs longer than 512 tokens, tricky/ambiguous, private data. It records:

- the decision: topic + confidence, complexity, risk, private-data probability;
- the model the router would pick;
- the model the router would pick from the human labels ("gold").

**No prompt is sent to a chat model.** Output goes to `bench/results/bench-*.json` and `bench-*.html`
(`latest.html` links to the newest). `make site` copies the newest report to `site/`, which GitHub Pages publishes.

```bash
sidecar/.venv/bin/python sidecar/laya_server.py --preload &    # local Laya on :8788 (Apple GPU / MPS)
go run ./cmd/bench                                             # jev,laya,laya-multilingual,laya-auto
go run ./cmd/bench -providers jev                              # Jev only
go run ./cmd/bench -providers jev-1.13,jev-1.14                # two Jev versions side by side
go run ./cmd/bench -providers jev,laya-typed-decisions,von,kev # other open decision models (servers below)
go run ./cmd/bench -providers jev,kev -temperature kev=0.47    # with a confidence temperature
go run ./cmd/bench -providers jev,kev-4b                       # Kev-4B (server on :8794)
go run ./cmd/bench -providers jev,clef-flash                   # Clef-flash (server below)
go run ./cmd/bench -providers jev,vega                         # VegaML (sidecar below)
go run ./cmd/bench -providers jev,d1-2b -temperature d1-2b=0.67 # LiquidAI d1 (sidecar below)
go run ./cmd/bench -providers jev,kev-4b-4bit                  # Kev-4B, 4-bit MLX (wrapper below)
go run ./cmd/bench -providers jev,olala                        # a chat model read through option logits (below)
go test -race ./...
node --env-file=.env bench/jev-check.ts --baseline             # raw Jev vs an LLM router (same cases)
```

Von and Kev run as their own local servers, which speak the same `/v1/systemone` request/response shape (no
adapter needed):

```bash
uv pip install "von-sdk>=1.3.7" && von serve --host 127.0.0.1 --port 8790 --device mps --noul-decision raw
git clone https://github.com/jaredpalmer/kev && cd kev && uv sync --extra serve \
  && uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --host 127.0.0.1 --port 8791
KEV_TEMPERATURE=1.11 uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b \
  --host 127.0.0.1 --port 8794   # same checkout; 1.11 = Kev's 2.41 × our fitted 0.46 (see Kev-4B)
```

Clef-flash runs from the [`mlx-community/clef-flash-4bit`](https://huggingface.co/mlx-community/clef-flash-4bit)
conversion, which ships the joint schema head and an MLX loader with a `/v1/systemone` server. The GGUF builds and
`mlx_lm`/LM Studio load only the Qwen backbone and produce meaningless output.

```bash
uv venv -p 3.12 clef-venv && uv pip install -p clef-venv/bin/python "mlx==0.32.3" "mlx-lm>=0.32,<0.33" \
  "mlx-vlm>=0.7.4,<0.8" huggingface_hub pillow
SNAP=$(clef-venv/bin/python -c "from huggingface_hub import snapshot_download as d; \
  print(d('mlx-community/clef-flash-4bit', ignore_patterns=['__pycache__/*']))")
clef-venv/bin/python $SNAP/clef_mlx.py serve --model $SNAP --name clef-flash --port 8792 --quiet
```

VegaML has a Python API only, so `sidecar/vega_server.py` wraps it in the same `/v1/systemone` shape (`noul` ↔
`boolean`, `expected_score` → `score`; VegaML's own `abstain`, `prediction_set` and `unbound` fields are passed
through):

```bash
uv venv --python 3.12 sidecar/.venv-vega && uv pip install --python sidecar/.venv-vega/bin/python vegaml==0.8.0
sidecar/.venv-vega/bin/python sidecar/vega_server.py                      # :8793, zero-shot (mode "engine")
sidecar/.venv-vega/bin/python sidecar/vega_server.py --mode auto --fit examples.jsonl   # with fitted heads
```

LiquidAI's d1 models answer typed questions through their own `system_one()` call, so `sidecar/d1_server.py` is only
an HTTP wrapper. One sidecar serves one model; the bench provider name (`d1-2b`, `d1-3b`, `d1-600m`,
`d1-2b-mlx-4bit`) only sets the label:

```bash
uv venv --python 3.12 sidecar/.venv-d1 && uv pip install --python sidecar/.venv-d1/bin/python \
  "transformers>=5.19" torch torchvision pillow "mlx-vlm>=0.7.11"
sidecar/.venv-d1/bin/python sidecar/d1_server.py --model LiquidAI/d1-2B                 # :8795, MPS, bf16 (3.8 GB)
sidecar/.venv-d1/bin/python sidecar/d1_server.py --model LiquidAI/d1-3B --dtype fp16    # 6.2 GB
sidecar/.venv-d1/bin/python sidecar/d1_server.py --model LiquidAI/d1-omni-600M --dtype fp16
sidecar/.venv-d1/bin/python sidecar/d1_server.py --model LiquidAI/d1-2B-MLX-4bit --backend mlx   # 1.4 GB
```

Kev-4B in 4-bit MLX runs through AbstractCore. `sidecar/kev_mlx_server.py` calls its Python API, because
`abstractcore serve` needs a bearer token and a config directory:

```bash
uv venv -p 3.12 kev-mlx-venv && uv pip install -p kev-mlx-venv/bin/python "abstractcore[server]" \
  "mlx>=0.32.2,<1" "mlx-lm>=0.31.3,<1" "mlx-vlm>=0.7.1,<0.8"   # the [apple] extra failed to build here
kev-mlx-venv/bin/python sidecar/kev_mlx_server.py                # :8796, downloads 3 GB
```

Chat models are not decision models. `sidecar/gen_server.py` asks each typed question as a lettered
multiple-choice prompt and reads the next-token logits over the option letters, so there are probabilities and no
answer text is generated. Olala needs OVHcloud's mlx-engine fork (stock mlx-lm cannot load it), and its own MLX
server rejects `logprobs`, which is why the sidecar reads the logits itself:

```bash
git clone https://github.com/OVHai-LLM/mlx-engine && cd mlx-engine
uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
hf download OVHaiLLM/Olala-v1.0-mini-7A1B-MLX --include "q5e6/*" --local-dir ./olala-mlx      # 4.6 GB
PYTHONPATH=. .venv/bin/python ../sidecar/gen_server.py --model ./olala-mlx/q5e6 --name olala --register olala \
  --template-kwargs '{"reasoning_effort": "disabled"}'                                         # :8797
PYTHONPATH=. .venv/bin/python ../sidecar/gen_server.py --model mlx-community/Qwen3.5-4B-6bit --name qwen-4b-gen \
  --template-kwargs '{"enable_thinking": false}'       # bench provider: qwen-4b-gen
```

## Results

2026-10-02, 80 prompts, M4 16 GB for the local models, `laya` 0.3.24 (re-run on 0.4.2: identical decisions):

| | Jev 1.13 | Laya English | Laya multilingual | Laya auto | Laya typed-decisions | Von 1.3 | Kev-0.8B |
|---|---|---|---|---|---|---|---|
| Topic accuracy | **89%** | 59% | 45% | 56% | 71% | 70% | 81% |
| Complexity exact / within ±1 | **72%** / 100% | 45% / 99% | 39% / 90% | 45% / 99% | 41% / 92% | 55% / 94% | 42% / 98% |
| Risk exact | **61%** | 31% | 26% | 30% | 34% | 46% | 49% |
| Answers with confidence ≥ 0.8 | 84% (94% right) | 12% | 34% (52% right) | 19% | 0% | 74% (75% right) | 5% |
| Calibration error (ECE) | **0.068** | 0.171 | 0.264 | 0.140 | 0.509 | 0.226 | 0.349 |
| Route = gold route | **72%** | 20% | 24% | 21% | 12% | 48% | 22% |
| Cheaper / pricier model than gold | 3 / 19 | 3 / 61 | 10 / 51 | 4 / 59 | 0 / 70 | 15 / 27 | 4 / 58 |
| Est. model cost (gold: $1.18; always Opus: $2.40) | $1.37 | $1.74 | $1.12 | $1.64 | $2.32 | $0.99 | $1.16 |
| Decision latency p50 | 268 ms | 300 ms | 126 ms | 300 ms | 334 ms | 216 ms | 371 ms (MLX) |
| Decision cost / 1k requests | $0.04 | $0 | $0 | $0 | $0 | $0 | $0 |

### Laya 0.3.24 vs 0.3.6

The 18 releases since the first benchmark (2026-09-23) are runtime-only: MPS autocast, tokenizer reuse, length
grouping, language-routing fixes, temperature tooling. The three checkpoints' `model.safetensors` and
`rl_agent_config.json` are byte-identical. The numbers match: English 59% → 59% topic, multilingual 45% → 45%,
auto 58% → 56% (one prompt), ECE within 0.003, latency within 10 ms. The upgrade is safe and changes nothing
for routing.

### Laya 0.4.2 vs 0.3.24

2026-10-11, the same four checkpoints on `laya` 0.4.2 (eight releases). The weights on Hugging Face have not
changed since 2026-09-19, so this was a check that the runtime still gives the same answers, not a new benchmark.
It does: every topic, complexity level, risk level and topic confidence is **identical** to the 0.3.24 run, on all
80 prompts and all four checkpoints (largest confidence difference: 0.0000).

What changed upstream and why it does not reach us:

- **0.4.0 (breaking):** `laya.Router` now sends text whose language it cannot detect to the multilingual checkpoint
  instead of the English one. The sidecar does its own `laya-auto` routing with `laya.detect_language()` and does not
  use `Router`.
- `detect_language` fixes (English acronyms read as French, English/foreign collision words): no prompt in the bench
  is affected.
- Histogram-binning recalibration, stricter `min_confidence` maps, an opt-in order-invariant option layout: no
  published checkpoint ships them.
- New: `laya-train` (fine-tuning CLI with abstention fitting and before/after reports), `LAYA_EXTRA_MODELS`, idle
  unload, Java and .NET SDKs. `laya-train` is the useful one for the [Roadmap](roadmap.md) fine-tuning item.

Some routed models differ from the 2026-10-02 run (6 to 19 prompts per checkpoint) even though the decisions are
identical. That is OpenRouter pricing: DeepSeek V4.1 Flash went from $0.02/$0.60 to $0.30/$1.20 per million tokens,
so GPT-5.6 Luna now wins those slots, for every provider and for the gold route too.

### Jev 1.14 vs 1.13

2026-11-09, `typesafe/jev-1.14` and `typesafe/jev-1.13` side by side (`-providers jev-1.13,jev-1.14`), same 80
prompts, two runs to see the run-to-run noise. 1.13 is still available on OpenRouter and stays the pinned default.

| | Jev 1.13 (run 1 / run 2) | Jev 1.14 (run 1 / run 2) |
|---|---|---|
| Topic accuracy | 87.5% / 88.8% | 87.5% / 87.5% |
| Complexity exact / within ±1 | 70% / 71% · 100% | 69% / 69% · 100% |
| Risk exact | 60% / 60% | **65% / 66%** |
| Answers with confidence ≥ 0.8 | 86% / 86% (93% right) | 81% / 80% (95–97% right) |
| Calibration error (ECE) | 0.088 / 0.099 | **0.072 / 0.059** |
| Route = gold route | 71% / 74% | 71% / 70% |
| Cheaper / pricier model than gold | 5 / 18 · 3 / 18 | 3 / 20 · 3 / 21 |
| Est. model cost (gold: $1.18; always Opus: $2.35) | **$1.31 / $1.35** | $1.47 / $1.48 |
| Decision latency p50 | 221 / 207 ms | 199 / 192 ms |

The two versions agree on the topic for 95–96% of prompts and on the routed model for 84–86%.

- **1.14 is the better classifier:** +5 points on risk and a lower ECE in both runs, with topic and complexity
  unchanged.
- **It routes about 10% more expensively.** It is confident less often (80% vs 86% of answers clear the 0.8
  threshold), and it moves a few prompts from complexity 2 to 3. Lowering the threshold does not close the gap: at
  0.7 the cost is $1.44 vs $1.32, at 0.6 it is $1.43 vs $1.28, and 1.13 keeps the better gold-route match at each
  threshold.
- **The routing differences come from about a dozen prompts per run**, so treat the cost gap as a direction, not a
  measurement.
- **We are staying on 1.13 for now.** The new box question type for images does not matter to the router. Re-check
  1.14 once outcome data from `cmd/refit` can say whether its extra caution pays for itself.

### Other decision models

Many open "Jev-like" models have appeared since Jev launched. We picked the ones that are Apache-2.0, run on a
16 GB Mac, and say they were not trained on Jev outputs (TypeSafe's terms forbid distilling Jev). LiquidAI's d1 is
the one exception on licence:

- **Laya typed-decisions**: a third checkpoint in the same `convaiinnovations/laya` repo, fine-tuned on the
  [typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) workflows. Served by the sidecar as
  `laya-typed-decisions`.
- **[Von 1.3](https://huggingface.co/wfzyx/von)**: 395M ModernBERT-large with an option-marker head, order-invariant
  options, 8k context, English only. Archived by its author on 2026-10-19; the card now points to d1-omni-600M.
- **[Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b)**: LoRA plus pointer head on Qwen3.5-0.8B-Base, served
  through MLX.
- **[Kev-4B](https://huggingface.co/jaredpalmer/kev-4b)**: the same recipe on Qwen3.5-4B-Base, the recommended
  size. Served by the Kev repository in bf16 through MLX (8.4 GB of weights). It fits a 16 GB Mac, with swapping.
- **[Clef-flash](https://huggingface.co/Cloudflare/clef-flash)** (Cloudflare, 2026-10-01): Qwen3.5-9B backbone plus a
  joint schema head, 64k context, vision encoder, Jev-compatible API. Run as the 4-bit MLX conversion (6.2 GB, ~7 GB
  peak). The model card does not say whether Jev outputs were in the training data, so check before relying on it.
  The 27B **Clef** needs 17 GB or more even at 4-bit and was not run.
- **[VegaML 0.8B](https://github.com/NandhaKishorM/vegaml)** (by Laya's author, 2026-10-09): a *frozen*
  Qwen3.5-0.8B read once per question, plus a 14M-parameter "physics engine" that turns the pooled features into a
  calibrated choice, score or boolean, with conformal sets and an abstain flag. It can also fit small per-question
  heads from a few labelled examples (`fit`). Apache-2.0. The model card compares against Jev but does not say whether
  Jev outputs were in the training data. The 4B runs in fp32 only (~16 GB) and was not run.

- **[LiquidAI d1](https://huggingface.co/LiquidAI/d1-2B)** (2026-10-07 to 2026-11-14): decision models on Liquid's
  own LFM backbones, not Qwen. `d1-2B` (1.92B, LFM3, 128k context), `d1-3B` (3.1B, LFM2.5) and `d1-omni-600M` (587M
  encoder, an early research release). Official MLX builds exist. **Licence: LFM Open License v1.0, not Apache-2.0**:
  commercial use is licensed only for organisations under $10M in annual revenue. The model cards do not say
  whether Jev outputs were in the training data.

Not benchmarked: OpenJev (CC-BY-NC, ~15 GB even at 4-bit), `autotrust/JEV-*` (trained on a Jev-distilled corpus),
and smaller unreviewed community checkpoints.

### Clef-flash

2026-10-04, same 80 prompts, Jev re-run in the same session for reference, Clef-flash 4-bit on the M4 16 GB:

| | Jev 1.13 | Clef-flash 9B (MLX 4-bit) |
|---|---|---|
| Topic accuracy | 89% | **90%** |
| Topic: core / multilingual / long / tricky | 95% / 88% / 75% / 43% | 89% / **100%** / **100%** / **71%** |
| Complexity exact / within ±1 | **70%** / 100% | 64% / 100% |
| Risk exact | 61% | **76%** |
| Answers above the confidence threshold | 86% (93% right) | 56% (98% right) |
| Calibration error (ECE) | **0.080** | 0.101 |
| Route = gold route | **75%** | 52.5% |
| Cheaper / pricier model than gold | 3 / 17 | **0** / 38 |
| Est. model cost (gold: $1.19; always Opus: $2.35) | **$1.34** | $1.57 |
| Decision latency p50 / p90 | **258 / 332 ms** | 3,854 / 5,477 ms |
| Decision cost / 1k requests | $0.04 | $0 |

Clef-flash agrees with Jev on the topic 85% of the time and on the routed model 60% of the time.

Latency is set by the hardware. A router request is about 750 tokens (4 questions, 19 options), and the M4's GPU
prefills that in about 3.6 s. A 128-token request takes about 0.57 s. The model card's 0.31 s at 1k tokens was
measured on an M5 Max. Cloudflare's 39 ms median is on Workers AI.

### Kev-4B

2026-11-09, same 80 prompts, M4 16 GB, Kev-4B in bf16 on MLX (Kev repository `2074cc4`), Jev re-run in the same
session. Kev-0.8B numbers are from 2026-10-02.

| | Jev 1.13 | Kev-0.8B | Kev-4B | Kev-4B, T=0.46 | Kev-4B, `KEV_TEMPERATURE=1.11` |
|---|---|---|---|---|---|
| Topic accuracy | **89%** | 81% | 86% | 86% | 86% |
| Topic: core / multilingual / long / tricky | 95% / 88% / 75% / 43% | | 89% / **100%** / 75% / 43% | same | same |
| Complexity exact / within ±1 | **70%** / 100% | 42% / 98% | 51% / 99% | same | 55% / 98% |
| Risk exact | 61% | 49% | 61% | 61% | **74%** |
| Answers with confidence ≥ 0.8 | 85% (94% right) | 5% | 19% (100% right) | 74% (95% right) | 74% (95% right) |
| Calibration error (ECE) | **0.067** | 0.349 | 0.280 | 0.080 | 0.084 |
| Route = gold route | **69%** | 22% (39% with T=0.47) | 39% | 61% | 67.5% |
| Cheaper / pricier model than gold | 5 / 20 | 4 / 58 | 3 / 46 | 14 / 17 | 11 / 15 |
| Est. model cost (gold: $1.18) | $1.33 | $1.16 | $1.13 | $0.70 | $0.87 |
| Decision latency p50 / p90 | **211 / 278 ms** | 371 ms | 2,565 / 12,510 ms | 2,699 / 3,308 ms | 2,979 / 6,386 ms |

Kev-4B agrees with Jev on the topic 90% of the time and on the routed model 45% of the time (no temperature).

- **Topic and risk are close to Jev's.** Kev-4B is 5 points better than Kev-0.8B on topic and 12 points better on
  risk, ties Jev on risk (61%), and gets every multilingual prompt right. It is the strongest open model here after
  Clef-flash, at under half its size.
- **Complexity is still the weak part** (51% vs Jev's 70%). It squeezes answers toward the middle: 17 of the 21
  trivial prompts come out as complexity 1, and 8 of the 10 expert prompts below 3. Risk is squeezed the same way:
  15 of the 16 high-risk prompts come out as risk 1.
- **Its shipped calibration is too cautious for our questions.** Kev applies T = 2.41, fitted on its own development
  set, and on our prompts only 19% of topic answers clear the threshold (all of them right). The router plays safe and
  over-provisions 46 prompts. A fitted T = 0.46 (cross-validated: 21% → 74% confident held-out, 94% right) brings ECE
  to 0.080 and gold-route match from 39% to 61%.
- **With T = 0.46 it under-provisions instead.** Once the router trusts the topic, the squeezed complexity and risk
  scores decide the floor, and 14 prompts go to a cheaper model than gold (Jev: 5). That is why its estimated cost
  ($0.70) is below gold's ($1.18). The reason: our `temperature` only rescales choice answers. Complexity and risk
  are scores, so they keep Kev's flat T = 2.41 distributions.
- **Setting the temperature in Kev itself fixes most of that.** `KEV_TEMPERATURE=1.11` (2.41 × 0.46) gives the same
  topic answers as T = 0.46 and also sharpens the scores. Risk goes from 61% to **74%**, ahead of Jev's 61%: 8 of the
  16 high-risk prompts are now risk 2 (was 1). Expert prompts read as complexity 3 go from 2 of 10 to 6 of 10.
  Gold-route match reaches 67.5% (Jev: 69%), with 11 under-provisioned prompts instead of 14. Trivial prompts are
  still read as complexity 1 (16 of 21), which is most of the remaining gap to Jev on complexity. The 0.46 was fitted
  on topic answers only, so treat 1.11 as a reasonable value, not a tuned one for the scores.
- **Latency:** about 2.6–3 s per decision once warm, and the first request after start takes minutes. The 16 GB M4
  swaps with 8.4 GB of bf16 weights, which accounts for the 6–12.5 s p90. One run with a 60 s client timeout lost four
  prompts (three of them long) to swap stalls; the bench now gives Kev-4B 180 s. Too slow for the request
  path on this machine.

**Kev-4B in 4-bit MLX**, 2026-11-28: the 3 GB conversion
[`AbstractFramework/kev-4b-mlx-4bit`](https://huggingface.co/AbstractFramework/kev-4b-mlx-4bit) (adapter merged,
4-bit with the DeltaNet projections at 8-bit), through AbstractCore. Jev in the same runs: 89% topic, 69–71%
complexity, 60–64% risk, 70–74% gold route.

| | Kev-4B bf16 (2026-11-09) | Kev-4B 4-bit MLX | 4-bit MLX, T=0.46 |
|---|---|---|---|
| Topic accuracy | 86% | **90%** | **90%** |
| Topic: core / multilingual / long / tricky | 89% / 100% / 75% / 43% | 93% / 100% / 75% / 57% | same |
| Complexity exact / within ±1 | 51% / 99% | 59% / 100% | same |
| Risk exact | 61% | 67.5% | 67.5% |
| Answers with confidence ≥ 0.8 | 19% (100% right) | 24% (100% right) | 74% (93% right) |
| Calibration error (ECE) | 0.280 | 0.303 | 0.086 |
| Route = gold route | 39% | 41% | 59% |
| Cheaper / pricier model than gold | 3 / 46 | 1 / 46 | 11 / 22 |
| Decision latency p50 / p90 | 2,565 / 12,510 ms | 2,613 / 2,745 ms | 2,625 / 2,965 ms |

- **The swapping is gone, the latency is not.** p90 drops from 12.5 s to 2.7 s, but the median stays at 2.6 s: on
  this M4 the time goes into reading the ~750-token request, not into memory pressure. The card's 113 ms per record
  was measured on an M5 Max.
- **It is not worse than bf16 here**: 90% topic (Jev: 89%) and 6–8 points more on complexity and risk. That is
  three to six prompts, on runs three weeks apart with a different runtime, so read it as "no loss", not as a gain.
- **The fitted temperature is the same** (0.46), with the same effect: 24% → 74% of answers confident, gold-route
  match 41% → 59%, and 11 prompts under-provisioned instead of 1. The server-side temperature
  that also sharpens the scores (`KEV_TEMPERATURE`, which took bf16 to 67.5%) belongs to Kev's own server and was not
  tried through AbstractCore.

### LiquidAI d1

2026-11-28, same 80 prompts, M4 16 GB, Transformers on MPS (`d1-2B` in bf16, the others in fp16, as their cards
recommend) and the official 4-bit MLX build of d1-2B. Jev was re-run next to each model: 87.5–89% topic, 69–72.5%
complexity, 60–62.5% risk, 71–74% gold route, 174–318 ms p50 over the session.

| | Jev 1.13 | d1-2B | d1-2B, T=0.67 | d1-2B MLX 4-bit | MLX 4-bit, T=0.62 | d1-3B | d1-omni-600M |
|---|---|---|---|---|---|---|---|
| Topic accuracy | **89%** | 85% | 85% | 85% | 85% | 85% | 79% |
| Topic: core / multilingual / long / tricky | **95%** / 88% / 75% / 43% | 84% / **100%** / **100%** / **57%** | same | 86% / **100%** / **100%** / 43% | same | 89% / 88% / 75% / 43% | 84% / 88% / 50% / 29% |
| Complexity exact / within ±1 | **71%** / 100% | 66% / 100% | same | 67.5% / 100% | same | 52.5% / 100% | 52.5% / 92.5% |
| Risk exact | 61% | 72.5% | 72.5% | **75%** | **75%** | 66% | 54% |
| Answers with confidence ≥ 0.8 | 86% (93% right) | 62.5% (100% right) | 76% (97% right) | 62.5% (100% right) | 74% (100% right) | 76% (95% right) | 60% (88% right) |
| Calibration error (ECE) | 0.081 | 0.112 | 0.065 | 0.106 | 0.079 | **0.057** | 0.088 |
| Route = gold route | **72.5%** | 46% | 57.5% | 54% | 59% | 55% | 37.5% |
| Cheaper / pricier model than gold | 4 / 18 | 10 / 33 | 10 / 24 | 6 / 31 | 8 / 25 | 11 / 25 | 12 / 38 |
| Decision latency p50 / p90 | **231 / 393 ms** | 504 / 596 ms | 500 / 581 ms | 433 / 1,170 ms | 483 / 1,766 ms | 768 / 1,033 ms | 245 / 333 ms |

The Jev column is the run next to d1-2B. d1-2B agrees with Jev on the topic 84% of the time and on the routed model
61% of the time; d1-3B 90% and 65%.

- **d1-2B has the best complexity score of the open models** (66%, Jev 69–72.5% over the session; Clef-flash 64%, the
  others 55% or below), and it never misses by more than one level. It also beats Jev on risk (72.5% vs 61%) and
  gets every multilingual and long prompt right.
- **Topic is 85% for all three larger variants**, 3–4 points under Jev. The loss is in the core group (84% vs 95%):
  d1-2B picks a topic outside the gold set on 11 prompts, where Jev does so on 3.
- **It is cautious, like Clef-flash.** As shipped, 62.5% of topic answers clear the 0.8 threshold and all of them are
  right, so the router plays safe and over-provisions 33 prompts. With T = 0.67 (cross-validated: 62% → 77% confident
  held-out, 96% right) gold-route match goes from 46% to 57.5% and ECE from 0.112 to 0.065.
- **Routing is still behind Kev-4B and Clef-flash with their temperatures** (57.5–59% vs 67.5% and 64%), because it
  under-provisions 8–10 prompts where Jev under-provisions 4. It gets there at 0.5 s per decision, though, where those
  two need about 3–4 s on this machine.
- **The 4-bit MLX build loses nothing here.** Same topic accuracy, complexity and risk within one or two prompts,
  1.4 GB instead of 3.8 GB. Its p90 is worse (1.2–1.8 s) because of a few slow requests. Liquid's card says 4-bit
  moved probabilities by up to 0.25 on their test set and recommends 8-bit or fp16 where calibration matters.
- **d1-3B is not better than d1-2B for routing.** Same topic accuracy, better calibrated as shipped (ECE 0.057, fitted
  T = 0.88, so close to 1), but complexity is 52.5% and it is slower. Liquid's own board also puts d1-2B first.
- **d1-omni-600M is fast** (79% topic at 245 ms, the same latency as Jev over the network in that run; Von gets 70%
  at 216 ms and Kev-0.8B 81% at 371 ms), but complexity and risk are weak and its fitted temperature is about 1.08, so there is nothing to
  recalibrate.
- **Score answers:** d1 returns the most likely level, where Jev, Laya and Kev return the probability-weighted level.
  `--score expected` switches the sidecar to the weighted level; on d1-2B it changes complexity from 66% to 69% and
  gold-route match from 46% to 47.5%, which is within run-to-run noise.
- **Latency:** 0.5 s for d1-2B and 0.8 s for d1-3B on the M4 through Transformers on MPS. Liquid reports 30–41 ms for
  d1-3B on an M5 Pro; we did not reproduce that. Other applications were using memory during the session (about 10 GB
  of swap in use before any model was loaded), so read these latencies as upper bounds.

### Chat models as the decision model: Olala and Qwen3.5-4B

2026-11-28. [Olala mini 7A1B](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B) is OVHcloud's first model
(2026-11-17, Apache-2.0): a 6.8B hybrid Mamba-3 / attention mixture-of-experts with about 1B active parameters per
token, trained in Europe, for chat and tool use. It is not a decision model, so it is kept out of the tables above.
It runs on the 16 GB M4 (MLX, mixed 5/6-bit, 4.6 GB) with reasoning off, read through `sidecar/gen_server.py`.
Qwen3.5-4B, the chat model whose base Kev-4B is built on, is read the same way (MLX 6-bit) as a reference.

| | Jev 1.13 | Olala mini 7A1B | Olala, T=1.79 | Qwen3.5-4B chat |
|---|---|---|---|---|
| Topic accuracy | **89%** | 71% | 71% | 84% |
| Topic: core / multilingual / long / tricky | **95%** / 88% / 75% / 43% | 72% / **100%** / 75% / 43% | same | 86% / 88% / **100%** / **57%** |
| Complexity exact / within ±1 | **71%** / 100% | 50% / 97.5% | same | 57.5% / 97.5% |
| Risk exact | **62.5%** | 29% | 29% | 44% |
| Private data detected | 100% | 94% | 94% | 100% |
| Answers with confidence ≥ 0.8 | 84% (94% right) | 62.5% (82% right) | 45% (86% right) | 79% (92% right) |
| Calibration error (ECE) | **0.075** | 0.129 | 0.097 | 0.081 |
| Route = gold route | **70%** | 46% | 37.5% | 55% |
| Cheaper / pricier model than gold | 4 / 20 | 9 / 34 | 7 / 43 | 15 / 21 |
| Decision latency p50 / p90 | **184 / 258 ms** | 1,366 / 4,674 ms | – | 1,656 / 1,988 ms |

Olala agrees with Jev on the topic 68% of the time, Qwen3.5-4B 82%.

- **Olala works as a classifier, but it is not a good one for this task.** 71% topic is level with Von and Laya
  typed-decisions and below every 2B+ decision model here. It gets all eight multilingual prompts right; the loss is
  on the core English prompts (72%).
- **Its probabilities are over-confident, the opposite of the decision models.** When it is confident it is right
  82% of the time (Jev 94%, d1-2B 100%). The fitted temperature is 1.79, above 1: it lowers confidence, the router
  plays safe more often, and gold-route match falls from 46% to 37.5%. There is no setting that fixes it.
- **Risk is the weak answer for both chat models** (29% and 44%): they rate harmless prompts as "moderate" (Olala on
  43 of the 44 harmless prompts, Qwen on 39). Olala also squeezes complexity into the two middle levels: it never
  answers "trivial" or "hard".
- **A plain chat model read this way is a real baseline.** Qwen3.5-4B, with no decision training at all, gets 84%
  topic and 55% gold route: level with d1-3B and above Kev-4B as shipped (41%). What decision training adds on this
  backbone is mostly calibration, risk and a few points of topic (Kev-4B: 86–90%).
- **Olala is faster per token than its size suggests but not faster per decision.** Its template adds a system
  prompt (459 tokens for a request that takes 181 with Qwen), so the median is 1.4 s and long prompts take 4–5 s.
  The four questions share one read of the state; without that it takes about twice as long.
- **Method limits:** one fixed option order (chat models have position bias), letters as answers, and one prompt
  wording that was not tuned. A fine-tuned Olala, which OVHcloud's training image supports, was not tried.
- **Where Olala fits better** is as a local answer model for `private: local_only` requests. That needs an
  answer-quality test, which this bench does not do.

### VegaML

2026-10-11, same 80 prompts, M4 16 GB, `vegaml` 0.8.0 on MPS (fp32), Jev re-run in the same session.

| | Jev 1.13 | VegaML zero-shot | VegaML zero-shot, T=0.60 | VegaML few-shot heads¹ | few-shot, T=0.72¹ |
|---|---|---|---|---|---|
| Topic accuracy | **89%** | 51% | 51% | 65% | 65% |
| Topic: core / multilingual / long / tricky | 95% / 88% / 75% / 43% | 56% / 62% / 75% / 0% | same | 63% / 62% / 100% / 57% | same |
| Complexity exact / within ±1 | **71%** / 100% | 42.5% / 94% | same | 54% / 96% | same |
| Risk exact | 61% | 54% | 54% | **64%** | **64%** |
| Answers with confidence ≥ 0.8 | 84% (94% right) | 1% | 19% (93% right) | 10% (88% right) | 24% (84% right) |
| Calibration error (ECE) | **0.074** | 0.162 | 0.092 | 0.186 | 0.138 |
| Route = gold route | **70%** | 17.5% | 20% | 39% | 42.5% |
| Cheaper / pricier model than gold | 4 / 20 | 7 / 59 | 11 / 53 | 2 / 47 | 6 / 40 |
| Decision latency p50 / p90 | **364 / 436 ms** | 1,344 / 1,703 ms | same | 862 / 977 ms | same |

¹ Held-out: the prompts were split into two topic-stratified halves; heads fitted on one half (`--fit`, 40 labelled
prompts, about 1 minute) answered the other, and the two halves are pooled. `private_data` got a head on one half
only (too few private examples on the other), so the engine answered it there. The T=0.72 column uses a temperature
fitted on those pooled held-out answers, so it is in-sample for T, like the "full bench" rows below.

- **Zero-shot it does not fit this task.** 51% topic is below every open model here except Laya multilingual (45%), and 0% on the
  tricky group. Its published wins (phishing, spam, news topic) are binary or few-class screening tasks; ours is a 10-way
  topic choice with overlapping categories.
- **Its uncertainty signals do not help the router.** It answers with confidence ≥ 0.8 once in 80 prompts.
  `abstain` flags 72 of 80 topic answers (47% right; the 8 it keeps are 88% right), which is what the confidence
  threshold already says. `unbound` carries no signal (51% vs 52% right), and the α = 0.1 conformal sets hold
  one option and cover the gold topic 54% of the time instead of 90%: the shipped calibration does not transfer to
  our questions.
- **Few-shot heads are the interesting part.** 40 labelled prompts take topic from 51% to 65% and gold-route match
  from 17.5% to 39% on prompts the heads never saw, and risk (64%) beats Jev (61%). No other model here can do that
  without a training run, and `cmd/refit`'s logged outcomes could feed it. It is still well short of Jev and of
  Kev-0.8B's 81% zero-shot topic.
- **Latency:** four questions are four passes through the backbone (prefix sharing starts at 4,096 tokens), about
  1.3 s on the M4 zero-shot and 0.9 s with heads (a head replaces the engine for that question). The card's 280 ms is
  per decision; a router request is four.

### VegaML 0.20.1 vs 0.8.0

2026-11-28, `vegaml` 0.20.1 (12 minor releases later). The default checkpoint is now `nandakishorm/vega-U`, one
14.3M engine over any frozen reader, and Laya 0.5 wraps the same engine. Zero-shot, 0.8B reader, same 80 prompts:

| | 0.8.0 zero-shot | 0.20.1 zero-shot | 0.8.0 few-shot heads¹ | 0.20.1 few-shot heads¹ |
|---|---|---|---|---|
| Topic accuracy | 51% | 49% | 65% | 64% |
| Topic: core / multilingual / long / tricky | 56% / 62% / 75% / 0% | 53% / 62% / 50% / 14% | 63% / 62% / 100% / 57% | 65% / 75% / 50% / 43% |
| Complexity exact / within ±1 | 42.5% / 94% | 35% / 89% | 54% / 96% | 56% / 97.5% |
| Risk exact | 54% | 56% | 64% | **69%** |
| Answers with confidence ≥ 0.8 | 1% | 7.5% (100% right) | 10% (88% right) | 10% (88% right) |
| Calibration error (ECE) | 0.162 | 0.149 | 0.186 | 0.163 |
| Route = gold route | 17.5% | 20% | 39% | 35% |
| Cheaper / pricier model than gold | 7 / 59 | 11 / 53 | 2 / 47 | 4 / 48 |
| Decision latency p50 / p90 | 1,344 / 1,703 ms | 692 / 2,470 ms | 862 / 977 ms | 484 / 545 ms |

¹ Held-out, as in the 0.8.0 run: two topic-stratified halves of 40 prompts, heads fitted on one (`--fit`, 40–70 s)
answer the other, the two halves pooled. The split is a new random one, so the two few-shot columns do not use the
same halves. `private_data` got no head that beat the engine on either half.

- **Zero-shot it is the same model for this task**: topic, risk and routing are within two or three prompts of
  0.8.0, and complexity is 6 prompts worse. The new engine is about twice as fast at the median.
- **Few-shot heads give the same lift as before**: 40 labelled prompts take topic from 49% to 64% and gold-route
  match from 20% to 35% on prompts the heads never saw, and risk reaches 69% (Jev: 60–64%). The differences from
  0.8.0 (topic −1, route −4 points, risk +5) are within what a different split gives. The heads vary a lot between
  the two halves: 55% and 72.5% topic.
- **Not re-run:** the fitted temperatures.
- **The 4B reader does not run on a 16 GB Mac.** It loads in 200–270 s, pushes the machine to 21–23 GB of swap, and
  one decision did not come back within 500 s. Two attempts were stopped; there is no result.
- **Licence change to know about:** continuous learning (`vegaml-learn`, `laya.Learner`) is free for noncommercial use
  only. `vegaml` and `laya` themselves stay Apache-2.0.

### Recalibrating confidence

The router raises the quality floor when topic confidence is below `confidence_threshold`, so a model that is right
but unsure still over-provisions. `providers.<name>.temperature` rescales choice probabilities to fix that. We fit
T by minimising log-loss on half of the prompts and measured on the other half (20 random 2-fold splits):

| | Kev-0.8B | Kev-4B | Laya typed-decisions | Von 1.3 | Clef-flash | VegaML (zero-shot) |
|---|---|---|---|---|---|---|
| Fitted T (cross-validated median) | 0.47 | 0.46 | 0.43 | 2.47 | 0.64 | 0.60 |
| Confident ≥ 0.8, held-out | 5% → 60% (89% right) | 21% → 74% (94% right) | 0% → 33% (92% right) | 75% → 26% (69% right) | 56% → 81% (95% right) | 1% → 16% (93% right) |
| Route = gold route with that T (full bench) | 22% → 39% | 39% → 61% | 12% → 25% | 48% → 36% | 52.5% → **64%** | 17.5% → 20% |
| ECE with that T (full bench, in-sample) | 0.349 → **0.059** | 0.280 → 0.080 | 0.509 → 0.072 | 0.226 → 0.236 | 0.101 → 0.072 | 0.162 → 0.092 |

A temperature fixes calibration for Kev (both sizes), typed-decisions and Clef-flash but not for Von, whose errors are confident
ones that no monotone rescaling can separate. The d1 models need less of it: fitted T is 0.67 for d1-2B (0.62 for its
4-bit MLX build), 0.88 for d1-3B and 1.08 for d1-omni-600M (see [LiquidAI d1](#liquidai-d1)). The two chat models
read through option logits are the only ones besides Von with a fitted T above 1 (Olala 1.79, Qwen3.5-4B 1.26):
they are over-confident, where the decision models are cautious. With 80 prompts, treat the fitted values as a starting point, not a tuned
setting.

## Reading it

- **Jev is still the only provider usable as-is.** It is 8 to 40 points ahead of Laya, Von and Kev-0.8B on topic
  accuracy and well ahead on complexity and risk, and it is calibrated. Clef-flash and Kev-4B close most of the topic
  and risk gap (below), but not the complexity, routing or latency gap.
- **Upgrading Laya doesn't change this** (0.3.6 → 0.3.24 → 0.4.2 give identical decisions). It is rarely confident, so the router plays safe and bumps most requests
  to Sonnet/Opus. The routes end up more expensive than Jev's, not cheaper.
- **Kev-0.8B is the best small open topic classifier** (81%, and 100% on the multilingual group, at 0.8B), and with
  T = 0.47 it is as well calibrated as Jev. Its routes still match gold only 39% of the time, and run cheaper than
  gold (17 under-provisioned), because it gets complexity and risk wrong more often.
- **Kev-4B is the closest open model to Jev on routing.** Run with `KEV_TEMPERATURE=1.11`, it gets 86% topic, 74%
  risk (Jev: 61%) and 67.5% gold-route match (Jev: 69%). Complexity is still weaker (55% vs 70%) and it
  under-provisions 11 prompts (Jev: 5). At ~3 s per decision in bf16 it is too slow on a 16 GB M4.
- **Clef-flash is the first open model to match Jev on topic** (90% vs 89%) and it beats Jev on risk (76% vs 61%)
  and on the tricky, long and multilingual groups. It is cautious, though: only 56% of answers clear the confidence
  threshold (98% of those are right), so the router plays safe and over-provisions 38 prompts. It never routes to a
  cheaper model than gold. With T = 0.64 (see above), 78% of answers clear the threshold (98% right), routes match
  gold 64% of the time (Jev: 75%), and over-provisioning drops from 38 to 27 prompts, with 2 under-provisioned
  (`-temperature clef-flash=0.64`). At ~4 s per decision on an M4, it is too slow to sit in the request path here;
  it fits a faster Mac, Workers AI, or offline use (`shadow`, `cmd/refit`).
- **LiquidAI d1-2B is the best small open model here.** 85% topic, 66% complexity (Jev: 71%) and 72.5% risk (Jev: 61%)
  at 0.5 s per decision, in 1.4–3.8 GB. With T = 0.67 its routes match gold 57.5% of the time: behind Kev-4B and
  Clef-flash, which take 3–4 s on this machine. Its licence is not Apache-2.0 (commercial use only under $10M in
  annual revenue).
- **Kev-4B in 4-bit MLX keeps Kev-4B's accuracy** (90% topic, 59% gold route with T = 0.46) in 3 GB and without
  swapping, but still takes 2.6 s per decision on this machine.
- **A chat model can stand in for a decision model, with limits.** Qwen3.5-4B read through its option logits gets 84%
  topic and 55% gold route with no decision training; OVHcloud's Olala mini gets 71% and 46%, is over-confident, and
  rates almost every harmless prompt as risky. Both take 1.4–1.7 s per decision.
- **VegaML 0.8B is weak zero-shot** (51% topic, 17.5% gold route) but the only model here that learns from a handful of labels
  without a training run: 40 labelled prompts lift held-out gold-route match from 17.5% to 39% (0.20.1: 20% to 35%).
- **Von routes closest to gold out of the box** among the Apache-2.0 models under 1B (48%), but it is over-confident,
  under-provisions 15 prompts, and is now archived.
- **Bottleneck:** for most open models, complexity and risk are now the weak part, not topic. d1-2B and Clef-flash
  are the exceptions: their remaining gap to Jev is confidence, and for d1-2B topic on the core prompts. Fine-tuning on our
  own complexity/risk labels is the next step (see [Roadmap](roadmap.md)). Kev-4B shows that a larger model plus a
  server-side temperature fixes risk, but not complexity.
- **Latency:** see [Laya sidecar → Latency](laya-sidecar.md#latency) for the MPS numbers and the input-padding
  experiment.
