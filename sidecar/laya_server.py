"""Local Laya sidecar exposing the Jev/OpenRouter Decisions API shape.

POST /decisions  {"model": ..., "state": {...} | "...", "questions": {...}}
             ->  {"model": ..., "answers": {...}, "usage": {"input_tokens": n, "cost": 0}}

model: "laya" (English, 512 tok) | "laya-multilingual" (1024 tok, 100+ langs)
       | "laya-typed-decisions" (English, 1024 tok, fine-tuned on typed decisions)
       | "laya-auto" (pick by detected language, like laya.Router)
       | "laya-vega" (laya >= 0.5: the vegaml engine over a 0.8B reader, zero-shot on the questions asked)
       | "laya-routing" (laya >= 0.6: as laya-vega, but complexity and risk come from laya's shipped
         "model-routing" fitted heads; see routing_answers)
Weights come from the convaiinnovations/laya Hugging Face repo (safetensors, ~1.6 GB per checkpoint).

Run: .venv/bin/python laya_server.py --port 8788 [--preload] [--pad-buckets 64,128,256,512,1024]
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import laya
import laya.agent as _laya_agent
import torch

CHECKPOINTS = {"laya": None, "laya-multilingual": "multilingual", "laya-typed-decisions": "typed-decisions"}
_agents, _lock = {}, threading.Lock()
DEVICE = None  # None = auto (cuda > mps > cpu)
PRELOAD = False

# --- Bucketed padding -------------------------------------------------------
#
# On MPS, torch pays a one-off kernel-compile tax whenever the input tensor shape changes.
# laya.agent.Agent.system_one() batches all questions for one call through
# laya.common.collate_items(), which pads every item to the *exact* max length in that batch -
# a length that varies with every request. Rounding that length up to a small, fixed set of
# bucket sizes makes the shape repeat across calls, so MPS only ever compiles a handful of
# kernels, at the cost of extra attention compute over the padded positions.
#
# This is safe (output-preserving) because collate_items() already produces an attention_mask,
# and the encoder (laya.common.DecisionModel.forward) uses it both for the transformer encoder's
# own attention and for the extra decision-head layers' src_key_padding_mask - padded positions
# never contribute to any output. Verified empirically: with vs. without bucket padding, on 12
# varied prompts through the English checkpoint on MPS, the maximum absolute difference in any
# reported probability was 0.0 (bit-identical), and no answer (choice/score/noul) ever differed.
#
# Despite being output-preserving, padding defaults to OFF here: measured on this machine (Apple
# M4, torch 2.14, macOS 26) neither a coarse (64/128/256/512/1024) nor a fine (every 32 up to 512,
# every 64 to 1024) bucket set beat unpadded steady-state p50 or p95 latency on 40 varied-length
# prompts - the shape-recompile tax on this stack is smaller than the padding overhead itself. See
# docs/laya-sidecar.md "Latency" for the numbers. Pass --pad-buckets explicitly to opt in on a stack where it
# does help.
#
# Implementation: collate_items is imported by name into laya.agent's module namespace
# (`from .common import (..., collate_items, ...)`), and Python resolves that name from the
# module's globals at call time - so replacing `laya.agent.collate_items` here is enough to
# intercept every call from `Agent.system_one`, with no need to fork or patch the laya package.
_ORIG_COLLATE_ITEMS = _laya_agent.collate_items
PAD_BUCKETS = []  # set by install_padding(); empty = disabled
_force_bucket = None  # set only during warmup, to land exactly on one bucket


def parse_buckets(spec: str):
    """Parse '--pad-buckets' into a sorted list of ints, or [] for 'none' / empty."""
    if spec is None or spec.strip().lower() in ("none", ""):
        return []
    try:
        buckets = sorted({int(x) for x in spec.split(",") if x.strip()})
    except ValueError as e:
        raise ValueError(f"invalid --pad-buckets value {spec!r}: {e}") from e
    if any(b <= 0 for b in buckets):
        raise ValueError(f"invalid --pad-buckets value {spec!r}: bucket sizes must be positive")
    return buckets


def _bucket_for(length: int, buckets):
    for b in buckets:
        if length <= b:
            return b
    return None  # longer than the largest bucket: leave it at its natural (unbucketed) length


def _padded_collate_items(batch, pad_id):
    b = _ORIG_COLLATE_ITEMS(batch, pad_id)
    if b is None:
        return b
    target = _force_bucket if _force_bucket is not None else _bucket_for(b["input_ids"].shape[1], PAD_BUCKETS)
    if target is None:
        return b
    n, length = b["input_ids"].shape
    pad_len = target - length
    if pad_len > 0:
        b["input_ids"] = torch.cat(
            [b["input_ids"], torch.full((n, pad_len), pad_id, dtype=b["input_ids"].dtype)], dim=1)
        b["attention_mask"] = torch.cat(
            [b["attention_mask"], torch.zeros((n, pad_len), dtype=b["attention_mask"].dtype)], dim=1)
    return b


def install_padding(buckets):
    """Enable bucket padding. Call once at startup; buckets=[] leaves collate_items untouched."""
    global PAD_BUCKETS
    PAD_BUCKETS = buckets
    if buckets:
        _laya_agent.collate_items = _padded_collate_items


def warm_buckets(a, buckets):
    """Run one dummy call per bucket <= this checkpoint's max_len, so MPS compiles every
    bucket's kernel before the first real request instead of on it."""
    global _force_bucket
    max_len = a.cfg.get("max_len", 512)
    q = {"q": {"type": "noul", "instructions": "Is this a warmup call?"}}
    for bucket in buckets:
        if bucket > max_len:
            continue
        _force_bucket = bucket
        try:
            t0 = time.time()
            a.system_one("warmup", q)
            print(f"[laya] warmed bucket {bucket} in {time.time() - t0:.3f}s", flush=True)
        finally:
            _force_bucket = None


def agent(name):
    with _lock:  # one model instance per checkpoint, inference serialized (MPS is not reentrant)
        if name not in _agents:
            t0 = time.time()
            a = laya.load("convaiinnovations/laya", subfolder=CHECKPOINTS[name], device=DEVICE)
            _agents[name] = a
            print(f"[laya] loaded {name} on {a.device} in {time.time() - t0:.1f}s", flush=True)
            if PRELOAD and PAD_BUCKETS:
                warm_buckets(a, PAD_BUCKETS)
        return _agents[name]


def vega_agent():
    with _lock:
        if "vega" not in _agents:
            t0 = time.time()
            _agents["vega"] = laya.Agent(vegaml=True, device=DEVICE or "mps")
            print(f"[laya] loaded vega agent in {time.time() - t0:.1f}s", flush=True)
        return _agents["vega"]


def flatten_scores(out):
    """vega returns the score level in "score" and the expected value in "expected_score"; the
    Decisions API (Jev, the laya encoders) puts the expected value in "score"."""
    for a in out["answers"].values():
        if a.get("type") == "score" and "expected_score" in a:
            a["level"], a["score"] = a["score"], round(a["expected_score"], 4)
    return out


def routing_answers(a, state, questions):
    """Answer the caller's questions with the engine, then overwrite "complexity" and "risk" from laya's
    fitted model-routing heads (route: fast | capable | frontier; high_stakes: yes/no). The heads only
    answer laya's own wording, so this mapping is ours, not laya's:
      route fast     -> complexity min(engine answer, 1)     high_stakes yes -> risk 2
      route capable  -> complexity 2                         high_stakes no  -> risk min(engine answer, 1)
      route frontier -> complexity 3
    """
    out = flatten_scores(a.system_one(state, questions))
    sheet = laya.fitted.questions("model-routing")
    heads = a.system_one(state, sheet)["answers"]
    route, stakes = heads["route"], heads["high_stakes"]
    if "complexity" in out["answers"]:
        c = out["answers"]["complexity"]
        c["score"] = {"fast": min(c["score"], 1.0), "capable": 2.0, "frontier": 3.0}[route["choice"]]
        c["confidence"], c["readout"], c["route_head"] = route["confidence"], "head", route["probabilities"]
    if "risk" in out["answers"]:
        r = out["answers"]["risk"]
        r["score"] = 2.0 if stakes["noul"] >= 0.5 else min(r["score"], 1.0)
        r["readout"], r["high_stakes"] = "head", stakes["noul"]
    return out


def resolve(model, state):
    model = (model or "laya-auto").split("/")[-1]
    if model in ("laya-auto", "auto"):
        return "laya" if laya.detect_language(state)["is_english"] else "laya-multilingual"
    if model in ("laya", "laya-english", "english"):
        return "laya"
    if model in ("laya-multilingual", "multilingual"):
        return "laya-multilingual"
    if model in ("laya-typed-decisions", "typed-decisions"):
        return "laya-typed-decisions"
    if model in ("laya-vega", "laya-routing"):
        return model
    raise ValueError(f"unknown model {model!r}")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, {"ok": True, "loaded": list(_agents), "pad_buckets": PAD_BUCKETS})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/decisions", "/v1/decisions", "/api/alpha/decisions"):
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            name = resolve(req.get("model"), req["state"])
            a = vega_agent() if name in ("laya-vega", "laya-routing") else agent(name)
            with _lock:
                t0 = time.perf_counter()
                if name == "laya-routing":
                    out = routing_answers(a, req["state"], req["questions"])
                elif name == "laya-vega":
                    out = flatten_scores(a.system_one(req["state"], req["questions"]))
                else:
                    out = a.system_one(req["state"], req["questions"])
                ms = (time.perf_counter() - t0) * 1000
            out["model"] = f"convaiinnovations/{name}"
            out["provider"] = "laya-local"
            out["usage"]["cost"] = 0
            out["usage"]["inference_ms"] = round(ms, 1)
            self._send(200, out)
        except Exception as e:  # noqa: BLE001 - surface any failure to the caller
            self._send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--device", default=None, help="cpu | mps | cuda (default: auto)")
    ap.add_argument("--preload", action="store_true", help="load all checkpoints at startup")
    ap.add_argument(
        "--pad-buckets", default="none",
        help="comma-separated sequence-length buckets to pad inputs to, so repeated shapes avoid "
             "MPS recompiles (e.g. 64,128,256,512,1024); default 'none' (disabled) - measured no "
             "steady-state latency gain on torch 2.14 / macOS 26, see docs/laya-sidecar.md 'Latency'",
    )
    args = ap.parse_args()
    DEVICE = args.device
    PRELOAD = args.preload
    install_padding(parse_buckets(args.pad_buckets))
    print(f"[laya] pad buckets: {PAD_BUCKETS or 'disabled'}", flush=True)
    if args.preload:
        for n in CHECKPOINTS:
            agent(n)
    print(f"[laya] listening on http://{args.host}:{args.port}/decisions", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
