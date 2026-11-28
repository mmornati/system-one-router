"""Local LiquidAI d1 sidecar exposing the Jev/OpenRouter Decisions API shape.

POST /v1/systemone  {"model": ..., "state": {...} | "...", "questions": {...}}
                ->  {"model": ..., "answers": {...}, "usage": {"input_tokens": n, "cost": 0}}

d1 (huggingface.co/LiquidAI, LFM Open License v1.0, not Apache-2.0) already speaks typed questions
(noul / choice / score) through `model.system_one(state, questions)`, so this is only an HTTP wrapper.
Score answers are shifted to start at 0 when the model's legend starts at 1 (the router's levels are 0-based).
d1 answers a score question with its most likely level; --score expected returns the probability-weighted
level instead, which is what Jev, Laya and Kev return and what the router's risk_offset was tuned for.

Run: .venv-d1/bin/python d1_server.py --model LiquidAI/d1-2B                    # Transformers, MPS, bf16
     .venv-d1/bin/python d1_server.py --model LiquidAI/d1-2B-MLX-4bit --backend mlx
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_lock = threading.Lock()  # one model, inference serialized (MPS is not reentrant)
MODEL = None
ARGS = None


def load(args):
    if args.backend == "mlx":
        from mlx_vlm import load as mlx_load
        model, _ = mlx_load(args.model)
        return model
    import torch
    from transformers import AutoModel
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    return AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=dtype).to(args.device).eval()


def clean(answers):
    out = {}
    for k, a in answers.items():
        a = dict(a)
        legend = a.get("legend")
        if isinstance(legend, dict) and legend and "score" in a:
            low = min(int(x) for x in legend)
            a["level"] = a["score"] - low  # d1's own answer: the most likely level
            if ARGS.score == "expected" and isinstance(a.get("probabilities"), dict):
                a["score"] = sum((int(x) - low) * p for x, p in a["probabilities"].items())
            else:
                a["score"] = a["level"]
        out[k] = a
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, {"ok": True, "model": ARGS.model, "backend": ARGS.backend})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/systemone", "/decisions", "/v1/decisions", "/api/alpha/decisions"):
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with _lock:
                t0 = time.perf_counter()
                out = MODEL.system_one(req["state"], req["questions"])
                ms = (time.perf_counter() - t0) * 1000
            usage = out.get("usage", {})
            self._send(200, {
                "model": ARGS.model, "provider": "d1-local", "answers": clean(out["answers"]),
                "usage": {"input_tokens": usage.get("input_tokens", 0), "cost": 0, "inference_ms": round(ms, 1)},
            })
        except Exception as e:  # noqa: BLE001 - surface any failure to the caller
            self._send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--model", default="LiquidAI/d1-2B", help="Hub repo id or local path")
    ap.add_argument("--backend", default="transformers", choices=["transformers", "mlx"])
    ap.add_argument("--device", default="mps", help="cpu | mps | cuda (transformers backend)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"],
                    help="d1-2B's card uses bf16; d1-3B and d1-omni-600M use fp16")
    ap.add_argument("--score", default="model", choices=["model", "expected"],
                    help="model = d1's most likely level; expected = probability-weighted level")
    ARGS = ap.parse_args()
    t0 = time.time()
    MODEL = load(ARGS)
    print(f"[d1] loaded {ARGS.model} ({ARGS.backend}) in {time.time() - t0:.1f}s", flush=True)
    print(f"[d1] listening on http://{ARGS.host}:{ARGS.port}/v1/systemone", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
