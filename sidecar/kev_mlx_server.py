"""Kev-4B in 4-bit MLX behind the Jev/OpenRouter Decisions API shape.

POST /v1/systemone  {"model": ..., "state": {...} | "...", "questions": {...}}
                ->  {"model": ..., "answers": {...}, "usage": {"cost": 0}}

AbstractFramework/kev-4b-mlx-4bit is Kev-4B with the adapter merged and quantized for mlx-lm (3 GB instead of
8.4 GB of bf16 weights). It runs through AbstractCore, whose own server (`abstractcore serve`) needs a bearer
token and a config directory; this wrapper calls the Python API directly instead.

Run: uv pip install "abstractcore[server]" "mlx>=0.32.2,<1" "mlx-lm>=0.31.3,<1" "mlx-vlm>=0.7.1,<0.8"
     python kev_mlx_server.py --port 8796
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from abstractcore import create_llm

_lock = threading.Lock()
LLM = None
ARGS = None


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
            return self._send(200, {"ok": True, "model": ARGS.model})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/systemone", "/decisions", "/v1/decisions", "/api/alpha/decisions"):
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with _lock:
                t0 = time.perf_counter()
                res = LLM.generate(req["state"], output="decision", questions=req["questions"])
                ms = (time.perf_counter() - t0) * 1000
            answers = {k: a.model_dump() for k, a in res.decisions.items()}
            self._send(200, {"model": ARGS.model, "provider": "kev-mlx-local", "answers": answers,
                             "usage": {"input_tokens": 0, "cost": 0, "inference_ms": round(ms, 1)}})
        except Exception as e:  # noqa: BLE001 - surface any failure to the caller
            self._send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8796)
    ap.add_argument("--model", default="AbstractFramework/kev-4b-mlx-4bit", help="or AbstractFramework/kev-4b-mlx-8bit")
    ARGS = ap.parse_args()
    t0 = time.time()
    LLM = create_llm("mlx", model=ARGS.model, decision_prefix_cache_size=0)  # every request re-reads its state
    print(f"[kev-mlx] loaded {ARGS.model} in {time.time() - t0:.1f}s", flush=True)
    print(f"[kev-mlx] listening on http://{ARGS.host}:{ARGS.port}/v1/systemone", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
