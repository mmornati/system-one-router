"""Local GLiNER2.5-Decide sidecar exposing the Jev/OpenRouter Decisions API shape.

POST /v1/systemone  {"model": ..., "state": {...} | "...", "questions": {...}}
                ->  {"model": ..., "answers": {...}, "usage": {"input_tokens": 0, "cost": 0}}

GLiNER2.5-Decide (Fastino, Apache-2.0) is an encoder classifier: fastino/GLiNER2.5-Decide (English,
DeBERTa-v3-large) and fastino/GLiNER2.5-multi-Decide (multilingual, mDeBERTa-v3-base, 287M). It takes
label sets, not instructions, and scores every question of a request in one forward pass on CPU.

    choice -> the options with their descriptions            -> choice, confidence, probabilities
    score  -> levels "0".."n-1" described by the criteria   -> score = expected level, probabilities
    noul   -> "yes" / "no" described by the two criteria     -> noul = P(yes)

The model returns one independent score per label (multi-label mode with threshold 0); they are
normalised to sum to 1 here. A question's "instructions" are not used: GLiNER has no slot for them.

Run: .venv-gliner/bin/python gliner_server.py [--model fastino/GLiNER2.5-multi-Decide] [--port 8798]
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gliner2 import AutoExtractor

_lock = threading.Lock()
MODEL = ARGS = None


def to_tasks(questions):
    tasks = {}
    for qid, q in questions.items():
        t, crit = q.get("type"), q.get("criteria")
        if t == "choice":
            labels = dict(crit) if isinstance(crit, dict) else list(crit)
        elif t == "score":
            labels = {str(i): level for i, level in enumerate(crit)}
        else:  # noul
            crit = crit or {}
            labels = {"yes": crit.get("true") or "yes", "no": crit.get("false") or "no"}
        tasks[qid] = {"labels": labels, "multi_label": True, "cls_threshold": 0.0}
    return tasks


def to_answers(raw, questions):
    out = {}
    for qid, q in questions.items():
        scores = {label: max(float(s), 1e-9) for label, s in raw[qid]}
        total = sum(scores.values())
        probs = {label: round(s / total, 6) for label, s in scores.items()}
        top = max(probs, key=probs.get)
        a = {"type": q["type"], "probabilities": probs, "confidence": probs[top]}
        if q["type"] == "choice":
            a["choice"] = top
        elif q["type"] == "score":
            a["score"] = round(sum(int(label) * p for label, p in probs.items()), 4)
            a["level"] = int(top)
        else:
            a["noul"] = probs["yes"]
        out[qid] = a
    return out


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
            state, qs = req["state"], req["questions"]
            text = state if isinstance(state, str) else "\n".join(str(v) for v in state.values())
            with _lock:
                t0 = time.perf_counter()
                raw = MODEL.classify_text(text, to_tasks(qs), include_confidence=True, format_results=False)
                ms = (time.perf_counter() - t0) * 1000
            self._send(200, {
                "model": ARGS.model, "provider": "gliner-local", "answers": to_answers(raw, qs),
                "usage": {"input_tokens": 0, "cost": 0, "inference_ms": round(ms, 1)},
            })
        except Exception as e:  # noqa: BLE001 - surface any failure to the caller
            self._send(400, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8798)
    ap.add_argument("--model", default="fastino/GLiNER2.5-multi-Decide",
                    help="or fastino/GLiNER2.5-Decide (English, larger encoder)")
    ARGS = ap.parse_args()
    t0 = time.time()
    MODEL = AutoExtractor.from_pretrained(ARGS.model)
    print(f"[gliner] loaded {ARGS.model} in {time.time() - t0:.1f}s", flush=True)
    print(f"[gliner] listening on http://{ARGS.host}:{ARGS.port}/v1/systemone", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
