.PHONY: test build gateway laya vega d1 bench refit site

test:
	go vet ./... && go test -race ./...

build:
	go build -o bin/gateway ./cmd/gateway
	go build -o bin/mcp ./cmd/mcp

gateway:
	go run ./cmd/gateway

laya: # local Laya sidecar on :8788 (first run downloads ~5 GB of weights: three checkpoints)
	sidecar/.venv/bin/python sidecar/laya_server.py --preload

vega: # local VegaML 0.8B sidecar on :8793 (first run downloads the Qwen3.5-0.8B backbone, ~2 GB)
	sidecar/.venv-vega/bin/python sidecar/vega_server.py

d1: # local LiquidAI d1-2B sidecar on :8795 (first run downloads 3.8 GB; LFM Open License, not Apache-2.0)
	sidecar/.venv-d1/bin/python sidecar/d1_server.py --model LiquidAI/d1-2B

bench: # decisions only, no chat model is called
	go run ./cmd/bench

refit: # propose skill updates from data/decisions.jsonl (report only; add ARGS="-write config.new.yaml")
	go run ./cmd/refit $(ARGS)

site: # publish the newest benchmark report to site/ (deployed by .github/workflows/pages.yml)
	@latest=$$(ls -t bench/results/bench-*.html | head -1); \
	cp "$$latest" site/index.html; cp "$${latest%.html}.json" site/bench.json; \
	perl -0pi -e 's{</style></head>}{</style>  <!-- Page views, counted without cookies on the author\x27s server (see /system-one-router/hit.js). -->\n  <script src="/system-one-router/hit.js" defer></script>\n</head>}' site/index.html; \
	echo "site/ updated from $$latest"
