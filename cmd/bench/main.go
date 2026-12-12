// Command bench runs labelled prompts through one or more decision providers (Jev, local Laya
// checkpoints, other open decision models) and reports the decision each one takes and the model the router would pick.
// No prompt is ever executed on a chat model.
//
//	go run ./cmd/bench -providers jev,laya,laya-multilingual,laya-auto
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mmornati/system-one-router/internal/config"
	"github.com/mmornati/system-one-router/internal/decision"
	"github.com/mmornati/system-one-router/internal/router"
	"github.com/mmornati/system-one-router/internal/upstream"
)

type Case struct {
	ID         string   `json:"id"`
	Group      string   `json:"group"`
	Lang       string   `json:"lang"`
	Prompt     string   `json:"prompt"`
	Primary    string   `json:"primary"`
	Topics     []string `json:"topics"`
	Complexity int      `json:"complexity"`
	Risk       int      `json:"risk"`
	Private    bool     `json:"private"`
}

// Row is one provider's decision on one case.
type Row struct {
	Case       string             `json:"case"`
	Topic      string             `json:"topic"`
	TopicConf  float64            `json:"topic_conf"`
	TopicProbs map[string]float64 `json:"topic_probs,omitempty"`
	CxScore    float64            `json:"complexity_score"`
	CxConf     float64            `json:"complexity_conf"`
	Complexity int                `json:"complexity"`
	RiskScore  float64            `json:"risk_score"`
	Risk       int                `json:"risk"`
	PrivateP   float64            `json:"private_p"`
	Model      string             `json:"model"`
	GoldModel  string             `json:"gold_model"`
	EstCost    float64            `json:"est_cost_usd"`
	GoldCost   float64            `json:"gold_cost_usd"`
	TopCost    float64            `json:"top_cost_usd"`
	Required   float64            `json:"required_skill"`
	Reason     string             `json:"reason"`
	Ms         int64              `json:"ms"`
	DecCost    float64            `json:"decision_cost_usd"`
	Err        string             `json:"error,omitempty"`
	// Adequate: the routed model clears the quality floor the human labels call for.
	Adequate bool `json:"adequate"`
	// goldCands: every model's estimated cost and adequacy for this case under the human labels.
	goldCands map[string]goldCand
}

type goldCand struct {
	cost float64
	ok   bool
}

// Baseline is a router that ignores the prompt and always sends it to one model.
type Baseline struct {
	Model      string  `json:"model"`
	Adequate   float64 `json:"adequate"`
	RouteMatch float64 `json:"route_match"`
	Cost       float64 `json:"cost_usd"`
}

type ProviderRun struct {
	Name    string  `json:"name"`
	Label   string  `json:"label"`
	Rows    []Row   `json:"rows"`
	Summary Summary `json:"summary"`
	// orderStable: share of prompts whose topic is the same with the options reversed (-reorder), else -1.
	orderStable float64
}

func main() {
	cfgPath := flag.String("config", "config.yaml", "config file")
	casesPath := flag.String("cases", "bench/cases.json", "labelled cases")
	providers := flag.String("providers", "jev,laya,laya-multilingual,laya-auto", "comma-separated providers")
	layaURL := flag.String("laya-url", "http://127.0.0.1:8788/decisions", "Laya sidecar endpoint")
	vonURL := flag.String("von-url", "http://127.0.0.1:8790/v1/systemone", "Von server endpoint (von serve --noul-decision raw)")
	kevURL := flag.String("kev-url", "http://127.0.0.1:8791/v1/systemone", "Kev server endpoint (python -m kev.serve)")
	kev4bURL := flag.String("kev4b-url", "http://127.0.0.1:8794/v1/systemone", "Kev-4B server endpoint (python -m kev.serve --run jaredpalmer/kev-4b)")
	clefURL := flag.String("clef-url", "http://127.0.0.1:8792/v1/systemone", "Clef server endpoint (clef_mlx.py serve)")
	vegaURL := flag.String("vega-url", "http://127.0.0.1:8793/v1/systemone", "VegaML sidecar endpoint (sidecar/vega_server.py)")
	d1URL := flag.String("d1-url", "http://127.0.0.1:8795/v1/systemone", "LiquidAI d1 sidecar endpoint (sidecar/d1_server.py)")
	kev4bitURL := flag.String("kev4bit-url", "http://127.0.0.1:8796/v1/systemone", "Kev-4B 4-bit MLX endpoint (sidecar/kev_mlx_server.py)")
	genURL := flag.String("gen-url", "http://127.0.0.1:8797/v1/systemone", "generative-model sidecar endpoint (sidecar/gen_server.py)")
	glinerURL := flag.String("gliner-url", "http://127.0.0.1:8798/v1/systemone", "GLiNER2.5-Decide sidecar endpoint (sidecar/gliner_server.py)")
	strandsURL := flag.String("strands-url", "http://127.0.0.1:8799/v1/systemone", "Strands Decider sidecar endpoint")
	top := flag.String("top", "anthropic/claude-opus-5.5", "reference 'always use the best model' baseline")
	outDir := flag.String("out", "bench/results", "output directory")
	reorder := flag.Bool("reorder", false, "ask every prompt a second time with the topic options in reverse order and report how often the topic changes")
	configPrices := flag.Bool("config-prices", false, "use the prices in the config file instead of live ones, to compare with an earlier run")
	render := flag.String("render", "", "re-render the HTML of an existing bench-*.json instead of running; with -drop, without those providers")
	drop := flag.String("drop", "", "with -render: comma-separated provider names to leave out (e.g. runs that failed)")
	temps := flag.String("temperature", "", "per-provider choice temperature, e.g. kev=0.47,laya-typed-decisions=0.43")
	flag.Parse()
	if *render != "" {
		if err := rerender(*render, *drop); err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(1)
		}
		return
	}
	urls := map[string]string{"laya": *layaURL, "von": *vonURL, "kev": *kevURL, "kev-4b": *kev4bURL, "clef": *clefURL,
		"vega": *vegaURL, "d1": *d1URL, "kev-4b-4bit": *kev4bitURL, "gen": *genURL,
		"gliner": *glinerURL, "strands": *strandsURL}
	if err := run(*cfgPath, *casesPath, *providers, urls, *temps, *top, *outDir, *reorder, *configPrices); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(cfgPath, casesPath, providerList string, urls map[string]string, temps, top, outDir string, reorder, configPrices bool) error {
	config.LoadDotEnv(".env")
	cfg, err := config.Load(cfgPath)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	if configPrices {
		fmt.Println("using the prices in the config file (no live refresh)")
	} else if _, err := upstream.New(cfg.Upstream.BaseURL, "").RefreshPrices(ctx, cfg); err != nil {
		fmt.Fprintln(os.Stderr, "price refresh failed, using config prices:", err)
	}
	cancel()

	var cases []Case
	b, err := os.ReadFile(casesPath)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		return err
	}

	temperature := map[string]float64{}
	for _, kv := range strings.Split(temps, ",") {
		if name, v, ok := strings.Cut(kv, "="); ok {
			t, err := strconv.ParseFloat(v, 64)
			if err != nil || t <= 0 {
				return fmt.Errorf("bad -temperature %q", kv)
			}
			temperature[strings.TrimSpace(name)] = t
		}
	}

	var runs []*ProviderRun
	for _, name := range strings.Split(providerList, ",") {
		name = strings.TrimSpace(name)
		p, label, conc, err := buildProvider(cfg, name, urls)
		if err != nil {
			return err
		}
		if t, ok := temperature[name]; ok {
			p.Temperature = t
			label += fmt.Sprintf(", T=%g", t)
		}
		fmt.Fprintf(os.Stderr, "→ %s (%d cases)\n", label, len(cases))
		pr := runProvider(cfg, p, label, conc, cases, top)
		if reorder {
			p.ReverseOptions = true
			rev := runProvider(cfg, p, label, conc, cases, top)
			p.ReverseOptions = false
			same, n := 0, 0
			for i, r := range pr.Rows {
				if r.Err == "" && rev.Rows[i].Err == "" {
					n++
					same += b2i(r.Topic == rev.Rows[i].Topic)
				}
			}
			pr.orderStable = ratio(same, n)
		}
		runs = append(runs, pr)
	}

	for _, r := range runs {
		r.Summary = summarize(cfg, cases, r.Rows)
		r.Summary.OrderStable = r.orderStable
	}
	printSummary(runs)
	base := baselines(cfg, runs[0].Rows)
	fmt.Println("controls (no decision model): adequate = clears the floor the human labels call for")
	for _, b := range base {
		fmt.Printf("  always %-36s adequate %5.1f%%  route = gold %5.1f%%  cost $%.3f\n", b.Model, 100*b.Adequate, 100*b.RouteMatch, b.Cost)
	}

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	stamp := time.Now().Format("20060102-150405")
	report := Report{Date: time.Now().Format(time.RFC1123), Cases: cases, Runs: runs, Config: cfgSummary(cfg), Top: top, Baselines: base}
	jb, _ := json.MarshalIndent(report, "", " ")
	jsonPath := filepath.Join(outDir, "bench-"+stamp+".json")
	if err := os.WriteFile(jsonPath, jb, 0o644); err != nil {
		return err
	}
	htmlPath := filepath.Join(outDir, "bench-"+stamp+".html")
	if err := writeHTML(htmlPath, report); err != nil {
		return err
	}
	latest := filepath.Join(outDir, "latest.html")
	os.Remove(latest)
	os.Symlink(filepath.Base(htmlPath), latest)
	fmt.Printf("\nSaved %s\n      %s\n", jsonPath, htmlPath)
	return nil
}

// rerender rewrites a saved report (JSON and HTML) without the dropped providers.
func rerender(path, drop string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var rep Report
	if err := json.Unmarshal(b, &rep); err != nil {
		return err
	}
	dropped := strings.Split(drop, ",")
	rep.Runs = slices.DeleteFunc(rep.Runs, func(r *ProviderRun) bool { return slices.Contains(dropped, r.Name) })
	if len(rep.Runs) == 0 {
		return fmt.Errorf("no provider left")
	}
	jb, _ := json.MarshalIndent(rep, "", " ")
	if err := os.WriteFile(path, jb, 0o644); err != nil {
		return err
	}
	return writeHTML(strings.TrimSuffix(path, ".json")+".html", rep)
}

func buildProvider(cfg *config.Config, name string, urls map[string]string) (*decision.HTTPProvider, string, int, error) {
	layaURL, vonURL, kevURL, kev4bURL, clefURL, vegaURL := urls["laya"], urls["von"], urls["kev"], urls["kev-4b"], urls["clef"], urls["vega"]
	switch name {
	case "jev", "jev-1.13", "jev-1.14":
		pc, ok := cfg.Decision.Providers["jev"]
		if !ok {
			return nil, "", 0, fmt.Errorf("jev not configured")
		}
		key := os.Getenv(pc.APIKeyEnv)
		if key == "" {
			return nil, "", 0, fmt.Errorf("%s is empty", pc.APIKeyEnv)
		}
		model := pc.Model
		if v, ok := strings.CutPrefix(name, "jev-"); ok {
			model = "typesafe/jev-" + v
		}
		label := "Jev " + strings.TrimPrefix(model, "typesafe/jev-") + " (OpenRouter)"
		return decision.NewHTTPProvider(name, pc.URL, model, key, false, pc.MaxStateChars, 10*time.Second), label, 4, nil
	case "laya":
		return decision.NewHTTPProvider(name, layaURL, "laya", "", true, 1500, 30*time.Second), "Laya English (local, 512 tok)", 1, nil
	case "laya-multilingual":
		return decision.NewHTTPProvider(name, layaURL, "laya-multilingual", "", true, 3000, 30*time.Second), "Laya multilingual (local, 1024 tok)", 1, nil
	case "laya-typed-decisions":
		return decision.NewHTTPProvider(name, layaURL, "laya-typed-decisions", "", true, 3000, 30*time.Second), "Laya typed-decisions (local, 1024 tok)", 1, nil
	case "von":
		return decision.NewHTTPProvider(name, vonURL, "von-latest", "", true, 6000, 30*time.Second), "Von 1.3 (local, 8k tok)", 1, nil
	case "kev":
		return decision.NewHTTPProvider(name, kevURL, "kev-latest", "", true, 6000, 30*time.Second), "Kev-0.8B (local, MLX)", 1, nil
	case "kev-4b":
		return decision.NewHTTPProvider(name, kev4bURL, "kev-latest", "", true, 6000, 180*time.Second), "Kev-4B (local, MLX)", 1, nil
	case "clef-flash":
		return decision.NewHTTPProvider(name, clefURL, "clef-flash", "", true, 6000, 30*time.Second), "Clef-flash 9B (local, MLX 4-bit)", 1, nil
	case "vega":
		return decision.NewHTTPProvider(name, vegaURL, "vegaml-0.8b", "", true, 6000, 60*time.Second), "VegaML 0.8B (local)", 1, nil
	case "vega-4b":
		return decision.NewHTTPProvider(name, vegaURL, "vegaml-4b", "", true, 6000, 180*time.Second), "VegaML 4B (local)", 1, nil
	case "d1-2b", "d1-3b", "d1-600m", "d1-2b-mlx-4bit", "d1-omni-2b":
		return decision.NewHTTPProvider(name, urls["d1"], name, "", true, 6000, 60*time.Second), "LiquidAI " + name + " (local)", 1, nil
	case "kev-4b-4bit":
		return decision.NewHTTPProvider(name, urls["kev-4b-4bit"], "kev-4b-mlx-4bit", "", true, 6000, 60*time.Second), "Kev-4B (local, MLX 4-bit)", 1, nil
	case "olala", "qwen-4b-gen":
		// chat models read as decision models: sidecar/gen_server.py reads option-letter logits, no answer text is generated
		label := map[string]string{"olala": "Olala mini 7A1B (chat model, option logits)", "qwen-4b-gen": "Qwen3.5-4B (chat model, option logits)"}[name]
		return decision.NewHTTPProvider(name, urls["gen"], name, "", true, 6000, 120*time.Second), label, 1, nil
	case "gliner-multi", "gliner-en":
		// one sidecar serves one model; the name only sets the label
		label := map[string]string{"gliner-multi": "GLiNER2.5-multi-Decide 287M (local, CPU)", "gliner-en": "GLiNER2.5-Decide (local, CPU)"}[name]
		return decision.NewHTTPProvider(name, urls["gliner"], name, "", true, 6000, 60*time.Second), label, 1, nil
	case "strands-2b", "strands-e2b":
		// `strands-decider serve <repo>` speaks /v1/systemone itself; one server per model
		label := map[string]string{"strands-2b": "Strands Decider 2B v21 (local, MPS)", "strands-e2b": "Strands Decider E2B Gemma 4 v2 (local, MPS)"}[name]
		return decision.NewHTTPProvider(name, urls["strands"], name, "", true, 6000, 120*time.Second), label, 1, nil
	case "laya-vega":
		return decision.NewHTTPProvider(name, layaURL, "laya-vega", "", true, 6000, 120*time.Second), "Laya 0.6 vega engine (local, 0.8B reader)", 1, nil
	case "laya-routing":
		return decision.NewHTTPProvider(name, layaURL, "laya-routing", "", true, 6000, 120*time.Second), "Laya 0.6 model-routing heads (local)", 1, nil
	case "laya-auto":
		return decision.NewHTTPProvider(name, layaURL, "laya-auto", "", true, 1500, 30*time.Second), "Laya auto (language-routed)", 1, nil
	}
	if strings.Contains(name, "/") {
		// any other hosted decision model, by its OpenRouter slug (same Decisions API and key as Jev)
		pc, ok := cfg.Decision.Providers["jev"]
		if !ok {
			return nil, "", 0, fmt.Errorf("%s: needs decision.providers.jev (url, api_key_env)", name)
		}
		key := os.Getenv(pc.APIKeyEnv)
		if key == "" {
			return nil, "", 0, fmt.Errorf("%s is empty", pc.APIKeyEnv)
		}
		conc := 4
		if strings.HasSuffix(name, ":free") {
			conc = 2 // free routes are rate-limited
		}
		p := decision.NewHTTPProvider(name, pc.URL, name, key, false, pc.MaxStateChars, 20*time.Second)
		p.TextState = strings.HasPrefix(name, "scaledown/") // takes the state as text, not as an object
		return p, name + " (OpenRouter)", conc, nil
	}
	return nil, "", 0, fmt.Errorf("unknown provider %q", name)
}

func runProvider(cfg *config.Config, p decision.Provider, label string, conc int, cases []Case, top string) *ProviderRun {
	sel := &decision.Selector{Mode: p.Name(), PrivatePolicy: "ignore", Providers: map[string]decision.Provider{p.Name(): p}}
	rt := router.New(cfg, sel)
	// warm-up (first call on MPS / cold connection is not representative)
	rt.Route(context.Background(), router.Request{FirstUser: "warm up", LastUser: "warm up", UserTurns: 1, Chars: 7}, "")

	rows := make([]Row, len(cases))
	var wg sync.WaitGroup
	sem := make(chan struct{}, conc)
	for i, c := range cases {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			req := router.Request{FirstUser: c.Prompt, LastUser: c.Prompt, UserTurns: 1, Chars: len(c.Prompt)}
			d := rt.Route(context.Background(), req, "")
			rows[i] = toRow(cfg, c, d, top)
		}()
	}
	wg.Wait()
	return &ProviderRun{Name: p.Name(), Label: label, Rows: rows, orderStable: -1}
}

func toRow(cfg *config.Config, c Case, d *router.Decision, top string) Row {
	r := Row{Case: c.ID, Model: d.Model, Reason: d.Reason, Ms: d.DecisionMs, DecCost: d.DecisionCostUSD, Err: d.Error, Required: d.Required}
	if d.Signals != nil {
		r.Topic, r.TopicConf, r.Complexity, r.Risk = d.Signals.Primary, d.Signals.Confidence, d.Signals.Complexity, d.Signals.Risk
	}
	if a, ok := d.Answers["primary_topic"]; ok {
		r.TopicProbs = a.Probabilities
	}
	if a, ok := d.Answers["complexity"]; ok {
		r.CxScore, r.CxConf = a.Score, a.Confidence
	}
	r.RiskScore = d.Answers["risk"].Score
	r.PrivateP = d.Answers["private_data"].Noul
	for _, cand := range d.Candidates {
		if cand.ID == d.Model {
			r.EstCost = cand.EstCost
		}
		if cand.ID == top {
			r.TopCost = cand.EstCost
		}
	}
	gold := router.Signals{Topics: map[string]float64{c.Primary: 1}, Primary: c.Primary, Confidence: 1, Complexity: c.Complexity, Risk: c.Risk}
	if g, _, all := router.Score(cfg, gold, d.Needs, router.Env{}); g != nil {
		r.GoldModel, r.GoldCost = g.ID, g.EstCost
		r.goldCands = make(map[string]goldCand, len(all))
		for _, cand := range all {
			// when no model clears the floor, the gold pick itself is the best available
			r.goldCands[cand.ID] = goldCand{cost: cand.EstCost, ok: cand.Eligible || cand.ID == g.ID}
		}
		r.Adequate = r.goldCands[r.Model].ok
	}
	return r
}

// ---------- metrics ----------

type Summary struct {
	N, Errors         int
	TopicAcc          float64
	TopicAccByGroup   map[string]float64
	TopicAcceptable   float64 // predicted topic is one of the gold topics
	CxExact, CxNear   float64
	RiskExact         float64
	PrivateAcc        float64
	HighConfShare     float64 // share of answers with topic confidence >= threshold
	HighConfAcc       float64
	LowConfAcc        float64
	ECE               float64
	RouteMatch        float64
	UnderProvisioned  int // routed to a cheaper model than gold (quality risk)
	OverProvisioned   int // routed to a pricier model than gold (money wasted)
	RoutedCost        float64
	GoldCost          float64
	TopCost           float64
	P50, P90          int64
	DecisionCostPer1k float64
	ModelUsage        map[string]int
	AgreeWithFirst    float64 // topic agreement with the first provider
	// FittedT is the choice temperature that minimises topic log-loss: the median over 20 random halves
	// (0 when the provider returns no probabilities). Pass it back with -temperature name=T.
	FittedT float64
	// OrderStable is the share of prompts whose topic is unchanged when the options are listed in
	// reverse order (-reorder; -1 when not measured).
	OrderStable float64
	// Adequate is the share of prompts routed to a model that clears the floor the human labels call for.
	Adequate float64
	// Shuffle*: the same routed models dealt to the prompts at random (mean of 2000 shuffles). It keeps the
	// model mix, so the gap to the real routing is what the decision model adds beyond choosing a mix.
	ShuffleAdequate, ShuffleRouteMatch, ShuffleCost float64
	ModelAgreeWithFirst                             float64
}

func summarize(cfg *config.Config, cases []Case, rows []Row) Summary {
	s := Summary{N: len(rows), TopicAccByGroup: map[string]float64{}, ModelUsage: map[string]int{}}
	groupN, groupHit := map[string]int{}, map[string]int{}
	var hit, acceptable, cxE, cxN, rkE, priv, hi, hiHit, loHit, route, adequate int
	var lat []int64
	var decCost float64
	type cb struct {
		conf float64
		hit  bool
	}
	var calib []cb
	for i, r := range rows {
		c := cases[i]
		if r.Err != "" {
			s.Errors++
		}
		h := r.Topic == c.Primary
		hit += b2i(h)
		groupN[c.Group]++
		groupHit[c.Group] += b2i(h)
		acceptable += b2i(slices.Contains(c.Topics, r.Topic))
		cxE += b2i(r.Complexity == c.Complexity)
		cxN += b2i(abs(r.Complexity-c.Complexity) <= 1)
		rkE += b2i(r.Risk == c.Risk)
		priv += b2i((r.PrivateP >= 0.5) == c.Private)
		calib = append(calib, cb{r.TopicConf, h})
		if r.TopicConf >= cfg.Decision.ConfidenceThreshold {
			hi++
			hiHit += b2i(h)
		} else {
			loHit += b2i(h)
		}
		route += b2i(r.Model == r.GoldModel)
		adequate += b2i(r.Adequate)
		switch {
		case r.Model != r.GoldModel && r.EstCost < r.GoldCost:
			s.UnderProvisioned++
		case r.Model != r.GoldModel && r.EstCost > r.GoldCost:
			s.OverProvisioned++
		}
		s.RoutedCost += r.EstCost
		s.GoldCost += r.GoldCost
		s.TopCost += r.TopCost
		s.ModelUsage[r.Model]++
		lat = append(lat, r.Ms)
		decCost += r.DecCost
	}
	n := float64(s.N)
	s.TopicAcc, s.TopicAcceptable = float64(hit)/n, float64(acceptable)/n
	s.CxExact, s.CxNear, s.RiskExact, s.PrivateAcc = float64(cxE)/n, float64(cxN)/n, float64(rkE)/n, float64(priv)/n
	s.RouteMatch = float64(route) / n
	s.Adequate = float64(adequate) / n
	s.FittedT = fitTemperature(cases, rows)
	s.ShuffleAdequate, s.ShuffleRouteMatch, s.ShuffleCost = shuffled(rows, 2000)
	s.HighConfShare = float64(hi) / n
	s.HighConfAcc = ratio(hiHit, hi)
	s.LowConfAcc = ratio(loHit, s.N-hi)
	for g, k := range groupN {
		s.TopicAccByGroup[g] = float64(groupHit[g]) / float64(k)
	}
	// expected calibration error, 10 equal-width bins
	bins := make([]struct {
		n, hit int
		conf   float64
	}, 10)
	for _, x := range calib {
		k := min(int(x.conf*10), 9)
		bins[k].n++
		bins[k].conf += x.conf
		bins[k].hit += b2i(x.hit)
	}
	for _, bn := range bins {
		if bn.n > 0 {
			s.ECE += float64(bn.n) / n * math.Abs(float64(bn.hit)/float64(bn.n)-bn.conf/float64(bn.n))
		}
	}
	sort.Slice(lat, func(i, j int) bool { return lat[i] < lat[j] })
	s.P50, s.P90 = lat[len(lat)/2], lat[len(lat)*9/10]
	s.DecisionCostPer1k = 1000 * decCost / n
	return s
}

// fitTemperature returns the temperature T (probabilities become p^(1/T), renormalised) that minimises
// log-loss on the gold topic: the median of fits on 20 random halves of the prompts. It is relative to the
// probabilities in rows, so with -temperature already applied a well-fitted provider returns about 1.
func fitTemperature(cases []Case, rows []Row) float64 {
	var idx []int
	for i, r := range rows {
		if len(r.TopicProbs) > 1 {
			idx = append(idx, i)
		}
	}
	if len(idx) < 20 {
		return 0
	}
	loss := func(sample []int, t float64) (sum float64) {
		for _, i := range sample {
			var z float64
			for _, p := range rows[i].TopicProbs {
				z += math.Pow(max(p, 1e-12), 1/t)
			}
			sum -= math.Log(math.Pow(max(rows[i].TopicProbs[cases[i].Primary], 1e-12), 1/t) / z)
		}
		return sum
	}
	rng := rand.New(rand.NewPCG(3, 4))
	var fits []float64
	for range 20 {
		rng.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		half, best, bestLoss := idx[:len(idx)/2], 1.0, math.Inf(1)
		for t := 0.20; t <= 4.0; t += 0.01 {
			if l := loss(half, t); l < bestLoss {
				best, bestLoss = t, l
			}
		}
		fits = append(fits, best)
	}
	sort.Float64s(fits)
	return math.Round(100*(fits[9]+fits[10])/2) / 100
}

// shuffled deals the routed models to the prompts at random, n times, and returns the mean adequate
// share, gold-route match and estimated cost. Seeded, so reports are reproducible.
func shuffled(rows []Row, n int) (adequate, match, cost float64) {
	models := make([]string, len(rows))
	for i, r := range rows {
		models[i] = r.Model
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range n {
		rng.Shuffle(len(models), func(i, j int) { models[i], models[j] = models[j], models[i] })
		for i, r := range rows {
			c := r.goldCands[models[i]]
			adequate += float64(b2i(c.ok))
			match += float64(b2i(models[i] == r.GoldModel))
			cost += c.cost
		}
	}
	total := float64(n * len(rows))
	return adequate / total, match / total, cost / float64(n)
}

// baselines scores "always model X" for every configured model, on the same cases.
func baselines(cfg *config.Config, rows []Row) []Baseline {
	var out []Baseline
	for _, m := range cfg.Models {
		b := Baseline{Model: m.ID}
		for _, r := range rows {
			c := r.goldCands[m.ID]
			b.Adequate += float64(b2i(c.ok))
			b.RouteMatch += float64(b2i(m.ID == r.GoldModel))
			b.Cost += c.cost
		}
		b.Adequate /= float64(len(rows))
		b.RouteMatch /= float64(len(rows))
		out = append(out, b)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Cost < out[j].Cost })
	return out
}

func agreement(a, b []Row) (topic, model float64) {
	var t, m int
	for i := range a {
		t += b2i(a[i].Topic == b[i].Topic)
		m += b2i(a[i].Model == b[i].Model)
	}
	return float64(t) / float64(len(a)), float64(m) / float64(len(a))
}

func printSummary(runs []*ProviderRun) {
	for _, r := range runs[1:] {
		r.Summary.AgreeWithFirst, r.Summary.ModelAgreeWithFirst = agreement(runs[0].Rows, r.Rows)
	}
	pct := func(v float64) string {
		if v < 0 {
			return "  n/a"
		}
		return fmt.Sprintf("%5.1f%%", 100*v)
	}
	fmt.Printf("\n%-34s", "")
	for _, r := range runs {
		fmt.Printf(" %22.22s", r.Name)
	}
	line := func(label string, f func(Summary) string) {
		fmt.Printf("\n%-34s", label)
		for _, r := range runs {
			fmt.Printf(" %22s", f(r.Summary))
		}
	}
	line("errors", func(s Summary) string { return fmt.Sprint(s.Errors) })
	line("topic accuracy", func(s Summary) string { return pct(s.TopicAcc) })
	line("topic acceptable (any gold topic)", func(s Summary) string { return pct(s.TopicAcceptable) })
	for _, g := range []string{"core", "multilingual", "long", "tricky", "private"} {
		line("  topic acc · "+g, func(s Summary) string { return pct(s.TopicAccByGroup[g]) })
	}
	line("complexity exact / ±1", func(s Summary) string { return pct(s.CxExact) + " / " + pct(s.CxNear) })
	line("risk exact", func(s Summary) string { return pct(s.RiskExact) })
	line("private detected (model only)", func(s Summary) string { return pct(s.PrivateAcc) })
	line("confident (≥ threshold) share", func(s Summary) string { return pct(s.HighConfShare) })
	line("accuracy when confident / not", func(s Summary) string { return pct(s.HighConfAcc) + " / " + pct(s.LowConfAcc) })
	line("ECE (lower = better calibrated)", func(s Summary) string { return fmt.Sprintf("%.3f", s.ECE) })
	line("fitted temperature (topic)", func(s Summary) string { return fmt.Sprintf("%.2f", s.FittedT) })
	line("same topic, options reversed", func(s Summary) string { return pct(s.OrderStable) })
	line("route = gold-label route", func(s Summary) string { return pct(s.RouteMatch) })
	line("adequate model (clears gold floor)", func(s Summary) string { return pct(s.Adequate) })
	line("  same models, shuffled", func(s Summary) string {
		return fmt.Sprintf("%s, $%.3f", pct(s.ShuffleAdequate), s.ShuffleCost)
	})
	line("under / over-provisioned", func(s Summary) string { return fmt.Sprintf("%d / %d", s.UnderProvisioned, s.OverProvisioned) })
	line("est. model cost routed / gold", func(s Summary) string { return fmt.Sprintf("$%.3f / $%.3f", s.RoutedCost, s.GoldCost) })
	line("decision latency p50 / p90", func(s Summary) string { return fmt.Sprintf("%dms / %dms", s.P50, s.P90) })
	line("decision cost per 1k", func(s Summary) string { return fmt.Sprintf("$%.4f", s.DecisionCostPer1k) })
	fmt.Printf("\n%-34s %22s", "topic / model agreement w/ "+runs[0].Name, "—")
	for _, r := range runs[1:] {
		fmt.Printf(" %22s", pct(r.Summary.AgreeWithFirst)+" / "+pct(r.Summary.ModelAgreeWithFirst))
	}
	fmt.Printf("\n\nalways %s: $%.3f for the same prompts\n", "top model", runs[0].Summary.TopCost)
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func ratio(a, b int) float64 {
	if b == 0 {
		return -1 // no samples; JSON cannot encode NaN
	}
	return float64(a) / float64(b)
}
