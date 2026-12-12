package router

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/mmornati/system-one-router/internal/config"
	"github.com/mmornati/system-one-router/internal/decision"
)

func testConfig(t *testing.T) *config.Config {
	t.Helper()
	cfg, err := config.Load("../../config.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestScoreTiers(t *testing.T) {
	cfg := testConfig(t)
	cases := []struct {
		name     string
		topic    string
		cx, risk int
		conf     float64
		want     string
	}{
		{"trivial chat", "chat", 0, 0, 0.99, "qwen/qwen3.7-flash"},
		{"simple code", "code-gen", 1, 0, 0.99, "deepseek/deepseek-v4.1-flash-1017"},
		{"substantial debugging", "debugging", 2, 1, 0.99, "anthropic/claude-sonnet-5.5"},
		{"hard architecture", "architecture", 3, 1, 0.99, "anthropic/claude-opus-5.5"},
		{"low confidence bumps tier", "code-gen", 1, 0, 0.4, "openai/gpt-6-luna"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			sig := Signals{Topics: map[string]float64{c.topic: 1}, Primary: c.topic, Confidence: c.conf, Complexity: c.cx, Risk: c.risk}
			best, _, _ := Score(cfg, sig, Needs{InputTokens: 500}, Env{})
			if best == nil || best.ID != c.want {
				t.Fatalf("got %+v, want %s", best, c.want)
			}
		})
	}
}

func TestScoreConstraints(t *testing.T) {
	cfg := testConfig(t)
	sig := Signals{Topics: map[string]float64{"architecture": 1}, Confidence: 1, Complexity: 3, Risk: 2}

	// Opus budget exhausted: escalate to the best remaining model instead of failing.
	env := Env{SpentUSD: func(m string) float64 {
		if m == "anthropic/claude-opus-5.5" {
			return 100
		}
		return 0
	}}
	best, _, _ := Score(cfg, sig, Needs{InputTokens: 500}, env)
	if best.ID != "anthropic/claude-sonnet-5.5" || !strings.HasPrefix(best.Why, "escalated") {
		t.Fatalf("budget: got %+v", best)
	}

	// Local-only with no local model: nothing capable.
	if best, _, _ := Score(cfg, sig, Needs{LocalOnly: true}, Env{}); best != nil {
		t.Fatalf("local only: expected nil, got %+v", best)
	}

	// Context too large for everything.
	if best, _, _ := Score(cfg, sig, Needs{InputTokens: 5_000_000}, Env{}); best != nil {
		t.Fatalf("context: expected nil, got %+v", best)
	}
}

func TestLoadPenaltyShiftsChoice(t *testing.T) {
	cfg := testConfig(t)
	cfg.Routing.LoadPenalty = 10
	sig := Signals{Topics: map[string]float64{"chat": 1}, Confidence: 1}
	busy := Env{InFlight: func(m string) int {
		if m == "qwen/qwen3.7-flash" {
			return 5
		}
		return 0
	}}
	best, _, _ := Score(cfg, sig, Needs{InputTokens: 500}, busy)
	if best.ID == "qwen/qwen3.7-flash" {
		t.Fatalf("expected load to move traffic away from qwen, got %s", best.ID)
	}
}

func TestRequestStateAndPrivacy(t *testing.T) {
	r := Request{System: strings.Repeat("s", 5000), FirstUser: "hi", LastUser: strings.Repeat("x", 5000), UserTurns: 2}
	st := r.State(1500)
	total := 0
	for _, v := range st {
		total += len(v)
	}
	if total > 1600 {
		t.Fatalf("state too large: %d", total)
	}
	if !(Request{LastUser: "key AKIAIOSFODNN7EXAMPLE leaked"}).LooksPrivate() {
		t.Fatal("aws key not detected")
	}
	if (Request{LastUser: "write a regex for emails"}).LooksPrivate() {
		t.Fatal("false positive")
	}
}

type fakeProvider struct {
	name  string
	local bool
	res   *decision.Result
	err   error
	calls int
}

func (f *fakeProvider) Name() string       { return f.name }
func (f *fakeProvider) Local() bool        { return f.local }
func (f *fakeProvider) MaxStateChars() int { return 4000 }
func (f *fakeProvider) Decide(context.Context, map[string]string, map[string]decision.Question) (*decision.Result, error) {
	f.calls++
	return f.res, f.err
}

func jevAnswer(topic string, conf, cx, risk float64) *decision.Result {
	return &decision.Result{Answers: map[string]decision.Answer{
		"primary_topic": {Choice: topic, Confidence: conf, Probabilities: map[string]float64{topic: conf}},
		"complexity":    {Score: cx},
		"risk":          {Score: risk},
		"private_data":  {Noul: 0.02},
	}}
}

func TestRouteStickyAndFallback(t *testing.T) {
	cfg := testConfig(t)
	jev := &fakeProvider{name: "jev", res: jevAnswer("code-gen", 0.95, 1, 0.3)}
	rt := New(cfg, &decision.Selector{Mode: "jev", Providers: map[string]decision.Provider{"jev": jev}})

	first := rt.Route(context.Background(), Request{FirstUser: "write a csv parser", LastUser: "write a csv parser", UserTurns: 1}, "id-1")
	if first.Model != "deepseek/deepseek-v4.1-flash-1017" {
		t.Fatalf("first: %+v", first)
	}
	next := rt.Route(context.Background(), Request{FirstUser: "write a csv parser", LastUser: "now add tests", UserTurns: 2}, "id-2")
	if !next.Sticky || next.Model != first.Model || jev.calls != 1 {
		t.Fatalf("sticky: %+v calls=%d", next, jev.calls)
	}

	jev.err = errors.New("boom")
	fb := rt.Route(context.Background(), Request{FirstUser: "other", LastUser: "other", UserTurns: 1}, "id-3")
	if fb.Model != cfg.Routing.FallbackModel || fb.Error == "" {
		t.Fatalf("fallback: %+v", fb)
	}
}

func TestSelector(t *testing.T) {
	jev, laya := &fakeProvider{name: "jev"}, &fakeProvider{name: "laya", local: true}
	ps := map[string]decision.Provider{"jev": jev, "laya": laya}
	s := &decision.Selector{Mode: "auto", PrivatePolicy: "prefer_local", Providers: ps}
	if p, _ := s.Pick(false); p.Name() != "jev" {
		t.Fatal("auto public should use jev")
	}
	if p, _ := s.Pick(true); p.Name() != "laya" {
		t.Fatal("auto private should use laya")
	}
	strict := &decision.Selector{Mode: "jev", PrivatePolicy: "local_only", Providers: map[string]decision.Provider{"jev": jev}}
	if _, err := strict.Pick(true); err == nil {
		t.Fatal("local_only without local provider must fail")
	}
}

func TestEscalationTarget(t *testing.T) {
	cfg := testConfig(t)
	rt := New(cfg, &decision.Selector{})
	d := &Decision{Candidates: []Candidate{
		{ID: "anthropic/claude-opus-5.5", Skill: 0.95, EstCost: 0.1, Why: "no vision"},
		{ID: "anthropic/claude-sonnet-5.5", Skill: 0.85, EstCost: 0.05, Eligible: true},
		{ID: "openai/gpt-6-luna", Skill: 0.80, EstCost: 0.01, Why: "below quality floor"},
		{ID: "deepseek/deepseek-v4.1-flash-1017", Skill: 0.53, EstCost: 0.001, Eligible: true},
		{ID: "qwen/qwen3.7-flash", Skill: 0.50, EstCost: 0.0005, Eligible: true},
	}}
	cases := []struct {
		name, current string
		exclude       []string
		want          string
	}{
		{"cheapest clearly stronger, floor ignored", "qwen/qwen3.7-flash", nil, "openai/gpt-6-luna"},
		{"excluded models skipped", "qwen/qwen3.7-flash", []string{"openai/gpt-6-luna"}, "anthropic/claude-sonnet-5.5"},
		{"incapable model never picked", "anthropic/claude-sonnet-5.5", nil, ""},
		{"unknown current model", "nope", nil, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := rt.EscalationTarget(d, c.current, c.exclude); got != c.want {
				t.Fatalf("got %q, want %q", got, c.want)
			}
		})
	}

	// Nothing clears the margin: the most skilled stronger model still beats staying put.
	small := &Decision{Candidates: d.Candidates[3:]}
	if got := rt.EscalationTarget(small, "qwen/qwen3.7-flash", nil); got != "deepseek/deepseek-v4.1-flash-1017" {
		t.Fatalf("within margin: got %q", got)
	}
	// Private + local_only: no local model to escalate to.
	local := &Decision{Candidates: d.Candidates, Needs: Needs{LocalOnly: true}}
	if got := rt.EscalationTarget(local, "qwen/qwen3.7-flash", nil); got != "" {
		t.Fatalf("local only: got %q", got)
	}
	// Budget exhausted since routing.
	opus := &Decision{Candidates: []Candidate{{ID: "anthropic/claude-sonnet-5.5", Skill: 0.85, Eligible: true}, {ID: "anthropic/claude-opus-5.5", Skill: 0.95, Eligible: true}}}
	rt.Tracker.AddSpend("anthropic/claude-opus-5.5", 100)
	if got := rt.EscalationTarget(opus, "anthropic/claude-sonnet-5.5", nil); got != "" {
		t.Fatalf("budget: got %q", got)
	}
}

func TestCheckState(t *testing.T) {
	rt := New(testConfig(t), &decision.Selector{})
	st := rt.checkState(Request{System: strings.Repeat("s", 9000), LastUser: strings.Repeat("r", 9000)}, strings.Repeat("a", 9000), 6000)
	total := 0
	for _, v := range st {
		total += len(v)
	}
	if total > 6100 || len(st["answer"]) > 3100 || len(st["request"]) < 1500 || st["system_prompt"] == "" {
		t.Fatalf("state split: answer=%d request=%d system=%d", len(st["answer"]), len(st["request"]), len(st["system_prompt"]))
	}
	short := rt.checkState(Request{LastUser: "hi"}, strings.Repeat("a", 9000), 1500)
	if len(short["answer"]) < 1400 || short["request"] != "hi" {
		t.Fatalf("short request should leave the budget to the answer: %d", len(short["answer"]))
	}
}

func TestCheckPrivacy(t *testing.T) {
	jev := &fakeProvider{name: "jev", res: &decision.Result{Answers: map[string]decision.Answer{"answer_ok": {Noul: 0.3}}}}
	cfg := testConfig(t)
	cfg.Decision.Private = "local_only"
	rt := New(cfg, &decision.Selector{Mode: "jev", PrivatePolicy: "local_only", Providers: map[string]decision.Provider{"jev": jev}})
	d := &Decision{Signals: &Signals{Private: true}}
	if _, _, _, _, err := rt.Check(context.Background(), Request{LastUser: "x"}, "y", d); !errors.Is(err, ErrCheckSkipped) || jev.calls != 0 {
		t.Fatalf("private request checked remotely: err=%v calls=%d", err, jev.calls)
	}
	d.Signals.Private = false
	if _, _, _, _, err := rt.Check(context.Background(), Request{LastUser: "x"}, "your key: AKIAABCDEFGHIJKLMNOP", d); !errors.Is(err, ErrCheckSkipped) || jev.calls != 0 {
		t.Fatalf("answer quoting a secret checked remotely: err=%v calls=%d", err, jev.calls)
	}
	if p, _, _, prov, err := rt.Check(context.Background(), Request{LastUser: "x"}, "y", d); err != nil || p != 0.3 || prov != "jev" {
		t.Fatalf("public check: p=%v prov=%q err=%v", p, prov, err)
	}
}

func TestAnthropicAPINeedsExcludeLocalRuntimes(t *testing.T) {
	cfg := testConfig(t)
	local := config.Model{ID: "local/tiny", BaseURL: "http://127.0.0.1:11434/v1", Local: true, Context: 32768, Tools: true,
		DefaultSkill: 0.9, OutputMultiplier: 1}
	cfg.Models = append([]config.Model{local}, cfg.Models...)
	cfg.Decision.Private = "local_only"
	laya := &fakeProvider{name: "laya", local: true, res: jevAnswer("chat", 0.95, 0, 0)}
	rt := New(cfg, &decision.Selector{Mode: "laya", Providers: map[string]decision.Provider{"laya": laya}})
	ctx := context.Background()

	if d := rt.Route(ctx, Request{FirstUser: "hi", LastUser: "hi", UserTurns: 1}, "a"); d.Model != "local/tiny" {
		t.Fatalf("chat API should use the free local model: %+v", d)
	}
	// Same conversation over the Anthropic API: the sticky local model can't serve it.
	d := rt.Route(ctx, Request{FirstUser: "hi", LastUser: "more", UserTurns: 2, AnthropicAPI: true}, "b")
	if d.Sticky || d.Model == "local/tiny" || !d.Needs.AnthropicAPI {
		t.Fatalf("anthropic request routed to local runtime: %+v", d)
	}
	for _, c := range d.Candidates {
		if c.ID == "local/tiny" && c.Why != "no Anthropic API" {
			t.Fatalf("local candidate: %+v", c)
		}
	}

	// Private + local_only: no Anthropic-capable local model means refused; flagging it fixes that.
	secret := Request{FirstUser: "password: hunter2", LastUser: "password: hunter2", UserTurns: 1, AnthropicAPI: true}
	if d := rt.Route(ctx, secret, "c"); !d.Refused {
		t.Fatalf("private anthropic request not refused: %+v", d)
	}
	cfg.Models[0].Anthropic = true
	if d := rt.Route(ctx, secret, "d"); d.Refused || d.Model != "local/tiny" {
		t.Fatalf("anthropic-capable local model not used: %+v", d)
	}
}

func TestStickyDoesNotCarrySecretsOffMachine(t *testing.T) {
	cfg := testConfig(t)
	cfg.Decision.Private = "local_only"
	rt := New(cfg, &decision.Selector{Mode: "jev", PrivatePolicy: "local_only", Providers: map[string]decision.Provider{
		"jev": &fakeProvider{name: "jev", res: jevAnswer("chat", 0.95, 0, 0)}}})
	ctx := context.Background()
	d := rt.Route(ctx, Request{FirstUser: "hi", LastUser: "hi", UserTurns: 1}, "a")
	if d.Refused || d.Model == "" {
		t.Fatalf("first turn: %+v", d)
	}
	// Later turn: a tool result carries a secret. The remote sticky model must not get it.
	d = rt.Route(ctx, Request{FirstUser: "hi", LastUser: "go on", UserTurns: 3, Rest: "AWS_KEY=AKIAABCDEFGHIJKLMNOP"}, "b")
	if d.Sticky || !d.Refused {
		t.Fatalf("secret followed the sticky model: %+v", d)
	}
}

func TestRouteExplore(t *testing.T) {
	cfg := testConfig(t)
	cfg.Routing.Explore = 0.1
	cfg.Model("qwen/qwen3.7-flash").OutputMultiplier = 1 // keep it the cheapest model, just below the floor
	route := func(draw float64, topic string, cx, risk float64) *Decision {
		jev := &fakeProvider{name: "jev", res: jevAnswer(topic, 0.95, cx, risk)}
		rt := New(cfg, &decision.Selector{Mode: "jev", Providers: map[string]decision.Provider{"jev": jev}})
		rt.rand = func() float64 { return draw }
		return rt.Route(context.Background(), Request{LastUser: "write a csv parser", UserTurns: 1}, "id")
	}
	// Simple code-gen: deepseek wins; qwen is cheaper but below the floor, so a low draw explores it.
	if d := route(0.05, "code-gen", 1, 0.3); d.Model != "qwen/qwen3.7-flash" || !strings.HasPrefix(d.Reason, "explore: ") {
		t.Fatalf("explore: %s %q", d.Model, d.Reason)
	}
	if d := route(0.5, "code-gen", 1, 0.3); d.Model != "deepseek/deepseek-v4.1-flash-1017" {
		t.Fatalf("draw above rate: %s", d.Model)
	}
	// Too complex or risky: never explore.
	if d := route(0, "code-gen", 2, 0.3); strings.HasPrefix(d.Reason, "explore") {
		t.Fatalf("complex: %q", d.Reason)
	}
	if d := route(0, "code-gen", 1, 1.5); strings.HasPrefix(d.Reason, "explore") {
		t.Fatalf("risky: %q", d.Reason)
	}
	// Already the cheapest capable model: nothing cheaper to explore.
	if d := route(0, "chat", 0, 0); d.Model != "qwen/qwen3.7-flash" || strings.HasPrefix(d.Reason, "explore") {
		t.Fatalf("cheapest: %s %q", d.Model, d.Reason)
	}
	cfg.Routing.Explore = 0
	if d := route(0, "code-gen", 1, 0.3); d.Model != "deepseek/deepseek-v4.1-flash-1017" {
		t.Fatalf("off: %s", d.Model)
	}
}

func TestPriceTiers(t *testing.T) {
	p := config.Price{In: 0.03, Out: 0.13, Tiers: []config.PriceTier{
		{MinPromptTokens: 256000, In: 0.20, Out: 0.80},
		{MinPromptTokens: 32000, In: 0.10, Out: 0.40},
	}}
	for _, c := range []struct {
		tokens  int
		in, out float64
	}{{100, 0.03, 0.13}, {31999, 0.03, 0.13}, {32000, 0.10, 0.40}, {300000, 0.20, 0.80}} {
		if in, out := p.At(c.tokens); in != c.in || out != c.out {
			t.Errorf("At(%d) = %v/%v, want %v/%v", c.tokens, in, out, c.in, c.out)
		}
	}
}
