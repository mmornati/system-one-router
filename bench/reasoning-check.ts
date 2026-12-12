// Measures what cheap chat models really spend on trivial prompts: reasoning tokens, billed
// output tokens, cost and latency, per reasoning effort. The list price says little when a model
// thinks for 1k tokens before answering "hi"; this is the data behind `output_multiplier`.
// Run: node --env-file=.env bench/reasoning-check.ts [--models a,b] [--efforts low,none] [--n 8]
import { readFileSync } from "node:fs";

const KEY = process.env.OPENROUTER_KEY ?? process.env.OPENROUTER_API_KEY;
if (!KEY) throw new Error("OPENROUTER_KEY missing (run with --env-file=.env)");

const args = process.argv.slice(2);
const arg = (name: string, def: string) => (args.includes(name) ? args[args.indexOf(name) + 1] : def);
const MODELS = arg(
  "--models",
  "qwen/qwen3.7-flash,qwen/qwen4-35b-a3b,deepseek/deepseek-v4.1-flash-1017,openai/gpt-6-luna,anthropic/claude-haiku-5.5",
).split(",");
const EFFORTS = arg("--efforts", "low,none").split(","); // "low" is what the gateway sends at complexity 0-1
const N = Number(arg("--n", "8"));

type Case = { id: string; prompt: string; complexity: number; group: string };
const cases = (JSON.parse(readFileSync(new URL("./cases.json", import.meta.url), "utf8")) as Case[])
  .filter((c) => c.complexity === 0 && c.group === "core")
  .slice(0, N);

async function ask(model: string, effort: string, prompt: string) {
  const t0 = performance.now();
  const res = await fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: prompt }],
      reasoning: { effort },
      usage: { include: true },
      max_tokens: 4000,
    }),
  });
  const ms = performance.now() - t0;
  const body = await res.json();
  if (!res.ok || body.error) return { error: `${res.status} ${JSON.stringify(body.error ?? body).slice(0, 160)}` };
  const u = body.usage ?? {};
  return {
    ms,
    out: u.completion_tokens ?? 0,
    reasoning: u.completion_tokens_details?.reasoning_tokens ?? 0,
    cost: u.cost ?? 0,
  };
}

const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

console.log(`${cases.length} trivial prompts (complexity 0, core group)\n`);
console.log("| Model | Effort | Output tokens (mean) | of which reasoning | Visible answer | Multiplier | Cost / 1k prompts | Latency p50 |");
console.log("|---|---|---|---|---|---|---|---|");
for (const model of MODELS) {
  for (const effort of EFFORTS) {
    const rows = await Promise.all(cases.map((c) => ask(model, effort, c.prompt)));
    const ok = rows.filter((r): r is Exclude<typeof r, { error: string }> => !("error" in r));
    if (ok.length === 0) {
      console.log(`| ${model} | ${effort} | error: ${(rows[0] as { error: string }).error} | | | | | |`);
      continue;
    }
    const out = mean(ok.map((r) => r.out));
    const reasoning = mean(ok.map((r) => r.reasoning));
    const visible = Math.max(out - reasoning, 1);
    console.log(
      `| ${model} | ${effort} | ${out.toFixed(0)} | ${reasoning.toFixed(0)} | ${visible.toFixed(0)} | ${(out / visible).toFixed(1)}× | $${(1000 * mean(ok.map((r) => r.cost))).toFixed(3)} | ${median(ok.map((r) => r.ms)).toFixed(0)} ms |` +
        (ok.length < rows.length ? ` (${rows.length - ok.length} errors)` : ""),
    );
  }
}
