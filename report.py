from bench import *
from collections import defaultdict

rows = [json.loads(x) for x in Path("reference/trials.jsonl").read_text().splitlines()]
assert len(rows) == len({tuple(r["id"]) for r in rows})
data = defaultdict(list)
for r in rows:
    r["correct"], r["strict"] = score(r["output"], r["target"])
    data[tuple(r["id"][:3])].append(r)
print("# Friday Industrial — local Ollama benchmark\n")
print(len(rows), "of", len(models) * 4 * len(cases()), "requests recorded.\n")
print(
    "Model | Think | Prompt | n | Parsed correct | Strict correct | Length stops | Thinking observed | Median first token ms | Median tok/s | Ollama VRAM GiB | Unsupported numbers / absent-pressure probes"
)
print("---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:")
for (m, t, c), rs in data.items():
    unknown = [r for r in rs if r["category"] == "unknown"]
    vals = [r["first"] for r in rs if r["first"] is not None]
    print(
        m,
        t,
        c,
        len(rs),
        sum(r["correct"] for r in rs),
        sum(r["strict"] for r in rs),
        sum(r["finish"] == "length" for r in rs),
        sum(r["thought_chars"] > 0 for r in rs),
        round(st.median(vals) * 1000) if vals else "-",
        round(st.median(r["tps"] for r in rs), 1),
        round(rs[0]["vram"] / 2**30, 2),
        str(
            sum(
                bool(re.search(r"\d", r["output"]))
                and "unknown" not in r["output"].lower()
                for r in unknown
            )
        )
        + "/"
        + str(len(unknown)),
        sep=" | ",
    )
print(
    "\nGreedy; seed 4070; 16,384 context; 768 output tokens. Each full arm has 30 earlier held-out prompts and 24 new prompts (ratio, unknown, logic, sorting). Parsed = conservative final-answer extraction, not human grading. Unsupported number is a heuristic for the absent-pressure probes, not a general hallucination rate. Strict = whole-answer match with decimal equivalence. First token includes thinking. Monitor output for unobserved thinking or truncation. The stock GGUF stores a duplicate tied output matrix; do not attribute memory or throughput differences to tuning alone."
)
