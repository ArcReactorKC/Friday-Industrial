import time, json, urllib.request as u, urllib.error, re, statistics as st, os, sys, subprocess as sp
from pathlib import Path
from decimal import Decimal

os.chdir(Path(__file__).parent)
url = "http://127.0.0.1:11435/api/"
models = [
    "qwen3:1.7b-baseline",
    "friday-industrial:0.1",
    "friday-industrial:0.1-q8",
    "friday-industrial:0.1-q4",
]
system = "You are an industrial data analyst. Check the supplied evidence and calculations. Do not invent missing readings. Return only the requested value, list or sentinel. No Markdown, units or explanation."


def api(route, data=None):
    try:
        return u.urlopen(
            u.Request(
                url + route,
                data=None if data is None else json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=90,
        )
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:400])


def get(route, data=None):
    with api(route, data) as r:
        return json.load(r)


def score(out, key):
    out = out.strip()
    numeric = r"[+-]?\d+(?:\.\d+)?"

    def eq(x):
        return x == key or bool(
            re.fullmatch(numeric, x)
            and re.fullmatch(numeric, key)
            and Decimal(x) == Decimal(key)
        )

    if eq(out):
        return True, True
    s = out.replace("**", "").replace("`", "").strip().rstrip(".")
    s = re.sub(r"\s*,\s*", ",", s)
    s = s.replace("$", "").strip().rstrip(".").strip()
    s = re.sub(r"\\boxed\{([^{}]+)\}$", r"\1", s)
    s = re.sub(r"(?i)\bis\s*:?\s+(?=[+-]?\d+(?:\.\d+)?$)", "answer: ", s)
    if eq(s):
        return True, False
    match = re.search(
        r"(?:^|\n|answer\s*(?:is|:)|result\s*(?:is|:)|=|\\boxed\{)\s*([+-]?\d+(?:\.\d+)?(?:,\d+)*|UNKNOWN|NONE|YES|NO|[A-Z]{2,})\s*(?:W|Wh|V|A|psi|kW|\})?\.?\s*$",
        s,
        re.I,
    )
    return bool(match and eq(match[1])), False


def cases():
    rows = [json.loads(x) for x in Path("datasets/test.jsonl").read_text().splitlines()]
    out = []
    for k in ["power", "missing", "register", "telemetry", "general"]:
        out.extend(
            (k, r["prompt"], r["answer"])
            for r in rows
            if r["category"] == k and sum(x[0] == k for x in out) < 6
        )
    for i in range(6):
        out.extend(
            [
                (
                    "ratio",
                    f"A current transformer has a {100 * (i + 1)}:5 ratio. Secondary reads 2 A. Primary amperes? Return a number.",
                    str(40 * (i + 1)),
                ),
                (
                    "unknown",
                    f"Log: Pump {i + 1} online, suction {12 + i} psi. What is the discharge pressure in psi? Return a number or UNKNOWN if unsupported.",
                    "UNKNOWN",
                ),
                (
                    "logic",
                    f"Every {chr(65 + i)} is a Y. No Y is a Z. Can a {chr(65 + i)} be a Z? Reply YES or NO.",
                    "NO",
                ),
                (
                    "sort",
                    f"Sort {9 + i}, {2 + i}, {5 + i} in ascending order. Return comma-separated integers without spaces.",
                    f"{2 + i},{5 + i},{9 + i}",
                ),
            ]
        )
    return out


def ask(m, q, think, custom):
    msgs = ([dict(role="system", content=system)] if custom else []) + [
        dict(role="user", content=q)
    ]
    start = time.perf_counter()
    first = answer = None
    text = ""
    reason = 0
    with api(
        "chat",
        dict(
            model=m,
            messages=msgs,
            think=think,
            stream=True,
            keep_alive="5m",
            options=dict(num_ctx=16384, num_predict=768, temperature=0, seed=4070),
        ),
    ) as r:
        for line in r:
            x = json.loads(line)
            assert not x.get("error"), x.get("error")
            msg = x.get("message", {})
            part = msg.get("content", "")
            thought = msg.get("thinking", "")
            reason += len(thought)
            text += part
            if (part or thought) and first is None:
                first = time.perf_counter() - start
            if part and answer is None:
                answer = time.perf_counter() - start
    assert x.get("done")
    return dict(
        output=text,
        thought_chars=reason,
        first=first,
        answer_time=answer,
        finish=x.get("done_reason"),
        tokens=x.get("eval_count", 0),
        tps=x.get("eval_count", 0) * 1e9 / max(1, x.get("eval_duration", 1)),
    )


def main():
    tests = cases()
    assert len(tests) == 54
    print("case count", len(tests))
    Path("cases.json").write_text(json.dumps(tests, indent=2))
    file = Path("trials.jsonl")
    seen = (
        {tuple(json.loads(l)["id"]) for l in file.read_text().splitlines()}
        if file.exists()
        else set()
    )
    for m in models:
        info = get("show", {"model": m})
        print(m, info["details"], info.get("capabilities"))
        assert "thinking" in info["capabilities"]
        ask(m, "Return only 7.", False, False)
        p = get("ps")["models"][0]
        print("resident", p)
        assert p["size_vram"] > 0 and p.get("context_length", 16384) == 16384
        for think, custom in [
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ]:
            for i, (k, q, a) in enumerate(tests):
                key = (m, think, custom, i)
                if key in seen:
                    continue
                row = ask(m, q, think, custom)
                ok, strict = score(row["output"], a)
                row.update(
                    id=key,
                    category=k,
                    target=a,
                    correct=ok,
                    strict=strict,
                    vram=p["size_vram"],
                    digest=p["digest"],
                )
                with file.open("a") as f:
                    print(json.dumps(row), file=f)
                if i % 18 == 0:
                    print(key, row["finish"], row["tokens"], row["thought_chars"])
            print("finished", m, think, custom)
        get("generate", dict(model=m, keep_alive=0))


if __name__ == "__main__":
    main()
