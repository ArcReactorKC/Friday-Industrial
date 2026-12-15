import random, json, struct
from pathlib import Path


def build():
    r = random.Random(4070)
    seen = set()
    sets = []
    for split, counts in enumerate(
        ((1000, 1000, 1000, 500, 500), (20, 20, 20, 20, 20), (50, 50, 50, 50, 50))
    ):
        rows = []
        test = split == 2
        for k, count in zip(
            ("register", "power", "telemetry", "missing", "general"), counts
        ):
            while sum(x[0] == k for x in rows) < count:
                n = r.randint(1, 30000)
                a = r.randint(2, 99)
                b = r.randint(2, 99)
                if k == "register":
                    typ = r.choice(["int16", "uint16", "float32"])
                    v = r.choice([-1, 1]) * n if typ != "uint16" else n
                    if typ == "float32":
                        v /= 4
                    raw = struct.pack(
                        ">" + {"int16": "h", "uint16": "H", "float32": "f"}[typ], v
                    )
                    words = [
                        raw[j : j + 2].hex().upper() for j in range(0, len(raw), 2)
                    ]
                    order = ""
                    if len(words) > 1:
                        low = r.choice([True, False])
                        order = ", low word first" if low else ", high word first"
                        words = words[::-1] if low else words
                    q = (
                        ("Meter snapshot: " if test else "Decode Modbus: ")
                        + f"{typ}{order}, hex words "
                        + " ".join(words)
                        + ". Return decimal value only."
                    )
                    ans = str(v)
                elif k == "power":
                    x, y = r.sample(range(2, 401), 2)
                    q, ans = r.choice(
                        [
                            (f"DC: {x} V, {y} A. Power in W?", x * y),
                            (f"Load {x} W for {y} hours. Energy in Wh?", x * y),
                            (f"{x * y} W at {x} V DC. Current in A?", y),
                            (
                                f"Resistive load: {x} ohms and {y} A. Voltage in V?",
                                x * y,
                            ),
                        ]
                    )
                    if test:
                        q = f"Field worksheet: {q.split('?')[0]}. Find the numeric result."
                    q += " Number only."
                elif k == "telemetry":
                    limit = r.randint(10, 90)
                    values = [
                        r.choice([limit, limit - 1, limit + 1, a, b]) for _ in range(4)
                    ]
                    tags = r.sample(range(10, 100), 4)
                    bad = r.randrange(4)
                    data = [
                        (str(i), v if j != bad else None)
                        for j, (i, v) in enumerate(zip(tags, values))
                    ]
                    ans = (
                        ",".join(i for i, v in data if v is not None and v > limit)
                        or "NONE"
                    )
                    q = (
                        ("Historian samples: " if test else "Tag readings: ")
                        + ("; " if test else ", ").join(
                            f"{i}={v if v is not None else 'STALE'}" for i, v in data
                        )
                        + f". List IDs strictly above {limit} in input order, ignore stale. Comma separated, no spaces, or NONE."
                    )
                elif k == "missing":
                    known = r.choice([True, False])
                    ans = str(n) if known else "UNKNOWN"
                    tag = r.choice(["pressure", "speed", "level", "frequency"])
                    entry = f"{tag}={n}" if known else f"other={n}"
                    q = (
                        (
                            "Extract from this partial export: "
                            if test
                            else "Available readings: "
                        )
                        + entry
                        + f", temp={a}. Return {tag} as a number or UNKNOWN if absent."
                    )
                else:
                    nums = r.sample(range(100, 999), 4)
                    idx = r.randrange(4)
                    ans = nums[idx]
                    q = (
                        f"Copy item #{idx + 1} (1-based) from {nums}."
                        if test
                        else f"From {nums}, return item {idx + 1} counting from 1."
                    ) + " Number only."
                key = (
                    k,
                    tuple(words)
                    if k == "register"
                    else tuple(nums)
                    if k == "general"
                    else tuple(data)
                    if k == "telemetry"
                    else (entry, a)
                    if k == "missing"
                    else (x, y),
                )
                if key in seen:
                    continue
                seen.add(key)
                rows.append((k, q, str(ans)))
        r.shuffle(rows)
        sets.append(rows)
    assert len({q for s in sets for _, q, _ in s}) == 4350
    return sets


if __name__ == "__main__":
    Path("datasets").mkdir(exist_ok=True)
    for name, rows in zip(["train", "validation", "test"], build()):
        Path("datasets/" + name + ".jsonl").write_text(
            "".join(
                json.dumps(dict(category=k, prompt=q, answer=a)) + "\n"
                for k, q, a in rows
            )
        )
        print(name, len(rows))
