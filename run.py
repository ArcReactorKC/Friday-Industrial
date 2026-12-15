from pathlib import Path
import json, os, time, math, re, gc
from decimal import Decimal


def correct(k, out, ans):
    out = out.strip()
    if k in ("power", "register") and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", out):
        return Decimal(out) == Decimal(ans)
    return out == ans


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel
    from cases import build

    torch.manual_seed(4070)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.55)
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    assert torch.cuda.is_bf16_supported()
    results = Path("results")
    results.mkdir(exist_ok=True)
    train, val, test = build()
    tok = AutoTokenizer.from_pretrained("base", padding_side="left")

    def load():
        return AutoModelForCausalLM.from_pretrained(
            "base",
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )

    def prompt(q):
        return tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @torch.inference_mode()
    def evaluate(m, name):
        m.eval()
        rows = []
        with (results / (name + ".jsonl")).open("w", encoding="utf8") as f:
            for i in range(0, len(test), 8):
                batch = test[i : i + 8]
                x = tok(
                    [prompt(q) for k, q, a in batch],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("cuda")
                pred = m.generate(
                    **x,
                    max_new_tokens=32,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                for (k, q, a), out in zip(
                    batch,
                    tok.batch_decode(
                        pred[:, x.input_ids.size(1) :], skip_special_tokens=True
                    ),
                ):
                    row = dict(
                        category=k,
                        prompt=q,
                        target=a,
                        prediction=out,
                        ok=correct(k, out, a),
                    )
                    rows.append(row)
                    print(json.dumps(row), file=f)
                f.flush()
                if i % 40 == 0:
                    print(name, len(rows), sum(r["ok"] for r in rows))
        assert len(rows) == 250
        return {
            k: sum(r["ok"] for r in rows if r["category"] == k)
            for k in sorted(set(r["category"] for r in rows))
        }

    m = load()
    base = evaluate(m, "baseline")
    print("BASE", base)
    m = get_peft_model(
        m,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    m.print_trainable_parameters()
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.0002)
    losses = []
    start = time.time()

    def encode(row):
        _, q, a = row
        ids = tok.encode(prompt(q), add_special_tokens=False)
        target = tok.encode(a, add_special_tokens=False) + [
            tok.convert_tokens_to_ids("<|im_end|>")
        ]
        return ids + target, [-100] * len(ids) + target

    def micro(rows):
        data = list(map(encode, rows))
        n = max(len(x) for x, y in data)
        assert n <= 256

        def tensor(seq):
            return torch.tensor(seq, device="cuda")

        x = tensor([s + [tok.pad_token_id] * (n - len(s)) for s, t in data])
        y = tensor([t + [-100] * (n - len(t)) for s, t in data])
        return m(
            input_ids=x,
            attention_mask=x.ne(tok.pad_token_id).long(),
            labels=y,
            use_cache=False,
        ).loss

    for i in range(0, len(train), 16):
        step = i // 16 + 1
        opt.zero_grad(set_to_none=True)
        total = 0
        for j in range(i, i + 16, 2):
            loss = micro(train[j : j + 2]) / 8
            loss.backward()
            total += loss.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        assert math.isfinite(total)
        opt.step()
        losses.append(total)
        if step == 1 or step % 10 == 0:
            print(
                "step",
                step,
                "loss",
                round(total, 5),
                "grad",
                float(norm),
                "peak MiB",
                torch.cuda.max_memory_allocated() // 1048576,
                "elapsed",
                round(time.time() - start, 2),
            )
        if step == 1 or step % 50 == 0:
            path = f"checkpoints/step-{step}"
            m.save_pretrained(path)
            torch.save(
                {
                    "step": step,
                    "optimizer": opt.state_dict(),
                    "losses": losses,
                    "cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(),
                },
                path + "/state.pt",
            )
    dest = "adapters/friday-industrial-v0.1"
    m.save_pretrained(dest)
    (results / "loss.json").write_text(json.dumps(losses))
    del m, opt, loss
    gc.collect()
    torch.cuda.empty_cache()
    m = PeftModel.from_pretrained(load(), dest)
    print("adapter reloaded")
    tuned = evaluate(m, "finetuned")
    print("TUNED", tuned)
    summary = dict(
        baseline=base,
        finetuned=tuned,
        steps=step,
        examples=step * 16,
        peak_MiB=torch.cuda.max_memory_allocated() // 1048576,
        revision=Path("base/revision.txt").read_text(),
    )
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.plot(range(1, step + 1), losses)
    plt.xlabel("Optimizer step")
    plt.ylabel("Mean microbatch loss")
    plt.tight_layout()
    plt.savefig(results / "training_loss.png")


if __name__ == "__main__":
    main()
