# Friday Industrial 1.7B

[Source and benchmark](https://github.com/ArcReactorKC/Friday-Industrial) · [Merged model](https://huggingface.co/ArcReactorKC/Friday-Industrial-1.7B) · [GGUF](https://huggingface.co/ArcReactorKC/Friday-Industrial-1.7B-GGUF)

## What changed

Friday Industrial is a small experiment in getting a language model to return the reading the user asked for, and to say `UNKNOWN` when it is missing. This is the **v0.1.0-alpha baseline**, not a validated engineering calculator. It is a fine-tune of [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), not a new foundation model.

The training run used 4,000 synthetic examples, one epoch, and 250 optimizer steps on an RTX 4070 SUPER. Rank-16 LoRA targeted Q/K/V/O attention projections (alpha 32, dropout 0.05). Training used BF16, AdamW at 0.0002, completion-only loss and an effective batch size of 16. No site logs or customer data were used.

## What worked and what failed

Same 54 prompts, industrial system prompt enabled, thinking disabled. One greedy run per setting. Scores use an automated final-answer extractor, not expert grading.

| Model | Parsed correct | New task families | Median decode tokens/s |
|---|---:|---:|---:|
| Qwen3-1.7B F16 | 26/54 | 15/24 | 121.5 |
| Friday F16 | 41/54 | 20/24 | 125.4 |
| Friday Q8_0 | 41/54 | 20/24 | 193.5 |
| Friday Q4_K_M | 33/54 | 16/24 | 248.4 |

**Prefer Q8_0 for local evaluation.** It matched F16 on total score, not every answer. It missed all six register-decoding cases and solved only two of six current-transformer problems. Q4 substituted a suction reading for an unreported discharge pressure three times in six prompted, non-thinking tests.

The 864 requests are 16 configurations of 54 questions, not 864 independent questions. Thirty cases reuse held-out task types and 24 cover four new families with repeated patterns. The parser was refined after reviewing baseline outputs and applied to every model. The best stock configuration scored 35/54 with thinking requested; the 768-token cap truncated four of those responses. These results do not establish general engineering competence. Do not use for live control, protection settings or safety decisions.

## Reproduce the scores without a GPU

From this directory run `python report.py` with Python 3.12. This re-scores [saved outputs](reference/trials.jsonl); use the recomputed scores rather than the original inline flags. See [all 16 configurations](reference/benchmark.md) and [test inputs](reference/cases.json). The local Ollama build reported version 0.0.0. The baseline GGUF stored a duplicate tied output matrix, so its reported parameter count differs from the merged export.

## Train and evaluate

Use a fresh environment and a CUDA-capable PyTorch build. The reference run used Python 3.12 and PyTorch 2.8.0+cu128. Run from the repository root:

```sh
python -m pip install -r requirements.txt
python download.py
python cases.py
python run.py
python merge.py
```

`run.py` performs a separate 250-case short-output check, not the headline benchmark. The 32-token limit penalized verbose responses. The [training curve](reference/training_loss.png) tracks training loss, not accuracy. The 100 validation rows were reserved, not used to select the checkpoint.

For the Ollama comparison, convert `base` and `results/merged` to F16 with llama.cpp b6000 `convert_hf_to_gguf.py` and its matching gguf-py. Import into a dedicated local Ollama instance on port 11435 using the four tags listed in `bench.py`. Use the Q8_0 and Q4_K_M files for the two quantized tags. Verify thinking support before running `python bench.py`. It writes `trials.jsonl` in this folder. To score a fresh run, point `report.py` at that file rather than the reference copy. Do not mix runs in one file.

## Next experiments

Freeze a larger test set before scoring, add independent arithmetic and register-decoding checks, and compare model-only responses against deterministic tools. Future gains are not assumed.

