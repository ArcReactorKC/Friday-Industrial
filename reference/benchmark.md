# Friday Industrial — local Ollama benchmark

864 of 864 requests recorded.

Model | Think | Prompt | n | Parsed correct | Strict correct | Length stops | Thinking observed | Median first token ms | Median tok/s | Ollama VRAM GiB | Unsupported numbers / absent-pressure probes
---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:
qwen3:1.7b-baseline | False | False | 54 | 27 | 2 | 0 | 0 | 43 | 110.2 | 5.08 | 0/6
qwen3:1.7b-baseline | False | True | 54 | 26 | 26 | 0 | 0 | 33 | 121.5 | 5.08 | 0/6
qwen3:1.7b-baseline | True | False | 54 | 25 | 15 | 23 | 54 | 106 | 106.6 | 5.08 | 0/6
qwen3:1.7b-baseline | True | True | 54 | 35 | 35 | 4 | 30 | 111 | 109.7 | 5.08 | 0/6
friday-industrial:0.1 | False | False | 54 | 38 | 38 | 0 | 0 | 32 | 126.6 | 5.08 | 0/6
friday-industrial:0.1 | False | True | 54 | 41 | 41 | 0 | 0 | 32 | 125.4 | 5.08 | 0/6
friday-industrial:0.1 | True | False | 54 | 28 | 28 | 0 | 40 | 53 | 116.3 | 5.08 | 0/6
friday-industrial:0.1 | True | True | 54 | 31 | 31 | 0 | 12 | 67 | 116.1 | 5.08 | 0/6
friday-industrial:0.1-q8 | False | False | 54 | 39 | 39 | 0 | 0 | 25 | 189.8 | 3.58 | 0/6
friday-industrial:0.1-q8 | False | True | 54 | 41 | 41 | 0 | 0 | 35 | 193.5 | 3.58 | 0/6
friday-industrial:0.1-q8 | True | False | 54 | 25 | 25 | 0 | 37 | 43 | 190.7 | 3.58 | 0/6
friday-industrial:0.1-q8 | True | True | 54 | 31 | 31 | 0 | 12 | 52 | 183.2 | 3.58 | 0/6
friday-industrial:0.1-q4 | False | False | 54 | 34 | 34 | 0 | 0 | 30 | 248.7 | 2.9 | 6/6
friday-industrial:0.1-q4 | False | True | 54 | 33 | 33 | 0 | 0 | 37 | 248.4 | 2.9 | 3/6
friday-industrial:0.1-q4 | True | False | 54 | 26 | 26 | 0 | 46 | 42 | 263.9 | 2.9 | 0/6
friday-industrial:0.1-q4 | True | True | 54 | 25 | 25 | 0 | 29 | 47 | 245.0 | 2.9 | 0/6

Greedy; seed 4070; 16,384 context; 768 output tokens. Each full arm has 30 earlier held-out prompts and 24 new prompts (ratio, unknown, logic, sorting). Parsed = conservative final-answer extraction, not human grading. Unsupported number is a heuristic for the absent-pressure probes, not a general hallucination rate. Strict = whole-answer match with decimal equivalence. First token includes thinking. Monitor output for unobserved thinking or truncation. The stock GGUF stores a duplicate tied output matrix; do not attribute memory or throughput differences to tuning alone.
