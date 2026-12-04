# Paired capability bench — reference vs candidate model

Deterministic, paired harness to compare a candidate model against a reference on
the SAME frozen items: MMLU-Pro, IFEval, LiveCodeBench and tool calling (OpenAI and
Anthropic paths). One line per item, resumable, paired statistics in `compare.py`.
It was built for Swift vs Inkling 2 Mini (2026-11-22/29) and is the capability arm
of every model window since; `../logit_kl_gate.py` is the correctness arm.

## Rules of the bench

- **No sampling parameter is sent.** Each server applies its own defaults. Only
  `max_tokens` and thinking on/off are fixed, identical on both sides.
- Reasoning arrives in the `reasoning` field (not `reasoning_content`).
- `finish_reason == "length"` scores the item **wrong**; truncations are reported per
  model.
- **Concurrency 4 maximum** per server. On the prod engine (`:5002`) the runner
  pauses while `num_requests_waiting > 2`.
- Resumable: an `id` already present in the output JSONL is not run again.
- One JSONL line per item: `id`, `bench`, `model`, `ok`, `finish_reason`,
  `prompt_tokens`, `completion_tokens`, `latency_s`, `response` (raw, 4000 chars max).
- Generated code (LCB) runs **only in a throwaway container without network**
  (`docker run --rm --network none --memory 1g --cpus 1`), never on the host.
- Run both arms **at the same concurrency**: batch composition alone moves results.

## Layout

| Path | Content | Tracked |
|---|---|---|
| `run_bench.py` | runner `mmlu_pro` / `ifeval` / `lcb` (+ Docker sandbox) | yes |
| `run_tools.py` | runner for tool calls (OpenAI + Anthropic) | yes |
| `compare.py` | paired comparison (Wilson 95 %, exact McNemar) | yes |
| `download_data.py` | downloads the datasets into `data/` | yes |
| `build_items.py` | freezes `items/*.jsonl` (seed 0) | yes |
| `items/tools.jsonl` | our own 16 scenarios x 2 paths | yes |
| `items/{mmlu_pro,ifeval,lcb}.jsonl` | frozen dataset items, rebuilt by `build_items.py` | no (dataset content) |
| `data/` | untrusted downloads | no |
| `results/<side>/<bench>.jsonl` | per-side outputs | no |

`CAPABILITY_BENCH_ROOT` overrides the root (default: this directory) and
`CAPABILITY_BENCH_DATA` the data directory.

## Setup (once)

A venv with `openai` and `datasets` is needed (`download_data.py` only for the
second one). Every script reading `data/` runs with `-I`:

```
<venv-python> -I download_data.py
<venv-python> -I build_items.py
```

After a rebuild, check the three dataset files against the sha256 of the items the
reference arm was run on (2026-11-22, seed 0):

```
2a12f8a53b343b6a9be56f79c82105cb571d203557d22ff18e8fd3c42c92d744  ifeval.jsonl      (240198 B)
1b2121ed65ed373c8817bc84aac54a4da91e094ad04287d87aabebda33dea2d5  lcb.jsonl     (154859643 B)
349464415d6cc2d34effea8cbd265c4feb2cc0f6eb3bd35242cab62384364ae3  mmlu_pro.jsonl    (169793 B)
ba7b12123cdeb545f20e5fee48fd276ae607d24c0ec93c20819fac06bd0bea09  tools.jsonl         (9831 B)
```

A different hash means a different item set: the comparison is no longer paired
with the recorded reference numbers.

## Run one side

```
P=<venv-python>
# text benches (concurrency 4, backpressure on :5002)
$P -I run_bench.py --bench mmlu_pro --side <side> --base-url http://localhost:<port>/v1 --model <served-name> [--env-file <env>] --workers 4
$P -I run_bench.py --bench ifeval   ...
$P -I run_bench.py --bench lcb      ...
# tool calls, OpenAI + Anthropic paths
$P -I run_tools.py --side <side> --base-url http://localhost:<port>/v1 --model <served-name> [--env-file <env>]
```

Without `--env-file` the key is `dummy` (keyless eval engine).

## Paired comparison

```
$P -I compare.py --a results/<reference> --b results/<candidate> --label-a <reference> --label-b <candidate>
```

Per bench: accuracy, Wilson 95 % interval, exact McNemar on discordant pairs,
truncation count.

## Benches

| Bench | Items | max_tokens | Score |
|---|---:|---:|---|
| `mmlu_pro` | 210 (15 x 14 categories) | 8192 | exact (letter A-J) |
| `ifeval` | 200 (seed 0) | 8192 | all instructions followed (`qwen3_benchmark/benchmarks/lmms_quality.py`) |
| `lcb` | 80 (post-2025-01-01: 27 easy / 27 medium / 26 hard) | 8192 | pass@1, all public + private tests pass in the container |
| `tools` | 16 scenarios x 2 paths = 32 | 4096 | correct call (name + args) or justified refusal |

## Reference arm: Swift-1.5-Qwen3.8-27B (prod image `vllm-openai-v0340-fsadmit:v1`, 2026-11-22/29)

Measured on the prod engine `:5002` at concurrency 4, items above:

| Bench | Swift | Inkling 2 Mini INT4 (non-conclusive, migration not done) |
|---|---:|---:|
| MMLU-Pro | 83.8 % (n=210) | 76.7 % |
| IFEval | 89.5 % (n=200) | 93.5 % |
| LiveCodeBench pass@1 | 31.2 % (n=80, 26 truncated at 8192) | 31.2 % |
| Tools | 100 % (n=32) | 81.2 % |

Record: `myia_vllm/_iteration_log/inkling_sm89_gpu2/NOTES.md`.
