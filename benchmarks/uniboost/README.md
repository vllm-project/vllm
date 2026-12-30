# UniBoost benchmark

Reproduces the A/B numbers for the UniBoost cache-aware prefill admission
policy (`--uniboost-gamma`, `--enable-uniboost-gamma-ada`):

- `uniboost_trace.py`: generates a mixed trace — coding-agent multi-turn
  sessions whose prompts reuse and grow a shared prefix, plus cold one-shot
  prompts with a short/medium/long mix. Lengths are sized so every prompt fits
  a 40k context.
- `uniboost_replay.py`: replays the trace against a vLLM OpenAI server with
  the recorded arrival offsets, streams responses, measures TTFT at the first
  token, and writes per-request results plus a summary JSON line.
- `run_uniboost_bench.sh`: runs FCFS, fixed-gamma UniBoost and gamma-Ada on
  fresh servers with identical arguments and prints a Markdown summary table.

## Run

```bash
# requires: vLLM installed, aiohttp, a local model (or HF access)
chmod +x benchmarks/uniboost/run_uniboost_bench.sh
PY=python benchmarks/uniboost/run_uniboost_bench.sh /path/to/Qwen3-4B /tmp/uniboost_out
```

Useful overrides:

```bash
REQUESTS=400 RATE=2.0 MAX_NUM_SEQS=32 WINDOW=32 THRESHOLD=0 GAMMA=10 \
  PY=python benchmarks/uniboost/run_uniboost_bench.sh /path/to/model /tmp/uniboost_out
```

The server is started with `--enable-prefix-caching
--cache-aware-admission-window $WINDOW --cache-aware-admission-threshold
$THRESHOLD`; the policy runs are:

| tag | extra server flags |
|---|---|
| `fcfs` | none |
| `gamma` | `--uniboost-gamma $GAMMA` |
| `gamma_ada` | `--uniboost-gamma $GAMMA --enable-uniboost-gamma-ada` |

Metrics per run: completed, errors, makespan, req/s, output tok/s, TTFT
mean/p50/p90/p99, E2E mean/p90/p99, goodput (requests with TTFT ≤ 60 s per
second), and agent/cold TTFT breakdown.

## Unit tests

```bash
VLLM_TARGET_DEVICE=cpu pytest tests/v1/core/test_scheduler.py -k 'uniboost or cache_aware' -q
```

Note: the scheduler tests build a `ModelConfig` for `facebook/opt-125m`; on an
offline machine either set `HF_HUB_OFFLINE=1` with the model in the HF cache or
run where the model is reachable.
