# Montage (d) — pre-registration, written before any verifier call

**Written 2026-12-08T13:58Z and committed before the plan is run.** Protocol reference:
jsboige/vllm#663, comment 7465270119 — montage (d) = MiniCPM5 + MiniCPM5 (two independent
passes) + verifier.

## Question

Montage (c) scored 80/83 with two producers of different families. Does a second independent
pass of the same model, plus the same verifier, do as well? This is the control that tells
whether (c)'s score comes from the verifier or from the two producers being different models —
the mandate's own test (independence is measured by what the collaboration gains, not by the
family).

## Inputs — none of the producers is re-run

- Bench: `.tmp/mellum91/bench/mech_bench_v3b_20261203.py`, sha256 `5f165ea4f5f06df3…`. The
  runner refuses to run if the file changed since the plan was written.
- Producer passes: MiniCPM5-15B on vLLM, seeds 42 and 43, measured on 2026-12-07
  (`.tmp/minicpm5/bench-vllm-plain/bench91-seed4{2,3}.jsonl`). Scores on the 91 items: 86 and 86.
- Verifier: the fleet model through the hub (`qwen3.6-35b-a3b`), greedy, one call in flight,
  `max_tokens` 8192, the capacity gate read before every call (30 readings, 120 s apart; stop
  if it is still red). Append-only run file, resumable.
- Plan: `harness_select_run.py plan --seed 42` — the seed of montage (c), so the candidate
  order is drawn the same way. No stratum filter, no sampling: every item whose prompt
  estimate is under 7 500 tokens gets exactly one call.

## Readings, fixed now

Every score is counted on the **covered items only** (those under the ceiling): the set on
which Swift alone scored 82/83 and montage (c) 80/83.

1. **Full verification** — the analogue of (c): the montage's outcome on an item is the
   verifier's outcome. This is the primary reading.
2. **Agreement gate** — the deployable, cheaper form: when the two passes' final texts are
   byte-identical (the definition of `bench_headroom.py --mode gate`), accept without a call;
   otherwise take the verifier's outcome from the same run. It is reported to count the calls
   it saves. From the 07/12 gate analysis (36/91 identical) it is expected to save few calls:
   two samples of one model rarely write the same text.

## Decision rule

- (d) is worth a harness only if reading 1 is **at least 82/83** — no lower than asking Swift
  directly. Below that, it is a negative result and is recorded as one.
- Reading 2 is not a route to a higher score: on byte-identical items it can only equal what
  the two passes produced.

## Limits, stated before the run

- The passes are one day old and were not re-run; the verifier calls are new. A fresh pair
  could differ by sampling noise (one to two items on 91).
- One verifier pass, greedy: the verifier's own sampling is not varied.
- Same bench as (c), so accuracy only. Cost per correct answer, and behaviour under a loaded
  or an absent Swift, are not measured here.
- The runner's report also prints a score over all 91 items (the uncovered ones served by pass
  A alone). That number is not comparable with the 83-item figures and is not used for the
  decision.

## Budget

At most 100 verifier calls today from this seat (the coordinator's figure); the plan is
expected to need about 83. The run stops at the first `red` gate reading that outlasts the
retries.

## Reproduction

```bash
python -I myia_vllm/scripts/testing/harness_select_run.py plan \
  --bench .tmp/mellum91/bench/mech_bench_v3b_20261203.py \
  --a minicpm5-vllm-s42=.tmp/minicpm5/bench-vllm-plain/bench91-seed42.jsonl \
  --b minicpm5-vllm-s43=.tmp/minicpm5/bench-vllm-plain/bench91-seed43.jsonl \
  --seed 42 --out .tmp/harness/plan-d.json
python -I myia_vllm/scripts/testing/harness_select_run.py run --plan .tmp/harness/plan-d.json \
  --out .tmp/harness/run-d.jsonl --model qwen3.6-35b-a3b --key-config <sk_agent_config.json> \
  --gate-tries 30 --gate-wait 120 --max-tokens 8192
python -I myia_vllm/scripts/testing/harness_select_run.py report \
  --plan .tmp/harness/plan-d.json --run .tmp/harness/run-d.jsonl
```
