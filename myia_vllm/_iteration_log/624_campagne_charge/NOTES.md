# Campaign #624 — `extract` under load on real material (seat po-2028, 2026-12-06)

Fills the gap left by jsboige/vllm#624: no throughput figure for `extract` under
concurrency on real material (the synthetic bench had its knee at N=48; the
pilot of issue #663 measured the sequential case at 1.81 items/s, one call in
flight).

**Status: pass 1 measured, then the campaign stopped itself** on its stage-c cap
after 575 s (10 min of load). Passes 2–3 and the 30-min soak did **not** happen.
Not relaunched: the stop reason is item-driven, not a transient, and a re-run
needs a stage-c budget agreed with ai-01:vllm (owner of Swift, stage c).

## Setup

| item | value |
|---|---|
| façade | `http://127.0.0.1:5029`, PID 80872, code `acc0e6b1e8`, chain a = voltron-1-mini (:5028) → b = frognano-4b (hub) → c = swift-1.5-27b (ai-01) |
| corpus | **372** unique headers, digest of 06/12 14:42:23Z (`D:/vllm-data/bench/seat-po2028/veille/digest.jsonl`) |
| contract | `extract` (`numero` integer, `genre` enum, `titre` free text), byte-identical to the #663 pilot |
| probe header | `X-Voltron-Probe: 1` — `/v1/usage` re-read before/after each wave: **unchanged** (`tasks_total` 6319, `po-2028:vllm:veille` 578) |
| driver | `campagne_624.py`, sha256 `1efe9725…`, archived **byte-identical** at `myia_vllm/scripts/testing/campagne_624.py` |
| bench module | `bench_voltron_contracts.py`, sha256 `8592864a…` (loaded from the repo copy) |
| plan | 3 passes spaced 60 min × N = 1/6/16/32/48/64, soak 30 min at N=16, buckets 300 s, stage-c cap 16, fail-cap 5 % |
| departure | 15:18:11Z (announced on workspace-vllm before the first call) |

## Pass 1 — the six waves (measured)

| N | tasks | wall | ok/s | p50 s | p95 s | fail | stages | prefix-hit | run-peak | kv-peak |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 372 | 240.1 s | **1.55** | 0.487 | 1.046 | 0.0 % | a369 b2 c1 | 0.124 | 1 | 0.6 % |
| 6 | 372 | 57.5 s | **6.47** | 0.744 | 1.629 | 0.0 % | a368 b3 c1 | 0.103 | 6 | 2.8 % |
| 16 | 372 | 30.3 s | **12.26** | 1.043 | 2.393 | 0.0 % | a365 b6 c1 | 0.108 | 16 | 6.4 % |
| 32 | 372 | 21.5 s | **17.34** | 1.450 | 3.241 | 0.0 % | a366 b5 c1 | 0.109 | 32 | 12.9 % |
| 48 | 372 | 18.5 s | **20.06** | 1.878 | 4.116 | 0.0 % | a368 b4 | 0.104 | 48 (+3 waiting) | 19.4 % |
| 64 | 372 | 25.2 s | **14.77** | 2.115 | 4.504 | 0.0 % | a367 b4 c1 | 0.109 | 64 | 25.5 % |

Readings:

* **2 232 calls, 0.0 % failure.** The gate held on every call; throughput keeps
  rising to a maximum at **N=48 (20.06 ok/s)** and falls at N=64.
* p50 grows with N (0.487 → 2.115 s): concurrency buys aggregate throughput at
  the cost of per-call latency — the curve is capacity, not a latency win.
* the N=64 drop is **not explained by this run**: its wave lasted 25 s only
  (372 items / 64 workers = 5.8 per worker, tail-dominated), KV peaked at 25.5 %
  of the cache and memory was never the binding constraint (wait-peak 3 at N=48,
  0 at N=64). One 25 s wave cannot tell a genuine saturation from a ramp effect.
* prefix-hit stays 0.103–0.124 in every wave (cold, each wave is a full corpus
  sweep) — these are burst figures, not steady-state.

## Soak — 180 s at N=16 (one partial bucket)

| metric | value |
|---|---|
| calls | **2 620 in 180 s = 14.56 ok/s** (the report prints 8.73: 2 620/300 s, see D1) |
| p50 / p95 | **0.803 s / 1.783 s** |
| failure | 0.0 % |
| stages | a 2596 / b 11 / c 13, mean turns 1.18 |
| host | façade RSS 38.1 → 38.5 MB; GPU 7 173 MiB max / 69.8 % mean; run-peak 16, wait-peak 1, kv-peak 5.7 % |

The soak started at 15:24:46Z and ended at 15:27:46Z on the cap, after
~7 corpus passes. At N=16 the engine is ~14.6 gates/s with sub-second p50 and no
failure: the wave figure (12.26) was ramp-limited, the steady figure is higher.

## Why it stopped — verbatim

```
ARRET PROPRE : plafond etage c depasse : 17 > 16 appels
ARRET PROPRE : plafond etage c depasse : 18 > 16 appels
```

18 stage-c calls for a cap of 16 (5 in the waves, 13 in the soak; the 18th was
already in flight when the 17th tripped the stop). Elapsed 575 s. **The cap
premise was wrong**: the smoke run (16 items) and the #663 pilot (240 items) had
both seen 0 stage-c calls, so 16 looked generous for 2 h. The real rate is
**18 / 4 852 = 0.37 % of calls**, and one corpus item reaches c on *every*
sequential pass.

## Diagnostic — where the escalations come from (372 calls, 228 s, N=1)

A bounded re-run of the same corpus, one call at a time, every call recorded
(`work/diag_624_items.py`, `X-Voltron-Probe: 1`, `/v1/usage` unchanged, 1
stage-c call for a cap of 3):

| (stage, turns) | n |
|---|---:|
| a, 1 | 319 |
| a, 2 | 50 |
| b, 4 | 2 |
| c, 5 | **1** |

* the single stage-c call is **i=162, `PR #71980 : [Bugfix][Kernel][Qwen4Exp]
  Compute QSA Triton row and slot offsets in int64`**, 11.60 s, detail
  `second lecteur frognano-4b échoué: valeurs hors spec (type/enum/pattern):
  {"numero": {"type": "integer"}}` — the call failed its gate twice at stage a
  (field not recorded: only the final response was kept), frognano-4b returned a
  non-integer `numero` at stage b, and Swift's answer is right:
  `{"numero": 71980, "genre": "PR", "titre": …}`;
* the two stage-b calls succeed there: i=23 `PR #71840` (2.85 s), i=305
  `Issue #72123` (3.15 s);
* the distribution is the campaign's N=1 wave: a369/b2/c1, mean turns 1.16 —
  the diagnostic tallies exactly 432 turns over 372 items (319 + 100 + 8 + 5),
  identical to the campaign's `mean_turns 1.16`. The campaign's single c-call is
  therefore i=162 (**SUPPOSED**, near-certain: the campaign did not record
  per-item identity);
* the 50 two-turn items are long technical titles (`[ROCm]`, `[Perf]`,
  `[Bugfix]`, `[RFC]`): the stage-a gate rejects the first answer, the retry
  passes.

Under concurrency the c-count per pass varies: **0** in the N=48 wave, 1 in each
other wave, **13 in ~7 soak passes (1.85/pass)**. So frognano-4b's stage-b
failure has a sampling-dependent component; only at N=1 is it one stable item.

## What this establishes, and what it does not

Established (measured):

* real-material throughput curve **1.55 → 20.06 ok/s** (N=1 → N=48), 0 % gate
  failure, 2 232 calls;
* steady **14.56 ok/s at N=16**, p50 0.803 s, p95 1.783 s, 0 % failure over
  180 s;
* probe traffic leaves the adoption counter untouched (per-wave `/v1/usage`);
* the stage-c escalation is **item-driven** (0.37 % of calls), not load-driven
  in its cause — load only changes how often the same failure is sampled.

Not established:

* **correctness.** `ok` is the gate's verdict (shape + spec), not truth. #663
  measured 42.5 % exact `titre` on this same corpus: the gate is necessary for
  free text, not sufficient.
* a 2 h window: ~10 min of load ran; the pass-2/pass-3 recovery and the whole
  30-min soak are unmeasured, and inter-pass variance is unknown (one pass).
* the N=48 knee on a warm engine over hours; the soak at N=16 says nothing
  about N≥32 held for 30 min.
* the N=64 drop mechanism (ramp vs saturation), see above.

## Independent witness — the 5-min guard

`guard_5029.log` runs a real `extract` generation every 5 min: 0.75 s (15:19Z),
**1.90 s** (15:24Z, inside the peak waves), 0.59 s (15:29Z). No `GEN LENT`
(10 s budget). A single generation slowed ~2.5× under peak concurrency and
recovered at once — consistent with p50 1.878 s at N=48.

## Instrument defects — recorded, **not** fixed here

The archived driver is byte-identical to the one that produced these numbers, so
the record maps 1:1 to the instrument. The defects below are fixed with the
re-run PR, not in this one (a test must not pin a behaviour we want to change).

| # | defect | measured effect |
|---|---|---|
| D1 | `run_soak` bucket span: `min(time.time(), deadline) - b*bucket_s` mixes an absolute epoch with a relative offset, so `span` is always 300 s | the partial soak bucket prints 8.73 ok/s where 2 620/180 s = **14.56** |
| D2 | a stopped soak returns before attaching `_soak_rows`/`soak_total` | no `.soak.jsonl`, no per-call rows: finer per-minute buckets cannot be recomputed |
| D3 | a missing `--env-file` raises `FileNotFoundError` instead of the friendly exit (the env var path is checked first) | none in this run (key came from the environment) |
| D4 | the docstring lists `N = 6 / 16 / …` while the default includes N=1 | documentation only |
| D5 | `pass_runs[].started_utc` is evaluated when the run dict is built, i.e. **after** the wave | the per-wave times in the report are END times (N=1 ended 15:22:12Z, not started) |

## Next

A re-run needs a stage-c budget agreed with ai-01:vllm (opened as `[ASK]` on
workspace-vllm): (a) ~130–180 calls over 2 h ≈ 1/min; (b) a per-request stage
bound so probe traffic never reaches Swift; (c) no soak. Option (b) is the real
lever — the soak recycles the full corpus every ~40 s at 16 workers, so any
single c-item costs ~7 calls per 3 min.

## Files

* driver: `myia_vllm/scripts/testing/campagne_624.py` (sha256 `1efe9725…`)
* tests: `myia_vllm/scripts/testing/test_voltron_624_campagne.py` (24, no GPU,
  no engine; CI job `voltron-harness-tests`)
* campaign report: `D:\vllm-data\bench\seat-po2028\work\campagne_624_20261206T151810Z.{json,log}`
* diagnostic: `D:\vllm-data\bench\seat-po2028\work\diag_624_n1_20261206T1545Z.{json,log}`
