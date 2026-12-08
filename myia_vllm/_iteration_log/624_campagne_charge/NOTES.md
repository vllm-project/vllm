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

---

# Re-run of 2026-12-07 — window 03:17Z → 05:25Z, under ai-01's stage-c budget

Budget (ai-01, 06/12 16:16Z, answer (a)): ≤ 180 stage-c calls on the window, ≤ 2 in flight
at Swift, prompt ≤ 32 K tokens, stop on `swift_capacity_gate.py` = `red`.

| item | value |
|---|---|
| driver | v2, PR #737, sha256 `0d74786e…`, D1–D6 fixed, 44 tests |
| corpus | **432** unique headers (digest of 07/12 02:44:21Z: the 372 of 06/12 + 60) |
| stage a | voltron-1.1-mini on `127.0.0.1:5028`, seat po-2028 |
| stage b / c | frognano-4b (hub) / swift-1.5-27b (ai-01) — reached **only** in A' and C |
| adoption counter | `/v1/usage` of prod re-read before/after: **unchanged** (6 424 / 6 385) |

## Two façades, because the façade has no per-request stage bound

A load at N=16…64 on the prod façade cannot promise "≤ 2 in flight at Swift": the
escalation a → b → c is decided per call inside `run_task`. So:

* **a-only** — a second instance of the *same code* as prod on `127.0.0.1:5031`, started
  by a seat-side wrapper (`work\campagne_facade_a_only.py`, not committed) that blanks
  the hub key, the hub URL and the second reader, and gives it its own jobs/usage
  directory. **0 call to frognano-4b, 0 to Swift**, by construction.
* **prod full chain** (`:5029`), sequential only, each step launched only if the gate is
  not `red`: A' (N=1, cap 12) and C (soak N=2, cap 60).

**Stage-c calls in the window: 0 (A' 0, C 0) for ≤ 180; never more than 2 in flight.**

## Stage a only — the wave passes (432 items per wave, ok/s)

| N | pass 1 (04:22–04:25Z) | pass 2 (04:42–04:43Z) | pass 3 (04:55–04:56Z) | spread |
|---:|---:|---:|---:|---:|
| 1 | **1.66** (259.0 s) — first run, 03:53Z | — | — | — |
| 6 | **5.76** (74.2 s) | — | — | — |
| 16 | **10.71** (39.8 s) | **13.29** (32.0 s) | **13.77** (31.2 s) | 22.2 % |
| 32 | **16.75** (25.5 s) | **16.47** (26.1 s) | **18.66** (22.8 s) | 11.7 % |
| 48 | **19.67** (21.7 s) | **20.27** (21.0 s) | **22.09** (19.2 s) | 11.0 % |
| 64 | **23.78** (18.0 s) | **22.80** (18.7 s) | **24.92** (17.2 s) | 8.5 % |

p50 / p95 (s), pass 1 → pass 3: N=16 1.248/2.815 → 0.991/2.213; N=32 1.562/3.580 →
1.410/3.174; N=48 2.003/4.469 → 1.774/3.908; N=64 2.142/4.767 → 2.026/4.440.
Failure 0.5–1.6 % per wave. KV peak 19.1–19.8 % at N=48, 25.2–25.8 % at N=64. The
engine's queue is touched from N=48 up (waiting peak 14 at N=48, 16 at N=64 in pass 3).

## Stage a only — the soaks (steady state)

| soak | N | load | calls | ok/s | p50 s | p95 s | fail | buckets of 300 s | GPU mem / util | KV peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| 1 | 16 | 1 020 s | 18 192 | **17.68** | 0.755 | 1.672 | 0.9 % | 17.42 / 16.03 / 19.10 / 18.88 (120 s) | 7 214 MiB / 65–77 % | 6.2 % |
| 2 | 48 | 360 s | 11 346 | **31.38** | 1.319 | 2.927 | 0.4 % | 31.49 / 30.83 (60 s) | 7 218 MiB / 55–59 % | 16.6 % |
| 3 | 64 | 300 s | 9 600 | **31.60** | 1.715 | 3.924 | 1.2 % | 31.60 | 7 221 MiB / 50 % | 22.6 % |

Façade RSS 32.0 → 35.1 MB across the three soaks. All three complete, none suspended.

**45 186 stage-a calls in the window** (13 waves × 432 + 39 138 soak calls + the 432 of
the first run), 0.9–1.2 % gate failure in the soaks.

## What this establishes, and what it does not

Established (measured):

* **the knee of stage a is N=48.** Sustained throughput goes 17.68 → 31.38 → 31.60 ok/s
  at N=16 / 48 / 64: N=64 adds +0.7 % for +30 % on p50 (1.319 → 1.715 s).
* GPU utilisation **falls** with N while memory stays flat at ~7.2 GiB: 65–77 % at N=16,
  55–59 % at N=48, 50 % at N=64. Past N=48 the engine is not GPU-bound.
* wave figures are ramp figures: the N=16 wave reads 10.71–13.77 ok/s where the soak
  holds 17.68 with a lower p50 (0.755 s).
* **the N=64 drop of 06/12 (14.77) is not reproduced**: 22.80–24.92 ok/s in three waves.
  One 25 s wave was not a measurement of N=64.
* pass-to-pass spread shrinks as N grows: 22.2 % at N=16 (pass 1 ran first), 8.5 % at
  N=64. Three passes 12 min apart, not "at different hours" as the issue asks.
* against 06/12 (372 items, full chain): same curve, slightly higher p50 on 07/12 at
  every N up to 48 (0.487 → 0.511 s at N=1, 1.878 → 2.003 s at N=48).

Not established:

* **what bounds stage a past N=48.** Measured: flat throughput, half-idle GPU, a queue
  that appears from N=48. The cause (CPU-side scheduling, the engine's running cap,
  decode step cost at large batch) is **not measured** — no profile was taken.
* **correctness**: `ok` is still the gate's verdict, not truth (#663: 42.5 % exact
  `titre` on this corpus).
* the 0.4–1.6 % stage-a failures are the items the gate refuses twice; on the full
  chain they are rescued upstream (06/12: 0.0 % failure). They are not losses for a
  caller, they are the escalation budget.
* the other contracts: this is `extract` only. `classify`, `numbers`, `diff`, the chat
  façade and the 50/50 mix are **still unmeasured under load**.

## Full chain on prod — A' and C (gated)

Gate during the a-only run (informational there, 35 readings): `yellow` 4, **`red` 30**,
`green` 1 — Swift was saturated by its own fleet for most of the window (waiting 1–4,
KV 80–96 %). The a-only run sends it nothing.

* **A' (04:56:19Z, gate `yellow` at departure)**: N=1, full chain, cap 12. **57 calls in
  ~29 s: 56 a, 1 b, 0 c**, then the gate read `red` and stayed there: load suspended,
  clean stop at 121 s (`gate red depuis plus de 120 s`), 375 items skipped.
* **C (04:58:53Z, gate `yellow` at departure)**: soak N=2, full chain, cap 60. **114 calls
  in 30 s of load: 113 a, 1 b, 0 c — 3.76 ok/s, p50 0.474 s, p95 1.034 s, 0.0 % failure**,
  then the gate read `red` again: suspension, clean stop at 121 s (05:01:25Z), soak
  incomplete. The time on hold is excluded from the load time (D1), which is why the two
  later buckets read 0 ok/s without being failures.

**0 call reached Swift in the window, for a budget of 180.** The budget was not what
limited the full chain tonight: the gate was. Of 171 full-chain calls, 169 resolved at
stage a and 2 at stage b.

## Instrument notes of this window

* **D6, found by the run and fixed in PR #737.** The first launch (03:53:21Z) stopped
  itself after its N=1 wave on `compteur d'adoption bouge : ['first']`: the façade
  rewrites `first` on every write of its usage file, probe calls included (`first`
  03:53:20 → 03:57:41 → 03:58:19 with `tasks_total` at 0). Invisible on prod, where
  `first` dates from 11/19. The stop rule now reads the counting keys only. That N=1
  wave had completed before the read that stopped the run: it is the N=1 line above.
* the second run started at 04:21:58Z for a 03:56Z target: 18 min of window went to D6
  and to the seat's tool latency (4–15 min per call). The soaks were cut accordingly
  (17 / 6 / 5 min for 25 / 12 / 8 planned).
* the same latency ruled out piloting A' and C call by call: a detached script
  (`work\chaine_624_after.ps1`, not committed) waited for the a-only driver, stopped the
  campaign instance after checking its command line, and launched each step only if the
  gate was not `red` and the hour allowed it.
* cosmetic: an em dash the driver prints comes out as `ÔÇö` in a redirected `.log`
  (console code page). The JSON report is clean UTF-8.
* measured once, worth knowing: the campaign instance refused `voltron-harness` as an
  engine model. That id is the one the prod façade *serves*; the engine's aliases are
  `voltron-1.1-mini` and `voltron-1-mini`.

## Files (07/12)

* plan and its amendments: `D:\vllm-data\bench\seat-po2028\work\plan_624_20261207.md`
* a-only: `work\campagne_624_20261207T0353ZB.{json,log}` (the N=1 wave) and
  `work\campagne_624_20261207T0413ZB2.{json,log}` (everything else)
* full chain: `work\campagne_624_20261207T0500ZA.{json,log}` (A') and
  `work\campagne_624_20261207T0505ZC.{json,log}` (C)
* chain log: `work\chaine_624_after.log`

## Next

* the issue's exit criterion — a table per contract, two passes at different hours,
  spreads recorded — is met for `extract` on stage a **up to this**: three passes 12 min
  apart, not at different hours, and one contract of five. `classify`, `numbers`, `diff`,
  the chat façade and the 50/50 mix are unmeasured under load. The a-only façade makes
  them measurable without any stage-c budget.
* the full chain was only sampled (171 calls): the gate was `red` at 30 of 35 readings.
  A sustained full-chain figure needs a quiet Swift, or a per-request stage bound in the
  façade — still the real lever.
* what bounds stage a past N=48 (flat throughput, half-idle GPU) needs a profile, not
  more load.
