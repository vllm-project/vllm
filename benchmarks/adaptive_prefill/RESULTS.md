# Experimental Adaptive Prefill Validation

## Fixed-overhead follow-up on November 19, 2026

The new real-scheduler regression uses the same synthetic timing in sync and
async modes: `14.76 + 0.53 * decode_requests + 0.07 * weighted_prefill_tokens`
milliseconds. Requests and schedulers use their real constructors, timing enters
through `ModelRunnerOutput`, and async completion is delayed by one scheduled
step. No controller state or clock is patched.

Before the controller change, the four cases produced **2 failed, 2 passed**:
the async three-long/late-short case never admitted the short prompt, and the
async four-long case retained four unfinished requests after the bounded run.
The corresponding sync cases passed. After the change, **all four passed**.

```text
Before:
FAILED ...test_adaptive_prefill_progress_with_fixed_step_overhead[3-True-True]
  assert (None is not None)
FAILED ...test_adaptive_prefill_progress_with_fixed_step_overhead[4-False-True]
  assert not 4
2 failed, 2 passed, 300 deselected in 4.00s

After:
4 passed, 300 deselected in 4.54s
```

The before run used PR head `4053e4e4c2f8` plus the new test; the after run adds
the controller fix without changing its completion/admission assertions.

```bash
VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
  uv run --no-project .venv/bin/python -m pytest tests/v1/core/test_scheduler.py \
  -k fixed_step_overhead -q --disable-warnings --tb=short
```

Controller/protocol validation now contains 21 passing unittest cases, including
fixed-versus-marginal decode cost, isolated timing spikes, zero fixed overhead,
prefill-only calibration, and bounded async reservations.

The complete CPU sync/async scheduler suites also pass: **323 passed in 161.84s**.
These include the four regressions above, which must not be counted twice.

```bash
VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
  uv run --no-project .venv/bin/python -m pytest \
  tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py \
  -q --disable-warnings --tb=short
uv run --no-project .venv/bin/python -m unittest discover \
  -s tests/v1/core -p 'test_adaptive_prefill*.py' -v
```

```text
323 passed in 161.84s (0:02:41)
Ran 21 tests in 1.734s
OK
```

The model-backed `test_scheduler_e2e.py` now selects baseline/adaptive cases and
mixed-length completion. All six cases collect successfully, but they have
**not been executed locally**. Buildkite's V1
Core CPU/GPU selections cover the changed test paths; upstream CI still requires
the project's normal authorization. Real GPU execution, model-quality checks,
decode p99, TTFT, throughput and the original workload reproduction remain
**pending**. The contributor's A10G stall reports are not independently validated
by these CPU runs.

### Updated declared simulation, not a GPU measurement

The unchanged synthetic formula and arrival trace from the historical section
below produce these follow-up mixed-load results:

| Synthetic metric | Fixed-budget baseline | Adaptive follow-up |
| --- | ---: | ---: |
| Short decode interval p99, ms | 52.040 | 22.452 |
| Short TTFT p95, ms | 90.484 | 36.854 |
| Long TTFT maximum, ms | 685.528 | 853.131 |
| Output tokens/s | 1767.433 | 1730.480 |
| All bounded-workload prefills completed | yes | yes |

Short-only controls remain identical. Long-only output throughput is 40.822
versus 39.908 synthetic tokens/s. Mixed throughput decreases about 2.1%, and
maximum long TTFT increases about 24.5%. This experiment does not exercise the
real model, CUDA timing, or delayed feedback; the scheduler regression above
separately exercises delayed synthetic feedback. Neither is a GPU speedup claim.

## Historical validation on November 16, 2026

Current upstream base: vLLM `71c3541492cf`. The initial simulation used
`919d45f`; it was repeated after rebasing without changing the results below.
This is an experimental patch, not an accepted upstream fix for #62574.

## Hardware and blocked work

The Windows host reports AMD Radeon integrated graphics. WSL PyTorch
`2.13.0+cu130` reports `torch.cuda.is_available() == False` and zero CUDA devices.
No live vLLM GPU server or GB10/DeepSeek reproduction was run. Real GPU decode
p99, TTFT and throughput are **not available**.

The CPU scheduler test environment now runs the real scheduler and KV managers
with synthetic worker outputs. The complete `test_scheduler.py` and
`test_async_scheduler.py` run passed: **319 passed** in 228.06 seconds, including
the four new enabled/disabled and sync/async controller cases. Two existing
structured-output tests bypass scheduler construction; their fixtures now
explicitly initialize the optional controller to its disabled default.

The extended run of `test_async_scheduler.py` and
`test_priority_scheduler_random.py` also passed: **31 passed** in 803.91 seconds.
This adds 12 randomized priority/preemption cases; its 19 async cases overlap the
319-case run and must not be counted twice. The stress run fetched the missing
Qwen2.5-VL model configuration online; no model weights or GPU execution were
needed. The opt-in policy remains deliberately unsupported for priority mode;
these stress cases check default-policy compatibility, not adaptive priority
scheduling.

Environment: Python 3.12.16, PyTorch 2.15.0+cpu, Triton CPU 3.8.0,
Transformers 5.23.0 and pytest 9.2.0. PyTorch differs from the checkout's 2.14.0
pin, so this is local CPU integration evidence, not a matching upstream CI image.
Source CPU package metadata was generated with `VLLM_TARGET_DEVICE=cpu` and
`python setup.py egg_info`; this does not build model-execution kernels. An
optional editable install was stopped after it started compiling the unrelated
Rust frontend; no successful complete wheel build is claimed.

Reproduction after installing CPU test dependencies and caching model configs:

```bash
VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python -m pytest \
  tests/v1/core/test_scheduler.py tests/v1/core/test_async_scheduler.py -q
```

`test_scheduler_e2e.py` requires model execution and is not part of this CPU-only
run. No GPU result may be inferred from any of the tests below.

## Executed checks

- 16 standard-library unittest cases pass: controller admission/credits,
  context cost, pending reservations, rollback refunds, invalid feedback,
  bounded state, aged minimum progress, fair shares, and local HTTP protocol
  handling (including truncated and multi-token streams).
- Modified Python files pass Ruff lint/format checks; `git diff --check` passes.
- The streaming fixture is only a protocol test, not inference evidence.

## Synthetic policy experiment only

`PYTHONPATH=. python benchmarks/adaptive_prefill/simulate.py` compares both
policies under the explicitly declared artificial device-cost formula:

`0.5 + 0.18 * decode_requests + 0.006 * context_weighted_prefill_tokens` ms.

Mixed scenario: four 16,384-token prompts and 32 short prompts; prompt chunks
capped at 1,024 tokens, aggregate token budget 8,192, identical arrival trace.
Percentiles use nearest rank.

| Synthetic metric | Fixed-budget baseline | Adaptive |
| --- | ---: | ---: |
| Short decode gap p99, ms | 52.040 | 25.045 |
| Short TTFT p95, ms | 90.484 | 35.985 |
| Long TTFT maximum, ms | 685.528 | 851.958 |
| Output tokens/s | 1767.433 | 1732.728 |
| All long prefills completed | yes | yes |

Short-only controls are identical. Long-only output throughput decreases from
40.822 to 39.997 synthetic tokens/s. Mixed-load throughput decreases about 2.0%;
long-request TTFT increases about 24.3%. These tradeoffs must remain visible.

The experiment supports testing the control logic, not a claim about vLLM GPU
performance, real p99 protection or starvation freedom under arbitrary overload.
The original issue's speculative hybrid-model configuration is intentionally
unsupported by this first implementation.

## Next required gate

Install this commit in a CUDA-capable vLLM environment. Run the added real
streaming benchmark against baseline and opt-in servers on identical hardware,
model, token budgets and arrival traces; repeat and sweep targets, then execute
the original reported configuration only after adding its missing support.

## Local CUDA validation on November 30, 2026

On source head `0143d24a`, all six scheduler end-to-end cases passed on a single
RTX PRO 500 Blackwell Laptop GPU under WSL2. The local mixed-graph fixture
covered concurrent partial prefill, prefix-cache reporting, and completion of
mixed-length requests with adaptive scheduling disabled and enabled. The runtime
used FlashInfer and pinned WSL memory for those tests.

Separate Qwen2.5-0.5B-Instruct streaming benchmarks compared adaptive at 200 ms
with the fixed per-request cap off against fixed-1024. Local scheduler
experiments lowered short first-token latency. Long latency, completion time,
and throughput depended on the arrival pattern and GPU power conditions.
The experimental patches discussed on the PR are separate from the published
scheduler. The original reported workload, multi-GPU performance, and model
quality still need validation.

## Local CUDA validation, December 2026 (commits `f60459d` through `14c814e`)

Follow-up real-GPU benchmarking on the same single RTX PRO 500 Blackwell
Laptop GPU under WSL2, Qwen3-0.6B, `benchmarks/adaptive_prefill/serve.py`
against a cold-started `vllm serve` process (24 short + 4 long concurrent
requests, no prior warmup for the long shape):

| Stage | long TTFT p95, ms | short TTFT p95, ms |
| --- | ---: | ---: |
| Before this round of fixes | ~6891 | ~214 |
| After scale-recovery + calibration-cap (`f60459d`) + decode-outlier rejection (`6ef93a8`) | ~2250–2365 | ~33–44 |
| Fixed-1024 baseline, equally cold-started, same hardware/workload | ~1666 | ~56 |

Root causes found and fixed by live tracing, each with its own commit message
and test coverage: asymmetric scale recovery after a transient overshoot;
an uncalibrated first prefill chunk sized off the bootstrap `token_ms`
estimate; a single decode-only timing sample (observed cause: Triton kernel
JIT compilation during inference) poisoning the learned per-step baseline
with no averaging; escape priority claimable by a waiting request the
scheduler's own admission loop could not reach that step; and the
calibration cap never lifting under a workload that mixes prefill and decode
from the very first step. A further residual gap after the decode-outlier
fix was traced to intentional, unit-tested `scale`-crash-on-prefill-overshoot
behavior and deliberately left unchanged.

Separately, `id(scheduler_output)` - a Python object's memory address, not
guaranteed to stay unique over an object's full lifetime once freed - was
replaced as the scheduler's step-correlation key with a dedicated monotonic
counter, for correctness under async scheduling (`max_concurrent_batches >
1`) rather than for a measured performance difference.

All 32 `test_adaptive_prefill.py` tests, 12 adaptive `test_scheduler.py`
tests, and the full `test_scheduler.py` + `test_async_scheduler.py` suites
pass (324 passed; 3 failures unrelated to this PR, needing 3 GPUs this box
doesn't have). Ruff lint and format checks pass on every changed file.

Still open: the original reported workload and speculative/hybrid-model
configuration remain out of scope by design (see validation guard in
`scheduler.py`); multi-GPU and model-quality validation remain undone; this
round's fixes have not yet had independent maintainer review.

## mypy and a test regression it caught, December 2026 (commit `982d483d24`)

Installed mypy 1.20.2 (pinned to match `.pre-commit-config.yaml`) and ran it
against every file this PR touches, following `tools/pre_commit/mypy.py`'s own
grouping. Of 21 errors surfaced, only one was in code this PR added -
`scheduler.py`'s admission sort key closed over `self.adaptive_prefill`
inside a lambda, where mypy can't carry forward the enclosing `is not None`
narrowing - fixed by capturing `last_progress` in a local first. The other 20
are pre-existing, on lines this PR's diff never touches, and were left alone.
Two more real findings were in this PR's own tests (a missing annotation, a
dict-item type mismatch) and were fixed with explicit annotations.

Fixing the second one required actually running
`test_adaptive_prefill_benchmark.py`, which this session had never done. It
turned out to have been broken since `f60459d` added
`--warmup-long-requests`: the test's `SimpleNamespace` fixture was never
updated, so every `TestStreamingBenchmark` case failed with `AttributeError`.
Fixed the fixture, and updated two stale hardcoded expectations in
`test_context_cost_mismatch` that this session's own controller fixes had
shifted without anyone re-running this file to notice. All 5 tests in it now
pass.

Still not run: `markdownlint-cli2` (needs Node.js, not installed in this
sandbox) remains unverified.

## An open, unresolved calibration bug (reviewer-reported), December 2026

@lkhun9311's review comment on commit `5a7f5b9` is confirmed real: the
mixed-step bootstrap in `complete()` solves `step_ms = device_ms -
decode_ms*decode_reqs - token_ms*units` using `token_ms`'s own unverified
default. Algebraically, a later sample at the *same* `units` reproduces
exactly that stale `token_ms` guess as its "measured" residual, regardless
of `decode_reqs`. Since `calibration_cap` pins `units` to a constant while
active, three such repeats satisfy the `>= 3` threshold without a real
measurement, and `calibration_cap` lifts on faith. Repro (5ms fixed, 4
decodes at 1ms, true per-token cost 0.1ms, default `token_ms=0.02`): grant
jumps from 128 to 1037 tokens the step the cap lifts, a ~113ms step against
a 40ms target.

A fix that blocks same-`units` samples from counting as evidence closes this
hole (unit-tested), but real-GPU benchmarking showed it trades a worse
problem for it: a single dominant long request hits the same capped grant
every step while it prefills - the common case - so with that fix
`calibration_cap` never lifts for it at all. Measured: `long_ttft_p95_ms`
went from this file's documented ~88ms steady-state to 670-1688ms across
repeated warm runs, because a 4096-token prompt now needs 32 capped steps
instead of ramping up after calibration. That regression is worse than the
bug, so it was reverted rather than landed (commit `2bd5d12f6c`).

**Resolved in commit `e7fe754c92`.** The real fix: generalize the two-point
slope fit the isolated prefill-only path already used to also cover mixed
steps (net out decode's share first, so isolated and mixed samples share
one mechanism), and have `calibration_cap` serve a deliberately
differently-sized second probe once a first sample is in hand but no
baseline is set, guaranteeing the two points needed for the slope actually
differ - instead of asking three identical probes to stand in for a
measurement. Once step_ms is set from two real data points instead of from
token_ms itself, later same-size samples are no longer circular. Verified:
the single-dominant-long-request shape now calibrates within 3-4 steps
instead of never lifting, the original adversarial repro stays bounded
(brief ~1.5x-over-target transient the existing scale backoff absorbs,
versus the original >2.8x spike), and real-GPU `long_ttft_p95_ms` across two
warm runs (64.6ms, 71.9ms) matches the documented ~88ms baseline - no
regression. 33 `test_adaptive_prefill.py` tests pass (one test's premise
described the old buggy behavior and was corrected; one new regression test
added for the reported scenario).

## Heavy-concurrency long-prompt investigation, January 2027

Prompted by a request to keep optimizing long- and short-prompt metrics and
throughput, a broader benchmark matrix was run beyond the single scenario
this file already validates (4 long + 24 short). Two distinct findings came
out of it, one a false positive and one real.

**False positive, ruled out.** Running the documented 4-long+24-short
scenario as the *first* request a freshly-launched adaptive server serves
gave `long_ttft_p95_ms` in the 4500-5300ms range - 60-80x worse than this
file's documented ~65-90ms warm figure, and reproducible across three
independent fresh-server launches, so it briefly looked like a genuine
regression. It is not: a second identical run against the *same, now-warmed*
server immediately produced `long_ttft_p95_ms=73.1ms`, matching the
documented baseline exactly. This is the cost of the controller's one-time
calibration (`token_ms`/`decode_ms` converging from their defaults) on a
request that happens to be the very first the server sees, not a regression
in steady-state behavior. The earlier apparent "8 long + 8 short shows 4x
more preemptions than baseline" finding was likewise measured on a server's
first request and does not hold once warmed: re-run after a light warm-up,
the adaptive server logged **zero preemptions** at 8+8 (vs. 4 on the
unwarmed run), confirming the extra preemptions were themselves a symptom
of cold-start calibration, not the fairness/round-robin admission design.
Lesson for future benchmarking here: always issue one throwaway request (or
more) to a freshly-launched server before recording comparison numbers -
this file's existing "warm" results already did this; the matrix that
surfaced this false alarm initially did not.

**Real finding, still open.** With both servers fully warmed and zero
preemptions on either side, 8 long (4096-token) + 8 short (16-token)
requests against this GPU's 18,944-token KV cache (8 x 4096 = 32,768 tokens
of long-prompt context alone, ~1.7x the cache) gives:

| server | long_ttft_p95_ms | output_tokens_per_s |
|---|---|---|
| baseline (fixed chunk, no `--adaptive-prefill`) | 2149.9 | 112.4 |
| adaptive | 6361.8 | 85.0 |

Adaptive is ~3x worse on long-prompt TTFT and ~24% worse on throughput than
the simple fixed-chunk baseline under this specific oversubscribed-KV-cache
shape of load, with no preemptions on either side to explain the gap. This
is consistent with `PrefillBudget.limit()`'s `request_limit_ms = allowance /
len(prefill_ids)`: dividing a fixed per-step credit evenly across every
waiting long request admits a little progress on all of them each round
rather than finishing fewer requests' prefill before starting more, which
under a small, currently-oversubscribed KV cache leaves more requests
partially admitted and waiting longer for their slice, without needing to
preempt anything to produce the slowdown. Unlike the false positive above,
this reproduces cleanly from a warm, steady state and is not explained by
calibration.

This is a real, narrow-scope limitation (heavy concurrent-long-prompt load
on a KV-cache-constrained deployment), not a general regression - the
documented 4-long+24-short scenario and lighter mixes are unaffected. No
fix is proposed here: the round-robin fair-share admission is a deliberate
design choice (documented elsewhere in this PR as prioritizing fairness
between concurrent long requests over any one request's own throughput), and
redesigning it carries the same risk of trading one regression for another
that the December 2026 calibration-cap revert above already demonstrated.
Flagging it as a known characteristic for reviewers to weigh, pending a
carefully-isolated, separately-validated fix attempt.


## Model-quality validation, January 2027

Greedy decoding (temperature=0, fixed seed) was compared between an
adaptive-prefill server and the fixed-chunk baseline, same hardware/model
(Qwen3-0.6B) as the benchmarks above, to check generation correctness
rather than timing. Sequential single-request completions for 10 varied
prompts (factual, creative, code, arithmetic) were byte-for-byte identical
between adaptive and baseline in all 10/10 cases - adaptive-prefill only
changes prefill chunk admission order, not model computation, so this is
expected.

Under concurrent load (10 simultaneous requests, one long), output
diverged in 1-5/10 prompts depending on the run, which looked at first
like an adaptive-prefill-specific correctness issue. It is not: running
the same baseline server against itself across two separate concurrent
rounds (identical prompts, identical seed, no adaptive-prefill involved
at all) also diverges on 1-2/10 prompts, and a repeat cross-server run
landed at 1/10, in line with that noise floor. This is the well-known
floating-point non-associativity of batched GPU inference - differing
batch composition across runs changes summation order in attention/MLP
kernels, so "greedy and seeded" is deterministic per fixed batch
composition, not across runs with different concurrent arrivals. Cross-
server divergence under concurrency is consistent with this baseline
noise, not with an adaptive-prefill-introduced quality regression.

