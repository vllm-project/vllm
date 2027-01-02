# Sweep Tuning

Benchmark supported CPU, Intel XPU, and CUDA GPU recipes using one workflow:
TP/DP -> concurrency -> scheduler. Start with the example below, then consult
the [Details](#details) section when you need to customize the tuning.

## Getting Started

The example uses Xeon 6 and Llama-3.1-8B-Instruct. For another registered
hardware platform, select a model/hardware recipe and its matching vLLM
environment. The sweep commands are otherwise shared.

### 1. Start the vLLM Environment

From the vLLM repository root, start the target container. Ensure the model
is accessible; for gated models, authenticate or export `HF_TOKEN` first.

```bash
mkdir -p recipe-output

docker run --rm -it \
  --entrypoint bash \
  --security-opt seccomp=unconfined \
  --cap-add SYS_NICE \
  --shm-size=4g \
  -p 8000:8000 \
  -e HF_TOKEN \
  -v "$PWD/tools/recipes:/recipes:ro" \
  -v "$PWD/recipe-output:/output" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /output \
  vllm/vllm-openai-cpu:latest-x86_64
```

`/recipes` is the read-only source mount and `/output` is the writable
output directory. For XPU or CUDA, use the corresponding image and device
access options instead of the CPU image.

### 2. Generate and run the full sweep

Inside the container, generate the configuration and all three sweep stages:

```bash
python3 /recipes/recipe_json_to_vllm_config.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --hardware xeon6 \
  --detect-hardware \
  --input-tokens 128 \
  --output-tokens 128 \
  --concurrency 32 \
  --ttft-sla-ms 3000 \
  --tpot-sla-ms 100 \
  --config-out /output/config.yml \
  --env-out /output/env.sh \
  --generate-full-sweep \
  --sweep-out-dir /output/sweep
```

Run the sweep. Do not start a separate vLLM server first; the sweep manages
its own servers. Use a fresh output directory for unrelated experiments.

```bash
/output/sweep/run_full_sweep.sh
```

### 3. Find and open the sweep report

The full sweep attempts to generate `sweep-report.html` automatically after
the tuning stages finish. Inspect the generated files inside the container:

```bash
ls -lh /output/sweep/
```

| Artifact | Container path | Host path (relative to the repository root) |
| --- | --- | --- |
| HTML report | `/output/sweep/sweep-report.html` | `recipe-output/sweep/sweep-report.html` |
| Recommended server configuration | `/output/sweep/recommended-config.yml` | `recipe-output/sweep/recommended-config.yml` |
| Recommendation data | `/output/sweep/recommendation.json` | `recipe-output/sweep/recommendation.json` |

Open the host HTML file directly in a web browser. No web server is required.
If the container is on a remote host, copy the HTML file to your local
machine and open it there. The files persist after the container exits.

If no SLA-feasible final configuration is found, a recommended YAML may not
be available. If the run stops before generating a report, see
[Post-Benchmark Reporting](#post-benchmark-reporting) for manual generation
from available recommendation files.

<details>
<summary>Report template</summary>

This is a compact preview of the generated HTML report, not measured results.
Dashes stand for values populated from the benchmark results.

#### vLLM Recipe Sweep — Llama-3.1-8B-Instruct (128 input / 128 output tokens)

| Recommended concurrency | Output tokens/s | Mean p99 TTFT | Mean p99 TPOT | TTFT SLA | TPOT SLA | Required combined compliance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | — | — | — | 3000 ms | 100 ms | 99% |

#### Recommended configuration

| Setting | Value |
| --- | --- |
| `tensor-parallel-size` | — |
| `data-parallel-size` | — |
| Max concurrency (deployment metadata) | — |
| `max-num-seqs` | — |
| `max-num-batched-tokens` | — |

#### Stage summary

| Stage | Status | Output tok/s | Goodput req/s | p99 TTFT ms | p99 TPOT ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Parallel layout | — | — | — | — | — |
| Concurrency | — | — | — | — | — |
| Scheduler | — | — | — | — | — |

#### Concurrency candidates (excerpt)

| Concurrency | Output tok/s | Req/s | Goodput req/s | Compliance | p99 TTFT ms | p99 TPOT ms | SLA | SLA reason |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | — | — | — | — | — | — | — | — |
| 32 | — | — | — | — | — | — | — | — |

The full report also includes parallel-layout and scheduler candidate tables
and automatic observations about SLA failures and benchmark coverage.

</details>

### 4. Deploy the tuned configuration

If `recommended-config.yml` was produced, start the tuned server:

```bash
source /output/env.sh
vllm serve --config /output/sweep/recommended-config.yml
```

## Details

<details>
<summary>Expand tuning details</summary>

### Hardware scope

Sweep tuning is optional and applies to supported CPU, Intel XPU, and CUDA GPU
recipes. The converter generates an initial deployable configuration before
benchmarking. Hardware detection selects resources through the backend
registered for the resolved recipe hardware ID.

| Backend | Example registered hardware ID | Parallel-layout resources |
| --- | --- | --- |
| CPU | `xeon6` | Effective NUMA nodes and host memory |
| Intel XPU | `arc_pro_b70` | Process-visible XPU devices and VRAM |
| NVIDIA CUDA | `b200` | Process-visible CUDA devices and VRAM |

The shared workflow tunes TP/DP, concurrency, and scheduler parameters in
dependency order. Candidate generation and runtime policies depend on backend
capabilities, model constraints, and available resources. Support for additional
hardware IDs requires a registered backend; a recipe alone does not imply sweep
support. Not every TP/DP combination has been validated on hardware.

Use a tested model context limit when necessary (for example with
`--max-model-len`). All examples below use Xeon 6; to tune another registered
platform, select an available model/hardware recipe and use the corresponding
vLLM environment with the required devices exposed.

For benchmark-backed tuning, the recommended workflow is **Tune All**:

```text
TP/DP -> concurrency -> scheduler
```

### Environment and benchmark preparation

Run detection and benchmarks in the deployment environment so process-visible
CPU/NUMA resources, accelerator devices, and memory limits match production.
Keep `/recipes` read-only and `/output` writable. To avoid a busy benchmark
port, set `VLLM_RECIPE_SWEEP_PORT=8001` before running the generated scripts.
Preview parallel-layout candidates with `run_parallel_layout_sweep.sh --dry-run`.

See [Runtime Tuning](RUNTIME_TUNING.md#vllm-cpu-docker-shell) for the initial
configuration workflow.

### Configurable parameters

| Converter option | Purpose |
| --- | --- |
| `--model`, `--hardware`, `--strategy` | Select the model, backend, and optional recipe strategy |
| `--detect-hardware` | Discover effective resources; required for TP/DP and full sweeps |
| `--input-tokens`, `--output-tokens` | Fixed benchmark workload shape |
| `--concurrency` | Representative TP/DP load and adaptive search seed |
| `--ttft-sla-ms`, `--tpot-sla-ms` | Latency objectives in milliseconds |
| `--target-qps` | Optional workload hint for scheduler heuristics |
| `--max-model-len` | Explicit context-length override |
| `--tune-scheduler` | Opt in to workload-derived initial scheduler settings |
| `--sweep-stage` | Select `parallel-layout`, `concurrency`, `scheduler`, or `all` |
| `--config-out`, `--env-out`, `--sweep-out-dir` | Output paths |

| Generated runner option or environment variable | Purpose |
| --- | --- |
| `--server-ready-timeout` | Server startup timeout in seconds |
| `VLLM_RECIPE_SWEEP_PORT` | Benchmark server port (default 8000) |
| `VLLM_RECIPE_SWEEP_RETRIES` | Opt-in retry count (default 0) |
| `--stages` | Select stages in a generated full sweep |
| `--resume` | Reuse existing benchmark results where supported |
| `--growth-factor`, `--max-concurrency-cap` | Adaptive concurrency search controls; pass to the concurrency runner |

See [Workload Information](RUNTIME_TUNING.md#workload-information) for the
shared workload hints and [Select sweep stages](#select-sweep-stages) for
stage selection and compatible flags.

### Recommended: Tune All

Use `--generate-full-sweep` by default when you want benchmark-backed runtime
tuning. It measures TP/DP first, then the highest useful concurrency, then
scheduler parameters using the selected layout and concurrency.

```mermaid
flowchart TD
    I[["Input<br/>Recipe + detected hardware<br/>fixed input/output workload shape"]]

    A1("1. Tune TP/DP<br/>tensor-parallel-size + data-parallel-size")
    O1[/"parallel-layout-config.yml<br/>selected TP/DP"/]

    A2("2. Tune concurrency<br/>max_concurrency")
    O2[/"concurrency-recommendation.json<br/>recommended max_concurrency"/]

    A3("3. Tune scheduler<br/>max-num-seqs + max-num-batched-tokens")
    O3[/"recommended-config.yml<br/>final vLLM server config"/]

    I --> A1
    A1 --> O1
    O1 --> A2
    A2 --> O2
    O2 --> A3
    A3 --> O3
```

#### Workflow options

The table is ordered by the tuning sequence. **Tune All** is the recommended
default; the other modes are useful when only one part of the serving stack
needs to be re-measured.

| Goal | Option | Tuning sequence |
| --- | --- | --- |
| **Tune all (recommended)** | `--generate-full-sweep` | **1. TP/DP -> 2. concurrency -> 3. scheduler** |
| Tune TP/DP only | `--generate-parallel-layout-sweep` | 1. TP/DP |
| Tune concurrency only | `--generate-concurrency-sweep` | 2. concurrency |
| Tune scheduler only | `--generate-scheduler-sweep` (`--generate-sweep` alias) | 3. scheduler |

All workflows keep one fixed input/output workload shape and require
`--input-tokens`, `--output-tokens`, and `--concurrency`.

For **Tune All**, the supplied `--concurrency` is the representative load used
for the initial TP/DP comparison and to size the benchmark request set. The
concurrency stage uses it as the adaptive search seed and measures the final
SLA-feasible `max_concurrency`. Concurrency 1 is always measured as a baseline
when adaptive SLA search is enabled.

#### Scheduler defaults and `--tune-scheduler`

By default, workload hints do not overwrite `max-num-seqs` or
`max-num-batched-tokens` in the initial configuration. Early sweep stages
use the following scheduler baseline policies:

| Stage | CPU | Intel XPU and CUDA GPU |
| --- | --- | --- |
| TP/DP | vLLM-resolved scheduler defaults | Preserve explicit recipe scheduler settings; otherwise use vLLM defaults |
| Concurrency (Tune All) | Selected TP/DP configuration | Selected TP/DP configuration |
| Scheduler | Benchmark workload-derived and vLLM-default candidates | Same shared policy |

Preserving explicit GPU recipe settings during layout tuning avoids silently
changing scheduler capacity before comparing layouts. A standalone concurrency
sweep removes explicit scheduler settings by default, independently of backend.

For a directly deployable heuristic configuration, or to intentionally carry
workload-derived scheduler values into the earlier sweep stages, opt in with:

```bash
--tune-scheduler
```

With that flag, `max-num-seqs` uses per-replica workload concurrency and
`max-num-batched-tokens` uses estimated decode and prefill pressure.
A scheduler-only sweep also calculates workload-derived benchmark seeds and
compares them with vLLM defaults.

The initial `config.yml` remains directly deployable with recipe/vLLM scheduler
settings unless `--tune-scheduler` is supplied. The dedicated scheduler stage
recalculates benchmark seeds after measuring concurrency. See
[Runtime Tuning](RUNTIME_TUNING.md#getting-started) for direct serving.

### Tune All Stage Details

#### Stage 1: Tune TP/DP

The parallel-layout stage measures backend-aware combinations of:

- `tensor-parallel-size`
- `data-parallel-size`

Candidate generation uses the detected resources and model constraints.

##### CPU layout candidates

Primary CPU candidates use all effective NUMA nodes:

```text
tensor-parallel-size * data-parallel-size = effective NUMA nodes
```

The effective NUMA-node count comes from hardware detection; it is not fixed by
the sweep generator. The table below shows representative detected topologies.

TP is restricted to the supported values `1`, `2`, `4`, and `8`. The sweep also
includes the largest supported TP size that does not exceed the effective
NUMA-node count, even if that layout leaves some NUMA nodes idle.

| Effective NUMA nodes | Generated layouts |
| ---: | --- |
| 2 | `TP=2, DP=1`; `TP=1, DP=2` |
| 4 | `TP=4, DP=1`; `TP=2, DP=2`; `TP=1, DP=4` |
| 6 | `TP=4, DP=1` (4 of 6 nodes); `TP=2, DP=3`; `TP=1, DP=6` |
| 8 | `TP=8, DP=1`; `TP=4, DP=2`; `TP=2, DP=4`; `TP=1, DP=8` |

The CPU generator then applies model- and runtime-aware safety policy before
any server is started:

1. For an MoE model, if the CPU communicator does not override the variable-size
   `all_gatherv` and `reduce_scatterv` collectives used by MoE data parallelism,
   all generated candidates use `DP=1`. Every supported TP value is retained,
   so a 6-NUMA-node host tests `TP=4`, `TP=2`, and `TP=1` rather than only `TP=4`.
2. When MoE dimensions are known and expert parallelism is disabled, the fused
   MoE path flattens TP, DP, and PCP. A candidate is valid only when
   `moe_intermediate_size % (TP * DP * PCP) == 0`.

If CPU model metadata cannot be loaded, the generator retains generic layouts
and relies on runtime validation.

##### GPU layout candidates (Intel XPU and CUDA)

GPU layouts are bounded by process-visible accelerator devices rather than host
NUMA nodes. The supported TP values are normally 1, 2, 4, and 8, plus recipe TP,
subject to the device count and model head constraints. The recipe TP is tried
first. Single-node GPU layout sweeps currently require PP and context
parallelism to be 1 and expert parallelism to be disabled.

| Backend | Candidate policy |
| --- | --- |
| Intel XPU | TP-only layouts; full-card DP layouts when the model is known to be dense and the backend permits DP |
| CUDA | TP-only layouts with the current backend policy |

For smaller TP candidates, the shared GPU planner uses available VRAM and model
weight/KV-cache estimates where reliable metadata and the loading format permit.
The backend provides memory reserves and weight-estimation margins. Infeasible
estimates are recorded as skips; missing estimates do not prove that a layout
fits. Actual server startup is required to validate memory fit and backend
compatibility. If model head constraints are unavailable, only recipe TP is
considered.

##### Shared candidate handling

Skipped candidates and reasons are saved in
`sweep/parallel_layout_skips.json`. Failure isolation depends on the installed
benchmark CLI; see [Failure Handling](#benchmark-size-warmup-and-failure-handling).

By default, parallel-layout candidates change only TP and DP. CPU sweeps omit
explicit scheduler values, whereas GPU sweeps retain recipe scheduler settings.
With `--tune-scheduler`, the workload-derived per-replica scheduler baseline
is used instead.

The stage writes:

```text
sweep/parallel-layout-config.yml
sweep/parallel-layout-recommendation.json
```

The selected TP/DP layout becomes the fixed server layout for Stage 2.

#### CPU NUMA binding

Recipes rely on vLLM's native CPU NUMA and OpenMP binding, including per-DP-rank
node assignment fixed in vLLM PR #62867. Sweep generation does not override
`VLLM_CPU_OMP_THREADS_BIND`; recipe-provided environment values are preserved.
Use a vLLM image containing the fix for multi-DP CPU sweeps.

#### Optional context-length capacity sweep

After selecting TP/DP, an optional context-length stage can measure the largest
`max-model-len` that meets the P99 TTFT/TPOT objectives. This is separate from
maximizing throughput. Use the same input/output workload throughout and choose
context candidates supported by the model and available host or device memory.
The helper starts and stops its own servers in the selected backend environment.

Using the Xeon 6 Tune All package generated above:

```bash
/output/sweep/run_full_sweep.sh --stages parallel-layout

python3 /recipes/sweep/context_length_sweep.py \
  --config /output/sweep/parallel-layout-config.yml \
  --env /output/env.sh --output-dir /output/sweep/context-length \
  --candidates 4096,8192,16384,32768 \
  --input-tokens 128 --output-tokens 128 \
  --concurrency 32 --num-prompts 100 \
  --ttft-sla-ms 3000 --tpot-sla-ms 100 \
  --port 8001 --apply

/output/sweep/run_full_sweep.sh --stages concurrency,scheduler
```

The runner saves per-candidate YAML, server and benchmark logs,
`context-length-results.json`, and `context-length-config.yml`. With `--apply`,
it updates `parallel-layout-config.yml` and creates a `.before-context-sweep`
backup. Without that flag, it leaves the selected configuration unchanged.
A candidate is ineligible if startup fails, any benchmark request fails,
or required P99 metrics are missing.
This optional stage does not change the default full-sweep workflow.

#### B70 hardware-validation workflow

Use the shared workflow above with an available B70 recipe in an XPU-enabled
environment. The optional `sweep/validate_b70_sweep.sh` helper can dry-run or
execute all stages and does not hide benchmark failures. Inspect the results,
recommendation files, and server logs when diagnosing a failure.

#### Stage 2: Tune Concurrency

The concurrency stage keeps the selected TP/DP layout fixed while finding the
largest useful client concurrency. Tune All reuses the selected layout and its
scheduler settings. Standalone concurrency sweeps omit explicit scheduler
settings by default; use `--tune-scheduler` to opt in to workload-derived
settings. An explicit sequence limit can constrain the measured concurrency,
so inspect the selected configuration before interpreting the SLA boundary.

When TTFT and/or TPOT objectives are supplied, Recipes uses an **adaptive SLA
boundary search** instead of uniformly sampling the entire workload range.

The controller always measures concurrency 1 as a single-request baseline.
The supplied `--concurrency` remains the seed, which is measured next unless
it is already 1. The controller grows upward until it finds the first SLA
failure (or shrinks downward when the seed fails), reuses the baseline result
when reaching 1, then binary-searches the integer PASS/FAIL bracket. One vLLM
server remains running throughout this refinement, so midpoint probes do not
reload the model.

For example:

```text
1 baseline, 32 PASS, 64 FAIL
        -> 48
        -> 40 or 56
        -> ...
        -> adjacent PASS / FAIL boundary
```

A point is SLA-feasible only when all of the following hold:

1. Every measured run completes without failed requests.
2. Median P99 TTFT is at or below the supplied TTFT objective.
3. Median P99 TPOT is at or below the supplied TPOT objective.
4. Duration-weighted combined request compliance is at least the configured
   minimum (`0.99`, or 99%, by default).

The combined-compliance check is intentionally stricter than looking at the
TTFT and TPOT P99 columns independently. `vllm bench serve --goodput` counts
requests that satisfy all supplied latency objectives, and the recommender
estimates the combined compliant-request fraction across repeated runs as:

```text
sum(request_goodput * duration) / sum(completed_requests)
```

Therefore a candidate can have P99 TTFT below 3000 ms and P99 TPOT below
100 ms but still be SLA-ineligible if fewer than 99% of requests satisfy both
objectives together. For example, a reported combined compliance of `98.96%`
fails the default `99.00%` requirement even when both displayed P99 metrics
pass. The HTML report shows the combined compliance, required threshold, and
the specific SLA failure reason for each candidate.

Adaptive concurrency uses a 1800-second server-readiness timeout by default.
Model loading and initialization can require longer on CPU, XPU, or CUDA,
depending on model size, storage, and runtime. Set an appropriate timeout with
`run_full_sweep.sh --server-ready-timeout VALUE`, which exports the timeout to
the generated concurrency runner and forwards the CLI option.
This avoids falling back to a shorter adaptive-helper timeout when the
concurrency stage is invoked through the full staged workflow.

The default growth factor is `2` and the default hard cap is `1000`.
Generated runners accept `--growth-factor VALUE` and
`--max-concurrency-cap VALUE`.

Without TTFT/TPOT objectives there is no SLA boundary. In that mode the
generated runner keeps vLLM Workload Explorer:

```text
vllm bench sweep serve_workload --workload-var max_concurrency
```

The stage writes:

```text
sweep/concurrency-recommendation.json
```

`max_concurrency` is benchmark/deployment metadata. It is **not** written as a
`vllm serve` configuration parameter.

#### Stage 3: Tune Scheduler

Before the scheduler sweep, `prepare_scheduler.py` recalculates the scheduler
baseline from:

```text
selected TP/DP
        +
selected max_concurrency
        +
fixed input/output token shape
```

The scheduler stage keeps an explicit `max-num-seqs` at the per-replica
concurrency lower bound while tuning `max-num-batched-tokens`. It also compares
the explicit sequence limit with the vLLM default.

The per-replica sequence baseline is recalculated as:

```text
max-num-seqs = ceil(selected max_concurrency / selected data-parallel-size)
```

The directed scheduler sweep does not test `max-num-seqs` below this value;
doing so limits immediately active requests and can turn scheduler queueing into
severe TTFT degradation. It keeps the existing batch-budget curve around the
baseline and also measures three vLLM-default reference candidates:

| Reference candidate | `max-num-seqs` | `max-num-batched-tokens` |
| --- | --- | --- |
| `vllm_default_max_num_seqs` | vLLM default | generated value |
| `vllm_default_max_num_batched_tokens` | generated value | vLLM default |
| `vllm_defaults` | vLLM default | vLLM default |

The default references do not hard-code values such as 128 or 2048. The sweep
omits the selected scheduler argument and lets the installed vLLM resolve its
normal platform-, world-size-, model-, and usage-context-aware default.

If a default-reference candidate wins, the corresponding scheduler key is
omitted from `recommended-config.yml`.

### Benchmark Size, Warmup, and Failure Handling

Measured request count scales with concurrency using:

```text
num_prompts = min(1000, max(100, concurrency * 10))
```

This targets about ten concurrency turnovers when neither bound applies. The
100-prompt floor avoids very small samples for P99/compliance measurements, and
the 1000-prompt cap bounds sweep runtime.

Before a measured parameter combination, generated scripts use one unmeasured
warmup containing one full concurrency window. Warmup output is retained as
`warmup.json` for auditing but is excluded from recommendation statistics.

Generated scripts also handle sweep-run failures without discarding completed
work:

- If the installed vLLM CLI supports `--continue-on-error`, the generated script
  enables it.
- If the installed vLLM does not expose that option, the script omits it.
  Some failures can terminate the stage.
- Automatic retries are disabled by default (`0`). Set
  `VLLM_RECIPE_SWEEP_RETRIES` to opt in. Retries use `--resume` when the
  experiment directory exists; otherwise they restart the stage.
  Inspect startup errors before retrying a deterministically failing layout.

For example:

```bash
export VLLM_RECIPE_SWEEP_RETRIES=3
/output/sweep/run_full_sweep.sh
```

### Targeted Tuning Workflows

Use these modes when a full re-tune is unnecessary.

#### Tune TP/DP Only

Use this when only the parallel layout needs to be measured. This mode stops
after selecting `tensor-parallel-size` and `data-parallel-size`:

```bash
python3 /recipes/recipe_json_to_vllm_config.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --hardware xeon6 \
  --detect-hardware \
  --input-tokens 128 \
  --output-tokens 128 \
  --concurrency 32 \
  --ttft-sla-ms 3000 \
  --tpot-sla-ms 100 \
  --config-out /output/config.yml \
  --env-out /output/env.sh \
  --generate-parallel-layout-sweep \
  --sweep-out-dir /output/sweep
```

Run:

```bash
/output/sweep/run_parallel_layout_sweep.sh
/output/sweep/recommend_parallel_layout.py
```

The result is `/output/sweep/parallel-layout-config.yml`. Use Tune All when
concurrency and scheduler tuning should follow the selected layout.

#### Tune Concurrency Only

Use this when TP/DP and scheduler configuration are already fixed and only
concurrent serving capacity needs to be measured:

```bash
python3 /recipes/recipe_json_to_vllm_config.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --hardware xeon6 \
  --detect-hardware \
  --input-tokens 128 \
  --output-tokens 128 \
  --concurrency 32 \
  --ttft-sla-ms 3000 \
  --tpot-sla-ms 100 \
  --config-out /output/config.yml \
  --env-out /output/env.sh \
  --generate-concurrency-sweep \
  --sweep-out-dir /output/sweep
```

Run:

```bash
/output/sweep/run_concurrency_sweep.sh
/output/sweep/recommend_concurrency.py
```

#### Tune Scheduler Only

Use this when TP/DP and target concurrency are already known:

```bash
python3 /recipes/recipe_json_to_vllm_config.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --hardware xeon6 \
  --detect-hardware \
  --input-tokens 128 \
  --output-tokens 128 \
  --concurrency 32 \
  --ttft-sla-ms 3000 \
  --tpot-sla-ms 100 \
  --config-out /output/config.yml \
  --env-out /output/env.sh \
  --generate-scheduler-sweep \
  --sweep-out-dir /output/sweep
```

`--generate-sweep` remains a backward-compatible alias for
`--generate-scheduler-sweep`.

Run:

```bash
/output/sweep/run_sweep.sh
/output/sweep/recommend.py
```

### Recommendation Policy

With TTFT/TPOT objectives, benchmark commands use vLLM `--goodput`.

For TP/DP and scheduler selection, the recommender:

1. Excludes invalid configurations and failed benchmark measurements.
2. Calculates duration-weighted combined request compliance across successful
   runs from request goodput and run duration.
3. Requires the median P99 TTFT and P99 TPOT objectives independently.
4. Also requires the combined request-compliance ratio to meet
   `--minimum-compliance`, which defaults to `0.99`.
5. Establishes the highest mean output-token throughput among eligible
   configurations, then applies the selection policy below.

The P99 checks and combined-compliance check answer different questions. P99
verifies the tail of each latency metric independently; combined compliance
verifies that the required fraction of requests satisfy all configured
objectives together. A candidate must pass both forms of validation to be
marked SLA eligible.

For a scheduler-only comparison with one fixed TP/DP layout, candidates within
1% of the highest eligible output-token throughput are treated as practically
equivalent. Within that set, the recommender prefers the candidate with fewer
explicit scheduler overrides, followed by compliance, goodput, and throughput.
This avoids hard-coding a scheduler value for a difference that is likely within
normal run-to-run variation. Change or disable the equivalence range with:

```bash
/output/sweep/recommend.py --throughput-equivalence-percent VALUE
```

Use `0` to restore exact highest-throughput selection. TP/DP comparisons still
use exact highest-throughput selection because changing a parallel layout is a
material deployment decision.

For concurrency selection, the policy instead selects the **highest
SLA-feasible `max_concurrency`**, with throughput/compliance metrics used to
break ties.

Change the compliance threshold with:

```bash
/output/sweep/recommend.py --minimum-compliance VALUE
```

If no configuration is SLA-feasible, the recommendation JSON records a
best-effort candidate. A deployable final configuration is produced only when
the required recommendation stages succeed.

### Post-Benchmark Reporting

The HTML report shown in [Getting Started](#getting-started) is generated by
`report.py` from recommendation and summary JSON files. It uses only Python's
standard library. A report-generation error is printed as a warning
and does not change the success of the completed sweep.

The TTFT and TPOT objectives supplied to `recipe_json_to_vllm_config.py` are
embedded in every generated recommender and in `report.py`.
`run_full_sweep.sh` also passes those values explicitly to every recommendation
stage and the report. Report generation stops with an error if a stale or
manually generated recommendation JSON contains different SLA values.

Regenerate the report manually when recommendation files change or if an
earlier stage stopped the full sweep before reporting. At least one
recommendation JSON file must exist and its SLA must match the report:

```bash
cd /output/sweep
./report.py
```

#### Optional figures

Every generated sweep package includes a standalone analysis helper. It is not
called by `run_full_sweep.sh` or any stage runner, so figure generation cannot
start, resume, or alter a sweep.

After one or more benchmark stages finish, install the plotting dependencies:

```bash
cd /output/sweep
python3 -m pip install -r requirements.txt
```

Preview the planned figures, then generate them from the completed
`summary.json` files:

```bash
./visualize.py --dry-run
./visualize.py
```

Use `--stage parallel-layout`, `--stage concurrency-tuning`, or
`--stage runtime-tuning` to analyze selected stages. The helper writes PNG files
under each stage's `figures/` directory. See the generated `VISUALIZATION.md`
for the figure set and additional examples.

### Select sweep stages

Sweep implementation and reporting helpers live in `tools/recipes/sweep/`.
The shared GPU layout planner (`gpu_layouts.py`) takes backend-supplied TP
limits and DP policy. CPU NUMA layouts retain their existing constraints.
The converter remains `tools/recipes/recipe_json_to_vllm_config.py`.
Hardware-specific discovery and runtime policies live in `tools/recipes/hardware/`.

Use `--sweep-stage concurrency` to generate only a concurrency sweep against
the supplied recipe's fixed TP/DP layout, for example:

```bash
python3 tools/recipes/recipe_json_to_vllm_config.py \
  --model meta-llama/Llama-3.1-8B-Instruct --hardware xeon6 \
  --input-tokens 128 --output-tokens 128 --concurrency 32 \
  --ttft-sla-ms 3000 --tpot-sla-ms 100 \
  --sweep-stage concurrency --sweep-out-dir sweep
./sweep/run_concurrency_sweep.sh
./sweep/recommend_concurrency.py
```

`--sweep-stage` accepts `parallel-layout`, `concurrency`, `scheduler`, or `all`.
The existing `--generate-*-sweep` flags remain supported; do not combine them
with `--sweep-stage`. `parallel-layout` and `all` require `--detect-hardware`.

In a package generated with `--sweep-stage all` or `--generate-full-sweep`,
select the stages to execute:

```bash
./sweep/run_full_sweep.sh --stages concurrency
./sweep/run_full_sweep.sh --stages concurrency,scheduler
./sweep/run_full_sweep.sh --stages scheduler --resume
```

The default is all three stages. Selected stages run in dependency order.
Skipping parallel-layout reuses `parallel-layout-config.yml` if present;
otherwise the runner copies the generated `initial-config.yml` as the fixed
layout. Scheduler-only execution requires `concurrency-recommendation.json`
from an earlier concurrency run. Remaining arguments go to the selected sweep
runners. Use separate output directories for unrelated experiments.

</details>
