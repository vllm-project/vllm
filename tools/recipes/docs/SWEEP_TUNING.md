# Sweep Tuning

## Intel Arc Pro B70 / XPU sweeps

With `--hardware arc_pro_b70 --detect-hardware`, GPU-aware TP/DP candidate
generation uses process-visible XPU devices rather than CPU NUMA nodes.
Supported TP candidates are 1/2/4/8 (plus recipe TP), limited by GPU count
and model attention/KV head constraints. Full-card DP layouts and TP-only
layouts are evaluated; model/KV-cache fit remains a runtime check.

The full workflow reuses concurrency and scheduler stages. Before generation,
set a tested `max-model-len` in the recipe config or use an explicitly chosen
model context compatible with available memory. XPU generator and benchmark
runners are not yet hardware validated in all TP/DP configurations.

To avoid a busy port 8000, run the generated scripts with
`VLLM_RECIPE_SWEEP_PORT=8001`.

### B70 hardware-validation workflow

Run the following commands from the vLLM repository root, inside an XPU-enabled
environment or container where `vllm serve` and `vllm bench` work. The model
must have an available B70 recipe and be accessible from the test environment.

Generate a B70 full sweep (set `--max-model-len` to a tested context limit if
needed):

```bash
python3 tools/recipes/recipe_json_to_vllm_config.py \
  --model Qwen/Qwen3.5-4B --hardware arc_pro_b70 --detect-hardware \
  --input-tokens 128 --output-tokens 128 --concurrency 32 \
  --ttft-sla-ms 3000 --tpot-sla-ms 100 \
  --config-out config.yml --env-out env.sh \
  --generate-full-sweep --sweep-out-dir sweep_b70
```

Inspect generated candidates and dry-run the parallel-layout stage before
running hardware measurements:

```bash
bash tools/recipes/sweep/validate_b70_sweep.sh sweep_b70 dry-run
bash tools/recipes/sweep/validate_b70_sweep.sh sweep_b70 run
```

The `run` mode executes TP/DP, concurrency and scheduler stages. Inspect
`sweep_b70/results`, `sweep_b70/*recommendation.json` and
`sweep_b70/sweep-report.html`. The validation helper does not hide sweep
failures; use benchmark artifacts and server logs to diagnose them.

#### Optional B70 context-length capacity stage

To select context capacity **between** parallel-layout tuning and concurrency
tuning, execute the stages individually rather than using the `run` mode above:

```bash
./sweep_b70/run_full_sweep.sh --stages parallel-layout

python3 tools/recipes/sweep/context_length_sweep.py \
  --config sweep_b70/parallel-layout-config.yml \
  --env env.sh --output-dir sweep_b70/context-length \
  --candidates 4096,8192,16384,32768 \
  --input-tokens 128 --output-tokens 128 \
  --concurrency 32 --num-prompts 100 \
  --ttft-sla-ms 3000 --tpot-sla-ms 100 \
  --port 8001 --apply

./sweep_b70/run_full_sweep.sh --stages concurrency,scheduler
```

Keep the same input/output workload shape throughout all stages. Context-length
candidates are examples; choose values within the model's supported context and
appropriate to available B70 memory. The runner saves per-candidate YAML,
server and benchmark logs, `context-length-results.json` and
`context-length-config.yml`. With `--apply`, it updates
`parallel-layout-config.yml` and creates a `.before-context-sweep` backup;
without `--apply`, it leaves the selected layout configuration unchanged.

The selection objective is the **largest measured context length** satisfying
P99 TTFT/TPOT thresholds, not maximum throughput. Failed starts and missing
P99 metrics cannot qualify as passing results. This stage is optional and
does not alter the default full-sweep workflow.

Sweep tuning is optional. The converter always creates an initial `config.yml`
that can be deployed directly. Scheduler calculation is disabled by default:
TP/DP and concurrency stages remove explicit `max-num-seqs` and
`max-num-batched-tokens` so vLLM resolves its normal scheduler defaults.

Use `--tune-scheduler` only when you explicitly want workload-derived scheduler
values before the dedicated scheduler stage. For benchmark-backed tuning, the
recommended workflow is **Tune All**, which measures the serving stack in
dependency order:

```text
TP/DP -> concurrency -> scheduler
```

The examples below assume tuning is run inside the target vLLM CPU container so
hardware detection sees the same CPU, NUMA, memory, and cgroup limits as the
deployment.

## 1. Start the vLLM CPU Docker Shell

From the vLLM source tree:

```bash
mkdir -p recipe-output

docker run --rm -it \
  --entrypoint bash \
  --security-opt seccomp=unconfined \
  --cap-add SYS_NICE \
  --shm-size=4g \
  -p 8000:8000 \
  -v "$PWD/tools/recipes:/recipes:ro" \
  -v "$PWD/recipe-output:/output" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /output \
  vllm/vllm-openai-cpu:latest-x86_64
```

`/recipes` is mounted read-only from the source tree and `/output` is writable.
Run the converter, generated sweep scripts, and hardware detection inside this
container.

For additional container details, see
[RUNTIME_TUNING.md](RUNTIME_TUNING.md#vllm-cpu-docker-shell).

## 2. Recommended: Tune All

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

### Workflow options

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
concurrency stage then measures the final SLA-feasible `max_concurrency`.

### Scheduler defaults and `--tune-scheduler`

By default, `--concurrency`, token lengths, and SLA values are workload hints;
they do not cause the converter to calculate `max-num-seqs` or
`max-num-batched-tokens`. This keeps scheduler capacity independent from the
seed concurrency while TP/DP and maximum concurrency are being measured.

The default Tune All policy is:

```text
Stage 1: TP/DP        -> vLLM scheduler defaults
Stage 2: concurrency -> vLLM scheduler defaults
Stage 3: scheduler   -> calculate and benchmark scheduler candidates
```

For a directly deployable heuristic configuration, or to intentionally carry
workload-derived scheduler values into the earlier sweep stages, opt in with:

```bash
--tune-scheduler
```

With that flag, the existing workload formulas are enabled. In particular,
`max-num-seqs` uses the per-replica workload concurrency and
`max-num-batched-tokens` uses the estimated decode and prefill pressure.

A scheduler-only sweep is also an explicit opt-in to scheduler calculation: it
uses the workload formulas as benchmark seeds and compares them with vLLM
defaults.

### Generate the Tune All package

Inside the container:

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

The initial configuration remains directly deployable:

```bash
source /output/env.sh
vllm serve --config /output/config.yml
```

Before measurements, `config.yml` retains the recipe/vLLM scheduler defaults.
The sweep package separately carries explicit workload-derived values for
`max-num-seqs` and `max-num-batched-tokens`, so the benchmark can compare both
policies without making the workload heuristic the deployment default.

Stop a manually started server before running the sweep because the generated
sweep scripts start and stop their own vLLM servers.

Run all tuning stages:

```bash
/output/sweep/run_full_sweep.sh
```

The end-to-end flow produces intermediate recommendations for TP/DP and
concurrency and finishes with:

```text
/output/sweep/recommended-config.yml
/output/sweep/recommendation.json
/output/sweep/sweep-report.html
```

Inspect the final recommendation:

```bash
cat /output/sweep/recommendation.json
```

## 3. Tune All Stage Details

### Stage 1: Tune TP/DP

The parallel-layout stage measures NUMA-aware combinations of:

- `tensor-parallel-size`
- `data-parallel-size`

Primary candidates use all effective NUMA nodes:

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

The generator then applies model- and runtime-aware safety policy before any
server is started:

1. For an MoE model, if the CPU communicator does not override the variable-size
   `all_gatherv` and `reduce_scatterv` collectives used by MoE data parallelism,
   all generated candidates use `DP=1`. Every supported TP value is retained,
   so a 6-NUMA-node host tests `TP=4`, `TP=2`, and `TP=1` rather than only `TP=4`.
2. When MoE dimensions are known and expert parallelism is disabled, the fused
   MoE path flattens TP, DP, and PCP. A candidate is valid only when
   `moe_intermediate_size % (TP * DP * PCP) == 0`.
3. Failures not covered by a preflight rule remain isolated by
   `--continue-on-error` when the installed CLI supports it, with bounded
   `--resume` retries as the compatibility fallback.

Skipped candidates and reasons are saved in
`sweep/parallel_layout_skips.json`. If model metadata cannot be loaded, the
generator keeps the generic layouts and relies on the third policy.

By default, parallel-layout candidates change only TP and DP. The generated
benchmark config removes explicit `max-num-seqs` and
`max-num-batched-tokens`, so every layout uses vLLM-resolved scheduler
defaults. This prevents a scheduler value derived from the seed concurrency
from becoming part of the TP/DP selection.

With `--tune-scheduler`, the workload-derived per-replica scheduler baseline is
restored for this stage.

The stage writes:

```text
sweep/parallel-layout-config.yml
sweep/parallel-layout-recommendation.json
```

The selected TP/DP layout becomes the fixed server layout for Stage 2.

### CPU NUMA binding

Recipes rely on vLLM's native CPU NUMA and OpenMP binding, including per-DP-rank
node assignment fixed in vLLM PR #62867. Sweep generation does not override
`VLLM_CPU_OMP_THREADS_BIND`; recipe-provided environment values are preserved.
Use a vLLM image containing the fix for multi-DP CPU sweeps.

### Stage 2: Tune Concurrency

The concurrency stage keeps the selected TP/DP layout fixed while finding the
largest useful client concurrency. By default the generated benchmark config
removes explicit `max-num-seqs` and `max-num-batched-tokens`, so the seed
concurrency cannot become an artificial scheduler admission limit.

With `--tune-scheduler`, explicit scheduler values are preserved as an opt-in
behavior.

When TTFT and/or TPOT objectives are supplied, Recipes uses an **adaptive SLA
boundary search** instead of uniformly sampling the entire workload range.

The controller always measures concurrency 1 as a single-request baseline.
The supplied `--concurrency` remains the seed, which is measured next unless
it is already 1. The controller grows upward until it finds the first SLA
failure (or shrinks downward when the seed fails), reuses the baseline result
when reaching 1, then
binary-searches the integer PASS/FAIL bracket. One vLLM server remains running
throughout this refinement, so midpoint probes do not reload the model.

For example:

```text
32 PASS, 64 FAIL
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

Adaptive concurrency uses a `1800` second server-readiness timeout by default,
which is intentionally longer than the generic benchmark helper default for
CPU model loading and initialization. `run_full_sweep.sh
--server-ready-timeout VALUE` also exports the selected timeout explicitly to
the generated concurrency runner, in addition to forwarding the CLI option.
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

### Stage 3: Tune Scheduler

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

## 4. Benchmark Size, Warmup, and Failure Handling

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
- If the installed vLLM does not expose that option, the script omits it and
  automatically retries an interrupted sweep with `--resume`.
- The default is two automatic resume retries. Override it with
  `VLLM_RECIPE_SWEEP_RETRIES`.

For example:

```bash
export VLLM_RECIPE_SWEEP_RETRIES=3
/output/sweep/run_full_sweep.sh
```

## 5. Targeted Tuning Workflows

Use these modes when a full re-tune is unnecessary.

### Tune TP/DP Only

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

### Tune Concurrency Only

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

### Tune Scheduler Only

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

## 6. Recommendation Policy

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

## 7. Post-Benchmark Reporting

After Tune All finishes, `run_full_sweep.sh` automatically runs `report.py` and
writes a self-contained summary:

```text
/output/sweep/sweep-report.html
```

The HTML report includes the selected configuration, a stage summary, SLA
metrics, candidate tables, and automatic coverage observations. It uses only
Python's standard library. A report-generation error is printed as a warning
and does not change the success of the completed sweep.

The TTFT and TPOT objectives supplied to `recipe_json_to_vllm_config.py` are
embedded in every generated recommender and in `report.py`.
`run_full_sweep.sh` also passes those values explicitly to every recommendation
stage and the report. Report generation stops with an error if a stale or
manually generated recommendation JSON contains different SLA values.

Regenerate the report manually when recommendation files change:

```bash
cd /output/sweep
./report.py
```

### Optional figures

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

## 8. Deploy the Tuned Configuration

After Tune All completes:

```bash
source /output/env.sh
vllm serve --config /output/sweep/recommended-config.yml
```

## Select sweep stages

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
