# Expert-load statistics

Expert-load statistics count routed assignments by physical expert slot. They
are an opt-in diagnostic and do not enable or change expert placement balancing.
Counts represent assignment volume, not exact unique-token totals.
See the [RFC discussion](https://github.com/vllm-project/vllm/issues/70892).

## Configuration

```bash
vllm serve MODEL --expert-load-stats-config \
  '{"enabled":true,"log_interval":1000,"window_size":100,"trace_output_dir":"./expert-load"}'
```

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Enable physical-slot collection and balancedness reporting. |
| `log_interval` | `1000` | Scheduler steps between reports. |
| `window_size` | `100` | Number of scheduler steps retained for each trace report. |
| `trace_output_dir` | `null` | Write trace and summary records as JSONL files in this directory. |

The JSON and dotted CLI forms are supported. Python callers can pass
`expert_load_stats_config` to `LLM` or `EngineArgs`.

When the config is omitted, `eplb_config.log_balancedness=true` enables the
compatibility balancedness report only when EPLB is enabled. An explicit config
takes precedence: `{}` and `{"enabled":false}` both disable statistics, even
when the legacy flag is set.
A trace directory by itself does not enable collection. JSONL output requires
`enabled=true` and a set `trace_output_dir`.

## Collection and reports

Each valid routed assignment is counted under the global physical slot selected
for execution. Static placement uses its resolved physical map; with EPLB, the
active EPLB map selects the slot. With EPLB enabled, statistics reuse the
shared physical-load state and do not count the assignment a second time.

Explicit stats report every `log_interval` post-warmup scheduler steps. The
compatibility flag follows its configured EPLB step cadence. At either report,
the EP group reduces latest-step counts to its reporting leader. The report
includes assignment totals by destination EP rank and the minimum, mean, and
maximum per-layer balancedness. Both selectors use this same formula and log
line. Compatibility reporting does not affect EPLB policy eligibility.
Per-layer balancedness is mean
destination-rank load divided by maximum destination-rank load; zero-load
layers report `0`. A one-rank EP group reports locally. Target and eligible MoE
draft models are reported separately. Zero-token scheduler steps advance the
report clock with zero assignments.

TP replicas are deduplicated, while sequence-parallel shards and PCP router
rows each contribute their assignments. DCP replicas of a decode request are
counted for each PCP router execution, so totals include replicated DCP work.
Ubatches count only their valid rows.

Without `trace_output_dir`, collection reports summaries only and does not
create JSONL files or writer jobs. With tracing, the lookback ends at each
report step and contains up to `window_size` steps, clipped at the first
scheduler step. Overlapping trace reports intentionally repeat rows.

## JSONL records

The reporting leader writes a separate UUID-named file for each model role.
File names include DP, TP, PP, and EP rank labels. A
`vllm.expert_load.physical_to_logical_map` record identifies the logical expert
at each physical slot for a map generation; unmapped slots are `null`. The map
record appears before trace counts that use it.

Each `vllm.expert_load.iteration` record represents one physical slot in one
layer and includes the scheduler iteration, scalar count, destination EP rank,
map generation, trace-window bounds, backend, and whether the slot had zero
load. `physical_slot_owners` in the map record gives the owner for each slot.
The `vllm.expert_load` record contains per-layer latest-step totals and a count
vector indexed by physical slot.

The asynchronous writer is bounded and does not block inference. File-writer
backpressure can drop JSONL trace rows while console balancedness continues on
its configured cadence; console reporting does not wait for file I/O.
`vllm.expert_load.trace_dropped` records identify the layer, map generation,
affected step window, and whether the map snapshot was unavailable or writer
backpressure dropped the detail. While a writer is blocked, pending drop
details retain at most two generations per layer. Further generations are
coalesced into a record with `map_generation: null` and a
`map_generation_range`; `dropped_iterations` remains the exact total. At most
the active map and two old map generations are retained per layer.

## Support and lifecycle

Collection follows the MoE placements and configurations supported by EPLB
when the selected provider exposes the physical load and destination ownership
views. This includes a one-rank EP group, static placement, active EPLB maps,
and ROCm AITER MegaMoE when EPLB is enabled. Native DeepGEMM MegaMoE supports
TP>1 with active EPLB when its provider exposes source-shard ownership;
standalone stats at TP>1 remain unsupported. At TP=1, a native MegaMoE draft
without a shared EPLB load view may use standalone recording while EPLB is
enabled for the target, subject to the standalone backend restrictions below.
Dense-only PP stages register no reporter. Standalone recording does not
support the `moonep` or `passthrough` all-to-all backends or LoRA. An
EPLB-backed provider can report through EPLB's shared pass with `passthrough`,
because stats do not install a standalone recorder on that path.
Unsupported explicit providers fail during startup; unsupported compatibility
reporting warns once and skips the collector.
Existing EPLB restrictions still apply, including any limits on ubatching or
context parallelism for a selected backend.

During Elastic EP resize, vLLM exports the available trace window using the old
EP group and map, preserves overlapping EPLB policy rows and their cursor, and
registers stats against the new group. Trace-only history is cleared and the
new trace lookback starts empty. After scale-down to one EP rank, the first
report is local and needs no peer collective. A healthy Sentinel retry clears
partial trace state but preserves the monotonic report iteration in the
existing file. After scale-down, reporting stays suppressed while the old EP
group is invalid. Fault tolerance currently excludes PCP and MoE draft models.
Graceful shutdown drains accepted writer output. It performs a final trace
reduction only when both DP and EP have one rank; otherwise the reduction is
skipped because the peer ranks may already be shutting down. Unreported
counters and trace rows may be lost in that case. Abrupt shutdown can also lose
buffered output.
