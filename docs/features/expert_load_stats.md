# Expert-load statistics

Expert-load statistics count routed assignments by physical expert slot. They
are an opt-in diagnostic and do not enable or change expert placement balancing.
Counts represent assignment volume, not exact unique-token totals.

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
legacy balancedness report. An explicit config takes precedence: `{}` and
`{"enabled":false}` both disable statistics, even when the legacy flag is set.
A trace directory by itself does not enable collection. JSONL output requires
`enabled=true` and a set `trace_output_dir`.

## Collection and reports

Each valid routed assignment is counted under the global physical slot selected
for execution. Static placement uses its resolved physical map; with EPLB, the
active EPLB map selects the slot. With EPLB enabled, statistics reuse the
shared physical-load state and do not count the assignment a second time.

After each `log_interval` post-warmup scheduler steps, the EP group reduces the
latest-step counts to its reporting leader. The report includes assignment
totals by destination EP rank and the minimum, mean, and maximum per-layer
balancedness. Per-layer balancedness is mean destination-rank load divided by
the maximum destination-rank load; zero-load layers report `0`. Target and
eligible MoE draft models are reported separately. Zero-token scheduler steps
advance the report clock with zero assignments.

TP replicas are deduplicated, while sequence-parallel shards and PCP router
rows each contribute their assignments. DCP replicas of a decode request are
counted for each PCP router execution, so totals include replicated DCP work.
Ubatches count only their valid rows.

Without `trace_output_dir`, collection reports summaries only. With tracing,
the lookback ends at each report step and contains up to `window_size` steps,
clipped at the first scheduler step. Overlapping trace reports intentionally
repeat rows.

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

The asynchronous writer is bounded and does not block inference. Under writer
backpressure, trace rows can be dropped while the latest summary is retained or
coalesced. `vllm.expert_load.trace_dropped` records identify the layer, map
generation, affected step window, and whether the map snapshot was unavailable
or writer backpressure dropped the detail. While a writer is blocked, pending
drop details retain at most two generations per layer. Further generations are
coalesced into a record with `map_generation: null` and a
`map_generation_range`; `dropped_iterations` remains the exact total. At most
the active map and two old map generations are retained per layer.

## Support and lifecycle

Explicit collection currently requires CUDA, expert parallelism with EP size
greater than one, and an EPLB-compatible all-to-all backend with either static
placement or an active EPLB map.
DeepGEMM MegaMoE is supported with TP=1 and a DP-backed EP group, including
static placement when EPLB is disabled.
Collection follows the supported MoE/EPLB topology, including ubatching and
PCP/DCP context parallelism where the GPU model runner accepts their
combination. LoRA, EC transfer, KV-sharing fast prefill, and adaptive
verification are unsupported. The `moonep` and `passthrough` all-to-all
backends are unsupported. Unsupported explicit configurations fail during
startup; unsupported legacy reporting warns once and skips the new collector.

During Elastic EP resize, vLLM exports the available trace window using the old
EP group and map, then resets history and the report clock for the new group.
Graceful shutdown drains accepted writer output. It performs a final trace
reduction only when both DP and EP have one rank; otherwise the reduction is
skipped because the peer ranks may already be shutting down. Unreported
counters and trace rows may be lost in that case. Abrupt shutdown can also lose
buffered output.
