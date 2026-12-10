# [RFC]: Decouple expert-load visibility from EPLB

**Status:** Draft for discussion

**Related work:** [PR #58220](https://github.com/vllm-project/vllm/pull/58220),
[RFC #30696](https://github.com/vllm-project/vllm/issues/30696),
[RFC #67934](https://github.com/vllm-project/vllm/issues/67934)

## Motivation and current state

- EPLB owns placement and rebalancing, so its balancedness logging is tied to
  EPLB being enabled and to its rearrangement cadence.
- PR #58220 proposes logical routing counts. This RFC collects physical counts
  after mapping or replication and reports balancedness across destinations.
- `ExpertLoadStats` owns the shared physical-load counter and history whenever
  EPLB policy or stats reporting needs counts. EPLB borrows its policy view;
  reporting has its own cadence. If reporting is off but EPLB is on, the owner
  runs in counter-only mode.
- Static maps, EPLB, and A2A backends can determine placement. After full
  integration, DeepEP v2.5 and MoonEP will also need backend-specific map and
  balancedness handling.

## Proposal

### Collection and placement

`ExpertLoadStats` owns one physical-load counter and retained history per model
state, including the write position and clearing lifecycle. Create this
counter/history owner whenever either stats reporting or EPLB policy needs
counts. If reporting is off but EPLB is on, it runs counter-only for EPLB; if
both are off, allocate no load-count state. EPLB receives non-owning views of
the counter and history and applies its own policy eligibility. It must not
allocate or update a second load counter. This is one assignment history with
independent reader windows, not duplicate per-assignment counters. Count each
valid assignment once after mapping and before dispatch, applying graph and
source-DP masks, counting each sequence-parallel shard once, and deduplicating
TP observer copies. Neither reader clears history the other needs. Stats does
not expose samples to EPLB's policy reader when its eligibility is off.

For an explicit stats config, advance the shared post-warmup scheduler clock
on every step, including idle ranks with zero load. At each `log_interval`,
record the latest step for console balancedness. When tracing is enabled, also
record per-slot counts in the preceding `window_size` steps. Update the shared
router pass when console logging, tracing, or EPLB's policy window needs the
step; fold it into each consumer's state independently and clear it after all
consumers have used it. Compute balancedness and reduce counts only at report
time. Summary-only mode needs only latest-step destination-rank totals; JSONL
also retains per-slot counts with their map generation for the trace window.

Use per-backend count-update and map-commit hooks. Fuse the pass update into
mapping where possible; otherwise use a standalone counter kernel. In eager
execution, skip standalone launches when neither consumer needs the pass.
Under CUDA graphs, gate captured counter updates on device and update the
gate only when the combined recording state changes. The MegaMoE
`eplb_map_and_record` path is the fusion precedent; reuse only the
counter update, not the full mapping kernel. At map commits, tag assignments
with the active map generation and retain map metadata with queued trace
detail. Never move old counts with logical experts. Map commits launch no
stats collective.

Require expert parallelism and a valid EPLB-compatible placement provider for
each registered model role. A one-rank EP group is valid, including after
external Elastic EP scales down to a singleton. Warmup and profile calls do not
advance the group clock. Legacy cadence is described below.

### Configuration and compatibility

Extend #58220's `expert_load_stats_config` with `window_size=100`. Defaults are
`enabled=false`, `log_interval=1000`, `window_size=100`, and
`trace_output_dir=None`. For an explicit config, both intervals count
post-warmup scheduler steps: `log_interval` sets report cadence;
`window_size` sets the JSONL trace lookback, independently of EPLB's policy
window. An explicit config takes precedence over the legacy balancedness
settings, even when `enabled=false`. An Elastic EP resize may close a shorter
trace window.

`enabled` controls the stats reader and balancedness reporting; when false, a
set trace directory does not enable them. If EPLB is enabled, the shared owner
still keeps the counter/history needed by EPLB in counter-only mode. With stats
enabled, a set `trace_output_dir` additionally enables JSONL. Write per-role
files named with DP, TP, PP, and reporting-leader EP ranks plus a UUID. Each
count row identifies its destination EP rank, physical slot, map generation,
and sample window. Write the matching
`physical_to_logical_map` record first, indexed by physical slot with `null`
for unmapped slots; never export counts without their map. If a batch is
dropped, drop dependent rows and retain maps needed by rows that remain.
Without `trace_output_dir`, log balancedness only. The directory replaces
PR #58220's separate `trace` flag and generic `output_dir`.

When the config is omitted, `eplb_config.log_balancedness=true` enables stats
and supplies `log_balancedness_interval`, but only while EPLB is enabled. It
uses the EPLB step clock and rearrangement reset. This compatibility selector
and explicit reporting use the same per-layer destination-rank formula and
console line; its legacy setting controls only report cadence. Keep report
eligibility separate from EPLB policy eligibility so compatibility logging
cannot add or evict policy samples. Sample target and eligible MoE draft
forwards as separate roles within one scheduler execution. When the new config
is present, its `enabled` value controls stats and the legacy balancedness
fields are ignored.

### Reporting and records

With an enabled config, both selectors compute each layer's balancedness using
the existing EPLB formula and log the latest step's min/mean/max across layers
as `balancedness_last_step.{min,mean,max}`. Do not log window-averaged
balancedness. Summary-only mode keeps no JSONL writer or trace payload. When
tracing is enabled, export per-slot counts over the `window_size` trace window.
Compute balancedness at report time from latest-step destination-rank totals,
not on every forward.

Read shared history without clearing entries EPLB still needs. At each report,
use one EP-group collective for latest-step destination-rank totals and, when
tracing, per-slot counts for the trace window by map generation. A singleton EP
group aggregates locally. Map commits do not reset the trace window. The leader
computes and logs latest-step min/mean/max and writes JSONL from that payload.
Keep target and eligible draft counts separate. Each record identifies its
model role, DP/EP group, PP stage, layer, destination EP rank, physical slot,
backend, placement owner, map generation, and sample-window bounds. Repeated
trace counts across overlapping windows are intentional.

In trace mode, bound queued old-map snapshots to two generations per layer;
on overflow, drop the oldest detail and record the loss by window and
generation. Summary-only mode queues no map snapshots or file writes. If writer
buffers are full, retain or coalesce JSONL summaries and drop trace rows when
needed; console summaries use separate bounded staging and do not wait for file
I/O. Neither file backpressure nor writes delay inference or change report
cadence.

Treat Elastic EP resize as a trace-window boundary: close the available old
trace window with its old group and map, then register reporting against the
new group. Preserve overlapping EPLB policy rows and their cursor; clear
trace-only rows and start the new trace lookback from zero. Do not carry
rank-indexed counts across EP sizes. The new report clock starts with the new
tracker, and a singleton EP group reports locally without a multi-rank
collective. Legacy fallback follows EPLB's reset cadence.

At a healthy Sentinel retry, discard partial trace/report state but keep a
monotonic report iteration for the existing output file. After scale-down,
keep reporting suppressed while the old EP group is invalid; do not issue
summary or trace collectives on that group. Fault tolerance currently excludes
PCP and MoE draft models at the Sentinel configuration boundary.
Final distributed reporting is limited to EP groups coordinated by one
executor; unreported counters in cross-DP groups may be lost.
Prometheus export is out of scope pending a transport and cardinality design
with RFCs #30696 and #67934.

### Costs and limits

- Reuse EPLB's per-assignment update when available. Summary mode retains only
  latest-step rank totals; trace mode also retains bounded per-slot generations
  across `window_size`. Trace history and report payload grow with the window,
  layers, and EP size.
  Without a fused hook, collection may add one kernel launch per MoE layer.
  Measure overhead on small-decode workloads.
- At each stats report, multi-rank EP groups participate in one collective;
  singleton EP groups aggregate locally. Trace snapshots and asynchronous
  writer buffers are bounded; overload can drop trace rows, and abrupt
  shutdown can lose buffered records.
- Wider counters reduce overflow risk but may cost more. Counts represent
  relative physical balancedness, not exact unique-token totals. Some
  `allgather_reducescatter` paths expose router logits for rows owned by other
  DP ranks. Count each row at its source DP rank to avoid duplicates; uneven
  DP token counts and different expert destinations can otherwise skew the
  ratio. Document and test this ownership rule. Initial records combine prefill
  and decode; they do not represent FLOPs, kernel time, bytes, or utilization.

With stats reporting disabled and EPLB off, allocate no counter/history state
and launch no stats kernel or collective. With EPLB on, retain only the shared
state EPLB needs; add no stats reader, writer, or collective. Benchmark
disabled, summary, and trace modes.

### Provider feedback

Reviewers support decoupling, with production overhead and extensible fused
providers as key requirements. The proposal includes backend provider hooks
and makes end-to-end performance results part of merge validation.

## Initial scope and validation

Support the MoE placements and configurations accepted by EPLB when their
provider exposes the routed physical counts, destination ownership, and map
views needed for reporting. Reuse active EPLB views, including the ROCm AITER
MegaMoE provider, rather than installing a second counting hook. For static
placement, providers must expose the resolved physical map and source
ownership. Validate eager, piecewise, and full graph modes on the supported
providers. Explicit `enabled=true` with an unsupported provider fails at
startup; unsupported legacy fallback warns once and skips stats. Skip
ineligible draft roles. Add backends only after their EPLB integration exposes
the required views.

Validate single-count ownership, shared-history retention, trace-window expiry,
cadence and overlap, latest-step per-layer min/mean/max, and that window counts
appear only in traces, not balancedness logs. Validate EPLB on/off, remaps,
DP/TP deduplication,
idle/dummy ranks, PP, zero load, legacy precedence
(including explicit `enabled=false`), maps, backpressure, shutdown, and
unchanged placement. Include an uneven-DP
`allgather_reducescatter` case with different destinations per rank and check
against source-owned rows. Compare fused and standalone counting. Report
same-commit collector-off/on decode latency and large-batch prefill throughput
with EPLB on and off, including hardware and workload details. Compare the
disabled path's graph and kernel launches to baseline.

## Feedback period

At least one week after posting, following the repository's RFC process.

## CC list

EPLB, MoE routing, and metrics owners.
