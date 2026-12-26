# EPLB trajectory replay

Use `replay_trajectory(windows, plan, expert_bytes_per_layer)` from
`vllm.benchmarks.eplb_trajectory` to evaluate an offline placement policy. Pass
consecutive [source-conditioned replay windows](eplb_source_trace_replay.md)
in observation order. The callback receives the window just scored and the
policy's current counterfactual placement. Use a callback that returns that
placement unchanged to obtain a fixed-placement control.

The first window starts at its captured placement. Later windows are scored
using the plan made after the previous observation, regardless of their
captured placements. Results contain per-window replay metrics and incoming
expert-weight bytes. Sum migration bytes to compare placement churn over the
same set of windows.

The evaluator holds topology and slot dimensions fixed and commits a plan
between windows. It does not model asynchronous commit timing or predict
serving latency. Reports for two policies should use the same observation
windows and report imbalance alongside traffic and migration.
