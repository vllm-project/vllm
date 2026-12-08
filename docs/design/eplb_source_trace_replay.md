# Source-conditioned EPLB trace replay

`vllm.benchmarks.eplb_replay` evaluates expert placements offline without
installing them in a serving engine. It is the first implementation slice of
[RFC #72591](https://github.com/vllm-project/vllm/issues/72591).

The evaluator preserves information that current EPLB planning intentionally
reduces away: which dispatcher rank generated demand for each logical expert.
It reports expected rank load, the existing per-layer rank-imbalance objective,
cross-rank and cross-node token-expert pairs, and sampled destination fanout.
Candidate placements and `all`, `rank`, or `node` replica selection can be
compared against the placement captured in the trace.

## Trace schema

The version-1 trace is an NPZ archive with exactly these data-only arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `schema_version` | scalar | Schema version, currently 1 |
| `expert_counts` | `[layers, sources, experts]` | Exact logical-expert marginals |
| `rank_to_node` | `[sources]` | Node identifier for every EP rank |
| `physical_to_logical` | `[layers, physical experts]` | Captured placement |
| `sample_layer_ids` | `[samples]` | Layer for every sampled token |
| `sample_source_ranks` | `[samples]` | Dispatcher rank for every sample |
| `sample_token_indices` | `[samples]` | Index used by EPLB replica hashing |
| `sample_topk_ids` | `[samples, top-k]` | Logical top-k set; `-1` is padding |
| `payload_bytes` | scalar | Bytes sent per token payload |

Object arrays are rejected and NumPy pickle loading is disabled. Before any
array is materialized, the loader checks both the archive and its declared
uncompressed size against a configurable limit (1 GiB by default). Shapes,
dtypes, indices, placements, and cross-array relationships are then validated.

The trace contains routing metadata only. Producers must not place prompts,
token text, request identifiers, or model outputs in it.

## Usage

```bash
.venv/bin/python -m vllm.benchmarks.eplb_replay trace.npz \
  --replica-selection node
```

The Python API accepts an alternate `physical_to_logical` array in `replay()`
so an optimizer can score counterfactual placements without rewriting a trace.

## Interpretation

`cross_node_pairs` treats each token-expert pair independently. That is a useful
linear cost model for low-latency dispatch, but it can overcount DeepEP
high-throughput traffic: several experts selected by one token may share a
destination node and require one send. The sampled fanout metrics retain top-k
co-occurrence and count unique remote ranks and nodes for this reason.

The evaluator reports these metrics separately. It does not combine them using
hardware-independent bandwidth constants, and lower traffic is not evidence of
a better placement unless compute imbalance remains comparable.

The initial tool consumes externally produced or synthetic traces. Runtime
collection will be coordinated with the existing expert-distribution and
logical-window work rather than adding another serving-path exporter.
