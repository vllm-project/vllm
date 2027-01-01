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
| `sample_token_indices` | `[samples]` | Original router-local row index used by EPLB replica hashing |
| `sample_topk_ids` | `[samples, top-k]` | Logical top-k set; `-1` is padding |
| `payload_bytes` | scalar | Bytes sent per token payload |

Use traces from trusted producers. The loader disables pickle, checks the
archive size and the sum of declared ZIP member sizes against a configurable
limit (1 GiB by default), and validates array contents after loading. The file
size limit does not bound peak memory or replay time.

The trace contains routing metadata only. Producers must not place prompts,
token text, request identifiers, or model outputs in it.

## Usage

```bash
python -m vllm.benchmarks.eplb_replay trace.npz \
  --compare --replica-selection node
```

`--compare` uses the captured placement and all-replica hash as the control.
It reports both sets of metrics and whether the candidate's expected imbalance
is within 2% of the control. Use `--max-imbalance-regression` to set a different
relative tolerance. The Python `compare()` API also accepts an alternate
`physical_to_logical` array with the same layer and slot dimensions.

### Reproduce a case where pair savings leave node fanout unchanged

```python
import numpy as np

from vllm.benchmarks.eplb_replay import SourceExpertTrace

SourceExpertTrace(
    expert_counts=np.array([[[1, 0, 1], [0, 0, 0], [1, 1, 0], [0, 0, 0]]]),
    rank_to_node=np.array([0, 0, 1, 1]),
    physical_to_logical=np.array([[0, 1, 0, 2]]),
    sample_layer_ids=np.array([0, 0]),
    sample_source_ranks=np.array([0, 2]),
    sample_token_indices=np.array([1, 0]),
    sample_topk_ids=np.array([[0, 2], [0, 1]]),
    payload_bytes=4,
).save("trace.npz")
```

Run the command above. Expected rank imbalance is 1.0 in both configurations,
so the candidate passes the balance check. Expected cross-node pairs fall from
3 to 2. Each sampled token still needs its other expert on the remote node,
so sampled remote-node fanout remains 1.0.

## Interpretation

`cross_node_pairs` treats each token-expert pair independently. That is a useful
linear cost model for low-latency dispatch, but it can overcount DeepEP
high-throughput traffic: several experts selected by one token may share a
destination node and require one send. The sampled fanout metrics retain top-k
co-occurrence and count unique remote ranks and nodes for this reason.

Rank load and pair counts assume a uniform split among eligible replicas.
Sampled fanout applies the deterministic router hash to the supplied top-k
rows. Its mean describes those rows, so population estimates depend on how
they were sampled. The Python `migration_cost()` API counts one receive per
newly acquired logical expert on each destination rank. Its byte total covers
expert-weight payload across ranks without estimating inter-node traffic.

The initial tool consumes externally produced or synthetic traces. Runtime
collection will be coordinated with the existing expert-distribution and
logical-window work rather than adding another serving-path exporter.
