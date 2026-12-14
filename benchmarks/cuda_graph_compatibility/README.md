# CUDA graph executable compatibility

This diagnostic groups captured CUDA graphs by reversible
`cudaGraphExecUpdate` compatibility. It does not change vLLM dispatch or
replay. See #72829 for motivation and initial evidence.

It requires PyTorch's global CUDA graph capture-end hook and the CUDA Python
graph management bindings.

Run vLLM with the diagnostic directory on `PYTHONPATH` and a per-process output
template:

```bash
export PYTHONPATH="$PWD/benchmarks/cuda_graph_compatibility${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CUDAGRAPH_COMPATIBILITY_OUTPUT=/tmp/vllm-cg-compat-{pid}.jsonl
vllm serve <model> <arguments>
```

The required `{pid}` placeholder prevents API, engine, and forked worker
processes from overwriting one another. Files with no captures belong to
processes that did not initialize a CUDA model runner.

Summarize the per-process event streams after the server exits:

```bash
.venv/bin/python -m benchmarks.cuda_graph_compatibility.summarize \
  /tmp/vllm-cg-compat-*.jsonl --output /tmp/vllm-cg-compat-summary.json
```

Each captured graph is tested against canonical group executables. A graph
joins a group only when both the canonical-to-candidate update and the update
back to a cloned canonical graph succeed. CUDA graph API access is serialized,
and retained canonical groups are capped at 256.

The append-only JSONL output reports capture membership, rejected-update counts
and CUDA error codes. Each capture record is flushed independently, so an
engine process that skips Python cleanup loses only its completion record. The
summarizer tolerates a truncated final record and marks that process incomplete.

The diagnostic does not measure recoverable executable memory or serving
latency. Grouping relies on CUDA's contract that a rejected update leaves the
executable unchanged.
