# Dynamic-Chunking Models

vLLM V1 supports dual-clock dynamic-chunking language models where a lightweight
byte-rate local tower (encoder, boundary router, and decoder) executes every
byte while a heavier chunk-rate global Transformer backbone is invoked only when
data-dependent chunk boundaries occur.

## Architecture Overview

- **Chunk-Clock KV Management** (`vllm/v1/core/chunk_clock_kv_manager.py`):
  `ChunkClockKVManager` and `ChunkClockSlidingWindowManager` size physical KV
  block allocations by committed global chunk count plus bounded in-flight
  headroom, trimming excess prefill reservations once each prefill slice
  settles.
- **Dual-Clock V1 Scheduler** (`vllm/v1/core/sched/dynamic_chunk_scheduler.py`):
  `DynamicChunkScheduler` and `DynamicChunkAsyncScheduler` reconcile variable
  byte counts emitted per decode macro-step (`0..16` bytes per step) and
  synchronize trimmed block tables with GPU workers.
- **Zero-Sync Conditional & Periodic Execution**
  (`vllm/v1/worker/gpu/dynamic_chunk/`):
  `DualClockExecutor` profiles local and global stage latency curves at startup
  and captures inner CUDA graphs per batch bucket. Under CUDA 13+,
  `ConditionalMacroGraph` executes local byte ticks inside a device-controlled
  `WHILE` node and dispatches the tightest global Transformer bucket via
  mutually exclusive `IF` nodes without host synchronization.

## Configuration

Runtime parameters can be configured through `additional_config["dynamic_chunk"]`:

```python
from vllm import LLM

llm = LLM(
    model="<dynamic-chunk-model-path>",
    additional_config={
        "dynamic_chunk": {
            "policy": "auto",  # "auto", "conditional", or "periodic"
            "max_staleness": 12,
            "max_stretch": 1.35,
            "chunk_clock_kv": True,
        }
    },
)
```

| Option | Default | Description |
| --- | --- | --- |
| `policy` | `"auto"` | `"auto"` selects between GPU-autonomous `"conditional"` (`WHILE`+`IF`) and static monolithic `"periodic"` macro-graphs using empirical stage latency curves and live batch statistics. |
| `macro_horizon` | `0` | Fixed local ticks per macro-step (`0` = automatic). |
| `event_cap` | `0` | Maximum global rows dispatched per fire (`0` = automatic). |
| `threshold_k` | `0` | Boundary backlog threshold for conditional firing (`0` = automatic). |
| `max_staleness` | `12` | Maximum ticks a stalled request waits before forcing a global step. |
| `max_stretch` | `1.35` | Step-stretch budget for schedule optimization. |
| `chunk_clock_kv` | `True` | Allocate global KV cache blocks per committed chunk instead of per byte. |
| `use_age_priority` | `True` | Compact due slots oldest-wait-age first when capping global batch width. |
