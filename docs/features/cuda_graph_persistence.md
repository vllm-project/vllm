# CUDA Graph Persistence

CUDA graph persistence is off by default. To enable it, use the same command
on each start. The first start saves the graphs. Later starts with the same
configuration restore them without running capture forwards.

Persistence requires [Foundry](https://github.com/foundry-org/foundry), pinned
by the `foundry` extra (`foundry-core==0.1.1`, unreleased). Until that release, build Foundry from
source with the [vLLM integration](https://github.com/foundry-org/foundry/pull/73).

```bash
# Once foundry-core 0.1.1 is available
uv pip install 'vllm[foundry]'
vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 --enable-cuda-graph-persistence
```

For the Python API, pass `cuda_graph_persistence="auto"` to `LLM`.
Foundry selects the archive under `VLLM_CACHE_ROOT` using the engine
configuration, GPU and software versions. Automatic mode leaves incomplete
or incompatible archives untouched and falls back to native capture.

For manual control, replace `--enable-cuda-graph-persistence` with one of
the following options.

- `--cuda-graph-persistence save` captures the graphs and replaces the archive.
- `--cuda-graph-persistence load` restores an existing archive without writing one.

In any mode, use `--cuda-graph-persistence-config <toml>` to override the
archive directory (`workspace_root`) and address region.

With the flag set, vLLM turns off what a restored graph cannot replay and logs
each change: torch.compile (compilation mode `NONE`), the extensible KV cache
and custom all-reduce. FlashInfer is not tuned: SAVE and LOAD serve the tactics
an earlier start without the flag tuned and stored in vLLM's FlashInfer autotune
cache (start once without the flag before SAVE), so all three pick the same
kernels. Foundry preloads its driver hook (`LD_PRELOAD`) into the engine
processes, which vLLM therefore starts with `spawn`; setting
`VLLM_WORKER_MULTIPROC_METHOD` to `fork` with the flag is an error.

Persistence covers FULL decode CUDA graphs (`cudagraph_mode` `FULL` or
`FULL_DECODE_ONLY`) and breakable PIECEWISE graphs
(`VLLM_USE_BREAKABLE_CUDAGRAPH`, the default for frontier models on NVIDIA) on
CUDA; other graphs are captured as usual, and on other platforms vLLM turns the
flag off with a warning. In a breakable graph, an NCCL all-reduce,
all-gather or reduce-scatter runs as an eager step between graph segments, since
a restored graph cannot replay a captured NCCL kernel. With weights from
[`vllm preload`](fast_start.md), start the daemon with
`--weight-cache-backend vmm_ipc`, which maps the weights at addresses Foundry
keeps from SAVE to LOAD; with the default `torch_ipc` backend the engine starts
natively. When Foundry is not
installed, refuses the configuration, or finds an archive of another
configuration, software version or GPU, vLLM logs why and starts natively. All
ranks of an engine make the same decision.

An archive holds compiled kernels and is trusted input, like vLLM's compile
cache: load only archives this deployment wrote.
