# CUDA Graph Persistence

CUDA graph persistence saves the CUDA graphs an engine captures at startup and
restores them in later starts of the same configuration, instead of capturing
them again. It is off by default and needs
[Foundry](https://github.com/foundry-org/foundry) (`pip install foundry-core`).

- `--cuda-graph-persistence save` captures the graphs as usual and writes an
  archive, then serves.
- `--cuda-graph-persistence load` restores the graphs from the archive; the
  engine runs no capture forward for them.
- `--cuda-graph-persistence-config <toml>` names Foundry's configuration: the
  archive directory (`workspace_root`) and its address region. Without it,
  Foundry's defaults apply.

```bash
vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 --cuda-graph-persistence save \
    --cuda-graph-persistence-config foundry.toml
# Later starts, with the same flags otherwise:
vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 --cuda-graph-persistence load \
    --cuda-graph-persistence-config foundry.toml
```

With the flag set, vLLM turns off what a restored graph cannot replay and logs
each change: torch.compile (compilation mode `NONE`), the extensible KV cache
and custom all-reduce. FlashInfer is not tuned: SAVE and LOAD serve the tactics
an earlier start without the flag tuned and stored in vLLM's FlashInfer autotune
cache (start once without the flag before SAVE), so all three pick the same
kernels. Foundry preloads its driver hook (`LD_PRELOAD`) into the engine
processes, which vLLM then starts with `spawn` (a forked process would not
load the hook and would start natively).

Persistence covers FULL decode CUDA graphs (`cudagraph_mode` `FULL` or
`FULL_DECODE_ONLY`) and breakable PIECEWISE graphs
(`VLLM_USE_BREAKABLE_CUDAGRAPH`, the default for frontier models on NVIDIA) on
CUDA; other graphs are captured as usual, and on other platforms vLLM turns the
flag off with a warning. In a breakable graph, an NCCL all-reduce runs as an
eager step between graph segments, since a restored graph cannot replay a
captured NCCL kernel. With weights from
[`vllm preload`](preload.md), start the daemon with
`--weight-cache-backend vmm_ipc`, which maps the weights at addresses Foundry
keeps from SAVE to LOAD; with the default `torch_ipc` backend the engine starts
natively. When Foundry is not
installed, refuses the configuration, or finds an archive of another
configuration, software version or GPU, vLLM logs why and starts natively. All
ranks of an engine make the same decision.

An archive holds compiled kernels and is trusted input, like vLLM's compile
cache: load only archives this deployment wrote.
