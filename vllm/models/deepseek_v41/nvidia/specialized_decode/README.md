# DeepSeek-V4.1 specialized decode (NVIDIA)

An opt-in decode path for DeepSeek-V4.1 on NVIDIA GPUs, following RFC #60904.
It is off by default: without the option the model runs vLLM's stock path.

| GPU | With the option | Without it (the default) |
| --- | --- | --- |
| GB300 (SM103) | A decode executor over the stock layers, at TP4 | The stock path |
| H100 (SM90) | The SM90 kernels and layers of `hopper/`, at TP8 | The stock path (FlashMLA and DeepGEMM) |
| A100 (SM80) | The SM80 kernels and layers of `ampere/`, at TP8 | Refused at startup: FlashMLA and DeepGEMM need SM90 or newer, so an A100 has no stock path |

On any other GPU the option is refused at startup.

## Enabling

On one node of eight A100s or H100s:

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --tensor-parallel-size 8 \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}' \
  --monokernel
```

`--monokernel` is the same as
`--additional-config '{"decode_backend": "latency_specialized"}'`.
`decode_backend=auto` (the default) leaves the option off.

## Supported deployments

The option serves the deployments it was validated on and no other. A
deployment that misses a requirement is refused at startup, on every rank, with
a message that names each requirement it misses; nothing falls back silently.
The GPU is told by its compute capability, so an SM90 GPU other than the H100
is held to the H100's requirements.

[AGENTS.md](AGENTS.md) lists the requirements: [Scope](AGENTS.md#scope) for
GB300, [SM80 and SM90](AGENTS.md#sm80-and-sm90) for A100 and H100.
