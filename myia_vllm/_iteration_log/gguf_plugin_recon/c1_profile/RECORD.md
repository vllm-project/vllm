# Why llama.cpp wins single-stream on small GGUF models: a torch-profile of one c1 request

2026-12-06, GPU 2 window 17:24:49→17:38:41Z (granted by CoursIA-2; their `tts-qwen` stayed resident,
8 763 MiB before and after). Follows §7.5 of [`../NOTES.md`](../NOTES.md), which measured vLLM + plugin
at 0.39x llama.cpp on `decode_c1` for Qwen2.5-1.5B.

## Setup

- Image `vllm-openai-v0340-fsadmit:v1` (vLLM v0.34.0) with the plugin stage `integ`, commit
  `756ea034951a8bf37b1c0d19bbdcc802160d8bbb`, registered by `serve_vllm.sh` without a rebuild.
- Qwen2.5-1.5B-Instruct Q4_K_M GGUF, `--gpu-memory-utilization 0.30 --max-model-len 4096
  --max-num-seqs 16`, async scheduling on (the v0.34 auto default; no disable warning at boot),
  `cudagraph_mode=FULL_AND_PIECEWISE`, `enforce_eager=False`.
- Two routes: `default` (no `VLLM_GGUF_CUDA_KERNEL`, i.e. the llama.cpp kernels) and `legacy`.
- `prof_c1_client.py` sends 3 warm-up requests, then profiles exactly one greedy 128-token completion
  (`ignore_eos`), then sends one more request without the profiler.
- Reproduce: `bash prof_c1.sh integ <default|legacy> <label>`, then
  `python -I prof_c1_analyze.py <dir> 128` and `python -I prof_c1_host.py <dir>`. The raw traces
  (105-144 MB) are not committed. The summaries are `analysis_*.txt` and `host_*.txt`.

## Measured

| | default | legacy |
|---|---|---|
| profiled request | 1.278 s, 100.1 tok/s | 1.168 s, 109.6 tok/s |
| next request, no profiler | 1.056 s, 121.3 tok/s | 1.070 s, 119.6 tok/s |
| GPU busy over the request | **30.3 %** | **30.0 %** |
| per token: wall span / kernel time | 9.89 / 2.99 ms | 9.03 / 2.71 ms |
| GGUF matvec kernels per token | 1.60 ms | 1.57 ms |
| kernel launches per token | 1 008 | 724 |
| median gap between graph launches | 8.58 ms | 7.63 ms |
| host time per `cudaGraphLaunch` | 1.27 ms | 0.96 ms |
| `cudaEventSynchronize`, 128 steps | < 1.9 ms in total | 1.0 ms in total |

## Reading

- **The step is host-bound.** The GPU works about 3 ms per token and sits idle for the other 6-7 ms.
  The host almost never waits on the GPU: under 2 ms of `cudaEventSynchronize` over 128 steps. So the
  card had finished each step before the host asked for its result. This also rules out GPU-side
  contention as the cause of the gaps: time-slicing with another context would show up as long
  synchronizations, and they are near zero.
- **The GGUF kernels are not the gap.** llama.cpp on the same model and card (§7.5) serves
  `decode_c1` at 319.6 tok/s, i.e. 3.13 ms per token through its whole server path, and `tg128` at
  2.20 ms. vLLM's GPU work alone is 2.7-3.0 ms per token, and its quantized matvecs take about 1.6 ms
  on either route. What vLLM adds is roughly 5-6 ms of host work per decode step: the engine loop,
  input preparation, graph replay and output processing.
- **Default and legacy tie at c1 here** (121.3 vs 119.6 tok/s without the profiler). The 1.8x lead
  of legacy in §7.5 (226.4 vs 123.2) is **not reproduced**. Because the step is host-bound, a c1 figure
  depends on how loaded the host CPU is, and this host also runs the production engine and about 50
  containers. That is a likely explanation, not a measured one; §7.5's "one run per cell" warning
  applies doubly to c1.
- **The default route pays for format conversions.** It wraps each llama.cpp matvec in a bf16→f32
  and f32→bf16 cast (`gguf_cast`, 36.6 ms over the request, i.e. 0.29 ms and 282 launches per token,
  nearly all of the 284-launch difference). Its larger graph also costs more to replay: 1.27 ms
  against 0.96 ms per launch.
  The legacy route already quantizes the activations straight from bf16 (`quantize_q8_1<BFloat16>`)
  and writes bf16 output. Doing the same on the default route would save about 0.3 ms of GPU time and
  0.3 ms of host time per token. That is roughly 5 % at c1 on this model: worth doing in the plugin,
  but it does not close a 2.6x gap.
- **Consequence:** the single-stream deficit against llama.cpp is mostly a small-model effect of
  vLLM's per-step host cost. It should shrink as GPU work per token grows (larger or denser models).
  This is SUPPOSED and not measured on vLLM for Qwen4-35B-A3B, whose runtime is not validated yet
  (`../NOTES.md` §8.6).

## Caveats

- One profiled request per route. The profiler inflates the host side by about 10-20 % (100-110 tok/s
  profiled against about 120 without).
- GPU 2 utilization read 0 % at 17:39Z, right after the window; it was not sampled during it.
- The rank-0 worker trace covers the model runner. The API-server trace holds only 7 events, so the
  split of the remaining host time between scheduler, IPC and detokenization is not measured.
