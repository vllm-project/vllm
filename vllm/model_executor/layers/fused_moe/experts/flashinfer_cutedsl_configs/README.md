# CuTe-DSL MoE tactic tables

`flashinfer_cutedsl_tactics.py` reads these while
`--kernel-config.enable_flashinfer_autotune` is off. Like
`fused_moe/configs/*.json`, the file name holds the per-rank problem shape (`E`
experts, `top_k`, hidden size `H`, intermediate size `N`), the GPU
(`tuned_device_name()`), and the quantization; the body maps a token bucket to
the FlashInfer `cute_dsl_fused_moe` tactic. A call takes the smallest bucket
holding its token count, or the largest. A shape without a table runs
FlashInfer's default tactic.

Leave out the tactics that can hang FlashInfer < 0.7.8
([flashinfer#10950](https://github.com/flashinfer-ai/flashinfer/issues/10950)): route
tile 16 with a `[2, 1]` FC1 cluster and FC1 `k_steps` 4, for example
`[16, [[256, 16], [2, 1], false], ..., [4, 4], false]`.

The B300 tables were tuned on GB300, before those tactics were known: such picks have
FC1 `k_steps` 8 here instead of the tuned 4. Where ranks tuned different picks, the
table holds rank 0's.

FlashInfer 0.7.7's FC1 can hang when other kernels compete for SMs if the route tile
is 16, the FC1 cluster is `[2, 1]` and the FC1 `k_steps` is 4 (flashinfer#10950).
The B200 table of Flash has no such tactic.

| Table | Model / Shape | Quantization | GPU |
| --- | --- | --- | --- |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_B200,dtype=w4a8.json` | Mistral 5 Nano TP1 | W4A8 (MXFP4/MXFP8) | B200 |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_B300,dtype=w4a8.json` | Mistral 5 Nano TP1 | W4A8 (MXFP4/MXFP8) | GB300, B300 |
| `E=512,top_k=10,H=768,N=2048,device_name=NVIDIA_B300,dtype=w4a8.json` | Mistral 5 Nano TP2 | W4A8 (MXFP4/MXFP8) | GB300, B300 |
| `E=512,top_k=10,H=1536,N=1792,device_name=NVIDIA_B200,dtype=w4a8.json` | Mistral 5 Flash TP4 | W4A8 (MXFP4/MXFP8) | GB200, B200 |
| `E=512,top_k=10,H=1536,N=1792,device_name=NVIDIA_B300,dtype=w4a8.json` | Mistral 5 Flash TP4 | W4A8 (MXFP4/MXFP8) | GB300, B300 |

Regenerate a table by running with FlashInfer autotune enabled and copying rank
0's picks from the per-rank file `flashinfer_cutedsl_tactics.py` writes under
the FlashInfer autotune cache.
