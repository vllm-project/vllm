# CuTe-DSL MoE tactic tables

`cute_dsl_moe` reads these while `--kernel-config.enable_flashinfer_autotune`
is off (ML5's default). Like `fused_moe/configs/*.json`, the file name holds the
per-rank problem shape (`E` experts, `top_k`, hidden size `H`, intermediate
size `N`), the GPU (`get_device_name_as_file_name()`), and the quantization;
the body maps a token bucket to the FlashInfer `cute_dsl_fused_moe` tactic. A
call takes the smallest bucket holding its token count, or the largest. A shape
without a table falls back (see `cute_dsl_moe`).

Where ranks tuned different picks, the table holds rank 0's.

| Table | Model / Shape | Quantization | GPU |
| --- | --- | --- | --- |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_B200,dtype=mxfp8.json` | ML5 Nano TP1 | MXFP8 | B200 |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_B200,dtype=w4a8.json` | ML5 Nano TP1 | W4A8 (MXFP4/MXFP8) | B200 |
| `E=512,top_k=10,H=768,N=2048,device_name=NVIDIA_B200,dtype=mxfp8.json` | ML5 Nano TP2 | MXFP8 | B200 |
| `E=512,top_k=10,H=1536,N=896,device_name=NVIDIA_B200,dtype=mxfp8.json` | ML5 Flash TP8 | MXFP8 | B200 |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_GB300,dtype=mxfp8.json` | ML5 Nano TP1 | MXFP8 | GB300 |
| `E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_GB300,dtype=w4a8.json` | ML5 Nano TP1 | W4A8 (MXFP4/MXFP8) | GB300 |
| `E=512,top_k=10,H=768,N=2048,device_name=NVIDIA_GB300,dtype=mxfp8.json` | ML5 Nano TP2 | MXFP8 | GB300 |
| `E=512,top_k=10,H=768,N=2048,device_name=NVIDIA_GB300,dtype=w4a8.json` | ML5 Nano TP2 | W4A8 (MXFP4/MXFP8) | GB300 |
| `E=512,top_k=10,H=1536,N=1792,device_name=NVIDIA_GB300,dtype=mxfp8.json` | ML5 Flash TP4 | MXFP8 | GB300 |
| `E=512,top_k=10,H=1536,N=1792,device_name=NVIDIA_GB300,dtype=w4a8.json` | ML5 Flash TP4 | W4A8 (MXFP4/MXFP8) | GB300 |

Regenerate a table by running with FlashInfer autotune enabled and copying
rank 0's picks from the per-rank file `cute_dsl_moe` writes under the
FlashInfer autotune cache.
