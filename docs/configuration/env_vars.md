# Environment Variables

vLLM uses the following environment variables to configure the system:

!!! warning
    Please note that `VLLM_PORT` and `VLLM_HOST_IP` set the port and ip for vLLM's **internal usage**. It is not the port and ip for the API server. If you use `--host $VLLM_HOST_IP` and `--port $VLLM_PORT` to start the API server, it will not work.

    Most vLLM-specific environment variables are prefixed with `VLLM_` (a handful of standard names — for example `CUDA_VISIBLE_DEVICES`, `MAX_JOBS`, `S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`/`S3_ENDPOINT_URL`, `DO_NOT_TRACK`, `NO_COLOR` — are also read directly when set). **Special care should be taken for Kubernetes users**: please do not name the service as `vllm`, otherwise environment variables set by Kubernetes might conflict with vLLM's environment variables, because [Kubernetes sets environment variables for each service with the capitalized service name as the prefix](https://kubernetes.io/docs/concepts/services-networking/service/#environment-variables).

```python
--8<-- "vllm/envs.py:env-vars-definition"
```

`VLLM_ROCM_MLA_FP8_KV=1` selects the 576-byte per-tensor E4M3 Q/KV
contract independently of `VLLM_ROCM_DCP_SHARDQ`. Set it on both arms when
comparing ShardQ ON/OFF. Without either opt-in, the existing DS-MLA format
is retained. Hybrid cache grouping can change the effective block size;
the prefix matching unit must divide the resolved groups' block sizes.

`VLLM_ROCM_DCP_SHARDQ_FP8_Q` defaults to `1` within the opt-in ROCm DCP
ShardQ path and must remain enabled there. On gfx950/DCP8, ShardQ uses
576-byte per-tensor E4M3 KV rows (512 latent + 64 RoPE) and E4M3 Q for
prefill, mixed decode and DCP fallback. Q/K descales multiply the softmax
scale; the shared latent's K descale also multiplies V output before BF16
rounding. The native FlyDSL consumer reads FP8 latent and RoPE operands.
Initialization fails if that consumer cannot be warmed. AKR entries with
656-byte KV or BF16-Q contracts use the compatible standard preparation
path instead. ShardQ OFF can use the same 576-byte numerical contract.
This changes Q/KV quantization and requires model accuracy validation;
dummy-load correctness and performance do not establish model accuracy.
