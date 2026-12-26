# Environment Variables

vLLM uses the following environment variables to configure the system:

!!! warning
    Please note that `VLLM_PORT` and `VLLM_HOST_IP` set the port and ip for vLLM's **internal usage**. It is not the port and ip for the API server. If you use `--host $VLLM_HOST_IP` and `--port $VLLM_PORT` to start the API server, it will not work.

    Most vLLM-specific environment variables are prefixed with `VLLM_` (a handful of standard names — for example `CUDA_VISIBLE_DEVICES`, `MAX_JOBS`, `S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`/`S3_ENDPOINT_URL`, `DO_NOT_TRACK`, `NO_COLOR` — are also read directly when set). **Special care should be taken for Kubernetes users**: please do not name the service as `vllm`, otherwise environment variables set by Kubernetes might conflict with vLLM's environment variables, because [Kubernetes sets environment variables for each service with the capitalized service name as the prefix](https://kubernetes.io/docs/concepts/services-networking/service/#environment-variables).

## GDN speculative decoding

Set `VLLM_GDN_DECODE_KERNEL=cuda_delta` to try endpoint state stores with
prefix caching on a single CUDA GPU using model runner V2. Use 2–15 draft
tokens and FP32 recurrent state. The fused SiLU path requires two value heads
per key head. Complete windows in a single block keep compact updates in a
reserved draft slot until sampling. Crossings, short rows and split-V launches
retain full writes. This option keeps the existing cache allocation and does
not enable ReplaySSM. The default remains `cuda`.

## Variable definitions

```python
--8<-- "vllm/envs.py:env-vars-definition"
```
