# NVIDIA Triton

The [Triton Inference Server](https://github.com/triton-inference-server) hosts a tutorial demonstrating how to quickly deploy a simple [facebook/opt-125m](https://huggingface.co/facebook/opt-125m) model using vLLM. Please see [Deploying a vLLM model in Triton](https://github.com/triton-inference-server/tutorials/blob/main/Quick_Deploy/vLLM/README.md#deploying-a-vllm-model-in-triton) for more details.

## When to Use Triton Instead of `vllm serve`

Triton runs vLLM as one backend inside a general-purpose inference
server; it does not replace the vLLM engine. Prefer plain
`vllm serve` when you are serving a single LLM and want vLLM's
OpenAI-compatible HTTP API with the fewest moving parts: one process,
engine flags on the command line, and no model-repository layout to
maintain.

Prefer Triton when you need something the standalone server does not
provide, for example:

- Serving an LLM alongside other models or frameworks (for example
  an embedding or classification model) from one server and one
  model repository.
- Triton's HTTP/gRPC inference protocol (ports 8000/8001 by default)
  and Prometheus metrics endpoint (port 8002), for example because
  your platform or clients already standardize on them.
- Triton's model-repository conventions: named models with numbered
  version directories, loaded from a repository path you control.

The trade-off is an extra layer to configure and version: the Triton
release, the vLLM version bundled in its container, and your model
repository all have to agree. Check the vLLM version in the Triton
container you pick rather than assuming it matches the latest vLLM
release.

## Model Repository Layout

The tutorial's repository contains one model, `vllm_model`, with two
files:

```text
model_repository/
└── vllm_model/
    ├── 1/
    │   └── model.json
    └── config.pbtxt
```

- `config.pbtxt` tells Triton which backend runs the model. For the
  vLLM backend, the sample configuration is intentionally minimal:
  `backend: "vllm"` plus an `instance_group` with `count: 1` and
  `kind: KIND_MODEL`. `KIND_MODEL` defers device placement to the
  vLLM engine instead of Triton assigning the model to a specific
  GPU, which is also what multi-GPU (tensor-parallel) setups require.
- `1/model.json` holds the vLLM engine arguments as key-value pairs,
  for example `{"model": "facebook/opt-125m",
  "gpu_memory_utilization": 0.5}` in the tutorial. Settings you would
  pass to `vllm serve` as flags, such as `tensor_parallel_size` for
  multi-GPU serving or `max_model_len`, belong here instead. To pin a
  model to a specific subset of GPUs when co-locating models, the
  backend also accepts a `GPU_DEVICE_IDS` parameter in
  `config.pbtxt`; the number of GPU IDs must match the total
  parallelism world size.

Launch uses Triton's dedicated vLLM container
(`nvcr.io/nvidia/tritonserver:<xx.yy>-vllm-python-py3`, available
since the 23.10 release), pointing `--model-repository` at your
repository (the tutorial's command uses `--model-store`). Pin
`<xx.yy>` to a release you have tested; the tutorial files are
versioned per Triton release (`r<xx.yy>` branches), so download the
sample `config.pbtxt`/`model.json` matching your container rather
than mixing versions.

## Batching: Triton Dynamic Batching vs vLLM Continuous Batching

Do not add a Triton `dynamic_batching` block to a vLLM model's
`config.pbtxt` expecting it to improve LLM throughput. Triton's
dynamic batcher combines individual inference requests into a batch
before dispatch, which suits stateless models with a batch dimension.
The vLLM backend works differently: requests are placed on vLLM's
async engine as soon as they arrive, and inflight (continuous)
batching and paged attention are handled by the vLLM engine itself.
Sequences join and leave the running batch at decode-step
granularity, and the KV cache is managed by vLLM in blocks, so there
is no fixed Triton-level batch for the dynamic batcher to form. The
sample `config.pbtxt` accordingly sets neither `max_batch_size` nor
`dynamic_batching`.

The practical consequence is that concurrency and memory tuning
happen through vLLM engine arguments in `model.json`, not Triton
scheduler settings. In particular, `gpu_memory_utilization` controls
how much GPU memory vLLM budgets for weights, activations, and KV
cache: the backend documentation notes vLLM can greedily consume up
to 90% of GPU memory by default, which is why the tutorial lowers it
to 0.5. Lower it further (or raise it) when co-locating other models
on the same GPU, and remember that a larger KV cache is what lets
more sequences run concurrently — shrinking the memory budget to fit
a neighbor directly reduces concurrent-sequence capacity.

## Verifying the Deployment

After starting Triton, confirm readiness before sending traffic:

```bash
curl -v localhost:8000/v2/health/ready
```

Then send a request to the generate endpoint, using your model
directory name (`vllm_model` in the tutorial):

```bash
curl -X POST localhost:8000/v2/models/vllm_model/generate \
  -d '{"text_input": "What is Triton Inference Server?", "parameters": {"stream": false, "temperature": 0}}'
```

A successful response echoes `model_name` and `model_version` with a
`text_output` field; if the model name or version does not match
your repository layout, the request is not reaching the model you
think it is. Finally, check `curl localhost:8002/metrics`: Triton
reports its own metrics there, and vLLM-prefixed (`vllm:`) metrics
such as time to first token are available on Triton 24.08+ when
custom metrics reporting is enabled in `config.pbtxt`
(`REPORT_CUSTOM_METRICS`) and log stats are not disabled in
`model.json`. If `vllm:` series are missing, check those two
settings before assuming the engine is not serving.
