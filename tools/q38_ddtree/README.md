# Build the optional single-request SM120 DDTree kernels

From the vLLM repository root, use the matching CUDA toolkit with support for `sm_120a` and Python with Torch and Triton 3.8.0. The build can run on an x86-64 CPU host with CUDA 13. The default Triton proposer works without these artifacts.

```bash
python tools/q38_ddtree/build.py . /tmp/q38-ddtree-build --nvcc /path/to/cuda/bin/nvcc
cp -a /tmp/q38-ddtree-build/package/vllm/. vllm/
```

Start with an empty output directory. The builder compiles four CUDA libraries and three Triton kernels, checks the CUDA entry points with null inputs, and verifies that the generated kernels satisfy the worker’s launch requirements. Install the generated `native_ddtree_build.json` with the binaries. The worker checks each image against that manifest before loading it and falls back to the ordinary Triton proposer if verification fails.

To compare executable CUDA sections against an earlier local build, add `--reference /path/to/earlier-build/package`. The build receipt in the output directory records toolchain versions and the hashes of local inputs and outputs.

For a compatible SM120 single-request deployment, choose the tree, fanout and mode in the same process as the vLLM worker.

| Target rows | Tree setting | KC | Optional environment variable |
| --- | --- | --- | --- |
| 8 | `dynamic:7:7:2` | 6 | `Q38_HYBRID_DDTREE=1` |
| 8 | `dynamic:7:7:2` | 6 | `Q38_FUSED_DDTREE=1` for strict single-CTA build and select |
| 16 | `dynamic:15:7:4` | 4 | `Q38_V16_DEVICE_DDTREE=1` |
| 16 | `dynamic:15:7:4` | 4 | `Q38_NATIVE_DDTREE=1` for the host-check variant |
| 32 | `dynamic:31:7:6` | 4 | `Q38_NATIVE_DDTREE=1` |
| 64 | `dynamic:63:7:10` | 4 | `Q38_NATIVE_DDTREE=1` |

Set `Q38_DDTREE_KC` to the specified KC. The protected V8 and V16 paths launch the native score check followed by conditional repair on the same CUDA stream. The plain V16, V32 and V64 paths read the score range on the host. Unsupported batch sizes or shapes use the ordinary build and select operations.

The seventh asset, `q38_async_v8.cubin`, fuses the V8, KC6 reference builder and selector into one 128-thread CTA.
