# Build the optional single-request SM120 DDTree kernels

From the vLLM repository root, use the matching CUDA toolkit with support for `sm_120a` and Python with Torch and Triton 3.8.0. The published build used CUDA 13 and an x86-64 CPU build host. The default Triton proposer works without these artifacts.

```bash
python tools/q38_ddtree/build.py . /tmp/q38-ddtree-build --nvcc /path/to/cuda/bin/nvcc
cp -a /tmp/q38-ddtree-build/package/vllm/. vllm/
```

The destination for the first command must be empty. The builder checks the FINAL tree arithmetic, four CUDA entry points, and every compiled device text section against the qualified SM120 images. The two conditional Triton repair kernels require 128 threads each, and 64 or 128 bytes of shared memory for V8 or V16, respectively. The adjacent generated manifest lets the proposer validate complete locally built ELF files. For builds against a sealed artifact package, pass `--reference /path/to/overlay` to compare both code and full file hashes. The complete build receipt stays in the output directory. A CUDA or Triton toolchain producing different instructions requires independent numerical and service requalification.

For a compatible SM120 single-request deployment, choose the tree, fanout and mode in the same process as the vLLM worker.

| Target rows | Tree setting | KC | Optional environment variable |
| --- | --- | --- | --- |
| 8 | `dynamic:7:7:2` | 6 | `Q38_HYBRID_DDTREE=1` |
| 8 | `dynamic:7:7:2` | 6 | `Q38_FUSED_DDTREE=1` for strict single-CTA build and select |
| 16 | `dynamic:15:7:4` | 4 | `Q38_V16_DEVICE_DDTREE=1` |
| 16 | `dynamic:15:7:4` | 4 | `Q38_NATIVE_DDTREE=1` for the host-check variant |
| 32 | `dynamic:31:7:6` | 4 | `Q38_NATIVE_DDTREE=1` |
| 64 | `dynamic:63:7:10` | 4 | `Q38_NATIVE_DDTREE=1` |

Set `Q38_DDTREE_KC` to the specified KC. The protected V8 and V16 paths launch the native score check followed by conditional repair on the same CUDA stream. The plain V16, V32 and V64 paths read the score range on the host. Unsupported batch sizes or shapes use the ordinary build and select operations. The legacy unguarded V8 entry is outside the qualified package. The historical request benchmarks retained the default two-kernel proposer at all widths.

The seventh asset, `q38_async_v8.cubin`, fuses the V8, KC6 reference builder and selector into one 128-thread CTA. The build checks its SM120 executable section against the qualified two-operation implementation’s single-CTA variant.
