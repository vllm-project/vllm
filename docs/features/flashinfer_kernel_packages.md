# FlashInfer Kernel Packages

FlashInfer 0.7.5+ serves kernels from the
[packages](https://github.com/flashinfer-ai/flashinfer/blob/main/docs/trace_apply.rst#sealed-kernel-packages)
named by `FLASHINFER_KERNEL_PACKAGES`. Off by default. A package is Python code that
runs in every worker: select only packages you trust.

```bash
export FLASHINFER_KERNEL_PACKAGES=<digest>[,<digest>...]
export FLASHINFER_KERNEL_PACKAGE_ROOT=/opt/flashinfer/kernel_packages  # default
vllm serve <model>
```

With FlashInfer 0.7.7+, a package whose Definition is tagged
`fi_api:<module>.<function>` can also serve a vLLM function marked `@kernel_site`:
`vllm.model_executor.layers.mamba.ops.ssd_chunk_scan._chunk_scan_fwd`, and the native
`rms_norm` and `fused_add_rms_norm` in `vllm.ir.ops.layernorm`. A call matches when
every Definition input has a value (one marked `"optional": true` may be `None`),
shapes and dtypes fit, and every other argument is `None`. A buffer the function
fills, such as `out`, is listed under `inputs`. The call then runs the package's
Solution with the Definition inputs as keyword arguments; other calls run the
function itself. A Solution must not write to any other input.
A Definition with `constraints`, or a `const` axis named after an argument, never
matches: vLLM checks neither. Strides are not checked: a Solution must read them itself.
`FLASHINFER_KERNEL_PLUGINS_DISABLE=1` turns packages off.

The worker log names each package and its site at start, warns about a package it
cannot route to the `vllm.` function it names, and reports each site's first hit and
first fallback of each kind, start-up warm-up included.
`flashinfer.trace_apply.stats()` counts them in that process. FlashInfer's own "none
installed" warning counts only packages for its own functions.

Inside a compiled graph the choice is made once, when the norm is lowered. The log
then reports `compiled_hit` or `compiled_fallback_<reason>`, `stats()` does not count
it, and a Definition that pins a size the graph leaves dynamic does not match. The
compile cache is keyed on the routed packages, and a start that loads a cached graph
logs neither line. The norms are compiled this way by default, so their Solution must
be PyTorch code that can be traced. A norm that a fusion pass folds into another op
is served only if that op is a site. Without compilation, vLLM on CUDA prefers its
`vllm_c` norm kernels, which packages do not replace, and a graph compiled with
`ir_enable_torch_wrap` off keeps vLLM's norm.

A package with a setup step keeps state derived from the weights. With FlashInfer
0.7.7+ vLLM refuses it alongside sleep mode, EPLB, weight transfer, CPU offload,
loading weights from a peer engine (model share), `reload_weights` or
`reset_weights`, and engine start fails if a lowered norm matches it.
