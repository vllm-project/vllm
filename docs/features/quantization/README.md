# Quantization

Quantization trades off model precision for smaller memory footprint, allowing large models to be run on a wider range of devices.

!!! tip
    To get started with quantization, see [LLM Compressor](llm_compressor/README.md), a library for optimizing models for deployment with vLLM that supports FP8, INT8, INT4, and other quantization formats.

    For the names vLLM accepts for methods and schemes, see [Methods and Schemes](formats.md). For the kernel backends of quantized linear layers, see [Kernel Backends](kernels.md).

The following are the supported quantization formats for vLLM:

- [AutoAWQ](auto_awq.md)
- [BitsAndBytes](bnb.md)
- [GPTQModel](gptqmodel.md)
- [Intel Neural Compressor](inc.md)
- [LLM Compressor](llm_compressor/README.md)
    - [FP8 W8A8](llm_compressor/fp8.md)
    - [INT4 W4A16](llm_compressor/int4.md)
    - [INT8 W4A8](llm_compressor/int8_w4a8.md)
    - [INT8 W8A8](llm_compressor/int8_w8a8.md)
- [NVIDIA Model Optimizer](modelopt.md)
- [Online Quantization](online.md)
- [AMD Quark](quark.md)
- [Quantized KV Cache](quantized_kvcache.md)
- [TorchAO](torchao.md) (deprecated)
- [FP8 ViT Encoder Attention](fp8_vit_attn.md)

## Selecting Linear Backends

To choose the kernel backend of quantized linear layers, for all of them with
`--linear-backend` or per quantization type with `linear_backend_per_quant`,
see [Kernel Backends](kernels.md#selecting-a-backend).

### RDNA4 MXFP4 with FlyDSL

The `flydsl` linear backend supports dense MXFP4 weights on ROCm
gfx1200/gfx1201. It accepts packed E2M1 weights with E8M0 scales per 32 weights
and static per-tensor or dynamic per-token FP8 E4M3 activations. Compatible
Quark and compressed-tensors checkpoints use the shared MXFP4 kernel interface.

vLLM ships the RDNA4 MXFP4 kernels. Install the released `flydsl>=0.4.0`
compiler/runtime to enable them. On RDNA4, automatic selection prefers FlyDSL
for checkpoints with a supported FP8 activation scheme and can use per-token FP8
for checkpoints declaring MXFP4 activations. Weight-only MXFP4 (W4A16) requires
a different backend. Automatic selection can fall back to a compatible backend
such as emulation, while explicitly requesting FlyDSL for W4A16 raises an error.

```bash
vllm serve <model>
```

Explicit activation overrides and backend choices take precedence. For example,
`--kernel-config '{"linear_backend_per_quant":{"mxfp4":"emulation"}}'` selects
emulation, and `--quantization-config '{"linear":{"activation":"mxfp4"}}'`
requests MXFP4 activations. The kernel class is `Rdna4Mxfp4LinearKernel`.

## RDNA4 NVFP4 MoE with FlyDSL

On ROCm gfx1201, select the FlyDSL experts explicitly with
`--moe-backend flydsl`. Install `flydsl>=0.5.5` in the vLLM environment.
For example, on a single Radeon AI PRO R9700, run

```bash
vllm serve nvidia/Qwen3-30B-A3B-NVFP4 --moe-backend flydsl --dtype bfloat16 \
    --max-model-len 4096 --max-num-seqs 16 --max-num-batched-tokens 2048
```

The experts read packed NVFP4 weights and one E4M3 scale per 16 values.
They expand the weights to FP8 in registers and quantize each input and
intermediate row to FP8 dynamically. The model still receives BF16 outputs.
This changes the activation precision from NVFP4 and can change generated
tokens. `VLLM_STRICT_QUANT_SCHEME=1` rejects this change. Leave
`--moe-backend` at `auto` to keep the default selection.

The selector uses the dimensions below and the number of input tokens.
For expert parallelism the expert count refers to the full model.
It processes larger batches in chunks of up to 8192 tokens.

| Hidden size | Intermediate size per rank | Experts | Top-k |
| ---: | ---: | ---: | ---: |
| 2048 | 512 | 256 | 8 |
| 2048 | 768 | 128 | 8 |
| 2304 | 1152 | 128 | 8 |
| 2560 | 640 | 512 | 10 |
| 2816 | 704 | 128 | 8 |

Use BF16 inputs, standard activation layout and gated SiLU, tanh GELU or SiTU.
With `--enable-expert-parallel`,
each pipeline stage divides the experts evenly across two or four ranks
(TP × DP). Each rank keeps the full intermediate width and maps global
router IDs to its local experts. The extra BF16 rounding before reduction
can change the result.

| Layout | Additional server arguments |
| --- | --- |
| TP2 with EP2 | `--tensor-parallel-size 2 --enable-expert-parallel` |
| DP2 with EP2 | `--data-parallel-size 2 --enable-expert-parallel` |
| DP2 with TP2 and EP4 | `--data-parallel-size 2 --tensor-parallel-size 2 --enable-expert-parallel` |

For DP greater than one, use the default `allgather_reducescatter` backend.
vLLM gathers the token batches before expert computation and returns the
reduced outputs to the originating ranks. With TP alone, vLLM sums the
partial outputs across TP ranks. Leave prefill context parallelism at one
and disable sequence parallelism and expert load balancing for EP.

Pipeline parallelism splits layers independently. For example,
`--pipeline-parallel-size 2` uses two devices by itself and four with DP2
and EP2. Without EP, the intermediate size **after** partitioning must
match the table.

Explicit requests fail for other shapes, other EP configurations, expert bias,
LoRA, SwiGLU clamps or custom SwiGLU parameters, and per-token NVFP4 overrides.

## Hadamard Input Transforms (QuIP)

Compressed-tensors NVFP4 checkpoints with a QuIP-style Hadamard input transform (`transform_config` with `type: hadamard` and `head_dim` of 16, 32, 64, or 128) run on the Humming backend by default on compute capability 10.0 and newer. The Hadamard is fused with input quantization, and the activation dtype declared by the checkpoint is used, with no fallback to 16-bit activations.

Other transforms, older GPUs, and an explicit `--linear-backend` other than `auto` or `humming` use the generic transform path, which applies the transform separately before the selected kernel.

!!! note
    The `fp_quant` quantization method and the QuTLASS backend have been removed. Use a compressed-tensors checkpoint instead.

!!! note
    Marlin kernels no longer quantize activations to INT8 or FP8, and the `VLLM_MARLIN_INPUT_DTYPE` environment variable has been removed (setting it is an error). Marlin always runs with 16-bit activations. To run GPTQ, AWQ, or compressed-tensors weight-only checkpoints with 8-bit activations (W4A8), use the `humming` quantization method and set the activation dtype with `VLLM_HUMMING_INPUT_QUANT_CONFIG`, for example:

    ```bash
    VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}' \
      vllm serve <model> --quantization humming
    ```

    Use `{"dtype":"float8e4m3"}` for FP8 activations. Checkpoints that declare 8-bit activations, such as compressed-tensors W4A8, select a kernel that supports them automatically.

## Activation Quantization Fallbacks

A quantized checkpoint (or `--quantization` / `--quantization-config`) requests both a weight and an activation scheme, for example FP8 W8A8 or NVFP4 W4A4. When the kernels that run the requested activation quantization are unavailable for the device or deployment, vLLM by default falls back to a weight-only kernel (Marlin, Humming, the CPU W8A16 kernels) that keeps the quantized weights but runs activations in 16-bit, so W8A8 runs as W8A16 and W4A4 as W4A16. This costs no accuracy, but it is not the scheme the checkpoint was calibrated and benchmarked with, and it is logged once as a warning:

```text
MarlinExperts runs QuantKey(...) activations as unquantized. Set VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback.
```

For packed compressed-tensors and AutoRound MXFP4 MoE checkpoints that declare
MXFP4 activations, `--moe-backend auto` tries native MXFP4 activation kernels,
then native BF16 activation kernels, then MXFP4 emulation. This order applies
when using the checkpoint's activation scheme with strict mode disabled.
Outside strict mode, Humming uses BF16 for checkpoint-default MXFP4
activations on CUDA GPUs older than SM100. Explicitly requesting MXFP4
activations with Humming requires SM100 or newer, and explicitly requesting
MXFP8 activations with Humming is not supported on Hopper.

Set `VLLM_STRICT_QUANT_SCHEME=1` (default `0`) to forbid these fallbacks. Kernel selection then skips kernels that would not run the requested activation quantization and continues down the priority list, so it can still land on a slower kernel that does (for example NVFP4 emulation). If no kernel is left, or an explicitly requested `--moe-backend` / `--linear-backend` cannot run the scheme, startup fails with the reason. Humming input-schema fallbacks are forbidden the same way.

Strict mode only covers dropping or changing a requested activation quantization at kernel selection. It does not cover backends that add activation quantization to a weight-only request, or per-shape and per-batch-size fallbacks inside a selected kernel.

## Supported Hardware

The table below shows the compatibility of various quantization implementations with different hardware platforms in vLLM:

<style>
td:not(:first-child) {
  text-align: center !important;
}
td {
  padding: 0.5rem !important;
  white-space: nowrap;
}

th {
  padding: 0.5rem !important;
  min-width: 0 !important;
}

th:not(:first-child) {
  writing-mode: vertical-lr;
  transform: rotate(180deg)
}
</style>

| Implementation            | Volta | Turing | Ampere | Ada | Hopper | AMD GPU | Intel GPU | x86 CPU | Arm CPU |
| ------------------------- | ----- | ------ | ------ | --- | ------ | ------- | --------- | ------- | ------- |
| AWQ                       | ❌    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ❌      | ✅︎        | ✅︎      | ❌      |
| GPTQ                      | ✅︎    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ❌      | ✅︎        | ✅︎      | ❌      |
| Marlin (GPTQ/AWQ/FP8/FP4) | ❌    | ✅︎*    | ✅︎     | ✅︎  | ✅︎     | ❌      | ❌        | ❌      | ❌      |
| llm-compressor INT8 (W8A8)| ❌    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ❌      | ❌        | ✅︎      | ✅︎      |
| llm-compressor INT8 (W4A8)| ❌    | ❌     | ❌     | ❌  | ❌     | ❌      | ❌        | ❌      | ✅︎      |
| llm-compressor FP8 (W8A8) | ❌    | ❌     | ❌     | ✅︎  | ✅︎     | ✅︎      | ❌        | ❌      | ❌      |
| bitsandbytes              | ✅︎    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ❌      | ❌        | ❌      | ❌      |
| DeepSpeedFP               | ✅︎    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ❌      | ❌        | ❌      | ❌      |
| GGUF                      | ✅︎    | ✅︎     | ✅︎     | ✅︎  | ✅︎     | ✅︎      | ❌        | ❌      | ❌      |

- Volta refers to SM 7.0, Turing to SM 7.5, Ampere to SM 8.0/8.6, Ada to SM 8.9, and Hopper to SM 9.0.
- ✅︎ indicates that the quantization method is supported on the specified hardware.
- ❌ indicates that the quantization method is not supported on the specified hardware.
- All Intel Gaudi quantization support has been migrated to [vLLM-Gaudi](https://github.com/vllm-project/vllm-gaudi).
- *Turing does not support Marlin MXFP4.

!!! note
    For information on quantization support on Google TPU, please refer to the [TPU-Inference Feature Matrix](https://docs.vllm.ai/projects/tpu/en/latest/features/#quantization-support) documentation.

!!! note
    This compatibility chart is subject to change as vLLM continues to evolve and expand its support for different hardware platforms and quantization methods.

    For the most up-to-date information on hardware support and quantization methods, please refer to [vllm/model_executor/layers/quantization](../../../vllm/model_executor/layers/quantization) or consult with the vLLM development team.

## Out-of-Tree Quantization Plugins

vLLM supports registering custom, out-of-tree quantization methods using the `@register_quantization_config` decorator. This allows you to implement and use your own quantization schemes without modifying the vLLM codebase.

### Registering a Custom Quantization Method

To register a custom quantization method, create a class that inherits from `QuantizationConfig` and decorate it with `@register_quantization_config`. The `get_quant_method` dispatches to the appropriate quantize method based on the layer type:

```python
import torch
from vllm.model_executor.layers.quantization import (
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.fused_moe import FusedMoE

@register_quantization_config("my_quant")
class MyQuantConfig(QuantizationConfig):
    """Custom quantization config."""

    def get_name(self) -> str:
        return "my_quant"

    def get_supported_act_dtypes(self) -> list:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Minimum GPU compute capability, -1 for no restriction
        return -1

    @staticmethod
    def get_config_filenames() -> list[str]:
        # Config files to search for in model directory
        return []

    @classmethod
    def from_config(cls, config: dict) -> "MyQuantConfig":
        # Create config from model's quantization config
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        # Dispatch based on layer type
        # NOTE: you only need to implement methods you care about
        if isinstance(layer, LinearBase):
            return MyQuantLinearMethod()
        elif isinstance(layer, FusedMoE):
            return MyQuantMoEMethod(layer.moe_config)
        return None
```

### Required QuantizationConfig Methods

Your custom `QuantizationConfig` subclass must implement these abstract methods:

| Method | Description |
| ------ | ----------- |
| `get_name()` | Returns the name of the quantization method |
| `get_supported_act_dtypes()` | Returns list of supported activation dtypes (e.g., `torch.float16`) |
| `get_min_capability()` | Returns minimum GPU compute capability (e.g., 80 for Ampere, -1 for no restriction) |
| `get_config_filenames()` | Returns list of config filenames to search for in model directory |
| `from_config(config)` | Class method to create config from model's quantization config dict |
| `get_quant_method(layer, prefix)` | Returns the quantization method for a given layer, or `None` to skip |

### Implementing a Quantized Linear Method

For linear layers, return a `QuantizeMethodBase` subclass from `get_quant_method`. You can extend `UnquantizedLinearMethod` as a starting point:

```python
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

class MyQuantLinearMethod(UnquantizedLinearMethod):
    """Custom quantization method for linear layers."""

    def create_weights(
        self, layer: torch.nn.Module, *weight_args, **extra_weight_attrs
    ):
        # Create quantized weights for the layer
        ...

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Apply custom quantization logic here
        ...
```

### Implementing a Quantized MoE Method

For Mixture of Experts (MoE) models, return a `FusedMoEMethodBase` subclass from `get_quant_method`. You can use `UnquantizedFusedMoEMethod` to skip MoE quantization:

```python
from vllm.model_executor.layers.fused_moe.layer import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

class MyQuantMoEMethod(FusedMoEMethodBase):
    """Custom quantization method for MoE layers."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Create quantized weights for the MoE layer
        ...

    def apply(
        self,
        layer: torch.nn.Module,
        router: "FusedMoERouter",
        x: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        # Apply MoE computation with quantized weights
        ...

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        # Return the MoE quantization configuration
        ...
```

See existing implementations like `Fp8MoEMethod` in `vllm/model_executor/layers/quantization/fp8.py` for reference.

### Using the Plugin

Once registered, you can use your custom quantization method with vLLM:

```python
# Register your quantization method (import the module containing your config)
import my_quant_plugin

from vllm import LLM

# Use the custom quantization method
llm = LLM(model="your-model", quantization="my_quant")
```

For more information on the plugin system, see the [Plugin System documentation](../../design/plugin_system.md).
