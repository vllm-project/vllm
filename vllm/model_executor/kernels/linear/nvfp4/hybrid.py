# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 linear on SM12x: W4A4 prefill rows on FlashInfer CUTLASS and W4A16
decode rows on B12X, on one stored weight set.

Prefill rows quantize their activations to NVFP4 and run the FlashInfer
CUTLASS GEMM, exactly as FlashInferCutlassNvFp4LinearKernel does. Decode rows
keep BF16 activations and run the B12X W4A16 GEMM, which reads the same packed
E2M1 values and the same swizzled E4M3 block scales (`pack_weight` borrows
them: no copy, no repack). The B12X GEMM takes the weight-only global scale
(`weight_global_scale`), never `alpha`, which folds in the input scale; a
load-time check compares both GEMMs on each layer.

The rows of a step come from the shared decode/prefill split
(`phase_split.device_split`, the same rule as PRQ). With Model Runner V2 the
GPU decides: a call of more rows than a step can hold decode rows runs A4 on
all rows and A16 on the first rows, and the rows below the GPU decode count
keep the A16 result. Otherwise the host rule applies: FULL CUDA graphs (uniform
decode) run all rows A16, other steps run the decode rows (the first rows) A16
and the rest A4, and a step with an unknown split runs all rows A16. As for
PRQ, a piecewise CUDA graph would freeze one choice for every later mix of
rows, so the call is a piecewise splitting op (`vllm::nvfp4_hybrid_linear_out`,
which writes into an output allocated in traced code) under torch.compile, and
an eager break under breakable CUDA graphs. `cudagraph_mode=FULL` (mixed
batches in FULL graphs) keeps the plain W4A4 kernel.
"""

import weakref

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    slice_nvfp4_output,
)
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_bound,
    decode_capacity,
    decode_query,
    decode_rows,
    device_split,
    enable_device_split,
    select_decode_rows,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, plan_b12x_blockscaled
from vllm.utils.b12x import get_b12x_blockscaled as _import_b12x_blockscaled

from .base import NvFp4LinearLayerConfig
from .flashinfer import FlashInferCutlassNvFp4LinearKernel

logger = init_logger(__name__)

SPLITTING_OP = "vllm::nvfp4_hybrid_linear_out"
# Rows of the load-time scale check.
_CHECK_ROWS = 16
# Relative L2 bound between the A16 and A4 outputs in the scale check. NVFP4
# activation quantization gives about 0.1; a wrong global scale gives about 1.
_CHECK_REL_L2 = 0.5
# Hybrid layers by op name, for calls without a forward context (a compiled
# multimodal encoder runs before the decoder step sets one).
# The live hybrid layers of each name (several models in one process can share
# one name).
_LAYERS: "dict[str, weakref.WeakSet[torch.nn.Module]]" = {}


@torch.library.custom_op(SPLITTING_OP, mutates_args=("out",))
def _nvfp4_hybrid_linear_out(
    x: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor, layer_name: str
) -> None:
    """An NVFP4 hybrid call into a caller output. As a piecewise splitting op
    its output must keep its address between capture and replay (the next graph
    piece reads it), so the caller allocates `out` in traced code."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available():
        layer = get_forward_context().no_compile_layers[layer_name]
    else:
        owners = list(_LAYERS.get(layer_name, ()))
        if len(owners) != 1:
            # The compiled call names the layer only; it must not pick another
            # model's weights.
            raise RuntimeError(
                f"NVFP4 hybrid layer {layer_name} runs without a forward context "
                f"(a compiled multimodal encoder) with {len(owners)} live layers "
                "of that name; run one such model per process"
            )
        layer = owners[0]
    layer.nvfp4_hybrid_kernel.run(layer, x, bias, out)


@_nvfp4_hybrid_linear_out.register_fake
def _nvfp4_hybrid_linear_out_fake(x, bias, out, layer_name) -> None:
    return None


@eager_break_during_capture
def _nvfp4_hybrid_into(out, x, bias, layer) -> None:
    """An NVFP4 hybrid call as a breakable-graph eager break (in-place output);
    x is a BF16 tensor or a producer-quantized QuantizedActivation."""
    layer.nvfp4_hybrid_kernel.run(layer, x, bias, out)


def _breakable_capturing() -> bool:
    capture = BreakableCUDAGraphCapture.current()
    return capture is not None and capture._capturing


def _add_splitting_op(config, op: str = SPLITTING_OP) -> None:
    """Split piecewise graphs around a hybrid op whenever the graph is split.
    The CUDA graph mode is resolved after kernel selection (it can become
    PIECEWISE), so the op is added for every split graph. As for PRQ: also an
    explicitly empty list, which can still split piecewise graphs (attention
    fusion), unless CUDA graphs are off (no piecewise capture)."""
    compilation = config.compilation_config
    ops = compilation.splitting_ops
    mode = getattr(getattr(compilation, "cudagraph_mode", None), "name", None)
    if ops is None or op in ops or (not ops and mode == "NONE"):
        return
    ops.append(op)


def _weight_offload(config) -> bool:
    """CPU or prefetch weight offloading gives parameters new storage after
    loading; the packed A16 weight would keep the loading copy."""
    offload = getattr(config, "offload_config", None)
    return offload is not None and (
        offload.offload_backend != "auto"
        or offload.prefetch.offload_group_size > 0
        or offload.uva.cpu_offload_gb > 0
    )


def _check_capture(decode: int, rows: int) -> None:
    """A decoder step capture must be a FULL (uniform decode) graph of A16 rows.
    Encoder graphs (no step metadata) hold prefill rows only."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return
    context = get_forward_context()
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        raise RuntimeError(
            "NVFP4 hybrid calls must not be captured in piecewise CUDA graphs; "
            f"{SPLITTING_OP} is a splitting op"
        )
    if decode < rows and context.attn_metadata is not None:
        raise RuntimeError(
            f"NVFP4 hybrid graph capture with {rows - decode} A4 rows: decoder "
            "CUDA graphs may hold decode rows only"
        )


class NvFp4HybridLinearKernel(FlashInferCutlassNvFp4LinearKernel):
    """ModelOpt NVFP4 linear: FlashInfer CUTLASS W4A4 for prefill rows, B12X
    W4A16 for decode rows, on the same weight and block-scale tensors."""

    # The most decode rows of a step (phase_split.decode_bound); None outside
    # an engine (host split rule only).
    decode_bound: int | None = None
    # Why this layer runs every row W4A4 (moe_forward_entry), or None.
    w4a4_reason: str | None = None
    # Its calls are eager breaks under breakable CUDA graphs (they end the
    # current capture segment).
    breaks_breakable_capture = True
    # The weight cache IPC loader skips process_weights_after_loading, which
    # packs the A16 view (check_ipc_quant_support refuses such layers).
    supports_pre_processed_weights = False

    def __init__(self, config: NvFp4LinearLayerConfig) -> None:
        super().__init__(config)
        from vllm.config import get_current_vllm_config_or_none

        self.decode_capacity, self.decode_query = 1, 1
        self.single_request = False  # the engine schedules one request
        self.forward_layers: dict | None = None
        self.layer_name = ""
        # Random dummy weights have no meaningful scales to check.
        self.check = True
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            self.decode_capacity = decode_capacity(vllm_config)
            self.decode_query = decode_query(vllm_config)
            self.single_request = vllm_config.scheduler_config.max_num_seqs == 1
            self.decode_bound = decode_bound(vllm_config)
            self.forward_layers = vllm_config.compilation_config.static_forward_context
            self.check = vllm_config.load_config.load_format != "dummy"
            _add_splitting_op(vllm_config)

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        from vllm.model_executor.utils import is_weights_pre_processed

        if envs.VLLM_STRICT_QUANT_SCHEME:
            return False, "NVFP4 hybrid runs W4A16 decode (VLLM_STRICT_QUANT_SCHEME)"
        if is_weights_pre_processed():
            return False, "NVFP4 hybrid needs process_weights_after_loading"
        if not current_platform.is_cuda() or not (
            current_platform.is_device_capability_family(120)
        ):
            return False, "NVFP4 hybrid requires a Blackwell 12x device"
        blockscaled = _import_b12x_blockscaled()
        if blockscaled is None or not blockscaled.is_supported():
            return False, "NVFP4 hybrid requires the B12X dense GEMM"
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if config.act_dtype not in (None, torch.bfloat16):
            return (
                False,
                f"NVFP4 hybrid W4A16 decode requires BF16, got {config.act_dtype}",
            )
        if vllm_config is not None:
            dtype = config.act_dtype or getattr(vllm_config.model_config, "dtype", None)
            if dtype not in (None, torch.bfloat16):
                return False, f"NVFP4 hybrid W4A16 decode requires BF16, got {dtype}"
            # The weight caches build the model before weights_already_processed()
            # and then skip process_weights_after_loading (the A16 view).
            if vllm_config.load_config.load_format in ("ipc_cache", "peer_cache"):
                return False, "NVFP4 hybrid needs process_weights_after_loading"
            # Dual-stream LoRA runs the base kernel inside an opaque op that
            # piecewise graphs cannot split around.
            if (
                vllm_config.lora_config is not None
                and envs.VLLM_LORA_ENABLE_DUAL_STREAM
            ):
                return False, "NVFP4 hybrid does not support dual-stream LoRA"
            mode = vllm_config.compilation_config.cudagraph_mode
            if getattr(mode, "name", None) == "FULL":
                return False, "cudagraph_mode=FULL captures mixed batches"
            if _weight_offload(vllm_config):
                return False, "NVFP4 hybrid does not support weight offloading"
            # Sequence-parallel MoE layers split the step's rows over the ranks,
            # so the step's decode count does not hold for a rank's rows.
            parallel = getattr(vllm_config, "parallel_config", None)
            if getattr(parallel, "use_sequence_parallel_moe", False):
                return False, "NVFP4 hybrid does not support sequence-parallel MoE"
            from vllm.model_executor.model_loader.reload.lifecycle import (
                weight_update_reason,
            )

            if (reason := weight_update_reason(vllm_config)) is not None:
                return False, f"NVFP4 hybrid does not support {reason}"
        return super().can_implement(config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        # CUTLASS pads K to a multiple of 32; the A16 rows pad the same way.
        layer.nvfp4_hybrid_k_pad = (
            layer.weight.shape[1] * 2 - layer.input_size_per_partition
        )
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None  # is_supported checked it
        packed = blockscaled.pack_weight(
            layer.weight.data,
            layer.weight_scale.data,
            recipe="nvfp4",
            global_scale=layer.weight_global_scale.data.reshape(1),
        )
        for name, mine, theirs in (
            ("values", packed.values, layer.weight),
            ("scales", packed.scale_mma, layer.weight_scale),
        ):
            if mine.untyped_storage().data_ptr() != theirs.untyped_storage().data_ptr():
                raise RuntimeError(f"NVFP4 hybrid A16 {name} must alias the A4 tensor")
        layer.b12x_nvfp4_packed_weight = packed
        from vllm.config import get_current_vllm_config_or_none

        # In an engine, plan every row count the scheduler can send before CUDA
        # graph capture (as B12xNvFp4W4A16LinearKernel): b12x must not prepare
        # a new row count on first use after capture.
        layer.b12x_nvfp4_plan = layer.b12x_nvfp4_plan_query = None
        if (vllm_config := get_current_vllm_config_or_none()) is not None:
            query, plan = plan_b12x_blockscaled(
                blockscaled,
                vllm_config,
                dict(
                    recipe="nvfp4",
                    in_features=packed.in_features,
                    padded_in_features=packed.padded_in_features,
                    out_features=packed.out_features,
                    activation_mode="a16",
                    global_scale_kind=packed.global_scale_kind,
                ),
            )
            layer.b12x_nvfp4_plan, layer.b12x_nvfp4_plan_query = plan, query
        layer.nvfp4_hybrid_kernel = self
        if self.decode_bound is not None:  # built in an engine
            enable_device_split(layer)
        layer.b12x_warmup_provider = self
        # Producers may hand prefill steps a quantized input; it must carry the
        # unquantized rows for the decode rows.
        layer.needs_unquantized_rows = True
        layer.input_quant_key_for_step = self.input_key_for_step
        self._register(layer)
        if self.check:
            self.check_scales(layer)
        logger.info_once(
            "NVFP4 dense hybrid: prefill rows on FlashInfer CUTLASS W4A4, decode "
            "rows on B12X W4A16"
        )

    def check_weight_reload(self) -> None:
        """Called by the reload entry before any parameter is written (the
        layer exposes this kernel as `nvfp4_hybrid_kernel`). A reload would
        pack the A16 view on the temporary loading tensors."""
        raise RuntimeError(
            "Weight reloading is not supported for NVFP4 linear layers that run "
            "decode rows on B12X W4A16 (SM12x). Set VLLM_STRICT_QUANT_SCHEME=1 "
            "to keep the W4A4 kernel for these layers."
        )

    def _register(self, layer: torch.nn.Module) -> None:
        """vllm::nvfp4_hybrid_linear_out finds the layer through the forward
        context by a unique name."""
        if self.forward_layers is None:
            return
        base = getattr(layer, "prefix", "") or "nvfp4_hybrid"
        name, index = base, 0
        while self.forward_layers.get(name, layer) is not layer:
            index += 1
            name = f"{base}.nvfp4_hybrid_{index}"
        self.forward_layers[name] = layer
        _LAYERS.setdefault(name, weakref.WeakSet()).add(layer)
        self.layer_name = name

    def moe_forward_entry(self, has_shared_experts: bool):
        """MoERunner asks the layers of a MoE's shared experts (also next to
        routed experts of another kernel): the whole MoE call must then be a
        piecewise splitting op, else a compiled graph would capture this
        layer's step-dependent choice. Under breakable CUDA graphs with the
        shared-experts stream, an eager break would end a capture segment
        while the auxiliary stream runs: this layer then runs every row W4A4
        and asks for no entry."""
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.layers.quantization.modelopt_prq import (
            prq_moe_forward_entry,
        )

        config = get_current_vllm_config_or_none()
        breakable = config is not None and getattr(
            config.compilation_config, "use_breakable_cudagraph", False
        )
        if breakable and not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
            self.w4a4_reason = "breakable CUDA graphs with the shared-experts stream"
            logger.warning_once(
                "NVFP4 shared-expert linears run W4A4 on SM12x (%s)",
                self.w4a4_reason,
            )
            return None
        if config is not None:
            # The compiler cannot see this layer inside the opaque MoE call: split
            # the graph around the whole MoE op instead.
            from vllm.model_executor.layers.fused_moe import nvfp4_hybrid

            _add_splitting_op(config, nvfp4_hybrid.SPLITTING_OP)
        return prq_moe_forward_entry(has_shared_experts)

    def check_scales(self, layer: torch.nn.Module) -> None:
        """Compare the A16 and A4 GEMMs on a fixed input: A16 must read the
        weight-only global scale, not `alpha` (input scale x weight scale)."""
        generator = torch.Generator(device=layer.weight.device).manual_seed(0)
        rows = _CHECK_ROWS
        if (query := getattr(layer, "b12x_nvfp4_plan_query", None)) is not None:
            rows = min(rows, query.num_tokens)  # within the planned row counts
        x = torch.randn(
            (rows, layer.input_size_per_partition),
            generator=generator,
            device=layer.weight.device,
            dtype=torch.float32,
        )
        # Keep the input inside the range of the static input scale
        # (amax = 6 * 448 / input_global_scale_inv).
        amax = 6 * 448 / layer.input_global_scale_inv.float()
        x = (x / x.abs().amax() * amax * 0.5).to(torch.bfloat16)
        a16 = self.a16(layer, x).float()
        a4 = self.a4(layer, x).float()
        rel = ((a16 - a4).norm() / a4.norm().clamp_min(1e-12)).item()
        if not rel < _CHECK_REL_L2:
            raise RuntimeError(
                f"NVFP4 hybrid scale check failed for {self.layer_name or 'a layer'}:"
                f" relative L2 of B12X W4A16 vs CUTLASS W4A4 is {rel:.4f}"
            )

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        plan = layer.b12x_nvfp4_plan
        planned = () if plan is None else plan.token_counts

        def compile() -> None:
            for tokens in sorted(set(token_counts) | set(planned)):
                source = torch.zeros(
                    (tokens, layer.input_size_per_partition),
                    dtype=torch.bfloat16,
                    device=layer.weight.device,
                )
                self.a16(layer, source)

        return B12xWarmupUnit(
            name="NVFP4 hybrid W4A16 decode",
            # Every layer owns a plan that must be prepared before capture.
            key=(type(self), id(layer) if plan is None else plan.handle),
            compile=compile,
        )

    def input_key_for_step(self) -> QuantKey | None:
        """kNvfp4Dynamic for steps with prefill rows, else None: what vLLM's
        NVFP4 producers may hand this layer (a QuantizedActivation with the
        unquantized rows). Decode-only steps keep the BF16 input. Under
        torch.compile tracing the producers keep BF16."""
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if self.w4a4_reason is not None:
            return self.input_quant_key()  # the stock W4A4 contract
        if torch.compiler.is_compiling() or not is_forward_context_available():
            return None
        descriptor = get_forward_context().batch_descriptor
        if descriptor is None:
            return None
        rows = descriptor.num_tokens
        if self._split(rows)[0] >= rows:
            return None
        return kNvfp4Dynamic

    def _split(self, rows: int) -> tuple[int, torch.Tensor | None]:
        """(decode rows, GPU decode count or None): phase_split.device_split,
        else the host rule. Without a forward context (a multimodal encoder
        runs before the decoder step) every row is a prefill row (A4)."""
        from vllm.forward_context import is_forward_context_available

        if not is_forward_context_available():
            return 0, None
        return device_split(rows, self.decode_bound) or (self._decode_rows(rows), None)

    def _decode_rows(self, rows: int) -> int:
        return decode_rows(
            rows, self.decode_capacity, self.decode_query, self.single_request
        )

    def a16(
        self, layer: torch.nn.Module, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """B12X W4A16 on BF16 rows [M, K] (into `out` [M, N] when given)."""
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None
        if layer.nvfp4_hybrid_k_pad:
            x = torch.nn.functional.pad(x, (0, layer.nvfp4_hybrid_k_pad))
        x = x.contiguous()
        outputs = layer.output_size_per_partition
        # The plan is prepared for a B12X-allocated output, so the result is
        # copied into `out`. CUTLASS pads N to a multiple of 32: drop the
        # padded columns.
        result = slice_nvfp4_output(
            blockscaled.mm(
                x,
                layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan,
                required_mode="a16",
            ),
            outputs,
        )
        return result if out is None else out.copy_(result)

    def a4(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The FlashInfer CUTLASS W4A4 GEMM on all rows of x [M, K] (into `out`
        [M, N] when given)."""
        if out is None or layer.weight.shape[0] != layer.output_size_per_partition:
            result = super().apply_weights(layer, x)
            result = result.reshape(-1, layer.output_size_per_partition)
            return result if out is None else out.copy_(result)
        from flashinfer import mm_fp4

        qa = self.prepare_input(layer, x)
        return mm_fp4(
            qa.data,
            layer.weight.t(),
            qa.scale.view(torch.uint8),
            layer.weight_scale.view(torch.uint8).t(),
            layer.alpha,
            out.dtype,
            out=out,
            block_size=16,
            use_8x4_sf_layout=False,
            backend="cutlass",
        )

    def run(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None,
        out: torch.Tensor,
    ) -> None:
        """One step into `out` [..., N]: the decode rows (the first ones) run
        A16, the other rows A4. A producer-quantized input runs A4 on all rows
        (its swizzled block scales cannot be sliced at any row), and its decode
        rows are then replaced by A16 results on the unquantized rows. With a
        GPU decode count every input runs A4 on all rows, and the rows below
        the count take the A16 result of the first `decode` rows."""
        k, n = layer.input_size_per_partition, layer.output_size_per_partition
        target = out.view(-1, n)
        rows = target.shape[0]
        decode, count = self._split(rows)
        if target.is_cuda and torch.cuda.is_current_stream_capturing():
            _check_capture(decode, rows)
        if isinstance(x, QuantizedActivation):
            if decode and x.unquantized is None:
                raise RuntimeError(
                    "NVFP4 hybrid needs the unquantized rows "
                    "(needs_unquantized_rows) for the decode rows of an NVFP4 input"
                )
            if decode < rows:
                self.a4(layer, x, target)
            source = None if x.unquantized is None else x.unquantized.reshape(-1, k)
        else:
            source = x.reshape(-1, k)
            if count is not None:
                self.a4(layer, source, target)
            elif decode < rows:
                self.a4(layer, source[decode:], target[decode:])
        if decode:
            assert source is not None
            if count is None:
                self.a16(layer, source[:decode], target[:decode])
            else:
                a16 = target.new_empty((decode, n))
                self.a16(layer, source[:decode], a16)
                select_decode_rows(target, a16, count)
        if bias is not None:
            target += bias

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.w4a4_reason is not None:
            return super().apply_weights(layer, x, bias)
        n = layer.output_size_per_partition
        # A producer-quantized input must carry this kernel's key.
        if (qa := as_quantized_activation(x, self.input_quant_key())) is not None:
            out = qa.data.new_empty((*qa.orig_shape[:-1], n), dtype=qa.orig_dtype)
        else:
            assert isinstance(x, torch.Tensor)
            if x.dtype != torch.bfloat16:
                raise ValueError(f"NVFP4 hybrid requires BF16 input, got {x.dtype}")
            out = x.new_empty((*x.shape[:-1], n))
        if torch.compiler.is_compiling():
            # The rows of each mode depend on the step: keep the choice out of
            # the traced graph (a splitting op writing into a traced output).
            assert isinstance(x, torch.Tensor)
            torch.ops.vllm.nvfp4_hybrid_linear_out(
                x.reshape(-1, x.shape[-1]), bias, out.view(-1, n), self.layer_name
            )
        elif _breakable_capturing():
            _nvfp4_hybrid_into(out, x, bias, layer)
        else:
            self.run(layer, x, bias, out)
        return out


__all__ = ["NvFp4HybridLinearKernel", "SPLITTING_OP"]
