# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checked zero-copy views of MiniMax-M3 post-load tensors."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import Enum

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.platforms import current_platform

logger = init_logger(__name__)

HIDDEN = 6144
QKV_ROWS = 2560
O_K = 2048
EXPERTS = 129
INTER = 768

# the only CDNA3 GPU the launch is validated on; MI325X, MI308X and the other
# gfx942 GPUs stay refused
GFX942_DEVICE = "AMD_Instinct_MI300X"


@functools.cache
def launch_arch() -> str | None:
    """The architecture the FFN launch runs on here: gfx950 (CDNA4), gfx942
    when every GPU the process is given is an MI300X (CDNA3), else None.
    Asked once a process (every layer's checks call it), as
    `deepseek_v41`'s `plan.one_cta_a_cu`, whose GPU naming this follows."""
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.interface import get_assigned_physical_gpu_ids
    from vllm.platforms.rocm import get_cdna_version

    cdna = get_cdna_version()
    if cdna == 4:
        return "gfx950"
    if cdna != 3:
        return None
    # the platform's logical ids: the GPUs of this deployment, which can be
    # fewer than the visible ones (--device-ids, also as the data-parallel
    # launcher passes it to each shard); the ranks of a TP group are given
    # the same GPUs, so they agree
    assigned = get_assigned_physical_gpu_ids()
    count = current_platform.device_count() if assigned is None else len(assigned)
    try:
        names = {current_platform.get_device_name(i) for i in range(count)}
    except Exception as err:
        logger.warning(
            "MiniMax-M3 --monokernel: cannot name this deployment's %d GPU(s) "
            "(%r); not treating them as %s",
            count,
            err,
            GFX942_DEVICE,
        )
        return None
    return "gfx942" if names == {GFX942_DEVICE} else None


class EffectiveActivationMode(Enum):
    BF16 = "bf16"
    MXFP4 = "mxfp4"
    UNSUPPORTED = "unsupported"


def effective_activation_mode(experts) -> EffectiveActivationMode:
    quant_method = getattr(experts, "quant_method", None)
    moe_kernel = getattr(quant_method, "moe_kernel", None)
    fused_experts = getattr(moe_kernel, "fused_experts", None)
    if not isinstance(fused_experts, AiterMxfp4Experts):
        return EffectiveActivationMode.UNSUPPORTED
    if not fused_experts.expects_unquantized_inputs:
        return EffectiveActivationMode.MXFP4
    if getattr(fused_experts.moe_config, "use_mxfp4_w4a4_dsv4", False):
        return EffectiveActivationMode.MXFP4
    return EffectiveActivationMode.BF16


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"--monokernel {message}.")


@dataclass(frozen=True, slots=True)
class Gfx942ExpertCopy:
    """gfx942: a layer's experts as the launch reads them (`gfx942_expert_copy`):
    the `AITER_MXFP4_MXFP4` post-load layout gfx950 serves from, without -0."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor


def gfx942_expert_copy(
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> Gfx942ExpertCopy:
    """gfx942: the experts' checkpoint-order MXFP4 tensors (`[E, N, K / 2]`
    packed e2m1, `[E, N, K / 32]` E8M0) -> new tensors in the layout the launch
    reads, made by the conversion that gives gfx950 its post-load tensors
    (`AITER_MXFP4_MXFP4`). vLLM converts its own tensors on gfx942 to another
    layout in place, so the launch needs this copy. The inputs are not
    modified. `shared`: the separate shared expert's `gate_up_proj` and
    `down_proj` weights and scales, appended as the last expert (slot 128,
    where gfx950's fused shared expert is).

    Two things differ from gfx950's tensors, for the gfx942 `dequant`
    (`mono/a16w4.py`): every -0 weight is +0 (the same products), and scale
    codes outside `GFX942_SCALE_CODES` are refused."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.models.deepseek_v41.amd.mono.weights942 import (
        fp4_drop_negative_zero_,
    )

    from ..mono.a16w4 import GFX942_SCALE_CODES

    def fresh(t: torch.Tensor, last: torch.Tensor | None) -> torch.nn.Parameter:
        # the conversion rebinds its inputs' `.data`: it gets new tensors
        t = t.detach().view(torch.uint8)
        if last is None:
            t = t.clone()
        else:
            t = torch.cat([t, last.detach().view(torch.uint8).unsqueeze(0)])
        return torch.nn.Parameter(t, requires_grad=False)

    extra = shared if shared is not None else (None,) * 4
    w13_c, s13_c = fresh(w13, extra[0]), fresh(s13, extra[1])
    w2_c, s2_c = fresh(w2, extra[2]), fresh(s2, extra[3])
    first, last = GFX942_SCALE_CODES
    for name, codes in (("w13", s13_c), ("w2", s2_c)):
        low, high = int(codes.min()), int(codes.max())
        _require(
            first <= low and high <= last,
            f"on gfx942 requires E8M0 expert scale codes {first} through {last}; "
            f"the {name} scales hold {low} through {high}",
        )
    fp4_drop_negative_zero_(w13_c.data)
    fp4_drop_negative_zero_(w2_c.data)
    w13_m, w2_m, s13_m, s2_m, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
        layer=torch.nn.Module(),
        w13_weight=w13_c,
        w2_weight=w2_c,
        w13_weight_scale=s13_c,
        w2_weight_scale=s2_c,
    )
    return Gfx942ExpertCopy(
        w13=w13_m,
        s13=s13_m,
        w2=w2_m,
        s2=s2_m,
    )


def _shared_linears(moe) -> tuple:
    shared = moe.shared_experts
    return (shared.gate_up_proj, shared.down_proj)


def capture_gfx942_copies(layers, first_layer: int, last_layer: int) -> None:
    """gfx942, before the weights load: wrap the post-load processing of every
    fused layer's routed experts and separate shared expert, so that the
    launch's copy (`gfx942_expert_copy`) is made from the checkpoint-order
    tensors before vLLM converts its own. Made at load, the copies count as
    model memory when vLLM sizes the KV cache. A later reload in vLLM's
    kernel format, which the copy cannot be made from, raises. No-op
    elsewhere."""
    if launch_arch() != "gfx942":
        return
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if (
            moe is not None
            and first_layer <= getattr(layer, "layer_id", -1) <= last_layer
            # a fused shared expert is refused by `MonoLayerWeights.from_layer`
            and moe.shared_experts is not None
        ):
            _capture_gfx942_copy(moe)


def _refusal(err: Exception) -> str:
    """A copy that could not be made, as a refusal: this file's reasons as
    they are, anything else (not the checkpoint the launch reads: other
    tensors or shapes) with its error."""
    if isinstance(err, ValueError) and str(err).startswith("--monokernel "):
        return str(err)
    return f"cannot copy the experts for gfx942 ({err!r})"


def _capture_gfx942_copy(moe) -> None:
    experts = getattr(moe.experts, "routed_experts", moe.experts)
    gate_up, down = _shared_linears(moe)
    raw: dict[str, tuple[torch.Tensor, ...]] = {}

    def loaded() -> bool:
        return isinstance(getattr(moe, "mono_gfx942", None), Gfx942ExpertCopy)

    def build() -> bool:
        if len(raw) < 3:
            return False
        w13, s13, w2, s2 = raw["experts"]
        shared = (*raw["gate_up"], *raw["down"])
        raw.clear()
        copy = gfx942_expert_copy(w13, s13, w2, s2, shared)
        if loaded():
            # a reload: the launch and captured graphs read the first copy by
            # its addresses, so the new one is written into it
            for name in ("w13", "s13", "w2", "s2"):
                old, new = getattr(moe.mono_gfx942, name), getattr(copy, name)
                old.view(torch.uint8).copy_(new.view(torch.uint8))
        else:
            moe.mono_gfx942 = copy
        return True

    def wrap(module, name: str, grab) -> None:
        method = module.quant_method
        original = method.process_weights_after_loading

        def process_weights_after_loading(layer):
            if layer is module:
                try:
                    _require(
                        not is_weights_pre_processed(),
                        "on gfx942 copies the experts from the checkpoint's "
                        "tensors, and these were loaded already processed",
                    )
                    raw[name] = grab(layer)
                    if not build():
                        # the copy waits for the other modules; vLLM converts
                        # these tensors in place meanwhile
                        raw[name] = tuple(t.clone() for t in raw[name])
                except Exception as err:
                    raw.clear()
                    if loaded():
                        # a reload after start-up: only start-up reads a
                        # refusal, and the launches would keep the experts
                        # of the first load while the stock layers change
                        raise RuntimeError(
                            "MiniMax-M3 --monokernel: the reloaded experts "
                            "cannot be copied for gfx942, and the FFN launch "
                            "still reads the previous ones"
                        ) from err
                    # the first load: a refusal, reported with every other
                    # reason by `model_refusals`
                    moe.mono_gfx942 = _refusal(err)
            return original(layer)

        method.process_weights_after_loading = process_weights_after_loading

    def packed(layer) -> tuple[torch.Tensor, torch.Tensor]:
        return layer.weight.data, layer.weight_scale.data

    wrap(
        experts,
        "experts",
        lambda layer: (
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
        ),
    )
    wrap(gate_up, "gate_up", packed)
    wrap(down, "down", packed)

    # A reload of weights that are already in vLLM's kernel format writes the
    # tensors and runs no quant method, so the hooks above never see it. Every
    # load and reload ends in the modules' own hooks (`finalize_model_weights`),
    # and that is where such a reload is caught.
    own = getattr(moe, "process_weights_after_loading", None)

    def process_weights_after_loading() -> None:
        if loaded() and is_weights_pre_processed():
            raise RuntimeError(
                "MiniMax-M3 --monokernel: the weights were reloaded in vLLM's "
                "kernel format, which the experts cannot be copied from for "
                "gfx942, and the FFN launch still reads the previous ones"
            )
        if own is not None:
            own()

    moe.process_weights_after_loading = process_weights_after_loading


def _gfx942_copy(layer_id: int, moe, experts) -> Gfx942ExpertCopy:
    """gfx942: the layer's copy, once its stock MoE is the one the launch
    reproduces: vLLM's W4A16 Triton experts and a separate shared expert that
    runs on BF16 activations."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16ExpertsMonolithic,
    )

    _require(
        not moe.is_fused_shared_expert_enabled and moe.shared_experts is not None,
        f"layer {layer_id} on gfx942 requires the separate shared expert (vLLM's "
        "gfx942 MoE kernel does not run a fused one): unset "
        "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS",
    )
    kernel = getattr(experts.quant_method, "moe_kernel", None)
    _require(
        getattr(experts.quant_method, "mxfp4_backend", None)
        is Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16
        and isinstance(
            getattr(kernel, "fused_experts", None), AiterW4A16ExpertsMonolithic
        ),
        f"layer {layer_id} on gfx942 requires the AITER_TRITON_MXFP4_BF16 experts",
    )
    for linear in _shared_linears(moe):
        config = getattr(
            getattr(getattr(linear, "scheme", None), "ocp_mx_linear", None),
            "config",
            None,
        )
        _require(
            config is not None and config.activation_quant_key is None,
            f"layer {layer_id} on gfx942 requires BF16 shared-expert activations: "
            "pass --quantization-config.linear.activation null",
        )
    copy = getattr(moe, "mono_gfx942", None)
    _require(
        not isinstance(copy, str),
        f"layer {layer_id}: {str(copy).removeprefix('--monokernel ').rstrip('.')}",
    )
    _require(
        isinstance(copy, Gfx942ExpertCopy),
        f"layer {layer_id} has no gfx942 copy of its MXFP4 experts",
    )
    assert isinstance(copy, Gfx942ExpertCopy)
    return copy


def _tensor(
    value: torch.Tensor,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    name: str,
    require_cuda: bool,
) -> torch.Tensor:
    expected_stride = torch.empty(shape, device="meta").stride()
    _require(
        value.dtype == dtype
        and tuple(value.shape) == shape
        and value.stride() == expected_stride
        and value.storage_offset() == 0
        and (not require_cuda or value.device.type == "cuda"),
        f"{name} has unsupported shape/dtype/stride/storage/device",
    )
    return value.detach()


def _bf16_vector(
    value: torch.Tensor, size: int, name: str, require_cuda: bool
) -> torch.Tensor:
    return _tensor(
        value,
        shape=(size,),
        dtype=torch.bfloat16,
        name=name,
        require_cuda=require_cuda,
    )


@dataclass(frozen=True, slots=True)
class MonoLayerWeights:
    input_norm: torch.Tensor
    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    index_q_norm: torch.Tensor
    index_k_norm: torch.Tensor
    output: torch.Tensor
    post_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    routed_scale: float
    shared_weight: float

    @classmethod
    def from_layer(cls, layer, *, require_cuda: bool = True) -> MonoLayerWeights:
        layer_id = layer.layer_id
        attn = layer.self_attn
        moe = layer.block_sparse_moe
        runner = moe.experts
        experts = getattr(runner, "routed_experts", runner)

        # gfx942: vLLM keeps the experts in another layout there, and the
        # launch reads the copy made at load (`capture_gfx942_copies`)
        copy = None
        if launch_arch() == "gfx942":
            copy = _gfx942_copy(layer_id, moe, experts)
        else:
            _require(
                moe.is_fused_shared_expert_enabled and moe.use_aiter_moe_fse,
                f"layer {layer_id} requires the AITER fused shared expert",
            )
        _require(
            getattr(experts, "top_k", None) == 4,
            f"layer {layer_id} requires top-4 routing",
        )
        if copy is None:
            # the kernel reads e8m0_shuffle scales and (16, 16) shuffle_weight
            # weights, which only this backend's post-load conversion produces
            _require(
                getattr(experts.quant_method, "mxfp4_backend", None)
                is Mxfp4MoeBackend.AITER_MXFP4_MXFP4,
                f"layer {layer_id} requires the AITER_MXFP4_MXFP4 expert layout",
            )
            _require(
                effective_activation_mode(experts) is EffectiveActivationMode.BF16,
                f"layer {layer_id} requires effective BF16 expert activations",
            )
        _require(
            float(moe.routed_scaling_factor) == 2.0,
            f"layer {layer_id} routed scale must be 2.0",
        )
        _require(
            getattr(experts, "renormalize", None) is True,
            f"layer {layer_id} routed weights must be renormalized",
        )
        _require(
            getattr(experts, "scoring_func", None) == "sigmoid",
            f"layer {layer_id} router must use sigmoid scores",
        )
        _require(
            float(getattr(experts, "swiglu_alpha", 0.0)) == 1.702
            and float(getattr(experts, "swiglu_beta", 0.0)) == 1.0
            and float(getattr(experts, "swiglu_limit", 0.0)) == 7.0,
            f"layer {layer_id} requires SwiGLU-OAI alpha=1.702 beta=1 clamp=7",
        )
        _require(
            getattr(moe, "n_shared_experts", None) == 1,
            f"layer {layer_id} requires one shared expert at slot 128",
        )
        _require(
            type(attn.qkv_proj).__name__ == "MinimaxM3QKVParallelLinearWithIndexer"
            and type(attn.o_proj).__name__ == "RowParallelLinear",
            f"layer {layer_id} projection module/order is unsupported",
        )
        _require(
            type(layer.input_layernorm).__name__ == "MiniMAXGemmaRMSNorm"
            and type(layer.post_attention_layernorm).__name__ == "MiniMAXGemmaRMSNorm",
            f"layer {layer_id} requires Gemma normalization",
        )
        _require(
            layer.input_layernorm.variance_epsilon
            == layer.post_attention_layernorm.variance_epsilon
            == 1e-6,
            f"layer {layer_id} requires Gemma norm epsilon 1e-6",
        )

        if copy is not None:
            w13, w2, s13, s2 = copy.w13, copy.w2, copy.s13, copy.s2
        else:
            w13 = experts.w13_weight
            w2 = experts.w2_weight
            s13 = experts.w13_weight_scale
            s2 = experts.w2_weight_scale
        _require(
            w13.dtype == torch.float4_e2m1fn_x2 and w2.dtype == torch.float4_e2m1fn_x2,
            f"layer {layer_id} experts are not MXFP4",
        )
        _require(
            getattr(w13, "is_shuffled", False) and getattr(w2, "is_shuffled", False),
            f"layer {layer_id} expert weights are not AITER-shuffled",
        )
        _require(
            tuple(w13.shape) == (EXPERTS, 2 * INTER, HIDDEN // 2)
            and w13.is_contiguous()
            and w13.storage_offset() == 0,
            f"layer {layer_id} w13 layout is unsupported",
        )
        _require(
            tuple(w2.shape) == (EXPERTS, HIDDEN, INTER // 2)
            and w2.is_contiguous()
            and w2.storage_offset() == 0,
            f"layer {layer_id} w2 layout is unsupported",
        )
        _require(
            s13.dtype == torch.uint8
            and tuple(s13.shape) == (EXPERTS, 2 * INTER, HIDDEN // 32)
            and s13.is_contiguous()
            and s13.storage_offset() == 0,
            f"layer {layer_id} w13 scales are not shuffled E8M0 group-32",
        )
        _require(
            s2.dtype == torch.uint8
            and tuple(s2.shape) == (EXPERTS, HIDDEN, INTER // 32)
            and s2.is_contiguous()
            and s2.storage_offset() == 0,
            f"layer {layer_id} w2 scales are not shuffled E8M0 group-32",
        )
        _require(
            not require_cuda
            or all(t.device.type == "cuda" for t in (w13, w2, s13, s2)),
            f"layer {layer_id} expert tensors must be on GPU",
        )
        return cls(
            input_norm=_bf16_vector(
                layer.input_layernorm.weight,
                HIDDEN,
                f"layer {layer_id} input norm",
                require_cuda,
            ),
            qkv=_tensor(
                attn.qkv_proj.weight,
                shape=(QKV_ROWS, HIDDEN),
                dtype=torch.bfloat16,
                name=f"layer {layer_id} QKV/index projection",
                require_cuda=require_cuda,
            ),
            q_norm=_bf16_vector(
                attn.q_norm.weight, 128, f"layer {layer_id} Q norm", require_cuda
            ),
            k_norm=_bf16_vector(
                attn.k_norm.weight, 128, f"layer {layer_id} K norm", require_cuda
            ),
            index_q_norm=_bf16_vector(
                attn.index_q_norm.weight,
                128,
                f"layer {layer_id} index Q norm",
                require_cuda,
            ),
            index_k_norm=_bf16_vector(
                attn.index_k_norm.weight,
                128,
                f"layer {layer_id} index K norm",
                require_cuda,
            ),
            output=_tensor(
                attn.o_proj.weight,
                shape=(HIDDEN, O_K),
                dtype=torch.bfloat16,
                name=f"layer {layer_id} output projection",
                require_cuda=require_cuda,
            ),
            post_norm=_bf16_vector(
                layer.post_attention_layernorm.weight,
                HIDDEN,
                f"layer {layer_id} post-attention norm",
                require_cuda,
            ),
            router=_tensor(
                moe.gate.weight,
                shape=(128, HIDDEN),
                dtype=torch.float32,
                name=f"layer {layer_id} router",
                require_cuda=require_cuda,
            ),
            router_bias=_tensor(
                moe.e_score_correction_bias,
                shape=(128,),
                dtype=torch.float32,
                name=f"layer {layer_id} router bias",
                require_cuda=require_cuda,
            ),
            w13=w13.detach(),
            s13=s13.detach(),
            w2=w2.detach(),
            s2=s2.detach(),
            routed_scale=2.0,
            shared_weight=1.0,
        )
