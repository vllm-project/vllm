# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRI MegaMoE experts for MiniMax-M3 on ROCm (gfx950).

`--moe-backend mori_mega_moe` runs each MoE layer's expert-parallel dispatch,
the two MXFP4 expert GEMMs (SwiGLU-OAI between them) and the combine as one
MoRI `MegaMoeOp` launch over the EP group, in place of an all2all backend plus
a fused-MoE kernel.

* Layout: DP attention + EP in one node (TP1, PP1, EP4 or EP8).
* Routing stays in the model (sigmoid + correction bias, top-k, renormalize,
  routed scaling folded into the weights); DP and CUDA graph padding rows get
  expert id -1, which the op skips.
* Up to two `MegaMoeOp` instances on one MoRI cco communicator serve every
  layer; each call passes its layer's weights:
  - `routed`: the routed experts, for up to max_num_batched_tokens rows a rank;
  - `fused`: the routed experts and the layer's shared expert in one launch,
    for steps whose DP-max row count fits the op's small path
    (`_SMALL_ROWS` a rank). Larger steps run `routed` and add the model's
    shared expert MLP.
* The small path and the fused shared expert are used when the installed MoRI
  has them for this layout; without them every step runs `routed` (on its
  large path) and the shared expert MLP.
* The runtime is built in the first forward (the memory profiling run), so the
  cco windows count as non-torch memory before the KV cache is sized. It is
  self-tested and warmed up there, so no kernel compiles while serving or
  during CUDA graph capture.
"""

import inspect
import os
from collections.abc import Iterable
from typing import Any, NamedTuple, NoReturn

import torch
import torch.distributed as dist
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.utils.math_utils import next_power_of_2

logger = init_logger(__name__)

# Rows a rank that MegaMoeOp's small path takes; the fused shared expert runs
# on the small path only.
_SMALL_ROWS = 512
# MegaMoeOp packs token indices into log2(m_max) bits, up to 2**15.
_MAX_ROWS = 1 << 15
# EP sizes MiniMax-M3 (128 experts, top-4, hidden 6144, intermediate 3072) is
# run with on MegaMoE: 32 or 16 experts a rank.
_EP_SIZES = (4, 8)
# Device-communicator resources and VMM rounding on top of the op windows.
_VMM_HEADROOM = 512 << 20
# Load-time check of the fused shared expert against `routed` + the model's
# shared expert MLP. The two quantize the shared expert's activations
# differently (about 1e-2 relative L2 on MiniMax-M3.1); a weight layout
# mismatch gives O(1).
_FUSED_CHECK_ROWS = (1, 64, 384)
_FUSED_CHECK_TOL = 5e-2


def use_mori_mega_moe(vllm_config: VllmConfig) -> bool:
    """Whether MoE layers run MoRI MegaMoE.

    Opt in with `--moe-backend mori_mega_moe`. Raises when the deployment is
    not one MegaMoE serves.
    """
    if vllm_config.kernel_config.moe_backend != "mori_mega_moe":
        return False

    from vllm.config.parallel import _ep_spans_hosts
    from vllm.platforms import current_platform

    def refuse(why: str) -> NoReturn:
        raise NotImplementedError(f"MiniMax M3 moe_backend=mori_mega_moe {why}.")

    if not current_platform.is_rocm():
        refuse("runs on ROCm only")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        refuse("needs gfx950")
    pc = vllm_config.parallel_config
    if not pc.enable_expert_parallel:
        refuse("requires expert parallel (--enable-expert-parallel)")
    if pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1:
        refuse(
            "runs DP attention + EP: set --tensor-parallel-size 1 and "
            "--pipeline-parallel-size 1, and scale with --data-parallel-size"
        )
    if pc.enable_eplb:
        refuse("does not support EPLB")
    if pc.use_ubatching:
        # Each call is a persistent grid that waits for its peers' grids.
        refuse("cannot overlap two micro-batches' MoE calls (--enable-dbo)")
    ep_size = (
        pc.data_parallel_size
        * pc.tensor_parallel_size
        * pc.prefill_context_parallel_size
    )
    if ep_size not in _EP_SIZES:
        refuse(f"supports EP sizes {_EP_SIZES}, got {ep_size}")
    if _ep_spans_hosts(pc, ep_size):
        refuse("needs every EP rank on one host")
    model_config = vllm_config.model_config
    if model_config is not None and model_config.dtype != torch.bfloat16:
        refuse(f"needs a bfloat16 model, got {model_config.dtype}")
    max_rows = vllm_config.scheduler_config.max_num_batched_tokens
    if max_rows > _MAX_ROWS:
        refuse(f"takes at most {_MAX_ROWS} max_num_batched_tokens, got {max_rows}")
    try:
        from mori.ops.mega_moe import MegaMoeOp
    except ImportError as e:
        raise ImportError(
            "MiniMax M3 moe_backend=mori_mega_moe needs a MoRI build with "
            "mori.ops.mega_moe."
        ) from e
    if "act" not in inspect.signature(MegaMoeOp).parameters:
        raise ImportError(
            "MiniMax M3 moe_backend=mori_mega_moe needs a MoRI MegaMoeOp that "
            "takes act='swigluoai' (MiniMax-M3's SwiGLU-OAI)."
        )
    logger.info_once("MiniMax M3: MoE layers run MoRI MegaMoE on EP%d", ep_size)
    return True


def _small_rows(
    ep_size: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """`_SMALL_ROWS` when the installed MoRI runs MegaMoeOp's small path at
    this layout on this GPU, else 0: every call takes the large path."""
    try:
        from mori.cco import cco
        from mori.ops.mega_moe.small import small_supported
    except ImportError:
        return 0
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    supported = small_supported(
        world=ep_size,
        epr=num_experts // ep_size,
        hidden=hidden_size,
        inter=intermediate_size,
        topk=top_k,
        arch=props.gcnArchName.split(":")[0],
        num_cu=props.multi_processor_count,
        uncached=cco.window_uncached(),
    )
    return _SMALL_ROWS if supported else 0


def _has_fused_shared_expert() -> bool:
    """Whether the installed MoRI's MegaMoeOp computes the shared expert in its
    launch (`shared_inter=`)."""
    import mori.ops.mega_moe as mega_moe

    return hasattr(mega_moe, "MegaMoeSharedWeights") and (
        "shared_inter" in inspect.signature(mega_moe.MegaMoeOp).parameters
    )


def _dp_max_tokens(num_tokens: int) -> int:
    """The step's largest per-rank row count over the DP group: the same on
    every EP rank, so every rank takes the same op and route."""
    if is_forward_context_available():
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is not None:
            return max(num_tokens, int(dp_metadata.num_tokens_across_dp_cpu.max()))
    return num_tokens


def _mxfp8_linear_kernel(linear: nn.Module) -> Any:
    # Quark keeps the kernel on the layer's scheme, ModelOpt on the method.
    kernel = getattr(getattr(linear, "scheme", None), "ocp_mx_linear", None)
    if kernel is None:
        kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    return kernel


def _shared_expert_weights(
    shared_experts: nn.Module, hidden_size: int, intermediate_size: int
) -> tuple[Any, str | None]:
    """The shared expert in the layout MegaMoE's fused instance reads:
    (16, 16)-preshuffled E4M3 bytes and row-major E8M0 1x32 scales.

    Linears on AITER's FlyDSL MXFP8 GEMM already hold that layout and are
    wrapped without a copy; the row-major MXFP8 kernels' weights are shuffled
    into a copy. Returns (weights, None), or (None, why) when the shared expert
    cannot be fused.
    """
    from mori.ops.mega_moe import MegaMoeSharedWeights, preshuffle_shared_weights

    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        row_major_weight,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    supported = (
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
        RocmDotScaledMxfp8LinearKernel,
    )
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    shapes = ((2 * intermediate_size, hidden_size), (hidden_size, intermediate_size))
    for name, linear, (n, k) in zip(
        ("gate_up_proj", "down_proj"), (gate_up, down), shapes
    ):
        kernel = _mxfp8_linear_kernel(linear)
        if not isinstance(kernel, supported):
            return None, f"{name} does not run an MXFP8 kernel MegaMoE can read"
        weight, scale = linear.weight, linear.weight_scale
        if weight.element_size() != 1 or tuple(weight.shape) != (n, k):
            return None, f"{name} weight is {weight.dtype} {tuple(weight.shape)}"
        if scale.element_size() != 1 or tuple(scale.shape) != (n, k // 32):
            return None, f"{name} scale is {scale.dtype} {tuple(scale.shape)}"
    if all(
        isinstance(_mxfp8_linear_kernel(linear), AiterFlyDSLMxfp8LinearKernel)
        for linear in (gate_up, down)
    ):
        weights = MegaMoeSharedWeights.from_preshuffled(
            gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale
        )
    else:
        weights = preshuffle_shared_weights(
            row_major_weight(gate_up),
            gate_up.weight_scale,
            row_major_weight(down),
            down.weight_scale,
        )
    return weights, None


class _Runtime(NamedTuple):
    comm: Any
    routed: Any
    fused: Any | None


def _call(
    op: Any,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weights: Any,
    max_tokens: int,
    out: torch.Tensor,
) -> torch.Tensor:
    # The op's buffers are created outside inference mode.
    with torch.inference_mode(False), torch.no_grad():
        return op(
            x,
            topk_weights,
            topk_ids,
            expert_weights=weights,
            out=out,
            max_tokens=max_tokens,
        )


class MiniMaxM3MoriMegaMoEExperts(nn.Module):
    """This EP rank's routed experts as MXFP4 bytes in MoRI MegaMoE's layout.

    Layers of one shape share a runtime (`_runtimes`); every call passes its
    layer's weights.
    """

    _runtimes: dict[tuple, _Runtime] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float,
        swiglu_alpha: float,
        prefix: str = "",
    ) -> None:
        super().__init__()
        ep_group = get_ep_group()
        self.ep_rank = ep_group.rank_in_group
        self.ep_size = ep_group.world_size
        if num_experts % self.ep_size:
            raise ValueError(
                f"MoRI MegaMoE needs num_experts={num_experts} divisible by "
                f"the EP size {self.ep_size}."
            )
        if not swiglu_limit or swiglu_limit <= 0:
            raise ValueError(
                f"MoRI MegaMoE SwiGLU-OAI needs swiglu_limit > 0, got {swiglu_limit}"
            )
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.ep_size
        self.experts_start_idx = self.ep_rank * self.num_local_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_limit = float(swiglu_limit)
        self.swiglu_alpha = float(swiglu_alpha)
        self.max_num_tokens = max(
            next_power_of_2(vllm_config.scheduler_config.max_num_batched_tokens),
            _SMALL_ROWS,
        )
        self.prefix = prefix

        e, h, i = self.num_local_experts, hidden_size, intermediate_size

        def make_param(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.zeros(e, *shape, dtype=torch.uint8), requires_grad=False
            )

        # MXFP4 codes (two a byte) and E8M0 1x32 scales; w13 rows are
        # [gate; up], the uninterleaved SwiGLU-OAI layout MegaMoE reads.
        self.w13_weight = make_param(2 * i, h // 2)
        self.w13_weight_scale = make_param(2 * i, h // 32)
        self.w2_weight = make_param(h, i // 2)
        self.w2_weight_scale = make_param(h, i // 32)
        # Set by finalize_weights(): `MegaMoeWeights`, the small path's rows a
        # rank (0 = off) and whether the shared expert runs in the launch.
        self.weights: Any = None
        self.small_rows = 0
        self.fuse_shared = False

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Per-expert `{e}.{w1,w2,w3}.{weight,weight_scale}` tensors; MegaMoE
        reads MXFP4 routed experts only."""
        i = self.intermediate_size
        for name, loaded_weight in weights:
            expert, _, rest = name.partition(".")
            shard_id, _, suffix = rest.partition(".")
            if (
                not expert.isdigit()
                or shard_id not in ("w1", "w2", "w3")
                or suffix not in ("weight", "weight_scale")
            ):
                raise ValueError(
                    f"{self.prefix}: MoRI MegaMoE reads MXFP4 routed experts "
                    f"(weight + weight_scale), got {name!r}"
                )
            param_name = ("w2_" if shard_id == "w2" else "w13_") + suffix
            local_expert = int(expert) - self.experts_start_idx
            if 0 <= local_expert < self.num_local_experts:
                dst = getattr(self, param_name).data[local_expert]
                if shard_id == "w1":
                    dst = dst[:i]
                elif shard_id == "w3":
                    dst = dst[i:]
                src = loaded_weight.view(torch.uint8)
                if src.shape != dst.shape:
                    raise ValueError(
                        f"{self.prefix}: {name} is {tuple(loaded_weight.shape)} "
                        f"{loaded_weight.dtype}; MoRI MegaMoE reads MXFP4 bytes "
                        f"of shape {tuple(dst.shape)}"
                    )
                dst.copy_(src)
            yield param_name

    def finalize_weights(self, shared_experts: nn.Module) -> None:
        """Shuffle the routed experts into MegaMoE's layout in place and, when
        the installed MoRI fuses the shared expert at this layout, wrap it for
        the fused instance. Runs after the shared expert's linears are in their
        kernels' runtime layout."""
        if self.weights is not None:
            return
        from mori.ops.mega_moe import MegaMoeWeights, preshuffle_weights

        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        shuffled = preshuffle_weights(
            self.w13_weight.data,
            self.w13_weight_scale.data,
            self.w2_weight.data,
            self.w2_weight_scale.data,
        )
        # The parameters hold the shuffled bytes; the row-major copies go.
        self.w13_weight.data = shuffled.w1
        self.w13_weight_scale.data = shuffled.w1_scale.view(e, 2 * i, -1)
        self.w2_weight.data = shuffled.w2
        self.w2_weight_scale.data = shuffled.w2_scale.view(e, h, -1)
        self.small_rows = _small_rows(self.ep_size, self.num_experts, self.top_k, h, i)
        shared: Any = None
        if not self.small_rows:
            why = f"this MoRI build has no small path at EP{self.ep_size}"
        elif not _has_fused_shared_expert():
            why = "this MoRI build does not fuse the shared expert"
        else:
            shared, why = _shared_expert_weights(shared_experts, h, i)
        if why is not None:
            logger.info_once(
                "MoRI MegaMoE: the shared expert stays a separate MLP: %s", why
            )
        routed = (shuffled.w1, shuffled.w1_scale, shuffled.w2, shuffled.w2_scale)
        # Builds without the fused shared expert have no `shared` field.
        self.weights = (
            MegaMoeWeights(*routed, shared)
            if shared is not None
            else MegaMoeWeights(*routed)
        )
        self.fuse_shared = shared is not None

    def _runtime(self, shared_experts: nn.Module) -> _Runtime:
        key = (
            id(get_ep_group().cpu_group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            self.swiglu_limit,
            self.swiglu_alpha,
            self.max_num_tokens,
        )
        runtime = self._runtimes.get(key)
        if runtime is None:
            runtime = self._build_runtime(shared_experts)
            self._runtimes[key] = runtime
        return runtime

    def _build_runtime(self, shared_experts: nn.Module) -> _Runtime:
        """Build the cco communicator and the two ops. Collective: every EP
        rank gets here in the same layer of the same (profiling) step."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MoRI MegaMoE must be built before CUDA graph capture")
        from mori.cco import Communicator, UniqueId
        from mori.ops.mega_moe import MegaMoeOp

        ep_group = get_ep_group()
        cpu_group = ep_group.cpu_group
        # The fused instance is built collectively, so every rank must agree.
        can_fuse = torch.tensor([int(self.fuse_shared)])
        dist.all_reduce(can_fuse, op=dist.ReduceOp.MIN, group=cpu_group)
        fuse = bool(can_fuse.item())

        shape = dict(experts=self.num_experts, topk=self.top_k, hidden=self.hidden_size)
        op_kwargs = dict(
            shape,
            inter=self.intermediate_size,
            act="swigluoai",
            swiglu_limit=self.swiglu_limit,
            swiglu_alpha=self.swiglu_alpha,
            small=self.small_rows,
        )
        vmm = MegaMoeOp.vmm_bytes_for(
            self.ep_size, **shape, m_max=self.max_num_tokens, small=self.small_rows
        )
        if fuse:
            vmm += MegaMoeOp.vmm_bytes_for(
                self.ep_size,
                **shape,
                m_max=_SMALL_ROWS,
                small=self.small_rows,
                shared_inter=self.intermediate_size,
            )
        vmm += _VMM_HEADROOM
        uid = [bytes(Communicator.get_unique_id()) if self.ep_rank == 0 else None]
        dist.broadcast_object_list(uid, group_src=0, group=cpu_group)

        free_before = torch.accelerator.get_memory_info()[0]
        # The ops move data with SDMA queues, which a MoRI context sets up only
        # when MORI_ENABLE_SDMA is set at its construction. Scope it to these
        # contexts: other MoRI users in the process (KV transfer, EP all2all)
        # keep their own setting.
        sdma = os.environ.get("MORI_ENABLE_SDMA")
        os.environ["MORI_ENABLE_SDMA"] = "1"
        try:
            comm = Communicator.init(
                self.ep_size,
                self.ep_rank,
                UniqueId.from_bytes(uid[0]),
                per_rank_vmm=vmm,
            )
            # cco's fabric-handle probe can leave hipErrorNotSupported behind.
            from vllm.distributed.device_communicators.cuda_wrapper import (
                CudaRTLibrary,
            )

            CudaRTLibrary().cudaGetLastError()
            with torch.inference_mode(False), torch.no_grad():
                routed = MegaMoeOp(comm, m_max=self.max_num_tokens, **op_kwargs)
                fused = (
                    MegaMoeOp(
                        comm,
                        m_max=_SMALL_ROWS,
                        shared_inter=self.intermediate_size,
                        **op_kwargs,
                    )
                    if fuse
                    else None
                )
                for op in (routed, fused):
                    if op is not None:
                        op.self_test()
                        op.warmup(expert_weights=self.weights)
            torch.accelerator.synchronize()
        finally:
            if sdma is None:
                os.environ.pop("MORI_ENABLE_SDMA", None)
            else:
                os.environ["MORI_ENABLE_SDMA"] = sdma
        logger.info(
            "MoRI MegaMoE: EP%d, %d experts a rank, up to %d rows a rank, "
            "small path up to %d rows, shared expert fused up to %d rows; cco "
            "%.2f GiB a rank, device memory -%.2f GiB",
            self.ep_size,
            self.num_local_experts,
            self.max_num_tokens,
            self.small_rows,
            _SMALL_ROWS if fuse else 0,
            vmm / 2**30,
            (free_before - torch.accelerator.get_memory_info()[0]) / 2**30,
        )
        if fused is not None and not self._fused_matches(routed, fused, shared_experts):
            fused.close()
            fused = None
        return _Runtime(comm, routed, fused)

    def _fused_matches(
        self, routed: Any, fused: Any, shared_experts: nn.Module
    ) -> bool:
        """The fused instance against `routed` + the model's shared expert on
        this layer's weights and random rows; every rank gets the same answer."""
        device = torch.device("cuda", torch.accelerator.current_device_index())
        gen = torch.Generator(device=device).manual_seed(self.ep_rank)
        worst = 0.0
        for rows in _FUSED_CHECK_ROWS:
            x = torch.randn(
                rows,
                self.hidden_size,
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
            )
            ids = torch.rand(rows, self.num_experts, device=device, generator=gen)
            ids = ids.topk(self.top_k).indices.to(torch.int32).contiguous()
            w = torch.rand(rows, self.top_k, device=device, generator=gen) * 0.5
            got = _call(fused, x, w, ids, self.weights, rows, torch.empty_like(x))
            ref = _call(routed, x, w, ids, self.weights, rows, torch.empty_like(x))
            ref = ref.float() + shared_experts(x).float()
            rel = (got.float() - ref).norm() / ref.norm().clamp_min(1e-6)
            worst = max(worst, float(rel))
        worst_all = torch.tensor([worst], dtype=torch.float64)
        dist.all_reduce(worst_all, op=dist.ReduceOp.MAX, group=get_ep_group().cpu_group)
        worst = float(worst_all.item())
        if worst > _FUSED_CHECK_TOL:
            logger.warning(
                "MoRI MegaMoE: the fused shared expert is off: it differs from "
                "the routed experts + the shared expert MLP by relative L2 "
                "%.2e (limit %.0e)",
                worst,
                _FUSED_CHECK_TOL,
            )
            return False
        logger.info(
            "MoRI MegaMoE: fused shared expert checked, relative L2 %.2e", worst
        )
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module,
        shared_prequant: Any = None,
    ) -> torch.Tensor:
        """Routed + shared expert output for this rank's rows.

        Args:
            hidden_states: BF16 `[num_tokens, hidden_size]`.
            topk_weights: `[num_tokens, top_k]` weights, routed scaling folded in.
            topk_ids: `[num_tokens, top_k]` global expert ids, -1 = skip.
            shared_experts: The layer's shared expert MLP, run on steps the
                fused instance does not take.
            shared_prequant: `hidden_states` MXFP8-quantized for the shared
                expert's gate_up_proj, used only when that MLP runs.

        """
        assert self.weights is not None, "finalize_weights() must run first"
        runtime = self._runtime(shared_experts)
        num_tokens = hidden_states.shape[0]
        max_tokens = _dp_max_tokens(num_tokens)
        x = hidden_states.contiguous()
        w = topk_weights.to(torch.float32).contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        out = torch.empty_like(x)
        if runtime.fused is not None and max_tokens <= _SMALL_ROWS:
            return _call(runtime.fused, x, w, ids, self.weights, max_tokens, out)
        _call(runtime.routed, x, w, ids, self.weights, max_tokens, out)
        if num_tokens == 0:
            return out
        if shared_prequant is not None:
            shared_experts.set_prequant(hidden_states, shared_prequant)
        return out.add_(shared_experts(hidden_states))
