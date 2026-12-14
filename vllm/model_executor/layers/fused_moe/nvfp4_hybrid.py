# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 routed experts on SM12x: W4A4 prefill rows on the FlashInfer CUTLASS
MoE kernel and W4A16 decode rows on B12X, on one stored weight set.

ModelOpt NVFP4 (W4A4) experts keep the FlashInfer CUTLASS weight preparation.
B12X then prepares a W4A16 view of the same tensors (`source_native`
packing): the packed E2M1 values, up rows first as FlashInfer CUTLASS orders
them, and the swizzled E4M3 block scales. The preparation must alias every
tensor (no copy, no repack). B12X W4A16 takes the weight-only global scale.
FlashInferExperts folds the input scale into `weight_scale_2` in place, so
the method keeps a copy of the weight-only scales from before that fold, and a
load-time check compares B12X W4A16 with CUTLASS W4A4 on each layer.

The rows of a step come from the shared decode/prefill split, as for PRQ and
the dense NVFP4 hybrid (`phase_split.device_split`). With Model Runner V2 the
GPU decides: a call of more rows than a step can hold decode rows runs A4 on
all rows and A16 on the first rows, and the rows below the GPU decode count
keep the A16 result. Otherwise the host rule applies: FULL CUDA graphs (uniform
decode) run all rows A16, other steps run the decode rows (the first rows) A16
and the rest A4, and a step with an unknown split runs all rows A16. The MoE
layer enters through `vllm::prq_moe_forward_out`, the PRQ MoE forward
entry: a piecewise splitting op with outputs allocated in traced code, so a
piecewise graph never freezes one choice. Under breakable CUDA graphs the call
is an eager break.
"""

from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_bound,
    decode_capacity,
    decode_query,
    decode_rows,
    device_split,
    select_decode_rows,
)
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_fused_moe

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )

logger = init_logger(__name__)

SPLITTING_OP = "vllm::prq_moe_forward_out"
# Rows of the load-time scale check.
_CHECK_ROWS = 16
# Relative L2 bound between the A16 and A4 outputs in the scale check. NVFP4
# activation quantization gives about 0.05-0.15; a wrong global scale gives
# about 1.
_CHECK_REL_L2 = 0.5
# Input amplitudes of the scale check, as fractions of the FC1 input range.
_CHECK_FRACTIONS = (0.5, 0.125, 0.03)
# W4A16 / W4A4 output norm ratio below which the check fails: a weight scale
# with the input scales folded in shrinks the W4A16 output by orders of
# magnitude, while W4A4 clipping of a large FC2 input makes W4A4 smaller.
_CHECK_MIN_NORM_RATIO = 0.5


# One B12X scratch buffer per device, shared by every hybrid layer and row count
# (the layers run one after another on one stream). Plans for every captured
# row count exist before capture, so it reaches its final size before capture.
# A buffer replaced by a larger one stays alive: graphs captured with it may
# replay.
_SCRATCH: dict[torch.device, torch.Tensor] = {}
# Buffers that a capture used and a larger one replaced; others are freed.
_RETIRED_SCRATCH: list[torch.Tensor] = []
_CAPTURED_SCRATCH: set[int] = set()


def _shared_scratch(device: torch.device, nbytes: int) -> torch.Tensor:
    buffer = _SCRATCH.get(device)
    capturing = torch.cuda.is_current_stream_capturing()
    if buffer is None or buffer.numel() < nbytes:
        if capturing:
            raise RuntimeError(
                "NVFP4 MoE hybrid: the shared B12X scratch must reach its size "
                "before CUDA graph capture"
            )
        if buffer is not None and buffer.data_ptr() in _CAPTURED_SCRATCH:
            _RETIRED_SCRATCH.append(buffer)
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
        _SCRATCH[device] = buffer
    if capturing:
        _CAPTURED_SCRATCH.add(buffer.data_ptr())
    return buffer


def _pieces(stop: int, size: int) -> list[slice]:
    """Row slices of at most `size` rows that cover [0, stop)."""
    return [slice(i, min(i + size, stop)) for i in range(0, stop, size)]


def _breakable_capturing() -> bool:
    capture = BreakableCUDAGraphCapture.current()
    return capture is not None and capture._capturing


@eager_break_during_capture
def _nvfp4_hybrid_moe_into(out, x, topk_weights, topk_ids, hybrid) -> None:
    """A hybrid MoE call as a breakable-graph eager break (in-place output)."""
    out.copy_(hybrid.run(x, topk_weights, topk_ids))


def unsupported_reason(method: "ModelOptNvFp4FusedMoE", config) -> str | None:
    """Why ModelOpt NVFP4 routed experts keep W4A4 decode rows; None when the
    hybrid runs them W4A16."""
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    if method.nvfp4_backend != NvFp4MoeBackend.FLASHINFER_CUTLASS:
        return f"backend {method.nvfp4_backend.value}"
    if method.use_a16 or method.per_token_activation:
        return "not a per-tensor W4A4 checkpoint"
    if envs.VLLM_STRICT_QUANT_SCHEME:
        return "VLLM_STRICT_QUANT_SCHEME"
    if envs.VLLM_BATCH_INVARIANT:
        # The activation format of a row depends on the other rows of the step.
        return "VLLM_BATCH_INVARIANT"
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(120)
    ):
        return "not a Blackwell 12x device"
    fused_moe = get_b12x_fused_moe()
    if fused_moe is None or not fused_moe.is_supported():
        return "no B12X fused MoE"
    moe = method.moe
    if moe.in_dtype != torch.bfloat16:
        return f"activation dtype {moe.in_dtype}"
    if moe.has_bias:
        return "expert biases"
    if not B12xExperts._supports_activation(moe.activation):
        return f"activation {moe.activation}"
    if moe.activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        # B12X may plan these with a gate-first layout; the CUTLASS tensors the
        # W4A16 call reads are up-first.
        return f"activation {moe.activation}"
    # The decode call has no dispatch or combine.
    parallel = moe.moe_parallel_config
    if (
        not B12xExperts._supports_parallel_config(parallel)
        or parallel.dp_size != 1
        or parallel.pcp_size != 1
    ):
        return "expert, data or context parallelism"
    if parallel.tp_size != 1:
        # Each rank would check its own shard; one GPU (GB10) needs no more.
        return "tensor parallelism"
    if config is None:
        return None
    if getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1:
        return "decode context parallelism"
    if getattr(config.parallel_config, "pipeline_parallel_size", 1) != 1:
        return "pipeline parallelism"
    from vllm.model_executor.kernels.linear.nvfp4.hybrid import _weight_offload
    from vllm.model_executor.model_loader.reload.lifecycle import weight_update_reason

    # Weight updates are not supported with the hybrid (see
    # ModelOptNvFp4FusedMoE.check_weight_reload).
    if (reason := weight_update_reason(config)) is not None:
        return reason
    if getattr(config.compilation_config.cudagraph_mode, "name", None) == "FULL":
        return "cudagraph_mode=FULL captures mixed batches"
    if config.lora_config is not None:
        return "LoRA"
    if _weight_offload(config):
        return "weight offloading"
    return None


def graph_rows(config, capacity: int) -> tuple[int, ...]:
    """Decode row counts that FULL CUDA graphs can capture; their plans must
    exist before capture. With speculative decoding Model Runner V2 rounds each
    size up to whole requests; calls above `capacity` run in pieces."""
    compilation = config.compilation_config
    mode = getattr(compilation.cudagraph_mode, "name", "NONE")
    model = config.model_config
    # Piecewise graphs never hold the hybrid call; eager calls plan on demand.
    if (model is not None and model.enforce_eager) or "FULL" not in mode:
        return ()
    sizes = set(compilation.cudagraph_capture_sizes or ())
    query = decode_query(config)
    sizes |= {-(-size // query) * query for size in sizes}
    rows = {1}
    for size in sizes:
        if size <= capacity + query:
            rows.update(p.stop - p.start for p in _pieces(size, capacity))
    return tuple(sorted(rows))


class NvFp4HybridMoE:
    """B12X W4A16 decode rows over the FlashInfer CUTLASS NVFP4 expert tensors;
    the other rows run `a4` (the method's CUTLASS call)."""

    def __init__(
        self,
        layer: torch.nn.Module,
        method: "ModelOptNvFp4FusedMoE",
        w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
        config,
    ):
        from vllm.model_executor.layers.fused_moe.b12x import _b12x_activation_name

        self.method = method
        self.layer = layer
        fm = get_b12x_fused_moe()
        assert fm is not None  # unsupported_reason checked it
        self.fm: ModuleType = fm
        self.topk = int(method.moe.experts_per_token)
        self.decode_capacity, self.decode_query = 1, 1
        self.max_tokens = 1
        self.single_request = False
        self.warm_rows: tuple[int, ...] = ()
        # The most decode rows of a step (phase_split.decode_bound); None
        # outside an engine (host split rule only).
        self.decode_bound: int | None = None
        if config is not None:
            self.decode_bound = decode_bound(config)
            self.decode_capacity = decode_capacity(config)
            self.max_tokens = config.scheduler_config.max_num_batched_tokens
            self.decode_query = decode_query(config)
            self.single_request = config.scheduler_config.max_num_seqs == 1
            self.warm_rows = graph_rows(config, self.decode_capacity)
        w13, w2 = layer.w13_weight, layer.w2_weight
        num_experts = int(w13.shape[0])
        # B12X needs +0 for zero nibbles; CUTLASS reads -0 and +0 equally.
        canonicalize_zero_signs_(w13.data)
        canonicalize_zero_signs_(w2.data)
        self.ones = torch.ones(num_experts, dtype=torch.float32, device=w13.device)
        self.w13_global_scale = w13_global_scale.reshape(-1).float().clone()
        self.w2_global_scale = w2_global_scale.reshape(-1).float().clone()
        for name, scale in (
            ("w13", self.w13_global_scale),
            ("w2", self.w2_global_scale),
        ):
            if scale.numel() != num_experts:
                raise ValueError(
                    f"NVFP4 MoE hybrid: {num_experts} {name} global scales expected"
                )
        self.swiglu = tuple(
            getattr(layer, name, None)
            for name in ("swiglu_limit", "swiglu_alpha", "swiglu_beta")
        )
        # W4A16 in mma_packed storage would repack the weights in place and
        # break the CUTLASS prefill; the source_native layout reads them as is.
        plan = self.fm.plan_weights(
            quant_modes=("nvfp4", "w4a16"),
            source_format="modelopt_nvfp4",
            activation=_b12x_activation_name(layer.activation),
            params_dtype=torch.bfloat16,
            num_experts=num_experts,
            hidden_size=int(w2.shape[1]),
            intermediate_size=int(w2.shape[2]) * 2,
            w13_layout="w13",
            w4a16_layout="source_native",
        )
        self.prepared = self.fm.prepare_weights(
            plan=plan,
            w1_fp4=w13.data,
            w1_blockscale=layer.w13_weight_scale.data,
            w1_global_scale=self.w13_global_scale,
            a1_gscale=self.ones,
            w2_fp4=w2.data,
            w2_blockscale=layer.w2_weight_scale.data,
            w2_global_scale=self.w2_global_scale,
            a2_gscale=self.ones,
            params_dtype=torch.bfloat16,
        )
        prepared = self.prepared
        if getattr(prepared.plan, "discards_source_parameters", False) or (
            getattr(prepared, "w4a16_expanded", None) is not None
        ):
            raise RuntimeError("NVFP4 MoE hybrid: B12X W4A16 would copy the weights")
        for name, mine, theirs in (
            ("w13", prepared.w1_fp4, w13),
            ("w2", prepared.w2_fp4, w2),
            ("w13 block scales", prepared.w1_blockscale, layer.w13_weight_scale),
            ("w2 block scales", prepared.w2_blockscale, layer.w2_weight_scale),
        ):
            if mine.untyped_storage().data_ptr() != theirs.untyped_storage().data_ptr():
                raise RuntimeError(
                    f"NVFP4 MoE hybrid: B12X W4A16 {name} must alias the CUTLASS tensor"
                )
        self.plans: dict[int, Any] = {}
        # Largest scratch this layer needs, and what separate per-layer buffers
        # (one eager buffer plus one per captured row count) would hold.
        self.scratch_bytes = 0
        self.separate_scratch_bytes = 0

    def _plan(self, rows: int) -> Any:
        plan = self.plans.get(rows)
        if plan is not None:
            return plan
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"NVFP4 MoE hybrid: no B12X W4A16 plan for {rows} rows before "
                "CUDA graph capture"
            )
        swiglu_limit, swiglu_alpha, swiglu_beta = self.swiglu
        plan = self.fm.plan(
            self.fm.Caps(
                max_tokens=rows,
                num_topk=self.topk,
                device=self.ones.device,
                weight_plan=self.prepared.plan,
                core_token_counts=(rows,),
                route_num_experts=0,
                quant_mode="w4a16",
                apply_router_weight_on_input=False,
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                frozen=True,
            )
        )
        self.plans[rows] = plan
        return plan

    def _scratch(self, rows: int, spec) -> torch.Tensor:
        nbytes = int(torch.Size(spec.shape).numel()) * spec.dtype.itemsize
        buffer = _shared_scratch(self.ones.device, nbytes)
        return buffer[:nbytes].view(spec.dtype).view(spec.shape)

    def a16(self, x, topk_weights, topk_ids, out: torch.Tensor) -> torch.Tensor:
        """B12X W4A16 routed experts on BF16 rows into `out`."""
        rows = int(x.shape[0])
        plan = self._plan(rows)
        binding = self.fm.bind(
            plan,
            scratch=self._scratch(rows, plan.scratch_specs()[0]),
            a=x.contiguous(),
            experts=self.prepared,
            topk_weights=topk_weights.to(torch.float32).contiguous(),
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            output=out,
            input_scales_static=True,
            unit_scale_contract=True,
        )
        self.fm.run(binding=binding)
        return out

    def a4(self, x, topk_weights, topk_ids) -> torch.Tensor:
        """The FlashInfer CUTLASS W4A4 call on all rows."""
        result = self.method.apply_a4(self.layer, x, topk_weights, topk_ids)
        if not isinstance(result, torch.Tensor):
            raise RuntimeError("NVFP4 MoE hybrid needs a finalized MoE output")
        return result

    def decode_rows(self, rows: int) -> int:
        return decode_rows(
            rows, self.decode_capacity, self.decode_query, self.single_request
        )

    def split(self, rows: int) -> tuple[int, torch.Tensor | None]:
        """(decode rows, GPU decode count or None): phase_split.device_split,
        else the host rule."""
        return device_split(rows, self.decode_bound) or (self.decode_rows(rows), None)

    def run(self, x, topk_weights, topk_ids) -> torch.Tensor:
        """One step. With a GPU decode count (Model Runner V2, steps with
        prefill rows) a call above the decode bound runs A4 on all rows and
        A16 on the first `decode` rows, and the rows below the count keep the
        A16 result (static shapes, no host sync). Otherwise the decode rows
        (the first ones) run A16 and the other rows A4. A16 runs in pieces of
        at most the decode capacity. Each token routes on its own, so the
        split is exact."""
        from vllm.model_executor.kernels.linear.nvfp4.hybrid import _check_capture

        rows = int(x.shape[0])
        decode, count = self.split(rows) if rows else (0, None)
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            _check_capture(decode, rows)
        if count is not None:
            out = self.a4(x, topk_weights, topk_ids)
            a16 = x.new_empty((decode, x.shape[1]))
            for r in _pieces(decode, self.decode_capacity):
                self.a16(x[r], topk_weights[r], topk_ids[r], a16[r])
            select_decode_rows(out, a16, count)
            return out
        if decode == 0:
            return self.a4(x, topk_weights, topk_ids)
        out = torch.empty_like(x)
        for r in _pieces(decode, self.decode_capacity):
            self.a16(x[r], topk_weights[r], topk_ids[r], out[r])
        if decode < rows:
            out[decode:].copy_(
                self.a4(x[decode:], topk_weights[decode:], topk_ids[decode:])
            )
        return out

    def __call__(self, x, topk_weights, topk_ids) -> torch.Tensor:
        if _breakable_capturing():
            out = torch.empty_like(x)
            _nvfp4_hybrid_moe_into(out, x, topk_weights, topk_ids, self)
            return out
        return self.run(x, topk_weights, topk_ids)

    def check_scales(self, prefix: str = "") -> float | None:
        """Compare B12X W4A16 with CUTLASS W4A4 on fixed rows: W4A16 must read
        the weight-only global scale, not the one with the input scale folded
        in. Returns the relative L2 difference, or None when W4A4 clipping
        keeps every probe above the bound while the W4A16 output is not
        smaller (inconclusive). Raises when the W4A16 output is much smaller
        than W4A4, as with a folded scale."""
        layer = self.layer
        device = self.ones.device
        experts, hidden = int(layer.w2_weight.shape[0]), int(layer.w2_weight.shape[1])
        generator = torch.Generator(device=device).manual_seed(0)
        # Explicit float32: model loading runs under a BF16 default dtype.
        x = torch.randn(
            (_CHECK_ROWS, hidden),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        # Keep the rows inside the static input scale (amax = 6 * 448 * scale).
        # The FC2 input can still exceed its own static scale and clip in W4A4
        # only; smaller rows remove the clipping, a wrong global scale stays.
        amax = 6 * 448 * float(layer.w13_input_scale.float().min())
        x = x / x.abs().amax() * amax
        ids = torch.stack(
            [
                torch.randperm(experts, generator=generator, device=device)[: self.topk]
                for _ in range(_CHECK_ROWS)
            ]
        ).to(torch.int32)
        weights = torch.softmax(
            torch.randn(
                (_CHECK_ROWS, self.topk),
                generator=generator,
                device=device,
                dtype=torch.float32,
            ),
            dim=-1,
        )
        rels, ratios = [], []
        for fraction in _CHECK_FRACTIONS:
            rows = (x * fraction).to(torch.bfloat16)
            a16 = self.a16(rows, weights, ids, torch.empty_like(rows)).float()
            a4 = self.a4(rows, weights, ids).float()
            a4_norm = a4.norm().clamp_min(1e-12)
            rels.append(((a16 - a4).norm() / a4_norm).item())
            ratios.append((a16.norm() / a4_norm).item())
            if rels[-1] < _CHECK_REL_L2:
                return rels[-1]
        detail = (
            "relative L2 of B12X W4A16 vs CUTLASS W4A4 "
            + ", ".join(f"{r:.4f}" for r in rels)
            + ", norm ratio "
            + ", ".join(f"{r:.4f}" for r in ratios)
            + f" at input fractions {_CHECK_FRACTIONS} of the FC1 input range"
        )
        if min(ratios) < _CHECK_MIN_NORM_RATIO:
            raise RuntimeError(
                f"NVFP4 MoE hybrid scale check failed for {prefix or 'a layer'}: "
                + detail
            )
        logger.warning(
            "NVFP4 MoE hybrid scale check inconclusive for %s (%s): W4A4 clips "
            "the FC2 input; the layer keeps W4A4 decode rows",
            prefix or "a layer",
            detail,
        )
        return None

    def warmup(self) -> None:
        """Plan and run every decode row count a FULL graph may capture, plus
        one row and the largest eager piece: a W4A16 launch runs at load in
        every load format and graph mode, so an expert shape without a B12X
        tile fails here (the caller then keeps W4A4), not at the first decode."""
        device = self.ones.device
        experts = int(self.ones.numel())
        hidden = int(self.layer.w2_weight.shape[1])
        for rows in self.warm_rows:
            spec = self._plan(rows).scratch_specs()[0]
            nbytes = int(torch.Size(spec.shape).numel()) * spec.dtype.itemsize
            self.scratch_bytes = max(self.scratch_bytes, nbytes)
            self.separate_scratch_bytes += nbytes
        # Eager decode calls run in pieces of at most decode_capacity rows, and
        # a step has at most max_tokens rows: reserve that scratch now, before
        # the KV cache takes the memory.
        eager_rows = max(1, min(self.decode_capacity, self.max_tokens))
        spec = self._plan(eager_rows).scratch_specs()[0]
        self.scratch_bytes = max(
            self.scratch_bytes,
            int(torch.Size(spec.shape).numel()) * spec.dtype.itemsize,
        )
        # Grow the shared scratch once, to the largest size.
        _shared_scratch(device, self.scratch_bytes)
        for rows in sorted({1, eager_rows, *self.warm_rows}):
            x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
            ids = (
                torch.arange(self.topk, device=device, dtype=torch.int32)
                .remainder(experts)
                .expand(rows, -1)
                .contiguous()
            )
            weights = torch.full(
                (rows, self.topk), 1.0 / self.topk, device=device, dtype=torch.float32
            )
            self.a16(x, weights, ids, torch.empty_like(x))
        # Separate buffers: one per captured row count plus an eager one.
        self.separate_scratch_bytes += self.scratch_bytes


def canonicalize_zero_signs_(packed: torch.Tensor) -> None:
    """B12X needs +0 for zero FP4 nibbles (CUTLASS reads -0 and +0 equally);
    one expert at a time bounds the temporary memory."""
    from vllm.model_executor.layers.fused_moe.b12x import (
        _canonicalize_fp4_zero_signs_,
    )

    for expert in packed:
        _canonicalize_fp4_zero_signs_(expert)


def scratch_report() -> tuple[int, list[int]]:
    """Bytes of the shared scratch buffers (current, retired)."""
    return (
        sum(buffer.numel() for buffer in _SCRATCH.values()),
        [buffer.numel() for buffer in _RETIRED_SCRATCH],
    )


__all__ = ["NvFp4HybridMoE", "SPLITTING_OP", "graph_rows", "unsupported_reason"]
