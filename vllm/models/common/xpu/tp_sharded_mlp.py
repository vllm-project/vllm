# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-time TP shard of an MLP whose weights are replicated for eager SP.

Under eager sequence parallelism a shared expert keeps replicated weights, so
on prefill (SP) steps each rank runs it over its own token chunk and its output
is complete. Decode (TP) steps have every token on every rank; running the
replicated MLP there would recompute the full intermediate on each rank, so
they run this rank's slice of the intermediate dimension instead and produce a
TP partial that the caller's all-reduce sums.

The slice is a set of narrowed views of the replicated weights (gate/up on N,
down on K), so no second copy is needed. Layouts the views cannot express
(packed weights, unknown scale layouts, misaligned slices) fall back to a
TP-sharded copy that is loaded alongside the replicated weights: every
checkpoint tensor loaded into a replicated parameter is also handed to the
copy's own weight loader, which keeps its TP shard. When the views work the
copy is freed right after loading.

Adapted from the per-model copies in glm5next, hy_v4, deepseek_v4 and
qwen4_exp (``tp_shard_projs`` / ``set_tp_fallback_active``).
"""

from collections.abc import Callable

import torch
from torch import nn

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import replace_parameter

logger = init_logger(__name__)

# Parameters a shard can be derived from: the weight plus, for grouped
# quantization, one scale per group of weights along the sliced dimension.
_TP_SHARD_PARAMS = frozenset({"weight", "weight_scale", "weight_scale_inv"})

# Logical dimensions of a projection, independent of how a kernel stores it.
DIM_OUT, DIM_IN = 0, 1


class _TPShardProj:
    """A linear layer restricted to one slice of its output/input dimension.

    Delegates to the wrapped layer's kernel, so the shard runs the exact
    same path as the replicated projection.
    """

    def __init__(
        self, proj: nn.Module, shards: dict[str, torch.Tensor], dim: int, size: int
    ) -> None:
        self._proj = proj
        self.__dict__.update(shards)
        # __getattr__ would otherwise hand out the replicated layer's full lengths.
        self.input_size_per_partition = getattr(proj, "input_size_per_partition", None)
        self.output_size_per_partition = getattr(
            proj, "output_size_per_partition", None
        )
        if dim == DIM_IN:
            self.input_size_per_partition = size
        else:
            self.output_size_per_partition = size

    def __getattr__(self, name: str):
        return getattr(self._proj, name)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._proj.quant_method.apply(self, x)


def _param_axis(proj: nn.Module, name: str, dim: int) -> int:
    """Physical axis of ``proj.<name>`` holding logical dimension ``dim``.

    Scales always keep the checkpoint's ``[N, K // group]`` orientation. The
    weight follows whatever layout the kernel settled on in
    ``process_weights_after_loading``: ``[N, K]`` by default, or ``[K, N]``
    when the kernel recorded ``weight_is_kn`` (SYCL-TLA, which only accepts a
    K-major operand).
    """
    if name == "weight" and getattr(proj, "weight_is_kn", False):
        return 1 - dim
    return dim


def _proj_dim(proj: nn.Module, dim: int) -> int:
    """Size of ``proj``'s logical ``dim``, whatever the stored weight layout."""
    return proj.weight.shape[_param_axis(proj, "weight", dim)]


def make_tp_shard_proj(
    proj: nn.Module, dim: int, start: int, size: int
) -> _TPShardProj | None:
    """Narrow ``proj``'s parameters to ``[start, start + size)`` along ``dim``.

    ``dim`` is logical (``DIM_OUT``/``DIM_IN``); each parameter is narrowed on
    whichever physical axis carries it, since the kernel may have transposed the
    weight. The weights are left as views -- both GEMM backends take a row pitch
    from the stride -- but they do require a 64-byte aligned base, which a slice
    of the inner axis can break; such a slice is copied into aligned storage
    (e.g. down_proj on odd TP8 ranks). Scales are repacked when narrowing costs
    them the contiguity oneDNN wants; they are 32x smaller than the weights.
    Returns None when the layout is unknown or cannot be sliced.
    """
    names = {name for name, _ in proj.named_parameters()}
    if "weight" not in names or not names <= _TP_SHARD_PARAMS:
        return None
    # A packed weight (MXFP4 stores two values per byte) does not map element
    # offsets onto the logical dimension, so the narrow below would be wrong.
    if not proj.weight.is_floating_point():
        return None
    full = _proj_dim(proj, dim)
    shards: dict[str, torch.Tensor] = {}
    for name in names:
        param = getattr(proj, name).data
        # Per-tensor scales, and per-output scales when slicing the input
        # dimension, cover the whole shard already.
        if name != "weight" and (
            param.numel() == 1 or (param.ndim == 1 and dim == DIM_IN)
        ):
            shards[name] = param
            continue
        axis = _param_axis(proj, name, dim)
        if axis >= param.ndim:
            return None
        group = full // param.shape[axis]
        if group * param.shape[axis] != full or start % group or size % group:
            return None
        shard = param.narrow(axis, start // group, size // group)
        if name != "weight" and not shard.t().is_contiguous():
            shard = shard.t().contiguous().t()
        if shard.data_ptr() % 64:
            # Weights take a padded row pitch; scales must stay dense (oneDNN
            # requires a contiguous block-scale operand), and a fresh dense
            # allocation is aligned anyway.
            if name == "weight" and shard.ndim == 2:
                shard = _aligned_copy(shard)
            else:
                shard = shard.clone()
        shards[name] = shard
    return _TPShardProj(proj, shards, dim, size)


def _aligned_copy(t: torch.Tensor) -> torch.Tensor:
    """Copy a 2D view into new storage with a 64-byte aligned base and row
    pitch, keeping the original stride order."""
    transposed = t.stride(1) != 1
    src = t.t() if transposed else t
    rows, cols = src.shape
    align = max(1, 64 // src.element_size())
    pitch = -(-cols // align) * align
    buf = torch.empty((rows, pitch), dtype=src.dtype, device=src.device)
    buf = buf[:, :cols]
    buf.copy_(src)
    return buf.t() if transposed else buf


def _interleave_gate_up(proj: nn.Module, tp_size: int, size: int) -> bool:
    """Group each rank's gate and up rows together in a gate_up projection.

    ``MergedColumnParallelLinear`` stores ``[gate(I) | up(I)]``, so a rank's
    slice of the intermediate dimension spans two disjoint row ranges; slicing
    it needs two narrow GEMMs plus a cat to rebuild the operand SwiGLU expects.
    Reordering the rows into per-rank ``[gate | up]`` blocks makes that slice a
    single contiguous range, so the TP path runs one GEMM over the same bytes.
    The replicated path compensates in ``TPShardedMLP.activate``, and the blocks
    stay in rank order, so the intermediate ordering ``down_proj`` consumes is
    unchanged.

    Returns:
        Whether the rows were reordered. False leaves the weights, and
        therefore every path, exactly as they were.

    """
    # A bmm layer caches buffers derived from the weight, which this reorder
    # would leave stale.
    if getattr(proj, "is_bmm", False):
        return False
    names = {name for name, _ in proj.named_parameters()}
    if "weight" not in names or not names <= _TP_SHARD_PARAMS:
        return False
    full = _proj_dim(proj, DIM_OUT)
    if full != 2 * tp_size * size:
        return False
    half = full // 2
    spans = [
        span
        for rank in range(tp_size)
        for span in ((rank * size, size), (half + rank * size, size))
    ]
    # Build every replacement before swapping any in, so a layout we cannot
    # handle leaves the layer wholly unpermuted rather than torn.
    reordered: dict[str, torch.Tensor] = {}
    for name in names:
        axis = _param_axis(proj, name, DIM_OUT)
        param = getattr(proj, name).data
        group = full // param.shape[axis]
        if group * param.shape[axis] != full or any(
            start % group or length % group for start, length in spans
        ):
            return False
        reordered[name] = torch.cat(
            [param.narrow(axis, s // group, n // group) for s, n in spans],
            dim=axis,
        )
        # ``cat`` always returns row-major, but a kernel may have stored this
        # parameter transposed (mxfp8 keeps scales K-major). Restore the
        # original stride order so its contiguity still holds.
        if param.stride(axis) == 1 and reordered[name].stride(axis) != 1:
            reordered[name] = reordered[name].t().contiguous().t()
    for name, tensor in reordered.items():
        replace_parameter(proj, name, tensor)
    return True


class _MirroredLoader:
    """Weight loader that also loads the tensor into a TP-sharded copy."""

    def __init__(self, src_loader: Callable, dst_param: torch.Tensor) -> None:
        self.src_loader = src_loader
        self.dst_param = dst_param
        self.dst_loader = getattr(dst_param, "weight_loader", default_weight_loader)

    def __call__(self, param: torch.Tensor, loaded_weight: torch.Tensor, *args, **kw):
        ret = self.src_loader(param, loaded_weight, *args, **kw)
        self.dst_loader(self.dst_param, loaded_weight, *args, **kw)
        return ret


def _mirror_weight_loaders(src: nn.Module, dst: nn.Module) -> None:
    """Also load every checkpoint tensor ``src`` receives into ``dst``.

    ``dst`` has the same parameter names as ``src`` but is TP-sharded; its own
    weight loaders cut this rank's shard out of the full tensor. Every loading
    path ends in ``param.weight_loader``, so wrapping it covers them all.
    """
    dst_params = dict(dst.named_parameters())
    for name, param in src.named_parameters():
        dst_param = dst_params.get(name)
        if dst_param is None:
            continue
        src_loader = getattr(param, "weight_loader", default_weight_loader)
        param.weight_loader = _MirroredLoader(src_loader, dst_param)


def _unmirror_weight_loaders(src: nn.Module) -> None:
    """Drop the mirrors so the copy's parameters can be freed.

    ``replace_parameter`` carries ``weight_loader`` over to replacement
    parameters, so post-processed parameters may hold a mirror too.
    """
    for _, param in src.named_parameters():
        loader = getattr(param, "weight_loader", None)
        if isinstance(loader, _MirroredLoader):
            param.weight_loader = loader.src_loader


class TPShardedMLP:
    """This rank's TP slice of a replicated SwiGLU MLP, for non-SP steps.

    Not an ``nn.Module`` on purpose: the fallback copy must stay out of the
    module tree, so the loader neither expects its parameters in the
    checkpoint nor post-processes them (``build`` does that).

    Usage:
        * construct right after the replicated ``gate_up_proj`` / ``down_proj``
          (both ``disable_tp=True``, ``down_proj`` with ``reduce_results=False``);
        * call ``build()`` from the model's ``process_weights_after_loading``
          (``build_tp_sharded_mlps`` does it for a whole model);
        * TP steps: ``down(act(gate_up(x)))`` gives a TP partial;
        * SP steps: run the replicated projections and pass the gate_up output
          through ``activate`` (the replicated rows may have been interleaved).
    """

    def __init__(
        self,
        gate_up_proj: MergedColumnParallelLinear,
        down_proj: RowParallelLinear,
        intermediate_size: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        self.tp_size = get_tensor_model_parallel_world_size()
        if intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"{prefix}: intermediate size {intermediate_size} is not "
                f"divisible by TP size {self.tp_size}."
            )
        self.shard_size = intermediate_size // self.tp_size
        self.shard_start = get_tensor_model_parallel_rank() * self.shard_size
        self.prefix = prefix
        self._gate_up_proj = gate_up_proj
        self._down_proj = down_proj
        self.gate_up_is_interleaved = False
        self.uses_copy = False
        self._projs: tuple[Callable, Callable] | None = None

        # Whether the views work is only known once the kernels have settled
        # the weight layout, so the copy is always loaded and freed later if
        # unused. The prefixes match the replicated layers so the quant config
        # picks the same scheme for the copy.
        self._copy: tuple[nn.Module, nn.Module] | None = None
        try:
            copy_gate_up = MergedColumnParallelLinear(
                gate_up_proj.input_size,
                [intermediate_size] * 2,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.gate_up_proj",
            )
            copy_down = RowParallelLinear(
                intermediate_size,
                down_proj.output_size,
                bias=False,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.down_proj",
            )
        except ValueError as e:
            # E.g. a block-quantized TP shard that is not block aligned. The
            # views (sliced at quant-group granularity) may still work.
            logger.info_once(
                "%s: no TP-sharded fallback copy of the MLP (%s); relying on "
                "TP views of the replicated weights.",
                prefix,
                e,
            )
        else:
            _mirror_weight_loaders(gate_up_proj, copy_gate_up)
            _mirror_weight_loaders(down_proj, copy_down)
            self._copy = (copy_gate_up, copy_down)

    def build(self) -> None:
        """Pick the decode shard once the weights are finalized.

        Must run outside any graph capture: reordering gate_up, repacking
        scales and post-processing the copy all allocate. Idempotent.
        """
        if self._projs is not None:
            return
        size, start = self.shard_size, self.shard_start
        down = make_tp_shard_proj(self._down_proj, DIM_IN, start, size)
        gate_up = None
        if down is not None and _interleave_gate_up(
            self._gate_up_proj, self.tp_size, size
        ):
            self.gate_up_is_interleaved = True
            # Interleaving put this rank's gate rows directly ahead of its up
            # rows, so its slice of gate_up is a single contiguous range.
            gate_up = make_tp_shard_proj(
                self._gate_up_proj, DIM_OUT, 2 * start, 2 * size
            )
        if gate_up is not None and down is not None:
            self._projs = (gate_up, down)
            _unmirror_weight_loaders(self._gate_up_proj)
            _unmirror_weight_loaders(self._down_proj)
            self._copy = None
            return

        if self._copy is None:
            raise NotImplementedError(
                f"{self.prefix}: {type(self._gate_up_proj.quant_method).__name__} "
                "weights can be neither sliced into TP views nor loaded as a "
                "TP-sharded copy; eager SP cannot run this MLP on non-SP steps."
            )
        for layer in self._copy:
            layer.quant_method.process_weights_after_loading(layer)
            if hasattr(layer, "update_param_tp_status"):
                layer.update_param_tp_status()
        copy_gate_up, copy_down = self._copy
        self._projs = (
            lambda x: copy_gate_up(x)[0],
            lambda x: copy_down(x)[0],
        )
        self.uses_copy = True
        logger.info_once(
            "%s weights (%s) cannot be sliced into TP views; using a TP-sharded "
            "copy of the MLP for non-SP steps.",
            self.prefix,
            type(self._gate_up_proj.quant_method).__name__,
        )

    @property
    def shard_layers(self) -> tuple[nn.Module, nn.Module] | None:
        """(gate_up, down) layers holding this rank's decode shard, or None
        before ``build()``.

        For kernels that consume the shard weights directly (e.g. DeepKLOX
        fused_moe): each exposes ``weight`` / ``weight_scale`` of the shard (a
        possibly strided view of the replicated weights, or the TP-sharded
        copy), with gate_up rows ordered ``[gate | up]`` for this rank.
        """
        if self._projs is None:
            return None
        return self._copy if self.uses_copy else self._projs

    def gate_up(self, x: torch.Tensor) -> torch.Tensor:
        assert self._projs is not None, f"{self.prefix}: build() was not called"
        return self._projs[0](x)

    def down(self, x: torch.Tensor) -> torch.Tensor:
        assert self._projs is not None, f"{self.prefix}: build() was not called"
        return self._projs[1](x)

    def activate(
        self, act_fn: Callable[[torch.Tensor], torch.Tensor], gate_up: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``act_fn`` to the replicated gate_up output.

        Interleaving leaves ``gate_up`` as ``tp_size`` independent
        ``[gate | up]`` blocks, so the activation is applied per block by
        folding the blocks into rows. Flattening back concatenates the
        per-block results in rank order, which is the original intermediate
        order, so ``down_proj`` needs no change.
        """
        if not self.gate_up_is_interleaved:
            return act_fn(gate_up)
        blocks = act_fn(gate_up.reshape(-1, 2 * self.shard_size))
        return blocks.reshape(*gate_up.shape[:-1], -1)


def build_tp_sharded_mlps(model: nn.Module) -> None:
    """Build every ``TPShardedMLP`` held as ``tp_shards`` by a module of ``model``.

    Call from the model-level ``process_weights_after_loading``.
    """
    shards = [
        module.tp_shards
        for module in model.modules()
        if isinstance(getattr(module, "tp_shards", None), TPShardedMLP)
    ]
    for shard in shards:
        shard.build()
    if shards:
        logger.info(
            "Eager SP: %d replicated MLPs use TP views for non-SP steps, %d use a "
            "TP-sharded copy",
            sum(not s.uses_copy for s in shards),
            sum(s.uses_copy for s in shards),
        )
