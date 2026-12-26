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
qwen4_exp (`tp_shard_projs` / `set_tp_fallback_active`).
"""

import torch
from torch import nn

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
    """Physical axis of `proj.<name>` holding logical dimension `dim`.

    Scales always keep the checkpoint's `[N, K // group]` orientation. The
    weight follows whatever layout the kernel settled on in
    `process_weights_after_loading`: `[N, K]` by default, or `[K, N]`
    when the kernel recorded `weight_is_kn` (SYCL-TLA, which only accepts a
    K-major operand).
    """
    if name == "weight" and getattr(proj, "weight_is_kn", False):
        return 1 - dim
    return dim


def _proj_dim(proj: nn.Module, dim: int) -> int:
    """Size of `proj`'s logical `dim`, whatever the stored weight layout."""
    return proj.weight.shape[_param_axis(proj, "weight", dim)]


def make_tp_shard_proj(
    proj: nn.Module, dim: int, start: int, size: int
) -> _TPShardProj | None:
    """Narrow `proj`'s parameters to `[start, start + size)` along `dim`.

    `dim` is logical (`DIM_OUT`/`DIM_IN`); each parameter is narrowed on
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
