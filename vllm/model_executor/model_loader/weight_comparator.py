# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization-aware weight comparison and canonical dequantization."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import torch
import torch.nn as nn

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
    dequant_block_fp8,
)

# Bounds peak device/host staging memory during chunked dequantization.
CHUNK_NUMEL = 64 * 1024 * 1024


class CompareResult(NamedTuple):
    equal: bool
    max_abs_err: float
    mean_abs_err: float
    # Count of elements exceeding combined per-side tolerance (including NaN).
    num_exceed: int


class QuantizedWeight(NamedTuple):
    comparable_cls: type["ComparableWeight"]
    scale_name: str
    block_size: tuple[int, int] | None = None


class CheckEntry(NamedTuple):
    name: str
    comparable: "ComparableWeight"


class ComparableWeight:
    """Base comparable weight; one subclass per precision or raw tensor."""

    @staticmethod
    def _quant_ulp(w_q: torch.Tensor) -> torch.Tensor:
        """Per-element ULP of `w_q` in its own floating-point dtype."""
        finfo = torch.finfo(w_q.dtype)
        x = w_q.to(torch.float32).abs()
        # frexp: x = m * 2^e with m in [0.5, 1), so 2^(e - 1) is the binade base.
        _, exponent = torch.frexp(x)
        binade = torch.exp2((exponent - 1).to(torch.float32))
        # Zeros and subnormals share the spacing of the smallest normal binade.
        binade = binade.masked_fill(x < finfo.smallest_normal, finfo.smallest_normal)
        return binade * finfo.eps

    @classmethod
    def from_quantized(
        cls,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        block_size: tuple[int, int] | None = None,
    ) -> "ComparableWeight":
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        raise NotImplementedError

    def iter_chunks(
        self, device: torch.device
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
        """Yield `(dequantized_chunk, tol_chunk_or_none)` on `device`."""
        raise NotImplementedError

    def iter_canonical_chunks(
        self, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> Iterator[torch.Tensor]:
        """Yield canonical chunks on `device` for deterministic digesting."""
        raise NotImplementedError


def _unpack_deepgemm_ue8m0_scale(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    block_size: tuple[int, int],
) -> torch.Tensor:
    """Unpack DeepGEMM `int32` packed UE8M0 scales into `[..., s_n, s_k]` fp32.

    DeepGEMM packs 4 UE8M0 exponent bytes along the K-scale axis into one
    `int32` and may repeat scales along the N axis to match `w_q.shape[-2]`.
    """
    bn, bk = block_size
    n, k = w_q.shape[-2:]
    s_n_expected = -(-n // bn)
    s_k_expected = -(-k // bk)

    raw_bytes = w_s.contiguous().view(torch.uint8)
    unpacked_k = w_s.shape[-1] * 4
    if unpacked_k < s_k_expected:
        raise ValueError(
            f"Packed UE8M0 scale {tuple(w_s.shape)} is too narrow for "
            f"weight {tuple(w_q.shape)} with block_size={block_size}"
        )
    sf = _upcast_e8m0_to_fp32(raw_bytes.reshape(*w_s.shape[:-1], unpacked_k))
    # Drop trailing K-alignment padding blocks (packing aligns s_k to a multiple of 4).
    sf = sf[..., :s_k_expected]

    rows = sf.shape[-2]
    if rows == s_n_expected:
        return sf
    if rows == n:
        collapsed = sf[..., ::bn, :]
        expanded = collapsed.repeat_interleave(bn, dim=-2)[..., :n, :]
        if not torch.equal(sf, expanded):
            raise ValueError(
                f"Row-repeated UE8M0 scale {tuple(w_s.shape)} is not constant "
                f"within {bn}-row blocks"
            )
        return collapsed
    raise ValueError(
        f"Unexpected packed UE8M0 scale shape {tuple(w_s.shape)} for weight "
        f"{tuple(w_q.shape)} with block_size={block_size}"
    )


class Fp8BlockComparable(ComparableWeight):
    """Block-scaled FP8 weight (`[N, K]` linear or `[E, N, K]` MoE experts)."""

    def __init__(
        self,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        block_size: tuple[int, int] | None = None,
    ):
        self.w_q = w_q
        self.w_s = w_s
        self.block_size = block_size

    @classmethod
    def from_quantized(
        cls,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        block_size: tuple[int, int] | None = None,
    ) -> "Fp8BlockComparable":
        return cls(w_q, w_s, block_size=block_size)

    def __repr__(self) -> str:
        return (
            f"fp8_block(shape={tuple(self.w_q.shape)} dtype={self.w_q.dtype} "
            f"scale_dtype={self.w_s.dtype})"
        )

    @property
    def device(self) -> torch.device:
        return self.w_q.device

    def _resolve_scale_and_block_size(self) -> tuple[torch.Tensor, tuple[int, int]]:
        w_q, w_s = self.w_q, self.w_s
        if self.block_size is not None:
            bn, bk = self.block_size
        elif w_s.dtype == torch.int32:
            # DeepGEMM packed UE8M0 block quant uses 128x128 blocks by default.
            bn, bk = 128, 128
        else:
            k, s_k = w_q.shape[-1], w_s.shape[-1]
            if k % s_k != 0:
                raise ValueError(
                    f"Cannot infer FP8 block size from {w_q.shape=} {w_s.shape=}"
                )
            bn = bk = k // s_k

        if w_s.dtype == torch.int32:
            scale = _unpack_deepgemm_ue8m0_scale(w_q, w_s, (bn, bk))
        elif w_s.dtype in (torch.float8_e8m0fnu, torch.uint8):
            scale = _upcast_e8m0_to_fp32(w_s)
        else:
            scale = w_s.to(torch.float32)

        n, k = w_q.shape[-2:]
        expected_grid = (-(-n // bn), -(-k // bk))
        if tuple(scale.shape[-2:]) != expected_grid:
            raise ValueError(
                f"FP8 scale grid {tuple(scale.shape[-2:])} does not match "
                f"expected {expected_grid} for weight {tuple(w_q.shape)} "
                f"and block_size={(bn, bk)}"
            )
        return scale, (bn, bk)

    @staticmethod
    def _iter_quant_chunks(
        w_q: torch.Tensor, w_s: torch.Tensor, block_n: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield block-row-aligned `(q_slice, s_slice)` pairs of bounded size."""
        q3 = w_q.reshape(-1, *w_q.shape[-2:])
        s3 = w_s.reshape(-1, *w_s.shape[-2:])
        n, k = q3.shape[-2:]
        rows = max(block_n, (CHUNK_NUMEL // max(k, 1) // block_n) * block_n)
        for b in range(q3.shape[0]):
            for r0 in range(0, n, rows):
                r1 = min(r0 + rows, n)
                yield q3[b, r0:r1], s3[b, r0 // block_n : -(-r1 // block_n)]

    def iter_chunks(
        self, device: torch.device
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
        scale, block_size = self._resolve_scale_and_block_size()
        for q, s_chunk in self._iter_quant_chunks(self.w_q, scale, block_size[0]):
            q_dev = q.to(device)
            s_dev = s_chunk.to(device)
            yield (
                dequant_block_fp8(q_dev, s_dev, block_size, out_dtype=torch.bfloat16),
                dequant_block_fp8(
                    self._quant_ulp(q_dev), s_dev, block_size, out_dtype=torch.float32
                ),
            )

    def iter_canonical_chunks(
        self, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> Iterator[torch.Tensor]:
        scale, block_size = self._resolve_scale_and_block_size()
        for q, s_chunk in self._iter_quant_chunks(self.w_q, scale, block_size[0]):
            yield dequant_block_fp8(
                q.to(device), s_chunk.to(device), block_size, out_dtype=dtype
            )


class RawComparable(ComparableWeight):
    """Bitwise-equal comparison on a raw tensor."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __repr__(self) -> str:
        return f"raw(shape={tuple(self.tensor.shape)} dtype={self.tensor.dtype})"

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    def iter_chunks(
        self, device: torch.device
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
        flat = self.tensor.reshape(-1)
        if flat.numel() == 0:
            yield flat.to(device), None
            return
        for start in range(0, flat.numel(), CHUNK_NUMEL):
            yield flat[start : start + CHUNK_NUMEL].to(device), None

    def iter_canonical_chunks(
        self, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> Iterator[torch.Tensor]:
        del dtype
        for chunk, _ in self.iter_chunks(device):
            yield chunk


def compare_weights(
    expect: ComparableWeight, actual: ComparableWeight
) -> CompareResult:
    """Chunked element-wise comparison in `ComparableWeight` space."""
    equal = True
    max_abs_err = torch.zeros((), dtype=torch.float32)
    sum_abs_err = 0.0
    num_exceed = 0
    numel = 0
    device = actual.device

    for (expect_dq, expect_tol), (actual_dq, actual_tol) in zip(
        expect.iter_chunks(device), actual.iter_chunks(device), strict=True
    ):
        if expect_dq.shape != actual_dq.shape:
            raise ValueError(
                f"Shape mismatch: expect={tuple(expect_dq.shape)} "
                f"actual={tuple(actual_dq.shape)}"
            )
        chunk_numel = expect_dq.numel()
        if chunk_numel == 0:
            continue
        numel += chunk_numel
        abs_diff = (actual_dq.float() - expect_dq.float()).abs()
        if torch.all(abs_diff == 0):
            continue
        equal = False
        # |actual_dq - expect_dq| <= |actual_dq - w| + |expect_dq - w|
        #                         <= actual_tol + expect_tol
        tol: float | torch.Tensor = (
            0.0 if expect_tol is None or actual_tol is None else expect_tol + actual_tol
        )
        chunk_max = abs_diff.max().cpu()
        if torch.isnan(chunk_max):
            max_abs_err = chunk_max
        elif not torch.isnan(max_abs_err):
            max_abs_err = torch.maximum(max_abs_err, chunk_max)
        sum_abs_err += abs_diff.sum().item()
        # `~(abs_diff <= tol)` rather than `abs_diff > tol` so NaN counts as exceeding.
        num_exceed += int((~(abs_diff <= tol)).sum().item())

    return CompareResult(
        equal=equal,
        max_abs_err=max_abs_err.item(),
        mean_abs_err=sum_abs_err / max(numel, 1),
        num_exceed=num_exceed,
    )


def select_comparable_weight(
    quant_method: object | None,
    module: nn.Module | None = None,
) -> tuple[type[ComparableWeight] | None, tuple[int, int] | None]:
    """Map a module's `quant_method` to `(ComparableWeight cls, block_size)`.

    Returns `(None, None)` for unquantized or bitwise-comparable modules.
    Raises `NotImplementedError` for packed/low-precision methods that have no
    `ComparableWeight` implementation yet (fail-closed).
    """
    if quant_method is None:
        return None, None

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
        CompressedTensorsW8A8Fp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (  # noqa: E501
        CompressedTensorsW8A8Fp8,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8 import (  # noqa: E501
        CompressedTensorsW8A16Fp8,
    )
    from vllm.model_executor.layers.quantization.fp8 import (
        Fp8LinearMethod,
        Fp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    def _to_block_tuple(raw: object) -> tuple[int, int] | None:
        if raw is None:
            return None
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ValueError(f"Expected 2D weight_block_size, got {raw!r}")
        seq = list(raw)
        if len(seq) != 2:
            raise ValueError(f"Expected 2D weight_block_size, got {seq}")
        return (int(seq[0]), int(seq[1]))

    if isinstance(quant_method, Fp8LinearMethod) and getattr(
        quant_method, "block_quant", False
    ):
        if getattr(quant_method, "use_marlin", False):
            raise NotImplementedError(
                "weight checker has no ComparableWeight for Marlin-repacked "
                "block-FP8 Fp8LinearMethod"
            )
        return (
            Fp8BlockComparable,
            _to_block_tuple(getattr(quant_method, "weight_block_size", None)),
        )

    if isinstance(quant_method, Fp8MoEMethod) and getattr(
        quant_method, "block_quant", False
    ):
        if getattr(quant_method, "weight_scale_refine", None) is not None:
            raise NotImplementedError(
                "weight checker has no ComparableWeight for block-FP8 MoE "
                "scales refined for a TP shard"
            )
        block_size = getattr(quant_method, "moe_block_shape", None) or getattr(
            quant_method, "weight_block_size", None
        )
        return Fp8BlockComparable, _to_block_tuple(block_size)

    if isinstance(quant_method, CompressedTensorsW8A8Fp8MoEMethod) and getattr(
        quant_method, "block_quant", False
    ):
        return (
            Fp8BlockComparable,
            _to_block_tuple(getattr(quant_method, "weight_block_size", None)),
        )

    if isinstance(quant_method, CompressedTensorsLinearMethod):
        scheme = getattr(module, "scheme", None)
        if isinstance(scheme, (CompressedTensorsW8A8Fp8, CompressedTensorsW8A16Fp8)):
            block_size = getattr(scheme, "weight_block_size", None)
            if block_size is not None:
                return Fp8BlockComparable, _to_block_tuple(block_size)
        scheme_name = type(scheme).__name__ if scheme is not None else ""
        if "Fp4" in scheme_name or "Nvfp4" in scheme_name or "Mxfp4" in scheme_name:
            raise NotImplementedError(
                f"weight checker has no ComparableWeight for {scheme_name}"
            )
        return None, None

    if isinstance(
        quant_method,
        (
            ModelOptNvFp4FusedMoE,
            CompressedTensorsW4A4Nvfp4MoEMethod,
            Mxfp4MoEMethod,
        ),
    ):
        raise NotImplementedError(
            f"weight checker has no ComparableWeight for {type(quant_method).__name__}"
        )

    if isinstance(quant_method, ModelOptLinearMethod):
        spec = getattr(quant_method, "spec", None)
        weight_spec = getattr(spec, "weight", None)
        weight_dtype = getattr(weight_spec, "dtype", None)
        if weight_dtype is not None and "fp4" in str(weight_dtype).lower():
            raise NotImplementedError(
                "weight checker has no ComparableWeight for FP4 ModelOptLinearMethod"
            )

    return None, None


def build_quantized_plan(model: nn.Module) -> dict[str, QuantizedWeight]:
    """Map quantized weight parameter names to their `QuantizedWeight` specs."""
    plan: dict[str, QuantizedWeight] = {}
    for module_name, module in model.named_modules():
        comparable_cls, block_size = select_comparable_weight(
            getattr(module, "quant_method", None), module=module
        )
        if comparable_cls is None:
            continue
        prefix = f"{module_name}." if module_name else ""
        own_params = {name for name, _ in module.named_parameters(recurse=False)}
        module_block_size = block_size
        if module_block_size is None:
            raw_bs = getattr(module, "weight_block_size", None)
            if raw_bs is not None:
                module_block_size = (int(raw_bs[0]), int(raw_bs[1]))
        for name in own_params:
            if not name.endswith("weight"):
                continue
            scale = f"{name}_scale_inv"
            if scale in own_params:
                plan[prefix + name] = QuantizedWeight(
                    comparable_cls=comparable_cls,
                    scale_name=prefix + scale,
                    block_size=module_block_size,
                )
    return plan


def build_check_entries(
    weights: Mapping[str, torch.Tensor],
    quantized_plan: Mapping[str, QuantizedWeight] | None = None,
) -> Iterable[CheckEntry]:
    """Yield a `CheckEntry` per weight; quantized weights consume their scales."""
    quantized_plan = quantized_plan or {}
    active_plan = {
        name: qw
        for name, qw in quantized_plan.items()
        if name in weights and qw.scale_name in weights
    }
    scale_names = {qw.scale_name for qw in active_plan.values()}

    for name, tensor in weights.items():
        if name in scale_names:
            continue
        if name in active_plan:
            qw = active_plan[name]
            yield CheckEntry(
                name=name,
                comparable=qw.comparable_cls.from_quantized(
                    tensor, weights[qw.scale_name], block_size=qw.block_size
                ),
            )
        else:
            yield CheckEntry(name=name, comparable=RawComparable(tensor))
