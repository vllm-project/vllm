# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts: fused EP dispatch, expert GEMMs and combine.

Each `MEGA_MOE_*` format is one row of the feature matrix. MX weights and
activations carry one UE8M0 scale per 1x32 block (`MEGA_MOE_MXFP4_SM90`
activations use one FP32 scale per 1x128 block). NVFP4 weights carry one
E4M3 scale per 1x16 block plus a per-expert FP32 global scale; NVFP4 dispatch
scales each token by its own FP32 scale. `MEGA_MOE_FP8_BLOCK_SM90` weights
carry one FP32 scale per 128x128 block.
"""

import functools
import math
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    prepare_megamoe_inputs,
    prepare_megamoe_nvfp4_inputs,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP8_DTYPE,
    GroupShape,
    QuantKey,
    ScaleDesc,
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up

# Hybrid TP decode (VLLM_KIMI_K3_HYBRID_EP_MOE) turns pre-dispatch (K31_M1) and its route stage (K31_M1C) on by
# default; elsewhere they are opt-in. An explicit value overrides.
_K31_HYB_DEFAULT = "1" if envs.VLLM_KIMI_K3_HYBRID_EP_MOE else "0"
# Pre-dispatch route stage (K31_M1C=1, with K31_M1=1): the route stage of the input staging (EPLB map and
# load record included) inside the early dispatch kernel
_K31_M1C = os.environ.get("K31_M1C", _K31_HYB_DEFAULT) == "1"
from vllm.model_executor.layers.fused_moe.prepare_megamoe import _eplb_kernel_args  # noqa: E402

_K31_M1C_LOGGED = []
# Pre-dispatch above 32 EP ranks (opt-in K31_M1_WIDE=1, K2 set 1 of the reference tree): the DeepGEMM host compiles the NVFP4
# MegaMoE header with DG_K31_M1_WIDE (compact dispatch with ceil(ranks / 32) ranks per lane, 64-bit ready-mask
# words, the pre-dispatched word read at every width; cmake/patches/deepgemm_nvfp4_mega_moe_m1wide_k31.patch) and
# the pre-dispatch kernel allows up to 126 ranks. Set at import, before any DeepGEMM JIT of this process: a header
# compiled without it ignores a pre-dispatched word above 32 ranks (the W12-4 hang). Unset: nothing changes.
# K31_M1_WIDE: "1" forces it on, "0" forces it off, unset = on only when the EP group has more than 32 ranks and
# pre-dispatch (K31_M1) is on, decided per process in DeepGemmMegaMoEExperts.__init__ (before any MegaMoE JIT). At <= 32
# ranks the default sets nothing, so the generated code is byte-identical to before.
_K31_M1_WIDE_ENV = os.environ.get("K31_M1_WIDE")
_K31_M1_WIDE = _K31_M1_WIDE_ENV == "1"
# K31_FOLD_WIDE: fold launches above 32 EP ranks. "1" forces on, "0" forces off, unset = on wherever M1 wide is engaged
# (k31_fold_enabled is only reached when k31_m1_enabled passed, which above 32 ranks needs the M1-wide header path). The
# fold dispatch acquire, pulls, epilogue stores and combine are TP-group local (8 owners) and the group mask has one bit
# per TP group. Wide split staging additionally requires the two-warp header
# and a shape agreed by the entire EP group.
_K31_FOLD_WIDE = os.environ.get("K31_FOLD_WIDE", "1") == "1"
if _K31_M1_WIDE:
    os.environ["DG_K31_M1_WIDE"] = "1"


def _k31_m1_wide_auto(ep_size: int) -> None:
    """Default K31_M1_WIDE (unset): turn the M1-wide header path on in this process when the EP group is wider than 32
    ranks and pre-dispatch is on. Must run before the first MegaMoE JIT of the process (layer construction)."""
    global _K31_M1_WIDE
    if _K31_M1_WIDE or _K31_M1_WIDE_ENV is not None or ep_size <= 32:
        return
    if os.environ.get("K31_M1", _K31_HYB_DEFAULT) != "1":
        return
    _K31_M1_WIDE = True
    os.environ["DG_K31_M1_WIDE"] = "1"
    logger.info_once("K31_M1_WIDE default on at EP%d (> 32 ranks, pre-dispatch on)", ep_size)
# Staged fold launches (opt-in K31_PX): pre-dispatch and input staging in the early kernel (k31_predispatch.px_route)
_K31_PX_LOGGED = []

logger = init_logger(__name__)

# --- VLLM_K31_MM_EXACT_TOKENS -------------------------------------
# Opt-in VLLM_K31_MM_EXACT_TOKENS=1 (D-MEM 07aec637eb): size the NVFP4 MegaMoE
# symmetric buffer for the layer's real max tokens per rank (max_num_tokens) instead of
# DeepGEMM's NVFP4SymmBuffer default, which first rounds it up to the 1920-token LCM of
# the candidate BLOCK_Ms. The routed L1 / L2 ring is sized from (ranks x tokens x
# top-k), so on a decode pool (216 tokens -> 1920) the ring is ~10x larger than any step
# can fill: 3.17 -> ~0.4 GiB per rank at DEP24, which lands in the KV cache. The layout
# comes from DeepGEMM's own size function at the unaligned count; the block config reads
# only num_tokens, and forward() never runs more than max_num_tokens: the kernel math
# is unchanged (bitwise at the served ring geometry).
_K31_MM_EXACT_TOKENS = os.environ.get("VLLM_K31_MM_EXACT_TOKENS", "0") == "1"


def _k31_exact_nvfp4_symm_buffer(deep_gemm, *args, **kwargs):
    """deep_gemm.NVFP4SymmBuffer(*args, **kwargs) without the token-count round-up:
    the constructor runs as is (same fields, views and collective order) with its
    module's `align` helper made the identity for the call."""
    import sys

    cls = deep_gemm.NVFP4SymmBuffer
    mod = sys.modules.get(cls.__module__)
    if mod is None or not callable(getattr(mod, "align", None)):
        logger.warning_once(
            "VLLM_K31_MM_EXACT_TOKENS: %s has no align helper; default buffer size",
            cls.__module__,
        )
        return cls(*args, **kwargs)
    orig = mod.align
    mod.align = lambda x, _a: x
    try:
        buf = cls(*args, **kwargs)
    finally:
        mod.align = orig
    logger.info_once(
        "VLLM_K31_MM_EXACT_TOKENS: NVFP4 MegaMoE symm buffer for %d tokens per rank "
        "(%.3f GiB, ring %d tokens)",
        buf.num_max_tokens_per_rank,
        buf.buffer.nbytes / 2**30,
        buf.l1_acts.shape[0],
    )
    return buf


# --- end -------------------------------------------------------------

# --- K31_MM_WSF ----------------------------------------------------
# Opt-in K31_MM_WSF=e8m0|e4 (E8M0 0bd7ce3d54 / 3584cb2f71): keep the NVFP4 MegaMoE
# routed-weight block scales compressed in HBM. Unset (or 0) = the int32 E4M3 words as
# before. Their int-19 (d348ea2c54) made e4 the default on decode-style envs; here it
# stays opt-in (their R2 decode env sets K31_MM_WSF=e4 explicitly).
_K31_MM_WSF_MODES = {"": 0, "0": 0, "e8m0": 1, "1": 1, "e4": 2, "2": 2}
_K31_MM_WSF_NAMES = {1: "e8m0", 2: "e4"}


def _k31_mm_wsf_mode() -> int:
    """K31_MM_WSF: store the NVFP4 routed-weight block scales compressed.

    ``e8m0`` (1): one int16 per (row, K64) = two E8M0 codes (g32); ``e4`` (2): one
    uint8 = two 4-bit E4M3 exponent fields. Lossless only when every g16 scale pair
    of a K32 group is equal and every scale byte is a non-negative power of two or
    zero (byte & 0x87 == 0); the load fails loudly otherwise. The patched NVFP4
    MegaMoE header (DG_K31_WSF, defined by the patched DeepGEMM host from the scale
    dtype; cmake/patches/deepgemm_nvfp4_mega_moe_wsf_k31.patch) re-expands the codes
    to the identical E4M3 words before UTCCP, so the kernel output is bitwise
    unchanged; HBM weight-scale bytes drop 1/8 -> 1/16 (-5.6% routed bytes) resp.
    1/32 (-8.3%) of the packed FP4 weight bytes.
    """
    v = os.environ.get("K31_MM_WSF", "").strip().lower()
    if v not in _K31_MM_WSF_MODES:
        raise ValueError(f"K31_MM_WSF={v!r}: expected e8m0, e4 or 0")
    return _K31_MM_WSF_MODES[v]


def _k31_compress_wsf(sf: torch.Tensor, mode: int) -> torch.Tensor:
    """[E, MN, K64] int32 MN-major E4M3 g16 words -> the same layout in int16 (mode 1)
    or uint8 (mode 2). Raises if any word is not exactly representable."""
    assert sf.dtype == torch.int32 and sf.dim() == 3 and sf.stride(1) == 1, (
        sf.dtype,
        sf.shape,
        sf.stride(),
    )
    e, mn, k64 = sf.shape
    # Byte j of a word = the E4M3 scale of g16 group j of that K64 (little endian).
    b = sf.transpose(1, 2).contiguous().view(torch.uint8).view(e, k64, mn, 4)
    bad = int(
        ((b & 0x87) != 0).sum()
        + (b[..., 0] != b[..., 1]).sum()
        + (b[..., 2] != b[..., 3]).sum()
    )
    if bad:
        raise ValueError(
            f"K31_MM_WSF: {bad} weight-scale bytes are not E8M0-g32 representable "
            "(unset K31_MM_WSF for this checkpoint)"
        )
    k0, k1 = b[..., 0] >> 3, b[..., 2] >> 3
    if mode == 1:
        out = torch.stack((k0 + 120, k1 + 120), -1).contiguous().view(torch.int16)
        out = out.view(e, k64, mn)
    else:
        out = (k0 | (k1 << 4)).contiguous()
    return out.transpose(1, 2)


def _k31_expand_wsf(c: torch.Tensor, mode: int) -> torch.Tensor:
    """Inverse of _k31_compress_wsf (the header's re-expansion, on the host): the
    int32 words in the same [E, MN, K64] MN-major layout."""
    e, mn, k64 = c.shape
    t = c.transpose(1, 2).contiguous()
    if mode == 1:
        codes = t.view(torch.uint8).view(e, k64, mn, 2).to(torch.int32)
        k0, k1 = codes[..., 0] - 120, codes[..., 1] - 120
    else:
        u = t.view(torch.uint8).to(torch.int32)
        k0, k1 = u & 0xF, u >> 4
    b0, b1 = k0 << 3, k1 << 3
    words = b0 | (b0 << 8) | (b1 << 16) | (b1 << 24)
    return words.contiguous().transpose(1, 2)


@functools.cache
def _k31_wsf_supported() -> str | None:
    """None if the loaded DeepGEMM host and NVFP4 MegaMoE header carry the WSF patch,
    else the reason. K31_MM_WSF_SKIP_CHECK=1 skips the probe."""
    if os.environ.get("K31_MM_WSF_SKIP_CHECK", "0") == "1":
        return None
    import glob

    from vllm.utils.deep_gemm import _import_deep_gemm

    root = os.path.dirname(_import_deep_gemm().__file__)
    hdr = os.path.join(
        root, "include", "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(hdr) as f:
            if "k31_wsf_expand" not in f.read():
                return f"header {hdr} has no DG_K31_WSF path"
    except OSError as e:
        return f"cannot read {hdr}: {e}"
    sos = glob.glob(os.path.join(root, "_C*.so"))
    for so in sos:
        with open(so, "rb") as f:
            if b"#define DG_K31_WSF" in f.read():
                return None
    return f"DeepGEMM host extension {sos or root} lacks the DG_K31_WSF host patch"


@functools.cache
def _k31_has_striped_header() -> bool:
    from vllm.utils.deep_gemm import _import_deep_gemm

    root = os.path.dirname(_import_deep_gemm().__file__)
    path = os.path.join(
        root, "include", "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K31_EP48_E4_V1" in f.read()
    except OSError:
        return False


# --- end ------------------------------------------------------------


# --- K31_K9E ------------------------------------------------------
# K9e's NVFP4 MegaMoE prefill path DEFAULT ON for
# prefill pools. A prefill pool is recognised by its K9c tile env
# (DG_NVFP4_MOE_BLOCK_K=256 and DG_NVFP4_MOE_BLOCK_M=240, which the prefill recipe sets
# next to K31P_POOL_ROLE=prefill); it then gets K9b packed FP4 stages + batched SF pulls
# + K9d's warp-specialised epilogue (DG_K9D_QWG=1, 384 epilogue threads), which the
# DeepGEMM host (cmake/patches/deepgemm_nvfp4_mega_moe_k9_k31.patch) runs on the K9
# header sm100_nvfp4_mega_moe_k9.cuh with K9e's 2-deep dispatch pull and the PF-MOE lead
# schedule. Each knob only fills a value the env leaves unset. Bitwise vs the default
# header; real EP16 -21 / -41 / -70 us per launch at T = 2048 / 4096 / 8192 (~-1.9 /
# -6.5 ms per 2048 / 8192-token DEP16 prefill step). Decode pools (no such tile env)
# are untouched. K31_K9E=0 leaves the env exactly as given.
_K31_K9E_DEFAULTS = (
    ("DG_K9B_PACKED", "1"),
    ("DG_NVFP4_MOE_BATCHED_SF_PULLS", "1"),
    ("DG_K9D_QWG", "1"),
    ("DG_K9_EPI_THREADS", "384"),
)
_K31_K9E_KNOBS = ("DG_K9B_PACKED", "DG_K9D_QWG", "DG_K9_EPI_THREADS", "DG_K31_K9_HEADER")
_K31_K9E_SET: list[str] = []


def _k31_k9e_env() -> None:
    """Fill the K9e prefill knobs (see the block comment). Runs once, at import."""
    if os.environ.get("K31_K9E", "1").strip().lower() in ("0", "off", "none"):
        return
    if (
        os.environ.get("DG_NVFP4_MOE_BLOCK_K") != "256"
        or os.environ.get("DG_NVFP4_MOE_BLOCK_M") != "240"
    ):
        return
    if os.environ.get("K31_MM_WSF", "").strip().lower() not in ("", "0"):
        # K9 header + compressed weight scales (K31_MM_WSF) was never run by the reference tree
        # (its _k31_prefill_env kept WSF off on prefill envs): keep the K9 header off
        # and let _k31_k9e_check() refuse explicit K9 knobs combined with WSF.
        logger.warning(
            "K31_K9E: K31_MM_WSF=%s is set; the K9 prefill header is untested with "
            "compressed weight scales, so the K9e knobs are NOT defaulted (default "
            "NVFP4 MegaMoE header runs). Unset K31_MM_WSF on prefill pools to get K9e.",
            os.environ["K31_MM_WSF"],
        )
        return
    for k, v in _K31_K9E_DEFAULTS:
        if k not in os.environ:
            os.environ[k] = v
            _K31_K9E_SET.append(f"{k}={v}")


# at import: before any DeepGEMM host call (buffer sizing / JIT) in this process reads
# the DG_* knobs
_k31_k9e_env()


@functools.cache
def _k31_k9e_check() -> None:
    """Log the K9 prefill env once; warn when DeepGEMM lacks the K9 patch (its host
    then ignores the knobs and runs the default header: same outputs, no speedup)."""
    active = [k for k in _K31_K9E_KNOBS if os.environ.get(k, "0") not in ("", "0")]
    if not active:
        return
    if _k31_mm_wsf_mode():
        # untested combination (see _k31_k9e_env): the host would compile the K9 header
        # with DG_K31_WSF and compressed scale tensors, which the reference tree never ran.
        raise RuntimeError(
            f"K31_MM_WSF={os.environ.get('K31_MM_WSF')} cannot be combined with the "
            f"K9 NVFP4 MegaMoE prefill header ({' '.join(active)}): this combination "
            "is untested. Unset K31_MM_WSF (prefill pools) or the K9 knobs."
        )
    logger.info(
        "K31_K9E: NVFP4 MegaMoE K9 prefill env %s (defaulted: %s)",
        " ".join(f"{k}={os.environ[k]}" for k in active),
        " ".join(_K31_K9E_SET) or "nothing",
    )
    import glob

    from vllm.utils.deep_gemm import _import_deep_gemm

    root = os.path.dirname(_import_deep_gemm().__file__)
    hdr = os.path.join(
        root, "include", "deep_gemm", "impls", "sm100_nvfp4_mega_moe_k9.cuh"
    )
    ok = os.path.exists(hdr)
    if ok:
        ok = False
        for so in glob.glob(os.path.join(root, "_C*.so")):
            with open(so, "rb") as f:
                if b"sm100_nvfp4_mega_moe_k9.cuh" in f.read():
                    ok = True
                    break
    if not ok:
        logger.warning(
            "K31_K9E: DeepGEMM at %s lacks the K9 prefill patch "
            "(deepgemm_nvfp4_mega_moe_k9_k31.patch, VLLM_K31_NVFP4_SITU_PATCH build): "
            "%s are ignored and the default NVFP4 MegaMoE header runs",
            root,
            " ".join(active),
        )


# --- end -----------------------------------------------------------


def _k31_situ_header() -> bool:
    """Whether the loaded DeepGEMM has the Kimi K3 NVFP4 MegaMoE header (K31_NVFP4_SITU_HEADER=1 / =0 overrides)."""
    env = os.environ.get("K31_NVFP4_SITU_HEADER")
    if env is not None:
        return env == "1"
    from vllm.model_executor.layers.fused_moe import k31_predispatch

    return k31_predispatch.header_supports_situ()


@dataclass(frozen=True, slots=True)
class MegaMoEActivation:
    """Activation fused into the MegaMoE L1 epilogue.

    `swiglu` computes `gate * sigmoid(alpha * gate) * (up + beta)` after
    clamping gate from above and up symmetrically to `clamp`; this covers
    plain, DeepSeek-V4 (`clamp`) and GPT-OSS style (`alpha`/`beta`)
    experts. `situ` is Kimi K3's SiTU with gate tanh scale `alpha` and
    linear tanh scale `beta`; `beta=0` leaves the linear branch unscaled.
    `relu2` is the non-gated `relu(x)²`: L1 has `intermediate_size` rows.
    """

    name: Literal["swiglu", "situ", "relu2"] = "swiglu"
    clamp: float | None = None
    alpha: float = 1.0
    beta: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in ("swiglu", "situ", "relu2"):
            raise ValueError(f"Unsupported MegaMoE activation {self.name!r}.")
        if not (math.isfinite(self.alpha) and math.isfinite(self.beta)):
            raise ValueError(f"MegaMoE activation scales must be finite: {self}.")
        if self.clamp is not None and not self.clamp >= 0:
            raise ValueError(f"MegaMoE activation clamp must be >= 0: {self}.")
        if self.name == "situ" and (
            self.clamp is not None or self.alpha <= 0 or self.beta < 0
        ):
            raise ValueError(
                "SiTU takes no clamp, a positive alpha and a non-negative beta; "
                f"got {self}."
            )
        if self.name == "relu2" and (
            self.clamp is not None or self.alpha != 1.0 or self.beta != 0.0
        ):
            raise ValueError(f"ReLU² takes no clamp, alpha or beta; got {self}.")

    @property
    def is_gated(self) -> bool:
        """L1 holds interleaved gate and up rows."""
        return self.name != "relu2"

    def kernel_kwargs(self) -> dict[str, Any]:
        # Defaults stay implicit so DeepGEMM builds without alpha/beta still work.
        kwargs: dict[str, Any] = {"activation_clamp": self.clamp}
        if self.name != "swiglu":
            kwargs["activation"] = self.name
        if self.alpha != 1.0:
            kwargs["activation_alpha"] = self.alpha
        if self.beta != 0.0:
            kwargs["activation_beta"] = self.beta
        return kwargs


@dataclass(frozen=True, slots=True)
class MegaMoEWeightSpec:
    """Storage of one MegaMoE weight in the kernel layout."""

    dtype: torch.dtype
    # Weight values packed per storage element along K (2 for FP4).
    values_per_element: int = 1
    # K values per block scale; None for unscaled weights.
    scale_group_k: int | None = None
    # Block scale dtype: UE8M0 (MX), E4M3 (NVFP4) or FP32 (block FP8, SM90).
    scale_dtype: torch.dtype | None = None

    @property
    def has_global_scale(self) -> bool:
        """E4M3 block scales pair with an FP32 per-tensor scale."""
        return self.scale_dtype == torch.float8_e4m3fn


_MXFP4_WEIGHT = MegaMoEWeightSpec(
    torch.int8,
    values_per_element=2,
    scale_group_k=32,
    scale_dtype=torch.float8_e8m0fnu,
)
_MXFP8_WEIGHT = MegaMoEWeightSpec(
    torch.float8_e4m3fn, scale_group_k=32, scale_dtype=torch.float8_e8m0fnu
)
_NVFP4_WEIGHT = MegaMoEWeightSpec(
    torch.int8,
    values_per_element=2,
    scale_group_k=16,
    scale_dtype=torch.float8_e4m3fn,
)
_BF16_WEIGHT = MegaMoEWeightSpec(torch.bfloat16)
_FP8_BLOCK_WEIGHT = MegaMoEWeightSpec(
    torch.float8_e4m3fn, scale_group_k=128, scale_dtype=torch.float32
)


@dataclass(frozen=True, slots=True)
class MegaMoEWeightFormat:
    """One routed-expert precision of the MegaMoE feature matrix."""

    name: str
    # DeepGEMM MMA tag; it also keys the symmetric-buffer layout.
    mma_type: str
    kernel: str
    routed: MegaMoEWeightSpec
    # Precisions a shared expert may have to run inside the same launch.
    shared: tuple[MegaMoEWeightSpec, ...]
    # Quantization of the dispatched hidden states; None dispatches BF16.
    hidden_quant: QuantKey | None
    activations: frozenset[str]
    # SM90 kernel: FP32 1x128 activation scales; it always takes
    # `num_tokens_for_block_m`.
    sm90: bool = False

    @property
    def uses_nvfp4_api(self) -> bool:
        """`nvfp4_mega_moe` has its own symmetric buffer, BLOCK_M and scales."""
        return self.kernel == "nvfp4_mega_moe"


MEGA_MOE_MXFP4 = MegaMoEWeightFormat(
    name="mxfp4",
    mma_type="fp8xfp4",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP4_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ", "relu2"}),
)
MEGA_MOE_MXFP8 = MegaMoEWeightFormat(
    name="mxfp8",
    mma_type="fp8xfp8",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP8_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ", "relu2"}),
)
MEGA_MOE_NVFP4 = MegaMoEWeightFormat(
    name="nvfp4",
    mma_type="nvfp4",
    kernel="nvfp4_mega_moe",
    routed=_NVFP4_WEIGHT,
    shared=(_MXFP8_WEIGHT, _BF16_WEIGHT),
    hidden_quant=kNvfp4DynamicToken,
    # SiTU comes from the patched NVFP4 MegaMoE header (build option VLLM_K31_NVFP4_SITU_PATCH, see _k31_situ_header).
    activations=frozenset({"swiglu", "situ"}),
)
MEGA_MOE_BF16 = MegaMoEWeightFormat(
    name="bf16",
    mma_type="bf16xbf16",
    kernel="bf16_mega_moe",
    routed=_BF16_WEIGHT,
    shared=(_BF16_WEIGHT,),
    hidden_quant=None,
    activations=frozenset({"swiglu"}),
)
MEGA_MOE_WEIGHT_FORMATS = {
    fmt.name: fmt
    for fmt in (MEGA_MOE_MXFP4, MEGA_MOE_MXFP8, MEGA_MOE_NVFP4, MEGA_MOE_BF16)
}
MEGA_MOE_MXFP4_SM90 = replace(
    MEGA_MOE_MXFP4,
    hidden_quant=QuantKey(
        FP8_DTYPE,
        ScaleDesc(torch.float32, False, GroupShape(1, 128)),
        symmetric=True,
    ),
    activations=frozenset({"swiglu"}),
    sm90=True,
)
# Block-FP8 routed and shared experts on SM90, lossless (no MXFP8 requant).
MEGA_MOE_FP8_BLOCK_SM90 = replace(
    MEGA_MOE_MXFP4_SM90,
    name="fp8_block_sm90",
    mma_type="fp8xfp8",
    routed=_FP8_BLOCK_WEIGHT,
    shared=(_FP8_BLOCK_WEIGHT,),
)


@dataclass(frozen=True)
class MegaMoEStagedInputs:
    """The symmetric buffer's input views for one launch, for a caller that
    writes them itself in `prepare_megamoe_inputs`' layout and then calls
    `forward(..., prestaged=True)`.

    `x`: FP8 rows; `x_sf`: their UE8M0 scales per 32 columns, four packed
    per int32 per 128 columns; `topk_idx`: int64 expert ids, -1 for rows in
    `is_padding`; `topk_weights`: fp32 weights, 0 for those rows.
    """

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    is_padding: torch.Tensor | None


_DEP_DECODE_BLOCK_M_DONE = False


def _dep_decode_block_m(
    vllm_config: VllmConfig, weight_format: MegaMoEWeightFormat
) -> None:
    """NVFP4 MegaMoE BLOCK_M 128 on every rank of a DEP decode instance.

    DeepGEMM's host picks the NVFP4 MegaMoE BLOCK_M per launch from the mean tokens
    per expert, but under DEP every rank waits for the busiest one, whose hot experts
    spill into a second M block. One fixed BLOCK_M of 128 on every rank was never slower
    on a DEP28 decode step (up to about 1 ms per step faster) and is bitwise the same
    (row results do not depend on the M tiling). Applies once per process, before any
    DeepGEMM call reads the knob, when the instance is a P/D decode pool (kv_consumer,
    or VLLM_PD_ROLE=decode) with DEP MoE (attention TP 1, data parallel > 1)
    and the environment sets no MegaMoE tile itself (DG_NVFP4_MOE_BLOCK_M /
    DG_NVFP4_MOE_BLOCK_K win).
    """
    global _DEP_DECODE_BLOCK_M_DONE
    if _DEP_DECODE_BLOCK_M_DONE:
        return
    _DEP_DECODE_BLOCK_M_DONE = True
    if not weight_format.uses_nvfp4_api:
        return
    if any(k in os.environ for k in ("DG_NVFP4_MOE_BLOCK_M", "DG_NVFP4_MOE_BLOCK_K")):
        return
    from vllm.k31_served_defaults import pd_role

    parallel = vllm_config.parallel_config
    if (
        pd_role(vllm_config) != "decode"
        or parallel.tensor_parallel_size != 1
        or parallel.data_parallel_size <= 1
    ):
        return
    os.environ["DG_NVFP4_MOE_BLOCK_M"] = "128"
    global _DEP_DECODE_BM192_FROM
    _DEP_DECODE_BM192_FROM = _k31_bm192_from()
    logger.info(
        "DEP decode (TP 1, DP %d): NVFP4 MegaMoE BLOCK_M 128 on every rank%s",
        parallel.data_parallel_size,
        f" (192 at >= {_DEP_DECODE_BM192_FROM} tokens per rank, K31_MM_BM192_FROM)"
        if _DEP_DECODE_BM192_FROM
        else "",
    )


# K31_MM_BM192_FROM=<T> (opt-in, default off; DEP decode pools under the
# BLOCK_M 128 default above): launches with T or more tokens per rank run BLOCK_M 192
# (megamoe_bm192: DEP32 in-step A-B-A b14 / T84 -1.6 us per call, b8 / T48
# +6.1 -> T = 84; 1 GPU T96 -0.3, T192 -8.2 us). Bitwise (row results do not depend on
# the M tiling). The DeepGEMM host reads DG_NVFP4_MOE_BLOCK_M at every launch (a CUDA
# graph keeps the tile of its capture), so the knob is set per launch from a token
# count every DP rank shares: the CUDA graph size (all ranks padded to it), or for an
# eager step the largest count over the DP ranks, never per-rank counts (no per-rank
# tile mixing).
_DEP_DECODE_BM192_FROM = 0


def _k31_bm192_from() -> int:
    v = os.environ.get("K31_MM_BM192_FROM", "").strip().lower()
    if v in ("", "0", "off", "none"):
        return 0
    return int(v)


def _k31_dep_decode_block_m(num_tokens: int) -> None:
    """Per launch (K31_MM_BM192_FROM): DG_NVFP4_MOE_BLOCK_M 192 at >= the threshold, else
    128, from a DP-agreed token count."""
    if not _DEP_DECODE_BM192_FROM:
        return
    tokens = num_tokens
    if is_forward_context_available():
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is not None:
            tokens = int(dp_metadata.num_tokens_across_dp_cpu.max())
    os.environ["DG_NVFP4_MOE_BLOCK_M"] = (
        "192" if tokens >= _DEP_DECODE_BM192_FROM else "128"
    )


def check_deep_gemm_mega_moe_supported(
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    weight_format: MegaMoEWeightFormat,
    activation: MegaMoEActivation | None = None,
) -> None:
    """Raise unless DeepGEMM MegaMoE can run on `device` with these shapes.

    Raises:
        NotImplementedError: If the device architecture is unsupported.
        ValueError: If the shapes are unsupported.

    """
    device_id = device.index or 0
    if current_platform.is_device_capability(90, device_id=device_id):
        if not (weight_format.sm90 or weight_format == MEGA_MOE_MXFP4):
            raise NotImplementedError(
                "DeepGEMM MegaMoE on SM90 supports MXFP4 and block-FP8 experts "
                f"only, not {weight_format.name}."
            )
    elif not current_platform.is_device_capability_family(100, device_id=device_id):
        raise NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")
    elif weight_format.sm90:
        raise NotImplementedError(f"{weight_format.name} requires SM90 GPUs.")
    if (
        weight_format.uses_nvfp4_api
        and activation is not None
        and activation.name != "situ"
        and _k31_situ_header()
    ):
        raise NotImplementedError(
            "This DeepGEMM build computes SiTU in the NVFP4 MegaMoE epilogue "
            f"(VLLM_K31_NVFP4_SITU_PATCH), not {activation.name!r}."
        )
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            "DeepGEMM MegaMoE requires hidden and intermediate sizes "
            "to be multiples of 128."
        )
    if (
        activation is not None
        and activation.name == "relu2"
        and (
            hidden_size % 256 != 0
            or intermediate_size % 256 != 0
            or intermediate_size > 8192
        )
    ):
        raise ValueError(
            "DeepGEMM ReLU² MegaMoE requires hidden and intermediate sizes "
            "to be multiples of 256 and the intermediate size to be at most 8192."
        )


def _linear_weight_scale(linear: nn.Module) -> torch.Tensor | None:
    scale = getattr(linear, "weight_scale", None)
    return getattr(linear, "weight_scale_inv", None) if scale is None else scale


def _matches_weight_spec(linear: nn.Module, spec: MegaMoEWeightSpec) -> bool:
    """Whether a checkpoint linear can be written into a `spec` weight."""
    weight, scale = linear.weight, _linear_weight_scale(linear)
    if weight.dtype != spec.dtype or weight.dim() != 2:
        return False
    if spec.scale_group_k is None:
        return scale is None
    if scale is None or scale.dim() != 2:
        return False
    (rows, cols), (scale_rows, scale_cols) = weight.shape, scale.shape
    scale_dtypes = {spec.scale_dtype}
    if spec.scale_dtype == torch.float8_e8m0fnu:
        scale_dtypes.add(torch.uint8)
    return (
        scale.dtype in scale_dtypes
        and rows % scale_rows == 0
        and cols % scale_cols == 0
        and (cols // scale_cols) % spec.scale_group_k == 0
    )


class DeepGemmMegaMoEExperts(nn.Module):
    """Routed experts, and optionally the shared expert, as one MegaMoE launch.

    Parameters are registered in the kernel layout and every checkpoint shard is
    written straight into it, so the weights and block scales need no post-load
    transform, except the SM90 requantization of a fused FP8 shared expert
    and the SM90 layout of FP32 block scales.
    Whether the shared expert runs inside the launch is decided here, before
    any weight loads; a fused layer owns the shared-expert weights and the
    caller drops its shared MLP.

    NVFP4 experts also take per-expert `weight_scale_2` (`w1` and `w3`
    must match: one L1 scale per expert) and `w2` `input_scale`; the kernel
    quantizes every L2 input with the max of the latter over all experts. Each
    lands in its own checkpoint slot; `process_weights_after_loading` checks
    and combines them. Dispatch uses per-token scales, so `w1`/`w3`
    `input_scale` are not loaded.

    Args:
        num_experts: Physical experts across EP ranks, redundant included.
        activation: Activation fused into the L1 epilogue.
        weight_format: Routed-expert precision, a row of the feature matrix.
        shared_experts: Shared MLP to fuse if it is unsharded and in one of
            the `weight_format.shared` precisions; `None` never fuses.
        max_num_tokens: Most tokens one rank passes to `forward`; the
            symmetric buffer is sized for it. Defaults to
            `max_num_batched_tokens`. A caller that hands this layer only its
            sequence-parallel shard of the batch can pass the shard size.
        l2_input_scale: Fixed `w2` `input_scale` that replaces the
            checkpoint's, for QAT recipes that quantize the L2 input with a
            constant scale.
        post_expert_norm_eps: Turns on the post-expert norm
            `rms_norm(y) * post_expert_norm_scale[e]` of every route before
            the weighted top-k sum. `post_expert_norm_scale` is FP32
            `[num_local_experts, hidden_size]`, moved by EPLB and loaded from
            the `[num_logical_experts, hidden_size]` checkpoint tensor. A
            fused shared expert is normalized too, with
            `shared_post_expert_norm_scale` `[hidden_size]`: the row after the
            routed ones in the kernel's table, which EPLB does not move.

    """

    _symm_buffers: ClassVar[dict[tuple, Any]] = {}
    _synchronized_ep_groups: ClassVar[set[tuple[int, int]]] = set()

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        num_local_experts: int,
        experts_start_idx: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation: MegaMoEActivation,
        weight_format: MegaMoEWeightFormat,
        shared_experts: nn.Module | None = None,
        num_logical_experts: int | None = None,
        fast_math: bool = True,
        max_num_tokens: int | None = None,
        l2_input_scale: float | None = None,
        post_expert_norm_eps: float | None = None,
        prefix: str = "",
    ):
        super().__init__()
        nvfp4_situ = weight_format.uses_nvfp4_api and activation.name == "situ"
        if nvfp4_situ:
            _k31_m1_wide_auto(get_ep_group().world_size)
        _dep_decode_block_m(vllm_config, weight_format)
        if nvfp4_situ:
            _k31_k9e_check()  # K9 header check
        device = torch.get_default_device()
        if device.type != current_platform.device_type:  # meta under ipc_cache
            device = torch.device(
                current_platform.device_type, torch.accelerator.current_device_index()
            )
        check_deep_gemm_mega_moe_supported(
            device, hidden_size, intermediate_size, weight_format, activation
        )
        if weight_format == MEGA_MOE_MXFP4 and current_platform.is_device_capability(
            90, device_id=device.index or 0
        ):
            weight_format = MEGA_MOE_MXFP4_SM90
        if activation.name not in weight_format.activations:
            raise NotImplementedError(
                f"DeepGEMM MegaMoE {weight_format.name} experts support "
                f"{sorted(weight_format.activations)}, not {activation.name!r}."
            )

        self.prefix = prefix
        self.capture_fn: Callable[[torch.Tensor], None] | None = None
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.experts_start_idx = experts_start_idx
        self.experts_end_idx = experts_start_idx + num_local_experts
        self.num_logical_experts = (
            num_logical_experts if num_logical_experts is not None else num_experts
        )
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = (
            max_num_tokens
            if max_num_tokens is not None
            else vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.weight_format = weight_format
        self.activation = activation
        self.fast_math = fast_math
        self.l2_input_scale = l2_input_scale
        self.post_expert_norm_eps = post_expert_norm_eps
        if post_expert_norm_eps is not None and (
            weight_format.kernel != "fp8_fp4_mega_moe" or weight_format.sm90
        ):
            raise NotImplementedError(
                "The MegaMoE post-expert norm runs in the SM100 fp8_fp4_mega_moe "
                f"kernel only, not with {weight_format.name} experts."
            )
        self._kernel_kwargs = activation.kernel_kwargs()
        self._block_m_from_mean_tokens = self._kernel_takes_block_m_hint()
        if nvfp4_situ:
            # A DeepGEMM built with VLLM_K31_NVFP4_SITU_PATCH=ON computes SiTU (scales activation_alpha /
            # activation_beta) in the NVFP4 MegaMoE epilogue of its 'swiglu' launch.
            if not _k31_situ_header():
                raise NotImplementedError(
                    "NVFP4 MegaMoE SiTU needs the patched DeepGEMM header (VLLM_K31_NVFP4_SITU_PATCH)."
                )
            self._kernel_kwargs.pop("activation", None)
        self.eplb_state = EplbLayerState()
        # Routed weights split over the GPU's locality domains (`localize_weights`)
        self.localized = False
        # Max of w2_input_scale, set after loading.
        self.l2_activation_scale = 1.0
        # NVFP4 (patched header; K31_NVFP4_CKPT_SCALES=0 for per-token dispatch scales): the checkpoint's scales as
        # they are. The dispatch quantizes every token with the static w1/w3 `input_scale` (one value shared by all
        # experts: their max, as vLLM's FlashInfer NVFP4 MoE does), and each expert quantizes its intermediate with
        # its own `w2.input_scale`.
        self.ckpt_scales = (
            nvfp4_situ and os.environ.get("K31_NVFP4_CKPT_SCALES", "1") == "1"
        )
        # Max of w13_input_scale over all logical experts, set after loading.
        self.x_static_scale: float | None = None
        # Shared-expert shards whose weight / scale loaded since the last SM90
        # requantization.
        self._new_shared_weights: set[str] = set()
        self._new_shared_scales: set[str] = set()

        self.num_shared_experts, self.shared_spec = self._fusable_shared_experts(
            shared_experts
        )
        # The FP8 kernel reads BF16 shared-expert inputs from the caller.
        self._shared_takes_x_bf16 = (
            self.shared_spec is not None
            and self.shared_spec.scale_group_k is None
            and weight_format.kernel == "fp8_fp4_mega_moe"
        )
        self._create_weights()
        for name, param in self.named_parameters(recurse=False):
            shared = name.startswith("shared_")
            if name == "post_expert_norm_scale":
                set_weight_attrs(
                    param, {"weight_loader": self.post_expert_norm_scale_loader}
                )
                continue
            if name == "shared_post_expert_norm_scale":
                continue
            loader = self.shared_weight_loader if shared else self.weight_loader
            set_weight_attrs(param, {"weight_loader": loader})
            if not shared and name.endswith("weight_scale"):
                param.quant_method = "block"

        # Register in the static forward context so the custom-op wrapper
        # can look up this module by name from within a torch.compile graph.
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def has_fused_shared_experts(self) -> bool:
        return self.num_shared_experts > 0

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """How many shared experts the launch fuses, and in which precision."""
        if shared_experts is None:
            return 0, None
        gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
        hidden, inter = self.hidden_size, self.intermediate_size
        shared_size = down.weight.shape[-1]
        spec = next(
            (
                spec
                for spec in self.weight_format.shared
                if all(_matches_weight_spec(lin, spec) for lin in (gate_up, down))
            ),
            None,
        )
        if (
            tuple(gate_up.weight.shape) != (2 * shared_size, hidden)
            or tuple(down.weight.shape) != (hidden, shared_size)
            or shared_size % inter
        ):
            reason = (
                f"needs an unsharded shared MLP over hidden size {hidden} with a "
                f"multiple of {inter} intermediate; got {tuple(gate_up.weight.shape)}"
                f" and {tuple(down.weight.shape)}"
            )
        elif spec is None:
            scale = _linear_weight_scale(gate_up)
            supported = ", ".join(
                f"{s.dtype}{' with 1x32 UE8M0 scales' if s.scale_group_k else ''}"
                for s in self.weight_format.shared
            )
            reason = (
                f"{self.weight_format.name} experts fuse {supported} shared "
                f"experts; got weight {gate_up.weight.dtype} and scale "
                f"{None if scale is None else (tuple(scale.shape), scale.dtype)}"
            )
        elif not self._kernel_fuses_shared_experts(spec):
            reason = (
                "the installed DeepGEMM Python API is older than the vLLM source. "
                "Rebuild the vendored _deep_gemm_C extension to enable it"
            )
        else:
            return shared_size // inter, spec
        logger.warning_once("Disabling MegaMoE shared-expert fusion: %s.", reason)
        return 0, None

    def _kernel_fuses_shared_experts(self, spec: MegaMoEWeightSpec) -> bool:
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        buffer_api = "get_symm_buffer_for_mega_moe"
        block_m_api = "get_block_m_for_mega_moe"
        if fmt.uses_nvfp4_api:
            buffer_api = "NVFP4SymmBuffer"
            block_m_api = "get_block_m_for_nvfp4_mega_moe"
        try:
            api = {
                *signature(getattr(deep_gemm, buffer_api)).parameters,
                *signature(getattr(deep_gemm, fmt.kernel)).parameters,
            }
        except (AttributeError, TypeError, ValueError):
            return False
        required = {"num_shared_experts", "shared_l1_weights", "shared_l2_weights"}
        if spec.scale_group_k is None and fmt.kernel == "fp8_fp4_mega_moe":
            required |= {"shared_dtype", "x_bf16"}
        # Scaled shared inputs are laid out by the runtime BLOCK_M.
        return required <= api and (
            spec.scale_group_k is None or hasattr(deep_gemm, block_m_api)
        )

    def _kernel_takes_block_m_hint(self) -> bool:
        """Whether the kernel takes `num_tokens_for_block_m`.

        The SM90 kernel always does. In DeepGEMM builds from before the SM100
        kernels took it, `fp8_fp4_mega_moe` accepts it but asserts SM90, and
        `bf16_mega_moe` (which gained it with the SM100 kernels) lacks it, so
        check `bf16_mega_moe` as well as the format's kernel.
        """
        if self.weight_format.sm90:
            return True
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        apis = ("bf16_mega_moe", self.weight_format.kernel)
        try:
            params = [signature(getattr(deep_gemm, api)).parameters for api in apis]
        except (AttributeError, TypeError, ValueError):
            return False
        return all("num_tokens_for_block_m" in p for p in params)

    def _create_weights(self) -> None:
        """Register the routed and fused shared-expert parameters.

        Routed parameters are indexed by local expert on dim 0, which EPLB moves,
        except `w13_weight_scale_2`, `(2, e)` so its w1 row is the kernel's
        contiguous L1 alpha, and `w2_input_scale`, indexed by logical expert on
        every rank and not moved.
        """
        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        fmt = self.weight_format
        l1_rows = 2 * i if self.activation.is_gated else i
        self._register_weight("w13", (e, l1_rows, h), fmt.routed)
        self._register_weight("w2", (e, h, i), fmt.routed)
        if fmt.routed.has_global_scale:
            # Checkpoint scales: w1 and w3 per local expert, w2 per local expert,
            # and the w2 input scale of every logical expert, so all ranks agree
            # on the L2 activation scale and EPLB can move experts.
            l2_dummy = self.l2_input_scale or 1.0
            for name, shape, dummy in (
                ("w13_weight_scale_2", (2, e), 1e-3),
                ("w2_weight_scale_2", (e,), 1e-3),
                ("w2_input_scale", (self.num_logical_experts,), l2_dummy),
            ):
                scale = nn.Parameter(
                    torch.zeros(shape, dtype=torch.float32), requires_grad=False
                )
                # Dummy loads keep the scales positive, w1 and w3 equal and the
                # L2 scale at `l2_input_scale` (else 1), so graphs capture it.
                set_weight_attrs(scale, {"dummy_weight_value": dummy})
                self.register_parameter(name, scale)
            if self.ckpt_scales:
                # w1 and w3 input scales of every logical expert on every rank (their
                # max is the dispatch's static scale; dummy loads: unit scales), and
                # w2_input_scale per local slot, which EPLB moves with the experts.
                scale = nn.Parameter(
                    torch.zeros(2, self.num_logical_experts, dtype=torch.float32),
                    requires_grad=False,
                )
                set_weight_attrs(scale, {"dummy_weight_value": 1.0})
                self.register_parameter("w13_input_scale", scale)
                a2 = torch.ones(e, dtype=torch.float32)
                self.register_buffer("_k31_a2_scales", a2, persistent=False)
            # w2 global weight scale times the L2 activation scale, per launch.
            l2_alpha = torch.zeros(e, dtype=torch.float32)
            self.register_buffer("_l2_alpha", l2_alpha, persistent=False)
            if self.ckpt_scales:
                # L1 alphas with the static input scale folded in, per launch.
                l1_alpha = torch.zeros(e, dtype=torch.float32)
                self.register_buffer("_l1_alpha_ckpt", l1_alpha, persistent=False)
        if self.post_expert_norm_eps is not None:
            # The kernel's table: local expert rows, then the fused shared row.
            rows = e + int(self.has_fused_shared_experts)
            table = torch.zeros(rows, h, dtype=torch.float32)
            self.register_parameter(
                "post_expert_norm_scale", nn.Parameter(table[:e], requires_grad=False)
            )
            if self.has_fused_shared_experts:
                shared = nn.Parameter(table[e], requires_grad=False)
                self.register_parameter("shared_post_expert_norm_scale", shared)
        if self.shared_spec is not None:
            # The shared expert has the layout of one routed expert slice.
            s = i * self.num_shared_experts
            shared_l1_rows = 2 * s if self.activation.is_gated else s
            self._register_weight("shared_l1", (shared_l1_rows, h), self.shared_spec)
            self._register_weight("shared_l2", (h, s), self.shared_spec)

    def _register_weight(
        self, name: str, shape: tuple[int, ...], spec: MegaMoEWeightSpec
    ) -> None:
        def register(name: str, data: torch.Tensor) -> None:
            self.register_parameter(name, nn.Parameter(data, requires_grad=False))

        *outer, n, k = shape
        register(
            f"{name}_weight",
            torch.zeros(*outer, n, k // spec.values_per_element, dtype=spec.dtype),
        )
        if spec.scale_dtype == torch.float32:
            # 128x128 block scales, MN-major with a 16-byte aligned MN stride.
            scale = torch.zeros(
                *outer, k // 128, round_up(n // 128, 4), dtype=spec.scale_dtype
            )
            register(f"{name}_weight_scale", scale[..., : n // 128].transpose(-1, -2))
        elif spec.scale_group_k is not None:
            # Block scales, MN-major, four per int32 along K.
            scale_k = k // (4 * spec.scale_group_k)
            scale = torch.zeros(*outer, scale_k, n, dtype=torch.int32)
            register(f"{name}_weight_scale", scale.transpose(-1, -2))
            # Loaders copy the scales as bytes; layerwise reload counts those.
            param = getattr(self, f"{name}_weight_scale")
            param.weight_loader_numel = param.numel() * param.element_size()


    def _k31_refresh_fold_e4(self):
        """Update derived scales without changing graph or EPLB storage."""
        # Populate both projections before updating either captured buffer.
        mirrors = {}
        for key in ("w13", "w2"):
            sf = getattr(self, key + "_weight_scale").detach()
            codes = _k31_compress_wsf(sf, 2)
            if not torch.equal(_k31_expand_wsf(codes, 2), sf):
                raise ValueError("Inexact EP48 fold scale compression")
            name = "_k31_fold_e4_" + key
            old = getattr(self, name, None)
            if old is not None and (
                codes.shape != old.shape or codes.device != old.device
                or codes.stride() != old.stride() or codes.dtype != old.dtype
            ):
                raise ValueError("EP48 fold scale storage changed during reload")
            mirrors[name] = codes
        for name, codes in mirrors.items():
            if hasattr(self, name):
                getattr(self, name).copy_(codes)
            else:
                self.register_buffer(name, codes, persistent=False)

    def _k31_fold_weights(self, name: str, compressed: bool):
        if not compressed:
            return self._kernel_weights(name)
        return getattr(self, name + "_weight"), getattr(self, "_k31_fold_e4_" + name)

    def _kernel_weights(
        self, name: str
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, f"{name}_weight")
        scale = getattr(self, f"{name}_weight_scale", None)
        return weight if scale is None else (weight, scale)

    def localize_weights(self) -> bool:
        """Home each routed weight's N slices in the GPU's locality domains
        (B200: one per die), the domains whose SMs the MegaMoE scheduler gives
        those N clusters, so that every expert streams from die-local memory.

        Outputs are bitwise unchanged. The weights become `(domains, experts,
        N / domains, K)`, which neither reloading nor EPLB handles, so callers
        opt in once loading is done. Returns whether the weights moved.
        """
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        if (
            self.localized
            or not hasattr(deep_gemm, "localize")
            or fmt.uses_nvfp4_api
            or fmt.routed.scale_group_k is None
            or self.shared_spec is not None
            or self.eplb_state.logical_to_physical_map is not None
        ):
            return False
        domains = deep_gemm.get_num_locality_domains()
        if domains < 2 or not deep_gemm.is_localization_available():
            return False
        # The kernel splits N over the domains in whole 2-SM clusters of up to
        # 256 columns each, else runs one domain
        params = [self.w13_weight, self.w2_weight]
        if any(p.shape[-2] % (domains * 2 * 256) for p in params):
            return False
        for param in params:
            param.data = deep_gemm.localize(param.data, dim=-2)
        self.localized = True
        return True

    @property
    def l1_weights(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._kernel_weights("w13")

    @property
    def l2_weights(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._kernel_weights("w2")

    def _map_global_expert_id(self, expert_id: int) -> list[int]:
        """Local slots that logical expert `expert_id` occupies on this rank."""
        physical_ids: list[int] = []
        for p in range(self.experts_start_idx, self.experts_end_idx):
            if p % self.num_logical_experts == expert_id:
                physical_ids.append(p - self.experts_start_idx)
        return physical_ids

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        if self.localized:
            raise RuntimeError(f"{self.prefix}: localized weights cannot be reloaded")
        param_prefix = "w2_" if shard_id == "w2" else "w13_"
        if param_prefix not in weight_name:
            return False if return_success else None
        if weight_name.endswith("input_scale"):
            # Indexed by logical expert on every rank; w13_input_scale
            # (checkpoint scales) has one row per shard.
            dst = param.data
            if shard_id != "w2":
                dst = dst[{"w1": 0, "w3": 1}[shard_id]]
            dst[expert_id].copy_(loaded_weight.reshape(()))
            return True if return_success else None
        local_expert_ids = self._map_global_expert_id(expert_id)
        if not local_expert_ids:
            return False if return_success else None
        is_global_scale = weight_name.endswith("weight_scale_2")
        is_scale = weight_name.endswith("weight_scale")
        if is_scale and getattr(self, "_k31_wsf", 0):
            raise RuntimeError(
                f"{self.prefix}: K31_MM_WSF compressed the routed weight scales "
                "after the first load; weight reloads are not supported with it"
            )
        if self.weight_format == MEGA_MOE_MXFP4_SM90 and not param.is_meta:
            try:
                loaded_weight = self._sm90_fp4_shard(
                    loaded_weight.to(param.device), is_scale
                )
            except AssertionError as e:
                raise ValueError(
                    f"MegaMoE MXFP4 expert {expert_id} {shard_id} ({weight_name}) "
                    f"cannot run on SM90: {e}"
                ) from e
        dst = param.data
        if is_global_scale and shard_id != "w2":
            # One row per shard; row 0 (w1) is the kernel's L1 alpha.
            dst = dst[{"w1": 0, "w3": 1}[shard_id]]
        for local_expert_id in local_expert_ids:
            if is_global_scale:
                dst[local_expert_id].copy_(loaded_weight.reshape(()))
            else:
                self._load_weight(
                    dst[local_expert_id], loaded_weight, shard_id, is_scale
                )
        return True if return_success else None

    def post_expert_norm_scale_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        """Write the rows of the local slots of a `[num_logical_experts,
        hidden_size]` norm scale."""
        expected = (self.num_logical_experts, self.hidden_size)
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(
                f"{self.prefix}: post-expert norm scale shape "
                f"{tuple(loaded_weight.shape)} is not {expected}"
            )
        for expert_id in range(self.num_logical_experts):
            for local_expert_id in self._map_global_expert_id(expert_id):
                param.data[local_expert_id].copy_(loaded_weight[expert_id])

    def _post_expert_norm_kwargs(self) -> dict[str, Any]:
        """Kernel arguments of the post-expert norm; empty when it is off."""
        if self.post_expert_norm_eps is None:
            return {}
        scales = self.post_expert_norm_scale
        if self.has_fused_shared_experts:
            # The table with the shared row, which shares its storage.
            shared = self.shared_post_expert_norm_scale
            assert shared.data_ptr() == scales.data_ptr() + scales.nbytes
            scales = scales.as_strided(
                (len(scales) + 1, scales.shape[1]), scales.stride()
            )
        return {
            "post_expert_norm_scales": scales,
            "post_expert_norm_eps": self.post_expert_norm_eps,
        }

    def process_weights_after_loading(self) -> None:
        """Requantize SM90 shared experts, check the NVFP4 global scales and
        set the L2 activation scale; runs after every load and reload.

        Raises:
            ValueError: If a shared-expert shard's weight or scale loaded
                without the other (SM90), or if an expert's `w1` and `w3`
                `weight_scale_2` differ; the kernel takes one L1 scale per
                expert.

        """
        self._requantize_sm90_shared_experts()
        self._k31_maybe_compress_wsf()
        scales = getattr(self, "w13_weight_scale_2", None)
        if scales is None or scales.is_meta:
            return
        w1_scale, w3_scale = scales
        mismatch = ~torch.isclose(w3_scale, w1_scale, rtol=1e-5, atol=0.0)
        if mismatch.any():
            # A local slot: EPLB may have moved experts since the first load.
            slot = int(mismatch.nonzero()[0])
            raise ValueError(
                f"{self.prefix}: MegaMoE NVFP4 local expert slot {slot}: "
                f"w1 weight_scale_2 "
                f"{float(w1_scale[slot])} != w3 weight_scale_2 "
                f"{float(w3_scale[slot])}; the kernel takes one L1 scale per expert."
            )
        self.l2_activation_scale = float(self.w2_input_scale.max()) or 1.0
        if self.ckpt_scales:
            self.x_static_scale = float(self.w13_input_scale.max()) or None
            # Local slot i holds physical expert experts_start_idx + i.
            logical = torch.arange(
                self.experts_start_idx,
                self.experts_end_idx,
                device=self.w2_input_scale.device,
            )
            self._k31_a2_scales.copy_(
                self.w2_input_scale[logical % self.num_logical_experts]
            )

    # Fused checkpoint tensors, [num_experts, ...] with gate rows before up rows;
    # `up_proj` is the L1 of non-gated experts.
    _FUSED_EXPERT_SHARDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "gate_up_proj": ("w1", "w3"),
        "w13": ("w1", "w3"),
        "up_proj": ("w1",),
        "down_proj": ("w2",),
        "w2": ("w2",),
    }

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load per-expert `{e}.{w1,w2,w3}.*`, fused `gate_up_proj`/`down_proj`
        (or `w13`/`w2`) and `shared_experts.*` tensors."""
        for name, weight in weights:
            if name.startswith("shared_experts."):
                yield from self._load_shared_expert_weights(name, weight)
                continue
            for expert_id, shard_id, suffix, shard in self._expert_shards(name, weight):
                suffix, shard = self._checkpoint_tensor(suffix, shard_id, shard)
                param_name = f"{'w2' if shard_id == 'w2' else 'w13'}_{suffix}"
                if (param := getattr(self, param_name, None)) is None:
                    continue
                param.weight_loader(
                    param, shard, param_name, shard_id=shard_id, expert_id=expert_id
                )
                yield param_name

    def _expert_shards(
        self, name: str, weight: torch.Tensor
    ) -> Iterable[tuple[int, str, str, torch.Tensor]]:
        """`(expert_id, shard_id, param suffix, tensor)` per shard in `weight`."""
        head, _, rest = name.partition(".")
        if head.isdigit():
            shard_id, _, suffix = rest.partition(".")
            yield int(head), shard_id, suffix, weight
            return
        if (shard_ids := self._FUSED_EXPERT_SHARDS.get(head)) is None:
            raise ValueError(f"Unexpected MegaMoE expert tensor: {name}")
        n = len(shard_ids)
        for expert_id, tensor in enumerate(weight):
            # Gate and up share a scalar global scale.
            shards = (tensor,) * n if tensor.numel() == 1 else tensor.chunk(n)
            for shard_id, shard in zip(shard_ids, shards):
                yield expert_id, shard_id, rest or "weight", shard

    def _checkpoint_tensor(
        self, suffix: str, shard_id: str, tensor: torch.Tensor
    ) -> tuple[str, torch.Tensor]:
        """Map compressed-tensors suffixes and quantization scales to the
        ModelOpt names and dequantization scales the parameters hold."""
        if suffix == "weight_packed":
            return "weight", tensor
        if suffix == "weight_global_scale":
            return "weight_scale_2", 1.0 / tensor.float()
        if suffix == "input_global_scale":
            suffix, tensor = "input_scale", 1.0 / tensor.float()
        fixed = self.l2_input_scale
        if suffix == "input_scale" and shard_id == "w2" and fixed is not None:
            tensor = torch.full_like(tensor, fixed, dtype=torch.float32)
        return suffix, tensor

    def _load_shared_expert_weights(
        self, name: str, weight: torch.Tensor
    ) -> Iterable[str]:
        if ".gate_up_proj." not in name:
            yield self.load_shared_expert_weight(name, weight).removeprefix("experts.")
            return
        for shard_id, shard in zip(("w1", "w3"), weight.chunk(2)):
            shard_name = name.replace(".gate_up_proj.", f".{shard_id}.")
            yield from self._load_shared_expert_weights(shard_name, shard)

    def load_shared_expert_weight(self, name: str, loaded_weight: torch.Tensor) -> str:
        """Load one shared-expert checkpoint tensor; return the parameter name."""
        if ".w2." in name or ".down_proj." in name:
            param_name = "shared_l2_weight"
        elif ".w1." in name or ".w3." in name:
            param_name = "shared_l1_weight"
        else:
            raise ValueError(f"Unexpected shared-expert tensor: {name}")
        if "weight_scale" in name:
            param_name += "_scale"
        param = getattr(self, param_name)
        param.weight_loader(param, loaded_weight, name)
        return f"{name.partition('shared_experts.')[0]}experts.{param_name}"

    def shared_weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, weight_name: str
    ) -> None:
        shard_id = (
            "w1" if ".w1." in weight_name else "w3" if ".w3." in weight_name else "w2"
        )
        is_scale = "weight_scale" in weight_name
        self._load_weight(param.data, loaded_weight, shard_id, is_scale)
        if self.weight_format == MEGA_MOE_MXFP4_SM90 and not loaded_weight.is_meta:
            new = self._new_shared_scales if is_scale else self._new_shared_weights
            new.add(shard_id)

    @torch.no_grad()
    def _requantize_sm90_shared_experts(self) -> None:
        """Requantize newly loaded shared-expert shards to SM90 scales.

        Requantization is row-local and leaves requantized rows unchanged, so a
        reloaded shard is exact when both its weight and scale arrived.

        Raises:
            ValueError: If a shard's weight or scale loaded without the other.

        """
        weights, scales = self._new_shared_weights, self._new_shared_scales
        if weights != scales:
            raise ValueError(
                f"{self.prefix}: shared-expert shards {sorted(weights ^ scales)} "
                "loaded without their weight or weight_scale; the SM90 "
                "requantization needs both."
            )
        from vllm.utils.deep_gemm import requantize_fp8_weights_for_sm90_mega_moe

        for name in {"shared_l2" if s == "w2" else "shared_l1" for s in weights}:
            weight, scale = self._kernel_weights(name)
            requantized = requantize_fp8_weights_for_sm90_mega_moe(
                (weight.data, scale.data), is_sf_transposed_for_utccp=True
            )
            for param, data in zip((weight, scale), requantized):
                param.data.copy_(data)
        weights.clear()
        scales.clear()

    def _k31_maybe_compress_wsf(self) -> None:
        """K31_MM_WSF: replace the routed weight-scale parameters by
        their compressed copies (see _k31_mm_wsf_mode). Hard gate: every scale word
        must re-encode exactly (checked byte by byte, plus a full round trip);
        otherwise the load fails."""
        mode = _k31_mm_wsf_mode()
        if not mode or getattr(self, "_k31_wsf", 0):
            return
        if not self.weight_format.uses_nvfp4_api or self.shared_spec is not None:
            logger.warning_once(
                "K31_MM_WSF needs NVFP4 MegaMoE without fused shared experts; "
                "keeping int32 weight scales"
            )
            return
        if (reason := _k31_wsf_supported()) is not None:
            raise RuntimeError(
                f"K31_MM_WSF={_K31_MM_WSF_NAMES[mode]} needs DeepGEMM built with "
                f"cmake/patches/deepgemm_nvfp4_mega_moe_wsf_k31.patch: {reason}"
            )
        new: dict[str, torch.Tensor] = {}
        before = after = 0
        for name in ("w13_weight_scale", "w2_weight_scale"):
            old = getattr(self, name)
            if old.is_meta or old.dtype != torch.int32:
                return
            c = _k31_compress_wsf(old.data, mode)
            if not torch.equal(_k31_expand_wsf(c, mode), old.data):
                raise ValueError(f"{self.prefix}.{name}: K31_MM_WSF round trip differs")
            new[name] = c
            before += old.numel() * old.element_size()
            after += c.numel() * c.element_size()
        for name, c in new.items():
            setattr(self, name, nn.Parameter(c, requires_grad=False))
        self._k31_wsf = mode
        logger.info_once(
            "K31_MM_WSF=%s: NVFP4 MegaMoE routed weight scales re-encoded "
            "(lossless, round trip verified; first layer %s: %.1f -> %.1f MiB)",
            _K31_MM_WSF_NAMES[mode],
            self.prefix,
            before / 2**20,
            after / 2**20,
        )

    def _load_weight(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        shard_id: str,
        is_scale: bool,
    ) -> None:
        """Write checkpoint shard `src` into `dst` in the kernel layout.

        `dst` is one routed expert's slice or a shared-expert parameter.
        """
        gated = self.activation.is_gated
        if shard_id not in ("w1", "w2", "w3") or (shard_id == "w3" and not gated):
            raise ValueError(
                f"Unsupported expert shard id {shard_id} for "
                f"{self.activation.name} experts"
            )
        rows = dst.shape[0] // (1 if shard_id == "w2" or not gated else 2)
        if is_scale:
            # Byte views of both sides, (rows, K / 4, 4): a load plan replays a copy
            # between them, not one into an int32 reinterpretation of the scales.
            src = self._expand_scale(src, rows, dst.shape[1] * 4).unflatten(-1, (-1, 4))
            dst = dst.unsqueeze(-1).view(torch.uint8)
        else:
            src = src.view(dst.dtype)
            if tuple(src.shape) != (rows, dst.shape[1]):
                raise ValueError(
                    f"MegaMoE {shard_id} weight shape {tuple(src.shape)} does not "
                    f"match the kernel shard ({rows}, {dst.shape[1]})"
                )
        dst, src = self._kernel_layout_shard(dst, src, shard_id, is_scale, gated)
        dst.copy_(src)

    @staticmethod
    def _sm90_fp4_shard(src: torch.Tensor, is_scale: bool) -> torch.Tensor:
        """Repack a routed FP4 shard for the SM90 kernel's dequantization.

        Raises:
            AssertionError: If a row's UE8M0 scales are out of the kernel's range.

        """
        from vllm.utils.deep_gemm import (
            relayout_fp4_weights_for_sm90_mega_moe,
            transform_fp4_sf_for_sm90_mega_moe,
        )

        if is_scale:
            # The codes load in a separate call, so rows wider than the kernel
            # range cannot be clamped here and fail the load.
            sf = src.view(torch.uint8).contiguous().view(torch.int32)
            return transform_fp4_sf_for_sm90_mega_moe(sf)
        return relayout_fp4_weights_for_sm90_mega_moe(src.view(torch.int8))

    @staticmethod
    def _expand_scale(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """Block scales as bytes at the kernel granularity, `(rows, cols)`."""
        sf = sf.view(torch.uint8)
        if rows % sf.shape[0] or cols % sf.shape[1]:
            raise ValueError(
                f"Scale shape {tuple(sf.shape)} does not tile ({rows}, {cols})"
            )
        # A view unless the scales are coarser than the kernel's.
        if sf.shape[0] != rows:
            sf = sf.repeat_interleave(rows // sf.shape[0], 0)
        if sf.shape[1] != cols:
            sf = sf.repeat_interleave(cols // sf.shape[1], 1)
        return sf

    @staticmethod
    def _kernel_layout_shard(
        dst: torch.Tensor,
        src: torch.Tensor,
        shard_id: str,
        is_scale: bool,
        gated: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pair a checkpoint shard with its destination in the MegaMoE layout.

        Only dim 0 (rows) is rearranged; the trailing dims are carried as is.
        Non-gated L1 shards take the w2 layout: no gate/up interleave.
        """
        k = src.shape[1:]
        if shard_id == "w2" or not gated:
            if not is_scale:
                return dst, src
            # UTCCP: scale row 128*b + 32*j + i -> 128*b + 4*i + j.
            return dst.view(-1, 32, 4, *k).transpose(1, 2), src.reshape(-1, 4, 32, *k)
        half = 0 if shard_id == "w1" else 1
        if not is_scale:
            # Interleave gate/up by 8 rows: r -> (r // 8) * 16 + 8 * half + r % 8.
            return dst.view(-1, 2, 8, *k)[:, half], src.reshape(-1, 8, *k)
        # Interleave + UTCCP: 64b + 16j + 8q + m -> 128b + 64q + 32half + 4m + j.
        dst = dst.view(-1, 2, 2, 8, 4, *k)[:, :, half]
        dst = dst.permute(0, 3, 1, 2, *range(4, dst.dim()))
        return dst, src.reshape(-1, 4, 2, 8, *k)

    def k31_stage_alphas(self) -> bool:
        """Stage the per-local-expert alphas of the checkpoint-scales NVFP4 input stage
        (prepare stage "alpha": the same FP32 products, and the L2 input scales into
        the symmetric x-scales region) ahead of `forward`, e.g. on DepMoeMx's
        pre-dispatch stream at the layer start when its latent down projection
        quantizes the activations itself. The next `forward` then skips its stage.
        Returns False (nothing staged) outside the NVFP4 checkpoint-scales path."""
        if not (self.weight_format.uses_nvfp4_api and self.ckpt_scales):
            return False
        symm_buffer = self.get_symm_buffer()
        prepare_megamoe_nvfp4_inputs(
            None,
            None,
            None,
            None,
            None,
            symm_buffer.x_scales,
            None,
            None,
            w2_global_scale=self.w2_weight_scale_2,
            l2_alpha=self._l2_alpha,
            a2_scales=self._k31_a2_scales,
            l1_global_scale=self.w13_weight_scale_2[0],
            l1_alpha_out=self._l1_alpha_ckpt,
            static_x_scale=self.x_static_scale or 1.0,
            stage="alpha",
        )
        self._k31_alpha_staged = True
        return True

    def get_symm_buffer(self):
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        group = get_ep_group().device_group
        key = (
            id(group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.max_num_tokens,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            self.num_shared_experts,
            None if self.shared_spec is None else self.shared_spec.dtype,
            self.weight_format.mma_type,
            self.activation.name,
            self.post_expert_norm_eps is not None,
        )
        symm_buffer = self._symm_buffers.get(key)
        if symm_buffer is None:
            args = (
                group,
                self.num_experts,
                self.max_num_tokens,
                self.top_k,
                self.hidden_size,
                self.intermediate_size,
            )
            if self.weight_format.uses_nvfp4_api:
                symm_buffer = (
                    _k31_exact_nvfp4_symm_buffer
                    if _K31_MM_EXACT_TOKENS
                    else lambda _dg, *a, **k: _dg.NVFP4SymmBuffer(*a, **k)
                )(
                    deep_gemm,
                    *args,
                    num_shared_experts=self.num_shared_experts,
                    shared_dtype=torch.float8_e4m3fn
                    if self.shared_spec is None
                    else self.shared_spec.dtype,
                )
            else:
                kwargs = (
                    {"shared_dtype": torch.bfloat16}
                    if self._shared_takes_x_bf16
                    else {}
                )
                if self.post_expert_norm_eps is not None:
                    kwargs["with_post_expert_norm"] = True
                symm_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
                    *args,
                    num_shared_experts=self.num_shared_experts,
                    mma_type=self.weight_format.mma_type,
                    activation=self.activation.name,
                    **kwargs,
                )
            self._symm_buffers[key] = symm_buffer
            # DeepGEMM measures the SM locality-domain map that MegaMoE reads through
            # an MPS helper process, which stays alive until released. vLLM
            # localizes no weights, so cache the map and stop the helper now.
            if current_platform.is_device_capability_family(100) and hasattr(
                deep_gemm, "destroy_localizer"
            ):
                deep_gemm.destroy_localizer()
        return symm_buffer

    def get_block_m(self, num_tokens: int) -> int:
        """BLOCK_M the MegaMoE kernel picks for `num_tokens`: this rank's tokens,
        or the `num_tokens_for_block_m` passed to it."""
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        args = (
            get_ep_group().world_size,
            self.num_experts,
            self.get_symm_buffer().num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
        )
        if self.weight_format.uses_nvfp4_api:
            return deep_gemm.get_block_m_for_nvfp4_mega_moe(*args)
        return deep_gemm.get_block_m_for_mega_moe(*args, self.weight_format.mma_type)

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.eplb_state.set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )

    def get_expert_weights(self) -> list[torch.Tensor]:
        if self.localized:
            raise RuntimeError(f"{self.prefix}: EPLB cannot move localized weights")

        def _to_eplb_view(name: str, t: torch.Tensor) -> torch.Tensor:
            """Return a (num_local_experts, -1) view with contiguous memory layout."""
            assert t.shape[0] == self.num_local_experts
            if t.is_contiguous():
                return t.view(self.num_local_experts, -1)
            elif (
                t.dim() == 3
                and t.stride(1) == 1
                and t.stride(2) >= t.shape[1]
                and t.stride(0) == t.shape[2] * t.stride(2)
            ):
                # Scales of shape (E, M, N) laid out as (E, N, M'), M' >= M
                # (SM90 FP32 block scales pad M to a multiple of 4).
                return t.as_strided((t.shape[0], t.stride(0)), (t.stride(0), 1))

            raise AssertionError(
                f"MegaMoE EPLB {name}: non-contiguous expert tensor with "
                f"unexpected layout shape={tuple(t.shape)} "
                f"stride={tuple(t.stride())} dtype={t.dtype}"
            )

        views = []
        for name, param in self.named_parameters(recurse=False):
            # w2_input_scale and w13_input_scale hold every logical expert on
            # every rank.
            if name.startswith("shared_") or name in (
                "w2_input_scale",
                "w13_input_scale",
            ):
                continue
            # w13_weight_scale_2 has the expert dim second, so it goes by row.
            rows = param.unbind(0) if name == "w13_weight_scale_2" else (param,)
            views += [_to_eplb_view(name, t) for t in rows]
        if self.ckpt_scales:
            # Per-local-slot L2 input scales of the checkpoint-scale path.
            views.append(_to_eplb_view("_k31_a2_scales", self._k31_a2_scales))
        # Move each compressed copy with its owning expert, including replicas.
        for name in ("_k31_fold_e4_w13", "_k31_fold_e4_w2"):
            if hasattr(self, name):
                views.append(_to_eplb_view(name, getattr(self, name)))
        # K31_MM_WSF: int16 scale codes move as bytes (NCCL has no 16-bit integer type)
        return [v.view(torch.uint8) if v.dtype == torch.int16 else v for v in views]

    def update_expert_map(self) -> None:
        pass

    @property
    def layer_id(self) -> int:
        return extract_layer_index(self.prefix)

    def _synchronize_first_launch(self) -> None:
        ep_group = get_ep_group()
        key = (id(ep_group.cpu_group), torch.accelerator.current_device_index())
        if key in self._synchronized_ep_groups:
            return
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=ep_group.cpu_group)
        self._synchronized_ep_groups.add(key)

    def _mean_num_tokens(self, num_tokens: int) -> int:
        """Mean tokens per EP rank of this step, the same on every rank.

        CUDA graph steps pad every DP rank to one count, so it is `num_tokens`.
        """
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                num_dp_tokens = int(dp_metadata.num_tokens_across_dp_cpu.sum())
                return cdiv(num_dp_tokens, get_ep_group().world_size)
        # Warmup: every rank runs the same token counts.
        return num_tokens

    def _padding_mask(self, num_tokens: int) -> torch.Tensor | None:
        """Rows the launch leaves unrouted (the forward context's padding)."""
        if not (envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available()):
            return None
        is_padding = get_forward_context().is_padding
        return None if is_padding is None else is_padding[:num_tokens]

    def staged_inputs(self, num_tokens: int) -> MegaMoEStagedInputs | None:
        """The input views a caller fills to skip `prepare_megamoe_inputs`
        for a launch of `num_tokens` rows, or None where only that staging
        applies: other than MXFP8 dispatch, fused shared experts, EPLB or a
        routing capture."""
        if (
            self.weight_format.hidden_quant != kMxfp8Dynamic
            or self.weight_format.uses_nvfp4_api
            or self.shared_spec is not None
            or self.eplb_state.logical_to_physical_map is not None
            or self.capture_fn is not None
            or num_tokens > self.max_num_tokens
        ):
            return None
        symm_buffer = self.get_symm_buffer()
        return MegaMoEStagedInputs(
            symm_buffer.x[:num_tokens],
            symm_buffer.x_sf[:num_tokens],
            symm_buffer.topk_idx[:num_tokens],
            symm_buffer.topk_weights[:num_tokens],
            self._padding_mask(num_tokens),
        )

    def k31_m1_enabled(self) -> bool:
        """Pre-dispatch (M1, K31_M1=1): whether this layer can run pre-dispatched launches (env, format, patched header)."""
        ok = getattr(self, "_k31_m1_ok", None)
        if ok is None:
            ok = False
            if (
                os.environ.get("K31_M1", _K31_HYB_DEFAULT) == "1"
                and self.weight_format.uses_nvfp4_api
                and self.ckpt_scales
                and not self.has_fused_shared_experts
                # one ready-mask bit per EP rank (the header skips M1 above 32); above 32 only with K31_M1_WIDE=1
                and (get_ep_group().world_size <= 32 or _K31_M1_WIDE)
            ):
                from vllm.model_executor.layers.fused_moe import k31_predispatch

                ok = k31_predispatch.header_supports_m1()
                if not ok:
                    logger.warning_once(
                        "K31_M1=1 but the DeepGEMM NVFP4 MegaMoE header is not the M1 one; off"
                    )
                ep = get_ep_group().world_size
                if ok and ep > 32:
                    why = k31_predispatch.m1_wide_unsupported(ep)
                    if why:
                        ok = False
                        logger.warning_once("K31_M1_WIDE=1 at EP%d: %s; M1 off", ep, why)
                    else:
                        logger.info_once(
                            "K31_M1_WIDE=1: pre-dispatch (M1) at EP%d (DeepGEMM DG_K31_M1_WIDE header path)",
                            ep,
                        )
            self._k31_m1_ok = ok
        return ok

    def k31_fold_enabled(self, tp: int = 8, chunk: int | None = None) -> bool:
        """Fold launches (opt-in, used by the hybrid TP decode): whether this layer can run fold launches for TP groups of `tp` (= 8) ranks that are
        consecutive EP ranks in TP order, and (given `chunk`) whether chunk own tokens fit the buffer (the 8 * chunk
        group rows' slices are packed flat in chunk rows' bytes)."""
        ok = getattr(self, "_k31_fold_ok", None)
        if ok is None:
            ok = False
            if tp == 8 and self.k31_m1_enabled():
                from vllm.model_executor.layers.fused_moe import (
                    k31_fold,
                    k31_predispatch,
                )

                group = self.get_symm_buffer().group
                # fold launches also above 32 EP ranks unless K31_FOLD_WIDE=0 (M1 wide engaged: this path
                # is only reached when k31_m1_enabled passed)
                wide_ok = group.size() <= 32 or _K31_FOLD_WIDE
                ok = k31_predispatch.header_supports_fold() and group.size() % tp == 0 and wide_ok
                if not wide_ok:
                    logger.warning_once(
                        "K31 fold: EP%d > 32 ranks (wide fold disabled); stock launches",
                        group.size(),
                    )
                elif not ok:
                    logger.warning_once(
                        "K31 fold: the MegaMoE header has no fold launch; stock launches"
                    )
                elif not k31_fold.tp_groups_are_ep_blocks(group, tp):
                    logger.warning_once(
                        "K31 fold: TP groups are not consecutive EP ranks; stock launches"
                    )
                    ok = False
                if ok and group.size() > 32:
                    logger.info_once(
                        "K31_FOLD_WIDE: fold launches at EP%d (plain fold pre-dispatch; PX stays <= 32)",
                        group.size(),
                    )
            self._k31_fold_ok = ok
        return ok and (chunk is None or 0 < chunk <= self.max_num_tokens)

    def k31_fold_sumsq_ok(self, chunk: int) -> bool:
        """Fold launches: whether a fold launch of `chunk` own tokens publishes the tagged sums of
        squares (its combine rows leave the reserved tail free); if not, want_sumsq returns None for the sums."""
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        return k31_predispatch.fold_sumsq_ok(self.get_symm_buffer(), chunk)

    def k31_fold_forward(
        self,
        xk: torch.Tensor,
        topk_weights=None,
        topk_ids=None,
        tp: int = 8,
        want_sumsq: bool = False,
        *,
        compressed: bool = False,
        prefetch: bool = False,
        peer_scales: bool = False,
        small_fold: bool = False,
        cohort: bool = False,
        fold_payload: torch.Tensor | None = None,
    ):
        """Fold launches: see k31_fold.fold_forward (y [8 chunk, hidden/8], or (y, sumsq) with want_sumsq)."""
        from vllm.model_executor.layers.fused_moe import k31_fold

        return k31_fold.fold_forward(
            self,
            xk,
            topk_weights,
            topk_ids,
            tp,
            want_sumsq,
            compressed=compressed,
            prefetch=prefetch,
            peer_scales=peer_scales,
            small_fold=small_fold,
            cohort=cohort,
            fold_payload=fold_payload,
        )

    def k31_fold_sumsq_tags(self):
        """Fold launches: (words, epoch) for a norm kernel that waits on the tagged slice sums itself
        (see k31_predispatch.fold_sumsq_tags); with want_sumsq="tags" k31_fold_forward skips the sum kernel. The views
        are the same for every layer (shared symmetric buffer). First call outside CUDA graph capture."""
        tags = getattr(self, "_k31_fold_tags", None)
        if tags is None:
            from vllm.model_executor.layers.fused_moe import k31_predispatch

            tags = k31_predispatch.fold_sumsq_tags(self.get_symm_buffer())
            self._k31_fold_tags = tags
        return tags

    def k31_predispatch(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor, fold: bool = False
    ) -> None:
        """Pre-dispatch (M1): stage the routing and run the dispatch head of this launch now, on the current stream.

        Call right after the router top-k (on a side stream); the next forward() of this layer then stages only
        the activations and launches the MegaMoE kernel, which starts at the token pulls. Every rank must
        pre-dispatch the same launches (DEP ranks run the same padded batch)."""
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        num_tokens = topk_ids.shape[0]
        self._synchronize_first_launch()
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                is_padding = is_padding[:num_tokens]
        symm_buffer = self.get_symm_buffer()
        if _K31_M1C and k31_predispatch.predispatch_route(
            symm_buffer,
            topk_ids,
            topk_weights,
            is_padding,
            num_tokens,
            eplb_args=_eplb_kernel_args(self.eplb_state),
            fold=fold,
        ):
            if not _K31_M1C_LOGGED:
                _K31_M1C_LOGGED.append(True)
                print(
                    f"K31 M1d route stage in the early dispatch kernel: ids {topk_ids.dtype}, "
                    f"padding {is_padding is not None}, eplb {self.eplb_state is not None}",
                    flush=True,
                )
            return
        prepare_megamoe_nvfp4_inputs(
            None,
            topk_weights,
            topk_ids,
            symm_buffer.x[:num_tokens],
            symm_buffer.x_sf[:num_tokens],
            symm_buffer.x_scales,
            symm_buffer.topk_idx[:num_tokens],
            symm_buffer.topk_weights[:num_tokens],
            is_padding=is_padding,
            eplb_state=self.eplb_state,
            stage="route",
        )
        k31_predispatch.predispatch(symm_buffer, num_tokens, fold=fold)

    def k31_px(
        self, topk_weights: torch.Tensor, topk_ids: torch.Tensor, xk: torch.Tensor
    ) -> bool:
        """K31_PX=1 (fold launches): the route stage, the early dispatch and the fold input staging of this launch in
        one kernel on the current stream (call after the router top-k and the latent down projection); it releases
        this rank's indices, counts and inputs to every destination with one input-ready word, so the launch has no
        before-pull barrier. Returns False (nothing launched) when unavailable; the caller pre-dispatches and stages
        as before."""
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        if not k31_predispatch.header_supports_px() or self.get_symm_buffer().group.size() > 32:
            # staged launches: one input-ready lane per rank in the header's PX wait (<= 32 ranks)
            return False
        num_tokens = topk_ids.shape[0]
        self._synchronize_first_launch()
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                is_padding = is_padding[:num_tokens]
        ok = k31_predispatch.px_route(
            self.get_symm_buffer(),
            topk_ids,
            topk_weights,
            is_padding,
            num_tokens,
            xk,
            self.x_static_scale or 1.0,
            self.w2_weight_scale_2,
            self._l2_alpha,
            self._k31_a2_scales,
            self.w13_weight_scale_2[0],
            self._l1_alpha_ckpt,
            eplb_args=_eplb_kernel_args(self.eplb_state),
        )
        if not _K31_PX_LOGGED:
            _K31_PX_LOGGED.append(True)
            print(
                f"K31 PX fold pre-dispatch + staging in one kernel: {ok} (ids {topk_ids.dtype}, "
                f"padding {is_padding is not None}, eplb {self.eplb_state is not None})",
                flush=True,
            )
        return ok

    @staticmethod
    def k31_wide_px_available() -> bool:
        # K9 uses a different prefill header with a single-warp readiness wait.
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        return (
            not any(os.environ.get(k, "0") not in ("", "0") for k in _K31_K9E_KNOBS)
            and k31_predispatch.header_supports_px()
            and k31_predispatch.header_supports_two_warp_px()
        )

    def k31_px_split_route(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        rows: int,
        slice_: int,
        *,
        wide: bool = False,
        fold_flags: int = 0,
    ) -> bool:
        """K31_PX=2: the routing part of a fold launch's staged early kernel on the current stream (right after the
        router top-k). If it returns True, k31_px_split_stage must follow for this launch (after the latent down
        projection); if False, nothing was launched."""
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        ranks = self.get_symm_buffer().group.size()
        if not k31_predispatch.header_supports_px():
            return False
        if ranks > 32 and not (
            wide and ranks in (48, 64) and slice_ == 448
            and (
                rows in (48, 56, 64, 72, 80, 88, 96)
                or (ranks == 48 and rows in (8, 16, 24, 32, 40, 104, 112, 120, 128))
            )
            and k31_predispatch.header_supports_two_warp_px()
        ):
            return False
        num_tokens = topk_ids.shape[0]
        self._synchronize_first_launch()
        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                is_padding = is_padding[:num_tokens]
        ok = k31_predispatch.px_route_part(
            self.get_symm_buffer(),
            topk_ids,
            topk_weights,
            is_padding,
            num_tokens,
            rows,
            slice_,
            self.x_static_scale or 1.0,
            self.w2_weight_scale_2,
            self._l2_alpha,
            self._k31_a2_scales,
            self.w13_weight_scale_2[0],
            self._l1_alpha_ckpt,
            fold_flags=fold_flags,
            eplb_args=_eplb_kernel_args(self.eplb_state),
        )
        if not _K31_PX_LOGGED:
            _K31_PX_LOGGED.append(True)
            print(
                f"K31 PX split (routing after top-k, staging after the down projection): {ok} "
                f"(ids {topk_ids.dtype}, padding {is_padding is not None}, eplb {self.eplb_state is not None})",
                flush=True,
            )
        return ok

    def k31_px_split_stage(self, xk: torch.Tensor, *, fold_flags: int = 0) -> None:
        """K31_PX=2: the staging part of the fold launch whose routing part k31_px_split_route launched."""
        from vllm.model_executor.layers.fused_moe import k31_predispatch

        k31_predispatch.px_stage_part(
            self.get_symm_buffer(),
            xk,
            self.x_static_scale or 1.0,
            fold_flags=fold_flags,
        )
        self._k31_px_split = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
        prestaged: bool = False,
    ) -> torch.Tensor:
        """Run the routed and shared experts on this rank's tokens.

        Args:
            hidden_states: BF16 `[num_tokens, hidden_size]` activations.
            topk_weights: `[num_tokens, top_k]` routing weights.
            topk_ids: `[num_tokens, top_k]` logical expert ids.
            shared_experts: Unfused shared MLP, run on `hidden_states` and
                added to the output. Must be `None` when this layer fused the
                shared expert at construction.
            prestaged: The caller has written this launch's inputs into
                `staged_inputs(num_tokens)`; `hidden_states` then only
                gives the output's shape and is not read, and the routing
                arguments are not read either.

        Returns:
            BF16 `[num_tokens, hidden_size]` routed plus shared expert output.

        """
        if shared_experts is not None and self.has_fused_shared_experts:
            raise ValueError(
                f"{self.prefix} fuses the shared expert into MegaMoE; "
                "pass shared_experts=None."
            )
        num_tokens = hidden_states.shape[0]
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"MegaMoE got {num_tokens} tokens, but the symmetric buffer was "
                f"sized for {self.max_num_tokens}."
            )
        self._synchronize_first_launch()
        if prestaged and self.staged_inputs(num_tokens) is None:
            raise ValueError(f"{self.prefix} cannot take prestaged inputs")
        _k31_dep_decode_block_m(num_tokens)

        is_padding = self._padding_mask(num_tokens)

        # Capture logical ids; staging maps them to EPLB physical replicas.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        symm_buffer = self.get_symm_buffer()
        kwargs = dict(self._kernel_kwargs)
        block_m_num_tokens = num_tokens
        if self._block_m_from_mean_tokens:
            # Each rank's experts receive the tokens of every rank, so pick
            # BLOCK_M from the mean tokens per rank, the same on all ranks, not
            # from this rank's count (16-row tiles on a light or empty rank).
            block_m_num_tokens = self._mean_num_tokens(num_tokens)
            kwargs["num_tokens_for_block_m"] = block_m_num_tokens
        shared_x_sf = None
        shared_block_m = None
        if self.shared_spec is not None and self.shared_spec.scale_group_k:
            shared_x_sf = symm_buffer.shared_l1_acts_sf
            shared_block_m = self.get_block_m(block_m_num_tokens)
        # Pre-dispatch (M1): an event set by DepMoeMx after k31_predispatch() on its side stream
        k31_pre_event = getattr(self, "_k31_pre_event", None)
        self._k31_pre_event = None
        # Set by DepMoeMx for this call: x / x_sf already hold the NVFP4 activations
        # (its latent down projection's epilogue), the alphas are staged
        # (k31_stage_alphas on the pre-dispatch stream).
        x_staged = getattr(self, "_k31_x_staged", False)
        self._k31_x_staged = False
        alpha_staged = getattr(self, "_k31_alpha_staged", False)
        self._k31_alpha_staged = False
        if fmt.uses_nvfp4_api and self.ckpt_scales:
            # Checkpoint scales: static input scale, per-expert L2 input scales (staged into the unused x-scales
            # region, where the patched header reads them when use_x_scales=False). Dummy loads keep unit scales.
            static_x_scale = self.x_static_scale or 1.0
            if not (x_staged and alpha_staged and k31_pre_event is not None):
                prepare_megamoe_nvfp4_inputs(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    symm_buffer.x[:num_tokens],
                    symm_buffer.x_sf[:num_tokens],
                    symm_buffer.x_scales,
                    symm_buffer.topk_idx[:num_tokens],
                    symm_buffer.topk_weights[:num_tokens],
                    is_padding=is_padding,
                    shared_x=symm_buffer.shared_l1_acts[:num_tokens]
                    if self.has_fused_shared_experts
                    else None,
                    shared_x_sf=shared_x_sf,
                    shared_block_m=shared_block_m,
                    w2_global_scale=self.w2_weight_scale_2,
                    l2_alpha=self._l2_alpha,
                    eplb_state=self.eplb_state,
                    a2_scales=self._k31_a2_scales,
                    l1_global_scale=self.w13_weight_scale_2[0],
                    l1_alpha_out=self._l1_alpha_ckpt,
                    static_x_scale=static_x_scale,
                    stage="all"
                    if k31_pre_event is None
                    else ("alpha" if x_staged else "x"),
                )
            kwargs.update(
                l1_alpha=self._l1_alpha_ckpt,
                l2_alpha=self._l2_alpha,
                l2_activation_scale=1.0,
                use_x_scales=False,
            )
        elif fmt.uses_nvfp4_api:
            l2_activation_scale = self.l2_activation_scale
            prepare_megamoe_nvfp4_inputs(
                hidden_states,
                topk_weights,
                topk_ids,
                symm_buffer.x[:num_tokens],
                symm_buffer.x_sf[:num_tokens],
                symm_buffer.x_scales[:num_tokens],
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                is_padding=is_padding,
                shared_x=symm_buffer.shared_l1_acts[:num_tokens]
                if self.has_fused_shared_experts
                else None,
                shared_x_sf=shared_x_sf,
                shared_block_m=shared_block_m,
                w2_global_scale=self.w2_weight_scale_2,
                l2_alpha=self._l2_alpha,
                l2_activation_scale=l2_activation_scale,
                eplb_state=self.eplb_state,
            )
            kwargs.update(
                l1_alpha=self.w13_weight_scale_2[0],
                l2_alpha=self._l2_alpha,
                l2_activation_scale=l2_activation_scale,
                use_x_scales=True,
            )
        elif not prestaged:
            quantized = fmt.hidden_quant is not None
            prepare_megamoe_inputs(
                hidden_states,
                topk_weights,
                topk_ids,
                symm_buffer.x[:num_tokens],
                symm_buffer.x_sf[:num_tokens] if quantized else None,
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                is_padding=is_padding,
                shared_x_sf=shared_x_sf,
                shared_block_m=shared_block_m,
                hidden_quant=fmt.hidden_quant,
                eplb_state=self.eplb_state,
            )

        if self.has_fused_shared_experts:
            kwargs["shared_l1_weights"] = self._kernel_weights("shared_l1")
            kwargs["shared_l2_weights"] = self._kernel_weights("shared_l2")
        if self._shared_takes_x_bf16:
            kwargs["x_bf16"] = hidden_states.contiguous()
        kwargs.update(self._post_expert_norm_kwargs())
        y = torch.empty_like(hidden_states, dtype=torch.bfloat16)
        if k31_pre_event is not None:
            torch.cuda.current_stream().wait_event(k31_pre_event)
        getattr(deep_gemm, fmt.kernel)(
            y,
            self.l1_weights,
            self.l2_weights,
            symm_buffer,
            fast_math=self.fast_math,
            **kwargs,
        )
        if shared_experts is not None:
            y += shared_experts(hidden_states)
        return y


DeepGemmMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


def k31_global_scale_census(model: nn.Module) -> int:
    """Boot line (no collective, no state change): how many NVFP4 MegaMoE global
    input-scale entries this rank holds after the load. The reference tree drops other
    ranks' scales in its EP-local load (K31_FST_EP_DROP_SCALES) and rebuilds them
    with an EP max-reduce ("k31 EP scale reduce"); this tree loads `w2_input_scale`
    (and, with checkpoint scales, `w13_input_scale`) by logical expert on every rank,
    so every entry must already be nonzero here. Returns the number of layers."""
    mods = [
        m
        for m in model.modules()
        if isinstance(m, DeepGemmMegaMoEExperts)
        and getattr(m, "weight_format", None) is not None
        and m.weight_format.uses_nvfp4_api
    ]
    if not mods:
        return 0
    nonzero = total = 0
    for m in mods:
        for name in ("w2_input_scale", "w13_input_scale"):
            v = getattr(m, name, None)
            if v is None or v.is_meta:
                continue
            nonzero += int((v != 0).sum())
            total += v.numel()
    (logger.info if nonzero == total else logger.warning)(
        "k31 EP scale check: %d MegaMoE layers, nonzero entries %d of %d "
        "(every rank loads every expert's global scales; no EP max-reduce)",
        len(mods),
        nonzero,
        total,
    )
    return len(mods)
