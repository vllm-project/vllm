# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Segment-parallel FlashKDA prefill for long sequences.

FlashKDA's recurrence kernel (K2) is serial over 16-token chunks: one CTA pair per
head walks the whole sequence, so a 16k-token prefill at 12 local heads keeps 24
CTAs busy for ~0.5 ms per layer while the rest of the GPU idles. The state update
is affine in the state. In FlashKDA's [V, K] state layout each row evolves as
x <- x A_c^T + b_c, so over a segment p of a sequence

    X_end = X_start @ M_p + C_p,
    M_p = K2(v = 0, X_start = I),   C_p = K2(v, X_start = 0).

Every long sequence is cut into segments (multiples of the 16-token chunk, so K1's
tiles are unchanged) that run as pseudo-sequences of one varlen launch:

  K1  once over the segmented cu_seqlens (token-parallel; identical tiles);
  A   K2 twice without outputs (mode bit 3: no q@s / Mqk@U / output tile, the
      state arithmetic unchanged): C_p (real v, zero initial state) and M_p
      (v = 0 in-kernel via mode bit 4, identity initial state);
  B   a per-sequence fp32 scan X_{p+1} = X_p @ M_p + C_p from the real initial state;
  C   K2 from X_p over every segment -> outputs, final state, checkpoint.

All states between phases are fp32: phases A and C run the split build's
exact-state mode (``_EXACT_STATE``), which reads and writes the fp32 register
state directly, so M_p, C_p, X_p and the segment end states are fp32 partials,
as one FlashKDA launch keeps its state in fp32 registers. At the boundaries
FlashKDA crosses, the rounding is FlashKDA's: its K2 stages an fp32 initial,
final or checkpoint state through bf16 (round to nearest even), so the scan
starts from the bf16-rounded initial state and every state handed back (final,
checkpoint) is rounded to bf16 before it is stored in the served dtype.

Against one FlashKDA launch: the chunks of segment 0 are bitwise the same (same
K1 tiles, same K2 arithmetic, same bf16-rounded initial state). Later segments
start from X_p = X_{p-1} M_{p-1} + C_{p-1} instead of the chunk-by-chunk
recurrence, and this is not only a change of fp32 summation order: K2 is affine
in the state only up to its bf16 operand roundings (the state enters the k.S
and q.S MMAs as bf16, and each chunk's U is rounded to bf16), and the
decomposition applies those roundings to the partial states of M_p and C_p
rather than to the true state. So after segment 0, states and outputs differ
from one launch at the bf16 rounding level wherever the state survives a
segment (measured, 3072 tokens in 8 segments with a gate of ~1: relative rms
~5e-3 in outputs, final and checkpoint states, at most ~10 bf16 ulps on
elements above a tenth of the maximum); where the gate forgets the state within
a segment, the result is bitwise FlashKDA's. M_p is a product of contractions
(singular values < 1), so boundary rounding is damped, not amplified.

The K1 / K2 split is FlashKDA itself with a `mode` argument
(ops/flashkda_split, vllm-project/FlashKDA 17a037d, MIT), JIT-built once per
source hash into VLLM_CACHE_ROOT and reused across restarts.
Policy (``wanted``): on wherever prefills run locally; a P/D decode-only instance
(KV consumer, not producer) prefills only to recompute a failed KV load and keeps the
plain FlashKDA prefill (no segment buffers or extension build there).
"""

from __future__ import annotations

import functools
import hashlib
import os
import threading
from dataclasses import dataclass

import torch

from vllm.models.kimi_k3.nvidia.ops.stable_build import (
    SPIN_GUARD,
    spin_guard_bytes,
    spin_rank,
    spin_record_ptr,
    stable_copy,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

# Planner cost model: one K2 launch costs (chunks of its longest pseudo-sequence)
# x (its 16-token step), and the step depends on how many K2 blocks share an
# SM (fwd_launch.cu picks the slicing). Measured on VR200 (sm_107, 212 SMs,
# H = 12, 2 x 8192 split 4..13 ways), us per 16-token chunk: 16 columns at one
# block per SM 0.40; 32 columns at 1 / 2 / 3 blocks per SM 0.44 / 0.62 / 0.70;
# the full-width kernel 0.76 per wave. A transition pass (no outputs) costs
# 0.73-0.76 of an output pass; each fp32 scan step (x @ M + C over
# [128, 128]) 2.7 us; the segmented path adds ~12 us of fixed work (beta
# transpose, final-state gather, three more launches).
_STEP_VD16_US = 0.40
_STEP_VD32_US = (0.44, 0.62, 0.70)
_STEP_FULL_US = 0.76
_NO_OUT = 0.75
_SCAN_STEP_US = 2.7
_FIXED_US = 12.0
# Segment only when the plan is projected at least this much faster.
_MIN_GAIN = 0.9
_MIN_SEG = 256
_CHUNK = 16
_D = 128
# K2 only (mode bit 1) with exact fp32 state I/O (bit 2): the segment partials.
_EXACT_STATE = 2 | 4
# K2 transition passes (with _EXACT_STATE): no outputs (bit 3), v = 0 (bit 4).
_MODE_NO_OUT = 8
_MODE_ZERO_V = 16
# Dual transition pass (with _EXACT_STATE | _MODE_NO_OUT): M_p (identity
# initial state, v = 0) and C_p (zero initial state) of every sequence in one K2
# grid; final state [2N, H, D, D] = M rows then C rows. Bitwise the two passes.
_MODE_DUAL = 128
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flashkda_split")


def wanted(vllm_config) -> bool:
    """Whether the instance builds the segment-parallel prefill (module docstring)."""
    kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
    decode_only = (
        kv_transfer is not None
        and kv_transfer.is_kv_consumer
        and not kv_transfer.is_kv_producer
    )
    return not decode_only


# --- the K1 / K2-split FlashKDA build ----------------------------------------

_lock = threading.Lock()
_loaded = False


def _sources() -> list[str]:
    out = []
    for root, _, files in os.walk(_SRC):
        out += [os.path.join(root, f) for f in files]
    return sorted(out)


def load_extension() -> None:
    """Build (first use per source hash) and load torch.ops.k3_flashkda_split."""
    global _loaded
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        import flashinfer
        from torch.utils.cpp_extension import load

        import vllm.envs as envs

        cutlass = os.path.join(
            os.path.dirname(flashinfer.__file__), "data", "cutlass", "include"
        )
        h = hashlib.sha256()
        for f in _sources():
            h.update(os.path.relpath(f, _SRC).encode())
            with open(f, "rb") as fh:
                h.update(fh.read())
        with open(os.path.join(cutlass, "cutlass", "version.h"), "rb") as fh:
            h.update(fh.read())
        h.update(spin_guard_bytes())
        h.update(f"{torch.__version__} {torch.version.cuda}".encode())
        build = os.path.join(
            envs.VLLM_CACHE_ROOT, "k3_flashkda_split", h.hexdigest()[:16] + "-s"
        )
        os.makedirs(build, exist_ok=True)
        flags = [
            "-O3",
            "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
            "-DUSE_CUDA",
            "-UPy_LIMITED_API",
        ]
        cuda = flags + [
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            "-lineinfo",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-gencode",
            "arch=compute_100f,code=sm_100f",
            "--threads",
            "8",
        ]
        root = stable_copy(build, _SRC, extra=[SPIN_GUARD])
        csrc = os.path.join(root, "csrc")
        load(
            name="k3_flashkda_split",
            sources=[
                os.path.join(csrc, "binding.cpp"),
                os.path.join(csrc, "flash_kda.cpp"),
                os.path.join(csrc, "smxx", "fwd_launch.cu"),
                os.path.join(csrc, "smxx", "o_norm_mx.cu"),
                os.path.join(csrc, "smxx", "k64_tc.cu"),
                os.path.join(csrc, "smxx", "kc64_tc.cu"),
                os.path.join(csrc, "smxx", "prep64.cu"),
                os.path.join(csrc, "smxx", "prep64_tc.cu"),
            ],
            extra_include_paths=[csrc, root, cutlass],
            extra_cflags=flags,
            extra_cuda_cflags=cuda,
            build_directory=build,
            is_python_module=False,
            verbose=False,
        )
        # k31_spin_guard.cuh
        torch.ops.k3_flashkda_split.set_spin_rank(spin_rank(), spin_record_ptr())
        _loaded = True


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _vd32_blocks_per_sm() -> int:
    """32-column K2 blocks one SM holds (fwd_launch.cu launch bounds)."""
    return len(_STEP_VD32_US)


def split_build_fits(heads: int, sequences: int, head_dim: int, sms: int) -> bool:
    """Whether the in-tree build's V-split recurrence runs this shape in one
    wave (fwd_launch.cu: 16 columns at one block per SM, else 32 columns at up
    to three blocks per SM). Elsewhere it runs the full-width kernel and gains
    nothing over the stock FlashKDA build."""
    return heads * (head_dim // 32) * sequences <= _vd32_blocks_per_sm() * sms


def narrow_vsplit_fits(heads: int, sequences: int, head_dim: int, device) -> bool:
    """split_build_fits at the device's SM count."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return split_build_fits(heads, sequences, head_dim, _num_sms(index))


def _step_us(heads: int, sequences: int, sms: int) -> float:
    """One K2 launch's 16-token step (cost model above)."""
    if heads * (_D // 16) * sequences <= sms:
        return _STEP_VD16_US
    per_sm = -(-heads * (_D // 32) * sequences // sms)
    if per_sm <= len(_STEP_VD32_US):
        return _STEP_VD32_US[per_sm - 1]
    return _STEP_FULL_US * -(-heads * sequences // sms)


def max_pseudo(heads: int, sms: int, max_seqs: int) -> int:
    """Most pseudo-sequences a plan may use: the transition passes must run in
    one wave of 32-column blocks, and FlashKDA's workspace holds max_seqs."""
    return max(0, min(max_seqs, _vd32_blocks_per_sm() * sms // (heads * (_D // 32))))


def workspace_size(tokens: int, heads: int, sequences: int) -> int:
    """FlashKDA's workspace bound (csrc/flash_kda.cpp get_workspace_size)."""
    total_tiles = (tokens + _CHUNK - 1) // _CHUNK + sequences
    per_tile = 3 * _CHUNK * _D * 2 + _D * 4 + 2 * _CHUNK * _CHUNK * 2
    return heads * total_tiles * per_tile


# --- persistent buffers ------------------------------------------------------


class SegBuffers:
    """fp32 phase states for up to ``n`` pseudo-sequences (max_pseudo) and
    their identity initial states, allocated once per (tokens, heads, device)
    at layer init: 6 x n x heads x 64 KB (13 x 12 heads: 60 MB). The FlashKDA
    workspace is the layer's own (sized for max_num_seqs sequences)."""

    def __init__(self, tokens: int, heads: int, device, n: int, sms: int):
        f32 = torch.float32
        self.n = n
        self.sms = sms
        shape = (n, heads, _D, _D)
        self.C = torch.empty(shape, dtype=f32, device=device)
        self.M = torch.empty(shape, dtype=f32, device=device)
        self.X = torch.empty(shape, dtype=f32, device=device)
        self.F = torch.empty(shape, dtype=f32, device=device)
        self.K = torch.empty(
            shape, dtype=f32, device=device
        )  # in-kernel checkpoint states
        self.eye = torch.eye(_D, dtype=f32, device=device).expand(shape).contiguous()
        self.tokens = tokens


_BUFFERS: dict[tuple, SegBuffers] = {}


def init_buffers(tokens: int, heads: int, device, max_seqs: int) -> SegBuffers | None:
    """Buffers for plans of up to max_pseudo pseudo-sequences, or None when no
    segment plan fits (few SMs per head)."""
    # Build / load the extension at model init (cached on disk), not at the first
    # long prefill.
    load_extension()
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    sms = _num_sms(index)
    n = max_pseudo(heads, sms, max_seqs)
    if n < 2:
        return None
    key = (tokens, heads, str(device), n)
    b = _BUFFERS.get(key)
    if b is None:
        b = _BUFFERS[key] = SegBuffers(tokens, heads, device, n, sms)
    return b


# --- plan --------------------------------------------------------------------


@dataclass
class SegPlan:
    num_seqs: int
    num_pseudo: int
    cu: torch.Tensor  # [P + 1] int32, pseudo-sequence cumulative tokens
    first: torch.Tensor  # [N] int32, first pseudo index of each sequence
    count: torch.Tensor  # [N] int32, pseudo count of each sequence
    last: torch.Tensor  # [N] int64, last pseudo index of each sequence
    # Checkpoint states (sequence rows of the [N, H, D, D] output), by source:
    # a segment boundary (the scan's X), the sequence end (F), or the in-kernel
    # export of an unsplit pseudo-sequence (K2's checkpoint at a local offset).
    ck_x: tuple[torch.Tensor, torch.Tensor] | None  # (sequence rows, pseudo rows of X)
    ck_f: tuple[torch.Tensor, torch.Tensor] | None  # (sequence rows, pseudo rows of F)
    ck_k: tuple[torch.Tensor, torch.Tensor] | None  # (sequence rows, pseudo rows of K)
    kernel_ckpt_offsets: torch.Tensor | None  # [P] int32 local offsets (0 = none)


_PLANS: dict[tuple, SegPlan | None] = {}


def _segment_counts(lens: tuple[int, ...], parts_total: int) -> list[int] | None:
    """Pseudo-sequences per sequence for parts_total in all: the extra
    segments go, one at a time, to the sequence with the longest current
    segment (segments stay >= _MIN_SEG tokens). None if none can be added."""
    n = len(lens)
    if n == 0 or parts_total <= n:
        return None
    parts = [1] * n
    for _ in range(parts_total - n):
        i = max(range(n), key=lambda j: lens[j] / parts[j])
        if lens[i] / (parts[i] + 1) < _MIN_SEG:
            break
        parts[i] += 1
    return parts if sum(parts) > n else None


def _chunks(tokens: int) -> int:
    return -(-tokens // _CHUNK)


def _plan_us(lens: tuple[int, ...], parts: list[int], heads: int, sms: int) -> float:
    """Projected K2 time of a segment plan (cost model above)."""
    pseudo = sum(parts)
    longest = max(_chunks(-(-n // k)) for n, k in zip(lens, parts))
    step = _step_us(heads, pseudo, sms)
    return (
        (2 * _NO_OUT + 1) * step * longest
        + _SCAN_STEP_US * (max(parts) - 1)
        + _FIXED_US
    )


def choose_segments(
    lens: tuple[int, ...], heads: int, sms: int, max_parts: int
) -> list[int] | None:
    """Segments per sequence for the fastest projected plan, or None when the
    plain launch is projected within _MIN_GAIN of it."""
    if not lens or max_parts <= len(lens):
        return None
    plain = _step_us(heads, len(lens), sms) * _chunks(max(lens))
    best, best_us = None, _MIN_GAIN * plain
    for total in range(len(lens) + 1, max_parts + 1):
        parts = _segment_counts(lens, total)
        if parts is None:
            continue
        us = _plan_us(lens, parts, heads, sms)
        if us < best_us:
            best, best_us = parts, us
    return best


def _split(a: int, b: int, k: int) -> list[int]:
    """Boundaries a = x0 < x1 < ... = b in at most k chunk-aligned pieces."""
    if b <= a:
        return [a, b]
    piece = max(_CHUNK, -(-(b - a) // k // _CHUNK) * _CHUNK)
    out = list(range(a, b, piece)) + [b]
    return out


def make_plan(
    query_start_loc_cpu: torch.Tensor,
    heads: int,
    device,
    checkpoint_offsets: list[int] | None = None,
    *,
    sms: int,
    max_parts: int,
) -> SegPlan | None:
    """Segment plan for one step's prefill sequences, or None to run FlashKDA as
    one launch (choose_segments: the projected K2 time at ``sms`` SMs, at most
    ``max_parts`` pseudo-sequences). Host-only (CPU query lengths, host
    checkpoint offsets); cached.

    A sequence's checkpoint offset becomes a segment boundary whenever the
    sequence is split, so its checkpoint state is the scan's X there (no
    in-kernel export); at the sequence end it is the final state."""
    lens = tuple(int(x) for x in query_start_loc_cpu.diff().tolist())
    offs = (
        tuple(int(x) for x in checkpoint_offsets)
        if checkpoint_offsets
        else (0,) * len(lens)
    )
    key = (lens, offs, heads, str(device), sms, max_parts)
    if key in _PLANS:
        return _PLANS[key]
    plan = None
    parts = (
        choose_segments(lens, heads, sms, max_parts)
        if len(offs) == len(lens)
        else None
    )
    if parts is not None:
        bounds_all = []
        for i, n in enumerate(lens):
            c = offs[i]
            if 0 < c < n and parts[i] >= 2:
                k1 = min(max(1, round(parts[i] * c / n)), parts[i] - 1)
                bnd = _split(0, c, k1)[:-1] + _split(c, n, parts[i] - k1)
            else:
                bnd = _split(0, n, parts[i])
            bounds_all.append(bnd)
        longest_seg = max(
            max(b[j + 1] - b[j] for j in range(len(b) - 1)) for b in bounds_all
        )
        num_pseudo = sum(len(b) - 1 for b in bounds_all)
        # checkpoint boundaries can shift pieces, never add any
        if num_pseudo <= max_parts and longest_seg < max(lens):
            ck_x: tuple[list[int], list[int]]
            ck_f: tuple[list[int], list[int]]
            ck_k: tuple[list[int], list[int]]
            k_off: list[int]
            cu, first, count, ck_x, ck_f, ck_k, k_off = (
                [0],
                [],
                [],
                ([], []),
                ([], []),
                ([], []),
                [],
            )
            for i, (n, bnd) in enumerate(zip(lens, bounds_all)):
                first.append(len(k_off))
                count.append(len(bnd) - 1)
                c = offs[i]
                for j in range(len(bnd) - 1):
                    p = len(k_off)
                    cu.append(cu[-1] + bnd[j + 1] - bnd[j])
                    local = 0
                    if 0 < c < n and bnd[j] == c:
                        ck_x[0].append(i), ck_x[1].append(p)  # type: ignore[func-returns-value]
                    elif 0 < c < n and bnd[j] < c < bnd[j + 1]:
                        local = c - bnd[j]  # unsplit sequence: in-kernel export
                        ck_k[0].append(i), ck_k[1].append(p)  # type: ignore[func-returns-value]
                    k_off.append(local)
                if c > 0 and c == n:
                    ck_f[0].append(i), ck_f[1].append(first[-1] + count[-1] - 1)  # type: ignore[func-returns-value]
            last = [f + k - 1 for f, k in zip(first, count)]
            h2d = lambda x, dt: async_tensor_h2d(x, dtype=dt, device=device)  # noqa: E731
            pair = (
                lambda x: (h2d(x[0], torch.int64), h2d(x[1], torch.int64))
                if x[0]
                else None
            )  # noqa: E731
            plan = SegPlan(
                num_seqs=len(lens),
                num_pseudo=len(k_off),
                cu=h2d(cu, torch.int32),
                first=h2d(first, torch.int32),
                count=h2d(count, torch.int32),
                last=h2d(last, torch.int64),
                ck_x=pair(ck_x),
                ck_f=pair(ck_f),
                ck_k=pair(ck_k),
                kernel_ckpt_offsets=h2d(k_off, torch.int32) if ck_k[0] else None,
            )
    if len(_PLANS) > 512:
        _PLANS.clear()
    _PLANS[key] = plan
    return plan


# --- phase B: per-sequence fp32 scan -----------------------------------------


@triton.jit
def _chain_scan_kernel(
    init_ptr,  # [N, H, D, D] initial states (state dtype)
    m_ptr,  # [P, H, D, D] fp32
    c_ptr,  # [P, H, D, D] fp32
    x_ptr,  # [P, H, D, D] fp32 out: each pseudo's initial state
    first_ptr,
    count_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
):
    # One program per (head, BV rows, sequence): rows of the [V, K] state are
    # independent. Each step reads the previous rows back from X (L2) in BK
    # column blocks: x_{p+1} = x_p @ M_p + C_p, fp32 (ieee) throughout.
    h = tl.program_id(0)
    rv = tl.program_id(1) * BV + tl.arange(0, BV)
    s = tl.program_id(2)
    first = tl.load(first_ptr + s).to(tl.int64)
    cnt = tl.load(count_ptr + s)
    rn = tl.arange(0, D)
    hdd = H * D * D
    row = h * D * D + rv[:, None] * D
    # FlashKDA loads an fp32 initial state through bf16 (round to nearest even);
    # a bf16 initial state passes unchanged.
    x0 = tl.load(init_ptr + s.to(tl.int64) * hdd + row + rn[None, :])
    x0 = x0.to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + first * hdd + row + rn[None, :], x0)
    for j in range(cnt - 1):
        tl.debug_barrier()
        p = first + j
        acc = tl.load(c_ptr + p * hdd + row + rn[None, :])
        mb = m_ptr + p * hdd + h * D * D
        for kb in range(0, D, BK):
            rk = kb + tl.arange(0, BK)
            xa = tl.load(x_ptr + p * hdd + row + rk[None, :])
            mm = tl.load(mb + rk[:, None] * D + rn[None, :])
            acc += tl.dot(xa, mm, input_precision="ieee")
        tl.store(x_ptr + (p + 1) * hdd + row + rn[None, :], acc)


def chain_scan(initial_state, M, C, X, plan: SegPlan) -> None:
    heads = initial_state.shape[1]
    assert initial_state.is_contiguous()
    _chain_scan_kernel[(heads, _D // 16, plan.num_seqs)](
        initial_state,
        M,
        C,
        X,
        plan.first,
        plan.count,
        H=heads,
        D=_D,
        BV=16,
        BK=64,
        num_warps=4,
        num_stages=2,
    )


# --- the segmented prefill ---------------------------------------------------


def _beta_view(beta: torch.Tensor) -> torch.Tensor:
    """[1, T, H] view of a contiguous [H, T] copy, so FlashKDA's internal
    transpose / transpose / contiguous is a no-op in all four launches."""
    bt = beta[0].t().contiguous()
    return bt.view(bt.shape[0], 1, bt.shape[1]).permute(1, 2, 0)


def segmented_prefill(
    *,
    plan: SegPlan,
    bufs: SegBuffers,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    # [N, H, D, D] state dtype (zeros where no prior state)
    initial_state: torch.Tensor,
    out: torch.Tensor,  # [1, T, H, D] contiguous
    final_state: torch.Tensor,  # [N, H, D, D] state dtype (written)
    # FlashKDA workspace for >= plan.num_pseudo sequences of T tokens
    workspace: torch.Tensor,
    checkpoint_state: torch.Tensor | None = None,  # [N, H, D, D] state dtype (written)
) -> torch.Tensor:
    """Writes out, final_state and (rows with a checkpoint) checkpoint_state."""
    load_extension()
    op = torch.ops.k3_flashkda_split.fwd
    tokens = q.shape[1]
    assert tokens <= bufs.tokens and plan.num_pseudo <= bufs.n
    n = plan.num_pseudo
    q, k, v, g = q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous()
    A_log = A_log.contiguous()
    dt_bias = dt_bias.view(-1, q.shape[-1]).contiguous()
    bv = _beta_view(beta)
    scale = q.shape[-1] ** -0.5
    ws = workspace
    assert ws.numel() >= workspace_size(tokens, q.shape[2], n) and out.is_contiguous()
    C, M, X, F, K = bufs.C[:n], bufs.M[:n], bufs.X[:n], bufs.F[:n], bufs.K[:n]
    scratch = out  # K1 and the transition passes write no output
    # K1 once (token-parallel; the segmented tiles equal the unsegmented ones)
    op(
        q,
        k,
        v,
        g,
        bv,
        scale,
        scratch,
        ws,
        A_log,
        dt_bias,
        lower_bound,
        None,
        None,
        plan.cu,
        None,
        None,
        1,
    )
    # A: C_p from a zero state, M_p from the identity with v = 0; state only
    # (exact fp32 state, no outputs; M_p also v = 0 in-kernel)
    op(
        q,
        k,
        v,
        g,
        bv,
        scale,
        scratch,
        ws,
        A_log,
        dt_bias,
        lower_bound,
        None,
        C,
        plan.cu,
        None,
        None,
        _EXACT_STATE | _MODE_NO_OUT,
    )
    op(
        q,
        k,
        v,
        g,
        bv,
        scale,
        scratch,
        ws,
        A_log,
        dt_bias,
        lower_bound,
        bufs.eye[:n],
        M,
        plan.cu,
        None,
        None,
        _EXACT_STATE | _MODE_NO_OUT | _MODE_ZERO_V,
    )
    # B: each sequence's segment initial states, fp32
    chain_scan(initial_state.contiguous(), M, C, X, plan)
    # C: every segment from its true initial state
    kernel_ckpt = checkpoint_state is not None and plan.kernel_ckpt_offsets is not None
    op(
        q,
        k,
        v,
        g,
        bv,
        scale,
        out,
        ws,
        A_log,
        dt_bias,
        lower_bound,
        X,
        F,
        plan.cu,
        K if kernel_ckpt else None,
        plan.kernel_ckpt_offsets if kernel_ckpt else None,
        _EXACT_STATE,
    )
    # Hand states back rounded as FlashKDA stores them: fp32 through bf16.
    final_state.copy_(F.index_select(0, plan.last).to(torch.bfloat16))
    if checkpoint_state is not None:
        for src, rows in (
            (X, plan.ck_x),
            (F, plan.ck_f),
            (K if kernel_ckpt else None, plan.ck_k),
        ):
            if src is not None and rows is not None:
                checkpoint_state.index_copy_(
                    0,
                    rows[0],
                    src.index_select(0, rows[1])
                    .to(torch.bfloat16)
                    .to(checkpoint_state.dtype),
                )
    return out
