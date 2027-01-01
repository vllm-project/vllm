# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer GDP input planning and banked prefix materialization.

The worker maintains the in-page cursors through ReplaySSM's shared lifecycle.
One plan reads the first layer's equivalent cursors for all groups before the
input projections so the replay op can overlap them with PDL.
"""

import inspect
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, NamedTuple, TypeVar

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import ReplaySSMPlan
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import _gates_kernel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

logger = init_logger(__name__)

_gdp_gates_kernel = _gates_kernel()

# The op's default flush threshold: a step with hist_len >= FLUSH_MIN folds
# the history into the checkpoint.
FLUSH_MIN = 9

# The checkpoint fold's rounding: shared-seed (SS) stochastic rounding, with one
# fresh seed per step and layer (`GdpReplayPlanner.seed`). It does not follow
# --enable-mamba-cache-stochastic-rounding or --mamba-cache-philox-rounds.
GDP_REPLAY_ROUNDING = "shared_value"

_T = TypeVar("_T")


class GdpReplayPage(NamedTuple, Generic[_T]):
    """One field order for the page's shapes, dtypes and bound tensor views."""

    conv: _T
    checkpoint: _T
    k_ring: _T
    u_ring: _T
    g_ring: _T
    trackers: _T  # convolution cursor, history length, active bank, padding


@dataclass
class GdpReplayStep:
    """One KV-cache group's `gdp_conv_replay` inputs for one step, `padded`
    rows each (live rows first, then padding rows the op skips)."""

    slots: torch.Tensor  # int32 block ids; NULL_BLOCK_ID on padding rows
    valid_len: torch.Tensor  # int32 tokens per row; 0 on padding rows
    base: torch.Tensor  # int32 cursors, as the last commit left them
    hist_len: torch.Tensor
    ring_bank: torch.Tensor
    batch: int  # live rows
    tokens: int  # window width per row
    padded: int
    dst: torch.Tensor | None = None
    """Where each ragged-window token goes in the `batch * tokens`
    rectangle; None when every window is full."""

    @property
    def num_rows(self) -> int:
        """The step's replay tokens."""
        return self.batch * self.tokens if self.dst is None else self.dst.numel()


@triton.jit
def _copy_slots(
    slots_ptr, slot_stride, rows, live, inside, out_ptr, NULL: tl.constexpr
):
    """A group's block-table column into its contiguous op input."""
    slot = tl.load(slots_ptr + rows * slot_stride, mask=live, other=NULL)
    tl.store(out_ptr + rows, slot.to(tl.int32), mask=inside)


def _jit_unspecialized(kernel: Callable) -> Any:
    """`triton.jit` that specializes none of `kernel`'s runtime arguments, so
    it compiles once per set of constexprs: Triton would otherwise specialize
    integers on == 1 and integers and pointers on divisibility by 16, and a
    step whose values fall in a class warmup missed would compile mid-serving."""
    runtime = [
        name
        for name, parameter in inspect.signature(kernel).parameters.items()
        if parameter.annotation is not tl.constexpr
    ]
    return triton.jit(do_not_specialize=runtime)(kernel)


def _odd_encoded(values: Iterable[int]) -> tuple[int, ...]:
    """`values` (all positive) as tuple arguments in one specialization class.
    Triton specializes a tuple's elements whatever `do_not_specialize` says,
    on == 1 and on divisibility by 16, but 2 * v + 1 is odd and above 1. The
    kernel recovers v as `encoded >> 1`."""
    return tuple(2 * value + 1 for value in values)


@triton.jit
def _decoded_ptr(encoded):
    """An int32 pointer passed through `_odd_encoded`."""
    return (encoded >> 1).to(tl.pointer_type(tl.int32))


@_jit_unspecialized
def _prefill_gates_kernel(
    a,
    b,
    bias,
    neg_exp_a,
    g,
    beta,
    num_gates,
    a_stride,
    b_stride,
    g_clamp,
    pool,
    slot_stride,
    slots,
    index_stride,
    has_state,
    has_state_stride,
    indices,
    H: tl.constexpr,
    NH: tl.constexpr,
    BLOCK: tl.constexpr,
    STATE: tl.constexpr,
    NULL: tl.constexpr,
):
    # cuDNN uses the same indices for reading and writing. Alongside the
    # gates, initialize only the recycled slots starting a new sequence.
    # No state gather/scatter or extra launch for checkpoint preparation.
    pid = tl.program_id(0)
    gate_blocks = tl.cdiv(num_gates * NH, BLOCK)
    if pid < gate_blocks:
        _gdp_gates_kernel(
            a,
            bias,
            neg_exp_a,
            g,
            num_gates,
            b,
            beta,
            num_gates * NH,
            H,
            BLOCK,
            s_a=a_stride,
            s_b=b_stride,
            NBH=NH * H,
            g_clamp=g_clamp,
        )
    else:
        tiles = tl.cdiv(STATE, BLOCK)
        row = (pid - gate_blocks) // tiles
        tile = (pid - gate_blocks) % tiles
        slot = tl.load(slots + row * index_stride)
        if tile == 0:
            tl.store(indices + row, slot)
        if (slot != NULL) & (tl.load(has_state + row * has_state_stride) == 0):
            offsets = tile * BLOCK + tl.arange(0, BLOCK)
            tl.store(
                pool + slot.to(tl.int64) * slot_stride + offsets,
                0,
                mask=offsets < STATE,
            )


def prefill_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    neg_exp_a: torch.Tensor,
    g_clamp: float | None,
    pool: torch.Tensor,
    slots: torch.Tensor,
    has_state: torch.Tensor,
    gates: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the cuDNN slots and any gates not produced by the fused conv."""
    tokens, heads = a.shape
    nh = b.shape[1] // heads
    if gates is None:
        g = torch.empty_like(
            a, dtype=torch.float32, memory_format=torch.contiguous_format
        )
        beta = torch.empty((tokens * nh, heads), device=b.device, dtype=torch.float32)
    else:
        g, beta = gates
    num_gates = a.numel() if gates is None else 0
    indices = torch.empty(slots.shape, dtype=torch.int32, device=slots.device)
    block = 1024
    state = pool[0].numel()
    grid = triton.cdiv(num_gates * nh, block) + slots.numel() * triton.cdiv(
        state, block
    )
    _prefill_gates_kernel[(grid,)](
        a,
        b,
        dt_bias,
        neg_exp_a,
        g,
        beta,
        num_gates,
        a.stride(0),
        b.stride(0),
        g_clamp,
        pool,
        pool.stride(0),
        slots,
        slots.stride(0),
        has_state,
        has_state.stride(0),
        indices,
        H=heads,
        NH=nh,
        BLOCK=block,
        STATE=state,
        NULL=NULL_BLOCK_ID,
        enable_fp_fusion=True,
        enable_reflect_ftz=False,
    )
    return g, beta, indices


@_jit_unspecialized
def _plan_step_kernel(
    slot_ptrs,
    slot_strides,
    loc_ptr,
    trackers_ptr,
    tracker_stride,
    plan_ptr,
    slots_out_ptr,
    out_stride,
    dst_ptr,
    write_dst,
    rng_ptr,
    seeds_ptr,
    batch,
    padded,
    NUM_SEEDS: tl.constexpr,
    SEED_BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """Gather in-page cursors and group slots, draw seeds and map ragged rows."""
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = rows < batch
    inside = rows < padded
    if tl.program_id(0) == 0:
        # Fresh seeds every step: Philox of a per-process key at offsets
        # step * NUM_SEEDS + i, so no seed repeats across steps or layers.
        # Each goes to its own 16-B slot (the op's alignment).
        key = tl.load(rng_ptr)
        count = tl.load(rng_ptr + 1)
        tl.store(rng_ptr + 1, count + 1)
        i = tl.arange(0, SEED_BLOCK)
        seeds = tl.randint(key, count * NUM_SEEDS + i).to(tl.int64) & 0xFFFFFFFF
        tl.store(seeds_ptr + 2 * i, seeds, mask=i < NUM_SEEDS)
    start = tl.load(loc_ptr + rows, mask=live, other=0)
    valid = tl.load(loc_ptr + rows + 1, mask=live, other=0) - start
    slot = tl.load(
        _decoded_ptr(slot_ptrs[0]) + rows * (slot_strides[0] >> 1),
        mask=live,
        other=NULL_BLOCK_ID,
    )
    slot = slot.to(tl.int64)
    cursor = trackers_ptr + slot * tracker_stride
    valid_slot = live & (slot != NULL_BLOCK_ID)
    base = tl.load(cursor, mask=valid_slot, other=0)
    hist = tl.load(cursor + 1, mask=valid_slot, other=0)
    bank = tl.load(cursor + 2, mask=valid_slot, other=0)
    tl.store(plan_ptr + rows, valid, mask=inside)
    tl.store(plan_ptr + out_stride + rows, base, mask=inside)
    tl.store(plan_ptr + 2 * out_stride + rows, hist, mask=inside)
    tl.store(plan_ptr + 3 * out_stride + rows, bank, mask=inside)
    # Ragged windows: token t of request r goes to row r * TOKENS + t of
    # the op's rectangle.
    t = tl.arange(0, TOKEN_BLOCK)[None, :]
    in_window = live[:, None] & (t < valid[:, None]) & (write_dst != 0)
    position = (rows[:, None] * TOKENS + t).to(tl.int64)
    tl.store(dst_ptr + start[:, None] + t, position, mask=in_window)
    for g in tl.static_range(len(slot_ptrs)):
        _copy_slots(
            _decoded_ptr(slot_ptrs[g]),
            slot_strides[g] >> 1,
            rows,
            live,
            inside,
            slots_out_ptr + g * out_stride,
            NULL_BLOCK_ID,
        )


def _capture(launch: Callable[[], None]) -> torch.cuda.CUDAGraph | None:
    """`launch` captured in a CUDA graph on a side stream, or None if it
    cannot be captured. Thread-local capture, so the engine's other threads
    are free to call CUDA meanwhile."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                launch()
            finally:
                graph.capture_end()
    except Exception:  # noqa: BLE001 (keep launching it eagerly)
        return None
    finally:
        torch.cuda.current_stream().wait_stream(stream)
    return graph


class GdpReplayPlanner:
    """One input plan for all GDP layers, with one fresh seed per layer."""

    def __init__(self) -> None:
        self.layers: list[str] = []
        self._group_layers: list[str] | None = None
        self._steps: dict[int, GdpReplayStep] = {}
        self.trackers: torch.Tensor | None = None

    def register(self, layer: str) -> int:
        if self.trackers is not None:
            raise RuntimeError("Register all GDP layers before binding their cache")
        self.layers.append(layer)
        return len(self.layers) - 1

    def bind(self, trackers: torch.Tensor) -> None:
        """Bind the first layer's tracker view. Captured graphs retain the RNG."""
        self._group_layers = None
        previous, self.trackers = self.trackers, trackers
        if previous is not None and previous.device == trackers.device:
            return
        device = trackers.device
        self.seeds = torch.zeros(len(self.layers), 2, dtype=torch.int64, device=device)
        key = int(torch.randint(0, 2**31, (1,), device="cpu"))
        self.rng = torch.tensor([key, 0], dtype=torch.int64, device=device)
        self._no_dst = torch.empty(1, dtype=torch.int64, device=device)

    def seed(self, layer: int) -> torch.Tensor:
        """GDP layer `layer`'s stochastic-rounding seed this step, the op's
        16-B aligned int64 [1]."""
        return self.seeds[layer, :1]

    def begin_step(self) -> None:
        """Drop the last step's plans; the model's planning op calls this
        first every step."""
        self._steps.clear()

    def group_metadata(self, metadata: object) -> Sequence[object]:
        """Use the worker's decode planner for each group in model order."""
        context = get_forward_context()
        by_layer = context.attn_metadata
        if not isinstance(by_layer, dict):
            return [metadata]
        if self._group_layers is None:
            self._group_layers = [
                name
                for name in self.layers
                if context.no_compile_layers[name]._plans_replayssm_decode
            ]
        groups = [by_layer[name] for name in self._group_layers]
        assert groups[0] is metadata
        return groups

    def plan_step(
        self,
        metadatas: Sequence[object],
        slots: Sequence[torch.Tensor],
        query_start_loc: torch.Tensor,
        tokens: int,
        padded: int,
        num_rows: int,
    ) -> list[GdpReplayStep]:
        """Plan this step's op inputs for every KV-cache group, `padded` rows
        of `tokens`-wide windows over `num_rows` scheduled tokens; group g's
        slots are `slots[g]`. Called once per step, by the model's planning op;
        each group's layers find its plan with `step_of`."""
        num_groups = len(slots)
        batch = slots[0].size(0)
        loc = query_start_loc[: batch + 1].contiguous()
        device = slots[0].device
        # valid_len, base, hist_len, ring_bank, then each group's slots: rows
        # of one allocation, each starting 16-B aligned as gdp_conv_replay
        # needs.
        row = -(-padded // 4) * 4
        out = torch.empty(4 + num_groups, row, dtype=torch.int32, device=device)
        ragged = num_rows != batch * tokens
        dst = (
            torch.empty(num_rows, dtype=torch.int64, device=device) if ragged else None
        )
        self._launch_plan(slots, loc, out, row, dst, tokens, batch, padded)
        valid_len, base, hist_len, ring_bank = out[:4, :padded]
        steps = []
        for metadata, group_slots in zip(metadatas, out[4:, :padded], strict=True):
            step = GdpReplayStep(
                slots=group_slots,
                valid_len=valid_len,
                base=base,
                hist_len=hist_len,
                ring_bank=ring_bank,
                batch=batch,
                tokens=tokens,
                padded=padded,
                dst=dst,
            )
            self._steps[id(metadata)] = step
            steps.append(step)
        return steps

    def _launch_plan(self, slots, loc, out, row, dst, tokens, batch, padded):
        """`_plan_step_kernel` over every group, in one launch. Each group's
        slots are a block-table column, read with its row stride."""
        block = 128
        num_seeds = self.seeds.size(0)
        assert self.trackers is not None
        args = (
            _odd_encoded(group_slots.data_ptr() for group_slots in slots),
            _odd_encoded(group_slots.stride(0) for group_slots in slots),
            loc,
            self.trackers,
            self.trackers.stride(0),
            out,
            out[4],
            row,
            self._no_dst if dst is None else dst,
            0 if dst is None else 1,
            self.rng,
            self.seeds,
            batch,
            padded,
        )
        constants = dict(
            NUM_SEEDS=num_seeds,
            SEED_BLOCK=max(2, triton.next_power_of_2(num_seeds)),
            TOKENS=tokens,
            TOKEN_BLOCK=triton.next_power_of_2(tokens),
            NULL_BLOCK_ID=NULL_BLOCK_ID,
            BLOCK=block,
        )
        grid = (triton.cdiv(padded, block),)
        _plan_step_kernel[grid](*args, **constants)

    def step_of(self, metadata: object) -> GdpReplayStep | None:
        """This step's plan of `metadata`'s group; None for a step without
        replay rows."""
        return self._steps.get(id(metadata))


@dataclass
class GdpMaterializer:
    """Cache the launch while the worker's page tables and plan are bound."""

    launch: Callable[[], None]
    graph: torch.cuda.CUDAGraph | None = None
    capture_failed: bool = False

    def __call__(self, num_reqs: int) -> None:
        if self.graph is not None:
            self.graph.replay()
            return
        self.launch()
        if not self.capture_failed:
            self.graph = _capture(self.launch)
            self.capture_failed = self.graph is None


def make_gdp_materializer(
    pages: Sequence[GdpReplayPage[torch.Tensor]],
    plan: ReplaySSMPlan,
    seed: torch.Tensor,
) -> Callable[[int], None]:
    """Fold each selected history prefix into its canonical checkpoint."""
    from flashinfer.gdp_conv_replay_decode import (
        gdp_conv_replay_materialize,
        gdp_conv_replay_materialize_tables,
    )

    assert plan.ring_bank is not None
    pools = GdpReplayPage._make(zip(*pages, strict=True))
    with gpu_sync_allowed():
        tables = gdp_conv_replay_materialize_tables(
            pools.checkpoint, pools.k_ring, pools.u_ring, pools.g_ring, pools.conv
        )
    page = pages[0]

    def launch() -> None:
        gdp_conv_replay_materialize(
            *tables,
            *plan.common_args,
            num_heads=page.checkpoint.size(1),
            hist_slots=page.k_ring.size(3),
            conv_rows=page.conv.size(1),
            state_dtype=page.checkpoint.dtype,
            hist_layout="banked",
            hist_bank=plan.ring_bank,
            null_block_id=NULL_BLOCK_ID,
            rand_seed=seed,
            stochastic_rounding=GDP_REPLAY_ROUNDING,
        )

    return GdpMaterializer(launch)


def validate_gdp_replay(vllm_config: VllmConfig) -> None:
    """Reject configurations FlashInfer's `gdp_conv_replay` cannot run, and
    warn about the Mamba rounding options it ignores."""
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    config = model_config.hf_text_config
    if not current_platform.is_device_capability_family(100):
        raise ValueError("GDP replay runs on SM100-class GPUs only")
    geometry = (
        config.gdp_key_head_dim,
        config.gdp_head_dim,
        config.gdp_num_householder,
        config.gdp_conv_kernel,
    )
    if geometry != (128, 64, 3, 4):
        raise ValueError(
            "GDP replay supports key head dim 128, value head dim 64, 3 "
            "householder steps and conv width 4; got (key, value, "
            f"householder, conv) = {geometry}"
        )
    tp_size = parallel_config.tensor_parallel_size
    heads_per_rank, remainder = divmod(config.gdp_num_heads, tp_size)
    if remainder or heads_per_rank % 2:
        raise ValueError(
            "GDP replay needs an even number of GDP heads per TP rank; "
            f"{config.gdp_num_heads} heads at TP {tp_size}"
        )
    # Replay exists to roll back rejected drafts. Without spec decode it only
    # adds state, and a decode row could be routed to prefill.
    if not 1 <= vllm_config.num_speculative_tokens <= 7:
        raise ValueError(
            "GDP replay needs speculative decoding with 1 to 7 speculative "
            "tokens (at most 8 tokens per step); got "
            f"{vllm_config.num_speculative_tokens}"
        )
    # The op takes BF16 activations and a BF16 conv ring.
    if model_config.dtype != torch.bfloat16 or cache_config.mamba_cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError(
            "GDP replay needs a bfloat16 model and conv cache; got model dtype "
            f"{model_config.dtype} and --mamba-cache-dtype "
            f"{cache_config.mamba_cache_dtype}"
        )
    # Pipeline parallelism: the model rejects it for every configuration.
    if parallel_config.use_ubatching:
        raise ValueError("GDP replay does not support microbatching")
    speculative_config = vllm_config.speculative_config
    if (
        speculative_config is not None
        and speculative_config.enable_adaptive_verification
    ):
        raise ValueError("GDP replay does not support adaptive verification")
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        raise ValueError(
            "GDP replay does not support KV connectors (P/D disaggregation, "
            "KV cache offload) yet"
        )
    mamba_config = vllm_config.mamba_config
    if (
        mamba_config.enable_stochastic_rounding
        or mamba_config.stochastic_rounding_philox_rounds
    ):
        logger.warning_once(
            "GDP replay rounds its FP16 or BF16 checkpoint with a shared seed "
            "per layer per decode step. FP32 uses no stochastic rounding. "
            "--enable-mamba-cache-stochastic-rounding "
            "and --mamba-cache-philox-rounds do not affect this path.",
            scope="global",
        )
