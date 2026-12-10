# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PRQ experts on SM100/SM103 through the FlashInfer CuTe DSL MoE kernels, and
the decode/prefill row split of CuTe DSL MoE calls.

One stored PRQ weight set serves both phases. Prefill rows run with NVFP4
activations (A4: `CuteDslMoEWrapper`, quant mode `prq2_w2a4` or
`prq1_w1a4`). Decode rows run with BF16 activations (A16: the W4A16 runner
with PRQ seed weights). Both kernels read the same seeds, the ModelOpt uint8
seed bytes (PRQ1 `[E, N, K/8]`, PRQ2 `[E, N, K/4]`, PRQ3 `[E, N, 3K/8]`) as
loaded, and the signed E4M3 scales `[E, N, K/G]` (FlashInfer takes the group
size G from their shape). A shared expert runs as a 1-expert call.

These calls run inside the piecewise CUDA graphs (no splitting op). A FULL
graph holds a uniform decode batch and runs A16 on all rows. Every other call
reads the step's GPU decode-row count (`phase_split.device_decode_count`,
a persistent buffer that Model Runner V2 writes before every step and graph
replay) and runs both kernels on static shapes: A4 on all rows with the top-k
IDs of the decode rows set to -1, and A16 on the first `min(rows, bound)`
rows with the IDs of the prefill rows set to -1. One graph captured for N
rows therefore serves pure-prefill, mixed and decode steps of N rows. The
FlashInfer MoE sort skips an ID outside the local experts, so a masked row
gets no work and an output of +0, and the two outputs add. One Triton kernel
writes both ID sets from the GPU count. Without a count (no Model Runner V2
step) an eager call takes the host rule `decode_rows`; a graph capture
without a count is refused.

DP + EP (all2all backend `allgather_reducescatter`): the MoE method gathers
the routed rows itself. Before the all-gather each rank adds `FLAG` to the
top-k IDs of its decode rows; after it, the flag gives the decode mask of
every gathered row, and the IDs are restored (no extra collective). A stable
sort puts the decode rows first for one A16 call on at most `bound` x DP
rows. A FULL decode graph runs every gathered row A16, without marks.

ModelOpt NVFP4 (W4A4) experts on the CuTe DSL backend use the same split
(`NvFp4CuteDslA16`): decode rows run the W4A16 runner on the same NVFP4
weights and block scales, the other rows the W4A4 modular kernel. It is on
by default where supported; `VLLM_STRICT_QUANT_SCHEME=1` keeps W4A4.
"""

import inspect
from dataclasses import replace

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.phase_split import (
    decode_bound,
    decode_capacity,
    decode_query,
    decode_rows,
    device_decode_count,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

# Added to the top-k IDs of a rank's decode rows before the DP all-gather. An
# ID of -1 plus FLAG stays above FLAG / 2, and no model has 2^19 experts.
FLAG = 1 << 20
# PRQ formats of the CuTe DSL kernels: quant_algo -> (A4 mode, A16 mode).
PRQ_QUANT_MODES = {
    "PRQ2": ("prq2_w2a4", "prq2_w2a16"),
    "PRQ1": ("prq1_w1a4", "prq1_w1a16"),
    "PRQ3": ("prq3_w3a4", "prq3_w3a16"),
}
# The W4A16 runner flag that selects each format's seed weights.
PRQ_A16_FLAGS = {"PRQ2": "prq2_weights", "PRQ1": "prq1_weights", "PRQ3": "prq3_weights"}
PRQ1_CODEBOOKS = ("dual32", "lcg64")


def cutedsl_moe_supported(prq: bool = False) -> bool:
    """Whether this device runs the FlashInfer CuTe DSL MoE kernels with BF16
    activations: SM100 or SM103 and a FlashInfer with the W4A16 runner. With
    `prq`, also the PRQ seed weights (FlashInfer releases without them
    reject the PRQ quant modes, and older ones take seed words, not the uint8
    seed bytes)."""
    if not current_platform.is_cuda() or not any(
        current_platform.is_device_capability(c) for c in (100, 103)
    ):
        return False
    try:
        from flashinfer.fused_moe.cute_dsl.fused_moe import (
            CuteDslMoEWrapper,  # noqa: F401
        )
        from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoEW4A16Runner
    except ImportError:
        return False
    if not prq:
        return True
    from flashinfer.fused_moe.cute_dsl import moe_utils

    params = inspect.signature(CuteDslFusedMoEW4A16Runner).parameters
    return (
        "prq2_weights" in params
        and "prq1_weights" in params
        and hasattr(moe_utils, "prq_seed_words")
    )


def flashinfer_prq_support() -> tuple[frozenset[str], tuple[int, ...]]:
    """The PRQ formats (quant_algo) and scale group sizes that the installed
    FlashInfer CuTe DSL kernels run. A format needs its A4 quant mode
    (`moe_utils.PRQ_A4_MODES`; PRQ1 and PRQ2 before that list) and its W4A16
    runner flag (`PRQ_A16_FLAGS`). Group sizes other than 128 need the
    shape-derived scale group (`moe_utils.prq_scale_group`) and then are
    `moe_utils.PRQ_GROUP_SIZES`."""
    from flashinfer.fused_moe.cute_dsl import moe_utils
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoEW4A16Runner

    params = inspect.signature(CuteDslFusedMoEW4A16Runner).parameters
    a4_modes = getattr(moe_utils, "PRQ_A4_MODES", ("prq2_w2a4", "prq1_w1a4"))
    formats = frozenset(
        algo
        for algo, flag in PRQ_A16_FLAGS.items()
        if flag in params and PRQ_QUANT_MODES[algo][0] in a4_modes
    )
    groups = (128,)
    if hasattr(moe_utils, "prq_scale_group"):
        groups = tuple(moe_utils.PRQ_GROUP_SIZES)
    return formats, groups


def check_prq_recipe(recipe, prefix: str) -> None:
    """Raise ValueError for a PRQ recipe that the installed FlashInfer CuTe DSL
    kernels do not run; the message names the missing FlashInfer mode."""
    codec = recipe.codec.quant_algo
    formats, groups = flashinfer_prq_support()
    if codec not in formats:
        raise ValueError(
            f"{codec} on SM100 needs the FlashInfer CuTe DSL MoE modes "
            f"{' and '.join(PRQ_QUANT_MODES[codec])} (W4A16 runner flag "
            f"{PRQ_A16_FLAGS[codec]}); the installed FlashInfer does not have "
            f"them: {prefix}"
        )
    for group in {recipe.group_size, recipe.w2_group_size}:
        if group not in groups:
            raise ValueError(
                f"{codec} group_size {group} on SM100 needs FlashInfer CuTe DSL "
                f"{' and '.join(PRQ_QUANT_MODES[codec])} with {group}-weight "
                f"scale groups; the installed FlashInfer runs {groups}: {prefix}"
            )
    if codec == "PRQ1" and recipe.codebook not in PRQ1_CODEBOOKS:
        raise ValueError(
            f"PRQ1 on SM100 requires seed_decode_codebook in {PRQ1_CODEBOOKS}: {prefix}"
        )


def runner_count_reason(config) -> str | None:
    """Why Model Runner V2 keeps no GPU decode count in its CUDA graph captures
    for this engine (the calls run inside the piecewise graphs and need one),
    or None. The runner writes it for a device-split layer without prefill
    context parallelism whose decode query (num_speculative_tokens + 1 new
    token, the most it samples per step) fits the layers' decode query."""
    if getattr(config.parallel_config, "prefill_context_parallel_size", 1) != 1:
        return "prefill context parallelism"
    if getattr(config, "num_speculative_tokens", 0) + 1 > decode_query(config):
        return "a decode query wider than the layers' bound (e.g. diffusion)"
    return None


def _count_only() -> bool:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return is_forward_context_available() and getattr(
        get_forward_context(), "decode_count_only", False
    )


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def full_graph() -> bool:
    """Whether this call runs in (or is captured for) a FULL CUDA graph. FULL
    graphs hold uniform decode batches. Model Runner V2 captures them with the
    runtime mode NONE and piecewise graphs with PIECEWISE, so a capture in
    any mode other than PIECEWISE is a FULL graph."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    mode = (
        get_forward_context().cudagraph_runtime_mode
        if is_forward_context_available()
        else CUDAGraphMode.NONE
    )
    if capturing():
        return mode != CUDAGraphMode.PIECEWISE
    return mode == CUDAGraphMode.FULL


# ---------------------------------------------------------------- row split
def _masked(ids: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """`ids` with the rows in `rows` (bool) set to -1."""
    return torch.where(rows.unsqueeze(1), torch.full_like(ids, -1), ids)


if HAS_TRITON:

    @triton.jit(do_not_specialize=["total", "k", "s0", "s1"])
    def _split_ids_kernel(
        ids,
        a4_ids,
        a16_ids,
        count,
        total,
        k,
        s0,
        s1,
        TOPK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        inside = offs < total
        row = offs // TOPK
        decode = (row < tl.load(count)) & (row < k)
        value = tl.load(ids + row * s0 + (offs % TOPK) * s1, mask=inside)
        tl.store(a4_ids + offs, tl.where(decode, -1, value), mask=inside)
        tl.store(a16_ids + offs, tl.where(decode, value, -1), mask=inside & (row < k))


def split_ids(
    topk_ids: torch.Tensor, count: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(A4 IDs of all rows, A16 IDs of the first `k` rows): rows below the GPU
    `count` (int32 [1]) are decode rows; A4 skips them, A16 skips the others."""
    rows, top_k = topk_ids.shape
    if not (HAS_TRITON and topk_ids.is_cuda):
        decode = torch.arange(rows, device=topk_ids.device, dtype=count.dtype) < count
        decode &= torch.arange(rows, device=topk_ids.device) < k
        return _masked(topk_ids, decode), _masked(topk_ids[:k], ~decode[:k])
    a4_ids = torch.empty((rows, top_k), dtype=topk_ids.dtype, device=topk_ids.device)
    a16_ids = torch.empty((k, top_k), dtype=topk_ids.dtype, device=topk_ids.device)
    total, block = rows * top_k, 1024
    # The router's IDs may be a strided view: read them by stride.
    _split_ids_kernel[(triton.cdiv(total, block),)](
        topk_ids,
        a4_ids,
        a16_ids,
        count,
        total,
        k,
        topk_ids.stride(0),
        topk_ids.stride(1),
        TOPK=top_k,
        BLOCK=block,
    )
    return a4_ids, a16_ids


def run_count_split(x, topk_weights, topk_ids, k, count, run_a4, run_a16):
    """A call above the bound with a GPU decode count: A4 on all rows, A16 on
    the first `k` rows, each with the other rows' IDs set to -1; a masked row
    is +0, so one add merges the outputs."""
    a4_ids, a16_ids = split_ids(topk_ids, count, k)
    out = run_a4(x, topk_weights, a4_ids)
    out[:k].add_(run_a16(x[:k], topk_weights[:k], a16_ids))
    return out


def run_mask_split(x, topk_weights, topk_ids, mask, k, run_a4, run_a16):
    """DP + EP: A16 on the first `k` decode rows of the gathered `mask`
    (stable sort, decode rows first), A4 on all other rows."""
    order = torch.sort((~mask).to(torch.int8), stable=True).indices[:k]
    sel = mask.index_select(0, order)
    a4_skip = torch.zeros_like(mask).index_copy_(0, order, sel)
    out = run_a4(x, topk_weights, _masked(topk_ids, a4_skip))
    a16 = run_a16(
        x.index_select(0, order),
        topk_weights.index_select(0, order),
        _masked(topk_ids.index_select(0, order), ~sel),
    )
    return out.index_add_(0, order, a16)


def mark_decode_rows(topk_ids, decode: int, count: torch.Tensor | None, bound: int):
    """DP: add FLAG to the top-k IDs of this rank's decode rows (rows below the
    GPU `count`, else the first `decode` rows) before the all-gather. At
    most `bound` rows are marked, so the gathered A16 call (`bound` x DP
    rows) holds every marked row. Only a host split without a GPU count
    (rows above the bound that the host rule runs A16) leaves rows unmarked;
    they run A4."""
    index = torch.arange(topk_ids.shape[0], device=topk_ids.device, dtype=torch.int32)
    mask = (index < (decode if count is None else count)) & (index < bound)
    return topk_ids + mask.to(topk_ids.dtype).unsqueeze(1) * FLAG


def unmark_decode_rows(topk_ids):
    """DP: restore gathered IDs; returns (IDs, decode mask)."""
    mask = topk_ids[:, 0] >= FLAG // 2
    return topk_ids - mask.to(topk_ids.dtype).unsqueeze(1) * FLAG, mask


class RowSplit:
    """The decode/prefill split of one layer's calls (engine settings)."""

    def __init__(self, config, dp_size: int = 1):
        self.bound = decode_bound(config)
        self.capacity = decode_capacity(config)
        self.query = decode_query(config)
        self.single_request = config.scheduler_config.max_num_seqs == 1
        # A gathered DP + EP call holds the decode rows of every DP rank.
        self.gathered_bound = self.bound * dp_size

    def local(self, rows: int) -> tuple[int, torch.Tensor | None]:
        """(A16 rows, GPU decode count or None) of a call of one rank's rows.
        With the step's GPU count: the first min(rows, bound) rows go to the
        A16 call, whatever the count (static shapes, the same at capture and
        at every replay). Without one: the host rule, eager calls only. An
        eager call in a step whose count is for other consumers only
        (decode-only or warm-up steps, ForwardContext.decode_count_only) also
        takes the host rule: a decode-only step then runs one A16 call."""
        count = device_decode_count()
        if count is not None and (capturing() or not _count_only()):
            return min(rows, self.bound), count
        if capturing():
            raise RuntimeError(
                "PRQ/NVFP4 CuTe DSL MoE: a CUDA graph capture without the GPU "
                "decode count (Model Runner V2 writes it on every step)"
            )
        return decode_rows(rows, self.capacity, self.query, self.single_request), None

    def run(self, x, topk_weights, topk_ids, run_a4, run_a16, gathered_mask=None):
        """One call: A16 rows on `run_a16`, the other rows on `run_a4`."""
        rows = x.shape[0]
        if full_graph():
            # A FULL graph holds a uniform decode batch: one A16 call.
            return run_a16(x, topk_weights, topk_ids)
        if gathered_mask is not None:
            return run_mask_split(
                x,
                topk_weights,
                topk_ids,
                gathered_mask,
                self.gathered_bound,
                run_a4,
                run_a16,
            )
        decode, count = self.local(rows)
        if count is not None:
            return run_count_split(
                x, topk_weights, topk_ids, decode, count, run_a4, run_a16
            )
        if decode == rows:
            return run_a16(x, topk_weights, topk_ids)
        if decode == 0:
            return run_a4(x, topk_weights, topk_ids)
        # Host split (no GPU count): decode rows come first in a step. The
        # FlashInfer A4 kernel needs 16-byte aligned routing tensors; a row
        # slice of them can start off that alignment, so A4 gets copies.
        return torch.cat(
            [
                run_a16(x[:decode], topk_weights[:decode], topk_ids[:decode]),
                run_a4(
                    x[decode:],
                    topk_weights[decode:].clone(),
                    topk_ids[decode:].clone(),
                ),
            ]
        )


def graph_tuned_a16(runner):
    """Let the FlashInfer autotuner time the A16 runner with CUDA graph replay:
    decode replays in FULL graphs, and without graphs the host time of a small
    call hides its kernel time. The A16 op name is vLLM's own, so these entries
    do not mix with entries tuned without graphs."""
    runner.tuning_config = replace(runner.tuning_config, use_cuda_graph=True)
    return runner


def choose_a16_tactic(op: str, runner, inputs):
    from flashinfer.autotuner import AutoTuner

    return AutoTuner.get().choose_one(op, [runner], runner.tuning_config, inputs)[1]


def tuning() -> bool:
    from flashinfer.autotuner import AutoTuner

    return AutoTuner.get().is_tuning_mode


# ---------------------------------------------------------------- PRQ experts
def kernel_tensors(seeds: torch.Tensor, scales: torch.Tensor):
    """The FlashInfer operands (no copy): PRQ seed bytes (uint8) as they are,
    E4M3 scales viewed as uint8."""
    if seeds.dtype != torch.uint8:
        raise ValueError(f"PRQ CuTe DSL seeds must be uint8 bytes, got {seeds.dtype}")
    return seeds.contiguous(), scales.contiguous().view(torch.uint8)


class PrqCuteDslMoE:
    """PRQ ReLU2 experts on SM100: A4 prefill rows, A16 decode rows."""

    def __init__(
        self,
        w13_seeds: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_seeds: torch.Tensor,
        w2_scales: torch.Tensor,
        *,
        recipe,
        split: RowSplit,
        num_experts: int | None = None,
        local_expert_offset: int = 0,
        top_k: int = 1,
        weight_scales_2: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Seeds and scales hold the local experts in the ModelOpt PRQ layout;
        `num_experts` is the global expert count (expert parallelism).
        `weight_scales_2` are the per-expert ModelOpt weight_scale_2 values
        (w13, w2; float32 [local experts] each), None for 1."""
        from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper
        from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoEW4A16Runner
        from flashinfer.tllm_enums import ActivationType

        algo = recipe.codec.quant_algo
        self.a4_mode, self.a16_mode = PRQ_QUANT_MODES[algo]
        self.split = split
        self.device = w13_seeds.device
        self.local_experts = w13_seeds.shape[0]
        self.num_experts = num_experts or self.local_experts
        self.local_expert_offset = local_expert_offset
        self.hidden = recipe.codec.in_features(w13_seeds.shape[2])
        self.intermediate = recipe.codec.in_features(w2_seeds.shape[2])
        if w13_seeds.shape[1] != self.intermediate or w2_seeds.shape[1] != self.hidden:
            raise ValueError("PRQ CuTe DSL MoE: w13 and w2 shapes do not match")
        if self.hidden % 128 or self.intermediate % 128:
            raise ValueError("PRQ CuTe DSL MoE needs H and I divisible by 128")
        self.w13, self.w13_scale = kernel_tensors(w13_seeds, w13_scales)
        self.w2, self.w2_scale = kernel_tensors(w2_seeds, w2_scales)
        codebook = {"prq1_codebook": recipe.codebook} if algo == "PRQ1" else {}
        common = dict(
            num_experts=self.num_experts,
            top_k=top_k,
            num_local_experts=self.local_experts,
            local_expert_offset=local_expert_offset,
            use_fused_finalize=False,
            activation_type=ActivationType.Relu2.value,
            swap_ab=True,
            **codebook,
        )
        self.a4 = CuteDslMoEWrapper(
            hidden_size=self.hidden,
            intermediate_size=self.intermediate,
            quant_mode=self.a4_mode,
            device=str(self.device),
            **common,
        )
        self.a16 = graph_tuned_a16(
            CuteDslFusedMoEW4A16Runner(**{PRQ_A16_FLAGS[algo]: True}, **common)
        )
        suffix = f"::{recipe.codebook}" if algo == "PRQ1" else ""
        self.a16_op = f"vllm::prq_cutedsl::{self.a16_mode}::Relu2{suffix}"
        # Unit activation global scale: block scale = amax / 6.
        self.unit = torch.ones(1, dtype=torch.float32, device=self.device)
        # Per-expert alphas. A16: weight_scale_2. A4: weight_scale_2 x the
        # activation global of the GEMM input (unit for x and for the FC2
        # input).
        if weight_scales_2 is None:
            ones = torch.ones(self.local_experts, dtype=torch.float32)
            weight_scales_2 = (ones, ones)
        self.w13_alpha, self.w2_alpha = (
            s.to(self.device, torch.float32).reshape(-1).contiguous()
            for s in weight_scales_2
        )
        if self.w13_alpha.numel() != self.local_experts or (
            self.w2_alpha.numel() != self.local_experts
        ):
            raise ValueError("PRQ CuTe DSL MoE: one weight_scale_2 per local expert")
        self.w13_alpha_a4 = self.w13_alpha * self.unit
        self.w2_alpha_a4 = self.w2_alpha * self.unit
        self.a16_tuned = False

    def run_a4(self, x, topk_weights, topk_ids):
        from flashinfer import fp4_quantize

        if not self.a16_tuned and tuning():
            # vLLM's autotune pass is a prefill-shaped step: tune the A16 op too.
            rows = min(x.shape[0], self.split.gathered_bound)
            self.run_a16(x[:rows], topk_weights[:rows], topk_ids[:rows])
            self.a16_tuned = True
        xq, x_sf = fp4_quantize(x, self.unit, 16, False, False)
        x_sf = x_sf.view(torch.uint8).reshape(x.shape[0], self.hidden // 16)
        return self.a4.run(
            xq,
            x_sf,
            topk_ids,
            topk_weights,
            self.w13,
            self.w13_scale,
            self.w13_alpha_a4,
            self.unit,
            self.w2,
            self.w2_scale,
            self.w2_alpha_a4,
        )

    def run_a16(self, x, topk_weights, topk_ids):
        out = torch.empty_like(x)
        inputs = [
            x,
            topk_ids,
            topk_weights,
            self.w13,
            self.w13_scale,
            self.w13_alpha,
            self.w2,
            self.w2_scale,
            self.w2_alpha,
            out,
        ]
        return self.a16(inputs, tactic=choose_a16_tactic(self.a16_op, self.a16, inputs))

    def __call__(self, x, topk_weights, topk_ids, gathered_mask=None):
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.hidden:
            raise ValueError("PRQ CuTe DSL MoE requires BF16 [tokens, hidden] input")
        if not x.shape[0]:
            return torch.empty_like(x)
        # FlashInfer reads contiguous routing tensors (a router may return a
        # strided view).
        return self.split.run(
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            self.run_a4,
            self.run_a16,
            gathered_mask,
        )

    def dense(self, x: torch.Tensor) -> torch.Tensor:
        """A 1-expert call (shared expert): every row to expert 0, weight 1."""
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        ids = torch.zeros(x.shape[0], 1, dtype=torch.int32, device=x.device)
        weights = torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device)
        return self(x, weights, ids).view(shape)

    def warmup(self, sizes, top_k: int) -> None:
        """Compile and run A16 at every FULL graph size before capture (FULL
        graphs run A16 only), and A4 once."""
        for rows in sorted(set(sizes) | {1}):
            x = torch.zeros(rows, self.hidden, dtype=torch.bfloat16, device=self.device)
            ids = (
                (
                    torch.arange(rows * top_k, device=self.device) % self.local_experts
                    + self.local_expert_offset
                )
                .to(torch.int32)
                .reshape(rows, top_k)
            )
            weights = torch.full(
                (rows, top_k), 1 / top_k, dtype=torch.float32, device=self.device
            )
            self.run_a16(x, weights, ids)
            if rows == 1:
                self.run_a4(x, weights, ids)


def dp_gathered_moe(runtime: PrqCuteDslMoE, x, topk_weights, topk_ids):
    """DP + EP: all-gather this rank's rows with their routes over the EP group,
    run the local experts on all rows, and reduce-scatter the outputs (the
    allgather_reducescatter dispatch and combine)."""
    from vllm.distributed import get_ep_group

    group = get_ep_group()
    # The all-gather reads raw storage: a strided router view would mix rows.
    topk_weights = topk_weights.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    if full_graph():
        # Every DP rank runs the same FULL decode graph: all rows A16, no marks.
        x, topk_weights, topk_ids = group.dispatch(
            x, topk_weights, topk_ids.contiguous()
        )
        out = runtime.run_a16(x, topk_weights.to(torch.float32), topk_ids)
        return group.combine(out)
    decode, count = runtime.split.local(x.shape[0])
    marked = mark_decode_rows(topk_ids, decode, count, runtime.split.bound)
    x, topk_weights, marked = group.dispatch(x, topk_weights, marked)
    topk_ids, mask = unmark_decode_rows(marked)
    return group.combine(runtime(x, topk_weights, topk_ids, mask))


# ------------------------------------------------- NVFP4 A16 decode rows
def nvfp4_a16_reason(method, config) -> str | None:
    """Why ModelOpt NVFP4 experts on the FlashInfer CuTe DSL backend keep W4A4
    decode rows; None when decode rows run W4A16 on the same weights (the
    W4A16 runner reads the NVFP4 weights and block scales as they are)."""
    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    if method.nvfp4_backend != NvFp4MoeBackend.FLASHINFER_CUTEDSL:
        return f"backend {getattr(method.nvfp4_backend, 'value', method.nvfp4_backend)}"
    if method.use_a16 or method.per_token_activation or method.csf_scales:
        return "not a per-tensor W4A4 checkpoint with plain scales"
    if envs.VLLM_STRICT_QUANT_SCHEME:
        return "VLLM_STRICT_QUANT_SCHEME"
    if envs.VLLM_BATCH_INVARIANT:
        # The activation format of a row depends on the other rows of the step.
        return "VLLM_BATCH_INVARIANT"
    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY:
        return "routing simulation"
    if not cutedsl_moe_supported():
        return "no FlashInfer CuTe DSL W4A16 MoE on this device"
    moe = method.moe
    if moe.in_dtype != torch.bfloat16 or moe.has_bias:
        return "not BF16 bias-free experts"
    if moe.activation == MoEActivation.SITU:
        return "SiTU activation"
    parallel = moe.moe_parallel_config
    if parallel.dp_size != 1 or parallel.pcp_size != 1 or parallel.enable_eplb:
        # The A4 call runs the modular kernel's own DP dispatch.
        return "data or context parallelism, or EPLB"
    if config is None:
        return "no engine config"
    if getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1:
        return "decode context parallelism"
    if getattr(config.compilation_config.cudagraph_mode, "name", None) == "FULL":
        return "cudagraph_mode=FULL captures mixed batches"
    if config.lora_config is not None:
        return "LoRA"
    from vllm.model_executor.model_loader.reload.lifecycle import weight_update_reason

    # Weight updates are refused with W4A16 decode rows (check_weight_reload).
    if (reason := weight_update_reason(config)) is not None:
        return reason
    reason = runner_count_reason(config)
    if reason is not None:
        return f"no GPU decode count: {reason}"
    if getattr(config, "speculative_config", None) is not None:
        # A draft model step has no GPU decode count, and the calls run inside
        # the piecewise graphs, which need one.
        return "speculative decoding"
    if getattr(config.compilation_config, "use_breakable_cudagraph", False):
        # A breakable graph would capture the split of one step.
        return "breakable CUDA graphs"
    return None


class NvFp4CuteDslA16:
    """W4A16 decode rows over the NVFP4 CuTe DSL expert tensors; the other rows
    run the method's W4A4 modular kernel."""

    def __init__(self, layer, method, config):
        from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoEW4A16Runner

        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
            activation_to_flashinfer_int,
        )

        moe, quant = method.moe, method.moe_quant_config
        self.layer, self.method, self.split = layer, method, RowSplit(config)
        swiglu: dict = {}
        if moe.activation == MoEActivation.SILU:
            swiglu = {"swiglu_limit": quant.gemm1_clamp_limit}
        elif moe.activation in (
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ):
            swiglu = {
                "swiglu_alpha": quant.gemm1_alpha,
                "swiglu_beta": quant.gemm1_beta,
                "swiglu_limit": quant.gemm1_clamp_limit,
            }
        local = moe.num_local_experts
        self.runner = graph_tuned_a16(
            CuteDslFusedMoEW4A16Runner(
                num_experts=moe.num_experts,
                top_k=moe.experts_per_token,
                num_local_experts=local,
                local_expert_offset=moe.moe_parallel_config.ep_rank * local,
                use_fused_finalize=False,
                output_dtype=torch.bfloat16,
                activation_type=activation_to_flashinfer_int(moe.activation),
                **{k: v for k, v in swiglu.items() if v is not None},
            )
        )
        self.op = f"vllm::nvfp4_cutedsl::w4a16::{moe.activation.name}"
        self.tuned = False
        self.w13_alpha: torch.Tensor | None = None
        self.w2_alpha: torch.Tensor | None = None
        self.refresh_alphas()

    def refresh_alphas(self) -> None:
        """Weight-only global scales of the A16 runner. The A4 kernel folds the
        input scales into weight_scale_2, so these divide them out. Computed
        when the runner is built (weight reloads are refused, see
        ModelOptNvFp4FusedMoE.check_weight_reload); a refresh writes in place,
        so captured graphs read the new values."""
        layer = self.layer
        alphas = [
            (scale_2 / input_scale).float().reshape(-1).contiguous()
            for scale_2, input_scale in (
                (layer.w13_weight_scale_2, layer.w13_input_scale),
                (layer.w2_weight_scale_2, layer.w2_input_scale),
            )
        ]
        if self.w13_alpha is None or self.w2_alpha is None:
            self.w13_alpha, self.w2_alpha = alphas
            return
        self.w13_alpha.copy_(alphas[0])
        self.w2_alpha.copy_(alphas[1])

    def run_a16(self, x, topk_weights, topk_ids):
        quant, out, layer = (
            self.method.moe_quant_config,
            torch.empty_like(x),
            self.layer,
        )
        inputs = [
            x,
            topk_ids,
            topk_weights,
            layer.w13_weight,
            quant.w1_scale,
            self.w13_alpha,
            layer.w2_weight,
            quant.w2_scale,
            self.w2_alpha,
            out,
        ]
        return self.runner(
            inputs, tactic=choose_a16_tactic(self.op, self.runner, inputs)
        )

    def run_a4(self, x, topk_weights, topk_ids):
        if not self.tuned and tuning():
            rows = min(x.shape[0], self.split.bound)
            self.run_a16(x[:rows], topk_weights[:rows], topk_ids[:rows])
            self.tuned = True
        out = self.method.apply_a4(self.layer, x, topk_weights, topk_ids)
        if not isinstance(out, torch.Tensor):
            raise RuntimeError("NVFP4 CuTe DSL A16 decode needs a finalized MoE output")
        return out

    def __call__(self, x, topk_weights, topk_ids):
        if not x.shape[0]:
            return torch.empty_like(x)
        # FlashInfer reads contiguous routing tensors (a router may return a
        # strided view).
        return self.split.run(
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            self.run_a4,
            self.run_a16,
        )

    def warmup(self, sizes) -> None:
        """Compile and run A16 at every FULL (decode) graph size before capture."""
        moe = self.method.moe
        device, top_k = self.layer.w13_weight.device, moe.experts_per_token
        offset = moe.moe_parallel_config.ep_rank * moe.num_local_experts
        sizes = {s for s in sizes if s <= self.split.capacity}
        for rows in sorted(sizes | {1}):
            x = torch.zeros(rows, moe.hidden_dim, dtype=torch.bfloat16, device=device)
            ids = (
                (
                    torch.arange(rows * top_k, device=device) % moe.num_local_experts
                    + offset
                )
                .to(torch.int32)
                .reshape(rows, top_k)
            )
            weights = torch.full(
                (rows, top_k), 1 / top_k, dtype=torch.float32, device=device
            )
            self.run_a16(x, weights, ids)
