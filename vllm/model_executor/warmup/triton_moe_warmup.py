# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up Triton MoE GEMMs and optionally tune decode route grouping.

`fused_moe_kernel` is the expert GEMM whenever DeepGEMM declines the shape.
The most common case is `N <= 512`, which every shard of a model with a
small `moe_intermediate_size` hits at high TP -- GLM-5.2-FP8 at TP=8 gives
`N=256`, so its MoE runs on Triton for every request.

Startup never compiles every variant that real batches select. Two things
vary with the token count `M`: the tile config, and the 16-divisibility of
`EM` and `num_valid_tokens`, which Triton specializes on. Profiling and
CUDA graph capture only reach a few of the combinations, so the first request
landing on an uncompiled one pays the Triton JIT mid-serving.

This walks the `M` values that can select a distinct tile config, each
paired with a neighbour that flips the 16-divisibility of
`num_valid_tokens` so both divisibility variants get compiled, and runs
the expert GEMMs once for every value.
"""

import statistics
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# M values that can select a distinct tile config: the union of the tuned
# config-file keys and the `get_default_config` breakpoints. Larger batches
# reuse the largest entry's config.
_WARMUP_M_GRID = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
)


def _triton_experts(module: torch.nn.Module) -> "TritonExperts | None":
    """Return the TritonExperts instance this MoE layer can dispatch to."""
    from vllm.model_executor.layers.fused_moe.experts.fallback import FallbackExperts
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    if not isinstance(module, MoERunner):
        return None

    moe_kernel = getattr(module._quant_method, "moe_kernel", None)
    experts = getattr(getattr(moe_kernel, "impl", None), "fused_experts", None)
    if isinstance(experts, FallbackExperts):
        experts = experts.fallback_experts
    return experts if isinstance(experts, TritonExperts) else None


def _triton_layers(
    model: torch.nn.Module,
) -> Iterator[tuple["TritonExperts", "RoutedExperts"]]:
    for module in model.modules():
        if (experts := _triton_experts(module)) is not None:
            yield experts, module.routed_experts


def _naive_block_assignment_max_m(
    global_num_experts: int,
    top_k: int,
    expert_map: torch.Tensor | None,
) -> int:
    """Largest M that still takes the naive block assignment path.

    Mirrors the condition in `_prepare_expert_assignment`, which is a
    `naive_block_assignment` constexpr to the kernel.
    """
    if expert_map is not None:
        return 0
    return global_num_experts // (top_k * 4)


def _divisibility_companion(m: int, top_k: int, max_tokens: int) -> int | None:
    """An M near `m` whose `num_valid_tokens` flips 16-divisibility.

    `num_valid_tokens` is `M * top_k`, and Triton keys its 16-divisibility
    separately, so a tile config needs both a divisible and a non-divisible
    representative. `m + 1` does not guarantee that: with `top_k=1` neither
    24 nor 25 is divisible. Scan the 16 neighbours that span every residue,
    preferring larger M but falling back to smaller ones at the token budget.

    Returns `None` when no neighbour flips the predicate, which happens when
    `top_k` is a multiple of 16 -- then `M * top_k` is always divisible and
    the non-divisible variant does not exist.
    """
    want_divisible = (m * top_k) % 16 != 0
    candidates = list(range(m + 1, m + 16 + 1)) + list(range(m - 1, m - 16 - 1, -1))
    for candidate in candidates:
        if not 0 < candidate <= max_tokens:
            continue
        if (((candidate * top_k) % 16) == 0) == want_divisible:
            return candidate
    return None


def _warmup_m_values(max_tokens: int, naive_max_m: int, top_k: int) -> list[int]:
    values: set[int] = set()

    def add_with_companion(m: int) -> None:
        if not 0 < m <= max_tokens:
            return
        values.add(m)
        companion = _divisibility_companion(m, top_k, max_tokens)
        if companion is not None:
            values.add(companion)

    for m in _WARMUP_M_GRID:
        if m > max_tokens:
            break
        add_with_companion(m)
    # The tile config just above the naive cutoff is shared by too few grid
    # entries to be guaranteed both divisibility classes, so pin it explicitly.
    add_with_companion(naive_max_m + 1)
    add_with_companion(max_tokens)
    return sorted(values)


def _sample_local_expert_ids(
    shape: tuple[int, int],
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Sample routed expert ids that this rank actually owns.

    `topk_ids` carries global ids. Under expert parallelism `expert_map`
    maps a global id to a local one, or to `-1` when the expert lives on
    another rank, and `moe_align_block_size` drops the invalid ones before the
    GEMMs. Sampling the local id range would therefore warm nothing on every
    rank whose slice does not start at 0, so draw from the owned global ids.

    Returns `None` when the rank owns no expert, since then there is no expert
    GEMM to warm.
    """
    if expert_map is None:
        return torch.randint(
            0, global_num_experts, shape, device=device, dtype=torch.int32
        )
    owned = torch.nonzero(expert_map >= 0, as_tuple=True)[0]
    if owned.numel() == 0:
        return None
    picks = torch.randint(0, owned.numel(), shape, device=device)
    return owned[picks].to(torch.int32)


def _usable_by_triton_kernel(
    experts: "TritonExperts",
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> bool:
    """Mirror the weight-scale asserts of `invoke_fused_moe_triton_kernel`.

    A layer can hold its live weights in the layout of another MoE kernel
    stack that owns it: on SM10x, DeepGEMM rewrites w13/w2 and their block
    scales into its packed scale-factor layout. Warming such a layer with a
    direct `apply` would trip the kernel's layout asserts and abort
    startup, while serving never routes the layer to Triton -- so the
    warmup must skip it instead.
    """
    quant_config = experts.quant_config
    block_shape = experts.block_shape
    if block_shape is None:
        return True
    if quant_config.use_int8_w8a16 or quant_config.use_int4_w4a16:
        # The kernel only allows a zero group size for these schemes.
        return block_shape[0] == 0
    if block_shape[0] == 0:
        return True
    for weight, scale in ((w13, experts.w1_scale), (w2, experts.w2_scale)):
        if scale is None:
            return False
        if (weight.size(-2) + block_shape[0] - 1) // block_shape[0] != scale.size(-2):
            return False
        if (weight.size(-1) + block_shape[1] - 1) // block_shape[1] != scale.size(-1):
            return False
    return True


def _warmup_expert_gemms(
    experts: "TritonExperts",
    layer: "RoutedExperts",
    max_tokens: int,
) -> None:
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input

    w13 = layer.w13_weight
    w2 = layer.w2_weight
    top_k = layer.top_k
    hidden_size = w2.size(1)
    device = w13.device
    act_dtype = layer.params_dtype
    quant_config = experts.quant_config

    if not _usable_by_triton_kernel(experts, w13, w2):
        logger.info_once(
            "Skipping Triton fused MoE warmup for a layer whose weight "
            "scales are laid out for another MoE kernel stack (e.g. "
            "DeepGEMM on SM10x); serving never routes it to Triton."
        )
        return

    m_values = _warmup_m_values(
        max_tokens,
        _naive_block_assignment_max_m(
            layer.global_num_experts, top_k, layer.expert_map
        ),
        top_k,
    )
    max_m = m_values[-1]

    # Spread tokens over the experts this rank owns so every expert block is
    # exercised and the token-to-block assignment matches a realistic batch.
    # Sampled before any buffer is allocated so a rank that owns no expert
    # returns without reserving memory.
    topk_ids = _sample_local_expert_ids(
        (max_m, top_k), layer.global_num_experts, layer.expert_map, device
    )
    if topk_ids is None:
        # No expert lives on this rank, so there is no expert GEMM to warm.
        return

    # Allocate for the largest M once and slice; `apply` resizes the
    # workspaces it is given, so an oversized buffer is fine.
    hidden_states = torch.zeros((max_m, hidden_size), device=device, dtype=act_dtype)
    topk_weights = torch.ones((max_m, top_k), device=device, dtype=torch.float32)
    # `apply` resizes its caches against the N `moe_problem_size` derives
    # from the weights (`w1.size(1)`, gate and up rows included) and
    # `_resize_cache` hard-asserts, so workspace_shapes must be handed the
    # full dim: `w13.size(1) // 2` under-allocates whenever
    # 2 * intermediate > hidden.
    workspace13_shape, workspace2_shape, output_shape = experts.workspace_shapes(
        max_m,
        w13.size(1),
        hidden_size,
        top_k,
        layer.global_num_experts,
        layer.local_num_experts,
        None,
        layer.activation,
    )
    workspace_dtype = experts.workspace_dtype(act_dtype)
    workspace13 = torch.zeros(workspace13_shape, device=device, dtype=workspace_dtype)
    workspace2 = torch.zeros(workspace2_shape, device=device, dtype=workspace_dtype)
    output = torch.zeros(output_shape, device=device, dtype=act_dtype)

    for num_tokens in m_values:
        # Match prepare(): some experts (e.g. NVFP4 emulation) quantize in apply().
        if experts.expects_unquantized_inputs:
            a1q, a1q_scale = hidden_states[:num_tokens], None
        else:
            a1q, a1q_scale = moe_kernel_quantize_input(
                hidden_states[:num_tokens],
                quant_config.a1_scale,
                quant_config.quant_dtype,
                quant_config.per_act_token_quant,
                quant_config.block_shape,
                quantization_emulation=experts.quantization_emulation,
            )
        experts.apply(
            output=output[:num_tokens],
            hidden_states=a1q,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights[:num_tokens],
            topk_ids=topk_ids[:num_tokens],
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            a1q_scale=a1q_scale,
            a2_scale=quant_config.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )


def triton_moe_warmup(worker: "Worker") -> None:
    """Compile the Triton fused MoE GEMMs for the tile configs used at runtime."""
    if not current_platform.is_cuda_alike():
        return
    if worker.model_runner.is_pooling_model:
        return

    # Above the largest grid entry the tile config no longer changes, so
    # there is nothing to gain from warming the full token budget.
    max_tokens = min(worker.scheduler_config.max_num_batched_tokens, _WARMUP_M_GRID[-1])
    if max_tokens <= 0:
        return

    # All MoE layers of a model share weight shapes, so one representative
    # per (w13, w2) shape pair covers every layer.
    layers: dict[tuple[torch.Size, torch.Size], tuple] = {}
    for experts, layer in _triton_layers(worker.get_model()):
        layers.setdefault(
            (layer.w13_weight.shape, layer.w2_weight.shape), (experts, layer)
        )

    if not layers:
        return

    logger.info_once(
        "Warming up Triton fused MoE kernels for %d weight shape(s).", len(layers)
    )
    with torch.inference_mode():
        for experts, layer in layers.values():
            try:
                _warmup_expert_gemms(experts, layer, max_tokens)
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    "Skipping Triton fused MoE warmup: out of memory while "
                    "building warmup activations."
                )
                break
        torch.accelerator.synchronize()


# Bound the size of temporary graphs and retained routing samples.
_MAX_ROWS = 16
_MAX_LAYERS = 8
_ExpertSample = Callable[[int, bool], torch.Tensor]


def _prefer_grouped(samples: list[_ExpertSample], m: int) -> bool:
    graphs = []
    outputs = []
    for grouped in (False, True):
        for run in samples:
            run(m, grouped)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = [run(m, grouped) for run in samples]
        graph.replay()
        outputs.append(output)
        graphs.append(graph)

    direct, grouped_output = (torch.stack(out) for out in outputs)
    if not torch.isfinite(direct).all() or not torch.equal(direct, grouped_output):
        return False

    # Alternate order to reduce bias from a warm cache. Keep the default on ties.
    order = (0, 1, 1, 0) * 3
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(order) + 1)]
    for event in events:
        event.record()
    for event, i in zip(events[:-1], order):
        event.record()
        graphs[i].replay()
    events[-1].record()
    events[-1].synchronize()
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    direct_ms, grouped_ms = (
        statistics.median(t for j, t in zip(order, times) if j == i) for i in (0, 1)
    )
    return grouped_ms > 0 and direct_ms > 1.02 * grouped_ms


class AssignmentTuner:
    """Use the first warmup decode step to choose which graph sizes group routes."""

    def __init__(self, experts: list["TritonExperts"], sizes: list[int], vocab: int):
        self.experts = experts
        self.sizes = sizes
        self.vocab = vocab
        self.samples: list[_ExpertSample] = []

    @classmethod
    def for_runner(
        cls, runner: "GPUModelRunner", num_reqs: int
    ) -> "AssignmentTuner | None":
        cfg = runner.vllm_config
        if (
            not cfg.kernel_config.enable_triton_moe_assignment_tuning
            or not cfg.kernel_config.enable_jit_warmup
            or cfg.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or cfg.model_config.enforce_eager
            or not current_platform.is_cuda()
            or current_platform.is_integrated_gpu(
                torch.accelerator.current_device_index()
            )
            or envs.VLLM_BATCH_INVARIANT
            or cfg.parallel_config.world_size_across_dp != 1
            or cfg.parallel_config.enable_expert_parallel
            or cfg.lora_config is not None
            or cfg.speculative_config is not None
            or runner.is_pooling_model
            or runner.is_encoder_decoder
            or runner.model_config.is_multimodal_model
            or cfg.model_config.dtype != torch.bfloat16
        ):
            return None

        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _weights_host_resident,
        )

        experts = []
        shape = None
        for impl, layer in _triton_layers(runner.get_model()):
            w1, w2 = layer.w13_weight, layer.w2_weight
            key = (w1.shape, w2.shape, layer.top_k, layer.activation)
            if (
                type(impl) is not TritonExperts
                or impl.quant_dtype is not None
                or impl.defer_finalize
                or impl.post_gemm2_hook is not None
                or layer.expert_map is not None
                or not all(w.is_cuda and w.dtype == torch.bfloat16 for w in (w1, w2))
                or _weights_host_resident(w1, w2)
                or (shape is not None and key != shape)
            ):
                return None
            shape = key
            experts.append(impl)

        if shape is None:
            return None
        w1_shape, _, top_k, _ = shape
        limit = min(
            num_reqs, _MAX_ROWS, _naive_block_assignment_max_m(w1_shape[0], top_k, None)
        )
        captured = cfg.compilation_config.decode_cudagraph_capture_request_sizes
        sizes = [m for m in captured or () if 1 < m <= limit]
        if not sizes:
            return None
        return cls(experts, sizes, runner.model_config.get_vocab_size())

    def prompt(self, index: int, length: int) -> list[int]:
        # Identical prompts artificially favor expert reuse.
        return [(index * length + j) % self.vocab for j in range(length)]

    @contextmanager
    def collect(self) -> Generator[None]:
        selected = self.experts[:_MAX_LAYERS]
        for expert in selected:
            expert.assignment_tuner = self
        try:
            yield
        finally:
            for expert in selected:
                expert.assignment_tuner = None

    def record(
        self,
        expert: "TritonExperts",
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        activation: "MoEActivation",
        weight_input: bool,
    ) -> None:
        # Only the first call per layer counts towards the sample budget.
        expert.assignment_tuner = None
        count = max(self.sizes)
        if x.size(0) < count:
            return
        try:
            # Vary the sampled requests across layers, retaining each row's scores.
            start = min(len(self.samples) * count % x.size(0), x.size(0) - count)
            x, scores, ids = (
                t.narrow(0, start, count).clone() for t in (x, scores, ids)
            )
        except torch.cuda.OutOfMemoryError:
            return

        def run(m: int, grouped: bool) -> torch.Tensor:
            e, n, h = w1.shape
            ws1, ws2, out = expert.workspace_shapes(
                m, n, h, ids.size(1), e, e, None, activation
            )
            output = x.new_empty(out)
            expert.force_grouped_for_tuning = grouped
            try:
                expert.apply(
                    output=output,
                    hidden_states=x[:m],
                    w1=w1,
                    w2=w2,
                    topk_weights=scores[:m],
                    topk_ids=ids[:m],
                    activation=activation,
                    global_num_experts=e,
                    expert_map=None,
                    a1q_scale=None,
                    a2_scale=None,
                    workspace13=x.new_empty(ws1),
                    workspace2=x.new_empty(ws2),
                    expert_tokens_meta=None,
                    apply_router_weight_on_input=weight_input,
                )
            finally:
                expert.force_grouped_for_tuning = False
            return output

        self.samples.append(run)

    def tune(self) -> None:
        if len(self.samples) != min(len(self.experts), _MAX_LAYERS):
            return
        start = time.perf_counter()
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                selected = frozenset(
                    m for m in self.sizes if _prefer_grouped(self.samples, m)
                )
        except torch.cuda.OutOfMemoryError:
            logger.warning("Skipping Triton MoE assignment tuning due to OOM.")
            return
        for expert in self.experts:
            expert.grouped_decode_sizes = selected
        logger.info(
            "Triton MoE assignment tuning took %.3f s, grouped decode sizes: %s",
            time.perf_counter() - start,
            sorted(selected),
        )
