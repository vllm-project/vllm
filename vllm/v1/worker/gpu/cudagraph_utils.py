# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import itertools
from collections import defaultdict
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import groupby, product
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn as nn
from torch.distributed import ReduceOp
from tqdm import tqdm

from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphWrapper,
    is_breakable_cudagraph_enabled,
)
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper
from vllm.compilation.cudagraph_pool import (
    capture_outside_cumem_pool,
    capture_pool,
)
from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_world_group,
    graph_capture,
    is_global_first_rank,
)
from vllm.distributed.utils import all_reduce_int
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.hisparse.binding import unbind_hisparse_caches
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_policy import (
    Action,
    Capture,
    Evict,
    RuntimeGraphPolicy,
    make_runtime_graph_policy,
)
from vllm.v1.worker.gpu.cudagraph_warmup import descs_to_warm
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    set_dummy_context,
)
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches
from vllm.v1.worker.utils import AttentionGroup, clear_layer_kv_caches

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.pcp_manager import PCPManager
    from vllm.v1.worker.gpu.pp_utils import PPHandler
    from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner

logger = init_logger(__name__)

_RUNTIME_GRAPH_MEMORY_FRACTION = 0.05


class AttentionState(NamedTuple):
    attn_metadata: dict[str, Any] | None
    slot_mappings: dict[str, torch.Tensor]


@dataclass(frozen=True)
class BatchExecutionDescriptor:
    """Describes the shape of the batch and CG mode to run; this is used to make shape
    matches between the capture and runtime."""

    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None  # None means no request padding is needed (PIECEWISE graphs)
    uniform_token_count: int | None = None
    # Upper bound on per-request query length. Varlen decode graphs leave
    # uniform_token_count unset; the runner passes None for batches that are
    # not decode-graph eligible, even if their queries fit within the bound.
    max_query_len: int | None = None
    num_active_loras: int = 0
    # Number of microbatches the batch is split into (DBO). 1 means no splitting.
    num_ubatches: int = 1

    def dummy_num_reqs(self, max_num_reqs: int) -> int:
        return self.num_reqs or min(self.num_tokens, max_num_reqs)


def make_cudagraph_stats(
    batch_desc: BatchExecutionDescriptor, num_tokens: int, is_decode: bool
) -> CUDAGraphStat:
    return CUDAGraphStat(
        num_unpadded_tokens=num_tokens,
        num_padded_tokens=batch_desc.num_tokens,
        num_paddings=batch_desc.num_tokens - num_tokens,
        runtime_mode=str(batch_desc.cg_mode),
        is_decode=is_decode,
    )


CreateForwardFn = Callable[[BatchExecutionDescriptor], Callable[[CUDAGraphMode], None]]


def _is_compatible(
    desc: BatchExecutionDescriptor,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    num_active_loras: int,
    max_query_len: int | None,
    num_ubatches: int,
) -> bool:
    # desc.uniform_token_count=None (PIECEWISE) can handle any uniform_token_count
    # desc.num_reqs=None means no request padding needed (PIECEWISE)
    # desc.max_query_len=None means the graph does not constrain query length; a
    # caller that does not track max_query_len must not match one that does
    # A graph captured for N microbatches can only serve a batch split N ways.
    return (
        (
            desc.uniform_token_count is None
            or desc.uniform_token_count == uniform_token_count
        )
        and (
            desc.max_query_len is None
            or (max_query_len is not None and desc.max_query_len >= max_query_len)
        )
        and (desc.num_reqs is None or desc.num_reqs >= num_reqs)
        and desc.num_tokens >= num_tokens
        and desc.num_active_loras == num_active_loras
        and desc.num_ubatches == num_ubatches
    )


def has_compiled_submodule(model: nn.Module) -> bool:
    """Whether any submodule is an active @support_torch_compile module."""
    return any(
        isinstance(m, TorchCompileWithNoGuardsWrapper)
        and not getattr(m, "do_not_compile", True)
        for m in model.modules()
    )


@contextmanager
def capture_while_body(pred: torch.Tensor) -> Generator[None]:
    """Captures the enclosed work as the body of a CUDA graph WHILE node.

    The body runs while `pred` is true. `pred` is read before the first iteration
    and after every iteration, so the body must leave it updated.
    """
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_while_node(pred)
    # PyTorch captures the body on a stream it makes current in C++, which the
    # current_stream() that vLLM caches does not follow.
    torch.cuda.set_stream(torch.cuda.current_stream())
    yield
    graph.set_conditional_handle_for_current_node(pred)
    graph.end_capture_to_conditional_node()
    torch.cuda.set_stream(torch.cuda.current_stream())


class CudaGraphManager:
    """Captures and dispatches the CUDA graphs of one runner.

    Uniform decode batches of query length `q` take graphs of `n` requests, for
    each `q` in `decode_query_lens` and `n` in `decode_request_sizes` (default
    `decode_cudagraph_capture_request_sizes`) up to the requests `q` maps to.
    With `varlen_decode` (adaptive verification) they take token-keyed graphs of
    `get_varlen_decode_cudagraph_token_sizes` instead. Other batches, and all
    batches when one routine runs every batch, take token-keyed graphs of
    `prefill_cudagraph_capture_token_sizes`.
    """

    runtime_policy: RuntimeGraphPolicy[BatchExecutionDescriptor] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: "UBatchRunner | None" = None,
        decode_request_sizes: Sequence[int] | None = None,
        runtime_capture: bool = False,
    ):
        self.vllm_config = vllm_config
        self.decode_request_sizes = decode_request_sizes
        self.device = device
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.compilation_config = vllm_config.compilation_config
        assert self.compilation_config is not None
        self.cudagraph_mode = cudagraph_mode
        # Uniform decode query length -> the most requests a batch of it has.
        self.decode_max_reqs = {
            q: min(max_reqs, self.max_num_reqs)
            for q, max_reqs in sorted(decode_query_lens.items())
        }
        # Widest decode query; varlen decode graphs take 1..this many per request.
        self.decode_query_len = max(self.decode_max_reqs)
        self.varlen_decode = varlen_decode
        # DBO supports FULL CUDA graphs only.
        self.ubatch_runner = ubatch_runner

        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank
        self.lora_capture_cases = lora_capture_cases or [0]
        # Precompute actual num_active_loras -> captured case mapping so that
        # dispatch() is a plain dict lookup instead of a per-call bisect.
        self._lora_dispatch_map, self._max_lora_case = self._build_lora_dispatch_map()

        self.graphs: dict[BatchExecutionDescriptor, torch.cuda.CUDAGraph] = {}
        self.pool = current_platform.get_global_graph_pool() if cudagraph_mode else None
        rt = self.compilation_config.runtime_cudagraph_config
        # A derived `max_graphs` is also capped so its reserve fits this
        # fraction of device memory at the probed per-graph cost.
        self._budget_max_graphs = rt.max_graphs is None
        if runtime_capture and rt.enabled:
            max_graphs = rt.max_graphs
            if max_graphs is None:
                grid = self.compilation_config.decode_cudagraph_capture_request_sizes
                captured = {n for n in grid or [] if n <= self.max_num_reqs}
                max_graphs = max(1, min(self.max_num_reqs - len(captured), 64))
            self.runtime_policy = make_runtime_graph_policy(
                rt.policy, max_graphs, rt.policy_kwargs
            )
        self._runtime_descs: set[BatchExecutionDescriptor] = set()
        self._uncapturable: set[BatchExecutionDescriptor] = set()
        # The stream of the last capture; graphs replayed inside these ones (in
        # their eager breaks) can capture on it to share the pool's free blocks.
        self.capture_stream: torch.cuda.Stream | None = None

        self._graphs_captured = False

        # Profiling hooks, set only by profile_cudagraph_memory() below: cap
        # FULL-mode capture at the N largest descriptors and record each
        # captured FULL graph's memory delta for extrapolation.
        self._max_full_descs_to_capture: int | None = None
        self._capture_mem_samples: list[int] | None = None
        # Probed at startup capture; the KV cache keeps the reserve free.
        self._runtime_graph_cost = 0

        # (num_tokens, num_active_loras) -> token-keyed descriptors to try.
        self._candidates: dict[tuple[int, int], list[BatchExecutionDescriptor]] = {}
        # (query_len, num_active_loras, num_ubatches) -> uniform decode
        # descriptors indexed by request count: entry n is the smallest graph
        # that takes n requests.
        self._decode_descs: dict[
            tuple[int, int, int], list[BatchExecutionDescriptor]
        ] = {}
        # Every decode graph of each key, startup and runtime.
        self._decode_groups: dict[
            tuple[int, int, int], list[BatchExecutionDescriptor]
        ] = {}
        self._capture_descs: dict[CUDAGraphMode, list[BatchExecutionDescriptor]] = {}

        # Breakable CUDA graph (PW CUDA graph without torch.compile)
        self.use_breakable_cg = (
            is_breakable_cudagraph_enabled(self.compilation_config)
            and self.cudagraph_mode.has_piecewise_cudagraphs()
        )
        self.breakable_cg_runner: BreakableCUDAGraphWrapper | None = None

        self._init_candidates()

    def _build_lora_dispatch_map(self) -> tuple[dict[int, int], int]:
        """Precompute actual num_active_loras -> effective captured case.

        Mirrors the num_tokens candidate expansion in `_init_candidates`:
        every possible active-LoRA count is mapped ahead of time to the
        smallest captured case that can serve it, so `dispatch` is a plain
        dict lookup instead of a per-call bisect.
        """
        captured_with_lora = sorted(c for c in self.lora_capture_cases if c > 0)
        if not captured_with_lora:
            return {}, 0
        dispatch_map: dict[int, int] = {}
        case_idx = 0
        for n in range(1, captured_with_lora[-1] + 1):
            while captured_with_lora[case_idx] < n:
                case_idx += 1
            dispatch_map[n] = captured_with_lora[case_idx]
        return dispatch_map, captured_with_lora[-1]

    def _resolve_effective_loras(self, num_active_loras: int) -> int:
        """Map an actual active-LoRA count to its captured graph case."""
        if num_active_loras <= 0 or not self._lora_dispatch_map:
            return num_active_loras
        # Counts above the largest captured case clamp to it.
        return self._lora_dispatch_map.get(num_active_loras, self._max_lora_case)

    def _maybe_ubatch_twin(
        self, desc: BatchExecutionDescriptor
    ) -> BatchExecutionDescriptor | None:
        """Return a microbatched capture candidate when eligible.

        Uniform query lengths preserve the captured request split. Use the DP
        dispatch thresholds so all ranks generate the same candidates.
        """
        if self.ubatch_runner is None or desc.cg_mode != CUDAGraphMode.FULL:
            return None
        if desc.num_reqs is None:
            return None
        uniform_token_count, remainder = divmod(desc.num_tokens, desc.num_reqs)
        if remainder or desc.uniform_token_count not in (None, uniform_token_count):
            return None
        parallel_config = self.vllm_config.parallel_config
        if (
            parallel_config.dbo_schedule == "all-reduce-overlap"
            and parallel_config.data_parallel_size == 1
        ):
            # On one DP rank, all-reduce-overlap runs split steps eagerly and
            # never dispatches two-microbatch CUDA graphs.
            return None
        num_ubatches = get_num_ubatches(parallel_config)
        if desc.num_tokens < num_ubatches:
            return None
        if not check_ubatch_thresholds(
            parallel_config, desc.num_tokens, uniform_decode=True
        ):
            return None
        return replace(
            desc, num_ubatches=num_ubatches, uniform_token_count=uniform_token_count
        )

    def _init_candidates(self) -> None:
        """Build the descriptors to capture and the dispatch tables."""
        if self.cudagraph_mode == CUDAGraphMode.NONE:
            return

        compilation_config = self.compilation_config
        prefill_sizes = sorted(
            compilation_config.prefill_cudagraph_capture_token_sizes or []
        )
        # A batch never holds more than max_num_reqs * max_model_len tokens.
        max_num_tokens = self.max_num_reqs * self.vllm_config.model_config.max_model_len
        if prefill_sizes and prefill_sizes[-1] > max_num_tokens:
            logger.warning(
                "Dropping %s from CUDA graph capture sizes: above "
                "max_num_seqs * max_model_len = %d.",
                [n for n in prefill_sizes if n > max_num_tokens],
                max_num_tokens,
            )
            prefill_sizes = [n for n in prefill_sizes if n <= max_num_tokens]
        decode_sizes = self.decode_request_sizes
        if decode_sizes is None:
            decode_sizes = compilation_config.decode_cudagraph_capture_request_sizes
        decode_sizes = decode_sizes or []
        decode_mode = self.cudagraph_mode.decode_mode()
        mixed_mode = self.cudagraph_mode.mixed_mode()
        separate_decode_routine = self.cudagraph_mode.separate_routine()

        decode_descs: list[BatchExecutionDescriptor] = []
        token_keyed_descs: list[BatchExecutionDescriptor] = []
        # With one routine for every batch, decode batches take token-keyed graphs.
        capture_decode = separate_decode_routine and decode_mode != CUDAGraphMode.NONE
        if capture_decode and self.varlen_decode:
            # Varlen decode graphs take any mix of 1..decode_query_len tokens per
            # request, worst case 1 token per request (or max_num_reqs).
            varlen_sizes = self.vllm_config.get_varlen_decode_cudagraph_token_sizes(
                self.decode_query_len
            )
            for num_tokens, num_active_loras in product(
                varlen_sizes, self.lora_capture_cases
            ):
                token_keyed_descs.append(
                    BatchExecutionDescriptor(
                        cg_mode=decode_mode,
                        num_tokens=num_tokens,
                        num_reqs=min(num_tokens, self.max_num_reqs),
                        max_query_len=self.decode_query_len,
                        num_active_loras=num_active_loras,
                    )
                )
        elif capture_decode:
            # Attention backends size CUDA graph buffers and pick graph-compatible
            # paths by the recorded max (e.g. FA3 max_num_splits, FlashInfer's
            # CUDA graph decode wrappers), so a wider graph would compute wrongly.
            # TODO(#59537): when multi-token drafters extend past the target's
            # cap, record their shapes in the recorded max too.
            decode_shapes = decode_cudagraph_capture_shapes(
                decode_sizes,
                self.decode_max_reqs,
                decode_cudagraph_capture_max_tokens(compilation_config),
            )
            for (n, q), num_active_loras in product(
                decode_shapes, self.lora_capture_cases
            ):
                desc = BatchExecutionDescriptor(
                    cg_mode=decode_mode,
                    num_tokens=n * q,
                    num_reqs=n,
                    uniform_token_count=q,
                    num_active_loras=num_active_loras,
                )
                decode_descs.append(desc)
                ubatch_desc = self._maybe_ubatch_twin(desc)
                if ubatch_desc is not None:
                    decode_descs.append(ubatch_desc)

        for num_tokens, num_active_loras in product(
            prefill_sizes, self.lora_capture_cases
        ):
            if mixed_mode:
                # for PIECEWISE graphs there is no limit on requests when replaying
                # i.e. no request padding is needed, so we leave it as None.
                # For breakable PW graphs, break-point kernels read the real batch
                # from the forward context; in-graph kernels handle the token padding
                # themselves from the padded slot_mapping (rows with slot == -1).
                num_reqs = None
                if mixed_mode == CUDAGraphMode.FULL:
                    num_reqs = min(num_tokens, self.max_num_reqs)
                desc = BatchExecutionDescriptor(
                    cg_mode=mixed_mode,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=num_active_loras,
                )
                token_keyed_descs.append(desc)

                ubatch_desc = self._maybe_ubatch_twin(desc)
                if ubatch_desc is not None:
                    token_keyed_descs.append(ubatch_desc)

        descs_by_mode: defaultdict[CUDAGraphMode, list[BatchExecutionDescriptor]] = (
            defaultdict(list)
        )
        for desc in decode_descs + token_keyed_descs:
            descs_by_mode[desc.cg_mode].append(desc)
        for mode, descs in descs_by_mode.items():
            descs.sort(key=lambda d: d.num_tokens, reverse=True)
            self._capture_descs[mode] = descs

        # A uniform decode batch looks up its request count among the graphs of
        # its own query length, so one query length never shadows another.
        for desc in decode_descs:
            self._decode_groups.setdefault(self._decode_key(desc), []).append(desc)
        for decode_key in self._decode_groups:
            self._rebuild_decode_table(decode_key)

        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            mode_descs = sorted(
                (d for d in token_keyed_descs if d.cg_mode == mode),
                key=lambda d: d.num_tokens,
            )
            for num_active_loras in self.lora_capture_cases:
                lora_descs = [
                    d for d in mode_descs if d.num_active_loras == num_active_loras
                ]
                current_range_start = 0
                for num_tokens, group in groupby(lora_descs, lambda d: d.num_tokens):
                    matching = list(group)
                    for i in range(current_range_start, num_tokens + 1):
                        key = (i, num_active_loras)
                        self._candidates.setdefault(key, []).extend(matching)
                    current_range_start = num_tokens + 1

    @staticmethod
    def _decode_key(desc: BatchExecutionDescriptor) -> tuple[int, int, int]:
        assert desc.uniform_token_count is not None
        return (desc.uniform_token_count, desc.num_active_loras, desc.num_ubatches)

    def _rebuild_decode_table(self, key: tuple[int, int, int]) -> None:
        table: list[BatchExecutionDescriptor] = []
        for desc in sorted(self._decode_groups[key], key=lambda d: d.num_tokens):
            assert desc.num_reqs is not None
            table.extend([desc] * (desc.num_reqs + 1 - len(table)))
        self._decode_descs[key] = table

    def _observe_runtime(
        self, desc: BatchExecutionDescriptor, num_reqs: int, num_tokens: int
    ) -> None:
        """Report the exact decode graph this batch would ideally replay."""
        assert self.runtime_policy is not None
        q = desc.uniform_token_count
        if q is None or desc.cg_mode != CUDAGraphMode.FULL or desc.num_ubatches != 1:
            return
        if num_tokens != num_reqs * q:
            return
        target = replace(desc, num_reqs=num_reqs, num_tokens=num_tokens)
        if target in self._uncapturable:
            return
        if target != desc:
            self.runtime_policy.observe(target, hit=False)
        elif desc in self._runtime_descs:
            self.runtime_policy.observe(target, hit=True)

    def runtime_actions(self) -> list[Action[BatchExecutionDescriptor]]:
        if self.runtime_policy is None:
            return []
        return self.runtime_policy.actions(frozenset(self._runtime_descs))

    def _set_runtime_graph(self, desc: BatchExecutionDescriptor, live: bool) -> None:
        key = self._decode_key(desc)
        if live:
            self._runtime_descs.add(desc)
            self._decode_groups.setdefault(key, []).append(desc)
        else:
            self._runtime_descs.remove(desc)
            self._decode_groups[key].remove(desc)
        self._rebuild_decode_table(key)

    def _size_runtime_graphs(self, cost: int, total_memory: int) -> None:
        """Reserve `cost` per runtime graph, shrinking a derived `max_graphs` to
        fit the memory budget. Without a probed cost nothing can be reserved, so
        runtime capture is turned off."""
        assert self.runtime_policy is not None
        if cost <= 0:
            logger.warning_once(
                "No FULL decode CUDA graph of two or more requests to size "
                "runtime CUDA graphs by; runtime capture is off."
            )
            self.runtime_policy = None
            return
        self._runtime_graph_cost = cost
        if self._budget_max_graphs:
            fit = int(_RUNTIME_GRAPH_MEMORY_FRACTION * total_memory)
            fit = fit // cost - self.runtime_policy.may_evict
            self.runtime_policy.max_graphs = max(
                1, min(self.runtime_policy.max_graphs, fit)
            )
        logger.info(
            "Reserving %.2f GiB for %d runtime CUDA graphs (%.0f MiB each)",
            self.runtime_graph_reserve() / 2**30,
            self.runtime_policy.max_graphs,
            cost / 2**20,
        )

    def runtime_graph_reserve(self) -> int:
        """`max_graphs` (plus one an evicting policy captures before evicting)
        times the probed cost of one graph in a private pool, an upper bound."""
        if (policy := self.runtime_policy) is None:
            return 0
        return (policy.max_graphs + policy.may_evict) * self._runtime_graph_cost

    def _runtime_probe_desc(self) -> BatchExecutionDescriptor | None:
        """The widest decode graph runtime capture can add: one request narrower
        than a startup decode graph, taking the one with the most tokens. None
        if no runtime graph can be captured."""
        probes = [
            replace(
                d,
                num_reqs=d.num_reqs - 1,
                num_tokens=(d.num_reqs - 1) * d.uniform_token_count,
            )
            for d in self._capture_descs.get(CUDAGraphMode.FULL, [])
            if d.uniform_token_count is not None
            and d.num_ubatches == 1
            and d.num_active_loras == 0
            and d.num_reqs is not None
            and d.num_reqs > 1
        ]
        # By the probe's own tokens: with dynamic speculative decoding, neither
        # the startup graph with the most requests nor the one with the most
        # tokens always leaves the widest probe.
        return max(probes, key=lambda d: d.num_tokens, default=None)

    def _probe_runtime_graph(self, create_forward_fn: CreateForwardFn) -> int:
        """Capture the probe decode graph into a private pool, free it, and
        return what it allocated plus what preparing its size keeps (e.g.
        attention backend state per batch size); 0 if there is none to probe."""
        probe = self._runtime_probe_desc()
        if probe is None:
            return 0
        assert probe.num_reqs is not None and probe.uniform_token_count is not None
        # Run the startup size first, so one-time state (e.g. the capture
        # stream's cuBLAS workspace) is not counted.
        n = probe.num_reqs + 1
        wider = replace(probe, num_reqs=n, num_tokens=n * probe.uniform_token_count)
        self._warmup_for_capture(create_forward_fn(wider))
        allocated = torch.accelerator.memory_allocated()
        forward_fn = create_forward_fn(probe)
        self._warmup_for_capture(forward_fn)
        forward_fn = create_forward_fn(probe)
        kept = torch.accelerator.memory_allocated() - allocated
        graph = torch.cuda.CUDAGraph()
        # torch.cuda.graph empties the cache on entry; do it first so the delta
        # is the pool's growth only.
        torch.accelerator.empty_cache()
        torch.accelerator.synchronize()
        before = torch.accelerator.memory_reserved()
        with (
            capture_pool(
                current_platform.graph_pool_handle(), self.vllm_config
            ) as pool,
            torch.cuda.graph(graph, pool, stream=self._capture_stream(probe)),
        ):
            forward_fn(CUDAGraphMode.FULL)
            get_offloader().join_after_forward()
        torch.accelerator.synchronize()
        cost = torch.accelerator.memory_reserved() - before + kept
        graph.reset()
        del graph
        return cost

    def apply_runtime_actions(
        self, capture: Callable[[BatchExecutionDescriptor], None]
    ) -> None:
        """Capture runtime graphs between steps, evicting only once every capture
        succeeded. A descriptor that fails to capture is never tried again."""
        actions = self.runtime_actions()
        captures = [a.desc for a in actions if isinstance(a, Capture)]
        if not actions or not self._uncapturable.isdisjoint(captures):
            return
        with gpu_sync_allowed():
            # Capture rewrites persistent input buffers the last step may read.
            torch.accelerator.synchronize()
            for desc in captures:
                # No gc during capture, which it can invalidate; keep the heap frozen.
                gc_enabled = gc.isenabled()
                gc.disable()
                try:
                    capture(desc)
                finally:
                    if gc_enabled:
                        gc.enable()
                if desc not in self._runtime_descs:
                    logger.warning("Could not capture runtime CUDA graph %s", desc)
                    self._uncapturable.add(desc)
                    assert self.runtime_policy is not None
                    self.runtime_policy.forget(desc)
                    if not self.runtime_policy.may_evict:
                        # Its per-size backend state stays; count it as a graph.
                        self.runtime_policy.max_graphs -= 1
                    return
            for action in actions:
                if isinstance(action, Evict):
                    self.evict_runtime_graph(action.desc)

    def evict_runtime_graph(self, desc: BatchExecutionDescriptor) -> None:
        self._set_runtime_graph(desc, live=False)
        self.graphs.pop(desc).reset()
        logger.info("Evicted runtime CUDA graph for %d requests", desc.num_reqs)

    @property
    def dp_size(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on scale.
        return self.vllm_config.parallel_config.data_parallel_size

    def release_graphs(self) -> None:
        """Drop the captured graphs so a later capture() can refill them.

        Elastic EP reallocates the MoE workspace when it grows, which leaves
        every captured graph holding a stale data pointer. `_capture_descs` is
        kept, so `needs_capture()` still reports the work to redo.
        """
        self.graphs.clear()
        for desc in list(self._runtime_descs):
            self._set_runtime_graph(desc, live=False)
        self._graphs_captured = False
        if self.breakable_cg_runner is not None:
            BreakableCUDAGraphWrapper.clear_all_graphs()

    def needs_capture(self) -> bool:
        return len(self._capture_descs) > 0

    def _warmup_for_capture(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        """Run the prepared forward eagerly before capturing this descriptor."""
        forward_fn(CUDAGraphMode.NONE)

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> torch.cuda.Stream:
        """Capture on the stream used by the microbatch threads."""
        if desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            return self.ubatch_runner.capture_stream
        return current_stream()

    @torch.inference_mode()
    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
        stream: torch.cuda.Stream | None = None,
        runtime_descs: list[BatchExecutionDescriptor] | None = None,
    ) -> None:
        """Capture CUDA graphs.

        Args:
            create_forward_fn: Factory that prepares inputs (OUTSIDE graph) and
                returns a forward_fn. For warmed FULL and breakable PIECEWISE
                descriptors, it is called again after warmup to prepare fresh
                attention metadata for capture.
            progress_bar_desc: Description shown on the capture progress bar.
            stream: Capture on this stream instead of a new one.
            runtime_descs: Capture only these FULL decode graphs, at runtime.

        """
        if runtime_descs is not None:
            # Startup warmup created this stream's cuBLAS workspace outside any
            # graph pool, so no runtime graph puts one in a pool eviction frees.
            stream = self.capture_stream
        with graph_capture(self.device, stream) as context, ExitStack() as stack:
            self.capture_stream = context.stream
            if self.ubatch_runner is not None:
                # Join parked threads on failure to avoid blocking later captures.
                stack.callback(self.ubatch_runner.abort_pending_run)
            if (
                runtime_descs is None
                and self.runtime_policy is not None
                and current_platform.is_cuda()
            ):
                # Ranks must agree on `max_graphs` to capture in lockstep.
                group = get_world_group().cpu_group
                cost = self._probe_runtime_graph(create_forward_fn)
                memory = torch.cuda.get_device_properties(self.device).total_memory
                self._size_runtime_graphs(
                    all_reduce_int(group, cost, ReduceOp.MAX),
                    all_reduce_int(group, memory),
                )
            # Capture in order: PIECEWISE first, then FULL. FULL graphs no wider
            # than the widest PIECEWISE graph fit in its already allocated
            # buffers in the graph pool.
            for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
                if mode not in self._capture_descs:
                    continue

                descs = self._capture_descs[mode]
                if runtime_descs is not None:
                    descs = runtime_descs if mode == CUDAGraphMode.FULL else []
                if (
                    mode == CUDAGraphMode.FULL
                    and self._max_full_descs_to_capture is not None
                ):
                    # Profiling only: capture a sample of the largest FULL
                    # graphs; the total cost is extrapolated from their
                    # per-graph memory deltas.
                    descs = descs[: self._max_full_descs_to_capture]
                to_warm = descs_to_warm(
                    descs, self.compilation_config, self.max_num_reqs
                )
                if is_global_first_rank() and runtime_descs is None:
                    descs = tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")
                for desc in descs:
                    failed = False
                    try:
                        forward_fn = create_forward_fn(desc)
                        if desc in to_warm:
                            self._warmup_for_capture(forward_fn)
                            if (
                                desc.cg_mode == CUDAGraphMode.FULL
                                or self.use_breakable_cg
                            ):
                                # The eager forward consumed the prepared state.
                                forward_fn = create_forward_fn(desc)
                    except Exception:
                        if runtime_descs is None:
                            raise
                        logger.warning(
                            "Preparing runtime CUDA graph %s failed",
                            desc,
                            exc_info=True,
                        )
                        failed = True
                    # Not captured, so this size is never tried again. Ranks
                    # capture in lockstep, so all skip it if any failed.
                    if runtime_descs is not None and all_reduce_int(
                        get_world_group().cpu_group, failed, ReduceOp.MAX
                    ):
                        continue

                    # Capture
                    logger.debug(
                        "CG Capture: mode=%s, batch_desc=%s",
                        desc.cg_mode.name,
                        desc,
                    )
                    if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                        forward_fn(CUDAGraphMode.PIECEWISE)
                    else:
                        assert desc not in self.graphs, (
                            f"Graph already captured for {desc}"
                        )
                        graph = torch.cuda.CUDAGraph()
                        # Sync offloader's copy stream before capture.
                        # Ensure any pre-capture prefetches from offloader are complete.
                        get_offloader().sync_prev_onload()
                        if self._capture_mem_samples is not None:
                            torch.accelerator.synchronize()
                            free_before = torch.accelerator.get_memory_info()[0]
                        # An evictable graph gets a private pool.
                        private = (
                            runtime_descs is not None
                            and self.runtime_policy is not None
                            and self.runtime_policy.may_evict
                        )
                        graph_pool = (
                            current_platform.graph_pool_handle()
                            if private
                            else self.pool
                        )
                        # Serving threads (e.g. async output) keep running.
                        error_mode = "thread_local" if runtime_descs else "global"
                        with (
                            capture_pool(graph_pool, self.vllm_config) as pool,
                            torch.cuda.graph(
                                graph, pool, self._capture_stream(desc), error_mode
                            ),
                        ):
                            forward_fn(CUDAGraphMode.FULL)
                            # Join offloader's copy stream after forward to avoid
                            # unjoined stream error. The last layer's start_prefetch
                            # forks copy_stream, but wait_prefetch only happens in
                            # the next forward pass.
                            get_offloader().join_after_forward()
                        if self._capture_mem_samples is not None:
                            torch.accelerator.synchronize()
                            free_after = torch.accelerator.get_memory_info()[0]
                            self._capture_mem_samples.append(free_before - free_after)
                        self.graphs[desc] = graph
                        compilation_counter.num_cudagraph_captured += 1
                        if runtime_descs is not None:
                            self._set_runtime_graph(desc, live=True)
                            logger.info(
                                "Captured runtime CUDA graph for %d requests",
                                desc.num_reqs,
                            )

        self._graphs_captured = True

    def captured_token_counts(self) -> list[int]:
        """Sorted token counts with a captured graph, ignoring LoRA variants."""
        return sorted(
            {desc.num_tokens for desc in self.graphs if desc.num_active_loras == 0}
        )

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        """Find the graph to run a batch with, else an eager descriptor.

        A uniform decode batch takes the smallest decode graph of its query
        length that covers `num_tokens`, which may be padded (e.g. to the DP
        maximum), if that graph holds its requests. Other batches, and decode
        batches no decode graph takes, take the smallest compatible token-keyed
        graph.
        """
        effective_loras = self._resolve_effective_loras(num_active_loras)
        if self._graphs_captured and num_tokens > 0:
            candidates = self._candidates.get((num_tokens, effective_loras), [])
            if uniform_token_count is not None:
                decode_descs = self._decode_descs.get(
                    (uniform_token_count, effective_loras, num_ubatches), []
                )
                n = cdiv(num_tokens, uniform_token_count)
                if n < len(decode_descs):
                    candidates = [decode_descs[n], *candidates]
            for desc in candidates:
                if _is_compatible(
                    desc,
                    num_reqs,
                    num_tokens,
                    uniform_token_count,
                    effective_loras,
                    max_query_len,
                    num_ubatches,
                ):
                    if self.runtime_policy is not None:
                        self._observe_runtime(desc, num_reqs, num_tokens)
                    return desc
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=effective_loras,
            num_ubatches=num_ubatches,
        )

    def run_fullgraph(self, desc: BatchExecutionDescriptor):
        """Replay a captured FULL cudagraph."""
        assert desc.cg_mode == CUDAGraphMode.FULL, (
            f"Expected FULL mode, got {desc.cg_mode}"
        )
        assert desc in self.graphs, f"No cudagraph for {desc}"
        # Sync offloader before replay - needed when transitioning from
        # eager/piecewise to full cudagraph (e.g., prefill → decode).
        # The previous eager iteration's start_prefetch may have queued
        # H2D copies on copy_stream that the graph's captured events
        # cannot see. Without this, replay could overwrite static buffers
        # while those copies are still in flight.
        get_offloader().sync_prev_onload()
        self.graphs[desc].replay()

    def init_breakable_cg_runner(
        self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None
    ) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableCUDAGraphWrapper(
                model,
                self.vllm_config,
                runtime_mode=CUDAGraphMode.PIECEWISE,
                key_fn=key_fn,
            )

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        if not self.use_breakable_cg:
            # Default: Use torch-compiled piecewise cudagraph.
            return model(**model_inputs)
        assert self.breakable_cg_runner is not None
        return self.breakable_cg_runner(**model_inputs)


class ModelCudaGraphManager(CudaGraphManager):
    """CudaGraphManager with model-specific capture and hidden state management."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: "UBatchRunner | None" = None,
        runtime_capture: bool = False,
    ):
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
            runtime_capture=runtime_capture,
        )
        self.hidden_states: torch.Tensor | None = None
        self.aux_hidden_states: list[torch.Tensor] = []
        # Outputs of the FULL graphs that return their own tensors (see
        # ModelState.full_graph_returns_outputs).
        self.graph_outputs: dict[
            BatchExecutionDescriptor, tuple[torch.Tensor, list[torch.Tensor]]
        ] = {}
        self.use_aux_hidden_state_outputs = False
        self.intermediate_tensors: IntermediateTensors | None = None
        # Rows of each non-last-stage output per captured graph; a
        # sequence-sharded tensor has fewer rows than tokens.
        self.intermediate_tensor_rows: dict[
            BatchExecutionDescriptor, dict[str, int]
        ] = {}

    def evict_runtime_graph(self, desc: BatchExecutionDescriptor) -> None:
        # Outputs a graph returns live in its pool and must be freed with it.
        self.graph_outputs.pop(desc, None)
        self.intermediate_tensor_rows.pop(desc, None)
        super().evict_runtime_graph(desc)

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        pcp_manager: "PCPManager | None" = None,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        pp_handler: "PPHandler | None" = None,
        runtime_descs: list[BatchExecutionDescriptor] | None = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        self.use_aux_hidden_state_outputs = use_aux_hidden_state_outputs
        own_outputs = model_state.full_graph_returns_outputs()
        if self.use_breakable_cg:
            self.init_breakable_cg_runner(model)

        if self.cudagraph_mode.has_piecewise_cudagraphs() and not (
            self.use_breakable_cg or has_compiled_submodule(model)
        ):
            raise RuntimeError(
                f"{type(model).__name__}: piecewise CUDA graphs "
                f"(cudagraph_mode={self.cudagraph_mode.name}) unavailable, "
                "model is not torch-compiled and breakable CUDA graph is off. "
                "Set VLLM_USE_BREAKABLE_CUDAGRAPH=1 or cudagraph_mode=NONE/FULL."
            )

        # The first output stored (of the widest PIECEWISE graph) may be narrower
        # than the widest decode graph, so size the buffers for the widest.
        max_tokens = max(
            (d.num_tokens for descs in self._capture_descs.values() for d in descs),
            default=0,
        )
        model_config = self.vllm_config.model_config
        uses_inputs_embeds = (
            model_config.supports_multimodal_inputs or model_config.enable_prompt_embeds
        )

        def persistent_like(x: torch.Tensor) -> torch.Tensor:
            return x.new_empty((max(max_tokens, x.shape[0]), *x.shape[1:]))

        def store_capture_output(
            desc: BatchExecutionDescriptor, model_output: Any
        ) -> None:
            """Copy outputs to persistent buffers, allocating on first use."""
            num_tokens = desc.num_tokens
            if self.is_last_pp_rank:
                # Last PP rank (common case). Under PP it may take no aux
                # hidden states itself and return a bare tensor.
                if isinstance(model_output, tuple):
                    hidden_states, aux_hidden_states = model_output
                else:
                    assert not (
                        self.use_aux_hidden_state_outputs and self.is_first_pp_rank
                    ), "The model returned no aux hidden states."
                    hidden_states = model_output
                    aux_hidden_states = []
                if own_outputs and torch.cuda.is_current_stream_capturing():
                    # Keep the graph's own output tensors: stable across
                    # replays, and no copy into the shared buffers is recorded.
                    self.graph_outputs[desc] = (hidden_states, list(aux_hidden_states))
                    return
                if self.hidden_states is None:
                    self.hidden_states = persistent_like(hidden_states)
                self.hidden_states[:num_tokens] = hidden_states
                if self.use_aux_hidden_state_outputs and not self.aux_hidden_states:
                    self.aux_hidden_states = [
                        persistent_like(x) for x in aux_hidden_states
                    ]
                for i, aux in enumerate(aux_hidden_states):
                    self.aux_hidden_states[i][:num_tokens] = aux
            else:
                # Non-last PP rank.
                assert isinstance(model_output, IntermediateTensors)
                intermediate_tensors = model_output
                rows = {k: v.shape[0] for k, v in intermediate_tensors.tensors.items()}
                self.intermediate_tensor_rows[desc] = rows
                if self.intermediate_tensors is None:
                    self.intermediate_tensors = IntermediateTensors(
                        {
                            k: persistent_like(v)
                            for k, v in intermediate_tensors.tensors.items()
                        }
                    )
                for k, v in intermediate_tensors.tensors.items():
                    self.intermediate_tensors[k][: rows[k]] = v

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.dummy_num_reqs(self.max_num_reqs)

            # Set LoRA state before capture so kernels see correct adapters.
            if lora_capture_hook is not None:
                lora_capture_hook(desc.num_active_loras, num_reqs, num_tokens)

            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )

            input_ids: torch.Tensor | None = input_buffers.input_ids[:num_tokens]
            inputs_embeds: torch.Tensor | None = None
            if uses_inputs_embeds and self.is_first_pp_rank:
                inputs_embeds = model_state.dummy_inputs_embeds(num_tokens)
                if inputs_embeds is not None and not requires_raw_input_tokens(model):
                    input_ids = None

            model_inputs = {
                "input_ids": input_ids,
                "positions": input_buffers.positions[:num_tokens],
                "inputs_embeds": inputs_embeds,
                "intermediate_tensors": None,
                **model_state.prepare_dummy_inputs(num_reqs, num_tokens),
            }
            if not self.is_first_pp_rank:
                # Update for non-first PP ranks.
                if not requires_raw_input_tokens(model):
                    model_inputs["input_ids"] = None
                model_inputs["inputs_embeds"] = None
                assert intermediate_tensors is not None and pp_handler is not None
                model_inputs["intermediate_tensors"] = (
                    pp_handler.intermediate_tensor_inputs(
                        intermediate_tensors, num_tokens
                    )
                )

            if desc.num_ubatches > 1:
                # Prepare and park threads before capture; finish runs inside it.
                assert self.ubatch_runner is not None
                input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers)
                input_block_tables = block_tables.get_dummy_block_tables(num_reqs)
                set_dcp_capture_context(
                    input_batch,
                    model_state,
                    block_tables,
                    input_block_tables,
                )
                ubatch_state = self.ubatch_runner.prepare(
                    input_batch,
                    input_block_tables,
                    block_tables.get_dummy_slot_mappings(num_tokens),
                    desc,
                    for_capture=True,
                )
                # Capture with dummy rows marked as padding.
                input_buffers.is_padding.fill_(True)
                finish = self.ubatch_runner.begin_capturable_run(
                    model, model_inputs, ubatch_state, for_capture=True
                )

                def ubatch_forward_fn(cg_mode: CUDAGraphMode) -> None:
                    assert cg_mode != CUDAGraphMode.PIECEWISE, (
                        "DBO does not support PIECEWISE cudagraphs"
                    )
                    for context in ubatch_state.forward_contexts:
                        context.cudagraph_runtime_mode = cg_mode
                    store_capture_output(desc, finish())

                return ubatch_forward_fn

            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
                pcp_manager=pcp_manager,
            )

            # Capture with dummy rows marked as padding.
            input_buffers.is_padding.fill_(True)
            is_padding = input_buffers.is_padding[:num_tokens]
            if pcp_manager is not None:
                is_padding = pcp_manager.moe_is_padding(is_padding)

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                batch_descriptor = None
                if cg_mode == CUDAGraphMode.PIECEWISE:
                    batch_descriptor = BatchDescriptor(
                        num_tokens=num_tokens,
                        num_active_loras=desc.num_active_loras,
                    )
                with set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=num_tokens,
                    cudagraph_runtime_mode=cg_mode,
                    num_tokens_across_dp=num_tokens_across_dp,
                    slot_mapping=slot_mappings,
                    batch_descriptor=batch_descriptor,
                    is_padding=is_padding,
                ):
                    if cg_mode == CUDAGraphMode.PIECEWISE:
                        # PIECEWISE graph (compiled PW or breakable, chosen inside
                        # run_pw_graph).
                        model_output = self.run_pw_graph(model, model_inputs)
                    else:
                        model_output = model(**model_inputs)

                if cg_mode == CUDAGraphMode.PIECEWISE:
                    # PW CUDA graph (compiled or breakable) internally handles the
                    # model outputs. No need to keep track of the hidden states.
                    return None

                store_capture_output(desc, model_output)

            return forward_fn

        super().capture(
            create_forward_fn, progress_bar_desc, runtime_descs=runtime_descs
        )

    def run_fullgraph(
        self, desc: BatchExecutionDescriptor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        """Replay a captured FULL cudagraph and return hidden states."""
        super().run_fullgraph(desc)
        if not self.is_last_pp_rank:
            assert self.intermediate_tensors is not None
            rows = self.intermediate_tensor_rows[desc]
            return IntermediateTensors(
                {k: v[: rows[k]] for k, v in self.intermediate_tensors.tensors.items()}
            )

        if desc in self.graph_outputs:
            hidden_states, aux_hidden_states = self.graph_outputs[desc]
            hidden_states = hidden_states[: desc.num_tokens]
            if not self.use_aux_hidden_state_outputs:
                return hidden_states
            return hidden_states, [x[: desc.num_tokens] for x in aux_hidden_states]

        assert self.hidden_states is not None
        hidden_states = self.hidden_states[: desc.num_tokens]
        if not self.use_aux_hidden_state_outputs:
            return hidden_states
        return hidden_states, [x[: desc.num_tokens] for x in self.aux_hidden_states]


def set_dcp_capture_context(
    input_batch: InputBatch,
    model_state: ModelState,
    block_tables: BlockTables,
    input_block_tables: Sequence[torch.Tensor],
) -> None:
    # Capture FULL graphs with KV context so a host-side skip of DCP context
    # attention is not baked into the graph.
    if block_tables.cp_size == 1:
        return
    set_dummy_context(
        input_batch,
        block_tables,
        block_tables.cp_size * block_tables.cp_interleave,
        # Replays read the real block tables, so the context can sit in the
        # null block: the one an extensible KV cache keeps mapped for capture.
        [1] * len(input_block_tables),
        model_state.max_model_len,
        input_block_tables=input_block_tables,
    )


def prepare_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    model_state: ModelState,
    input_buffers: InputBuffers,
    block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    full_cudagraph: bool,
    max_query_len: int | None = None,
    pcp_manager: "PCPManager | None" = None,
    slot_mappings_buffer: torch.Tensor | None = None,
) -> AttentionState:
    if full_cudagraph and max_query_len is None:
        # Mixed graphs can replay a single prefill spanning the entire batch,
        # even when the dummy batch distributes one token to each request.
        max_query_len = num_tokens
    input_batch = InputBatch.make_dummy(
        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len
    )
    if pcp_manager is not None:
        input_batch, _ = pcp_manager.prepare_inputs_for_capture_or_profile(input_batch)

    block_table_provider = pcp_manager or block_tables
    input_block_tables = block_table_provider.get_dummy_block_tables(num_reqs)
    slot_mappings = block_table_provider.get_dummy_slot_mappings(num_tokens)
    if slot_mappings_buffer is not None:
        # CUDA graphs capture the slot-mapping pointer, so use the same buffer
        # that the runtime forward updates when it has a custom mapping buffer.
        assert slot_mappings_buffer.shape[0] == slot_mappings.shape[0]
        assert slot_mappings_buffer.shape[1] >= num_tokens
        slot_mappings_buffer.fill_(PAD_SLOT_ID)
        slot_mappings = slot_mappings_buffer[:, :num_tokens]
    slot_mappings_by_layer = build_slot_mappings_by_layer(
        slot_mappings, kv_cache_config
    )

    if block_tables.cp_size > 1:
        if full_cudagraph:
            set_dcp_capture_context(
                input_batch,
                model_state,
                block_tables,
                input_block_tables,
            )
        input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
            input_buffers.dcp_local_seq_lens,
            input_batch.seq_lens,
            input_batch.num_reqs,
            block_tables.cp_size,
            block_tables.cp_rank,
            block_tables.cp_interleave,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )

    # NOTE(woosuk): Attention metadata is required not just by standard attention
    # kernels, but also by specialized attention-like operations (e.g., Inkling's sconv,
    # DSV4 compressor), which maintain their own states and require special metadata
    # such as block tables.
    # During CUDA graph capture:
    # - For FULL CUDA graphs: We set for_capture=True so that both attention and
    #   attention-like ops produce capturable metadata compatible with CUDA graphs.
    # - For PIECEWISE CUDA graphs: We still build attention metadata, but set
    #   for_capture=False. This is because:
    #     * Attention-like ops (such as sconv or DSV4 compressor) may not be used as
    #       breakpoints in PIECEWISE CUDA graphs, so we must generate their attention
    #       metadata so they can execute and be captured during graph capture.
    #     * Standard attention ops that are treated as breakpoints will be executed
    #       eagerly at capture time (not included in the graph itself), and for these,
    #       setting for_capture=False is essential. Some attention backends
    #       (like linear attention) cannot generate capturable metadata for prefill,
    #       so for_capture=False ensures they execute without issue.
    #     * We assume that attention-like operations intended for capture will still
    #       produce capturable metadata, even when for_capture=False. While this
    #       assumption is brittle, it currently works in practice.
    # In summary: We always generate attention metadata for both FULL and PIECEWISE
    # CUDA graphs, setting for_capture=True for FULL graphs, and for_capture=False
    # for PIECEWISE graphs, to ensure correct execution and capture.
    attn_metadata = model_state.prepare_attn(
        input_batch,
        CUDAGraphMode.NONE,
        input_block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=full_cudagraph,
    )
    return AttentionState(attn_metadata, slot_mappings_by_layer)


# ---------------------------------------------------------------------------
# CUDA graph memory profiling
# ---------------------------------------------------------------------------

# Number of FULL graphs captured during profiling; the total FULL capture
# cost is extrapolated from this sample to avoid a second full capture.
_FULL_GRAPH_PROFILING_SAMPLES = 2
# Floor for the extrapolated per-graph cost (driver overhead per graph).
_MIN_PER_GRAPH_BYTES = 1 << 20


@torch.inference_mode()
def profile_cudagraph_memory(runner: "GPUModelRunner") -> int:
    """Estimate the GPU memory needed for CUDA graph capture.

    Called during memory profiling, *before* the real KV cache is allocated,
    so that `Worker.determine_available_memory` can reserve headroom for
    graph capture. Bootstraps a minimal KV cache, runs `capture_model()`
    once, then releases everything so the real init/capture path starts clean.

    FULL graphs bake in KV cache pointers, so only the largest few are
    captured (into a throwaway pool) and their total cost is extrapolated.
    PIECEWISE, encoder and speculator graphs are measured in full. All
    profiling captures are discarded afterwards: replaying graphs recorded
    against the throwaway profiling state is unsafe (e.g. inductor graph
    partition reclaims the storages of earlier cudagraph recordings once the
    real capture records new ones, leading to use-after-free crashes).
    """
    if (
        runner.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        and not runner.needs_cudagraph_capture()
    ):
        return 0

    gc.collect()
    torch.accelerator.empty_cache()

    # Run the whole profiling phase against a throwaway CUDA graph pool by
    # pointing the global graph pool singleton at it: objects that bind the
    # pool lazily during profiling (speculator cudagraph managers, breakable
    # runners created mid-capture) then land on the throwaway pool too. Pools
    # bound before profiling (piecewise wrappers) are swapped explicitly in
    # the inner block. Profiling graphs captured into the persistent global
    # pool and then discarded would drop its use_count to 0, tripping the c10
    # allocator's create_or_incref_pool assert when the real capture reuses
    # that pool ("use_count > 0 INTERNAL ASSERT FAILED").
    platform_cls = type(current_platform)
    saved_global_pool = platform_cls._global_graph_pool
    throwaway_pool = current_platform.graph_pool_handle()
    platform_cls._global_graph_pool = throwaway_pool

    try:
        with set_current_vllm_config(runner.vllm_config):
            _init_minimal_kv_cache_for_profiling(runner)

        manager = runner.cudagraph_manager
        assert manager is not None

        # Don't count profiling captures; the real capture_model() runs later.
        saved_num_cudagraph_captured = compilation_counter.num_cudagraph_captured
        saved_capture_triggers = compilation_counter.num_gpu_runner_capture_triggers
        all_wrappers: list[Any] = []
        original_pools: dict[int, Any] = {}
        speculator = runner.speculator
        spec_manager_names: list[str] = []
        try:
            if not runner.needs_cudagraph_capture():
                return 0
            manager.pool = throwaway_pool
            if manager.use_breakable_cg:
                # Create the breakable runner before the wrapper pool swap so
                # its pool is covered as well.
                manager.init_breakable_cg_runner(runner.model)
            all_wrappers = list(CUDAGraphWrapper._all_instances) + list(
                BreakableCUDAGraphWrapper._all_instances
            )
            for wrapper in all_wrappers:
                original_pools[id(wrapper)] = wrapper.graph_pool
                wrapper.graph_pool = throwaway_pool
            if speculator is not None:
                spec_manager_names = [
                    name
                    for name, value in vars(speculator).items()
                    if isinstance(value, CudaGraphManager)
                ]
            manager._max_full_descs_to_capture = _FULL_GRAPH_PROFILING_SAMPLES
            mem_samples: list[int] = []
            manager._capture_mem_samples = mem_samples

            with capture_outside_cumem_pool():
                measured = int(runner.capture_model(profile_only=True))

            # The measured delta covers PIECEWISE, encoder and speculator graphs
            # plus the sampled FULL graphs; swap the sampled FULL cost for the
            # extrapolated total. FULL and PIECEWISE share one pool here just as
            # they share the global pool at runtime, so the overlap is not
            # double-counted.
            num_full_graphs = len(manager._capture_descs.get(CUDAGraphMode.FULL, []))
            full_estimate = _extrapolate_full_graph_memory(mem_samples, num_full_graphs)
            full_estimate += manager.runtime_graph_reserve()
            return max(measured - sum(mem_samples) + full_estimate, 0)
        finally:
            compilation_counter.num_cudagraph_captured = saved_num_cudagraph_captured
            compilation_counter.num_gpu_runner_capture_triggers = saved_capture_triggers
            CUDAGraphWrapper.clear_all_graphs()
            BreakableCUDAGraphWrapper.clear_all_graphs()
            for wrapper in all_wrappers:
                if id(wrapper) in original_pools:
                    wrapper.graph_pool = original_pools[id(wrapper)]
            # Drop the speculator's cudagraph managers; the real
            # initialize_kv_cache re-creates them. Their profiling graphs
            # release the throwaway pool here rather than after the real init.
            for name in spec_manager_names:
                setattr(speculator, name, None)
            # Drop local references before teardown detaches the runner's
            # manager and flushes the allocator.
            del manager
            _teardown_profiling_state(runner)
    finally:
        platform_cls._global_graph_pool = saved_global_pool


def _extrapolate_full_graph_memory(mem_samples: list[int], total_graphs: int) -> int:
    """Extrapolate the total FULL capture cost from samples of the largest
    graphs. The first capture allocates the pool baseline; later graphs mostly
    reuse it, so the second sample is taken as the per-graph cost."""
    if not mem_samples:
        return 0
    first_capture = mem_samples[0]
    per_graph = max(mem_samples[1], _MIN_PER_GRAPH_BYTES) if len(mem_samples) > 1 else 0
    return first_capture + (total_graphs - 1) * per_graph


def _init_minimal_kv_cache_for_profiling(runner: "GPUModelRunner") -> None:
    """Allocate the smallest KV cache that still lets every graph be captured."""
    from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups_from_builder

    builder = get_kv_cache_config_builder(runner.vllm_config)
    kv_cache_groups = get_kv_cache_groups_from_builder(
        builder, runner.vllm_config, runner.get_kv_cache_layer_configs()
    )
    # At least one block per sequence is required to capture the graphs.
    min_blocks = (
        min(runner.max_num_reqs, runner.compilation_config.max_cudagraph_capture_size)
        or 1
    )
    minimal_config = builder.get_kv_cache_config_from_groups(
        runner.vllm_config, kv_cache_groups, num_blocks=min_blocks
    )

    runner.initialize_kv_cache(minimal_config, is_profiling=True)
    runner.cache_config.num_gpu_blocks = minimal_config.num_blocks


def _teardown_profiling_state(runner: "GPUModelRunner") -> None:
    """Release the profiling KV cache and captured graphs while keeping model
    weights, so the real `initialize_kv_cache` starts from a clean slate."""
    torch.accelerator.synchronize()
    if hasattr(runner.model_state, "_mamba_ctx"):
        runner.model_state._mamba_ctx = None
    if hasattr(runner, "kv_caches"):
        runner.kv_caches.clear()
    if hasattr(runner, "attn_groups"):
        runner.attn_groups.clear()
    if hasattr(runner, "kv_cache_config"):
        del runner.kv_cache_config
    # Dropping the manager releases the profiling graphs and throwaway pool.
    runner.cudagraph_manager = None
    # Release encoder graphs captured during profiling; the real
    # capture_model() re-captures them.
    if runner.model_state.supports_mm_inputs:
        runner.model_state.encoder_runner.clear()
    # Detach profiling KV tensors held by attention layers. The layers live
    # in the static forward context for compiled models.
    layers: Iterable[Any] = runner.compilation_config.static_forward_context.values()
    if (model := getattr(runner, "model", None)) is not None:
        layers = itertools.chain(layers, model.modules())
    clear_layer_kv_caches(layers)
    unbind_hisparse_caches(runner.compilation_config.static_forward_context)
    runner.cache_config.num_gpu_blocks = None
    runner.maybe_remove_all_loras(runner.lora_config)
    gc.collect()
    torch.accelerator.empty_cache()
