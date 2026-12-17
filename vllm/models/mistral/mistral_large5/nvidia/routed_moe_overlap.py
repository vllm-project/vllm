# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run each ML5 MoE block's routed experts on a side CUDA stream, next to the
block's mixer and shared experts.

The routed experts depend only on the block input (the normed shortcut), so they
can start before the mixer. A fork op launches them on the side stream and a
join op, after the shared experts, makes the main stream wait for them. Both are
opaque to torch.compile, which cannot trace stream switches. The prologue (gate
and routed down-projection, which reuses the fused read's MXFP8 quantization of
the shortcut) runs inside the fork, on the side stream or on the main stream.

Placements:
- main prologue: the prologue on the main stream, then the fork.
- side prologue: the prologue on the side stream.
- side epilogue: side prologue, and the side stream also runs the routed
  all-reduce, norm and up-projection (the epilogue). The all-reduce waits for
  the mixer's, and the shared experts' all-reduce waits for it, so that every
  rank runs the three in the same order: FlashInfer all-reduces in flight on two
  streams deadlock across ranks.

A fork and its join must sit in one CUDA-graph capture, so the policy's
placement applies to FULL graphs (decode). Eager forwards fork at once with the
main prologue; piecewise and breakable captures, which end at every splitting
op, fork late with the main prologue, after the mixer's output projection, which
shares a piece with the join.

SP residual steps (`sp_residual`) gather the shortcut's rows, so the block runs
the main prologue and its gathers itself and forks the experts alone
(`mistral_large5_routed_moe_fork_routed`): every collective stays on the main stream.

The policy depends on the routed experts' kernel (`_policy_for`); blocks with
other experts run single-stream.

In large FULL graphs, the experts fork to a green side stream instead: a
highest-priority stream of a CUDA green context, which holds
`policy.green_sm_count` SMs, while the main stream is captured at the lowest
priority. Both streams are SM-bound there. Main-stream priority leaves the side
prologue queued behind the mixer's multi-wave kernels, while side-stream
priority alone would starve the mixer. The green context gives the routed
experts their SMs first and leaves the rest to the mixer. Its SM limit is
captured into the graph, so it also caps the experts' cubins, which no launch
argument can cap.
"""

import dataclasses
import functools
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.models.mistral.mistral_large5.nvidia.cute_dsl_moe import override_clc
from vllm.models.mistral.mistral_large5.nvidia.flashinfer_cutedsl_mxfp4_moe import (
    FlashInferCuteDSLMxfp4Experts,
)
from vllm.platforms import current_platform
from vllm.utils.platform_utils import get_device_name_as_file_name
from vllm.utils.torch_utils import (
    _USE_LAYERNAME,
    LayerNameType,
    _resolve_layer_name,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CreateForwardFn,
    CudaGraphManager,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class _OverlapPolicy:
    """Where one experts kernel's routed MoE runs in FULL CUDA graphs: the side
    epilogue or the green side stream by graph size, else the side prologue."""

    side_all_reduce_max_tokens: int
    """FULL graphs of at most this many tokens run the side epilogue (0:
    never)."""
    green_min_tokens: int
    """FULL graphs of at least this many tokens fork to the green side
    stream."""
    clc_min_tokens: int
    """Experts of at least this many tokens run with FlashInfer's CLC scheduler
    forced on, and below it forced off (`cute_dsl_moe.override_clc`), whatever
    their standalone table says."""
    green_sm_count: int | None = None
    """SM count of the green side stream's CUDA green context (required when
    `runs_green_side_stream` can be true)."""

    def runs_green_side_stream(self, num_tokens: int) -> bool:
        """Whether a FULL graph of `num_tokens` tokens forks to the green side
        stream."""
        return num_tokens >= self.green_min_tokens

    def forces_clc(self, num_tokens: int) -> bool:
        return num_tokens >= self.clc_min_tokens


CONFIGS_DIR = Path(__file__).with_name("routed_moe_overlap_configs")
_SUPPORTED_EXPERTS = (FlashInferCuteDSLMxfp4Experts,)


def _config_device_name() -> str:
    return (
        get_device_name_as_file_name().replace("GB300", "B300").replace("GB200", "B200")
    )


def policy_file_name(
    experts_cls: type,
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
) -> str:
    return (
        f"E={num_experts},top_k={top_k},H={hidden},N={intermediate},"
        f"device_name={_config_device_name()},experts={experts_cls.__name__}.json"
    )


def _policy_for(experts_cls: type | None, moe_config: Any) -> _OverlapPolicy | None:
    """The policy for a routed experts class and MoE shape on this GPU, or None
    to run single-stream.

    Only FlashInfer's CuTe-DSL experts can share the GPU with the mixer: they
    write only the output that the modular kernel allocates (their scratch is
    FlashInfer's, each layer's own CuteDslMoEWrapper's, which one block at a
    time uses: its join comes before the next block's fork), while other
    experts write workspace-manager scratch that the mixer may use at the same
    time. FlashInfer's CUTLASS experts hold every SM while they run: on a side
    stream they would slow the mixer down.

    Loads `policy_file_name(...)` from
    `VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR` if set (or directly if it
    points to a JSON file), else `routed_moe_overlap_configs/`. Missing configs
    disable overlap with a warning."""
    if experts_cls not in _SUPPORTED_EXPERTS:
        return None
    # FlashInfer's swap-AB CuTe-DSL MoE can hang when its idle gather warps
    # race the pipeline under SM contention from a concurrent side stream; keep
    # side-stream overlap opt-in until a FlashInfer release with the fix lands.
    if os.getenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP", "0") != "1":
        logger.info_once(
            "Routed MoE side stream disabled; set VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1 "
            "with a FlashInfer release that has the swap-AB idle-warp fix."
        )
        return None
    file_name = policy_file_name(
        experts_cls,
        moe_config.num_experts,
        moe_config.experts_per_token,
        moe_config.hidden_dim,
        moe_config.intermediate_size_per_partition,
    )
    override = os.getenv("VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR")
    if override:
        override_path = Path(override)
        path = override_path if override_path.is_file() else override_path / file_name
    else:
        path = CONFIGS_DIR / file_name
    if not path.is_file():
        logger.warning_once(
            "Routed MoE side stream disabled: no overlap config %s.", path
        )
        return None
    return _OverlapPolicy(**json.loads(path.read_text()))


def _check_cuda(error: Any) -> None:
    """Assert that a cuda.bindings runtime or driver call succeeded."""
    assert int(error) == 0, f"CUDA error {error}"


@functools.cache
def _graph_capture_stream(device: int, highest_priority: bool) -> torch.cuda.Stream:
    """The main stream that CUDA graphs are captured on, at the highest or the
    lowest priority."""
    # A staticmethod, stubbed as a method.
    lowest, highest = torch.cuda.Stream.priority_range()  # type: ignore[call-arg]  # ty: ignore[missing-argument]
    return torch.cuda.Stream(device, priority=highest if highest_priority else lowest)


@functools.cache
def _green_side_stream(device: int, sm_count: int) -> torch.cuda.ExternalStream:
    """A highest-priority stream of a green context that holds `sm_count` of the
    device's SMs: its kernels, and the graph nodes captured from it, run on
    those SMs only."""
    # Deferred: CPU-only images (e.g. vllm-openai-cpu) do not ship cuda-python.
    from cuda.bindings import driver as cuda_driver

    error, cu_device = cuda_driver.cuDeviceGet(device)
    _check_cuda(error)
    error, sms = cuda_driver.cuDeviceGetDevResource(
        cu_device, cuda_driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    )
    _check_cuda(error)
    error, groups, _, _ = cuda_driver.cuDevSmResourceSplitByCount(1, sms, 0, sm_count)
    _check_cuda(error)
    assert groups[0].sm.smCount == sm_count < sms.sm.smCount, (
        f"Green side stream: {groups[0].sm.smCount} SMs for {sm_count=}, "
        f"device {device} has {sms.sm.smCount}"
    )
    error, desc = cuda_driver.cuDevResourceGenerateDesc([groups[0]], 1)
    _check_cuda(error)
    error, green_context = cuda_driver.cuGreenCtxCreate(
        desc, cu_device, cuda_driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
    )
    _check_cuda(error)
    highest = torch.cuda.Stream.priority_range()[1]  # type: ignore[call-arg]  # ty: ignore[missing-argument]
    # The context and the stream live as long as the process: cuda.bindings
    # handles have no destructor.
    error, stream = cuda_driver.cuGreenCtxStreamCreate(
        green_context, cuda_driver.CUstream_flags.CU_STREAM_NON_BLOCKING, highest
    )
    _check_cuda(error)
    logger.info(
        "Routed MoE side stream: green side stream on %d of %d SMs.",
        sm_count,
        sms.sm.smCount,
    )
    return torch.cuda.ExternalStream(int(stream), device)


@functools.cache
def _install_node_priorities() -> None:
    """Give main-stream kernels priority over default-priority side streams in
    CUDA graphs: they are captured on a highest-priority stream, piecewise and
    breakable graphs included, and torch instantiates graphs with
    cudaGraphInstantiateFlagUseNodePriority.

    Model runner V2's FULL graphs that fork to the green side stream are
    captured on a lowest-priority stream instead, so that the side stream's
    kernels get priority.
    """
    graph_init = torch.cuda.graph.__init__

    def init(
        self: torch.cuda.graph,
        cuda_graph: torch.cuda.CUDAGraph,
        pool: Any = None,
        stream: torch.cuda.Stream | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        device = torch.accelerator.current_device_index()
        if stream is not _graph_capture_stream(device, highest_priority=False):
            stream = _graph_capture_stream(device, highest_priority=True)
        graph_init(self, cuda_graph, pool, stream, *args, **kwargs)

    vllm_capture_stream = CudaGraphManager._capture_stream

    def capture_stream(
        self: CudaGraphManager, desc: BatchExecutionDescriptor
    ) -> torch.cuda.Stream:
        overlaps = self.vllm_config.compilation_config.static_forward_context
        if desc.cg_mode == CUDAGraphMode.FULL and any(
            isinstance(overlap, RoutedMoEOverlap)
            and overlap.policy.runs_green_side_stream(desc.num_tokens)
            for overlap in overlaps.values()
        ):
            return _graph_capture_stream(
                torch.accelerator.current_device_index(), highest_priority=False
            )
        return vllm_capture_stream(self, desc)

    vllm_capture = CudaGraphManager.capture

    def capture(
        self: CudaGraphManager,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing CUDA graphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        # Breakable captures begin on this stream, not through torch.cuda.graph.
        if stream is None:
            stream = _graph_capture_stream(
                torch.accelerator.current_device_index(), highest_priority=True
            )
        vllm_capture(self, create_forward_fn, progress_bar_desc, stream)

    torch.cuda.graph.__init__ = init  # type: ignore[method-assign]
    CudaGraphManager._capture_stream = capture_stream  # type: ignore[method-assign]
    CudaGraphManager.capture = capture  # type: ignore[method-assign]
    logger.info("Routed MoE side stream: CUDA graphs use node priorities.")


@functools.cache
def _install_main_stream_priority() -> None:
    """Run eager forwards on a high-priority main stream, so that the mixer's
    kernels get SMs before the side stream's routed MoE."""
    # vLLM's per-thread main stream (`current_stream`), which forwards run on
    # from the thread that builds the model. Priority -1: lower is higher.
    main_stream = torch.cuda.Stream(priority=-1)
    main_stream.wait_stream(current_stream())
    torch.cuda.set_stream(main_stream)
    logger.info("Routed MoE side stream: main-stream kernels have priority.")


def make_routed_moe_stream(vllm_config: VllmConfig) -> torch.cuda.Stream | None:
    """The side stream shared by every MoE block of a model, or None when the
    overlap is unsupported.

    The routed experts must not communicate, so data, prefill-context and
    sequence parallelism (which dispatch, gather or combine inside the MoE) run
    single-stream. Each block holds a single fork/join state, so DBO
    microbatches would race."""
    parallel_config = vllm_config.parallel_config
    unsupported = {
        "CUDA only": not current_platform.is_cuda(),
        "microbatching (DBO)": parallel_config.use_ubatching,
        "data parallelism": parallel_config.data_parallel_size > 1,
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        "sequence-parallel MoE": parallel_config.use_sequence_parallel_moe,
        "LayerName-less custom ops": not _USE_LAYERNAME,
    }
    if reasons := [reason for reason, applies in unsupported.items() if applies]:
        logger.info_once(
            "Routed MoE side stream unsupported (%s); running single-stream.",
            ", ".join(reasons),
        )
        return None
    logger.info_once("Routed MoE side stream enabled.")
    # A dedicated stream: the global aux_stream() also carries FusedMoE's
    # shared-expert overlap, LoRA and the sparse indexer.
    return torch.cuda.Stream()


_PrologueFn = Callable[
    [torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None],
    tuple[torch.Tensor, torch.Tensor],
]
_EpilogueFn = Callable[[torch.Tensor, bool], torch.Tensor]


class RoutedMoEOverlap:
    """Fork/join state of one block's routed experts, registered in the static
    forward context under its own name so that the ops can find it.

    The stream is shared by every block; the events and the pending output are
    per block, since a block has at most one fork in flight.

    `prologue` maps the shortcut and its MXFP8 quantization (data, scale) from
    the fused read, if any, to the routed input and router logits. `epilogue`
    maps the routed experts' latent output, reduced over TP or not (then it
    reduces it), to the routed output: the all-reduce, norm and up-projection
    that the side epilogue runs on the side stream."""

    def __init__(
        self,
        runner: MoERunner,
        policy: _OverlapPolicy,
        side_stream: torch.cuda.Stream,
        name: str,
        prologue: _PrologueFn,
        epilogue: _EpilogueFn,
        latent_size: int,
    ) -> None:
        self.runner = runner
        self.policy = policy
        self.side_stream = side_stream
        self.name = name
        self.prologue = prologue
        self.epilogue = epilogue
        self.latent_size = latent_size
        # The side stream of the fork in flight: `side_stream` or the green one.
        self.fork_stream = side_stream
        self.fork_event = torch.cuda.Event()
        self.join_event = torch.cuda.Event()
        self.mixer_all_reduce_event = torch.cuda.Event()
        self.pending: torch.Tensor | None = None
        # The side stream ran the epilogue: the routed output is final.
        self.pending_final = False
        # The fork left the launch to the stage-1 late fork.
        self.deferred = False
        # The stage-2 late fork launches the side epilogue.
        self.deferred_side_epilogue = False
        # The fork's inputs and main-stream prologue outputs, which the side
        # stream reads: held until the join.
        self.quantized: tuple[torch.Tensor, torch.Tensor] | None = None
        # The routed input and router logits of a `fork_routed`, until launch.
        self.routed: tuple[torch.Tensor, torch.Tensor] | None = None
        self.keep: tuple[torch.Tensor, ...] = ()
        self.checked_experts = False

    @property
    def runs_side_all_reduce(self) -> bool:
        """Whether the block uses the side-epilogue structure: unreduced shared experts,
        the stage-2 late fork and `mistral_large5_routed_moe_join_ordered`."""
        return self.policy.side_all_reduce_max_tokens > 0

    @classmethod
    def register(
        cls,
        runner: MoERunner,
        side_stream: torch.cuda.Stream,
        prefix: str,
        compilation_config: CompilationConfig,
        prologue: _PrologueFn,
        epilogue: _EpilogueFn,
        latent_size: int,
    ) -> Self | None:
        """The overlap of a block's routed experts, or None to run them
        single-stream (`_policy_for`). Makes the experts leave their all-reduce
        to the block."""
        experts_cls = getattr(runner._quant_method, "experts_cls", None)
        experts_name = getattr(experts_cls, "__name__", experts_cls)
        policy = _policy_for(experts_cls, runner.moe_config)
        if policy is None:
            if experts_cls not in _SUPPORTED_EXPERTS:
                logger.info_once(
                    "Routed MoE side stream not used: the routed experts are %s, not "
                    "FlashInfer's CuTe-DSL experts.",
                    experts_name,
                )
            return None
        if (
            not compilation_config.cudagraph_mode.has_full_cudagraphs()
            or get_tensor_model_parallel_world_size() == 1
        ):
            # The side epilogue runs in FULL graphs only, to overlap the routed
            # all-reduce: none at TP1.
            policy = dataclasses.replace(policy, side_all_reduce_max_tokens=0)
        logger.info_once(
            "Routed MoE side stream: %s experts, %s.", experts_name, policy
        )
        parallel = runner.moe_config.moe_parallel_config
        assert (
            not (parallel.use_all2all_kernels or parallel.is_sequence_parallel)
            and parallel.dp_size == 1
            and parallel.pcp_size == 1
        ), f"The routed experts must not communicate: {parallel}"
        # Read at forward time; the runner asserts that its kernel does not
        # reduce the output either.
        runner.moe_config.skip_final_all_reduce = True
        _install_main_stream_priority()
        _install_node_priorities()
        name = f"{prefix}.routed_moe_overlap"
        if name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {name}")
        overlap = cls(
            runner, policy, side_stream, name, prologue, epilogue, latent_size
        )
        compilation_config.static_forward_context[name] = overlap
        return overlap

    def fork(
        self,
        shortcut: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        assert self.pending is None and not self.deferred, (
            f"{self.name}: fork without a matching join"
        )
        self.quantized = quantized
        self.pending_final = False
        if not self.checked_experts:
            self._check_experts()
        self.fork_stream = self.side_stream
        if _captures_whole_forward():
            num_tokens = shortcut.shape[0]
            if self.policy.runs_green_side_stream(num_tokens):
                assert self.policy.green_sm_count is not None
                self.fork_stream = _green_side_stream(
                    shortcut.device.index, self.policy.green_sm_count
                )
            self._launch(
                shortcut, True, num_tokens <= self.policy.side_all_reduce_max_tokens
            )
        elif not torch.cuda.is_current_stream_capturing():
            self._launch(shortcut, False, False)
        else:
            self.deferred = True

    def fork_routed(
        self, routed_input: torch.Tensor, router_logits: torch.Tensor
    ) -> None:
        """`fork` with the main prologue already run by the block: launch the
        experts alone."""
        assert self.pending is None and not self.deferred, (
            f"{self.name}: fork without a matching join"
        )
        self.quantized = None
        self.pending_final = False
        if not self.checked_experts:
            self._check_experts()
        self.fork_stream = self.side_stream
        self.routed = (routed_input, router_logits)
        if _captures_whole_forward():
            if self.policy.runs_green_side_stream(routed_input.shape[0]):
                assert self.policy.green_sm_count is not None
                self.fork_stream = _green_side_stream(
                    routed_input.device.index, self.policy.green_sm_count
                )
            self._launch(routed_input, False, False)
        elif not torch.cuda.is_current_stream_capturing():
            self._launch(routed_input, False, False)
        else:
            self.deferred = True

    def late_fork(self, shortcut: torch.Tensor, stage: int) -> None:
        """Stage 1, after the mixer's output projection: launch the experts that
        the fork deferred (piecewise captures). Stage 2, after the mixer's
        all-reduce: launch the side epilogue. Its all-reduce is the one the main
        stream would run: no two all-reduces ever run at once."""
        if stage == 1 and self.deferred:
            self.deferred = False
            self._launch(shortcut, False, False)
        if stage == 2 and self.deferred_side_epilogue:
            self.deferred_side_epilogue = False
            assert self.pending is not None, f"{self.name}: side epilogue, no fork"
            self.mixer_all_reduce_event.record(current_stream())
            with torch.cuda.stream(self.fork_stream):
                self.fork_stream.wait_event(self.mixer_all_reduce_event)
                self.pending = self.epilogue(self.pending, False)
                self.pending_final = True
                self.join_event.record(self.fork_stream)

    def _launch(
        self,
        shortcut: torch.Tensor,
        side_prologue: bool,
        side_epilogue: bool,
    ) -> None:
        prologue_inputs: tuple[torch.Tensor, ...]
        if self.routed is not None:
            assert not side_prologue, f"{self.name}: fork_routed runs the prologue"
            routed_input, router_logits = prologue_inputs = self.routed
            self.routed = None
        elif side_prologue:
            prologue_inputs = (shortcut,)
        else:
            routed_input, router_logits = self.prologue(shortcut, self.quantized)
            prologue_inputs = (routed_input, router_logits)
        # Main-stream allocations that the side stream reads.
        self.keep = prologue_inputs
        self.fork_event.record(current_stream())
        with torch.cuda.stream(self.fork_stream):
            self.fork_stream.wait_event(self.fork_event)
            if side_prologue:
                routed_input, router_logits = self.prologue(shortcut, self.quantized)
            with override_clc(self.policy.forces_clc(routed_input.shape[0])):
                self.pending = self.runner(routed_input, router_logits)
            if side_epilogue:
                # Waits for the mixer's all-reduce: `late_fork` stage 2.
                self.deferred_side_epilogue = True
            else:
                self.join_event.record(self.fork_stream)
        # The output needs no record_stream: its block can only be reused by
        # an allocation on the same side stream, and side-stream work always
        # runs after a later fork_event, which the main stream records after
        # every use of the output. Keep it that way: no side-stream work
        # outside a fork.

    def join(self) -> torch.Tensor:
        """The routed output: the experts' latent output, unreduced, or, if the
        side stream ran the epilogue, the final one."""
        assert not self.deferred, f"{self.name}: join before the late fork"
        assert not self.deferred_side_epilogue, (
            f"{self.name}: join before the side epilogue"
        )
        output = self.pending
        assert output is not None, f"{self.name}: join without a fork"
        current_stream().wait_event(self.join_event)
        self.pending = None
        self.keep = ()
        self.quantized = None
        return output

    def join_ordered(
        self, shared: torch.Tensor, reduce_shared: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The final routed output and the shared one, reduced if
        `reduce_shared` (else the block fuses its all-reduce into the
        wide-residual write, after this). The shared experts' all-reduce runs
        after the side stream's routed all-reduce if it ran one, else before
        the join, which then reduces the routed output on the main stream."""
        if self.pending_final:
            routed = self.join()
            if reduce_shared:
                shared = tensor_model_parallel_all_reduce(shared)
            return routed, shared
        if reduce_shared:
            shared = tensor_model_parallel_all_reduce(shared)
        return self.epilogue(self.join(), False), shared

    def _check_experts(self) -> None:
        """Checked at the first fork, once the kernel is built: the policy's
        experts are the ones that run."""
        quant_method = self.runner._quant_method
        kernel = quant_method.moe_kernel
        experts = None if kernel is None else kernel.fused_experts
        experts_cls = getattr(quant_method, "experts_cls", None)
        assert type(experts) is experts_cls, (
            f"{self.name}: the routed experts are {type(experts).__name__}, "
            f"not the {experts_cls} that set the policy"
        )
        self.checked_experts = True


def _captures_whole_forward() -> bool:
    """Whether the whole forward is being captured into one CUDA graph (a FULL
    graph), so that each fork and its join land in the same capture.

    Model runner V2 captures FULL graphs around a forward in runtime mode FULL
    (NONE before vLLM 0.35). PIECEWISE and breakable captures end at every
    splitting op."""
    return (
        torch.cuda.is_current_stream_capturing()
        and get_forward_context().cudagraph_runtime_mode
        in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
        and not BreakableCUDAGraphCapture.is_active()
    )


def _get_overlap(layer_name: LayerNameType) -> RoutedMoEOverlap:
    overlap = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    assert isinstance(overlap, RoutedMoEOverlap), f"{layer_name} is not an overlap"
    return overlap


def _quantized(
    quant_data: torch.Tensor | None, quant_scale: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if quant_data is None:
        assert quant_scale is None, "MXFP8 scale without its data"
        return None
    assert quant_scale is not None, "MXFP8 data without its scale"
    return quant_data, quant_scale


def _mistral_large5_routed_moe_fork(
    shortcut: torch.Tensor,
    mixer_input: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    """Launch the routed experts on the normed `shortcut`; returns an empty
    token for the join.

    `mixer_input` is declared mutated but never written: the dependency keeps
    Inductor from sinking the fork below the mixer's input projections (its
    locality reordering moves ops used only by a graph output to the end of the
    graph), so the experts overlap the whole mixer. `quant_data` and
    `quant_scale` are the fused read's MXFP8 quantization of the shortcut (or
    None), for the prologue's down-projection."""
    _get_overlap(layer_name).fork(shortcut, _quantized(quant_data, quant_scale))
    return shortcut.new_empty(0)


def _mistral_large5_routed_moe_fork_fake(
    shortcut: torch.Tensor,
    mixer_input: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return shortcut.new_empty(0)


def _mistral_large5_routed_moe_fork_routed(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    """`mistral_large5_routed_moe_fork` after the block's own main prologue
    (`RoutedMoEOverlap.fork_routed`)."""
    _get_overlap(layer_name).fork_routed(routed_input, router_logits)
    return routed_input.new_empty(0)


def _mistral_large5_routed_moe_fork_routed_fake(
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return routed_input.new_empty(0)


def _mistral_large5_routed_moe_late_fork(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_name: LayerNameType,
    stage: int,
) -> None:
    """`RoutedMoEOverlap.late_fork`. `mixer_output` (stage 1: the mixer's
    unreduced output; stage 2: the reduced one, or the residual streams that
    the fused all-reduce wrote it to) is declared mutated but never written:
    the dependency orders the late fork after it, and before its all-reduce or
    its residual write."""
    _get_overlap(layer_name).late_fork(shortcut, stage)


def _mistral_large5_routed_moe_late_fork_fake(
    shortcut: torch.Tensor,
    mixer_output: torch.Tensor,
    layer_name: LayerNameType,
    stage: int,
) -> None:
    return None


def _mistral_large5_routed_moe_join(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
) -> torch.Tensor:
    """Wait for the routed experts and return their latent, unreduced output.

    The fork's inputs are passed so that compiled graphs keep them alive, and
    their memory unused, until the side stream has read them; `after` (the
    shared-expert output) orders the join after the work it should overlap."""
    return _get_overlap(layer_name).join()


def _mistral_large5_routed_moe_join_fake(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    after: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
) -> torch.Tensor:
    return shortcut.new_empty(shortcut.shape[0], out_dim)


def _mistral_large5_routed_moe_join_ordered(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    shared: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
    reduce_shared: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`mistral_large5_routed_moe_join` for side-epilogue blocks: the final routed
    output and `shared`, all-reduced if `reduce_shared`
    (`RoutedMoEOverlap.join_ordered`)."""
    return _get_overlap(layer_name).join_ordered(shared, reduce_shared)


def _mistral_large5_routed_moe_join_ordered_fake(
    token: torch.Tensor,
    shortcut: torch.Tensor,
    quant_data: torch.Tensor | None,
    quant_scale: torch.Tensor | None,
    shared: torch.Tensor,
    layer_name: LayerNameType,
    out_dim: int,
    reduce_shared: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return shortcut.new_empty(shortcut.shape[0], out_dim), torch.empty_like(shared)


direct_register_custom_op(
    op_name="mistral_large5_routed_moe_fork",
    op_func=_mistral_large5_routed_moe_fork,
    mutates_args=["mixer_input"],
    fake_impl=_mistral_large5_routed_moe_fork_fake,
    tags=(torch.Tag.needs_exact_strides,),
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_fork_routed",
    op_func=_mistral_large5_routed_moe_fork_routed,
    fake_impl=_mistral_large5_routed_moe_fork_routed_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_late_fork",
    op_func=_mistral_large5_routed_moe_late_fork,
    mutates_args=["mixer_output"],
    fake_impl=_mistral_large5_routed_moe_late_fork_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join",
    op_func=_mistral_large5_routed_moe_join,
    fake_impl=_mistral_large5_routed_moe_join_fake,
)
direct_register_custom_op(
    op_name="mistral_large5_routed_moe_join_ordered",
    op_func=_mistral_large5_routed_moe_join_ordered,
    fake_impl=_mistral_large5_routed_moe_join_ordered_fake,
)
