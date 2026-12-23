# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from enum import IntEnum

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.parallel_state import (
    get_pp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    aux_stream,
    current_stream,
)
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
)

logger = init_logger(__name__)


class SharedExpertsOrder(IntEnum):
    # No shared experts.
    NONE = (0,)

    # No overlap - defensively called before MK.
    NO_OVERLAP = (1,)

    # Overlapped with dispatch/combine in DP/EP - called by the MK.
    MK_INTERNAL_OVERLAPPED = (2,)

    # Overlapped with the gate, router, experts in aux stream.
    MULTI_STREAM_OVERLAPPED = (3,)


class SharedExperts(torch.nn.Module):
    def __init__(
        self,
        layer: torch.nn.Module,
        moe_config: FusedMoEConfig,
        enable_dbo: bool,
        mk_can_overlap_shared_experts: Callable[[], bool],
    ):
        super().__init__()

        # The SharedExperts need to handle DBO since they can be called from
        # an MK's finalize method.  We keep a list of outputs indexed by current
        # DBO ubatch id to handle this case.  If DBO is not enabled, the
        # index is always 0 and the second output list element is ignored.
        self.enable_dbo = enable_dbo
        self._output: list[torch.Tensor | None] = [None, None]
        self._layer = layer
        self._moe_config = moe_config

        self._mk_can_overlap_shared_experts = mk_can_overlap_shared_experts
        self._aux_stream_warmed = False

        # With fully-sharded LoRA the shared experts' LoRA layers issue TP
        # collectives themselves, so they must not run on the aux stream
        # (see _disable_shared_experts_overlap).
        vllm_config = get_current_vllm_config_or_none()
        lora_config = vllm_config.lora_config if vllm_config is not None else None
        self._lora_fully_sharded = (
            lora_config is not None and lora_config.fully_sharded_loras
        )

        # Allow disabling of the separate shared experts stream for
        # debug purposes.
        # TODO: Remove this after more extensive testings with TP/DP
        # and other execution modes
        if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
            logger.debug_once("Disabling MoE shared_experts cuda stream")
            self._stream = None
        else:
            self._stream = aux_stream()
            if self._stream is not None:
                logger.debug_once("Enabled separate cuda stream for MoE shared_experts")
                # One pair per DBO ubatch id to sync aux and main stream.
                self._input_ready_event = [torch.cuda.Event(), torch.cuda.Event()]
                self._output_ready_event = [torch.cuda.Event(), torch.cuda.Event()]

    # TODO(bnell): Hack for elastic_ep. Get rid of this
    def _set_moe_config(self, new_moe_config: FusedMoEConfig):
        self.moe_config = new_moe_config

    @property
    def _disable_shared_experts_overlap(self) -> bool:
        # Disable shared expert overlap if:
        #   - we are using flashinfer with DP, since there nothing to gain
        #   - we are using fully-sharded LoRA: the shared experts' LoRA layers
        #     all-gather / all-reduce across TP, and so does the routed
        #     experts' fused MoE LoRA kernel on the main stream. Two
        #     collectives in flight on the same communicator from different
        #     streams become independent branches under CUDA graph capture,
        #     and replay order is not guaranteed to match across ranks, which
        #     deadlocks NCCL (https://github.com/vllm-project/vllm/issues/60845).
        if self._lora_fully_sharded:
            return True

        parallel_config = self._moe_config.moe_parallel_config
        if getattr(self._layer, "shard_sequence_parallel", False):
            # TODO: we may enable this to optimize further
            return True
        return parallel_config.use_fi_nvl_two_sided_kernels

    def _determine_shared_experts_order(
        self,
        hidden_states: torch.Tensor,
    ) -> SharedExpertsOrder:
        if self._disable_shared_experts_overlap:
            return SharedExpertsOrder.NO_OVERLAP

        if self._mk_can_overlap_shared_experts():
            return SharedExpertsOrder.MK_INTERNAL_OVERLAPPED

        should_run_shared_in_aux_stream = (
            current_platform.is_cuda_alike()
            and self._stream is not None
            and hidden_states.shape[0]
            <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        )

        if should_run_shared_in_aux_stream:
            return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        else:
            return SharedExpertsOrder.NO_OVERLAP

    def maybe_forward_async(self, shared_experts_input: torch.Tensor) -> bool:
        """Enqueue shared experts on the aux stream without waiting for them.

        Returns true if the shared experts were enqueued, false otherwise. Call
        `wait` to wait for the shared experts to finish if this returns true.
        """
        if (
            self._determine_shared_experts_order(shared_experts_input)
            != SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        ):
            return False
        assert self._stream is not None
        idx = self._output_idx
        assert self._output[idx] is None
        self._input_ready_event[idx].record(current_stream())
        with torch.cuda.stream(self._stream):
            self._input_ready_event[idx].wait(self._stream)
            self._output[idx] = self._layer(shared_experts_input)
            self._output_ready_event[idx].record(self._stream)
        self._aux_stream_warmed = True
        return True

    @property
    def needs_aux_stream_warmup(self) -> bool:
        """Whether this layer can dispatch onto aux_stream but has not yet done so."""
        return (
            not self._aux_stream_warmed
            and current_platform.is_cuda_alike()
            and self._stream is not None
            and envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD > 0
            and not self._disable_shared_experts_overlap
            and not self._mk_can_overlap_shared_experts()
        )

    def wait(self) -> None:
        """Block the main stream until `maybe_forward_async` output is ready."""
        assert self._stream is not None
        self._output_ready_event[self._output_idx].wait(current_stream())

    @property
    def _output_idx(self) -> int:
        return dbo_current_ubatch_id() if self.enable_dbo else 0

    @property
    def output(self) -> torch.Tensor:
        assert self._output[self._output_idx] is not None
        output = self._output[self._output_idx]
        self._output[self._output_idx] = None
        return output

    def forward(
        self,
        shared_experts_input: torch.Tensor,
        order: SharedExpertsOrder,
    ):
        experts_order = self._determine_shared_experts_order(shared_experts_input)

        if order != experts_order:
            return None

        assert self._output[self._output_idx] is None

        self._output[self._output_idx] = self._layer(shared_experts_input)

        assert self._output[self._output_idx] is not None


def needs_shared_experts_aux_stream_warmup(model: torch.nn.Module) -> bool:
    """Return True if any SharedExperts layer may use aux_stream after workspace
    locking but has not yet executed on aux_stream during warmup.

    Synchronizes across pipeline-parallel ranks so ranks without MoE layers
    stay in lockstep with ranks that need a 1-token warmup pass.
    """
    needs_warmup = any(
        module.needs_aux_stream_warmup
        for module in model.modules()
        if isinstance(module, SharedExperts)
    )
    if model_parallel_is_initialized():
        pp_group = get_pp_group()
        if pp_group.world_size > 1:
            flag = torch.tensor([int(needs_warmup)], dtype=torch.int32, device="cpu")
            pp_group.cpu_all_reduce_(flag)
            needs_warmup = int(flag.item()) > 0
    return needs_warmup
