# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class HcAllReduce:
    """One Lamport workspace shared by the Qwen4 HC boundaries."""

    hidden_size = 2048
    streams = 4
    max_tokens = 32

    @classmethod
    def create(cls, config: "VllmConfig") -> "HcAllReduce | None":
        extra = config.additional_config
        if not isinstance(extra, dict) or extra.get("qwen4_hc_allreduce") is not True:
            return None

        text = config.model_config.hf_text_config
        parallel = config.parallel_config
        graphs = config.compilation_config.cudagraph_mode
        if (
            parallel.tensor_parallel_size != 2
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.enable_hc_sp
            or parallel.use_sequence_parallel_moe
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.use_ubatching
            or parallel.disable_custom_all_reduce
            or config.lora_config is not None
            or config.model_config.enable_sleep_mode
            or envs.VLLM_BATCH_INVARIANT
            or not current_platform.is_device_capability_family(100)
            or config.model_config.dtype != torch.bfloat16
            or text.hidden_size != cls.hidden_size
            or text.hc_count != cls.streams
            or graphs is None
            or graphs.decode_mode() != CUDAGraphMode.FULL
            or graphs.mixed_mode() == CUDAGraphMode.FULL
        ):
            raise ValueError(
                "qwen4_hc_allreduce requires Qwen4-35B-A3B geometry, BF16 "
                "activations, Blackwell TP2, and FULL decode CUDA graphs "
                "with replicated hidden states."
            )
        return cls()

    def __init__(self) -> None:
        if not hasattr(torch.ops._C, "qwen4_exp_hc_allreduce") or not has_flashinfer():
            raise RuntimeError("qwen4_hc_allreduce requires the CUDA op and FlashInfer")

        from flashinfer.comm.mnnvl import (
            TorchDistBackend,
            all_ranks_agree,
            is_multicast_supported,
        )
        from torch.distributed import _symmetric_memory as symm_mem

        tp = get_tp_group()
        group = tp.device_group
        device_index = torch.accelerator.current_device_index()
        device = torch.device("cuda", device_index)
        if not all_ranks_agree(
            TorchDistBackend(group=group), is_multicast_supported(device_index)
        ):
            raise RuntimeError("qwen4_hc_allreduce requires NVLink multicast")

        numel = self.max_tokens * self.hidden_size
        self.mailbox = symm_mem.empty((3 * numel,), dtype=torch.bfloat16, device=device)
        self.handle = symm_mem.rendezvous(self.mailbox, group)
        self.peer = self.handle.get_buffer(
            1 - tp.rank_in_group, self.mailbox.shape, torch.bfloat16, 0
        )
        # The Lamport protocol uses packed FP32 negative zero as its sentinel.
        self.mailbox.view(torch.int32).fill_(-(1 << 31))
        self.flags = torch.tensor(
            [0, 2, numel * self.mailbox.element_size(), 0, 0, 0, 0, 0, 0],
            dtype=torch.uint32,
            device=device,
        )
        torch.accelerator.synchronize(device)
        tp.barrier()

    def supports(
        self, partial: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
    ) -> bool:
        if not 0 < partial.shape[0] <= self.max_tokens:
            return False
        if not is_forward_context_available():
            return False
        # With mixed FULL graphs excluded at setup, FULL is a decode graph.
        return (
            get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            and all(
                x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.storage_offset() % 8 == 0
                for x in (partial, residual, weight)
            )
        )

    def __call__(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        injection: torch.Tensor | None,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.empty_like(residual)
        normalized = torch.empty_like(residual)
        torch.ops._C.qwen4_exp_hc_allreduce(
            partial,
            residual,
            injection,
            weight,
            combined,
            normalized,
            self.mailbox,
            self.flags,
            self.peer,
            eps,
        )
        return combined, normalized
