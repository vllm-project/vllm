# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.gc_utils import freeze_gc_heap
from vllm.utils.mem_utils import MemorySnapshot, format_gib
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.kv_cache_interface import KVCacheLayerConfig
from vllm.v1.worker.gpu_worker import Worker, init_worker_distributed_environment
from vllm.v1.worker.xpu_model_runner import (
    XPUMMEncoderModelRunner,
    XPUModelRunner,
)

from .utils import request_memory

if TYPE_CHECKING:
    from vllm.models.qwen4_exp.xpu.specialized_decode import SpecializedDecode
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.worker_base import CompilationTimes

logger = init_logger(__name__)


class XPUWorker(Worker):
    """A XPU worker class."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        super().__init__(
            vllm_config, local_rank, rank, distributed_init_method, is_driver_worker
        )
        device_config = self.device_config
        assert device_config.device_type == "xpu"
        assert current_platform.is_xpu()
        self._qwen4_specialized_decode: SpecializedDecode | None = None

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        # XPU FlashAttention's supported kernel block sizes depend on the current
        # config; sliding-window layers query them while building their specs.
        with set_current_vllm_config(self.vllm_config):
            return super().get_kv_cache_layer_configs()

    def init_device(self):
        # In DP mode, XPU workers see all visible devices.
        # Offset local_rank by the local DP shard.
        parallel_config = self.parallel_config
        if (
            parallel_config.distributed_executor_backend
            not in ("ray", "external_launcher")
            and parallel_config.data_parallel_backend != "ray"
            and (
                parallel_config.data_parallel_external_lb
                or parallel_config.nnodes_within_dp == 1
            )
        ):
            dp_local_rank = parallel_config.data_parallel_rank_local
            if dp_local_rank is None:
                dp_local_rank = parallel_config.data_parallel_index
            replica_world_size = parallel_config.world_size
            visible_device_count = torch.accelerator.device_count()

            if parallel_config.data_parallel_external_lb:
                if parallel_config.nnodes_within_dp > 1:
                    # The replica spans nodes, so use its node-local shard.
                    replica_world_size = parallel_config.local_world_size
                    if replica_world_size > visible_device_count:
                        raise ValueError(
                            f"Local TP/PP/PCP replica size ({replica_world_size}) "
                            "exceeds the number of visible XPU devices "
                            f"({visible_device_count})."
                        )
                    local_dp_capacity = visible_device_count // replica_world_size
                elif replica_world_size < visible_device_count:
                    # A node can host multiple complete TP/PP/PCP replicas.
                    local_dp_capacity = visible_device_count // replica_world_size
                    if visible_device_count % replica_world_size != 0:
                        logger.warning_once(
                            "XPU external LB cannot evenly divide "
                            "%d visible devices into TP/PP/PCP replicas of "
                            "size %d. This node can host %d complete DP "
                            "replicas, leaving %d visible devices unused.",
                            visible_device_count,
                            replica_world_size,
                            local_dp_capacity,
                            visible_device_count % replica_world_size,
                        )
                elif replica_world_size == visible_device_count:
                    # A node hosts exactly one complete TP/PP/PCP replica.
                    local_dp_capacity = 1
                    logger.warning_once(
                        "XPU external LB sees exactly enough devices for one "
                        "TP/PP/PCP replica. This may be the intended "
                        "configuration, but it may also indicate that device "
                        "visibility is misconfigured. Every DP rank must see "
                        "all XPU devices on its node; consider removing "
                        "ZE_AFFINITY_MASK or setting it to expose the complete "
                        "device set."
                    )
                else:
                    # The topology says single-node, but the replica does not fit.
                    raise ValueError(
                        f"TP/PP/PCP replica size ({replica_world_size}) exceeds "
                        f"the number of visible XPU devices ({visible_device_count}), "
                        "but nnodes_within_dp is 1. Configure the multi-node "
                        "topology, or ensure every DP rank can see all devices "
                        "on its node."
                    )
                # Strip the node component off the global DP index to get this
                # engine's slot on its own node. Assumes the launcher assigns
                # DP ranks to nodes in contiguous blocks (node 0 gets ranks
                # 0..capacity-1, and so on), which is what the usual sequential
                # and one-pod-per-rank deployments do. A round-robin or
                # unbalanced assignment would silently map two engines onto the
                # same device.
                dp_local_rank = parallel_config.data_parallel_index % local_dp_capacity

            self.local_rank += dp_local_rank * replica_world_size

        device = self.device_config.device
        if (
            isinstance(device, torch.device)
            and device.type == "xpu"
            and current_platform.is_xpu()
        ):
            assigned_physical_gpu_ids = self.parallel_config.assigned_physical_gpu_ids
            if assigned_physical_gpu_ids is not None:
                from vllm.platforms.interface import set_assigned_physical_gpu_ids

                set_assigned_physical_gpu_ids(assigned_physical_gpu_ids)
                assert self.local_rank < len(assigned_physical_gpu_ids), (
                    f"local_rank {self.local_rank} is out of bounds for "
                    f"assigned_physical_gpu_ids {assigned_physical_gpu_ids}"
                )
                # NOTE: local_world_size is derived from parallel_config.nnodes,
                # which is only set for the "mp" multi-node backend. With the
                # "ray"/"external_launcher" backends nnodes stays 1, so
                # local_world_size collapses to the full world_size and this
                # check wrongly fires on cross-node deployments.
                # assigned_physical_gpu_ids is already per-node and the
                # local_rank bound above fully validates the mapping for
                # these backends, so skip the check for them.
                if parallel_config.distributed_executor_backend not in (
                    "ray",
                    "external_launcher",
                ):
                    assert parallel_config.local_world_size <= len(
                        assigned_physical_gpu_ids
                    ), (
                        f"local_world_size ({parallel_config.local_world_size})"
                        " exceeds assigned_physical_gpu_ids count "
                        f"({len(assigned_physical_gpu_ids)})"
                    )
            else:
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of "
                    f"bounds for {torch.accelerator.device_count()} devices."
                )

            visible_device_index = (
                current_platform.logical_device_id_to_visible_device_id(self.local_rank)
            )
            self.device = torch.device(f"xpu:{visible_device_index}")
            torch.accelerator.set_device_index(self.device)
            current_platform.check_if_supports_dtype(self.model_config.dtype)
            torch.accelerator.empty_cache()
            self.init_gpu_memory = torch.xpu.get_device_properties(
                visible_device_index
            ).total_memory
        else:
            raise RuntimeError(f"Unsupported device type: {self.device_config.device}")

        ENV_CCL_ATL_TRANSPORT = os.getenv("CCL_ATL_TRANSPORT", "ofi")
        ENV_LOCAL_WORLD_SIZE = os.getenv(
            "LOCAL_WORLD_SIZE", str(self.parallel_config.world_size)
        )
        os.environ["CCL_ATL_TRANSPORT"] = ENV_CCL_ATL_TRANSPORT
        os.environ["LOCAL_WORLD_SIZE"] = ENV_LOCAL_WORLD_SIZE
        os.environ["LOCAL_RANK"] = str(self.local_rank)

        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )

        # oneCCL warm-up; only meaningful for multi-device runs. Requiring it
        # with a single worker breaks platforms where oneCCL cannot enumerate
        # device topology (e.g. paravirtualized GPUs).
        if (
            self.parallel_config.world_size > 1
            and torch.distributed.is_xccl_available()
        ):
            torch.distributed.all_reduce(torch.zeros(1).xpu())

        # Set random seed.
        set_random_seed(self.model_config.seed)

        # Collect garbage, then freeze the startup heap so that later gc.collect()
        # calls (weight loading, memory profiling, KV cache sizing) skip it, as
        # Worker.init_device does. compile_or_warm_up_model unfreezes it and
        # refreezes the final heap.
        freeze_gc_heap()

        # Now take memory snapshot after NCCL is initialized
        torch.accelerator.empty_cache()

        # take current memory snapshot
        self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
        self.requested_memory = request_memory(init_snapshot, self.cache_config)
        logger.debug("worker init memory snapshot: %r", self.init_snapshot)
        logger.debug(
            "worker requested memory: %sGiB", format_gib(self.requested_memory)
        )

        self._init_workspace_and_model_runner()

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            return XPUMMEncoderModelRunner(self.vllm_config, self.device)
        return XPUModelRunner(self.vllm_config, self.device)

    @torch.inference_mode()
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        super().load_model(load_dummy_weights=load_dummy_weights)
        if (
            not self.vllm_config.kernel_config.monokernel
            or self.model_config.hf_text_config.model_type != "qwen4_exp_text"
        ):
            return

        from vllm.models.qwen4_exp.xpu.specialized_decode import SpecializedDecode

        target = self.model_runner.get_model()
        target = getattr(target, "language_model", target).model
        draft = self.get_draft_model()
        if draft is None and self.vllm_config.speculative_config is not None:
            raise RuntimeError("Qwen4 XPU mono requires the loaded MTP draft")
        self._qwen4_specialized_decode = SpecializedDecode(
            self.vllm_config, target, draft.model if draft is not None else None
        )

    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> "ModelRunnerOutput | AsyncModelRunnerOutput":
        output = super().sample_tokens(grammar_output)
        if self._qwen4_specialized_decode is not None:
            self._qwen4_specialized_decode.fail_stop.after_step()
        return output

    def _compile_or_warm_up_model(self) -> "CompilationTimes":
        times = super()._compile_or_warm_up_model()
        if self._qwen4_specialized_decode is not None:
            self._qwen4_specialized_decode.fail_stop.check_startup()
        return times

    def shutdown(self) -> None:
        logger.info(
            "XPUWorker shutdown: cleaning up (rank=%d, local_rank=%d)",
            self.rank,
            self.local_rank,
        )
        super().shutdown()
        from vllm.device_allocator.xpumem import XpuMemAllocator

        if XpuMemAllocator.instance is not None:
            XpuMemAllocator.instance.release_pools()
        logger.info(
            "XPUWorker shutdown: done (rank=%d, local_rank=%d)",
            self.rank,
            self.local_rank,
        )
