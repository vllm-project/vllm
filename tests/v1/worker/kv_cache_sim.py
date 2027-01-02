# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.model_loader.utils import initialize_model
from vllm.tasks import SupportedTask
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.cpu.attn_utils import get_kv_cache_layer_configs
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase


class KVCacheSimWorker(WorkerBase):
    """Run synchronous text generation with real cache planning and fixed tokens."""

    def init_device(self) -> None:
        self.device = torch.device("cpu")
        self.prefill_lens: dict[str, int] = {}
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            backend="gloo",
        )

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with set_default_torch_dtype(self.model_config.dtype), torch.device("meta"):
            self.model = initialize_model(self.vllm_config)

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)

    def determine_available_memory(self) -> int:
        budget = self.cache_config.kv_cache_memory_bytes
        assert budget is not None
        return budget

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return get_kv_cache_layer_configs(self.vllm_config)

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

    def compile_or_warm_up_model(self) -> CompilationTimes:
        return CompilationTimes(0, 0)

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        for req_id in scheduler_output.finished_req_ids:
            self.prefill_lens.pop(req_id, None)
        cached = scheduler_output.scheduled_cached_reqs
        computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        for req in scheduler_output.scheduled_new_reqs:
            self.prefill_lens[req.req_id] = len(req.prefill_token_ids)
            computed[req.req_id] = req.num_computed_tokens

        scheduled = scheduler_output.num_scheduled_tokens
        return ModelRunnerOutput(
            req_ids=list(scheduled),
            sampled_token_ids=[
                [42] if computed[rid] + count >= self.prefill_lens[rid] else []
                for rid, count in scheduled.items()
            ],
        )
