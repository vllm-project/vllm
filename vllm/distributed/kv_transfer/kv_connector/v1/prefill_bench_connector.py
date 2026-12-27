# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorScheduler,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


class PrefillBenchConnector(DecodeBenchConnector):
    """Supply synthetic prefix KV for fixed-suffix prefill benchmarks."""

    def _make_scheduler(
        self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> "PrefillBenchConnectorScheduler":
        return PrefillBenchConnectorScheduler(vllm_config, kv_cache_config)


class PrefillBenchConnectorScheduler(DecodeBenchConnectorScheduler):
    def __init__(self, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"):
        super().__init__(vllm_config, kv_cache_config)
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        suffix_tokens = kv_transfer_config.get_from_extra_config(
            "uncached_prompt_tokens", None
        )
        if type(suffix_tokens) is not int or suffix_tokens < 1:
            raise ValueError("uncached_prompt_tokens must be a positive integer")
        if vllm_config.cache_config.enable_prefix_caching:
            raise ValueError(
                "PrefillBenchConnector requires --no-enable-prefix-caching"
            )
        self.uncached_prompt_tokens = suffix_tokens

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        return max(0, request.num_prompt_tokens - self.uncached_prompt_tokens), False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        if num_external_tokens > 0:
            self._queue_fill(
                request.request_id,
                blocks,
                num_external_tokens,
                num_local_computed_tokens=0,
            )
