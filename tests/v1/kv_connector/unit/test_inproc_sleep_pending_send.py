# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An in-process sleep waits for the connector sends of finished requests."""

from typing import Any

import pytest

from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.cpu_test


class DelayedSendConnector(KVConnectorBase_V1):
    """Keeps a finished request's blocks for a send that the worker reports
    done once it learns that the request finished, as a P/D producer does when
    the decode side reads the KV cache right away."""

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return 0, False

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ) -> None:
        pass

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        return KVConnectorMetadata()

    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return True, None

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        return set(finished_req_ids) or None, None

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(
        self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any
    ) -> None:
        pass

    def wait_for_save(self) -> None:
        pass


@pytest.mark.parametrize("reset_connector", [True, False])
def test_inproc_sleep_waits_for_pending_kv_send(
    vllm_runner, monkeypatch: pytest.MonkeyPatch, reset_connector: bool
):
    """A sleep right after a request finishes, while its connector send is
    still pending, waits for the send before it discards the KV cache, whether
    or not it resets the connector's cache."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    transfer_config = KVTransferConfig(
        kv_connector=DelayedSendConnector.__name__,
        kv_connector_module_path=__name__,
        kv_role="kv_both",
    )
    prompt = "The capital of France is"
    sampling_params = SamplingParams(temperature=0, max_tokens=4)

    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        enable_sleep_mode=current_platform.is_sleep_mode_available(),
        kv_transfer_config=transfer_config,
        kv_cache_memory_bytes=64 << 20,
        max_model_len=128,
        max_num_seqs=4,
    ) as runner:
        llm = runner.llm
        expected = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
        scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        # The finished request still holds its blocks for the pending send.
        assert len(scheduler.requests) == 1

        llm.sleep(level=1, reset_connector=reset_connector)

        assert not scheduler.requests
        llm.wake_up()
        output = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
        assert output.outputs[0].token_ids == expected.outputs[0].token_ids
