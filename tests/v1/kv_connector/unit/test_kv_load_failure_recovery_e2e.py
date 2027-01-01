# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import shutil
from pathlib import Path

from examples.disaggregated.kv_load_failure_recovery_offline import (
    load_recovery_example_connector,
)
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.v1.request import Request

MODEL = "Qwen/Qwen3-0.6B"
EXAMPLE_DIR = (
    Path(__file__).resolve().parents[4]
    / "examples/disaggregated/kv_load_failure_recovery_offline"
)
PROMPTS = [
    "Hi " * 1000 + "Hello, my name is",
    "Hi " * 1000 + "The capital of France is",
    "Hey " * 500 + "Your name is",
    "Hey " * 500 + "The capital of China is",
]


class FailingConnector(load_recovery_example_connector.LoadRecoveryExampleConnector):
    def _found_match_for_request(self, request: Request) -> bool:
        return request.num_prompt_tokens > self._block_size


def test_embed_after_kv_load_failure(vllm_runner, tmp_path):
    config = KVTransferConfig(
        kv_connector="FailingConnector",
        kv_connector_module_path=__name__,
        kv_role="kv_consumer",
        kv_load_failure_policy="fail",
        kv_connector_extra_config={
            "shared_storage_path": str(tmp_path),
            "async_load": True,
        },
    )
    with vllm_runner(
        MODEL,
        runner="pooling",
        convert="embed",
        enforce_eager=True,
        max_model_len=128,
        block_size=16,
        enable_prefix_caching=False,
        kv_transfer_config=config,
    ) as runner:
        llm = runner.llm
        (failed,) = llm.embed([{"prompt_token_ids": [21, 43] * 32 + [21]}])
        assert failed.error is not None
        assert "Failed to load KV cache" in failed.error.message
        assert not llm.llm_engine.has_unfinished_requests()

        (result,) = llm.embed([{"prompt_token_ids": [21, 43, 21]}])
        assert result.error is None
        assert result.outputs.embedding
        assert not llm.llm_engine.has_unfinished_requests()


def _kv_transfer_config(store: Path, inject_failures: bool) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector=(
            "LoadRecoveryExampleConnector" if inject_failures else "ExampleConnector"
        ),
        kv_connector_module_path=(
            "load_recovery_example_connector" if inject_failures else None
        ),
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "shared_storage_path": str(store),
            "async_load": False,
        },
    )


def test_sync_kv_load_failure_recovery_matches_reference(
    vllm_runner, tmp_path, monkeypatch, caplog, temporary_enable_log_propagate
):
    """With async scheduling, requests whose sync KV loads fail generate the
    same tokens as when every load succeeds."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    engine_kwargs = dict(
        enforce_eager=True,
        async_scheduling=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_model_len=2048,
        gpu_memory_utilization=0.3,
        attention_config={"backend": "TRITON_ATTN"},
    )

    # Store the prompts' KV, then load it back in small chunks so that several
    # steps of each request are in flight when a load fails.
    snapshot = tmp_path / "snapshot"
    with vllm_runner(
        MODEL,
        max_num_batched_tokens=2048,
        kv_transfer_config=_kv_transfer_config(snapshot, inject_failures=False),
        **engine_kwargs,
    ) as runner:
        prefilled = runner.llm.generate(
            PROMPTS, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
        )
    prompts = [
        {"prompt_token_ids": out.prompt_token_ids + list(out.outputs[0].token_ids)}
        for out in prefilled
    ]

    tokens = []
    for inject_failures in (False, True):
        store = tmp_path / f"store-{inject_failures}"
        shutil.copytree(snapshot, store)
        with vllm_runner(
            MODEL,
            max_num_batched_tokens=64,
            kv_transfer_config=_kv_transfer_config(store, inject_failures),
            **engine_kwargs,
        ) as runner:
            outputs = runner.llm.generate(
                prompts, SamplingParams(temperature=0, max_tokens=10), use_tqdm=False
            )
        tokens.append([list(out.outputs[0].token_ids) for out in outputs])

    assert "Recovered from KV load failure" in caplog.text
    assert tokens[1] == tokens[0]
