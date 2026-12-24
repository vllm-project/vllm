# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-engine regression for shared in-flight Mooncake Store loads.

Two requests that hit the same stored prefix enter the same scheduling step.
With `shared_load_wait_ms > 0` the second request defers to the first
request's in-flight load and later reuses the loaded blocks from the local
prefix cache instead of issuing another Store GET. The test checks one Store
`load_get` for the pair and compares both outputs with a cold request via
`check_logprobs_close` (`always_check_logprobs=False`: matching tokens pass
without comparing logprobs; a mismatch is accepted when each sampled token is
in the other's top-k logprobs).
"""

import contextlib
import json
import random
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator

import pytest

from tests.models.utils import check_logprobs_close
from vllm import RequestOutput, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.metrics.reader import Counter

MODEL = "Qwen/Qwen3-0.6B"
BLOCK_SIZE = 16
PROMPT_LEN = 512
# The last token is always recomputed, so the stored prompt is looked up to
# its last full hash block below PROMPT_LEN.
EXPECTED_CACHED_TOKENS = (PROMPT_LEN - 1) // BLOCK_SIZE * BLOCK_SIZE
MAX_TOKENS = 8
NUM_LOGPROBS = 5
SHARED_LOAD_WAIT_MS = 10_000
STORE_WAIT_TIMEOUT_S = 60


@pytest.fixture
def mooncake_store(tmp_path, monkeypatch) -> Iterator[None]:
    """Run a local Mooncake master and point the engine at a TCP Store."""
    if shutil.which("mooncake_master") is None:
        pytest.skip("mooncake_master is not installed")
    port = get_open_port()
    log_path = tmp_path / "mooncake_master.log"
    with open(log_path, "w") as log:
        master = subprocess.Popen(
            [
                "mooncake_master",
                f"--port={port}",
                f"--metrics_port={get_open_port()}",
                "--enable_metric_reporting=false",
                "--default_kv_lease_ttl=60000",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + STORE_WAIT_TIMEOUT_S
        while True:
            assert master.poll() is None, log_path.read_text()
            with (
                contextlib.suppress(OSError),
                socket.create_connection(("127.0.0.1", port)),
            ):
                break
            assert time.monotonic() < deadline, "Mooncake master did not start"
            time.sleep(0.1)
        config_path = tmp_path / "mooncake.json"
        config_path.write_text(
            json.dumps(
                {
                    "mode": "embedded",
                    "metadata_server": "P2PHANDSHAKE",
                    "master_server_address": f"127.0.0.1:{port}",
                    "protocol": "tcp",
                    "device_name": "",
                    "global_segment_size": "2GB",
                    "local_buffer_size": "512MB",
                    "enable_offload": False,
                }
            )
        )
        monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
        monkeypatch.setenv("MC_MAX_MR_SIZE", str(2 << 30))
        yield
    finally:
        master.kill()
        master.wait()


def _reset_gpu_prefix_cache(llm) -> None:
    """Drop local prefix-cache entries but keep the external Mooncake Store."""
    deadline = time.monotonic() + STORE_WAIT_TIMEOUT_S
    while not llm.reset_prefix_cache(reset_connector=False):
        assert time.monotonic() < deadline, "GPU prefix cache reset timed out"
        # An in-process engine stops stepping once the last output is
        # delivered; pump one step so pending Store save completions release
        # their pinned blocks before retrying the reset.
        llm.llm_engine.step()
        time.sleep(0.05)


def _store_operation_count(llm, operation: str) -> int:
    return sum(
        metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, Counter)
        and metric.name.removesuffix("_total") == "vllm:mooncake_store_operation"
        and metric.labels.get("operation") == operation
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Mooncake Store shared-load e2e requires a GPU backend",
)
@pytest.mark.usefixtures("mooncake_store")
def test_overlapping_shared_prefix_loads_once(vllm_runner) -> None:
    """Two overlapping shared-prefix requests issue one Store load."""
    kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={
            "load_async": True,
            "shared_load_wait_ms": SHARED_LOAD_WAIT_MS,
        },
    )
    rng = random.Random(0)
    prompt = [rng.randrange(1000, 30000) for _ in range(PROMPT_LEN)]
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        logprobs=NUM_LOGPROBS,
    )

    with vllm_runner(
        MODEL,
        max_model_len=1024,
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
        disable_log_stats=False,
        kv_transfer_config=kv_transfer_config,
    ) as runner:
        llm = runner.get_llm()
        seed = llm.generate(
            [TokensPrompt(prompt_token_ids=prompt)],
            SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )[0]
        assert seed.num_cached_tokens == 0

        # Wait for the seed save to release its pinned blocks, then clear the
        # local cache so both requests must match the stored prefix.
        _reset_gpu_prefix_cache(llm)
        load_gets_before = _store_operation_count(llm, "load_get")

        # Hold scheduling while both prompts are added so the first step sees
        # both requests. With the default multiprocess engine, a plain
        # generate() adds prompts one at a time while the engine is already
        # stepping, so the second request could arrive after the first load
        # published its blocks and match them through plain prefix caching.
        llm.sleep(level=0, mode="keep")
        try:
            llm.enqueue(
                [
                    TokensPrompt(prompt_token_ids=prompt),
                    TokensPrompt(prompt_token_ids=prompt),
                ],
                params,
                use_tqdm=False,
            )
        finally:
            llm.wake_up(tags=["scheduling"])
        outputs = llm.wait_for_completion(output_type=RequestOutput, use_tqdm=False)
        load_gets_after = _store_operation_count(llm, "load_get")
        control = llm.generate(
            [TokensPrompt(prompt_token_ids=prompt, cache_salt="cold-control")],
            params,
            use_tqdm=False,
        )[0]

    print(
        "shared_load_e2e:",
        f"load_get_delta={load_gets_after - load_gets_before}",
        f"num_cached_tokens={[out.num_cached_tokens for out in outputs]}",
        f"control_num_cached_tokens={control.num_cached_tokens}",
    )
    assert load_gets_after - load_gets_before == 1, (
        "overlapping shared-prefix requests must share one store load, "
        f"got {load_gets_after - load_gets_before}"
    )
    assert [out.num_cached_tokens for out in outputs] == [
        EXPECTED_CACHED_TOKENS,
        EXPECTED_CACHED_TOKENS,
    ]
    assert control.num_cached_tokens == 0
    for out in outputs:
        check_logprobs_close(
            outputs_0_lst=[
                (
                    list(control.outputs[0].token_ids),
                    control.outputs[0].text,
                    control.outputs[0].logprobs,
                )
            ],
            outputs_1_lst=[
                (
                    list(out.outputs[0].token_ids),
                    out.outputs[0].text,
                    out.outputs[0].logprobs,
                )
            ],
            name_0="cold_control",
            name_1="shared_store_load",
        )
