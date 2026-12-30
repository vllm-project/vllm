# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-GPU filesystem-tiering restart tests.

The first server computes one visual encoding and writes it to the filesystem
tier. The second server starts with an empty CPU tier, recovers the filesystem
index, and must promote the same encoding through the existing CPU-to-GPU load
path, including concurrent requests for the same image.

Run on one CUDA, ROCm or XPU GPU with::

    .venv/bin/python -m pytest -q -s \
      tests/v1/ec_connector/integration/test_filesystem_tiering.py
"""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from threading import Barrier
from typing import Any

import psutil
import pytest
import requests
from PIL import Image

from tests.utils import RemoteOpenAIServer
from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.config import ECTransferConfig
from vllm.multimodal.utils import encode_image_url
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.utils.system_utils import kill_process_tree

MODEL = os.environ.get("MODEL", "Qwen/Qwen3-VL-8B-Instruct")
_ITEM_UUID = "ec-tiering-image"


def _ec_config(cache_root: Path) -> str:
    return json.dumps(
        {
            "ec_connector": "ECTieringConnector",
            "ec_role": "ec_both",
            "ec_connector_extra_config": {
                "ec_cpu_bytes": 512 << 20,
                "secondary_tiers": [
                    {
                        "type": "fs",
                        "root_dir": str(cache_root),
                        "capacity_bytes": 10 << 30,
                        "n_read_threads": 4,
                        "n_write_threads": 2,
                        "backpressure": {"enabled": False},
                    }
                ],
            },
        }
    )


def _server_args(cache_root: Path, max_num_seqs: int = 1) -> list[str]:
    return [
        "--host",
        "127.0.0.1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        "0.8",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--ec-transfer-config",
        _ec_config(cache_root),
    ]


def _image() -> Image.Image:
    image_path = os.environ.get("EC_TEST_IMAGE")
    with (
        Image.open(image_path) if image_path else ImageAsset("cherry_blossom").pil_image
    ) as source:
        image = source.convert("RGB")
    image.thumbnail((224, 224))
    return image


def _request_body() -> dict:
    image = _image()
    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_url(image)},
                        "uuid": _ITEM_UUID,
                    },
                    {
                        "type": "text",
                        "text": "Describe this image briefly.",
                    },
                ],
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
        "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _complete(server: RemoteOpenAIServer, body: dict) -> str:
    response = requests.post(
        server.url_for("v1/chat/completions"),
        json=body,
        timeout=600,
    )
    result = response.json()
    assert response.status_code == 200, result
    content = result["choices"][0]["message"]["content"]
    assert content, result
    return content


def _wait_for_entries(cache_root: Path, timeout: float = 60) -> list[Path]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        entries = list(cache_root.rglob("*.ec"))
        if entries and all(entry.stat().st_size > 0 for entry in entries):
            return entries
        time.sleep(0.1)
    raise AssertionError("no complete .ec entry was published before timeout")


def _keep_pause_with_waiting_image_request(cache_root: Path) -> None:
    prompt = {
        "prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Describe this image briefly.<|im_end|>\n<|im_start|>assistant\n",
        "multi_modal_data": {"image": _image()},
    }
    params = SamplingParams(max_tokens=16, temperature=0, seed=0)
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        enable_prefix_caching=False,
        ec_transfer_config=ECTransferConfig(**json.loads(_ec_config(cache_root))),
    )
    [first] = llm.generate(prompt, params, use_tqdm=False)

    engine = llm.llm_engine
    client: Any = engine.engine_core
    outputs = []
    try:
        client.call_utility("pause_generation", "keep", False)
        engine.add_request("waiting", prompt, params)
        client.call_utility("pause_generation", "keep", True)
        client.call_utility("resume_scheduler")
        while engine.has_unfinished_requests():
            outputs.extend(engine.step())
    finally:
        client.shutdown()
    [output] = [o for o in outputs if o.finished]
    assert isinstance(output, RequestOutput)
    assert output.outputs[0].text == first.outputs[0].text


def _stop(process: multiprocessing.process.BaseProcess) -> None:
    assert process.pid is not None
    children = psutil.Process(process.pid).children(recursive=True)
    regions: list[str] = []
    for child in children:
        with suppress(psutil.Error):
            regions += [
                file.path
                for file in child.open_files()
                if file.path.startswith("/dev/shm/vllm_ec_")
            ]
    os.kill(process.pid, signal.SIGINT)
    process.join(timeout=60)
    if process.is_alive():
        kill_process_tree(process.pid)
        process.join()
    for child in children:
        with suppress(psutil.Error):
            child.kill()
    for region in regions:
        Path(region).unlink(missing_ok=True)


def test_keep_pause_completes_while_an_image_request_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not current_platform.is_cuda_alike() or current_platform.device_count() < 1:
        pytest.skip("Requires one CUDA or ROCm GPU")

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    process = multiprocessing.get_context("spawn").Process(
        target=_keep_pause_with_waiting_image_request,
        args=(tmp_path / "encoder-cache",),
    )
    process.start()
    process.join(timeout=600)
    if process.is_alive():
        _stop(process)
        pytest.fail("pause and resume did not finish within 600 seconds")
    assert process.exitcode == 0


@pytest.mark.parametrize("request_count", [1, 2], ids=["single", "concurrent"])
def test_filesystem_entry_survives_restart_and_is_promoted(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    request_count: int,
) -> None:
    if (
        not (current_platform.is_cuda_alike() or current_platform.is_xpu())
        or current_platform.device_count() < 1
    ):
        pytest.skip("Requires one CUDA, ROCm or XPU GPU")

    cache_root = tmp_path / "encoder-cache"
    common = _server_args(cache_root)
    env = {"VLLM_LOGGING_LEVEL": "DEBUG"}
    body = _request_body()

    with RemoteOpenAIServer(
        MODEL,
        common,
        env_dict=env,
        max_wait_seconds=1200,
    ) as first_server:
        _complete(first_server, body)
        entries = _wait_for_entries(cache_root)

    first_logs = capfd.readouterr()
    assert entries
    first_log_text = (first_logs.out + first_logs.err).lower()
    assert "encoder-cache filesystem store failed" not in first_log_text
    assert "failed to submit encoder-cache filesystem store" not in first_log_text

    with RemoteOpenAIServer(
        MODEL,
        _server_args(cache_root, max_num_seqs=request_count),
        env_dict=env,
        max_wait_seconds=1200,
    ) as second_server:
        if request_count == 1:
            second_outputs = [_complete(second_server, body)]
        else:
            barrier = Barrier(request_count)

            def complete_together() -> str:
                barrier.wait(timeout=30)
                return _complete(second_server, body)

            with ThreadPoolExecutor(max_workers=request_count) as executor:
                futures = [
                    executor.submit(complete_together) for _ in range(request_count)
                ]
                second_outputs = [future.result(timeout=660) for future in futures]

    second_logs = capfd.readouterr()
    combined_logs = second_logs.out + second_logs.err
    log_tail = combined_logs[-8000:]
    # Generated text can differ across batch sizes even with greedy sampling.
    assert len(second_outputs) == request_count
    assert "EC consumer: mm_hash=" in combined_logs, log_tail
    assert "unpinned after load" in combined_logs, log_tail
    assert "encoder-cache filesystem load failed" not in combined_logs.lower()


@pytest.fixture
def reset_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    if not current_platform.is_cuda_alike() or current_platform.device_count() < 1:
        pytest.skip("Requires one CUDA or ROCm GPU")

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    cache_root = tmp_path / "encoder-cache"
    prompt = {
        "prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        "Describe this image briefly.<|im_end|>\n<|im_start|>assistant\n",
        "multi_modal_data": {"image": _image()},
        "multi_modal_uuids": {"image": [_ITEM_UUID]},
    }
    params = SamplingParams(max_tokens=16, temperature=0, seed=0)
    ec_config = json.loads(_ec_config(cache_root))
    if initial_version := getattr(request, "param", None):
        fs_config = ec_config["ec_connector_extra_config"]["secondary_tiers"][0]
        fs_config["initial_weight_version"] = initial_version
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        enable_prefix_caching=False,
        ec_transfer_config=ECTransferConfig(**ec_config),
    )
    [first] = llm.generate(prompt, params, use_tqdm=False)
    _wait_for_entries(cache_root)
    return llm, prompt, params, first


@pytest.mark.parametrize("reset_case", ["run-a/41"], indirect=True)
def test_weight_version_requires_idle_encoder_cache(reset_case) -> None:
    llm, prompt, _, _ = reset_case
    engine = llm.llm_engine
    client: Any = engine.engine_core
    core = client.engine_core
    llm.update_weight_version("run-a/41")
    engine.add_request(
        "kept-request", prompt, SamplingParams(min_tokens=4, max_tokens=4)
    )
    engine.step()
    assert engine.has_unfinished_requests()
    core.pause_scheduler(mode="keep", clear_cache=False)
    with pytest.raises(RuntimeError, match="requires all requests"):
        llm.update_weight_version("run-a/42")
    assert llm.get_weight_version() == "run-a/41"

    engine.abort_request(["kept-request"])
    with pytest.raises(ValueError, match="weight_version must be a non-empty string"):
        llm.update_weight_version(" ")
    assert llm.get_weight_version() == "run-a/41"

    llm.update_weight_version("run-a/42")
    assert llm.get_weight_version() == "run-a/42"
    core.resume_scheduler()


def test_cache_reset_during_filesystem_read_keeps_request_running(reset_case) -> None:
    llm, prompt, params, first = reset_case
    engine = llm.llm_engine
    client: Any = engine.engine_core
    core = client.engine_core
    scheduler = core.scheduler.ec_connector.connector_scheduler
    # Evict only the CPU copy so the request starts a filesystem read.
    scheduler._filesystem.drain()
    scheduler._tiering_manager.poll()
    scheduler._cache.reset()

    # Adding the request submits the filesystem read; reset before its completion
    # is handled. has_pending() would poll and could consume a fast read.
    engine.add_request("reset-during-read", prompt, params)
    assert scheduler._tiering_manager._pending_reads
    core.pause_scheduler(mode="keep", clear_cache=True)
    core.resume_scheduler()

    outputs = []
    deadline = time.monotonic() + 300
    while engine.has_unfinished_requests():
        assert time.monotonic() < deadline, "request did not finish"
        outputs.extend(engine.step())
    [output] = [o for o in outputs if o.finished]
    assert isinstance(output, RequestOutput)
    assert output.outputs[0].text == first.outputs[0].text


def test_cache_reset_recomputes_after_weight_update(reset_case) -> None:
    llm, prompt, params, first = reset_case

    def zero_projection(model):
        import torch

        with torch.no_grad():
            for merger in [model.visual.merger, *model.visual.deepstack_merger_list]:
                for param in merger.linear_fc2.parameters():
                    param.zero_()

    llm.apply_model(zero_projection)
    llm.reset_encoder_cache()
    [repeated] = llm.generate(prompt, params, use_tqdm=False)
    # A fresh identifier forces recomputation with the updated weights.
    fresh = {**prompt, "multi_modal_uuids": {"image": ["fresh-image"]}}
    [reference] = llm.generate(fresh, params, use_tqdm=False)
    assert reference.outputs[0].token_ids != first.outputs[0].token_ids
    assert repeated.outputs[0].token_ids == reference.outputs[0].token_ids


@pytest.mark.parametrize("tiered", [False, True])
def test_frozen_encoder_survives_unversioned_update(tmp_path, monkeypatch, tiered):
    if not current_platform.is_cuda_alike() or current_platform.device_count() < 1:
        pytest.skip("Requires one CUDA or ROCm GPU")

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    ec = ECTransferConfig(**json.loads(_ec_config(tmp_path))) if tiered else None
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        distributed_executor_backend="uni",
        ec_manager_config={"encoder_weight_version": "vision/1"},
        ec_transfer_config=ec,
        weight_transfer_config={"backend": "inproc", "allow_partial_updates": True},
    )
    prompt = {
        "prompt": "<|vision_start|><|image_pad|><|vision_end|>Describe the image.",
        "multi_modal_data": {"image": _image()},
        "multi_modal_uuids": {"image": [_ITEM_UUID]},
    }
    params = SamplingParams(max_tokens=4, temperature=0)
    llm.generate(prompt, params, use_tqdm=False)
    engine = llm.llm_engine
    client: Any = engine.engine_core
    core = client.engine_core
    deadline = time.monotonic() + 30
    while core.scheduler.has_requests() or core.batch_queue or core.deferred_step:
        if time.monotonic() >= deadline:
            pytest.fail("Timed out draining encoder cache transfers")
        engine.step()
    cache = core.scheduler.encoder_cache_manager
    keys = set(cache.cached)
    assert keys
    version = llm.get_weight_version()
    llm.init_weight_transfer_engine({"init_info": {}})
    try:
        # Mirror the frontend half of AsyncLLM.pause_generation.
        engine.renderer.clear_mm_cache()
        core.pause_scheduler(mode="abort", clear_cache=True)
        [weight] = llm.apply_model(
            lambda m: (
                m.language_model.model.layers[0].input_layernorm.weight.detach().clone()
            )
        )
        llm.start_weight_update()
        name = "model.language_model.layers.0.input_layernorm.weight"
        llm.update_weights({"update_info": {"weights": [(name, weight * 1.015625)]}})
        llm.finish_weight_update()
        assert llm.get_weight_version() == version
        assert set(cache.cached) == keys
        llm.update_weight_version("llm/2")
        assert set(cache.cached) == keys
        core.resume_scheduler()
        llm.generate(prompt, params, use_tqdm=False)
        llm.reset_encoder_cache()
        assert not cache.cached
    finally:
        llm.shutdown_weight_transfer_engine()
