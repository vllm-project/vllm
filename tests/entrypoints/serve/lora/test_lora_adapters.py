# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
import shutil
from contextlib import suppress

import openai  # use the official client for correctness check
import pytest
import pytest_asyncio
from prometheus_client.parser import text_string_to_metric_families

from tests.utils import RemoteOpenAIServer

# any model with a chat template should work here
MODEL_NAME = "Qwen/Qwen3-0.6B"


BADREQUEST_CASES = [
    (
        "test_rank",
        {"r": 1024},
        "is greater than max_lora_rank",
    ),
    ("test_dora", {"use_dora": True}, "does not yet support DoRA"),
    ("test_pissa", {"init_lora_weights": "pissa"}, "init_lora_weights='pissa'"),
    (
        "test_modules_to_save",
        {"modules_to_save": ["lm_head"]},
        "Unsupported modules_to_save",
    ),
]


@pytest.fixture(scope="module", params=[()])
def server_with_lora_modules_json(request, qwen3_lora_files):
    # Define the json format LoRA module configurations
    lora_module_1 = {
        "name": "qwen3-lora",
        "path": qwen3_lora_files,
        "base_model_name": MODEL_NAME,
    }

    args = [
        # use half precision for speed and memory savings in CI environment
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        # lora config below
        "--enable-lora",
        "--lora-modules",
        json.dumps(lora_module_1),
        "--max-lora-rank",
        "64",
        "--max-cpu-loras",
        "2",
        "--max-num-seqs",
        "64",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    args.extend(request.param)

    # Enable the /v1/load_lora_adapter endpoint
    envs = {
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
        "VLLM_SERVER_DEV_MODE": "1",
    }

    with RemoteOpenAIServer(MODEL_NAME, args, env_dict=envs) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server_with_lora_modules_json):
    async with server_with_lora_modules_json.get_async_client() as async_client:
        yield async_client


async def _load_lora_version(client, name, path, key):
    await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={
            "lora_name": name,
            "lora_path": str(path),
            "load_inplace": True,
            "lora_cache_key": key,
        },
    )


@pytest.mark.asyncio
async def test_static_lora_lineage(client: openai.AsyncOpenAI, qwen3_lora_files):
    models = await client.models.list()
    models = models.data
    served_model = models[0]
    lora_models = models[1:]
    assert served_model.id == MODEL_NAME
    assert served_model.root == MODEL_NAME
    assert served_model.parent is None
    assert all(lora_model.root == qwen3_lora_files for lora_model in lora_models)
    assert all(lora_model.parent == MODEL_NAME for lora_model in lora_models)
    assert lora_models[0].id == "qwen3-lora"


@pytest.mark.asyncio
async def test_dynamic_lora_lineage(client: openai.AsyncOpenAI, qwen3_lora_files):
    response = await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={"lora_name": "qwen3-lora-3", "lora_path": qwen3_lora_files},
    )
    # Ensure adapter loads before querying /models
    assert "success" in response

    models = await client.models.list()
    models = models.data
    dynamic_lora_model = models[-1]
    assert dynamic_lora_model.root == qwen3_lora_files
    assert dynamic_lora_model.parent == MODEL_NAME
    assert dynamic_lora_model.id == "qwen3-lora-3"


@pytest.mark.asyncio
async def test_load_lora_adapter_with_same_name_replaces_inplace(
    client: openai.AsyncOpenAI, qwen3_meowing_lora_files, qwen3_woofing_lora_files
):
    """Test that loading a LoRA adapter with the same name replaces it inplace."""
    adapter_name = "replaceable-adapter"
    messages = [
        {"content": "Follow the instructions to make animal noises", "role": "system"},
        {"content": "Make your favorite animal noise.", "role": "user"},
    ]

    # Load LoRA that makes model meow
    response = await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={"lora_name": adapter_name, "lora_path": qwen3_meowing_lora_files},
    )
    assert "success" in response.lower()

    completion = await client.chat.completions.create(
        model=adapter_name,
        messages=messages,
        max_tokens=10,
    )
    assert "Meow Meow Meow" in completion.choices[0].message.content

    # Load LoRA that makes model woof
    response = await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={
            "lora_name": adapter_name,
            "lora_path": qwen3_woofing_lora_files,
            "load_inplace": True,
        },
    )
    assert "success" in response.lower()

    completion = await client.chat.completions.create(
        model=adapter_name,
        messages=messages,
        max_tokens=10,
    )
    assert "Woof Woof Woof" in completion.choices[0].message.content


@pytest.mark.asyncio
async def test_load_lora_adapter_cache_key_isolates_weight_versions(
    client: openai.AsyncOpenAI,
    qwen3_meowing_lora_files,
    qwen3_woofing_lora_files,
    tmp_path,
):
    """Same-path weight updates must not reuse the previous version's KV."""
    adapter_name = "versioned-adapter"
    adapter_path = tmp_path / "adapter"
    messages = [
        {"content": "Follow the instructions to make animal noises", "role": "system"},
        {"content": "Make your favorite animal noise. " * 32, "role": "user"},
    ]

    for version, (source, expected) in enumerate(
        [
            (qwen3_meowing_lora_files, "Meow Meow Meow"),
            (qwen3_woofing_lora_files, "Woof Woof Woof"),
        ]
    ):
        shutil.copytree(source, adapter_path, dirs_exist_ok=True)
        await _load_lora_version(client, adapter_name, adapter_path, f"step-{version}")
        for repeat in range(2):
            completion = await client.chat.completions.create(
                model=adapter_name,
                messages=messages,
                max_tokens=10,
                temperature=0,
            )
            assert completion.usage is not None
            details = completion.usage.prompt_tokens_details
            assert details is not None
            if repeat == 0:
                assert details.cached_tokens == 0
            else:
                assert details.cached_tokens > 0
            assert expected in completion.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_with_lora_modules_json",
    [
        pytest.param(
            ("--max-loras", "2", "--max-num-seqs", "2"),
            id="two-running-one-queued",
        )
    ],
    indirect=True,
)
async def test_load_lora_adapter_cache_key_updates_existing_requests(
    client: openai.AsyncOpenAI,
    server_with_lora_modules_json: RemoteOpenAIServer,
    qwen3_meowing_lora_files,
    qwen3_woofing_lora_files,
    tmp_path,
):
    """Recompute decoding requests, rekey queued ones, and leave other LoRAs alone."""
    server = server_with_lora_modules_json
    adapter_name = "updating-adapter"
    other_name = "unchanged-adapter"
    adapter_path = tmp_path / "adapter"
    shutil.copytree(qwen3_meowing_lora_files, adapter_path)
    messages = [
        {"content": "Follow the instructions to make animal noises", "role": "system"},
        {"content": "Make your favorite animal noise. " * 32, "role": "user"},
    ]
    queued_messages = [
        messages[0],
        {
            "content": "Make your favorite animal noise. Queue version check. " * 32,
            "role": "user",
        },
    ]
    for name in (adapter_name, other_name):
        await _load_lora_version(client, name, adapter_path, "step-1")

    async def generate(model, request_messages, max_tokens=1024):
        return await client.chat.completions.create(
            model=model,
            messages=request_messages,
            max_tokens=max_tokens,
            temperature=0,
            extra_body={"ignore_eos": True, "min_tokens": max_tokens},
        )

    async def wait_for_counts(running, waiting, min_generated=0):
        async with asyncio.timeout(30):
            while True:
                metrics = {
                    sample.name: sample.value
                    for family in text_string_to_metric_families(
                        await client.get(server.url_for("metrics"), cast_to=str)
                    )
                    for sample in family.samples
                }
                if (
                    metrics["vllm:num_requests_running"] == running
                    and metrics["vllm:num_requests_waiting"] == waiting
                    and metrics["vllm:generation_tokens_total"] >= min_generated
                ):
                    return metrics
                await asyncio.sleep(0.01)

    warmed = await generate(adapter_name, queued_messages, 10)
    assert "Meow Meow Meow" in warmed.choices[0].message.content
    tasks = [
        asyncio.create_task(generate(name, messages))
        for name in (adapter_name, other_name)
    ]
    try:
        running = await wait_for_counts(2, 0)
        tasks.append(asyncio.create_task(generate(adapter_name, queued_messages, 10)))
        # Observe decode progress, not just admission to running.
        before = await wait_for_counts(
            2, 1, running["vllm:generation_tokens_total"] + 16
        )
        await client.post(
            server.url_for("pause?mode=keep&clear_cache=false"), cast_to=dict
        )
        shutil.copytree(qwen3_woofing_lora_files, adapter_path, dirs_exist_ok=True)
        await _load_lora_version(client, adapter_name, adapter_path, "step-2")
        await client.post(server.url_for("resume"), cast_to=dict)
        updated, other, queued = await asyncio.wait_for(
            asyncio.gather(*tasks), timeout=120
        )
        after = await wait_for_counts(0, 0)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.post(server.url_for("resume"), cast_to=dict)

    assert (
        after["vllm:num_preemptions_total"] - before["vllm:num_preemptions_total"] == 1
    )
    assert updated.usage is not None and updated.usage.completion_tokens == 1024
    assert "Meow" in other.choices[0].message.content
    assert "Woof" not in other.choices[0].message.content
    assert "Woof Woof Woof" in queued.choices[0].message.content
    assert queued.usage is not None and queued.usage.prompt_tokens_details is not None
    assert queued.usage.prompt_tokens_details.cached_tokens == 0


@pytest.mark.asyncio
async def test_load_lora_adapter_with_load_inplace_false_errors(
    client: openai.AsyncOpenAI, qwen3_meowing_lora_files
):
    """Test that load_inplace=False returns an error when adapter already exists."""
    adapter_name = "test-load-inplace-false"

    # Load LoRA adapter first time (should succeed)
    response = await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={"lora_name": adapter_name, "lora_path": qwen3_meowing_lora_files},
    )
    assert "success" in response.lower()

    # Try to load the same adapter again with load_inplace=False (should fail)
    with pytest.raises(openai.BadRequestError) as exc_info:
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={
                "lora_name": adapter_name,
                "lora_path": qwen3_meowing_lora_files,
                "lora_cache_key": "new-version",
            },
        )

    # Verify the error message
    assert "already been loaded" in str(exc_info.value)


@pytest.mark.asyncio
async def test_dynamic_lora_not_found(client: openai.AsyncOpenAI):
    with pytest.raises(openai.NotFoundError):
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={"lora_name": "notfound", "lora_path": "/not/an/adapter"},
        )


@pytest.mark.asyncio
async def test_dynamic_lora_invalid_files(client: openai.AsyncOpenAI, tmp_path):
    invalid_files = tmp_path / "invalid_files"
    invalid_files.mkdir()
    (invalid_files / "adapter_config.json").write_text("this is not json")

    with pytest.raises(openai.InternalServerError):
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={"lora_name": "invalid-json", "lora_path": str(invalid_files)},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("test_name,config_change,expected_error", BADREQUEST_CASES)
async def test_dynamic_lora_badrequests(
    client: openai.AsyncOpenAI,
    tmp_path,
    qwen3_lora_files,
    test_name: str,
    config_change: dict,
    expected_error: str,
):
    # Create test directory
    test_dir = tmp_path / test_name

    # Copy adapter files
    shutil.copytree(qwen3_lora_files, test_dir)

    # Load and modify configuration
    config_path = test_dir / "adapter_config.json"
    with open(config_path) as f:
        adapter_config = json.load(f)
    # Apply configuration changes
    adapter_config.update(config_change)

    # Save modified configuration
    with open(config_path, "w") as f:
        json.dump(adapter_config, f)

    # Test loading the adapter
    with pytest.raises(openai.InternalServerError, match=expected_error):
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={"lora_name": test_name, "lora_path": str(test_dir)},
        )


@pytest.mark.asyncio
async def test_multiple_lora_adapters(
    client: openai.AsyncOpenAI, tmp_path, qwen3_lora_files
):
    """Validate that many loras can be dynamically registered and inferenced
    with concurrently"""

    # This test file configures the server with --max-cpu-loras=2 and this test
    # will concurrently load 10 adapters, so it should flex the LRU cache
    async def load_and_run_adapter(adapter_name: str):
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={"lora_name": adapter_name, "lora_path": str(qwen3_lora_files)},
        )
        for _ in range(3):
            await client.completions.create(
                model=adapter_name,
                prompt=["Hello there", "Foo bar bazz buzz"],
                max_tokens=5,
            )

    lora_tasks = []
    for i in range(10):
        lora_tasks.append(asyncio.create_task(load_and_run_adapter(f"adapter_{i}")))

    await asyncio.gather(*lora_tasks)


@pytest.mark.asyncio
async def test_loading_invalid_adapters_does_not_break_others(
    client: openai.AsyncOpenAI, tmp_path, qwen3_lora_files
):
    invalid_files = tmp_path / "invalid_files"
    invalid_files.mkdir()
    (invalid_files / "adapter_config.json").write_text("this is not json")

    stop_good_requests_event = asyncio.Event()

    async def run_good_requests(client):
        # Run chat completions requests until event set

        results = []

        while not stop_good_requests_event.is_set():
            try:
                batch = await client.completions.create(
                    model="qwen3-lora",
                    prompt=["Hello there", "Foo bar bazz buzz"],
                    max_tokens=5,
                )
                results.append(batch)
            except Exception as e:
                results.append(e)

        return results

    # Create task to run good requests
    good_task = asyncio.create_task(run_good_requests(client))

    # Run a bunch of bad adapter loads
    for _ in range(25):
        with suppress(openai.NotFoundError):
            await client.post(
                "load_lora_adapter",
                cast_to=str,
                body={"lora_name": "notfound", "lora_path": "/not/an/adapter"},
            )
    for _ in range(25):
        with suppress(openai.InternalServerError):
            await client.post(
                "load_lora_adapter",
                cast_to=str,
                body={"lora_name": "invalid", "lora_path": str(invalid_files)},
            )

    # Ensure all the running requests with lora adapters succeeded
    stop_good_requests_event.set()
    results = await good_task
    for r in results:
        assert not isinstance(r, Exception), f"Got exception {r}"

    # Ensure we can load another adapter and run it
    await client.post(
        "load_lora_adapter",
        cast_to=str,
        body={"lora_name": "valid", "lora_path": qwen3_lora_files},
    )
    await client.completions.create(
        model="valid",
        prompt=["Hello there", "Foo bar bazz buzz"],
        max_tokens=5,
    )


@pytest.mark.asyncio
async def test_beam_search_with_lora_adapters(
    client: openai.AsyncOpenAI,
    tmp_path,
    qwen3_lora_files,
):
    """Validate that async beam search can be used with lora."""

    async def load_and_run_adapter(adapter_name: str):
        await client.post(
            "load_lora_adapter",
            cast_to=str,
            body={"lora_name": adapter_name, "lora_path": str(qwen3_lora_files)},
        )
        for _ in range(3):
            await client.completions.create(
                model=adapter_name,
                prompt=["Hello there", "Foo bar bazz buzz"],
                max_tokens=5,
                extra_body=dict(use_beam_search=True),
            )

    lora_tasks = []
    for i in range(3):
        lora_tasks.append(
            asyncio.create_task(load_and_run_adapter(f"beam_adapter_{i}"))
        )

    await asyncio.gather(*lora_tasks)
