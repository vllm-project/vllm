# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from uuid import uuid4

from tests.distributed.conftest import MockSubscriber
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.config import KVEventsConfig
from vllm.distributed.kv_events import AllBlocksCleared, BlockStored, KVEventBatch

PROMPTS = [
    "A robot may not injure a human being ",
    "To be or not to be,",
    "What is the meaning of life?",
    "What does the fox say? " * 20,  # Test long prompt
]


def test_reset_prefix_cache_e2e(monkeypatch):
    # "spawn" is required for test to be deterministic
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    engine_args = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        gpu_memory_utilization=0.2,
        async_scheduling=True,
        max_num_batched_tokens=32,
        max_model_len=2048,
        compilation_config={"mode": 0},
        dtype="float16",
    )
    engine = LLMEngine.from_engine_args(engine_args)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=16,
    )

    # No preempt case:
    for i, prompt in enumerate(PROMPTS):
        engine.add_request("ground_truth_" + str(i), prompt, sampling_params)

    ground_truth_results = {}
    while engine.has_unfinished_requests():
        request_outputs = engine.step()
        for request_output in request_outputs:
            if request_output.finished:
                ground_truth_results[request_output.request_id] = request_output

    # Preempt case:
    for i, prompt in enumerate(PROMPTS):
        engine.add_request("preempted_" + str(i), prompt, sampling_params)

    step_id = 0
    preempted_results = {}
    while engine.has_unfinished_requests():
        if step_id == 10:
            engine.reset_prefix_cache(reset_running_requests=True)

        request_outputs = engine.step()

        for request_output in request_outputs:
            if request_output.finished:
                preempted_results[request_output.request_id] = request_output
        step_id += 1

    for i in range(len(PROMPTS)):
        ground_truth_outputs = ground_truth_results["ground_truth_" + str(i)].outputs
        preempted_outputs = preempted_results["preempted_" + str(i)].outputs
        assert isinstance(ground_truth_outputs, list)
        assert isinstance(preempted_outputs, list)
        assert ground_truth_outputs[0].text == preempted_outputs[0].text, (
            f"ground_truth_results['ground_truth_{i}'].outputs[0].text="
            f"{ground_truth_outputs[0].text} "
            f"preempted_results['preempted_{i}'].outputs[0].text="
            f"{preempted_outputs[0].text}"
        )


def test_idle_prefix_cache_reset_publishes_clear_event(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    endpoint = f"inproc://reset-prefix-cache-{uuid4()}"
    subscriber = MockSubscriber(endpoint, decode_type=KVEventBatch)

    def receive_event(event_type):
        deadline = time.monotonic() + 5
        while (remaining := deadline - time.monotonic()) > 0:
            message = subscriber.receive_one(timeout=max(1, int(remaining * 1000)))
            if message is not None and any(
                isinstance(event, event_type) for event in message[1].events
            ):
                return
        raise AssertionError(f"did not receive {event_type.__name__}")

    try:
        with vllm_runner(
            "Qwen/Qwen3-0.6B",
            enforce_eager=True,
            max_model_len=256,
            block_size=32,
            enable_chunked_prefill=True,
            kv_cache_memory_bytes=64 * 1024**2,
            enable_prefix_caching=True,
            kv_events_config=KVEventsConfig(
                enable_kv_cache_events=True, endpoint=endpoint
            ),
        ) as runner:
            llm = runner.llm
            llm.generate(PROMPTS[-1], SamplingParams(temperature=0, max_tokens=1))
            receive_event(BlockStored)

            assert llm.reset_prefix_cache()
            receive_event(AllBlocksCleared)
    finally:
        subscriber.close()
