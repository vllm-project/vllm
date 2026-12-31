# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import math
import os

import pytest
import torch

import vllm.device_allocator.cumem as cumem
import vllm.envs as envs
from vllm import LLM, AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.config import WeightTransferConfig
from vllm.device_allocator import get_mem_allocator_instance
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.weight_checksum import (
    compute_tensor_digests,
    zero_weights,
)
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.engine import CheckpointState
from vllm.v1.engine.core_client import SyncMPClient

from ....utils import (
    create_new_process_for_each_test,
    multi_gpu_marks,
    multi_gpu_test,
    requires_fp8,
)


@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
@pytest.mark.parametrize(
    "model",
    [
        # sleep mode with safetensors
        "vllm/tiny-random-LlamaForCausalLM",
        # sleep mode with pytorch checkpoint
        "facebook/opt-125m",
    ],
)
def test_end_to_end(model: str):
    free, total = torch.accelerator.get_memory_info()
    used_bytes_baseline = total - free  # in case other process is running
    llm = LLM(model, enable_sleep_mode=True)
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    output = llm.generate(prompt, sampling_params)

    # the benefit of `llm.sleep(level=2)` is mainly CPU memory usage,
    # which is difficult to measure in the test. therefore, we only
    # test sleep level 1 here.
    llm.sleep(level=1)

    free_gpu_bytes_after_sleep, total = torch.accelerator.get_memory_info()
    used_bytes = total - free_gpu_bytes_after_sleep - used_bytes_baseline
    # now the memory usage is mostly cudagraph memory pool,
    # and it should be less than the model weights (1B model, 2GiB weights)

    # NOTE: In V1, the memory buffer for logits (max_num_reqs x vocab_size)
    # is captured but cannot be releasesd from PyTorch due to a known bug,
    # therefore high memory usage after `llm.sleep` is called is expected.
    # FIXME(youkaichao & ywang96): Fix memory buffer issue with sleep mode
    # in V1.
    assert used_bytes < 7 * GiB_bytes

    llm.wake_up()
    output2 = llm.generate(prompt, sampling_params)
    # cmp output
    assert output[0].outputs[0].text == output2[0].outputs[0].text

    llm.sleep(level=1)
    llm.wake_up(tags=["weights"])

    free_gpu_bytes_wake_up_w, total = torch.accelerator.get_memory_info()
    used_bytes = total - free_gpu_bytes_wake_up_w - used_bytes_baseline

    # should just reallocate memory for weights (1B model, ~2GiB weights)
    assert used_bytes < 10 * GiB_bytes

    # A resume between partial wakes (e.g. from send_weights) waits for wake_up.
    engine_core = llm.llm_engine.engine_core
    assert isinstance(engine_core, SyncMPClient)
    engine_core.call_utility("resume_scheduler")
    assert engine_core.call_utility("is_scheduler_paused")

    # now allocate kv cache memory
    llm.wake_up(tags=["kv_cache"])
    output3 = llm.generate(prompt, sampling_params)

    # cmp output
    assert output[0].outputs[0].text == output3[0].outputs[0].text


def _model_state(worker) -> dict[str, list]:
    state = vars(worker.model_runner.model_state)
    return {k: v.tolist() for k, v in state.items() if isinstance(v, torch.Tensor)}


@create_new_process_for_each_test()
@pytest.mark.parametrize(
    "model",
    [
        "vllm/tiny-random-LlamaForCausalLM",
        # Its MRV2 model state holds device tensors.
        "vllm/mamba2-codestral-v0.1-tiny-random",
    ],
)
def test_deep_sleep(model, monkeypatch, gpu_memory_cleared):
    # Needed for collective_rpc to run a function on the worker.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    free, total = torch.accelerator.get_memory_info()
    used_bytes_baseline = total - free  # in case other process is running
    llm = LLM(model, enable_sleep_mode=True, max_model_len=256)
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    output = llm.generate(prompt, sampling_params)
    state = llm.collective_rpc(_model_state)

    # Put the engine to deep sleep
    llm.sleep(level=2)

    free_gpu_bytes_after_sleep, total = torch.accelerator.get_memory_info()
    used_bytes = total - free_gpu_bytes_after_sleep - used_bytes_baseline
    assert used_bytes < 3 * GiB_bytes

    llm.wake_up(tags=["weights"])
    llm.collective_rpc("reload_weights")
    free_gpu_bytes_wake_up_w, total = torch.accelerator.get_memory_info()
    used_bytes = total - free_gpu_bytes_wake_up_w - used_bytes_baseline
    assert used_bytes < 4 * GiB_bytes

    # now allocate kv cache and cuda graph memory
    llm.wake_up(tags=["kv_cache"])
    # Sleep must not change any model state, not even values read only later.
    assert llm.collective_rpc(_model_state) == state
    output2 = llm.generate(prompt, sampling_params)

    # cmp output
    assert output[0].outputs[0].text == output2[0].outputs[0].text


def _embed_tokens(worker) -> torch.Tensor:
    weights = dict(worker.model_runner.get_model().named_parameters())
    return weights["model.embed_tokens.weight"].detach().cpu().clone()


def _allocator_tag_for_tensor(tensor: torch.Tensor) -> str | None:
    allocator = get_mem_allocator_instance()
    ptr = tensor.untyped_storage().data_ptr()
    for base, data in allocator.pointer_to_data.items():
        if base <= ptr < base + data.handle[1]:
            return data.tag
    return None


def _runtime_and_weight_state(
    worker,
) -> tuple[dict[str, str | None], dict[str, tuple[int, list]], str | None]:
    tb = worker.model_runner.sampler.thinking_budget_state
    assert tb.enabled
    tensors = {
        name: value
        for name, value in vars(tb).items()
        if isinstance(value, torch.Tensor)
    }
    assert tensors
    tags = {name: _allocator_tag_for_tensor(t) for name, t in tensors.items()}
    snapshot = {
        name: (t.untyped_storage().data_ptr(), t.detach().cpu().tolist())
        for name, t in tensors.items()
    }
    embed = dict(worker.model_runner.get_model().named_parameters())[
        "model.embed_tokens.weight"
    ]
    return tags, snapshot, _allocator_tag_for_tensor(embed)


@create_new_process_for_each_test()
def test_deep_sleep_isolates_runtime_state(monkeypatch, gpu_memory_cleared):
    """Post-load runtime tensors live in the 'runtime' pool, not 'weights',
    so level-2 sleep and weight discard never clear them."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        "vllm/tiny-random-LlamaForCausalLM",
        enable_sleep_mode=True,
        enforce_eager=True,
        max_model_len=128,
        reasoning_config={
            "reasoning_start_str": "<think>",
            "reasoning_end_str": "</think>",
        },
    )
    prompt = "How are you?"
    sampling_params = SamplingParams(
        temperature=0, max_tokens=8, thinking_token_budget=4
    )
    output_before = llm.generate(prompt, sampling_params)

    tags, before_snapshot, weight_tag = llm.collective_rpc(_runtime_and_weight_state)[0]
    assert weight_tag == "weights"
    assert all(tag == "runtime" for tag in tags.values()), tags

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    llm.collective_rpc("reload_weights")
    llm.wake_up(tags=["kv_cache"])

    _, after_sleep_snapshot, _ = llm.collective_rpc(_runtime_and_weight_state)[0]
    assert after_sleep_snapshot == before_snapshot
    output_after = llm.generate(prompt, sampling_params)
    assert output_after[0].outputs[0].text == output_before[0].outputs[0].text


@create_new_process_for_each_test()
def test_deep_sleep_keeps_preserved_parameters(monkeypatch, gpu_memory_cleared):
    """A preserved parameter comes back on wake, with no reload."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        "vllm/tiny-random-LlamaForCausalLM",
        enable_sleep_mode=True,
        enforce_eager=True,
        sleep_preserve_parameter_names=["model.embed_tokens.weight"],
    )
    before = llm.collective_rpc(_embed_tokens)[0]
    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    assert torch.equal(llm.collective_rpc(_embed_tokens)[0], before)


@create_new_process_for_each_test()
def test_deep_sleep_lora(gpu_memory_cleared):
    """Level-2 sleep/wake/reload with enable_lora=True.

    LoRA wrapping moves parameters under base_layer and adds LoRA
    stacked tensors that are plain attributes, not restored by the
    reload machinery — reload must forward checkpoint weights through
    the wrappers and reset the LoRA state afterwards.
    """
    model = "vllm/tiny-random-LlamaForCausalLM"
    llm = LLM(
        model,
        enable_sleep_mode=True,
        enable_lora=True,
        max_lora_rank=8,
        enforce_eager=True,
    )
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    output = llm.generate(prompt, sampling_params)

    # Level-2 sleep discards parameters and the KV cache
    llm.sleep(level=2)

    # Reload weights from checkpoint
    llm.wake_up(tags=["weights"])
    llm.collective_rpc("reload_weights")
    llm.wake_up(tags=["kv_cache"])
    output2 = llm.generate(prompt, sampling_params)
    assert output[0].outputs[0].text == output2[0].outputs[0].text

    # Multiple cycles should not accumulate corruption
    for _ in range(3):
        llm.sleep(level=2)
        llm.wake_up(tags=["weights"])
        llm.collective_rpc("reload_weights")
        llm.wake_up(tags=["kv_cache"])
    output3 = llm.generate(prompt, sampling_params)
    assert output[0].outputs[0].text == output3[0].outputs[0].text


def _lora_logits_mapping_correct(model) -> bool:
    from vllm.lora.layers.logits_processor import LogitsProcessorWithLoRA

    processors = [m for m in model.modules() if isinstance(m, LogitsProcessorWithLoRA)]
    return bool(processors) and all(
        m.sharded_to_full_mapping_gpu is not None
        and torch.equal(
            m.sharded_to_full_mapping_gpu,
            m.sharded_to_full_mapping_gpu.new_tensor(m.sharded_to_full_mapping),
        )
        for m in processors
    )


@multi_gpu_test(num_gpus=2)
def test_deep_sleep_lora_tp2(monkeypatch):
    """Level-2 sleep/wake/reload with enable_lora=True and TP=2.

    With TP > 1 the LoRA logits processor carries
    `sharded_to_full_mapping_gpu`, a permanent index mapping used to
    reorder gathered logits. Level-2 sleep must preserve it, like the rest
    of the LoRA state.
    """
    # Needed for apply_model to reach the multiproc TP workers below.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    model = "vllm/tiny-random-LlamaForCausalLM"
    llm = LLM(
        model,
        enable_sleep_mode=True,
        enable_lora=True,
        enable_lora_embedding_modules=True,
        max_lora_rank=8,
        tensor_parallel_size=2,
        enforce_eager=True,
    )

    # Guard against this test silently not exercising the TP>1 reindex
    # path (e.g. if lm_head wrapping conditions change).
    assert all(llm.apply_model(_lora_logits_mapping_correct))

    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    output = llm.generate(prompt, sampling_params)

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    # Check before reload_weights, which also resets the mapping.
    assert all(llm.apply_model(_lora_logits_mapping_correct))
    llm.collective_rpc("reload_weights")
    llm.wake_up(tags=["kv_cache"])
    output2 = llm.generate(prompt, sampling_params)
    assert output[0].outputs[0].text == output2[0].outputs[0].text


def _cudagraph_bytes(worker) -> int:
    data = cumem.CuMemAllocator.get_instance().pointer_to_data.values()
    return sum(d.handle[1] for d in data if d.tag == "cudagraph")


def _custom_ar_active(worker) -> bool:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.parallel_state import get_tp_group

    comm = get_tp_group().device_communicator
    assert isinstance(comm, CudaCommunicator)
    return any(
        c is not None and not c.disabled for c in (comm.ca_comm, comm.aiter_ar_comm)
    )


def _capture_registers_buffers(worker) -> bool:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.parallel_state import get_tp_group

    comm = get_tp_group().device_communicator
    assert isinstance(comm, CudaCommunicator)
    ca, aiter = comm.ca_comm, comm.aiter_ar_comm
    return (ca is not None and ca._capture_registered) or (
        aiter is not None and aiter.aiter_ca.enable_register_for_capturing
    )


@pytest.mark.parametrize(
    ("mode", "breakable", "tp", "offload"),
    [
        ("FULL", False, 1, True),
        ("PIECEWISE", False, 1, True),
        ("PIECEWISE", True, 1, True),
        pytest.param(
            "FULL_AND_PIECEWISE", False, 2, True, marks=multi_gpu_marks(num_gpus=2)
        ),
        ("FULL_AND_PIECEWISE", False, 1, False),
    ],
    ids=["full", "piecewise", "breakable", "custom-ar-tp2", "off-by-default"],
)
@create_new_process_for_each_test()
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="cuMem CUDA graph pool"
)
def test_sleep_cudagraph_pool(monkeypatch, mode, breakable, tp, offload):
    """Each capture site uses the pool, exact across sleeps; TP=2 needs
    unregistered custom AR; off changes nothing."""
    for name, value in [
        ("VLLM_USE_BREAKABLE_CUDAGRAPH", "1" if breakable else "0"),
        ("VLLM_ALLOW_INSECURE_SERIALIZATION", "1"),
        ("VLLM_ALLREDUCE_USE_FLASHINFER", "0"),
        ("VLLM_ALLREDUCE_USE_SYMM_MEM", "0"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    llm = LLM(
        "vllm/tiny-random-LlamaForCausalLM",
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=offload,
        tensor_parallel_size=tp,
        compilation_config={
            "cudagraph_mode": mode,
            "pass_config": {"fuse_allreduce_rms": False},
        },
    )
    graph_bytes = llm.collective_rpc(_cudagraph_bytes)
    assert os.environ.get("NCCL_GRAPH_REGISTER") == ("0" if offload else None)
    assert all(graph_bytes) if offload else not any(graph_bytes)
    if not offload:
        return
    if tp > 1:
        if not all(llm.collective_rpc(_custom_ar_active)):
            pytest.skip("Custom allreduce is unavailable on these GPUs")
        assert not any(llm.collective_rpc(_capture_registers_buffers))
    prompt, params = "How are you?", SamplingParams(temperature=0, max_tokens=10)
    expected = llm.generate(prompt, params)[0].outputs[0].text
    for level in (1, 2):
        llm.sleep(level=level)
        llm.wake_up(tags=["weights"])
        if level == 2:
            llm.collective_rpc("reload_weights")
        llm.wake_up(tags=["kv_cache"])
        assert llm.generate(prompt, params)[0].outputs[0].text == expected


@multi_gpu_test(num_gpus=2)
@create_new_process_for_each_test()
@pytest.mark.skipif(not current_platform.is_rocm(), reason="AITER fused allreduce")
def test_sleep_cudagraph_pool_aiter_fused_ar_group_quant(monkeypatch):
    """The fused AITER AR + RMSNorm + per-group FP8 quant captures into the
    cuMem pool without IPC-registering its input, across sleeps."""
    for name, value in [
        ("VLLM_ROCM_USE_AITER", "1"),
        ("VLLM_ALLOW_INSECURE_SERIALIZATION", "1"),
    ]:
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    llm = LLM(
        "Qwen/Qwen3-0.6B-FP8",
        enable_sleep_mode=True,
        sleep_mode_offload_cudagraph=True,
        tensor_parallel_size=2,
        max_model_len=1024,
        compilation_config={"pass_config": {"fuse_allreduce_rms": True}},
    )
    if not all(llm.collective_rpc(_custom_ar_active)):
        pytest.skip("AITER custom allreduce is unavailable on these GPUs")
    assert not any(llm.collective_rpc(_capture_registers_buffers))
    assert all(llm.collective_rpc(_cudagraph_bytes))
    prompt, params = "How are you?", SamplingParams(temperature=0, max_tokens=10)
    assert llm.generate(prompt, params)[0].outputs[0].text
    for level in (1, 2):
        llm.sleep(level=level)
        llm.wake_up(tags=["weights"])
        if level == 2:
            llm.collective_rpc("reload_weights")
        llm.wake_up(tags=["kv_cache"])
        assert llm.generate(prompt, params)[0].outputs[0].text


@create_new_process_for_each_test()
def test_deep_sleep_async(gpu_memory_cleared):
    async def test():
        model = "vllm/tiny-random-LlamaForCausalLM"
        free, total = torch.accelerator.get_memory_info()
        used_bytes_baseline = total - free  # in case other process is running
        engine_args = AsyncEngineArgs(
            model=model,
            enable_sleep_mode=True,
        )

        llm = AsyncLLMEngine.from_engine_args(engine_args)
        prompt = "How are you?"
        sampling_params = SamplingParams(temperature=0, max_tokens=10)
        outputs = llm.generate(prompt, sampling_params, request_id="test_request_id1")
        async for output in outputs:  # noqa: B007
            pass

        # Put the engine to deep sleep
        await llm.sleep(level=2)

        await llm.wake_up(tags=["weights"])
        await llm.collective_rpc("reload_weights")
        free_gpu_bytes_wake_up_w, total = torch.accelerator.get_memory_info()
        used_bytes = total - free_gpu_bytes_wake_up_w - used_bytes_baseline
        assert used_bytes < 4 * GiB_bytes

        # now allocate kv cache and cuda graph memory
        await llm.wake_up(tags=["kv_cache"])
        outputs2 = llm.generate(prompt, sampling_params, request_id="test_request_id2")
        async for output2 in outputs2:  # noqa: B007
            pass

        # cmp output
        assert output.outputs[0].text == output2.outputs[0].text

    asyncio.run(test())


def _weights_released(worker) -> bool:
    """Whether the worker released its weights as level 2 sleep does."""
    allocator = get_mem_allocator_instance()
    data = allocator.pointer_to_data.values()
    weights = [d for d in data if d.tag == "weights"]
    # Level 1 keeps a host copy of every allocation. Level 2 keeps one only
    # for an allocation that also holds other tensors.
    return all(d.is_asleep for d in weights) and any(
        d.cpu_backup_tensor is None for d in weights
    )


def _models(worker) -> list[torch.nn.Module]:
    """The target model and the draft model, if there is one."""
    draft = worker.get_draft_model()
    return [worker.model_runner.get_model()] + ([draft] if draft is not None else [])


def _zero_weights(worker) -> None:
    for model in _models(worker):
        zero_weights(model)


def _weight_digests(worker) -> list[dict[str, str]]:
    return [compute_tensor_digests(model) for model in _models(worker)]


@pytest.mark.parametrize(
    ("model", "speculative_config"),
    [
        # The weights of a tiny model share their allocations with other
        # tensors, so level 2 sleep would keep a host copy of all of them.
        ("Qwen/Qwen3-0.6B", None),
        # The reload also restores a draft stored in the target's checkpoint.
        ("Qwen/Qwen3.5-0.8B", {"method": "mtp", "num_speculative_tokens": 1}),
    ],
    ids=["target", "mtp"],
)
@create_new_process_for_each_test()
def test_checkpoint_release_weights(
    monkeypatch, gpu_memory_cleared, model: str, speculative_config: dict | None
):
    """With `checkpoint_release_weights`, preparing for a process checkpoint
    releases the weights without a host copy, and restoring brings the same
    weights back through the model loader. A second cycle does the same."""
    # Needed for collective_rpc to run a function on the worker.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    async def test():
        engine_args = AsyncEngineArgs(
            model=model,
            speculative_config=speculative_config,
            enable_sleep_mode=True,
            checkpoint_release_weights=True,
        )
        llm = AsyncLLMEngine.from_engine_args(engine_args)
        prompt = "How are you?"
        sampling_params = SamplingParams(temperature=0, max_tokens=10)

        async def generate(request_id: str) -> str:
            outputs = llm.generate(prompt, sampling_params, request_id=request_id)
            async for output in outputs:  # noqa: B007
                pass
            return output.outputs[0].text

        expected = await generate("before")
        digests = await llm.collective_rpc(_weight_digests)
        assert len(digests[0]) == (1 if speculative_config is None else 2)
        for cycle in range(2):
            # Only a reload brings the weights back from here.
            await llm.collective_rpc(_zero_weights)
            assert await llm.checkpoint_prepare() is None
            async with asyncio.timeout(60):
                while True:
                    state, error = await llm.checkpoint_state()
                    assert state != CheckpointState.FAILED, error
                    if state == CheckpointState.PREPARED:
                        break
                    await asyncio.sleep(0.1)
            assert all(await llm.collective_rpc(_weights_released))

            await llm.checkpoint_restore()
            assert await llm.collective_rpc(_weight_digests) == digests
            assert await generate(f"after-{cycle}") == expected

    asyncio.run(test())


@pytest.mark.parametrize(
    ("unsupported", "message"),
    [
        (
            {
                "distributed_executor_backend": (
                    "vllm.v1.executor.cuda_checkpoint_executor.CUDACheckpointExecutor"
                )
            },
            "requires a local executor",
        ),
        ({"data_parallel_size": 2}, "does not support data parallel"),
        ({"enable_nccl_comm_suspend": True}, "enable_nccl_comm_suspend"),
        (
            {"weight_transfer_config": WeightTransferConfig(backend="nccl")},
            "does not support weight transfer",
        ),
        ({"load_format": "sharded_state"}, "cannot reload weights"),
        (
            {
                "model": "Qwen/Qwen3-30B-A3B",
                "distributed_executor_backend": "mp",
                "tensor_parallel_size": 2,
                "enable_expert_parallel": True,
                "enable_eplb": True,
            },
            "does not support enable_eplb",
        ),
        (
            {
                "model": "Qwen/Qwen3-1.7B",
                "speculative_config": {
                    "method": "draft_model",
                    "model": "Qwen/Qwen3-0.6B",
                    "num_speculative_tokens": 3,
                },
            },
            "requires 'draft.\\*' in sleep_preserve_parameter_names",
        ),
    ],
    ids=[
        "executor",
        "data-parallel",
        "nccl-comm-suspend",
        "weight-transfer",
        "load-format",
        "eplb",
        "draft-model",
    ],
)
def test_checkpoint_release_weights_rejects_unsupported_config(
    unsupported: dict, message: str
):
    """`checkpoint_release_weights` is rejected at startup where it is not
    validated, and with weights that the reload would not bring back."""
    engine_args = AsyncEngineArgs(
        enable_sleep_mode=True,
        checkpoint_release_weights=True,
        **{"model": "vllm/tiny-random-LlamaForCausalLM", **unsupported},
    )
    with pytest.raises(ValueError, match=message):
        engine_args.create_engine_config()


def _load_weights(worker) -> None:
    # Not reload_weights(): its layerwise finalize re-derives the KV scales.
    model = worker.model_runner.get_model()
    loader = get_model_loader(worker.load_config)
    model.load_weights(loader.get_all_weights(worker.model_config, model))


def _attn_kv_scales(model) -> dict[str, list[float]]:
    return {
        f"{name}.{attr}": getattr(module, attr).flatten().tolist()
        for name, module in model.named_modules()
        for attr in ("_q_scale", "_k_scale", "_v_scale")
        if isinstance(getattr(module, attr, None), torch.Tensor)
    }


@requires_fp8
@create_new_process_for_each_test()
def test_deep_sleep_compressed_tensors_kv_scales(
    monkeypatch: pytest.MonkeyPatch, gpu_memory_cleared
):
    """KV scales must survive level-2 sleep plus a weights reload (else NaN)."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = LLM(
        "nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-tensor",
        enable_sleep_mode=True,
        kv_cache_dtype="fp8",
        enforce_eager=True,
        gpu_memory_utilization=0.6,
    )
    sampling_params = SamplingParams(temperature=0, max_tokens=10, logprobs=0)
    scales = llm.apply_model(_attn_kv_scales)[0]
    assert any(v != 1.0 for values in scales.values() for v in values)
    expected = llm.generate("How are you?", sampling_params)[0].outputs[0]

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    llm.collective_rpc(_load_weights)
    llm.wake_up(tags=["kv_cache"])

    assert llm.apply_model(_attn_kv_scales)[0] == scales
    actual = llm.generate("How are you?", sampling_params)[0].outputs[0]
    assert actual.token_ids == expected.token_ids
    logprobs = []
    for output in (expected, actual):
        assert output.logprobs is not None
        selected = []
        for entries, token in zip(output.logprobs, output.token_ids):
            assert entries is not None
            selected.append(entries[token].logprob)
        logprobs.append(selected)
    assert all(math.isfinite(x) for x in logprobs[1])
    assert logprobs[0] == logprobs[1]


@requires_fp8
def test_deep_sleep_fp8_kvcache(gpu_memory_cleared):
    # Regression test for https://github.com/vllm-project/vllm/pull/28783:
    # fp8 KV cache output must be restored correctly after level-2 sleep.
    model = "Qwen/Qwen2-0.5B"
    used_bytes_baseline = current_platform.get_current_memory_usage()

    llm = LLM(model, enable_sleep_mode=True, kv_cache_dtype="fp8")
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    output = llm.generate(prompt, sampling_params)

    # Put the engine to deep sleep
    llm.sleep(level=2)

    used_bytes = current_platform.get_current_memory_usage() - used_bytes_baseline

    # Rocm uses more memory for CudaGraphs, so we add 2 GiB more for the threshold
    rocm_extra_mem_bytes = 2 * GiB_bytes if current_platform.is_rocm() else 0
    mem_threshold_after_sleep = 3 * GiB_bytes + rocm_extra_mem_bytes
    assert used_bytes < mem_threshold_after_sleep

    llm.wake_up(tags=["weights"])
    llm.collective_rpc("reload_weights")

    used_bytes = current_platform.get_current_memory_usage() - used_bytes_baseline
    mem_threshold_after_wake_up = 4 * GiB_bytes + rocm_extra_mem_bytes
    assert used_bytes < mem_threshold_after_wake_up

    # now allocate kv cache and cuda graph memory
    llm.wake_up(tags=["kv_cache"])
    output2 = llm.generate(prompt, sampling_params)

    # cmp output
    assert output[0].outputs[0].text == output2[0].outputs[0].text


@requires_fp8
def test_deep_sleep_fp8_kvcache_with_undefined_remap(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()

    llm = LLM(
        "Qwen/Qwen2-0.5B",
        enable_sleep_mode=True,
        kv_cache_dtype="fp8",
    )
    prompt = "How are you?"
    sampling_params = SamplingParams(temperature=0, max_tokens=10)
    expected = llm.generate(prompt, sampling_params)

    llm.sleep(level=2)
    llm.wake_up(tags=["weights"])
    llm.collective_rpc("reload_weights")

    original_create_and_map = cumem.CuMemAllocator._create_and_map

    def create_and_map_with_poison(handle) -> None:
        original_create_and_map(handle)
        _, size, ptr, _ = handle
        cumem.libcudart.cudaMemset(ptr, 0xA5, size)

    monkeypatch.setattr(
        cumem.CuMemAllocator,
        "_create_and_map",
        staticmethod(create_and_map_with_poison),
    )

    # New requests must overwrite undefined remapped KV bytes before reading them.
    llm.wake_up(tags=["kv_cache"])
    actual = llm.generate(prompt, sampling_params)

    assert expected[0].outputs[0].text == actual[0].outputs[0].text
