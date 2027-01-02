# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reloading the same weights reruns post-load processing; the tensors it
derives for the MoE kernels must stay where the captured CUDA graphs read
them."""

import pytest
import torch

from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform

PROMPTS = [
    "The capital of France is",
    "List the first ten prime numbers:",
    "Explain why the sky is blue in two sentences.",
    "Q: A train travels 60 km in 45 minutes. What is its speed in km/h?\nA:",
]


def _gpu_tensor_ptrs(obj: object, path: str, ptrs: dict, seen: set) -> None:
    """Record the address of every GPU tensor reachable from `obj` through
    containers and attributes of vLLM objects, such as quant methods, MoE
    kernels and experts."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            ptrs[path] = obj.data_ptr()
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        items = {**vars(obj), **obj._parameters, **obj._buffers, **obj._modules}
    elif isinstance(obj, dict):
        items = dict(obj)
    elif isinstance(obj, (list, tuple)):
        items = dict(enumerate(obj))
    elif type(obj).__module__.startswith("vllm."):
        items = dict(getattr(obj, "__dict__", {}))
    else:
        return
    for name, value in items.items():
        _gpu_tensor_ptrs(value, f"{path}.{name}", ptrs, seen)


def _model_tensor_ptrs(worker) -> dict[str, int]:
    ptrs: dict[str, int] = {}
    _gpu_tensor_ptrs(worker.model_runner.model, "model", ptrs, set())
    return ptrs


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="TRT-LLM and CuteDSL MoE kernels need SM100",
)
@pytest.mark.parametrize(
    "model,moe_backend",
    [
        # gpt-oss (TRT-LLM) is covered by test_reload_refit.py. NVFP4 CuteDSL
        # greedy outputs differ between two generations on one server, reload
        # or not, so only the addresses are checked
        ("RedHatAI/Qwen3-30B-A3B-NVFP4", "flashinfer_cutedsl"),
        ("ibm-granite/granite-3.1-1b-a400m-instruct", "flashinfer_batch_invariant"),
    ],
)
def test_reload_keeps_moe_output(
    model: str, moe_backend: str, vllm_runner, monkeypatch
) -> None:
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    if moe_backend == "flashinfer_batch_invariant":
        from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
            FlashInferBatchInvariantExperts,
        )

        if not FlashInferBatchInvariantExperts._supports_current_device():
            pytest.skip(
                "Requires FlashInfer batch-invariant MoE (SM100/103/107, CUDA >= 12.8)"
            )
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        model,
        max_model_len=1024,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kernel_config={"enable_jit_warmup": False, "moe_backend": moe_backend},
    ) as llm:
        ptrs = llm.collective_rpc(_model_tensor_ptrs)
        llm.collective_rpc("reload_weights")  # the served checkpoint
        after_ptrs = llm.collective_rpc(_model_tensor_ptrs)
        llm.generate_greedy(PROMPTS, max_tokens=8)  # the reloaded kernels run
    moved = [
        sorted(n for n, p in old.items() if new.get(n) != p)
        for old, new in zip(ptrs, after_ptrs)
    ]
    assert all(ptrs) and moved == [[]] * len(ptrs)


def _device_memory_used(worker) -> int:
    torch.accelerator.empty_cache()
    free, total = torch.accelerator.get_memory_info()
    return total - free


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Measures the CUDA Triton MoE kernel"
)
def test_layerwise_reload_frees_triton_mxfp4_weights(vllm_runner, monkeypatch) -> None:
    """A layerwise reload must not leave a second copy of the expert weights
    behind, and the kernels must read the reloaded ones: level-2 sleep discards
    the originals."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        "openai/gpt-oss-20b",
        max_model_len=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.5,
        enable_prefix_caching=False,
        enable_sleep_mode=True,
        kernel_config={"moe_backend": "triton"},
    ) as llm:
        cold = llm.generate_greedy_logprobs(PROMPTS, max_tokens=8, num_logprobs=5)
        cold_memory = llm.collective_rpc(_device_memory_used)[0]
        for _ in range(2):
            llm.get_llm().sleep(level=2)
            llm.get_llm().wake_up()
            llm.collective_rpc("reload_weights")
            growth = llm.collective_rpc(_device_memory_used)[0] - cold_memory
            # the expert weights take about 10 GiB
            assert growth < 2**30, f"reload kept {growth / 2**30:.1f} GiB"
            reloaded = llm.generate_greedy_logprobs(
                PROMPTS, max_tokens=8, num_logprobs=5
            )
            check_logprobs_close(
                outputs_0_lst=cold,
                outputs_1_lst=reloaded,
                name_0="cold",
                name_1="reloaded",
            )


def test_fused_gate_weight_refilled_after_reload():
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    # Only the attributes its post-load hook reads; a full runner needs a
    # MoE config and kernels.
    runner = MoERunner.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.gate = torch.nn.Linear(8, 4, bias=False)
    runner.shared_expert_gate = torch.nn.Linear(8, 1, bias=False)
    runner._fse_fuse_gate = True
    runner._combined_gate_weight = None
    model = torch.nn.Sequential(runner)

    finalize_model_weights(model)  # cold start
    fused = runner._combined_gate_weight
    with torch.no_grad():
        runner.gate.weight.add_(1.0)
        runner.shared_expert_gate.weight.add_(2.0)
    finalize_model_weights(model)  # reload

    assert runner._combined_gate_weight is fused
    torch.testing.assert_close(
        fused, torch.cat([runner.gate.weight, runner.shared_expert_gate.weight])
    )
