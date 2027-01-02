# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import weakref

import pytest

from tests.utils import wait_for_gpu_memory_to_clear
from tests.v1.attention.utils import full_cg_backend_configs as backend_configs
from vllm import LLM, SamplingParams
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer
from vllm.v1.attention.backends.registry import AttentionBackendEnum


@contextlib.contextmanager
def temporary_environ(env_vars):
    """Temporarily set environment variables and restore them afterward.
    We have to do this vs monkeypatch because monkeypatch doesn't work
    with "module" scoped fixtures.
    """
    original_env = {k: os.environ.get(k) for k in env_vars}
    try:
        os.environ.update(env_vars)
        yield
    finally:
        for k, v in original_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


model_backends_full_cudagraph = []

# deepseek-ai/DeepSeek-V2-Lite with MLA
MLA_backends = ["FlashMLA", "FlashAttentionMLA", "CutlassMLA", "FlashInferMLA"]
for mla_backend in MLA_backends:
    model_backends_full_cudagraph.append(
        ("deepseek-ai/DeepSeek-V2-Lite", backend_configs[mla_backend])
    )

# Qwen/Qwen2-1.5B-Instruct with other backends
other_backend_configs = [
    backend_configs[c] for c in backend_configs if c not in MLA_backends
]
for backend_config in other_backend_configs:
    model_backends_full_cudagraph.append(("Qwen/Qwen2-1.5B-Instruct", backend_config))


@pytest.fixture(scope="class")
def llm_pair(request):
    model, backend_config, use_inductor_graph_partition = request.param

    backend = AttentionBackendEnum[backend_config.attention_config["backend"]]
    if current_platform.is_rocm() and backend not in (
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.ROCM_ATTN,
    ):
        pytest.skip(f"{backend_config.name} is a CUDA-only attention backend")
    if backend == AttentionBackendEnum.ROCM_ATTN and not current_platform.is_rocm():
        pytest.skip("ROCM_ATTN requires ROCm")

    # Dynamically skip test if GPU capability is not met
    if backend_config.specific_gpu_arch and (
        not current_platform.is_cuda()
        or backend_config.specific_gpu_arch != current_platform.get_device_capability()
    ):
        if backend_config.specific_gpu_arch == (9, 0):
            pytest.skip("Only Hopper GPUs support FA3 and FlashMLA")
        elif backend_config.specific_gpu_arch == (10, 0):
            pytest.skip("Only Blackwell GPUs support Cutlass MLA")

    env_vars = {
        # Force native sampler to avoid potential nondeterminism in FlashInfer
        # when per-request generators are not used in V1.
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    with temporary_environ(env_vars):
        full = LLM(
            model=model,
            gpu_memory_utilization=0.43,
            max_model_len=1024,
            max_num_seqs=128,
            attention_config=backend_config.attention_config,
            compilation_config=CompilationConfig(
                **backend_config.comp_config,
                use_inductor_graph_partition=use_inductor_graph_partition,
            ),
            generation_config="vllm",
            seed=42,
        )
        piecewise = LLM(
            model=model,
            gpu_memory_utilization=0.43,
            max_model_len=1024,
            max_num_seqs=128,
            attention_config=backend_config.attention_config,
            compilation_config=CompilationConfig(
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                use_inductor_graph_partition=use_inductor_graph_partition,
            ),
            generation_config="vllm",
            seed=42,
        )

    # PyTest caches the fixture values so we use weakref.proxy to enable GC
    yield weakref.proxy(full), weakref.proxy(piecewise)
    del full
    del piecewise

    wait_for_gpu_memory_to_clear(
        devices=[0],
        threshold_ratio=0.1,
    )


def _generate_batch(
    llm: LLM, prompts: list[str], sampling_params: SamplingParams
) -> list[RequestOutput]:
    # Queue the whole batch before scheduling to avoid timing-dependent sub-batches.
    llm.sleep(level=0, mode="keep")
    try:
        llm.enqueue(prompts, sampling_params)
    finally:
        llm.wake_up(tags=["scheduling"])
    return llm.wait_for_completion(output_type=RequestOutput)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(80)
    or not has_flashinfer(),
    reason="FlashInfer native FA2 speculative decode requires SM8x",
)
def test_flashinfer_draft_model_graphs(vllm_runner):
    """The draft's extra correction token must fit in full and padded batches."""
    from tests.v1.e2e.spec_decode.utils import compute_acceptance_rate

    model = "Qwen/Qwen3-0.6B"
    with vllm_runner(
        model,
        max_num_seqs=4,
        max_model_len=256,
        disable_log_stats=False,
        attention_config={"backend": "FLASHINFER"},
        speculative_config={
            "method": "draft_model",
            "model": model,
            "num_speculative_tokens": 4,
        },
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            prefill_cudagraph_capture_token_sizes=[32],
            decode_cudagraph_capture_request_sizes=[4],
        ),
    ) as runner:
        llm = runner.llm
        params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
        for size in (4, 3):
            prompts = [f"Count up from {i}:" for i in range(size)]
            before = llm.get_metrics()
            outputs = _generate_batch(llm, prompts, params)
            assert len(outputs) == size
            assert compute_acceptance_rate(llm.get_metrics(), before) > 0.9


@pytest.mark.parametrize(
    "llm_pair",
    [
        pytest.param(
            (model, backend_config, use_inductor_graph_partition),
            id=f"{backend_config.name}-partition={use_inductor_graph_partition}",
        )
        for model, backend_config in model_backends_full_cudagraph
        for use_inductor_graph_partition in [True, False]
    ],
    indirect=True,
)
class TestFullCUDAGraph:
    """Use a class such that an llm pair is constructed once for all
    batch_size/max_tokens combinations and released immediately after.

    Module-scope fixtures would stick around the whole time,
    meaning there would be multiple LLM instances hogging memory simultaneously.
    """

    @pytest.mark.parametrize(
        ("batch_size", "max_tokens"),
        [
            (1, 10),
            (7, 10),
            (16, 10),
            (25, 10),
            (32, 10),
            (45, 10),
            (64, 10),
            (123, 10),
            (8, 5),
            (8, 30),
        ],
    )
    def test_full_cudagraph(self, batch_size, max_tokens, llm_pair: tuple[LLM, LLM]):
        """Test various batch sizes and max_tokens to ensure that the
        full cudagraph compilation works for padded cases too.
        """
        full_cudagraph_llm, piecewise_llm = llm_pair

        prompts = ["the quick brown fox"] * batch_size
        # Use purely greedy decoding to avoid top-p truncation sensitivity
        # that can amplify tiny numeric differences across runtimes.
        sampling_params = SamplingParams(
            temperature=0.0, max_tokens=max_tokens, top_p=1.0
        )

        piecewise_responses = _generate_batch(piecewise_llm, prompts, sampling_params)
        full_responses = _generate_batch(full_cudagraph_llm, prompts, sampling_params)

        # Check that all responses are the same
        assert len(piecewise_responses) == len(full_responses) == batch_size
        for piecewise_res, full_res in zip(piecewise_responses, full_responses):
            assert (
                piecewise_res.outputs[0].text.lower()
                == full_res.outputs[0].text.lower()
            )
