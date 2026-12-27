# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import pytest
from transformers import Qwen3_5Config

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform


def test_qwen3_5_models_use_platform_specific_implementation():
    from vllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MTP

    # NVIDIA, XPU and ROCm variants drop torch.compile; other platforms
    # keep the previous torch.compile implementation in
    # vllm/model_executor/models/qwen3_5{,_mtp}.py.
    if current_platform.is_cuda():
        model_module = "vllm.models.qwen3_5.nvidia.model"
        mtp_module = "vllm.models.qwen3_5.nvidia.mtp"
    elif current_platform.is_xpu():
        model_module = "vllm.models.qwen3_5.xpu.model"
        mtp_module = "vllm.models.qwen3_5.xpu.mtp"
    elif current_platform.is_rocm():
        model_module = "vllm.models.qwen3_5.amd.model"
        mtp_module = "vllm.models.qwen3_5.amd.mtp"
    else:
        model_module = "vllm.model_executor.models.qwen3_5"
        mtp_module = "vllm.model_executor.models.qwen3_5_mtp"
    assert Qwen3_5ForCausalLM.__module__ == model_module
    assert Qwen3_5MTP.__module__ == mtp_module


@pytest.mark.parametrize("platform", ["nvidia", "xpu", "amd"])
def test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper(platform: str):
    # Import the platform modules directly so the assertion is independent of
    # the platform this test runs on.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    model_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.model")
    mtp_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.mtp")

    assert not issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert not issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert not issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def test_qwen3_5_legacy_models_keep_torch_compile_wrapper():
    # The legacy implementation in vllm/model_executor/models/ serves the
    # other platforms; it must keep the torch.compile wrapper.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.model_executor.models import qwen3_5 as model_module
    from vllm.model_executor.models import qwen3_5_mtp as mtp_module

    assert issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def test_clef_flash_uses_checkpoint_ssm_dtype(tmp_path):
    (tmp_path / "joint_head_config.json").write_text("{}")
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={"mamba_ssm_dtype": "bfloat16"},
    ).save_pretrained(tmp_path)

    config = EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True
    ).create_engine_config()
    assert config.cache_config.mamba_ssm_cache_dtype == "bfloat16"


@pytest.mark.parametrize(
    "module",
    [
        "vllm.model_executor.models.qwen3_5",
        "vllm.models.qwen3_5.nvidia.model",
        "vllm.models.qwen3_5.xpu.model",
        "vllm.models.qwen3_5.amd.model",
    ],
)
def test_qwen3_5_text_only_mapper_accepts_vl_checkpoint(module: str):
    mapper = importlib.import_module(module).Qwen3_5ForCausalLM.hf_to_vllm_mapper

    assert mapper.apply_list(
        [
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.visual.patch_embed.proj.weight",
            # Bare `Qwen3_5Model`
            "language_model.embed_tokens.weight",
            "visual.merger.linear_fc1.weight",
            "score.weight",
        ]
    ) == [
        "model.layers.0.mlp.up_proj.weight",
        "model.embed_tokens.weight",
        "score.weight",
    ]


@pytest.mark.parametrize("graph,chunk", [(False, False), (True, False), (True, True)])
def test_qwen35_gdn2_greedy_decode(graph, chunk):
    """Check packed prefill, cached decoding and reuse of request slots."""
    from vllm import LLM, SamplingParams

    if chunk:
        pytest.importorskip("fla.modules.l2norm")
        pytest.importorskip("fla.ops.gdn2.chunk_fwd")
    llm = LLM(
        model="tysgydke/Qwen3.5-0.8B-GDN2",
        revision="d885043a270845bf3a20cdd8e4a95e43d77c0be9",
        language_model_only=True,
        trust_remote_code=False,
        enforce_eager=not graph,
        additional_config=(
            {"gdn_prefill_backend": "triton", "gdn2_chunk_threshold": 64}
            if chunk
            else {}
        ),
        compilation_config=(
            {"decode_cudagraph_capture_request_sizes": [1, 2]} if graph else {}
        ),
        enable_prefix_caching=False,
        max_num_seqs=2,
        max_model_len=512,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.73,
        attention_backend="TRITON_ATTN",
        dtype="bfloat16",
    )
    assert llm.llm_engine.vllm_config.cache_config.mamba_ssm_cache_dtype == "float32"
    # Greedy full-prefix Transformers oracle with use_cache=False.
    short = "The capital of France is"
    long = "Read the following facts about geography. " * 14 + short
    chinese = "中国的首都是"
    expected = {
        short: [11751, 13, 198, 760, 6511, 314, 9564, 369],
        long: [11751, 13, 561, 6511, 314, 9564, 369, 19241],
        chinese: [98116, 3709, 96051, 110161, 95726, 97128, 104001, 95761],
    }
    for prompts in (
        [short],
        [long],
        [short, long],
        [long, short],
        [short],
        [long, chinese],
        [chinese],
    ):
        outputs = llm.generate(
            prompts, SamplingParams(temperature=0, max_tokens=8), use_tqdm=False
        )
        for prompt, result in zip(prompts, outputs, strict=True):
            assert list(result.outputs[0].token_ids) == expected[prompt]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize("tokens,heads,dim", [(1, 16, 128), (4, 3, 64), (129, 16, 128)])
def test_qwen35_gdn2_gates(tokens, heads, dim):
    import torch

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn2 import fused_gdn2_gates

    width = heads * dim
    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=gen)

    x = rand(tokens, width * 7)
    a = rand(heads)
    bias = rand(width)
    f, b, w, z = x.chunk(7, -1)[3:]
    f[0, :4] = x.new_tensor([-100, -20, 20, 100])
    shape = (tokens, heads, dim)
    ref = torch.nn.functional.softplus(f.float() + bias).view(shape)
    ref = -a.float().exp()[:, None] * ref
    decay, erase, write, gate = fused_gdn2_gates(x, a, bias)
    torch.testing.assert_close(decay, ref, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(erase, b.sigmoid().view(shape), atol=0, rtol=0)
    torch.testing.assert_close(write, w.sigmoid().view(shape), atol=0, rtol=0)
    torch.testing.assert_close(gate, z.view(shape), atol=0, rtol=0)
