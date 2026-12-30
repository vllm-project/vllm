# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cpu()
        and HAS_TRITON
        and torch.cpu._is_amx_tile_supported()
        and hasattr(torch.ops._C, "qsa_sparse_attention_cpu")
    ),
    reason="Requires an AMX CPU with Triton-CPU and the Qwen4Exp CPU kernels",
)


def _model_module(model) -> str:
    # Module-level so the spawned CPU worker can unpickle it.
    return type(model).__module__


@pytest.mark.parametrize(
    ("enforce_eager", "num_speculative_tokens", "enable_prefix_caching"),
    [
        (True, 0, False),
        (False, 0, False),
        (False, 2, True),
    ],
    ids=["eager", "compiled", "compiled-mtp-prefix-cache"],
)
def test_cpu_dummy_prefill_decode_preserves_request_state(
    tmp_path,
    vllm_runner,
    enable_pickle,
    enforce_eager: bool,
    num_speculative_tokens: int,
    enable_prefix_caching: bool,
):
    """Run GDN, PLE and both QSA paths (dense below indexer_budget, sparse above
    it) through repeated batched prefill/decode on the CPU model. Repeating the
    requests must reproduce the first outputs, so per-request state (conv and
    GDN state, QSA caches, MTP draft state) is not leaked between requests. The
    MTP case drafts with dummy weights, so it checks that drafting runs, not
    acceptance."""
    from vllm import SamplingParams
    from vllm.v1.metrics.reader import Counter

    text_config = Qwen4ExpTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=256,
        output_gate_type="silu",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        eos_token_id=1,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=32,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        mtp_num_hidden_layers=1 if num_speculative_tokens else 0,
        mtp={"hybrid": True},
        max_position_embeddings=256,
    )
    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=text_config.to_dict(),
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        dtype="bfloat16",
        language_model_only=True,
        skip_tokenizer_init=True,
        enforce_eager=enforce_eager,
        enable_prefix_caching=enable_prefix_caching,
        enable_chunked_prefill=True,
        max_model_len=256,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        speculative_config=(
            {"method": "mtp", "num_speculative_tokens": num_speculative_tokens}
            if num_speculative_tokens
            else None
        ),
        disable_log_stats=False,
        seed=0,
    ) as runner:
        modules = runner.llm.apply_model(_model_module)
        assert all(m.startswith("vllm.models.qwen4_exp.cpu.") for m in modules)
        prompts = [{"prompt_token_ids": list(range(2, n + 2))} for n in (5, 37)]
        params = SamplingParams(
            temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
        )
        first = runner.llm.generate(prompts, params)
        second = runner.llm.generate(prompts, params)
        first_ids = [result.outputs[0].token_ids for result in first]
        second_ids = [result.outputs[0].token_ids for result in second]
        assert all(len(ids) == 4 for ids in first_ids)
        assert second_ids == first_ids
        if num_speculative_tokens:
            metrics = {m.name: m for m in runner.llm.get_metrics()}
            num_drafts = metrics["vllm:spec_decode_num_drafts"]
            assert isinstance(num_drafts, Counter)
            assert num_drafts.value > 0


def test_qwen4_exp_fused_expert_block_shape():
    """Regression test: Qwen4Exp fused op must only accept 3D Fp8MoeBackend.CPU
    weights (not 5D CPU_W8A8) or bias-free Mxfp4MoeBackend.CPU."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.models.qwen4_exp.cpu.model import Qwen4ExpSparseMoeBlock

    fn = Qwen4ExpSparseMoeBlock._fused_expert_block_shape
    assert fn(
        SimpleNamespace(fp8_backend=Fp8MoeBackend.CPU, moe_block_shape=[128, 128])
    ) == [128, 128]
    assert (
        fn(
            SimpleNamespace(
                fp8_backend=Fp8MoeBackend.CPU_W8A8, moe_block_shape=[128, 128]
            )
        )
        is None
    )
    assert fn(
        SimpleNamespace(
            mxfp4_backend=Mxfp4MoeBackend.CPU,
            moe=SimpleNamespace(has_bias=False),
        )
    ) == [1, 32]
    assert (
        fn(
            SimpleNamespace(
                mxfp4_backend=Mxfp4MoeBackend.CPU,
                moe=SimpleNamespace(has_bias=True),
            )
        )
        is None
    )
