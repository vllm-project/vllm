# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.config import CacheConfig, ModelConfig, ParallelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.model_executor.models.config import (
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.models.qwen4_exp.amd.model_state import (
    Qwen4ExpModelState as AmdQwen4ExpModelState,
)
from vllm.models.qwen4_exp.nvidia.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
)
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from ...utils import spawn_new_process_for_each_test


def _text_config(**kwargs) -> Qwen4ExpTextConfig:
    values = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        # `Qwen4ExpTextConfig` requires an EOS token whenever PLE is enabled.
        "eos_token_id": 1,
        "hc_count": 2,
        "hc_lowrank": 4,
        "ple_layer_ids": [1],
        "mtp_num_hidden_layers": 1,
        "mtp": {"hybrid": True},
    }
    values.update(kwargs)
    return Qwen4ExpTextConfig(**values)


def test_qwen4_moe_checkpoint_config_loads(tmp_path) -> None:
    """A `qwen4_moe` config.json with nested text/vision configs loads through
    ModelConfig and resolves to the Qwen4 MoE architecture, tokenizer mode and
    model implementation."""
    text_config = _text_config(ple_layer_ids=[]).to_dict()
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {**text_config, "model_type": "qwen4_moe_text"},
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))

    model_config = ModelConfig(str(tmp_path), skip_tokenizer_init=True)

    assert model_config.hf_config.model_type == "qwen4_exp"
    assert model_config.hf_text_config.num_hidden_layers == 2
    assert model_config.architecture == "Qwen4MoeForConditionalGeneration"
    assert model_config.tokenizer_mode == "qwen4"
    model_cls, arch = get_model_architecture(model_config)
    assert arch == "Qwen4MoeForConditionalGeneration"
    qwen4_exp = import_module("vllm.models.qwen4_exp")
    assert model_cls is qwen4_exp.Qwen4ExpForConditionalGeneration


def test_moe_sp_rejects_pipeline_parallel() -> None:
    """Automatic MoE SP must validate HC topology even without --enable-hc-sp."""
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=_text_config(num_experts=4, ple_layer_ids=[]),
        ),
        cache_config=CacheConfig(),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            data_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
        ),
    )
    with (
        patch("vllm.platforms.current_platform.is_cuda_alike", return_value=True),
        pytest.raises(ValueError, match="MoE SP requires PP=1"),
    ):
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(config)


@spawn_new_process_for_each_test
@pytest.mark.parametrize("backend", ["amd", "nvidia"])
@pytest.mark.parametrize("use_sp", [False, True])
def test_qwen4_exp_mtp_returns_sample_and_multi_streams(
    backend: str, use_sp: bool
) -> None:
    """MTP returns complete, contiguous outputs after gathering padded SP shards."""
    mtp_module = f"vllm.models.qwen4_exp.{backend}.mtp"
    model = object.__new__(import_module(mtp_module).Qwen4ExpMultiTokenPredictor)
    model.use_hc_sequence_parallel = use_sp
    model.use_sequence_parallel = False
    torch.nn.Module.__init__(model)
    model.hc_count = 2
    model.hidden_size = 4
    model.num_mtp_layers = 1
    if backend == "nvidia":
        # The nvidia forward passes the norm weights to the fused Triton
        # kernel (bypassed below): the norms only carry weights here.
        class NormStub(torch.nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(width))
                self.variance_epsilon = 1e-6

        model.pre_fc_norm_embedding = NormStub(model.hidden_size)
        model.pre_fc_norm_hidden = NormStub(model.hc_count * model.hidden_size)
    else:
        model.pre_fc_norm_embedding = torch.nn.Identity()
        model.pre_fc_norm_hidden = torch.nn.Identity()
    model.fc_embedding = torch.nn.Identity()
    model.fc_hidden = torch.nn.Identity()

    def decoder(**kwargs):
        """Check that the embedding residual shares the hidden state's token slice."""
        hidden = kwargs["hidden_states"]
        if backend == "nvidia":
            prev_block_output = kwargs["prev_block_output"]
            assert prev_block_output.shape == (hidden.shape[0], model.hidden_size)
        return hidden, hidden, torch.zeros(hidden.shape[0], model.hc_count)

    model.layers = [decoder]
    model.hyper_connection_mixer = SimpleNamespace(
        combine_and_mix=lambda hidden_states, block_output, injection: (
            hidden_states,
            hidden_states.unflatten(-1, (2, 4)).mean(-2),
            None,
        ),
    )
    multi_hidden = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    expected_sample = multi_hidden.unflatten(-1, (2, 4)).mean(-2)

    def gather(local):
        """Supply rank 1's last token and padding for a simulated two-rank gather."""
        assert local.shape[0] == 2
        remote = torch.cat([expected_sample[2:], multi_hidden[2:]], dim=-1)
        return torch.cat([local, remote, torch.full_like(remote, float("nan"))])

    with (
        patch(f"{mtp_module}.sp_shard", side_effect=lambda x: x[:2]),
        patch(f"{mtp_module}.sp_all_gather", side_effect=gather),
        # The fused norm kernel is CUDA-only; it has dedicated kernel tests.
        (
            patch(
                f"{mtp_module}.fused_pre_fc_norms_split",
                side_effect=lambda embeds, hidden, *args: (embeds, hidden),
            )
            if backend == "nvidia"
            else nullcontext()
        ),
    ):
        sample_hidden, returned_multi_hidden = model.forward(
            input_ids=None,
            positions=torch.arange(3),
            hidden_states=multi_hidden,
            inputs_embeds=torch.zeros(3, 4),
        )

    torch.testing.assert_close(sample_hidden, expected_sample)
    torch.testing.assert_close(returned_multi_hidden, multi_hidden)
    assert sample_hidden.is_contiguous()
    assert returned_multi_hidden.is_contiguous()


@spawn_new_process_for_each_test
@pytest.mark.parametrize("backend", ["amd", "nvidia"])
def test_qwen4_exp_mtp_remaps_mixed_precision_layer_indices(backend: str) -> None:
    mtp_module = import_module(f"vllm.models.qwen4_exp.{backend}.mtp")

    quantized_layers = {
        "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
        "mtp.layers.0.mlp.experts": {
            "quant_algo": "FP8_BLOCK_SCALES",
            "group_size": 128,
        },
    }

    assert mtp_module._remap_quantized_layers(quantized_layers, 48) == {
        "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
        "mtp.layers.48.mlp.experts": {
            "quant_algo": "FP8_BLOCK_SCALES",
            "group_size": 128,
        },
    }


@spawn_new_process_for_each_test
@pytest.mark.parametrize("backend", ["amd", "nvidia"])
def test_qwen4_exp_mtp_remaps_quark_layer_names(backend: str) -> None:
    from vllm.model_executor.layers.fused_moe import (
        RoutedExperts,
        UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

    mtp_module = import_module(f"vllm.models.qwen4_exp.{backend}.mtp")

    # `re:mtp\.fc_hidden`, not a catch-all `re:mtp\..*`: a broad regex would
    # already exclude layer 48's experts on its own (`re:` entries are never
    # remapped), masking the bug this test is meant to catch.
    exclude = ["lm_head", "mtp.layers.0.mlp.experts.0.gate_proj", r"re:mtp\.fc_hidden"]
    checkpoint_config = {
        "exclude": exclude,
        "layer_quant_config": {"mtp.layers.0.self_attn.q_proj": {}},
    }
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=object())
    )
    with (
        patch.object(
            mtp_module,
            "get_draft_quant_config",
            return_value=QuarkConfig(checkpoint_config),
        ),
        patch.object(mtp_module, "replace", return_value=SimpleNamespace()),
    ):
        draft_config = mtp_module._make_draft_vllm_config(vllm_config, 48, 1)

    remapped = draft_config.quant_config.quant_config
    assert remapped["exclude"] == [
        "lm_head",
        "mtp.layers.48.mlp.experts.0.gate_proj",
        r"re:mtp\.fc_hidden",
    ]
    assert remapped["layer_quant_config"] == {"mtp.layers.48.self_attn.q_proj": {}}
    assert exclude[1] == "mtp.layers.0.mlp.experts.0.gate_proj"

    # Without the remap, layer 48's experts fall through to the global MXFP4
    # scheme instead of being treated as unquantized bf16 -- assert the
    # decision `get_quant_method` actually makes, not just the exclude list.
    _, _, method_cls = draft_config.quant_config.get_quant_method_target(
        "mtp.layers.48.mlp.experts", RoutedExperts
    )
    assert method_cls is UnquantizedFusedMoEMethod


@pytest.mark.parametrize("wrapped_config", [False, True])
def test_qwen4_exp_mtp_override_sets_draft_config(
    wrapped_config: bool,
) -> None:
    text_config = _text_config(
        architectures=["Qwen4ExpForCausalLM"],
        index_share_for_mtp_iteration=True,
    )
    config = (
        Qwen4ExpConfig(
            architectures=["Qwen4ExpForConditionalGeneration"],
            text_config=text_config,
        )
        if wrapped_config
        else text_config
    )

    draft_config = SpeculativeConfig.hf_config_override(config)

    assert draft_config.index_share_for_mtp_iteration is True
    assert draft_config.model_type == "qwen4_exp_mtp"
    assert draft_config.architectures == ["Qwen4ExpMTP"]
    assert draft_config.hc_mult == 2
    assert draft_config.n_predict == 1


def test_qwen4_exp_model_state_prepares_ngram_context() -> None:
    model_state = object.__new__(Qwen4ExpModelState)
    model_state.uses_ngram_embedding = True
    model_state.ngram_context_len = 3
    model_state.ngram_eos_token_id = 99
    model_state.ngram_context = torch.empty((8, 3), dtype=torch.int32)
    model_state.ngram_context_offsets = torch.arange(-3, 0, dtype=torch.int64)
    model_state.ple_query_start_loc = torch.empty(9, dtype=torch.int32)
    model_state.host_staged_modules = []

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=3,
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.tensor([0, 2, 3, 3], dtype=torch.int32),
    )
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([3, 1])),
        all_token_ids=SimpleNamespace(
            gpu=torch.tensor([[1, 2, 3, 4], [20, 21, 22, 23]], dtype=torch.int32)
        ),
    )

    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_inputs = model_state.prepare_inputs(input_batch, req_states)

    expected_query_start_loc = torch.full((9,), 3, dtype=torch.int32)
    expected_query_start_loc[0] = 0
    expected_query_start_loc[1] = 2
    torch.testing.assert_close(
        model_inputs["query_start_loc"], expected_query_start_loc
    )
    expected_context = torch.full((8, 3), 99, dtype=torch.int32)
    expected_context[:2] = torch.tensor([[99, 99, 20], [1, 2, 3]])
    torch.testing.assert_close(model_inputs["ngram_context"], expected_context)

    # Retain the views to detect reallocations as the request layout changes.
    query_start_loc = model_inputs["query_start_loc"]
    ngram_context = model_inputs["ngram_context"]
    input_batch.num_reqs = 1
    input_batch.num_reqs_after_padding = 1
    input_batch.idx_mapping = torch.tensor([0])
    input_batch.query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_inputs = model_state.prepare_inputs(input_batch, req_states)

    expected_query_start_loc.fill_(3)
    expected_query_start_loc[0] = 0
    torch.testing.assert_close(
        model_inputs["query_start_loc"], expected_query_start_loc
    )
    expected_context.fill_(99)
    expected_context[0] = torch.tensor([1, 2, 3])
    torch.testing.assert_close(model_inputs["ngram_context"], expected_context)
    assert model_inputs["query_start_loc"].data_ptr() == query_start_loc.data_ptr()
    assert model_inputs["ngram_context"].data_ptr() == ngram_context.data_ptr()


def test_qwen4_exp_model_state_prepares_stable_dummy_ngram_inputs() -> None:
    model_state = object.__new__(Qwen4ExpModelState)
    model_state.uses_ngram_embedding = True
    model_state.ngram_eos_token_id = 99
    model_state.ngram_context = torch.empty((8, 3), dtype=torch.int32)
    model_state.ple_query_start_loc = torch.empty(9, dtype=torch.int32)

    with patch.object(MambaHybridModelState, "prepare_dummy_inputs", return_value={}):
        first = model_state.prepare_dummy_inputs(num_reqs=3, num_tokens=4)
        # Dummy runs establish the addresses used during CUDA graph capture.
        query_start_loc_ptr = first["query_start_loc"].data_ptr()
        ngram_context_ptr = first["ngram_context"].data_ptr()
        second = model_state.prepare_dummy_inputs(num_reqs=3, num_tokens=4)

    expected_query_start_loc = torch.full((9,), 4, dtype=torch.int32)
    expected_query_start_loc[:4] = torch.tensor([0, 1, 2, 4], dtype=torch.int32)
    torch.testing.assert_close(second["query_start_loc"], expected_query_start_loc)
    torch.testing.assert_close(
        second["ngram_context"], torch.full((8, 3), 99, dtype=torch.int32)
    )
    assert second["query_start_loc"].data_ptr() == query_start_loc_ptr
    assert second["ngram_context"].data_ptr() == ngram_context_ptr


@pytest.mark.parametrize(
    "model_cls", [Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration]
)
def test_qkv_proj_mapping_allows_bf16_indexer(model_cls) -> None:
    """Regression test for https://github.com/vllm-project/vllm/issues/62308.

    Layout of e.g. ukisai/Swift-1.5-Qwen3.8-Flash-Next-W4A16-AWQ: q/k/v are
    quantized and only the indexer projection is in `ignore`.
    """
    assert not should_ignore_layer(
        "model.layers.3.self_attn.qkv_proj",
        ignore=["model.layers.3.self_attn.indexer.index_qk_proj"],
        fused_mapping=model_cls.packed_modules_mapping,
    )


@pytest.mark.parametrize(
    "state_cls",
    [Qwen4ExpModelState, AmdQwen4ExpModelState],
    ids=["nvidia", "amd"],
)
def test_qwen4_exp_model_state_pads_replayed_request_range(state_cls) -> None:
    """The PLE buffers must be valid for the capture-time request range.

    A PIECEWISE graph replays with the request count of the piece it was captured
    for, so its request lookup scans every row of `ple_query_start_loc` up to that
    count and reads the matching `ngram_context` rows.
    """
    model_state = object.__new__(state_cls)
    model_state.uses_ngram_embedding = True
    model_state.ngram_context_len = 2
    model_state.ngram_eos_token_id = 99
    model_state.max_num_reqs = 8
    model_state.ngram_context = torch.empty((8, 2), dtype=torch.int32)
    model_state.ngram_context_offsets = torch.arange(-2, 0, dtype=torch.int64)
    model_state.ple_query_start_loc = torch.zeros(9, dtype=torch.int32)
    # Empty: the disk-offload staging path is covered by test_ple.py.
    model_state.host_staged_modules = []
    req_states = SimpleNamespace(
        # Rows 0 and 1 have prior context, so the context rows are not all sentinel.
        num_computed_tokens=SimpleNamespace(
            gpu=torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
        ),
        all_token_ids=SimpleNamespace(gpu=torch.arange(64).view(8, 8).to(torch.int32)),
    )

    # A wider earlier batch leaves a non-monotonic tail behind.
    wide_batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=3,
        num_tokens=3,
        idx_mapping=torch.arange(3),
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    )
    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_state.prepare_inputs(wide_batch, req_states)

    # One request, 8 tokens: the 8-token piece was captured with R_cap = 8, but
    # PIECEWISE does not pad requests, so num_reqs_after_padding == num_reqs == 1.
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_tokens=8,
        idx_mapping=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
    )
    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_state.prepare_inputs(batch, req_states)

    decoded = model_state.ple_query_start_loc
    assert decoded[0] == 0
    assert torch.all(decoded[1:] >= decoded[:-1]), decoded
    # Unused capacity must not capture real tokens.
    assert torch.all(decoded[2:] >= 8), decoded
    # A search over the captured 8-request range must resolve every real token
    # to request 0, not to the rows left over from the wider batch.
    for token in range(8):
        assert max(i for i in range(9) if int(decoded[i]) <= token) == 0
    # Row 0 keeps its live context; rows the batch does not own must be sentinels
    # (they are still read for padding tokens).
    expected_context = torch.full((8, 2), 99, dtype=torch.int32)
    expected_context[0] = torch.tensor([99, 0], dtype=torch.int32)
    torch.testing.assert_close(model_state.ngram_context, expected_context)

    # A request-padded batch (FULL graphs): the runner already pads its own copy,
    # so the buffer tail past it must be padded with the same value.
    padded_batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens=6,
        idx_mapping=torch.tensor([0, 1]),
        query_start_loc=torch.tensor([0, 2, 4, 6, 6], dtype=torch.int32),
    )
    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_state.prepare_inputs(padded_batch, req_states)
    torch.testing.assert_close(
        model_state.ple_query_start_loc,
        torch.tensor([0, 2, 4, 6, 6, 6, 6, 6, 6], dtype=torch.int32),
    )
    assert torch.all(model_state.ngram_context[2:] == 99), model_state.ngram_context

    # A full batch leaves no tail to pad.
    full_batch = SimpleNamespace(
        num_reqs=8,
        num_reqs_after_padding=8,
        num_tokens=8,
        idx_mapping=torch.arange(8),
        query_start_loc=torch.arange(9, dtype=torch.int32),
    )
    with patch.object(MambaHybridModelState, "prepare_inputs", return_value={}):
        model_state.prepare_inputs(full_batch, req_states)
    torch.testing.assert_close(
        model_state.ple_query_start_loc, torch.arange(9, dtype=torch.int32)
    )

    # Capture-time dummy inputs follow the same convention.
    with patch.object(MambaHybridModelState, "prepare_dummy_inputs", return_value={}):
        model_state.prepare_dummy_inputs(num_reqs=2, num_tokens=5)
    torch.testing.assert_close(
        model_state.ple_query_start_loc[:3], torch.tensor([0, 2, 5], dtype=torch.int32)
    )
    assert torch.all(model_state.ple_query_start_loc[3:] >= 5)


@pytest.mark.parametrize(
    ("cache_dtype", "torch_dtype", "expected_state_bytes", "expected_page_bytes"),
    [
        ("nvfp4", torch.uint8, 288, 576),
        ("fp8", torch.uint8, None, 1024),
        ("fp8_e4m3", torch.uint8, None, 1024),
        ("bfloat16", torch.bfloat16, None, 2048),
        ("auto", torch.bfloat16, None, 2048),
    ],
)
def test_qsa_backend_customize_spec_page_bytes(
    cache_dtype: str,
    torch_dtype: torch.dtype,
    expected_state_bytes: int | None,
    expected_page_bytes: int,
) -> None:
    """NVIDIA QSA NVFP4 packs K and V side-by-side per KV head (576 B/tok)."""
    from vllm.models.qwen4_exp.nvidia.qsa import (
        Qwen4ExpQSABackend,
        Qwen4ExpQSAHiSparseBackend,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    spec = AttentionSpec(
        block_size=1,
        num_kv_heads=2,
        head_size=256,
        dtype=torch_dtype,
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    customized = Qwen4ExpQSABackend.customize_spec(spec)
    assert customized.num_head_slots is None
    assert customized.state_content_bytes == expected_state_bytes
    assert customized.page_size_bytes == expected_page_bytes
    # Idempotent when state_content_bytes is already populated by the layer.
    assert Qwen4ExpQSABackend.customize_spec(customized) == customized
    assert Qwen4ExpQSAHiSparseBackend.customize_spec(spec) == customized


@pytest.mark.parametrize(
    ("num_spec", "mamba_page_bytes", "ring_align", "expected_block_size"),
    [
        # Qwen4-35B-A3B TP=1: GDN conv(8192*3*2) + ssm(32*128*128*4) = 2,146,304 B
        (0, 2_146_304, 4, 3776),
        # With MTP k=3: conv grows by 3*8192*2 -> 2,195,456 B
        (3, 2_195_456, 8, 3840),
    ],
    ids=["spec_none", "spec_mtp3"],
)
def test_qsa_nvfp4_hybrid_block_size_alignment_and_prefix_match_unit(
    monkeypatch,
    num_spec: int,
    mamba_page_bytes: int,
    ring_align: int,
    expected_block_size: int,
) -> None:
    """Hybrid alignment uses NVFP4's 576 B/tok page, eliminates QSA padding in
    unify_kv_cache_spec_page_size, and stays compatible with --prefix-match-unit 64."""
    import vllm.config.vllm as vllm_config_mod
    import vllm.model_executor.layers.mamba.abstract as mamba_abstract
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        MambaSpec,
        MLAAttentionSpec,
        SparseCacheRole,
        get_kv_quant_mode,
    )

    model_cls = SimpleNamespace(
        get_mamba_specs_from_config=lambda _: [
            SimpleNamespace(page_size_bytes=mamba_page_bytes)
        ]
    )
    indexer_backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [MultipleOf(ring_align)]
    )
    monkeypatch.setattr(
        ModelRegistry, "resolve_model_cls", lambda *a, **k: (model_cls, None)
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: nullcontext()
    )
    monkeypatch.setattr(
        mamba_abstract, "get_mamba_prefill_checkpoint_alignment", lambda _: 64
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [Qwen4ExpQSABackend, indexer_backend]),
    )

    cache_config = SimpleNamespace(
        cache_dtype="nvfp4",
        block_size=16,
        mamba_block_size=None,
        enable_prefix_caching=True,
        mamba_page_size_padded=None,
        kv_cache_dtype_skip_layers=None,
        prefix_match_unit=64,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
        kv_transfer_config=None,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            architecture="Qwen4MoeForConditionalGeneration",
            get_num_kv_heads=lambda _: 2,
            get_head_size=lambda: 256,
        ),
    )

    Platform._align_hybrid_block_size(vllm_config, Qwen4ExpQSABackend)

    assert cache_config.block_size == expected_block_size
    assert cache_config.mamba_block_size == expected_block_size
    expected_page = expected_block_size * 576
    assert cache_config.mamba_page_size_padded == expected_page

    # Build the actual QSA main, QSA compressed (FP8), and GDN Mamba specs.
    qsa_spec = Qwen4ExpQSABackend.customize_spec(
        AttentionSpec(
            block_size=cache_config.block_size,
            num_kv_heads=2,
            head_size=256,
            head_size_v=256,
            dtype=torch.uint8,
            kv_quant_mode=get_kv_quant_mode("nvfp4"),
            cache_role=SparseCacheRole.SPARSE,
        )
    )
    compressed_spec = MLAAttentionSpec(
        block_size=cache_config.block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    mamba_spec = MambaSpec(
        shapes=((mamba_page_bytes,),),
        dtypes=(torch.uint8,),
        block_size=cache_config.mamba_block_size,
        page_size_padded=cache_config.mamba_page_size_padded,
    )
    unified = unify_kv_cache_spec_page_size(
        {
            "qsa": FullAttentionManager.layer_config(qsa_spec),
            "compressed": FullAttentionManager.layer_config(compressed_spec),
            "gdn": MambaManager.layer_config(
                mamba_spec,
                enable_prefix_caching=True,
                num_speculative_blocks=num_spec,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=64,
            ),
        }
    )
    # Zero QSA dead padding; compressed FP8 cache divides 576/32 = 18 cleanly.
    assert unified["qsa"].spec.page_size_padded is None
    assert unified["qsa"].spec.page_size_bytes == expected_page
    assert unified["compressed"].spec.block_size == expected_block_size * 18
    assert unified["compressed"].spec.page_size_bytes == expected_page

    # --prefix-match-unit 64 divides the aligned block size and compress_ratio=4.
    kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"qsa": unified["qsa"]}),
            KVCacheGroup.from_layers({"compressed": unified["compressed"]}),
            KVCacheGroup.from_layers({"gdn": unified["gdn"]}),
        ],
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    assert sched_bs == expected_block_size * 18
    assert hash_bs == 64


@pytest.mark.parametrize("backend", ["nvidia", "amd"])
def test_qsa_registers_owner_backend_before_indexer(backend: str) -> None:
    """Qwen4ExpQSAAttention must register itself in static_forward_context
    before QSAIndexer registers its side caches, so
    Platform._find_non_ssm_backends() returns Qwen4ExpQSABackend first."""
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSAIndexerBackend,
        QSARawKeyCache,
    )
    from vllm.platforms.interface import Platform

    # Pre-import the model package (matching test_rocm_attention_backends_selection)
    # to avoid a circular import between `qsa.py` and `model.py`.
    import_module(f"vllm.models.qwen4_exp.{backend}.model")
    qsa_mod = import_module(f"vllm.models.qwen4_exp.{backend}.qsa")
    text_cfg = _text_config(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
    )
    static_context: dict[str, object] = {}
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="bfloat16",
            block_size=16,
            kv_cache_dtype_skip_layers=(),
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            architecture="Qwen4MoeForConditionalGeneration",
            multimodal_config=None,
            uses_mrope=False,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(static_forward_context=static_context),
        lora_config=None,
        speculative_config=None,
        num_speculative_tokens=0,
    )

    class _FakeIndexer(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix, **kwargs) -> None:
            super().__init__()
            self.token_topk = 64
            self.compress_ratio = 4
            self.output_width = 67
            self.use_fused_pre_indexer = False
            self.index_qk_proj = SimpleNamespace(output_size=96, quant_method=None)
            self.raw_key_cache = QSARawKeyCache(
                head_size=32,
                dtype=torch.bfloat16,
                prefix=f"{prefix}.raw_key_cache",
                cache_config=vllm_config.cache_config,
                compress_ratio=4,
                vllm_config=vllm_config,
            )

    class _DummyLinear(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.quant_method = None

    with (
        patch.object(qsa_mod, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(qsa_mod, "QKVParallelLinear", _DummyLinear),
        patch.object(qsa_mod, "RowParallelLinear", _DummyLinear),
        patch.object(qsa_mod, "GemmaRMSNorm", _DummyLinear),
        patch.object(
            qsa_mod,
            "get_rope",
            return_value=SimpleNamespace(is_neox_style=False, dtype=torch.bfloat16),
        ),
        patch.object(qsa_mod, "QSAIndexer", _FakeIndexer),
        (
            patch.object(qsa_mod, "is_flashinfer_qsa_supported", return_value=False)
            if backend == "nvidia"
            else nullcontext()
        ),
        (
            patch.object(
                qsa_mod, "Qwen4ExpQSAQKVIndexerLinear", lambda qkv, *a, **k: qkv
            )
            if backend == "nvidia"
            else nullcontext()
        ),
    ):
        init_kwargs: dict[str, object] = {
            "vllm_config": vllm_config,
            "config": text_cfg,
            "layer_id": 3,
            "prefix": "model.layers.3.self_attn",
        }
        if backend == "nvidia":
            init_kwargs["topk_indices_buffer"] = torch.empty(16, 16, dtype=torch.int32)
        qsa_mod.Qwen4ExpQSAAttention(**init_kwargs)

    assert Platform._find_non_ssm_backends(vllm_config) == [
        qsa_mod.Qwen4ExpQSABackend,
        QSAIndexerBackend,
    ]
