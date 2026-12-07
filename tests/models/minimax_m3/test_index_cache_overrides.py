# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 index-cache configuration and layer registration."""

import threading

import pytest
import regex as re
import torch
from transformers import MiniMaxM3VLConfig

import vllm.v1.worker.ubatching as ubatching
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.models.minimax_m3.amd.indexer_msa import MiniMaxM3IndexerMSAImpl
from vllm.models.minimax_m3.amd.model import (
    MiniMaxM3SparseAttention,
    _should_skip_index_topk,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="MiniMax-M3 AMD model"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("minimax_m3")
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        text_config={
            "layer_types": ["full_attention"] * 3 + ["minimax_m3_sparse"] * 57
        },
    ).save_pretrained(path)
    return str(path)


@pytest.mark.parametrize(
    ("hf_overrides", "expected_error"),
    [
        (
            {
                "use_index_cache": True,
                "index_topk_freq": 2,
                "index_skip_topk_offset": 1,
            },
            (
                "top-level use_index_cache, index_topk_freq, index_skip_topk_offset "
                'would be ignored. Pass them as --hf-overrides \'{"text_config": '
                '{"use_index_cache": true, "index_topk_freq": 2, '
                '"index_skip_topk_offset": 1}}\'.'
            ),
        ),
        (
            {"use_index_cache": True, "text_config": {"index_topk_freq": 2}},
            (
                "top-level use_index_cache would be ignored. Pass them as "
                '--hf-overrides \'{"text_config": {"use_index_cache": true}}\'.'
            ),
        ),
    ],
    ids=["top_level", "mixed"],
)
def test_top_level_overrides_are_rejected(checkpoint, hf_overrides, expected_error):
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        ModelConfig(checkpoint, hf_overrides=hf_overrides)


def test_text_config_overrides_take_effect(checkpoint):
    text_config = ModelConfig(
        checkpoint,
        hf_overrides={"text_config": {"use_index_cache": True, "index_topk_freq": 4}},
    ).hf_text_config

    # Sparse layers 3..59; every 4th one recomputes the top-k.
    assert [i for i in range(60) if _should_skip_index_topk(text_config, i)] == sorted(
        set(range(3, 60)) - set(range(3, 60, 4))
    )


@pytest.mark.parametrize(
    ("sharing", "frequency", "offset", "layer_id", "skip", "indexer_dtype"),
    [
        (*case, indexer_dtype)
        for case in [
            (False, 4, 0, 4, False),
            (True, 1, 0, 4, False),
            (True, 4, 0, 4, True),
            (True, 4, 1, 4, False),
            (True, 4, 1, 5, True),
        ]
        for indexer_dtype in ("bf16", "fp8")
    ]
    + [pytest.param(True, 4, 0, 4, True, "nvfp4", id="nvfp4-sharing")],
)
def test_index_cache_registration(
    checkpoint, dist_init, indexer_dtype, sharing, frequency, offset, layer_id, skip
):
    model_config = ModelConfig(
        checkpoint,
        dtype="bfloat16",
        max_model_len=128,
        hf_overrides={
            "text_config": {
                "hidden_size": 128,
                "num_attention_heads": 16 if indexer_dtype == "nvfp4" else 1,
                "num_key_value_heads": 1,
                "head_dim": 128,
                "index_n_heads": 1,
                "max_position_embeddings": 128,
                "use_index_cache": sharing,
                "index_topk_freq": frequency,
                "index_skip_topk_offset": offset,
            }
        },
    )
    config = model_config.hf_text_config
    topk = torch.empty((1, 2, 16), dtype=torch.int32, device="cuda")
    table = torch.empty((2, 128), dtype=torch.int32, device="cuda")
    lengths = torch.empty(2, dtype=torch.int32, device="cuda")

    def build(use_sharing):
        config.use_index_cache = use_sharing
        cache_config = CacheConfig(
            block_size=128,
            cache_dtype="nvfp4" if indexer_dtype == "nvfp4" else "auto",
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            attention_config=AttentionConfig(indexer_kv_dtype=indexer_dtype),
        )
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            layers = [
                MiniMaxM3SparseAttention(
                    config,
                    layer_id=i,
                    prefix=f"model.layers.{i}.self_attn",
                    cache_config=cache_config,
                    topk_indices_buffer=topk,
                    msa_indexer_impl_cls=(
                        MiniMaxM3IndexerMSAImpl if indexer_dtype == "fp8" else None
                    ),
                    sparse_bt_buffer=table,
                    sparse_ctx_buffer=lengths,
                )
                for i in (3, layer_id)
            ]
        return layers, vllm_config.compilation_config.static_forward_context

    baseline, _ = build(False)
    layers, registered = build(sharing)
    expected = {layer.layer_name for layer in layers}
    expected.add(f"{layers[0].layer_name}.index_cache")
    has_indexer = not skip or indexer_dtype == "nvfp4"
    if has_indexer:
        expected.add(f"{layers[1].layer_name}.index_cache")
    assert set(registered) == expected
    assert layers[0].indexer is not None
    assert layers[1].skip_index_topk == skip
    assert (layers[1].indexer is not None) == has_indexer
    for original, layer in zip(baseline, layers):
        if layer.indexer is not None:
            assert layer.indexer.index_cache.indexer_kv_dtype == indexer_dtype
        assert layer.topk_indices_buffer is topk
        assert layer.sparse_bt_buffer is table
        assert layer.sparse_ctx_buffer is lengths
        layer.load_state_dict(original.state_dict(), strict=True)


@pytest.mark.parametrize("indexer_dtype", ["bf16", "fp8", "nvfp4"])
def test_sharing_layer_reads_its_own_microbatch(
    checkpoint, dist_init, monkeypatch, indexer_dtype
):
    """A computing layer and the layers sharing its top-k use the buffers of the
    microbatch that runs them, so another microbatch cannot overwrite them
    between the two."""
    model_config = ModelConfig(
        checkpoint,
        dtype="bfloat16",
        max_model_len=128,
        hf_overrides={
            "text_config": {
                "hidden_size": 128,
                "num_attention_heads": 16 if indexer_dtype == "nvfp4" else 1,
                "num_key_value_heads": 1,
                "head_dim": 128,
                "index_n_heads": 1,
                "max_position_embeddings": 128,
                "use_index_cache": True,
                "index_topk_freq": 4,
            }
        },
    )
    cache_config = CacheConfig(
        block_size=128, cache_dtype="nvfp4" if indexer_dtype == "nvfp4" else "auto"
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        attention_config=AttentionConfig(indexer_kv_dtype=indexer_dtype),
    )
    # One copy per microbatch, as the model allocates them under DBO.
    topk = torch.empty((2, 1, 2, 16), dtype=torch.int32, device="cuda")
    table = torch.empty((2, 2, 128), dtype=torch.int32, device="cuda")
    lengths = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        computing, sharing = (
            MiniMaxM3SparseAttention(
                model_config.hf_text_config,
                layer_id=i,
                prefix=f"model.layers.{i}.self_attn",
                cache_config=cache_config,
                topk_indices_buffer=topk,
                msa_indexer_impl_cls=(
                    MiniMaxM3IndexerMSAImpl if indexer_dtype == "fp8" else None
                ),
                sparse_bt_buffer=table,
                sparse_ctx_buffer=lengths,
            )
            for i in (3, 4)
        )
    assert not computing.skip_index_topk and sharing.skip_index_topk
    indexer = computing.indexer.impl

    def check(ubatch: int) -> None:
        for layer in (computing, sharing):
            assert layer.topk_indices_buffer.data_ptr() == topk[ubatch].data_ptr()
            assert layer.sparse_bt_buffer.data_ptr() == table[ubatch].data_ptr()
            assert layer.sparse_ctx_buffer.data_ptr() == lengths[ubatch].data_ptr()
        assert indexer.topk_indices_buffer.data_ptr() == topk[ubatch].data_ptr()
        assert indexer.topk_indices_buffer.shape == (1, 2, 16)
        if indexer_dtype == "fp8":
            rows, row_lengths = indexer._table_rows(0, 2)
            assert rows.data_ptr() == table[ubatch].data_ptr()
            assert row_lengths.data_ptr() == lengths[ubatch].data_ptr()

    # Outside a microbatched step every layer uses the first copy.
    check(0)
    for ubatch in (0, 1):
        monkeypatch.setitem(
            ubatching._THREAD_ID_TO_CONTEXT, threading.get_ident(), ubatch
        )
        check(ubatch)


@pytest.fixture(params=["default", "sharing", "sharing-dbo"])
def index_cache_engine(request, tmp_path, vllm_runner, enable_pickle):
    sharing = request.param != "default"
    dbo = request.param == "sharing-dbo"
    MiniMaxM3VLConfig(
        architectures=["MiniMaxM3SparseForCausalLM"],
        text_config={
            "num_hidden_layers": 5,
            "hidden_size": 128,
            "dense_intermediate_size": 256,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 256,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_position_embeddings": 4096,
            "mlp_layer_types": ["dense"] * 5,
            "layer_types": ["full_attention"] * 3 + ["minimax_m3_sparse"] * 2,
            "index_n_heads": 1,
        },
    ).save_pretrained(tmp_path)
    overrides = {"use_index_cache": True, "index_topk_freq": 4} if sharing else {}
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        block_size=128,
        max_num_seqs=1,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        enforce_eager=True,
        enable_prefix_caching=False,
        attention_config={"indexer_kv_dtype": "bf16"},
        hf_overrides={"text_config": overrides},
        generation_config="vllm",
        enable_dbo=dbo,
    ) as runner:
        yield runner, sharing, dbo


def index_cache_registration(worker):
    context = worker.vllm_config.compilation_config.static_forward_context
    return sorted(name for name in context if name.endswith(".index_cache"))


def generate_index_cache_requests(runner):
    import math

    from vllm import SamplingParams

    outputs = []
    for offset in (0, 37):
        tokens = [3 + (i + offset) % 250 for i in range(2304)]
        result = runner.llm.generate(
            [{"prompt_token_ids": tokens}],
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=5),
            use_tqdm=False,
        )[0]
        assert result.prompt_token_ids == tokens
        output = result.outputs[0]
        assert len(output.token_ids) == 4
        assert all(0 <= token < 256 for token in output.token_ids)
        assert output.logprobs is not None and len(output.logprobs) == 4
        values = [p.logprob for row in output.logprobs for p in row.values()]
        assert all(math.isfinite(value) for value in values)
        assert len(set(values)) > 1
        outputs.append(result)
    return outputs


def topk_buffer_copies(worker):
    return tuple(worker.get_model().model.topk_indices_buffer.shape[:-3])


def test_index_cache_engine(index_cache_engine):
    runner, sharing, dbo = index_cache_engine
    generate_index_cache_requests(runner)
    # One copy of the shared selection per DBO microbatch.
    (copies,) = runner.collective_rpc(topk_buffer_copies)
    assert copies == ((2,) if dbo else ())
    (registered,) = runner.collective_rpc(index_cache_registration)
    expected = ["model.layers.3.self_attn.attn.index_cache"]
    if not sharing:
        expected.append("model.layers.4.self_attn.attn.index_cache")
    assert registered == expected
