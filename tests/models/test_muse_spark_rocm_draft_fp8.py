# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online FP8 weights of the Muse Spark DSpark draft on ROCm.

`speculative_config.quantization="fp8_per_channel"` (`fc` and the decoder
linears) and `draft_lm_head_quantization="fp8"` (the draft's own lm_head and
Markov head): a tiny draft checkpoint loaded through the real loader against the
same checkpoint in BF16.
"""

import json

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PtpcOnlineLinearMethod,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from .test_muse_spark_rocm_mono import (
    DSPARK_TARGETS,
    TINY_TEXT,
    _checkpoint_config,
    requires_gfx950,
)

# The module-scoped drafts own the distributed environment.
pytestmark = [pytest.mark.skip_global_cleanup, requires_gfx950]

F8 = current_platform.fp8_dtype()

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, RANK, VOCAB = 512, 8, 2, 64, 256, 512
# The checkpoint config of Muse-Spark-Open-DSpark at a tiny width.
TINY_DSPARK = {
    "architectures": ["MuseSparkDSparkModel"],
    "model_type": "muse_spark_dspark",
    "dtype": "bfloat16",
    "draft_position_mode": "rope",
    "ffn_dim_multiplier": 2.0,
    "head_dim": HEAD_DIM,
    "hidden_size": HIDDEN,
    "layer_types": ["sliding_attention"] * 2,
    "max_position_embeddings": 4096,
    "metap": {
        "base_width": 256.0,
        "m_emb": 1.0,
        "metap_mode": "sp",
        "router_has_one_inf_dim": True,
        "use_metap": True,
        "use_metap_output_multiplier_without_metap": False,
    },
    "moe": {"is_enabled": False},
    "norm_affine": True,
    "norm_zero_centered_gamma": True,
    "num_attention_heads": HEADS,
    "num_hidden_layers": 2,
    "num_key_value_heads": KV_HEADS,
    "output_soft_cap_temp": 20.0,
    "post_norm_affine": False,
    "residual_dtype": "fp32",
    "rms_post_norm_eps": 1e-08,
    "sliding_window": 2048,
    "global_attn_cfg": [2048],
    "use_attn_o_gate": True,
    "use_attn_o_norm": True,
    "use_ffn_learnable_scales": True,
    "use_residual_gate": True,
    "use_rope": True,
    "vocab_size": VOCAB,
    "draft_vocab_size": VOCAB,
    "mask_token_id": 3,
    "pad_token_id": 3,
    "target_hidden_size": TINY_TEXT["hidden_size"],
    "target_num_hidden_layers": TINY_TEXT["num_hidden_layers"],
    "num_target_layers": len(DSPARK_TARGETS),
    "target_layer_ids": DSPARK_TARGETS,
    "markov_rank": RANK,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
    "sample_from_anchor": True,
    "block_size": 7,
    "dflash_config": {
        "causal": True,
        "mask_token_id": 3,
        "target_layer_ids": DSPARK_TARGETS,
        "use_aux_hidden_state": True,
    },
}
FP8_DRAFT = {"quantization": "fp8_per_channel", "draft_lm_head_quantization": "fp8"}


def _checkpoint_tensors() -> dict[str, torch.Tensor]:
    """The tensor names and shapes of the Muse-Spark-Open-DSpark checkpoint."""
    q, kv, ffn = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, 2 * HIDDEN
    shapes = {
        "fc.weight": (HIDDEN, TINY_TEXT["hidden_size"] * len(DSPARK_TARGETS)),
        "hidden_norm.weight": (HIDDEN,),
        "norm.weight": (HIDDEN,),
        "lm_head.weight": (VOCAB, HIDDEN),
        "markov_head.markov_w1.weight": (VOCAB, RANK),
        "markov_head.markov_w2.weight": (VOCAB, RANK),
        "confidence_head.proj.weight": (1, HIDDEN + RANK),
        "confidence_head.proj.bias": (1,),
    }
    for i in range(2):
        layer = f"layers.{i}"
        shapes |= {
            f"{layer}.add_attn.gate": (HIDDEN,),
            f"{layer}.add_ffn.gate": (HIDDEN,),
            f"{layer}.pre_ffn_norm.weight": (HIDDEN,),
            f"{layer}.post_ffn_norm.weight": (HIDDEN,),
            f"{layer}.self_attn.pre_qkv_proj_norm.weight": (HIDDEN,),
            f"{layer}.self_attn.q_proj.weight": (q, HIDDEN),
            f"{layer}.self_attn.k_proj.weight": (kv, HIDDEN),
            f"{layer}.self_attn.v_proj.weight": (kv, HIDDEN),
            f"{layer}.self_attn.o_gate_proj.weight": (q, HIDDEN),
            f"{layer}.self_attn.o_proj.weight": (HIDDEN, q),
            f"{layer}.feed_forward.gate_proj.weight": (ffn, HIDDEN),
            f"{layer}.feed_forward.up_proj.weight": (ffn, HIDDEN),
            f"{layer}.feed_forward.down_proj.weight": (HIDDEN, ffn),
        }
    gen = torch.Generator().manual_seed(0)
    tensors = {
        name: (torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16)
        for name, shape in shapes.items()
    }
    tensors["d2t"] = torch.zeros(VOCAB, dtype=torch.long)
    return tensors


def write_checkpoints(root):
    """The tiny target and draft checkpoints under `root`."""
    from safetensors.torch import save_file

    (root / "target").mkdir()
    (root / "target" / "config.json").write_text(
        json.dumps(_checkpoint_config(TINY_TEXT))
    )
    (root / "dspark").mkdir()
    (root / "dspark" / "config.json").write_text(json.dumps(TINY_DSPARK))
    save_file(_checkpoint_tensors(), str(root / "dspark" / "model.safetensors"))
    return root


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    return write_checkpoints(tmp_path_factory.mktemp("muse_spark_draft"))


def _vllm_config(checkpoints, tp: int = 1, **spec) -> VllmConfig:
    model_config = ModelConfig(
        model=str(checkpoints / "target"),
        tokenizer_mode="skip",
        dtype="bfloat16",
        max_model_len=4096,
        language_model_only=True,
        enforce_eager=True,
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp, distributed_executor_backend="mp"
    )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=SpeculativeConfig(
            model=str(checkpoints / "dspark"),
            method="dspark",
            num_speculative_tokens=7,
            attention_backend="ROCM_AITER_FA",
            target_model_config=model_config,
            target_parallel_config=parallel_config,
            **spec,
        ),
        cache_config=CacheConfig(block_size=16),
        attention_config=AttentionConfig(backend="ROCM_AITER_FA"),
    )


def _load_draft(checkpoints, tp: int = 1, **spec):
    """The draft as `load_dspark_model` builds and loads it."""
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.utils import get_draft_quant_config

    vllm_config = _vllm_config(checkpoints, tp, **spec)
    vllm_config.quant_config = get_draft_quant_config(vllm_config)
    assert vllm_config.speculative_config is not None
    draft_model_config = vllm_config.speculative_config.draft_model_config
    with set_current_vllm_config(vllm_config):
        return get_model(vllm_config=vllm_config, model_config=draft_model_config)


def _fp8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """BF16 dequantization of the online `fp8_per_channel` weight of `w`."""
    fp8_max = torch.tensor(torch.finfo(F8).max, dtype=torch.float32, device=w.device)
    scale = (w.abs().amax(-1).float() / fp8_max).clamp_min(1.0 / (fp8_max * 512))
    q = (w.float() / scale[:, None]).clamp(-fp8_max, fp8_max).to(F8)
    return (q.float() * scale[:, None]).bfloat16()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module")
def drafts(checkpoints):
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    with pytest.MonkeyPatch.context() as env:
        env.setenv("VLLM_ROCM_USE_AITER", "1")
        from vllm._aiter_ops import rocm_aiter_ops

        rocm_aiter_ops.refresh_env_variables()
        device = torch.device("cuda", 0)
        torch.accelerator.set_device_index(device)
        with set_current_vllm_config(_vllm_config(checkpoints)):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=f"file://{checkpoints / 'dist_store'}",
                backend="nccl",
            )
            ensure_model_parallel_initialized(1, 1)
            init_workspace_manager(device)
            yield _load_draft(checkpoints), _load_draft(checkpoints, **FP8_DRAFT)
        cleanup_dist_env_and_memory()


def test_draft_lm_head_shard_is_16_aligned_at_tp8(
    tmp_path, dist_init, monkeypatch
) -> None:
    """At TP8, the FP8 lm_head the draft builds for the released draft's
    vocabulary (202048 rows) gives each rank a multiple of 16 rows."""
    import vllm.model_executor.layers.vocab_parallel_embedding as vocab_parallel
    from vllm.models.muse_spark.amd import dspark

    for module in (dspark, vocab_parallel):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 8)
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "config.json").write_text(
        json.dumps(_checkpoint_config(TINY_TEXT))
    )
    (tmp_path / "dspark").mkdir()
    (tmp_path / "dspark" / "config.json").write_text(
        json.dumps(TINY_DSPARK | {"vocab_size": 202048, "draft_vocab_size": 202048})
    )
    vllm_config = _vllm_config(tmp_path, **FP8_DRAFT)
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("meta"),
    ):
        lm_head = dspark.MuseSparkDSparkForCausalLM(vllm_config=vllm_config).lm_head
    assert isinstance(lm_head.quant_method, Fp8PtpcOnlineLinearMethod)
    assert lm_head.num_embeddings_per_partition % 16 == 0


def test_draft_loads_as_fp8_per_channel(drafts) -> None:
    """Every draft linear (including the fused QKV + O-gate, loaded per shard),
    the Markov head and the lm_head hold the `fp8_per_channel` weights of the
    BF16 checkpoint, whatever layout their FP8 kernel keeps."""
    from vllm.models.muse_spark.amd.dspark import _weight_rows

    bf16, fp8 = drafts
    ref_modules = dict(bf16.named_modules())
    heads = ["lm_head", "model.markov_head.markov_w2"]
    names = heads + [
        name
        for name, module in bf16.named_modules()
        if isinstance(module, LinearBase) and "confidence_head" not in name
    ]
    for name in names:
        layer, ref = fp8.get_submodule(name), ref_modules[name]
        assert isinstance(layer.quant_method, Fp8PtpcOnlineLinearMethod), name
        assert layer.weight.dtype == F8, name
        rows = ref.weight.shape[0]
        torch.testing.assert_close(
            _weight_rows(layer, 0, rows),
            _fp8_per_channel(ref.weight),
            rtol=2**-7,
            atol=0,
            msg=name,
        )


# Relative error bounds against the BF16 draft: FP8 rounding of the weight only
# (W8A16), or of the weight and the per-token quantized activation (W8A8).
W8A16_REL, W8A8_REL = 0.03, 0.05


def test_fp8_draft_tracks_the_bf16_draft(drafts) -> None:
    """The context K/V projection, the base and Markov logits and `fc` of the FP8
    draft stay within FP8 rounding error of the BF16 draft."""
    bf16, fp8 = drafts
    # The comparison is vacuous if the FP8 draft's heads loaded as BF16.
    assert fp8.lm_head.weight.dtype == F8
    assert fp8.model.markov_head.markov_w2.weight.dtype == F8
    gen = torch.Generator(device="cuda").manual_seed(1)
    num_ctx = 9
    # The stacked context K/V weight is rebuilt from the dequantized qkv rows.
    assert fp8.model._stacked_kv_weight.shape == bf16.model._stacked_kv_weight.shape
    assert fp8.model._stacked_kv_weight.dtype == torch.bfloat16
    assert _rel(fp8.model._stacked_kv_weight, bf16.model._stacked_kv_weight) < W8A16_REL
    context = torch.randn(num_ctx, HIDDEN, generator=gen, device="cuda")
    kv = [
        model.model._project_muse_context_kv(context.to(torch.bfloat16))
        for model in (bf16, fp8)
    ]
    assert _rel(kv[1], kv[0]) < W8A16_REL

    aux = torch.randn(
        num_ctx, TINY_TEXT["hidden_size"] * len(DSPARK_TARGETS), generator=gen,
        device="cuda", dtype=torch.float32,
    )  # fmt: skip
    combined = [model.combine_hidden_states(aux) for model in (bf16, fp8)]
    assert combined[1].dtype == torch.bfloat16
    assert _rel(combined[1], combined[0]) < W8A8_REL

    hidden = torch.randn(num_ctx, HIDDEN, generator=gen, device="cuda").bfloat16()
    logits = [model.compute_draft_logits(hidden) for model in (bf16, fp8)]
    assert _rel(logits[1], logits[0]) < W8A8_REL
    markov = torch.randn(num_ctx, RANK, generator=gen, device="cuda").bfloat16()
    bias = [
        model.model.markov_head.bias(markov, model.logits_processor)
        for model in (bf16, fp8)
    ]
    assert _rel(bias[1], bias[0]) < W8A8_REL


def test_fp8_draft_keeps_its_head_when_the_target_head_is_equal(drafts) -> None:
    """Sharing the target's lm_head (equal BF16 weights) leaves the FP8 draft
    its own FP8 head, whose logits stay within FP8 error of the BF16 ones."""
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import share_target_lm_head

    bf16, fp8 = drafts
    own = fp8.lm_head
    share_target_lm_head(fp8, bf16.lm_head, "fp8")
    assert fp8.lm_head is own and own.weight.dtype == F8
    gen = torch.Generator(device="cuda").manual_seed(3)
    hidden = torch.randn(9, HIDDEN, generator=gen, device="cuda").bfloat16()
    logits = [model.compute_draft_logits(hidden) for model in (bf16, fp8)]
    assert 0 < _rel(logits[1], logits[0]) < W8A8_REL


def test_draft_layer_boundaries_track_the_unfused_layer(drafts) -> None:
    """The draft layers run the target layer's fused attention / MLP boundary (in
    the FP8 draft the MLP norm also quantizes the gate_up_proj input). It stays
    within rounding error of the unfused BF16 layer."""
    from vllm.models.muse_spark.common.layers import norm_then_gated_residual

    bf16, fp8 = drafts
    gen = torch.Generator(device="cuda").manual_seed(2)
    stream = torch.randn(9, HIDDEN, generator=gen, device="cuda")
    attn_out = torch.randn(9, HIDDEN, generator=gen, device="cuda").bfloat16()
    layer = bf16.model.layers[0]
    mid = layer.add_attn(stream=stream, branch=layer.post_attn_norm(attn_out))
    mlp = layer.feed_forward(layer.pre_ffn_norm(mid.to(torch.bfloat16)))
    ref = layer.add_ffn(stream=mid, branch=layer.post_ffn_norm(mlp))
    for model, bound in ((bf16, 2**-7), (fp8, W8A8_REL)):
        out = model.model.layers[0].after_attention(stream.clone(), attn_out)
        assert _rel(norm_then_gated_residual(out), ref) < bound


def _unfused_forward(model, positions, embeds) -> torch.Tensor:
    """The draft model's forward with each layer's pre-attention norm and
    attention as separate ops (BF16 attention input)."""
    from vllm.models.muse_spark.amd.model import norm_residual_then_norm

    dtype = model.model.default_dtype
    x = embeds.to(model.model.config.residual_dtype)
    for layer in model.model.layers:
        norm = layer.self_attn.pre_qkv_proj_norm
        if isinstance(x, torch.Tensor):
            stream, attn_in = x, norm(x, out_dtype=dtype)
        else:
            attn_in, stream = norm_residual_then_norm(x, norm, out_dtype=dtype)
        attn_out = layer.self_attn(positions=positions, hidden_states=attn_in)
        x = layer.after_attention(stream, attn_out)
    return norm_residual_then_norm(x, model.model.norm, out_dtype=dtype)[0]


def _draft_step(model, seed: int, unfused: bool = False) -> torch.Tensor:
    """The draft model's forward (or `_unfused_forward`) on two requests of 7
    query rows (random input embeddings), with random context in the draft
    layers' KV caches and real attention metadata."""
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        dense_kv_cache_views,
    )
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import bind_kv_cache

    device = torch.device("cuda", 0)
    vllm_config = model.vllm_config
    names = [layer.self_attn.attn.layer_name for layer in model.model.layers]
    spec = AttentionSpec(
        block_size=16, num_kv_heads=KV_HEADS, head_size=HEAD_DIM, dtype=torch.bfloat16
    )
    # contexts below and past the sliding window
    query_lens, seq_lens = [7, 7], [300, 2400]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        16,
        device,
        arange_block_indices=True,
    )
    builder = AiterFlashAttentionBackend.get_builder_cls()(
        spec, names, vllm_config, device
    )
    metadata = builder.build(0, common)
    num_blocks = int(common.block_table_tensor.max()) + 1
    gen = torch.Generator().manual_seed(seed)
    kv_caches = {}
    for name in names:
        raw = torch.zeros(
            num_blocks * spec.page_size_bytes, dtype=torch.int8, device=device
        )
        (view,) = dense_kv_cache_views(raw, spec, num_blocks, 1, KVCacheLayout.LBHNC)
        view.copy_(torch.randn(view.shape, generator=gen).to(device, torch.bfloat16))
        kv_caches[name] = view
    context = vllm_config.compilation_config.static_forward_context
    bind_kv_cache(kv_caches, context, [])
    positions = torch.cat(
        [torch.arange(s - q, s) for s, q in zip(seq_lens, query_lens)]
    ).to(device)
    # The draft shares the target's embedding, which the draft checkpoint lacks.
    embeds = torch.randn(sum(query_lens), HIDDEN, generator=gen).to(
        device, torch.bfloat16
    )
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(
            dict.fromkeys(names, metadata),
            vllm_config,
            num_tokens=sum(query_lens),
            slot_mapping=dict.fromkeys(names, common.slot_mapping),
        ),
    ):
        if unfused:
            return _unfused_forward(model, positions, embeds)
        return model(None, positions, embeds)


def test_fp8_draft_step_tracks_the_unfused_layers(drafts) -> None:
    """A draft step through the whole FP8 draft model (each layer's forward on
    the FP8 qkv path, with attention on a KV cache) stays within activation
    rounding error of the same layers run as separate ops."""
    from vllm.models.muse_spark.amd import fp8_dense

    _, fp8 = drafts
    assert all(
        fp8_dense.takes_fp8_input(layer.self_attn.qkv_proj)
        for layer in fp8.model.layers
    )
    fused = _draft_step(fp8, seed=5)
    ref = _draft_step(fp8, seed=5, unfused=True)
    assert _rel(fused, ref) < W8A8_REL
