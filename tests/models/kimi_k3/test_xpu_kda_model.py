# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU Kimi KDA layers: construction-time kernel selection, the checkpoint
layout of both gate forms, and parity of the full-rank layer with the generic
path of the NVIDIA layer it replaces on XPU."""

import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.models.kimi_k3.xpu_kda_utils import require_kda_ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")

HIDDEN_SIZE = 256
NUM_HEADS = 4
HEAD_DIM = 128
PROJ = NUM_HEADS * HEAD_DIM
BLOCK_SIZE = 64
NUM_SLOTS = 32
DTYPE = torch.bfloat16
PREFIX = "model.layers.1.self_attn"


def _vllm_config(tmp_path: Path, full_rank: bool, lower_bound=None, **kwargs):
    from vllm.config import CacheConfig, ModelConfig, SpeculativeConfig, VllmConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        vocab_size=256,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=NUM_HEADS,
        linear_attn_config={
            "kda_layers": [1, 2],
            "full_attn_layers": [],
            "num_heads": NUM_HEADS,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": full_rank,
            "gate_lower_bound": lower_bound,
        },
    ).save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype=DTYPE,
            max_model_len=1024,
        ),
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        additional_config=kwargs.get("additional_config", {}),
    )
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    vllm_config.cache_config.enable_prefix_caching = kwargs.get("prefix_caching", False)
    if kwargs.get("num_spec"):
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=kwargs["num_spec"]
        )
    return vllm_config


def _build(layer_cls, vllm_config, prefix: str = PREFIX):
    from vllm.config import set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype

    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(DTYPE),
        torch.device(current_platform.device_type),
    ):
        return layer_cls(vllm_config.model_config.hf_config, vllm_config, prefix=prefix)


def test_xpu_model_does_not_load_nvidia_kda_layer():
    code = textwrap.dedent(
        """
        import sys
        import vllm.models.kimi_k3.xpu.model, vllm.models.kimi_k3.xpu.mtp
        from vllm.models.kimi_k3.xpu import kda, linear
        assert "vllm.models.kimi_k3.nvidia.kda" not in sys.modules
        assert linear.KimiK3DeltaAttention is kda.KimiK3DeltaAttention
        assert linear.KimiLinearGatedDeltaNetAttention is (
            kda.KimiLinearGatedDeltaNetAttention
        )
        for cls in (kda.KimiK3DeltaAttention, kda.KimiLinearGatedDeltaNetAttention):
            assert not any(".nvidia." in c.__module__ for c in cls.__mro__)
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_alice_ai_uses_xpu_low_rank_layer():
    from vllm.model_executor.models import alice_ai
    from vllm.models.kimi_k3.xpu.kda import KimiLinearGatedDeltaNetAttention

    assert alice_ai._kimi_kda_layer_cls() is KimiLinearGatedDeltaNetAttention


def _layer_cls(full_rank: bool):
    from vllm.models.kimi_k3.xpu import kda

    return (
        kda.KimiK3DeltaAttention if full_rank else kda.KimiLinearGatedDeltaNetAttention
    )


# (VLLM_XPU_KDA_BACKEND, additional_config) -> per-stage backends: an explicit
# stage option wins over the env var, which wins over "auto".
BACKEND_PRECEDENCE = {
    "default": ("auto", {}, ("auto", "auto")),
    "env": ("sycl", {}, ("sycl", "sycl")),
    "explicit_auto": (
        "triton",
        {"kda_prefill_backend": "auto", "kda_decode_backend": "auto"},
        ("triton", "triton"),
    ),
    "prefill_option": ("auto", {"kda_prefill_backend": "triton"}, ("triton", "auto")),
    "decode_option": ("auto", {"kda_decode_backend": "triton"}, ("auto", "triton")),
    "auto_option_defers_to_env": (
        "sycl",
        {"kda_prefill_backend": "auto", "kda_decode_backend": "auto"},
        ("sycl", "sycl"),
    ),
    "option_agrees_with_env": (
        "triton",
        {"kda_decode_backend": "triton", "kda_spec_decode_backend": "native"},
        ("triton", "triton"),
    ),
}


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize(
    "env,additional_config,expected",
    BACKEND_PRECEDENCE.values(),
    ids=BACKEND_PRECEDENCE.keys(),
)
def test_kda_ops_selected_once_at_construction(
    tmp_path,
    monkeypatch,
    dist_init,
    full_rank,
    lower_bound,
    env,
    additional_config,
    expected,
):
    from vllm.models.kimi_k3.xpu import kda

    monkeypatch.setenv("VLLM_XPU_KDA_BACKEND", env)
    vllm_config = _vllm_config(
        tmp_path, full_rank, lower_bound, additional_config=additional_config
    )
    ops = object()
    with patch.object(kda, "get_kda_ops", return_value=ops) as get_kda_ops:
        layer = _build(_layer_cls(full_rank), vllm_config)
    get_kda_ops.assert_called_once_with(
        bounded_gate=lower_bound is not None,
        prefill_backend=expected[0],
        recurrent_backend=expected[1],
    )
    assert layer._kda_ops is ops
    if not full_rank:
        assert layer._get_kda_ops() is ops


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize(
    "additional_config",
    [
        {"kda_prefill_backend": "triton"},
        {"kda_decode_backend": "triton"},
        {"kda_prefill_backend": "triton", "kda_decode_backend": "triton"},
    ],
)
def test_backend_option_conflicts_with_env(
    tmp_path, monkeypatch, dist_init, full_rank, additional_config
):
    monkeypatch.setenv("VLLM_XPU_KDA_BACKEND", "sycl")
    vllm_config = _vllm_config(tmp_path, full_rank, additional_config=additional_config)
    with pytest.raises(ValueError, match="Conflicting XPU KDA backends"):
        _build(_layer_cls(full_rank), vllm_config)


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize(
    "key,value",
    [
        ("kda_prefill_backend", "flashkda"),
        ("kda_prefill_backend", "flashinfer"),
        ("kda_prefill_backend", "fused"),
        ("kda_prefill_backend", "sycl"),
        ("kda_decode_backend", "native"),
        ("kda_decode_backend", "flashinfer"),
        ("kda_spec_decode_backend", "flashinfer"),
    ],
)
def test_rejects_backend_options_xpu_cannot_honor(
    tmp_path, dist_init, full_rank, key, value
):
    vllm_config = _vllm_config(tmp_path, full_rank, additional_config={key: value})
    with pytest.raises(ValueError, match=f"{key}={value!r}"):
        _build(_layer_cls(full_rank), vllm_config)


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize(
    "env,additional_config",
    [
        ("triton", {}),
        ("auto", {"kda_prefill_backend": "triton"}),
        ("triton", {"kda_decode_backend": "auto"}),
    ],
)
def test_triton_prefill_rejects_bounded_gate(
    tmp_path, monkeypatch, dist_init, full_rank, env, additional_config
):
    monkeypatch.setenv("VLLM_XPU_KDA_BACKEND", env)
    vllm_config = _vllm_config(
        tmp_path, full_rank, -5.0, additional_config=additional_config
    )
    with pytest.raises(ValueError, match="bounded gate"):
        _build(_layer_cls(full_rank), vllm_config)


@pytest.mark.parametrize("full_rank", [True, False])
def test_triton_decode_accepts_bounded_gate(
    tmp_path, monkeypatch, dist_init, full_rank
):
    """The Triton recurrent kernels support the bounded gate; the prefill
    stays on SYCL."""
    require_kda_ops()
    from vllm.models.kimi_k3.xpu.ops import kda as xpu_ops

    monkeypatch.setenv("VLLM_XPU_KDA_BACKEND", "auto")
    vllm_config = _vllm_config(
        tmp_path, full_rank, -5.0, additional_config={"kda_decode_backend": "triton"}
    )
    ops = _build(_layer_cls(full_rank), vllm_config)._kda_ops
    assert ops.chunk_kda_with_fused_gate is xpu_ops.chunk_kda_with_fused_gate
    for fn in (ops.fused_recurrent_kda, ops.fused_recurrent_kda_packed_decode):
        assert fn.args == ("triton",)


@pytest.mark.parametrize("full_rank", [True, False])
def test_checkpoint_layout(tmp_path, dist_init, full_rank):
    """Shards load in the order KimiLinearModel.load_weights maps them:
    Q/K/V/G/f_a/beta (full rank) or Q/K/V/beta/f_a (low rank), then padding."""
    from vllm.models.kimi_k3.xpu import kda

    layer_cls = (
        kda.KimiK3DeltaAttention if full_rank else kda.KimiLinearGatedDeltaNetAttention
    )
    layer = _build(layer_cls, _vllm_config(tmp_path, full_rank))
    shard_rows = {"q": PROJ, "k": PROJ, "v": PROJ}
    if full_rank:
        shard_rows |= {"g": PROJ, "f_a": HEAD_DIM, "b": NUM_HEADS}
    else:
        shard_rows |= {"b": NUM_HEADS, "f_a": HEAD_DIM}
    shards = {
        name: torch.randn(rows, HIDDEN_SIZE, dtype=DTYPE)
        for name, rows in shard_rows.items()
    }
    weight = layer.in_proj_qkvgfab.weight
    # Load in reverse to also check the shard offsets.
    for shard_id, name in reversed(list(enumerate(shard_rows))):
        weight.weight_loader(weight, shards[name], shard_id)
    rows = sum(shard_rows.values())
    padding = -rows % 16 if full_rank else 0
    assert weight.shape == (rows + padding, HIDDEN_SIZE)
    expected = torch.cat([*shards.values(), torch.zeros(padding, HIDDEN_SIZE)])
    torch.testing.assert_close(weight.cpu(), expected.to(DTYPE), atol=0, rtol=0)

    convs = [torch.randn(PROJ, 1, 4) for _ in range(3)]
    conv = layer.conv1d.weight
    for shard_id, w in enumerate(convs):
        conv.weight_loader(conv, w, shard_id)
    torch.testing.assert_close(conv.cpu(), torch.cat(convs), atol=0, rtol=0)

    a_log = torch.randn(NUM_HEADS)
    for loaded in (a_log, a_log.view(1, 1, NUM_HEADS, 1)):
        layer.A_log.data.zero_()
        layer.A_log.weight_loader(layer.A_log, loaded)
        torch.testing.assert_close(layer.A_log.cpu(), a_log, atol=0, rtol=0)

    names = {n for n, _ in layer.named_parameters()}
    expected_names = {
        "in_proj_qkvgfab.weight",
        "f_b_proj.weight",
        "dt_bias",
        "conv1d.weight",
        "A_log",
        "o_norm.weight",
        "o_proj.weight",
    }
    if not full_rank:
        expected_names |= {"g_a_proj.weight", "g_b_proj.weight"}
    assert names == expected_names


@dataclass(frozen=True)
class Case:
    seq_lens: list[int]
    query_lens: list[int]
    draft_tokens: list[int] | None = None
    checkpoints: dict[int, tuple[int, int]] | None = None
    pad: int = 0


_NUM_SPEC = 2
CASES = {
    "prefill": Case([37, 100], [37, 100], pad=5),
    "chunked_prefill": Case([100, 80], [36, 80]),
    "decode": Case([40, 65, 17], [1, 1, 1], pad=3),
    "prefill_and_decode": Case([40, 90], [1, 90]),
    "spec_decode": Case([50, 30], [3, 3], draft_tokens=[2, 2]),
    # Contiguous spec / non-spec groups are sliced, interleaved ones indexed.
    "spec_decode_and_prefill": Case([20, 100], [3, 50], draft_tokens=[2, -1]),
    "interleaved_spec_decode_and_prefill": Case(
        [100, 20, 80], [50, 3, 40], draft_tokens=[-1, 2, -1]
    ),
    "spec_decode_and_decode": Case([20, 65], [3, 1], draft_tokens=[2, -1]),
    "prefix_cache_checkpoint": Case(
        [200, 128], [200, 128], checkpoints={0: (192, NUM_SLOTS - 2), 1: (64, 31)}
    ),
}


_SPEC_CASES = [name for name, case in CASES.items() if case.draft_tokens]


def _metadata(vllm_config, case: Case, layer_names: list[str]):
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
    from vllm.v1.kv_cache_interface import MambaSpec

    device = torch.device(current_platform.device_type)
    builder = KimiK3KDAMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=layer_names,
        vllm_config=vllm_config,
        device=device,
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=case.seq_lens, query_lens=case.query_lens),
        BLOCK_SIZE,
        device,
        arange_block_indices=True,
    )
    # Slot 0 is the null block; spec decode needs extra state blocks per row.
    block_table = common.block_table_tensor + 1
    num_reqs, num_extra = block_table.shape[0], builder.num_speculative_blocks
    extra = (
        block_table.max()
        + 1
        + torch.arange(
            num_reqs * num_extra, dtype=block_table.dtype, device=device
        ).view(num_reqs, num_extra)
    )
    block_table = torch.cat([block_table, extra], dim=1)
    draft_tokens = case.draft_tokens or [-1] * num_reqs
    common = common.replace(
        block_table_tensor=block_table,
        mamba_prefill_checkpoints=case.checkpoints,
        is_prefilling=torch.tensor(
            [d < 0 and q > 1 for d, q in zip(draft_tokens, case.query_lens)]
        ),
    )
    if case.checkpoints is not None:
        builder.mamba_aligned_state_indices = mamba_get_block_table_tensor(
            block_table,
            common.seq_lens,
            builder.kv_cache_spec,
            True,
            builder.num_speculative_blocks,
        )
    kwargs = {}
    if case.draft_tokens is not None:
        drafts = torch.tensor(case.draft_tokens, dtype=torch.int32)
        kwargs["num_decode_draft_tokens_cpu"] = drafts
        accepted = torch.randint(
            1,
            _NUM_SPEC + 2,
            (num_reqs,),
            generator=torch.Generator().manual_seed(1),
            dtype=torch.int32,
        )
        kwargs["num_accepted_tokens"] = torch.minimum(
            accepted, drafts.clamp(min=0) + 1
        ).to(device)
    return builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)


def _check_matches_nvidia_layer(
    tmp_path: Path, monkeypatch, case: Case, conv_layout: str, recoverssm: bool
) -> None:
    """With the Triton backend both layers run the same kernels, so outputs and
    the whole conv / recurrent caches must match exactly."""
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm.models.kimi_k3.nvidia import kda as nvidia_kda
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
    from vllm.models.kimi_k3.xpu import kda as xpu_kda
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    monkeypatch.setenv("VLLM_XPU_KDA_BACKEND", "triton")
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", conv_layout)
    mamba_utils.get_conv_state_layout.cache_clear()
    device = torch.device(current_platform.device_type)
    vllm_config = _vllm_config(
        tmp_path,
        True,
        num_spec=_NUM_SPEC if case.draft_tokens else 0,
        prefix_caching=case.checkpoints is not None,
    )
    vllm_config.cache_config.use_kda_recoverssm = recoverssm
    # The commit after sampling is not exercised here.
    monkeypatch.setattr(
        KimiK3KDAMetadataBuilder, "_get_recoverssm_context", lambda self: None
    )
    prefixes = ["model.layers.0.self_attn", PREFIX]
    torch.manual_seed(0)
    try:
        init_workspace_manager(device)
        ref = _build(nvidia_kda.KimiK3DeltaAttention, vllm_config, prefixes[0])
        layer = _build(xpu_kda.KimiK3DeltaAttention, vllm_config, prefixes[1])
        with torch.no_grad():
            for name, param in ref.named_parameters():
                if name.endswith("A_log"):
                    param.uniform_(0.0, 2.0)
                elif name.endswith("dt_bias") or "conv1d" in name:
                    param.normal_(0.0, 0.5)
                elif "o_norm" in name:
                    param.normal_(1.0, 0.1)
                else:
                    param.normal_(0.0, param.shape[-1] ** -0.5)
        layer.load_state_dict(ref.state_dict())
        if recoverssm:
            for records in (ref.recoverssm_records, layer.recoverssm_records):
                records.correction.zero_()
                records.key_gate.zero_()

        conv_shape, rec_shape = ref.get_state_shape()[:2]
        conv_dtype, rec_dtype = ref.get_state_dtype()[:2]
        assert layer.get_state_shape()[:2] == (conv_shape, rec_shape)
        assert layer.get_state_dtype()[:2] == (conv_dtype, rec_dtype)
        assert layer.get_attn_backend() is ref.get_attn_backend()
        assert (
            layer.get_cache_checkpoint_alignment()
            == ref.get_cache_checkpoint_alignment()
        )
        conv = (0.5 * torch.randn(NUM_SLOTS, *conv_shape, device=device)).to(conv_dtype)
        rec = (0.1 * torch.randn(NUM_SLOTS, *rec_shape, device=device)).to(rec_dtype)
        ref.kv_cache = (conv.clone(), rec.clone())
        layer.kv_cache = (conv.clone(), rec.clone())

        metadata = _metadata(vllm_config, case, prefixes)
        num_actual = sum(case.query_lens)
        hidden_states = torch.randn(
            num_actual + case.pad, HIDDEN_SIZE, device=device, dtype=DTYPE
        )
        positions = torch.arange(hidden_states.shape[0], device=device)
        with (
            torch.inference_mode(),
            set_forward_context(
                dict.fromkeys(prefixes, metadata),
                vllm_config,
                num_tokens=hidden_states.shape[0],
            ),
        ):
            expected = ref(hidden_states, positions)[:num_actual]
            actual = layer(hidden_states, positions)[:num_actual]
    finally:
        reset_workspace_manager()
        mamba_utils.get_conv_state_layout.cache_clear()

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(layer.kv_cache[0], ref.kv_cache[0], atol=0, rtol=0)
    torch.testing.assert_close(layer.kv_cache[1], ref.kv_cache[1], atol=0, rtol=0)
    if recoverssm:
        assert layer.recoverssm_backend == ref.recoverssm_backend == "triton"
        for name in ("correction", "key_gate"):
            torch.testing.assert_close(
                getattr(layer.recoverssm_records, name),
                getattr(ref.recoverssm_records, name),
                atol=0,
                rtol=0,
            )


@pytest.mark.parametrize("conv_layout", ["SD", "DS"])
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_full_rank_matches_nvidia_layer(
    tmp_path, monkeypatch, dist_init, case, conv_layout
):
    _check_matches_nvidia_layer(tmp_path, monkeypatch, case, conv_layout, False)


@pytest.mark.parametrize(
    "case",
    [CASES[name] for name in _SPEC_CASES],
    ids=_SPEC_CASES,
)
def test_full_rank_recoverssm_verify_matches_nvidia_layer(
    tmp_path, monkeypatch, dist_init, case
):
    """RecoverSSM verifies from the checkpoint slot and writes its records."""
    _check_matches_nvidia_layer(tmp_path, monkeypatch, case, "SD", True)


def test_no_metadata_leaves_caches_untouched(tmp_path, dist_init):
    """Profiling runs carry no attention metadata."""
    require_kda_ops()  # The bounded gate needs the SYCL prefill.
    from vllm.forward_context import set_forward_context
    from vllm.models.kimi_k3.xpu.kda import KimiK3DeltaAttention

    device = torch.device(current_platform.device_type)
    vllm_config = _vllm_config(tmp_path, True, -5.0)
    layer = _build(KimiK3DeltaAttention, vllm_config)
    conv_shape, rec_shape = layer.get_state_shape()[:2]
    conv = torch.randn(NUM_SLOTS, *conv_shape, device=device)
    rec = torch.randn(NUM_SLOTS, *rec_shape, device=device)
    layer.kv_cache = (conv.clone(), rec.clone())
    hidden_states = torch.randn(7, HIDDEN_SIZE, device=device, dtype=DTYPE)
    with (
        torch.inference_mode(),
        set_forward_context(None, vllm_config, num_tokens=7),
    ):
        out = layer(hidden_states, torch.arange(7, device=device))
    assert out.shape == (7, HIDDEN_SIZE)
    torch.testing.assert_close(layer.kv_cache[0], conv, atol=0, rtol=0)
    torch.testing.assert_close(layer.kv_cache[1], rec, atol=0, rtol=0)
