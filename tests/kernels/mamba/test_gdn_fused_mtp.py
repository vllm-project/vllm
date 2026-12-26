# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-path tests for fused Qwen3.5 GDN MTP decode, plus the GDN
prefill conv kernel."""

from __future__ import annotations

import dataclasses
import types
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_rocm()
    or (current_platform.is_cuda() and current_platform.has_device_capability(80))
):
    pytest.skip(
        reason="Fused GDN MTP decode requires ROCm or CUDA compute capability 8.0+.",
        allow_module_level=True,
    )

from tests.v1.attention.utils import (  # noqa: E402
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config  # noqa: E402
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn  # noqa: E402
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (  # noqa: E402
    ChunkGatedDeltaRule,
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (  # noqa: E402
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (  # noqa: E402
    causal_conv1d_fn,
)
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (  # noqa: E402
    gdn_prefill_conv,
    gdn_prefill_conv_supported,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E402
    fused_post_conv_prep,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (  # noqa: E402
    rmsnorm_fn,
)
from vllm.utils.torch_utils import _encode_layer_name  # noqa: E402
from vllm.v1.attention.backends.gdn_attn import (  # noqa: E402
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.kv_cache_interface import MambaSpec  # noqa: E402

NUM_SPEC = 3
SPEC_TOKENS = NUM_SPEC + 1
H = 1
HV = 8
K = 128
V = 128
CONV_KERNEL = 4
CONV_DIM = 2 * H * K + HV * V
BLOCK_SIZE = 16
PREFIX = "model.layers.0.linear_attn"
EPS = 1e-6


class _TestGatedNorm:
    def __init__(self, weight: torch.Tensor, activation: str) -> None:
        self.weight = weight
        self.bias = None
        self.eps = EPS
        self.group_size = None
        self.norm_before_gate = True
        self.activation = activation

    def __call__(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return rmsnorm_fn(
            x,
            self.weight,
            None,
            z=z,
            eps=self.eps,
            norm_before_gate=True,
            activation=self.activation,
        )


def _make_vllm_config():
    config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
        hf_config_override={"linear_key_head_dim": K},
    )
    config.additional_config = {
        "gdn_prefill_backend": "triton" if current_platform.is_rocm() else "cutedsl"
    }
    config.cache_config.enable_prefix_caching = False
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=NUM_SPEC
    )
    return config


def _build_layer(
    vllm_config,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    output_gate_activation: str,
):
    layer = types.SimpleNamespace(
        beta_scale=1.0,
        prefix=PREFIX,
        enable_packed_recurrent_decode=False,
        use_replayssm=False,
        disable_tp_for_ba_proj=False,
        tp_size=1,
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        key_dim=K,
        value_dim=HV * V,
        activation="silu",
        A_log=a_log,
        dt_bias=dt_bias,
        conv1d=types.SimpleNamespace(weight=conv_weight, bias=None),
        kv_cache=(conv_state, ssm_state),
        norm=_TestGatedNorm(norm_weight, output_gate_activation),
        layer_norm_epsilon=EPS,
        gdn_decode_kernel="cuda",
    )
    with set_current_vllm_config(vllm_config):
        layer.chunk_gated_delta_rule = ChunkGatedDeltaRule()
    layer.gdn_prefill_backend = layer.chunk_gated_delta_rule.gdn_prefill_backend
    for name in (
        "rearrange_mixed_qkv",
        "_forward_core",
        "_forward_core_decode_spec_post_conv_fused_norm",
        "_forward_core_decode_spec_fused_norm",
        "_can_use_fused_gdn_mtp_decode",
        "_rms_norm_gated_cuda",
        "_forward_core_fused_norm",
        "_forward_core_fused_norm_packed",
        "split_ba",
        "_warm_flydsl_prefill",
    ):
        setattr(
            layer,
            name,
            types.MethodType(getattr(QwenGatedDeltaNetAttention, name), layer),
        )
    return layer


@pytest.mark.parametrize(
    "num_v_heads,expected",
    [
        pytest.param(2, True, id="ratio1"),
        pytest.param(4, True, id="ratio2"),
        pytest.param(6, True, id="ratio3"),
        pytest.param(8, True, id="ratio4"),
        pytest.param(16, True, id="ratio8"),
        pytest.param(5, False, id="non-integral-ratio"),
        pytest.param(10, False, id="unsupported-ratio5"),
    ],
)
def test_fused_mtp_head_ratio_guard(num_v_heads: int, expected: bool) -> None:
    if not qwen_gdn_linear_attn.supports_fused_mtp_decode():
        pytest.skip("fused GDN decode MTP op is not built")

    layer = types.SimpleNamespace(
        beta_scale=1.0,
        num_k_heads=2,
        num_v_heads=num_v_heads,
        kv_cache=(None, torch.empty(1, dtype=torch.float32, device="cuda")),
        gdn_decode_kernel="cuda",
    )
    attn_metadata = types.SimpleNamespace(
        spec_state_indices_tensor=torch.ones(
            1, SPEC_TOKENS, dtype=torch.int32, device="cuda"
        ),
        spec_sequence_masks=object(),
        num_decodes=0,
        num_spec_decodes=1,
    )

    assert (
        QwenGatedDeltaNetAttention._can_use_fused_gdn_mtp_decode(
            cast(QwenGatedDeltaNetAttention, layer),
            cast(GDNAttentionMetadata, attn_metadata),
        )
        is expected
    )


@torch.inference_mode()
def test_fused_forward_uses_packed_entrypoint() -> None:
    """Fused mode keeps projected QKVZ and BA packed through the model op."""
    device = torch.device("cuda")
    num_tokens = 3
    hidden_states = torch.empty(num_tokens, 1, dtype=torch.bfloat16, device=device)
    mixed_qkvz = torch.randn(
        num_tokens, CONV_DIM + HV * V, dtype=torch.bfloat16, device=device
    )
    ba = torch.randn(num_tokens, 2 * HV, dtype=torch.bfloat16, device=device)
    layer = types.SimpleNamespace(
        prefix=PREFIX,
        enable_fused_gdn_spec_decode=True,
        _ba_stream=None,
        norm=types.SimpleNamespace(
            weight=torch.empty(V, dtype=torch.bfloat16, device=device)
        ),
        num_v_heads=HV,
        tp_size=1,
        head_v_dim=V,
        in_proj_qkvz=lambda _: (mixed_qkvz, None),
        in_proj_ba=lambda _: (ba, None),
        out_proj=lambda x: (x, None),
    )
    layer.forward_cuda = types.MethodType(
        QwenGatedDeltaNetAttention.forward_cuda, layer
    )

    def packed_op(
        actual_qkvz: torch.Tensor,
        actual_ba: torch.Tensor,
        output: torch.Tensor,
        *,
        layer_name: str,
    ) -> None:
        assert actual_qkvz is mixed_qkvz
        assert actual_ba is ba
        assert layer_name == _encode_layer_name(PREFIX)
        output.fill_(1)

    with (
        patch.object(
            torch.ops.vllm,
            "qwen_gdn_attention_core_fused_norm_packed",
            side_effect=packed_op,
        ) as packed_mock,
        patch.object(torch.ops.vllm, "qwen_gdn_attention_core") as triton_mock,
    ):
        output = layer.forward_cuda(hidden_states)

    packed_mock.assert_called_once()
    triton_mock.assert_not_called()
    torch.testing.assert_close(output, torch.ones_like(output))


@pytest.mark.parametrize(
    "seq_lens,query_lens,device_query_lens,draft_tokens,expected_fused_calls",
    [
        pytest.param([128], [SPEC_TOKENS], None, [NUM_SPEC], 1, id="pure-mtp"),
        pytest.param(
            [128, 128, 128],
            [3, 3, 3],
            [1, 4, 4],
            [2, 2, 2],
            1,
            id="adaptive-ragged-mtp",
        ),
        pytest.param(
            [128] * 8,
            [1] * 8,
            [4, 4, 0, 0, 0, 0, 0, 0],
            [NUM_SPEC] * 8,
            1,
            id="adaptive-padded-ragged-mtp",
        ),
        pytest.param(
            [128, 96],
            [SPEC_TOKENS, 64],
            None,
            [NUM_SPEC, -1],
            1,
            id="mixed-mtp-spec-prefix",
        ),
        pytest.param(
            [96, 128],
            [64, SPEC_TOKENS],
            None,
            [-1, NUM_SPEC],
            0,
            id="mixed-mtp-interleaved-falls-back",
        ),
        pytest.param([96], [64], None, [-1], 0, id="pure-prefill"),
        pytest.param([128], [1], None, [-1], 0, id="pure-decode"),
    ],
)
@pytest.mark.parametrize("output_gate_activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_fused_model_path_matches_reference(
    seq_lens: list[int],
    query_lens: list[int],
    device_query_lens: list[int] | None,
    draft_tokens: list[int],
    expected_fused_calls: int,
    output_gate_activation: str,
) -> None:
    """Fused MTP and its mixed/prefill/decode fallbacks match the reference."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    vllm_config = _make_vllm_config()
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=((16, 64),),
            dtypes=(torch.float16,),
        ),
        layer_names=[PREFIX],
        vllm_config=vllm_config,
        device=device,
    )
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    if device_query_lens is not None:
        # Simulate adaptive verification token reallocation
        assert sum(device_query_lens) == sum(query_lens)
        device_query_start_loc = torch.zeros(
            len(device_query_lens) + 1, dtype=torch.int32, device=device
        )
        torch.cumsum(
            torch.tensor(device_query_lens, dtype=torch.int32, device=device),
            dim=0,
            out=device_query_start_loc[1:],
        )
        common = common.replace(query_start_loc=device_query_start_loc)
    common.block_table_tensor.add_(1)
    with set_current_vllm_config(vllm_config):
        metadata = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common,
            num_accepted_tokens=torch.ones(
                batch.batch_size, dtype=torch.int32, device=device
            ),
            num_decode_draft_tokens_cpu=torch.tensor(draft_tokens, dtype=torch.int32),
        )

    state_indices = [
        indices
        for indices in (
            metadata.spec_state_indices_tensor,
            metadata.non_spec_state_indices_tensor,
        )
        if indices is not None and indices.numel() > 0
    ]
    pool_size = max(int(indices.max().item()) for indices in state_indices) + 1
    conv_state_shape, temporal_state_shape = (
        MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, H, HV, K, V, CONV_KERNEL, NUM_SPEC
        )
    )
    conv_state_seed = 0.05 * torch.randn(
        pool_size, *conv_state_shape, dtype=torch.bfloat16, device=device
    )
    ssm_state_seed = 0.01 * torch.randn(
        pool_size, *temporal_state_shape, dtype=torch.float32, device=device
    )
    a_log = 0.1 * torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = 0.1 * torch.randn(HV, device=device).to(torch.bfloat16)
    conv_weight = 0.1 * torch.randn(
        CONV_DIM, 1, CONV_KERNEL, dtype=torch.bfloat16, device=device
    )
    norm_weight = torch.randn(V, dtype=torch.float32, device=device)
    num_tokens = batch.compute_num_tokens()
    mixed_qkv = 0.1 * torch.randn(
        num_tokens, CONV_DIM, dtype=torch.bfloat16, device=device
    )
    b = 0.1 * torch.randn(num_tokens, HV, dtype=torch.bfloat16, device=device)
    a = 0.1 * torch.randn_like(b)
    output_gate = 0.1 * torch.randn(
        num_tokens, HV, V, dtype=torch.bfloat16, device=device
    )
    mixed_qkvz = torch.cat((mixed_qkv, output_gate.flatten(1)), dim=-1)
    ba = torch.cat((b, a), dim=-1)
    context = types.SimpleNamespace(attn_metadata={PREFIX: metadata})

    reference_layer = _build_layer(
        vllm_config,
        conv_state_seed.clone(),
        ssm_state_seed.clone(),
        a_log,
        dt_bias,
        conv_weight,
        norm_weight,
        output_gate_activation,
    )
    ref_context = types.SimpleNamespace(
        attn_metadata={
            PREFIX: dataclasses.replace(metadata, is_spec_prefix_contiguous=False)
        }
    )
    reference_out = torch.zeros_like(output_gate)
    with patch.object(
        qwen_gdn_linear_attn, "get_forward_context", return_value=ref_context
    ):
        reference_layer._forward_core(
            mixed_qkv=mixed_qkv.clone(),
            b=b,
            a=a,
            core_attn_out=reference_out,
        )
    reference_out = reference_layer.norm(reference_out, output_gate)

    fused_layer = _build_layer(
        vllm_config,
        conv_state_seed.clone(),
        ssm_state_seed.clone(),
        a_log,
        dt_bias,
        conv_weight,
        norm_weight,
        output_gate_activation,
    )
    context.no_compile_layers = {PREFIX: fused_layer}
    # Poison: the packed entrypoint writes every actual row, so no NaN survives.
    fused_out = torch.full_like(output_gate, torch.nan)
    fused_mock = MagicMock(wraps=qwen_gdn_linear_attn.fused_mtp_decode_impl())
    with (
        patch.object(qwen_gdn_linear_attn, "get_forward_context", return_value=context),
        patch.object(
            qwen_gdn_linear_attn, "fused_mtp_decode_impl", return_value=fused_mock
        ),
    ):
        torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
            mixed_qkvz.clone(),
            ba,
            fused_out,
            layer_name=_encode_layer_name(PREFIX),
        )

    assert fused_mock.call_count == expected_fused_calls
    torch.testing.assert_close(
        fused_layer.kv_cache[0], reference_layer.kv_cache[0], atol=0, rtol=0
    )
    torch.testing.assert_close(fused_out, reference_out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        fused_layer.kv_cache[1],
        reference_layer.kv_cache[1],
        atol=3e-2,
        rtol=3e-2,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped norm path")
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize(
    "use_replayssm,query_lens",
    [
        pytest.param(True, [SPEC_TOKENS] * 17, id="replayssm-mtp"),
        pytest.param(
            True, [SPEC_TOKENS, 64] + [SPEC_TOKENS] * 16, id="replayssm-mixed"
        ),
        pytest.param(True, [33], id="replayssm-padded-prefill"),
        pytest.param(True, [1], id="replayssm-single-token"),
        pytest.param(False, [1], id="single-token"),
        pytest.param(False, [1] * 4, id="decode"),
        pytest.param(False, [33], id="padded-prefill"),
    ],
)
@torch.inference_mode()
def test_forward_norms_strided_gate_like_per_head_rows(
    dist_init, monkeypatch, use_replayssm: bool, query_lens: list[int], activation: str
) -> None:
    """The layer's norm reads the gate in place from the QKVZ projection and
    matches the norm over `[T * H, V]` rows with a copied gate bitwise."""
    from transformers import Qwen3_5TextConfig

    from tests.config_utils import create_test_vllm_config
    from vllm.config import CacheConfig
    from vllm.third_party.flash_linear_attention.ops import layernorm_guard
    from vllm.triton_utils import triton
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(3)
    device = torch.device("cuda")
    config = Qwen3_5TextConfig(
        architectures=["Qwen3_5ForCausalLM"],
        hidden_size=64,
        num_hidden_layers=4,
        linear_num_key_heads=H,
        linear_num_value_heads=HV,
        linear_key_head_dim=K,
        linear_value_head_dim=V,
        linear_conv_kernel_dim=CONV_KERNEL,
        output_gate_type=activation,
    )
    spec_config = SpeculativeConfig(method="ngram", num_speculative_tokens=NUM_SPEC)
    vllm_config = create_test_vllm_config(
        config,
        model_config_kwargs={"dtype": "bfloat16", "max_model_len": 1024},
        cache_config=CacheConfig(
            enable_prefix_caching=False,
            use_replayssm=use_replayssm,
            mamba_ssm_cache_dtype="bfloat16",
        ),
        speculative_config=spec_config if use_replayssm else None,
        additional_config={"gdn_prefill_backend": "triton"},
    )
    with (
        set_current_vllm_config(vllm_config),
        device,
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = QwenGatedDeltaNetAttention(config, vllm_config, prefix=PREFIX)
    for param in layer.parameters():
        param.normal_(std=0.1)
    layer.norm.weight.add_(1)

    spec = layer.get_kv_cache_spec(vllm_config)
    batch = BatchSpec(seq_lens=[n + 32 for n in query_lens], query_lens=query_lens)
    common = create_common_attn_metadata(
        batch, spec.block_size, device, arange_block_indices=True
    )
    common.block_table_tensor.add_(1)
    spec_kwargs = {}
    if use_replayssm:
        drafts = [NUM_SPEC if n == SPEC_TOKENS else -1 for n in query_lens]
        spec_kwargs = {
            "num_accepted_tokens": torch.ones(
                batch.batch_size, dtype=torch.int32, device=device
            ),
            "num_decode_draft_tokens_cpu": torch.tensor(drafts, dtype=torch.int32),
        }
    with set_current_vllm_config(vllm_config):
        builder = GDNAttentionMetadataBuilder(spec, [PREFIX], vllm_config, device)
        metadata = builder.build(
            common_prefix_len=0, common_attn_metadata=common, **spec_kwargs
        )

    num_slots = common.block_table_tensor.numel() + 1
    layer.kv_cache = tuple(
        torch.zeros(num_slots, *shape, device=device, dtype=dtype)
        for shape, dtype in zip(layer.get_state_shape(), layer.get_state_dtype())
    )
    layer.kv_cache[0].normal_(std=0.05)
    layer.kv_cache[1].normal_(std=0.01)
    initial = tuple(t.clone() for t in layer.kv_cache)
    # A piecewise graph pads the projection but not the GDN metadata.
    num_tokens = triton.next_power_of_2(batch.compute_num_tokens())
    hidden = torch.randn(
        num_tokens, config.hidden_size, dtype=torch.bfloat16, device=device
    )

    projections, norm_calls, out_proj_inputs = [], [], []
    layer_norm_fwd = layernorm_guard.layer_norm_fwd

    def record_norm(x, *args, z, **kwargs):
        outputs = layer_norm_fwd(x, *args, z=z, **kwargs)
        norm_calls.append((x, z, outputs[0]))
        return outputs

    with (
        set_current_vllm_config(vllm_config),
        set_forward_context({PREFIX: metadata}, vllm_config),
    ):
        qkvz, _ = layer.in_proj_qkvz(hidden)
        ba, _ = layer.in_proj_ba(hidden)
        qkv, gate = qkvz.split([CONV_DIM, HV * V], dim=-1)
        b, a = ba.chunk(2, dim=-1)
        ref = hidden.new_zeros((num_tokens, HV, V))
        layer._forward_core(mixed_qkv=qkv, b=b, a=a, core_attn_out=ref)
        rows = ref.view(-1, V)
        ref = rmsnorm_fn(
            rows,
            layer.norm.weight,
            None,
            z=gate.reshape(rows.shape).contiguous(),
            eps=layer.norm.eps,
            norm_before_gate=layer.norm.norm_before_gate,
            activation=layer.norm.activation,
        ).view_as(ref)

        layer.kv_cache = initial
        layer.in_proj_qkvz.register_forward_hook(
            lambda module, args, output: projections.append(output[0])
        )
        layer.out_proj.register_forward_pre_hook(
            lambda module, args: out_proj_inputs.append(args[0])
        )
        monkeypatch.setattr(layernorm_guard, "layer_norm_fwd", record_norm)
        layer.forward_cuda(hidden)

    (qkvz,), ((x, z, out),), (out_proj_in,) = projections, norm_calls, out_proj_inputs
    assert z.data_ptr() == qkvz[:, CONV_DIM:].data_ptr()
    assert x.shape[0] == num_tokens
    if num_tokens > 1:
        assert z.stride(0) > HV * V
    n = metadata.num_actual_tokens
    torch.testing.assert_close(out.view_as(ref)[:n], ref[:n], atol=0, rtol=0)
    torch.testing.assert_close(out_proj_in.view_as(ref)[:n], ref[:n], atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped norm path")
@torch.inference_mode()
def test_strided_gated_norm_after_gate_matches_per_head_rows(monkeypatch) -> None:
    """Strided 3D gate with `norm_before_gate=False` matches `[T * H, V]` rows."""
    from vllm.model_executor.layers.layernorm import _fla_rms_norm_gated
    from vllm.third_party.flash_linear_attention.ops import layernorm_guard

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_tokens = 8
    qkvz = torch.randn(
        num_tokens, CONV_DIM + HV * V, dtype=torch.bfloat16, device=device
    )
    gate = qkvz[:, CONV_DIM:].view(num_tokens, HV, V)
    x = torch.randn(num_tokens, HV, V, dtype=torch.bfloat16, device=device)
    weight = torch.randn(V, dtype=torch.bfloat16, device=device) + 1.0

    seen_z = []
    layer_norm_fwd = layernorm_guard.layer_norm_fwd

    def record_norm(*args, z, **kwargs):
        seen_z.append(z)
        return layer_norm_fwd(*args, z=z, **kwargs)

    ref = rmsnorm_fn(
        x.view(-1, V),
        weight,
        None,
        z=gate.reshape(-1, V).contiguous(),
        eps=EPS,
        norm_before_gate=False,
        activation="silu",
    ).view_as(x)
    monkeypatch.setattr(layernorm_guard, "layer_norm_fwd", record_norm)
    out = _fla_rms_norm_gated(x, gate, weight, EPS, None, False, "silu")
    assert len(seen_z) == 1
    assert seen_z[0].data_ptr() == gate.data_ptr()
    assert seen_z[0].stride(0) > HV * V
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped norm path")
@torch.inference_mode()
def test_strided_gated_norm_falls_back_above_cuda_grid_y_limit() -> None:
    """Heads exceeding CUDA's grid[1] cap must fall back to `[T * H, V]` rows."""
    from vllm.model_executor.layers.layernorm import _fla_rms_norm_gated

    torch.manual_seed(0)
    device = torch.device("cuda")
    heads, dim = 65536, 16
    x = torch.randn(1, heads, dim, dtype=torch.bfloat16, device=device)
    z = torch.randn(1, heads, dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=device) + 1.0
    out = _fla_rms_norm_gated(x, z, weight, EPS, None, True, "silu")
    ref = rmsnorm_fn(
        x.view(-1, dim),
        weight,
        None,
        z=z.view(-1, dim),
        eps=EPS,
        norm_before_gate=True,
        activation="silu",
    ).view_as(x)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped norm path")
@pytest.mark.parametrize("enabled", [True, False])
@torch.inference_mode()
def test_custom_ops_select_gated_norm_kernel(monkeypatch, enabled: bool) -> None:
    """`-rms_norm_gated` keeps the gated norm off the Triton kernel."""
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.third_party.flash_linear_attention.ops import layernorm_guard

    launches = MagicMock(wraps=layernorm_guard._LAYER_NORM_FWD_KERNEL)
    monkeypatch.setattr(layernorm_guard, "_LAYER_NORM_FWD_KERNEL", launches)
    custom_ops = ["all"] if enabled else ["all", "-rms_norm_gated"]
    config = VllmConfig(compilation_config=CompilationConfig(custom_ops=custom_ops))
    with set_current_vllm_config(config):
        norm = RMSNormGated(V, norm_before_gate=True, device="cuda")
    x = torch.randn(4, HV, V, dtype=torch.bfloat16, device="cuda")
    norm(x, x)
    assert launches.call_count == enabled


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The fused GDN prefill conv is CUDA only."
)
@pytest.mark.parametrize(
    "seq_lens,query_lens,draft_tokens",
    [
        pytest.param([96, 300, 7], [64, 300, 1], [-1, -1, -1], id="pure-prefill"),
        pytest.param(
            [128, 96, 40], [SPEC_TOKENS, 64, 1], [NUM_SPEC, -1, -1], id="prefill-mtp"
        ),
    ],
)
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
@torch.inference_mode()
def test_fused_prefill_conv_matches_stock(
    seq_lens: list[int],
    query_lens: list[int],
    draft_tokens: list[int],
    beta_scale: float,
) -> None:
    """Fused prefill conv in `_forward_core` matches the stock chain, alone and
    next to MTP spec decodes."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(2)
    device = torch.device("cuda")
    vllm_config = _make_vllm_config()
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=((16, 64),),
            dtypes=(torch.float16,),
        ),
        layer_names=[PREFIX],
        vllm_config=vllm_config,
        device=device,
    )
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    common.block_table_tensor.add_(1)
    with set_current_vllm_config(vllm_config):
        metadata = builder.build(
            common_prefix_len=0,
            common_attn_metadata=common,
            num_accepted_tokens=torch.ones(
                batch.batch_size, dtype=torch.int32, device=device
            ),
            num_decode_draft_tokens_cpu=torch.tensor(draft_tokens, dtype=torch.int32),
        )
    assert metadata.num_prefills > 0 and metadata.num_decodes == 0

    pool_size = int(common.block_table_tensor.max().item()) + 1
    conv_state_shape, temporal_state_shape = (
        MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, H, HV, K, V, CONV_KERNEL, NUM_SPEC
        )
    )
    conv_state = 0.05 * torch.randn(
        pool_size,
        *conv_state_shape,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    ssm_state = 0.01 * torch.randn(
        pool_size,
        *temporal_state_shape,
        dtype=torch.float32,
        device=device,
        generator=gen,
    )
    a_log = 0.1 * torch.randn(HV, dtype=torch.float32, device=device, generator=gen)
    dt_bias = 0.1 * torch.randn(HV, device=device, generator=gen).to(torch.bfloat16)
    conv_weight = 0.1 * torch.randn(
        CONV_DIM, 1, CONV_KERNEL, dtype=torch.bfloat16, device=device, generator=gen
    )
    norm_weight = torch.randn(V, dtype=torch.float32, device=device, generator=gen)
    num_tokens = batch.compute_num_tokens()
    mixed_qkv = torch.randn(
        num_tokens, CONV_DIM, dtype=torch.bfloat16, device=device, generator=gen
    )
    b = torch.randn(num_tokens, HV, dtype=torch.bfloat16, device=device, generator=gen)
    a = torch.randn_like(b, generator=gen)

    results = []
    for fused in (False, True):
        layer = _build_layer(
            vllm_config,
            conv_state.clone(),
            ssm_state.clone(),
            a_log,
            dt_bias,
            conv_weight,
            norm_weight,
            "silu",
        )
        layer.beta_scale = beta_scale
        conv_weights = conv_weight.view(CONV_DIM, CONV_KERNEL)
        kv_conv_state = layer.kv_cache[0]
        if not is_conv_state_dim_first():
            kv_conv_state = kv_conv_state.transpose(-1, -2)
        if fused:
            # The gate must really pass, or the comparison below is vacuous.
            assert gdn_prefill_conv_supported(
                mixed_qkv, conv_weights, kv_conv_state, K, V
            )
        else:
            # A zero bias is exact and fails the fused gate: stock path.
            layer.conv1d.bias = torch.zeros(
                CONV_DIM, dtype=torch.bfloat16, device=device
            )
        out = torch.zeros(num_tokens, HV, V, dtype=torch.bfloat16, device=device)
        with set_forward_context(
            attn_metadata={PREFIX: metadata}, vllm_config=vllm_config
        ):
            layer._forward_core(
                mixed_qkv=mixed_qkv.clone(), b=b, a=a, core_attn_out=out
            )
        results.append((out, *layer.kv_cache))

    (ref_out, ref_conv, ref_ssm), (out, conv, ssm) = results
    torch.testing.assert_close(conv, ref_conv, atol=0, rtol=0)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    # The fused and stock q/k/v round differently in bf16, and the state carries
    # it: H200 sees an outlier of 2.5e-3.
    torch.testing.assert_close(ssm, ref_ssm, atol=5e-3, rtol=5e-3)


# Kernel vs the stock chain. Measured max error over this matrix (bf16,
# L <= 35008): |dq|, |dk| <= 5.9e-3, |dv| <= 6.3e-2, g rel <= 5e-5,
# beta rel <= 4e-7.
@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The fused GDN prefill conv is CUDA only."
)
@pytest.mark.parametrize(
    "seqlens,dim_first,output_g_exp,num_spec,beta_scale",
    [
        ([2, 1, 3], True, False, 3, 1.0),  # tiny multi-seq incl. a 1-token sequence
        ([5, 64, 1, 2, 33, 100], True, False, 3, 2.0),  # null-block padding
        ([4096, 3, 2047], False, True, 3, 2.0),  # multi-chunk, init, SD, g_exp
        ([1] * 300 + [70] + [2] * 40 + [129], True, False, 0, 1.0),  # >32 seqs
    ],
)
@torch.inference_mode()
def test_gdn_prefill_conv_kernel_matches_stock(
    seqlens, dim_first, output_g_exp, num_spec, beta_scale
):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(len(seqlens) * 131 + sum(seqlens))
    device = "cuda"
    H, HV, D, width = 2, 6, 128, 4
    state_len = width - 1 + num_spec
    dim = (2 * H + HV) * D
    num_tokens = sum(seqlens)
    num_seqs = len(seqlens)
    num_lines = 2 * num_seqs + 2

    # Row-strided views of wider projections, as in the layer.
    proj = torch.randn(
        num_tokens, dim + HV * D, device=device, dtype=torch.bfloat16, generator=gen
    )
    x = proj[:, :dim]
    ba = torch.randn(
        num_tokens, 2 * HV, device=device, dtype=torch.bfloat16, generator=gen
    )
    b, a = ba[:, :HV], ba[:, HV:]
    weight = (
        torch.randn(dim, width, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.5
    )
    A_log = torch.randn(HV, device=device, generator=gen)
    dt_bias = torch.randn(HV, device=device, generator=gen)
    if dim_first:  # DS: (lines, dim, state) contiguous
        state = torch.randn(num_lines, dim, state_len, device=device, generator=gen)
    else:  # SD: (lines, state, dim) storage, viewed as (lines, dim, state)
        state = torch.randn(
            num_lines, state_len, dim, device=device, generator=gen
        ).transpose(-1, -2)
    state = state.to(torch.bfloat16)

    qsl = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
    qsl[1:] = torch.tensor(seqlens, device=device).cumsum(0)
    # With > 2 sequences the last sits on the null block: nothing is written.
    lines = torch.randperm(num_lines - 1, device=device, generator=gen)[:num_seqs] + 1
    if num_seqs > 2:
        lines[-1] = NULL_BLOCK_ID
    cache_indices = lines.to(torch.int32)
    has_init = torch.rand(num_seqs, device=device, generator=gen) < 0.6
    if num_seqs > 1:
        has_init[0] = True
        has_init[1] = False

    assert gdn_prefill_conv_supported(x, weight, state, D, D)

    ref_state = state.clone()
    conv_out = causal_conv1d_fn(
        x.transpose(0, 1),
        weight,
        None,
        activation="silu",
        conv_states=ref_state,
        has_initial_state=has_init,
        cache_indices=cache_indices,
        query_start_loc=qsl,
    ).transpose(0, 1)
    ref = fused_post_conv_prep(
        conv_out,
        a,
        b,
        A_log,
        dt_bias,
        H,
        D,
        D,
        output_g_exp=output_g_exp,
        beta_scale=beta_scale,
    )
    new_state = state.clone()
    out = gdn_prefill_conv(
        x,
        weight,
        new_state,
        qsl,
        cache_indices,
        has_init,
        a,
        b,
        A_log,
        dt_bias,
        H,
        D,
        output_g_exp=output_g_exp,
        beta_scale=beta_scale,
    )

    valid = torch.ones(num_tokens, dtype=torch.bool, device=device)
    for i in range(num_seqs):
        if int(lines[i]) == NULL_BLOCK_ID:
            valid[int(qsl[i]) : int(qsl[i + 1])] = False
    for name, got, want in zip("qkvgb", out, ref):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if name in "qk":  # measured max |dq|, |dk| <= 5.9e-3 over this matrix
            torch.testing.assert_close(got[valid], want[valid], atol=0.0125, rtol=2**-7)
        elif name == "v":  # unnormalized; measured max |dv| <= 6.3e-2
            torch.testing.assert_close(got[valid], want[valid], atol=0.032, rtol=2**-7)
        else:
            torch.testing.assert_close(got[valid], want[valid], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(new_state, ref_state, atol=0, rtol=0)
