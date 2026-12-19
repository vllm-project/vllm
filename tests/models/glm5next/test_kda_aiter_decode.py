# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA draft-verify rows: AITER's fused decode against Triton."""

from math import prod

import pytest
import torch
from transformers import Glm5NextTextConfig

from tests.v1.attention.utils import create_vllm_config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

if not current_platform.is_rocm():
    pytest.skip("AITER KDA decode is ROCm-only", allow_module_level=True)

pytestmark = pytest.mark.usefixtures("dist_init")

HIDDEN = 256
NUM_SLOTS = 40
NUM_SPEC = 3
PREFIX = "model.layers.0.self_attn"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("glm5next")
    config = Glm5NextTextConfig(
        hidden_size=HIDDEN, num_hidden_layers=1, layer_types=["linear_attention"]
    )
    config.architectures = ["Glm5NextForCausalLM"]
    config.save_pretrained(path)
    return str(path)


@pytest.fixture(autouse=True)
def aiter_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    if not rocm_aiter_ops.is_kda_gluon_decode_available():
        pytest.skip("AITER has no Gluon KDA decode kernel for this GPU")
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _make_layer(
    model_dir: str,
    num_heads: int,
    decode: str,
    state_dtype: torch.dtype = torch.float32,
    num_spec: int = NUM_SPEC,
    page_pad: int = 0,
) -> tuple[Glm5NextLinearAttention, VllmConfig]:
    """A layer with seeded weights and caches; `page_pad` widens each state page."""
    vllm_config = create_vllm_config(
        model_name=model_dir,
        dtype=torch.bfloat16,
        hf_config_override={"linear_num_heads": num_heads},
    )
    vllm_config.cache_config.mamba_ssm_cache_dtype = (
        "float32" if state_dtype == torch.float32 else "bfloat16"
    )
    vllm_config.additional_config = {"kda_decode_backend": decode}
    if num_spec:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = Glm5NextLinearAttention(
            vllm_config.model_config.hf_text_config, vllm_config, PREFIX
        )

    g = torch.Generator(device="cuda").manual_seed(0)
    for param in layer.parameters():
        weight = torch.randn(param.shape, device="cuda", generator=g)
        default_weight_loader(param, weight / param.shape[-1] ** 0.5)
    heads = torch.linspace(1, 16, layer.local_num_heads, device="cuda")
    default_weight_loader(layer.A_log, heads.log().view_as(layer.A_log))
    layer.o_norm.weight.data.add_(1)
    layer.process_weights_after_loading()

    shapes, dtypes = layer.get_state_shape(), layer.get_state_dtype()
    page_bytes = sum(prod(s) * d.itemsize for s, d in zip(shapes, dtypes))
    layer.bind_kv_cache(
        torch.zeros(
            NUM_SLOTS, 1, 1, page_bytes + page_pad, dtype=torch.int8, device="cuda"
        )
    )
    for cache, scale in zip(layer.kv_cache, (1.0, 0.2)):
        cache.copy_(scale * torch.randn(cache.shape, device="cuda", generator=g))
    return layer, vllm_config


def _spec_metadata(accepted: list[int], slots: list[list[int]]) -> GDNAttentionMetadata:
    """A step of draft-verify rows only, 1 + NUM_SPEC tokens each."""
    T = 1 + NUM_SPEC
    n = len(accepted)
    return GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=n,
        num_spec_decode_tokens=T * n,
        num_actual_tokens=T * n,
        spec_query_start_loc=torch.arange(
            0, T * n + 1, T, dtype=torch.int32, device="cuda"
        ),
        spec_state_indices_tensor=torch.tensor(slots, dtype=torch.int32, device="cuda"),
        spec_sequence_masks=torch.ones(n, dtype=torch.bool, device="cuda"),
        spec_token_indx=torch.arange(T * n, device="cuda"),
        non_spec_token_indx=torch.empty(0, dtype=torch.long, device="cuda"),
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32, device="cuda"),
    )


def _forward(layer, vllm_config, meta, hidden) -> torch.Tensor:
    positions = torch.arange(hidden.size(0), device="cuda")
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context({PREFIX: meta}, vllm_config),
    ):
        return layer(hidden, positions)


def _hidden(num_tokens: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(num_tokens, HIDDEN, device="cuda", generator=g).bfloat16()


@torch.inference_mode()
def test_backend_selection(model_dir):
    """`auto` picks AITER for fp32-state draft-verify rows only."""
    assert _make_layer(model_dir, 8, "auto")[0].kda_decode_backend == "aiter"
    assert _make_layer(model_dir, 8, "triton")[0].kda_decode_backend == "triton"
    layer, _ = _make_layer(model_dir, 8, "auto", state_dtype=torch.bfloat16)
    assert layer.kda_decode_backend == "triton"
    assert _make_layer(model_dir, 8, "auto", num_spec=0)[0].kda_decode_backend == (
        "triton"
    )


@pytest.mark.parametrize("num_heads", [8, 16])
@torch.inference_mode()
def test_spec_steps_match_triton(model_dir, num_heads):
    """Verify steps with mixed acceptance and a null row match Triton."""
    aiter = _make_layer(model_dir, num_heads, "auto")
    triton = _make_layer(model_dir, num_heads, "triton")
    assert aiter[0].kv_cache[1].stride(0) % aiter[0].head_dim == 0
    before = [cache.clone() for cache in aiter[0].kv_cache]
    slots = [[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0], [9, 10, 11, 12]]
    live = torch.tensor([s[0] > 0 for s in slots]).repeat_interleave(1 + NUM_SPEC)
    used = {s for row in slots for s in row}
    for step, accepted in enumerate([[1, 1, 1, 1], [4, 2, 1, 3], [2, 4, 1, 1]]):
        meta = _spec_metadata(accepted, slots)
        hidden = _hidden(meta.num_actual_tokens, seed=step)
        out_t = _forward(*triton, meta, hidden)
        out_a = _forward(*aiter, meta, hidden)
        torch.testing.assert_close(out_a[live], out_t[live], atol=3e-2, rtol=3e-2)
        (conv_t, state_t), (conv_a, state_a) = triton[0].kv_cache, aiter[0].kv_cache
        torch.testing.assert_close(conv_a[1:], conv_t[1:], atol=0, rtol=0)
        # Triton rounds the conv output to bf16; AITER keeps it in fp32.
        torch.testing.assert_close(state_a[1:], state_t[1:], atol=2e-2, rtol=2e-2)
    untouched = [s for s in range(1, NUM_SLOTS) if s not in used]
    for cache, original in zip(aiter[0].kv_cache, before):
        torch.testing.assert_close(
            cache[untouched], original[untouched], atol=0, rtol=0
        )


@torch.inference_mode()
def test_unaligned_state_stride_keeps_triton(model_dir):
    """Unaligned state slots keep the Triton path and its output."""
    aiter = _make_layer(model_dir, 8, "auto", page_pad=256)
    triton = _make_layer(model_dir, 8, "triton", page_pad=256)
    assert aiter[0].kv_cache[1].stride(0) % aiter[0].head_dim
    meta = _spec_metadata([2, 3], [[1, 2, 3, 4], [5, 6, 7, 8]])
    hidden = _hidden(meta.num_actual_tokens, seed=7)
    out_t = _forward(*triton, meta, hidden)
    out_a = _forward(*aiter, meta, hidden)
    torch.testing.assert_close(out_a, out_t, atol=0, rtol=0)
    for got, ref in zip(aiter[0].kv_cache, triton[0].kv_cache):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
