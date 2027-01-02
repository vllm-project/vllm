# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The chunk schedule of AITER's HIP prefill conv (`kda_prefill_conv` aiter) is
built once per step in the ROCm metadata builder, over the non-spec rows and
only for steps that reach the conv's minimum size."""

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
    register_mamba_layers,
)
from vllm.config import set_current_vllm_config
from vllm.models.glm5next.amd.kda_metadata import (
    Glm5NextROCmKDABackend,
    Glm5NextROCmKDAMetadataBuilder,
)
from vllm.models.glm5next.common.kda import (
    AITER_CONV1D_BLOCK_M,
    AITER_CONV1D_MIN_TOKENS,
    Glm5NextLinearAttention,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="The ROCm KDA metadata builder",
)

BLOCK_SIZE = 64


class _StubSpeculativeConfig:
    prefill_skip_draft_verification = False
    method = "mtp"
    max_num_new_slots_for_drafting = 0
    enable_adaptive_verification = False

    def __init__(self, num_speculative_tokens: int) -> None:
        self.num_speculative_tokens = num_speculative_tokens


def _builder(num_spec: int = 0) -> Glm5NextROCmKDAMetadataBuilder:
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=BLOCK_SIZE
    )
    if num_spec:
        vllm_config.speculative_config = _StubSpeculativeConfig(num_spec)
    register_mamba_layers(vllm_config, ["layer.0"], None)
    return Glm5NextROCmKDAMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=torch.device("cuda"),
    )


def _expected(query_lens: list[int]) -> tuple[list[int], list[int]]:
    """(sequence, chunk) of every `AITER_CONV1D_BLOCK_M`-token chunk."""
    chunks = [
        (seq, chunk)
        for seq, length in enumerate(query_lens)
        for chunk in range(-(-length // AITER_CONV1D_BLOCK_M))
    ]
    return [s for s, _ in chunks], [c for _, c in chunks]


def _build(query_lens: list[int], num_spec: int = 0, **kwargs):
    batch = BatchSpec(seq_lens=list(query_lens), query_lens=list(query_lens))
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, torch.device("cuda"), arange_block_indices=True
    )
    return _builder(num_spec).build(0, common, **kwargs)


@pytest.mark.parametrize(
    "query_lens",
    [
        [AITER_CONV1D_MIN_TOKENS],
        [1, 1, 3000, 1500],
        [33, AITER_CONV1D_MIN_TOKENS - 33],
        [32768 + 5, 64],
    ],
)
def test_step_at_or_above_min_tokens_gets_the_schedule(query_lens):
    metadata = _build(query_lens)
    entry = metadata.nums_dict[AITER_CONV1D_BLOCK_M]
    batch_ptr, chunk = _expected(query_lens)
    assert entry["tot"] == len(batch_ptr)
    assert entry["batch_ptr"].tolist() == batch_ptr
    assert entry["token_chunk_offset_ptr"].tolist() == chunk
    # vLLM's own 8-token schedule stays.
    assert 8 in metadata.nums_dict


@pytest.mark.parametrize(
    "query_lens", [[AITER_CONV1D_MIN_TOKENS - 1], [1, 1, 2000, 2000, 90]]
)
def test_short_step_gets_no_schedule(query_lens):
    metadata = _build(query_lens)
    assert AITER_CONV1D_BLOCK_M not in metadata.nums_dict


def test_decode_only_step_gets_no_schedule():
    assert _build([1, 1, 1]).nums_dict is None


def test_schedule_covers_the_non_spec_rows_only():
    """Spec-decode rows are not in the non-spec batch the conv runs over."""
    num_spec = 2
    query_lens = [num_spec + 1, num_spec + 1, 3000, 1500]
    metadata = _build(
        query_lens,
        num_spec=num_spec,
        num_accepted_tokens=torch.ones(4, dtype=torch.int32, device="cuda"),
        num_decode_draft_tokens_cpu=torch.tensor([num_spec, num_spec, -1, -1]),
    )
    assert metadata.num_spec_decodes == 2
    entry = metadata.nums_dict[AITER_CONV1D_BLOCK_M]
    batch_ptr, chunk = _expected([3000, 1500])
    assert entry["batch_ptr"].tolist() == batch_ptr
    assert entry["token_chunk_offset_ptr"].tolist() == chunk


@pytest.fixture(scope="module")
def glm5next_model_dir(tmp_path_factory) -> str:
    """A one-layer GLM-5.3-Flash config, as test_kda_flashinfer.py builds it."""
    from transformers import Glm5NextTextConfig

    path = tmp_path_factory.mktemp("glm5next")
    config = Glm5NextTextConfig(
        hidden_size=256, num_hidden_layers=1, layer_types=["linear_attention"]
    )
    config.architectures = ["Glm5NextForCausalLM"]
    config.save_pretrained(path)
    return str(path)


@pytest.mark.usefixtures("dist_init", "workspace_init")
@pytest.mark.parametrize("conv", ["auto", "aiter", "causal_conv1d"])
@torch.inference_mode()
def test_constructed_layer_follows_the_prefill_conv_selector(
    glm5next_model_dir, monkeypatch, conv
):
    """`auto` and `aiter` take AITER's conv, with its weight copy and its
    metadata builder; `causal_conv1d` pins vLLM's kernel and the shared one."""
    from vllm._aiter_ops import rocm_aiter_ops

    # VLLM_ROCM_USE_AITER is read at import, and CI does not set it.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_causal_conv1d_prefill_available():
        pytest.skip("requires gfx950 and AITER's HIP prefill conv")

    vllm_config = create_vllm_config(
        model_name=glm5next_model_dir,
        dtype=torch.bfloat16,
        hf_config_override={"linear_num_heads": 16},
    )
    vllm_config.additional_config = {
        "kda_decode_backend": "triton",
        "kda_prefill_backend": "triton",
        "kda_prefill_conv": conv,
    }
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = Glm5NextLinearAttention(
            vllm_config.model_config.hf_text_config, vllm_config, "model.layers.0.kda"
        )
    pinned = conv == "causal_conv1d"
    assert layer.kda_prefill_conv == ("causal_conv1d" if pinned else "aiter")
    assert (layer.aiter_conv1d_weight is None) == pinned
    backend = layer.get_attn_backend()
    assert (backend is Glm5NextROCmKDABackend) != pinned
    if not pinned:
        assert backend.get_builder_cls() is Glm5NextROCmKDAMetadataBuilder
