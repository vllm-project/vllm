# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect

import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import CUDAGraphMode, SpeculativeConfig
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.linear_attn import (
    BailingLinearAttentionMetadataBuilder,
    LinearAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadataBuilder
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


def _create_mamba_spec() -> MambaSpec:
    return MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )


def test_bailing_linear_attention_reports_uniform_batch_cudagraph_support():
    vllm_config = create_vllm_config(
        hf_config_override={
            "architectures": ["BailingMoeV2_5ForCausalLM"],
            "model_type": "bailing_hybrid",
        }
    )

    support = BailingLinearAttentionMetadataBuilder.get_cudagraph_support(
        vllm_config, _create_mamba_spec()
    )

    assert support == AttentionCGSupport.UNIFORM_BATCH


def test_non_bailing_linear_attention_keeps_single_token_cudagraph_support():
    vllm_config = create_vllm_config()

    support = LinearAttentionMetadataBuilder.get_cudagraph_support(
        vllm_config, _create_mamba_spec()
    )

    assert support == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE


def test_linear_attention_spec_decode_full_graph_metadata_pads_cache_slots():
    vllm_config = create_vllm_config(
        hf_config_override={
            "architectures": ["BailingMoeV2_5ForCausalLM"],
            "model_type": "bailing_hybrid",
        }
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
    )
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    vllm_config.cache_config.enable_prefix_caching = False

    builder = BailingLinearAttentionMetadataBuilder(
        kv_cache_spec=_create_mamba_spec(),
        layer_names=["model.layers.0.self_attn"],
        vllm_config=vllm_config,
        device=DEVICE,
    )

    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[20, 20, 0], query_lens=[2, 2, 0]),
        BLOCK_SIZE,
        DEVICE,
    )
    common.block_table_tensor[2].fill_(-1)

    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([1, 2, 1], dtype=torch.int32),
    )

    assert metadata.num_decodes == 3
    assert metadata.num_prefills == 0
    assert metadata.num_decode_tokens == 4
    assert metadata.state_indices_tensor_d is not None
    assert metadata.state_indices_tensor_d.shape == (3, 2)
    assert torch.equal(
        metadata.state_indices_tensor_d[2],
        torch.full((2,), PAD_SLOT_ID, dtype=torch.int32),
    )
    assert torch.equal(
        metadata.state_indices_tensor[2],
        torch.tensor(PAD_SLOT_ID, dtype=torch.int32),
    )
    assert metadata.query_start_loc_d is not None
    assert metadata.query_start_loc_d.tolist() == [0, 2, 4, 4]
    assert metadata.num_accepted_tokens is not None
    assert metadata.num_accepted_tokens.tolist() == [1, 2, 1]


def test_linear_attention_full_graph_metadata_uses_stable_decode_buffers():
    vllm_config = create_vllm_config(
        hf_config_override={
            "architectures": ["BailingMoeV2_5ForCausalLM"],
            "model_type": "bailing_hybrid",
        }
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
    )
    vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    vllm_config.cache_config.enable_prefix_caching = False

    builder = BailingLinearAttentionMetadataBuilder(
        kv_cache_spec=_create_mamba_spec(),
        layer_names=["model.layers.0.self_attn"],
        vllm_config=vllm_config,
        device=DEVICE,
    )

    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[20, 20, 0], query_lens=[2, 2, 0]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    common.block_table_tensor = torch.tensor(
        [[10, 11], [12, 13], [-1, -1]],
        dtype=torch.int32,
        device=DEVICE,
    )

    first = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.tensor([1, 2, 1], dtype=torch.int32),
    )
    assert first.state_indices_tensor_d is not None
    assert first.query_start_loc_d is not None
    assert first.num_accepted_tokens is not None
    state_ptr = first.state_indices_tensor_d.data_ptr()
    query_ptr = first.query_start_loc_d.data_ptr()
    accepted_ptr = first.num_accepted_tokens.data_ptr()

    common2 = create_common_attn_metadata(
        BatchSpec(seq_lens=[36, 0, 0], query_lens=[2, 0, 0]),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    common2.block_table_tensor = torch.tensor(
        [[20, 21], [-1, -1], [-1, -1]],
        dtype=torch.int32,
        device=DEVICE,
    )
    second = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common2,
        num_accepted_tokens=torch.tensor([2, 1, 1], dtype=torch.int32),
    )

    assert second.state_indices_tensor_d is not None
    assert second.query_start_loc_d is not None
    assert second.num_accepted_tokens is not None
    assert second.state_indices_tensor_d.data_ptr() == state_ptr
    assert second.query_start_loc_d.data_ptr() == query_ptr
    assert second.num_accepted_tokens.data_ptr() == accepted_ptr
    assert second.state_indices_tensor_d.tolist() == [
        [20, 21],
        [PAD_SLOT_ID, PAD_SLOT_ID],
        [PAD_SLOT_ID, PAD_SLOT_ID],
    ]
    assert second.query_start_loc_d.tolist() == [0, 2, 2, 2]
    assert second.num_accepted_tokens.tolist() == [2, 1, 1]


def _bailing_spec_builder() -> BailingLinearAttentionMetadataBuilder:
    vllm_config = create_vllm_config(
        hf_config_override={
            "architectures": ["BailingMoeV2_5ForCausalLM"],
            "model_type": "bailing_hybrid",
        }
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=3,
    )
    vllm_config.cache_config.enable_prefix_caching = False
    return BailingLinearAttentionMetadataBuilder(
        kv_cache_spec=_create_mamba_spec(),
        layer_names=["model.layers.0.self_attn"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _build_from_mrv2_metadata(builder, seq_lens, query_lens, is_prefilling, drafts):
    num_reqs = len(seq_lens)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens), BLOCK_SIZE, DEVICE
    ).replace(is_prefilling=torch.tensor(is_prefilling))
    mrv2_metadata = MambaHybridAttnMetadata(
        is_prefilling=torch.tensor(is_prefilling),
        num_accepted_tokens=torch.tensor([2] + [1] * (num_reqs - 1), dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor(drafts, dtype=torch.int32),
    )
    return builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        **mrv2_metadata.get_extra_attn_kwargs(builder, num_reqs=num_reqs),
    )


def test_mrv2_spec_decode_metadata_builds_verify_rows_as_decodes():
    """MRV2 forwards spec-decode metadata through `MambaHybridAttnMetadata`.
    Without it, a 1 + k token verification row is built as a prefill, which
    advances the recurrent state over rejected draft tokens."""
    builder = _bailing_spec_builder()

    metadata = _build_from_mrv2_metadata(
        builder, [64, 60], [4, 1], [False, False], [3, 0]
    )

    assert metadata.num_decodes == 2
    assert metadata.num_prefills == 0
    assert metadata.num_accepted_tokens is not None
    assert metadata.num_accepted_tokens.tolist() == [2, 1]
    assert metadata.state_indices_tensor_d is not None
    assert metadata.state_indices_tensor_d.shape == (2, 4)


def _takes_spec_decode_metadata(builder_cls: type) -> bool:
    """Whether the effective `build()` takes `num_accepted_tokens`, following
    `**kwargs` overrides that forward to a base class."""
    for cls in builder_cls.__mro__:
        if "build" not in vars(cls):
            continue
        params = inspect.signature(vars(cls)["build"]).parameters
        if "num_accepted_tokens" in params:
            return True
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
    return False


def test_spec_decode_metadata_flag_matches_every_builder():
    """MRV2 forwards spec-decode metadata only to builders that set
    `supports_spec_decode_metadata`. A builder that takes the metadata without
    the flag silently builds verification rows as prefills."""

    def subclasses(cls: type):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    builders = set(subclasses(AttentionMetadataBuilder))
    assert {
        BailingLinearAttentionMetadataBuilder,
        GDNAttentionMetadataBuilder,
        Mamba2AttentionMetadataBuilder,
        ShortConvAttentionMetadataBuilder,
    } <= builders
    mismatched = [
        builder.__qualname__
        for builder in builders
        if builder.supports_spec_decode_metadata != _takes_spec_decode_metadata(builder)
    ]
    assert not mismatched


def test_spec_decode_keeps_short_prompts_on_the_prefill_path():
    """A prompt no longer than 1 + k tokens must still build as a prefill:
    only the prefill path clears a new request's recurrent state."""
    builder = _bailing_spec_builder()

    metadata = _build_from_mrv2_metadata(
        builder, [64, 3], [4, 3], [False, True], [3, -1]
    )

    assert metadata.num_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.num_prefill_tokens == 3
