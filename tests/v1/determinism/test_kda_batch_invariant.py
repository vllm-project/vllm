# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariance tests for Kimi-K3 / Kimi-K3.1 KDA linear attention."""

import atexit
import tempfile

import numpy as np
import pytest
import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.model_executor.determinism.batch_invariant import (
    enable_batch_invariant_mode,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import PAD_SLOT_ID
from vllm.models.kimi_k3.nvidia import kda_batch_invariant as kda_bi
from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.nvidia.kda_metadata import (
    KimiK3KDAAttentionBackend,
    KimiK3KDAMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_kda
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

requires_flashinfer_kda = pytest.mark.skipif(
    not has_flashinfer_batch_invariant_kda(),
    reason="Requires FlashInfer >= 0.7.6 batch-invariant KDA on SM100/SM103/SM107",
)

LAYER_PREFIX = "model.layers.0.self_attn"
NUM_HEADS = 12
HEAD_DIM = 128
HIDDEN_SIZE = 512
CONV_SIZE = 4
GATE_LOWER_BOUND = -5.0


def _make_kimi_config(
    *,
    num_heads: int = NUM_HEADS,
    head_dim: int = HEAD_DIM,
    gate_lower_bound: float | None = GATE_LOWER_BOUND,
) -> KimiLinearConfig:
    return KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=HIDDEN_SIZE,
        intermediate_size=HIDDEN_SIZE * 2,
        num_hidden_layers=1,
        num_attention_heads=num_heads,
        linear_attn_config={
            "num_heads": num_heads,
            "head_dim": head_dim,
            "short_conv_kernel_size": CONV_SIZE,
            "gate_lower_bound": gate_lower_bound,
            "use_full_rank_gate": True,
            "kda_layers": [1],
            "full_attn_layers": [],
        },
    )


_KIMI_CONFIG_TMPDIR: tempfile.TemporaryDirectory[str] | None = None


def _get_kimi_model_dir() -> str:
    global _KIMI_CONFIG_TMPDIR
    if _KIMI_CONFIG_TMPDIR is None:
        _KIMI_CONFIG_TMPDIR = tempfile.TemporaryDirectory()
        atexit.register(_KIMI_CONFIG_TMPDIR.cleanup)
        _make_kimi_config().save_pretrained(_KIMI_CONFIG_TMPDIR.name)
    return _KIMI_CONFIG_TMPDIR.name


def _configure_vllm_config(
    base_config: VllmConfig,
    *,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 16,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    additional_config: dict | None = None,
) -> VllmConfig:
    del base_config
    model_config = ModelConfig(
        model=_get_kimi_model_dir(),
        skip_tokenizer_init=True,
        dtype=torch.bfloat16,
        max_model_len=2048,
    )
    return VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(
            enable_prefix_caching=enable_prefix_caching,
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mode=cudagraph_mode,
        ),
        additional_config=additional_config or {},
    )


def _make_common_metadata(
    *,
    q_lens: list[int],
    prior_lens: list[int],
    is_prefilling: list[bool],
    conv_blocks: list[int],
    req_idx: list[int] | None,
    device: torch.device,
) -> CommonAttentionMetadata:
    num_reqs = len(q_lens)
    q_lens_t = torch.tensor(q_lens, dtype=torch.int32)
    qsl_cpu = torch.zeros(num_reqs + 1, dtype=torch.int32)
    torch.cumsum(q_lens_t, dim=0, out=qsl_cpu[1:])
    seq_lens_cpu = torch.tensor(
        [p + q for p, q in zip(prior_lens, q_lens, strict=True)], dtype=torch.int32
    )
    block_table = torch.tensor(conv_blocks, dtype=torch.int32, device=device).unsqueeze(
        1
    )
    num_actual_tokens = sum(q_lens)
    return CommonAttentionMetadata(
        query_start_loc=qsl_cpu.to(device),
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens_cpu.to(device),
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        max_query_len=max(q_lens) if q_lens else 0,
        max_seq_len=int(seq_lens_cpu.max().item()) if num_reqs else 0,
        block_table_tensor=block_table,
        slot_mapping=torch.zeros(num_actual_tokens, dtype=torch.int64, device=device),
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
        req_idx=np.array(req_idx, dtype=np.intp) if req_idx is not None else None,
    )


def _setup_layer_and_builder(
    vllm_config: VllmConfig,
    *,
    num_conv_blocks: int = 32,
    seed: int = 7,
) -> tuple[KimiK3DeltaAttention, KimiK3KDAMetadataBuilder]:
    device = torch.device("cuda")
    torch.manual_seed(seed)
    hf_config = _make_kimi_config()
    with set_default_torch_dtype(torch.bfloat16):
        layer = KimiK3DeltaAttention(
            hf_config,
            vllm_config,
            prefix=LAYER_PREFIX,
        ).to(device=device)
    for param in layer.parameters():
        if param.dtype == torch.float32:
            param.data.uniform_(-0.2, 0.2)
        else:
            param.data.normal_(0.0, 0.02)

    conv_shape = layer.get_state_shape()[0]
    conv_dtype = layer.get_state_dtype()[0]
    conv_state = torch.zeros(
        (num_conv_blocks, *conv_shape), dtype=conv_dtype, device=device
    )
    layer.kv_cache = (conv_state,)

    spec = MambaSpec(
        shapes=layer.get_state_shape(),
        dtypes=layer.get_state_dtype(),
        block_size=128,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    builder = KimiK3KDAMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=[LAYER_PREFIX],
        vllm_config=vllm_config,
        device=device,
    )
    return layer, builder


def _run_layer_step(
    layer: KimiK3DeltaAttention,
    builder: KimiK3KDAMetadataBuilder,
    vllm_config: VllmConfig,
    hidden_states: torch.Tensor,
    common: CommonAttentionMetadata,
) -> torch.Tensor:
    metadata = builder.build(0, common)
    positions = torch.zeros(
        hidden_states.size(0), dtype=torch.int64, device=hidden_states.device
    )
    with (
        torch.inference_mode(),
        set_forward_context({LAYER_PREFIX: metadata}, vllm_config),
    ):
        return layer(hidden_states, positions)


def test_backend_supports_batch_invariance_tracks_flashinfer(
    monkeypatch: pytest.MonkeyPatch,
):
    """KIMI_K3_KDA advertises batch invariance iff FlashInfer KDA is ready, while
    shared GDN_ATTN keeps False."""
    assert not GDNAttentionBackend.supports_batch_invariance()

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda_metadata.has_flashinfer_batch_invariant_kda",
        lambda: True,
    )
    assert KimiK3KDAAttentionBackend.supports_batch_invariance()

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.kda_metadata.has_flashinfer_batch_invariant_kda",
        lambda: False,
    )
    assert not KimiK3KDAAttentionBackend.supports_batch_invariance()


def test_kimi_linear_mamba_state_spec_under_batch_invariance(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under VLLM_BATCH_INVARIANT=1, KimiLinearForCausalLM allocates only conv_state
    in the Mamba page pool and omits the strided recurrent_state slot."""
    from types import SimpleNamespace

    from vllm import envs
    from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, hf_config=_make_kimi_config()
        ),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
            use_kda_recoverssm=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    assert len(KimiLinearForCausalLM.get_mamba_state_dtype_from_config(cfg)) == 2
    assert len(KimiLinearForCausalLM.get_mamba_state_shape_from_config(cfg)) == 2

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert KimiLinearForCausalLM.get_mamba_state_dtype_from_config(cfg) == (
        torch.bfloat16,
    )
    shapes = KimiLinearForCausalLM.get_mamba_state_shape_from_config(cfg)
    assert len(shapes) == 1
    assert shapes[0] == (CONV_SIZE - 1, NUM_HEADS * HEAD_DIM * 3)


def test_validate_kda_batch_invariant_rejects_unsupported_configs(
    monkeypatch: pytest.MonkeyPatch,
):
    """validate_kda_batch_invariant fails closed on unsupported configurations."""
    base_kwargs = dict(
        enable_prefix_caching=False,
        num_spec=0,
        use_recoverssm=False,
        prefill_backend="auto",
        decode_backend="auto",
        local_num_heads=12,
        head_dim=128,
        input_dtype=torch.bfloat16,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=torch.float32,
        gate_lower_bound=-5.0,
    )
    monkeypatch.setattr(kda_bi, "has_flashinfer_batch_invariant_kda", lambda: True)
    kda_bi.validate_kda_batch_invariant(**base_kwargs)

    with pytest.raises(ValueError, match="--no-enable-prefix-caching"):
        kda_bi.validate_kda_batch_invariant(
            **{**base_kwargs, "enable_prefix_caching": True}
        )
    with pytest.raises(ValueError, match="Speculative decoding"):
        kda_bi.validate_kda_batch_invariant(**{**base_kwargs, "num_spec": 1})
    with pytest.raises(ValueError, match="Speculative decoding"):
        kda_bi.validate_kda_batch_invariant(**{**base_kwargs, "use_recoverssm": True})
    with pytest.raises(ValueError, match="kda_prefill_backend"):
        kda_bi.validate_kda_batch_invariant(
            **{**base_kwargs, "prefill_backend": "triton"}
        )
    with pytest.raises(ValueError, match="kda_decode_backend"):
        kda_bi.validate_kda_batch_invariant(
            **{**base_kwargs, "decode_backend": "native"}
        )
    with pytest.raises(ValueError, match="recurrent state"):
        kda_bi.validate_kda_batch_invariant(
            **{**base_kwargs, "recurrent_state_dtype": torch.bfloat16}
        )
    with pytest.raises(ValueError, match="gate_lower_bound"):
        kda_bi.validate_kda_batch_invariant(**{**base_kwargs, "gate_lower_bound": None})
    with pytest.raises(ValueError, match="local_num_heads"):
        kda_bi.validate_kda_batch_invariant(**{**base_kwargs, "local_num_heads": 14})

    monkeypatch.setattr(kda_bi, "has_flashinfer_batch_invariant_kda", lambda: False)
    with pytest.raises(RuntimeError, match="FlashInfer >= 0.7.6"):
        kda_bi.validate_kda_batch_invariant(**base_kwargs)


@requires_flashinfer_kda
@pytest.mark.parametrize("seq_len", [1, 15, 16, 17, 48, 137])
def test_kda_layer_prefill_matches_decode_bitwise(
    default_vllm_config: VllmConfig, dist_init, seq_len: int
):
    """Single-shot prefill and token-by-token decode through KimiK3DeltaAttention
    produce bit-identical outputs across 16-token chunk boundaries."""
    enable_batch_invariant_mode()
    vllm_config = _configure_vllm_config(default_vllm_config)
    with set_current_vllm_config(vllm_config):
        layer, builder = _setup_layer_and_builder(vllm_config)
        device = torch.device("cuda")
        torch.manual_seed(100 + seq_len)
        x = torch.randn((seq_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

        out_prefill = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x,
            _make_common_metadata(
                q_lens=[seq_len],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )

        decode_outs = []
        for t in range(seq_len):
            out_t = _run_layer_step(
                layer,
                builder,
                vllm_config,
                x[t : t + 1],
                _make_common_metadata(
                    q_lens=[1],
                    prior_lens=[t],
                    is_prefilling=[t == 0],
                    conv_blocks=[2],
                    req_idx=[1],
                    device=device,
                ),
            )
            decode_outs.append(out_t)
        out_decode = torch.cat(decode_outs, dim=0)

        assert torch.equal(out_prefill, out_decode)


@requires_flashinfer_kda
def test_kda_layer_batch_size_invariance(default_vllm_config: VllmConfig, dist_init):
    """A sequence outputs the exact same bits alone or at an arbitrary position
    inside a larger batch."""
    enable_batch_invariant_mode()
    vllm_config = _configure_vllm_config(default_vllm_config, max_num_seqs=32)
    with set_current_vllm_config(vllm_config):
        layer, builder = _setup_layer_and_builder(vllm_config, num_conv_blocks=40)
        device = torch.device("cuda")
        torch.manual_seed(2025)
        prompt_len, decode_steps = 25, 10
        x_target = torch.randn(
            (prompt_len + decode_steps, HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device=device,
        )

        # Solo run (batch size 1)
        ref_parts = [
            _run_layer_step(
                layer,
                builder,
                vllm_config,
                x_target[:prompt_len],
                _make_common_metadata(
                    q_lens=[prompt_len],
                    prior_lens=[0],
                    is_prefilling=[True],
                    conv_blocks=[1],
                    req_idx=[0],
                    device=device,
                ),
            )
        ]
        for t in range(decode_steps):
            ref_parts.append(
                _run_layer_step(
                    layer,
                    builder,
                    vllm_config,
                    x_target[prompt_len + t : prompt_len + t + 1],
                    _make_common_metadata(
                        q_lens=[1],
                        prior_lens=[prompt_len + t],
                        is_prefilling=[False],
                        conv_blocks=[1],
                        req_idx=[0],
                        device=device,
                    ),
                )
            )
        ref = torch.cat(ref_parts, dim=0)

        # Batched run (target at slot 17 among 24 active sequences with varied lengths)
        batch_size = 24
        target_pos = 13
        filler_lens = [17 + (i % 19) for i in range(batch_size)]
        filler_lens[target_pos] = prompt_len
        q_chunks = [
            x_target[:prompt_len]
            if i == target_pos
            else torch.randn((L, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            for i, L in enumerate(filler_lens)
        ]
        x_batched = torch.cat(q_chunks, dim=0)
        pref_out = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_batched,
            _make_common_metadata(
                q_lens=filler_lens,
                prior_lens=[0] * batch_size,
                is_prefilling=[True] * batch_size,
                conv_blocks=[i + 2 for i in range(batch_size)],
                req_idx=[i + 1 for i in range(batch_size)],
                device=device,
            ),
        )
        t_start = sum(filler_lens[:target_pos])
        batched_parts = [pref_out[t_start : t_start + prompt_len]]

        cur_lens = list(filler_lens)
        for t in range(decode_steps):
            dec_in = torch.randn(
                (batch_size, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
            )
            dec_in[target_pos] = x_target[prompt_len + t]
            dec_out = _run_layer_step(
                layer,
                builder,
                vllm_config,
                dec_in,
                _make_common_metadata(
                    q_lens=[1] * batch_size,
                    prior_lens=cur_lens,
                    is_prefilling=[False] * batch_size,
                    conv_blocks=[i + 2 for i in range(batch_size)],
                    req_idx=[i + 1 for i in range(batch_size)],
                    device=device,
                ),
            )
            cur_lens = [c + 1 for c in cur_lens]
            batched_parts.append(dec_out[target_pos : target_pos + 1])

        assert torch.equal(torch.cat(batched_parts, dim=0), ref)


@requires_flashinfer_kda
def test_kda_layer_unaligned_chunked_prefill_and_mixed_batch(
    default_vllm_config: VllmConfig, dist_init
):
    """Unaligned chunked prefills (`5 + 17 + 33`) mixed in the same step as active
    decodes match single-shot prefill outputs bit-for-bit."""
    enable_batch_invariant_mode()
    vllm_config = _configure_vllm_config(default_vllm_config, max_num_seqs=16)
    with set_current_vllm_config(vllm_config):
        layer, builder = _setup_layer_and_builder(vllm_config)
        device = torch.device("cuda")
        torch.manual_seed(303)
        chunks = (5, 17, 33)
        total_len = sum(chunks)
        x_seq = torch.randn(
            (total_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )

        ref = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_seq,
            _make_common_metadata(
                q_lens=[total_len],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )

        # Prepare two ongoing decode sequences at non-boundary positions (open=7, 15).
        dec1 = torch.randn((7, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        dec2 = torch.randn((15, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        _run_layer_step(
            layer,
            builder,
            vllm_config,
            torch.cat([dec1, dec2], dim=0),
            _make_common_metadata(
                q_lens=[7, 15],
                prior_lens=[0, 0],
                is_prefilling=[True, True],
                conv_blocks=[2, 3],
                req_idx=[1, 2],
                device=device,
            ),
        )

        # Replay x_seq via chunked prefills (5, 17, 33) alongside decodes
        chunk_outs = []
        offset = 0
        dec_priors = [7, 15]
        for chunk_len in chunks:
            d_tok = torch.randn((2, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            p_tok = x_seq[offset : offset + chunk_len]
            mixed_out = _run_layer_step(
                layer,
                builder,
                vllm_config,
                torch.cat([d_tok, p_tok], dim=0),
                _make_common_metadata(
                    q_lens=[1, 1, chunk_len],
                    prior_lens=[dec_priors[0], dec_priors[1], offset],
                    is_prefilling=[False, False, True],
                    conv_blocks=[2, 3, 4],
                    req_idx=[1, 2, 3],
                    device=device,
                ),
            )
            dec_priors = [p + 1 for p in dec_priors]
            chunk_outs.append(mixed_out[2 : 2 + chunk_len])
            offset += chunk_len

        assert torch.equal(torch.cat(chunk_outs, dim=0), ref)


@requires_flashinfer_kda
def test_kda_layer_slot_recycling_after_short_request(
    default_vllm_config: VllmConfig, dist_init
):
    """Recycling a slot after a <16-token request resets its open rows so a new
    1-token or multi-token request produces the exact same bits as a fresh slot."""
    enable_batch_invariant_mode()
    vllm_config = _configure_vllm_config(default_vllm_config, max_num_seqs=8)
    with set_current_vllm_config(vllm_config):
        layer, builder = _setup_layer_and_builder(vllm_config)
        device = torch.device("cuda")
        torch.manual_seed(404)

        # Dirty slot (conv_block=1, req_idx=0) with a 5-token (<16) request.
        x_old = torch.randn((5, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_old,
            _make_common_metadata(
                q_lens=[5],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )

        # Fresh 1-token request on recycled slot 0 vs pristine slot 1.
        x_one = torch.randn((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        out_recycled_one = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_one,
            _make_common_metadata(
                q_lens=[1],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )
        out_fresh_one = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_one,
            _make_common_metadata(
                q_lens=[1],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[2],
                req_idx=[1],
                device=device,
            ),
        )
        assert torch.equal(out_recycled_one, out_fresh_one)

        # Dirty slot 0 again with 5 tokens, then recycle with a 23-token request.
        _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_old,
            _make_common_metadata(
                q_lens=[5],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )
        x_new = torch.randn((23, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        out_recycled = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_new,
            _make_common_metadata(
                q_lens=[23],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[1],
                req_idx=[0],
                device=device,
            ),
        )
        out_fresh = _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_new,
            _make_common_metadata(
                q_lens=[23],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[3],
                req_idx=[2],
                device=device,
            ),
        )
        assert torch.equal(out_recycled, out_fresh)


@requires_flashinfer_kda
def test_kda_layer_full_cudagraph_padded_decode(
    default_vllm_config: VllmConfig, dist_init
):
    """Full CUDA graph decode replays match eager decode bit-for-bit across
    active batch counts padded with PAD_SLOT_ID."""
    enable_batch_invariant_mode()
    vllm_config = _configure_vllm_config(
        default_vllm_config,
        max_num_seqs=16,
        cudagraph_mode=CUDAGraphMode.FULL,
    )
    with set_current_vllm_config(vllm_config):
        layer, builder = _setup_layer_and_builder(vllm_config)
        device = torch.device("cuda")
        torch.manual_seed(505)

        # Prefill 3 sequences to seed non-trivial conv + KDA open states.
        x_pref = torch.randn(
            (19 + 16 + 7, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
        _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_pref,
            _make_common_metadata(
                q_lens=[19, 16, 7],
                prior_lens=[0, 0, 0],
                is_prefilling=[True, True, True],
                conv_blocks=[1, 2, 3],
                req_idx=[0, 1, 2],
                device=device,
            ),
        )

        b_cap = 8
        assert current_platform.is_cuda()
        x_buf = torch.zeros((b_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        pos_buf = torch.zeros((b_cap,), dtype=torch.int64, device=device)
        cap_common = _make_common_metadata(
            q_lens=[1] * b_cap,
            prior_lens=[1] * b_cap,
            is_prefilling=[False] * b_cap,
            conv_blocks=list(range(4, 4 + b_cap)),
            req_idx=list(range(3, 3 + b_cap)),
            device=device,
        )
        cap_meta = builder.build(0, cap_common)
        # Warm up outside capture.
        with (
            torch.inference_mode(),
            set_forward_context({LAYER_PREFIX: cap_meta}, vllm_config),
        ):
            _ = layer(x_buf, pos_buf)

        graph = torch.cuda.CUDAGraph()
        with (
            torch.inference_mode(),
            set_forward_context({LAYER_PREFIX: cap_meta}, vllm_config),
            torch.cuda.graph(graph),
        ):
            cg_out = layer(x_buf, pos_buf)

        # Eager reference for active request 0 alone, starting after x_pref.
        dec_token = torch.randn((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        # Replay graph with only 2 active sequences + 6 padded rows (-1 / 0).
        x_buf.zero_()
        x_buf[0] = dec_token[0]
        x_buf[1].normal_(0.0, 1.0)
        cap_meta.non_spec_state_indices_tensor.copy_(
            torch.tensor([1, 2, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
        )
        assert cap_meta.bi_ssm_state_indices is not None
        cap_meta.bi_ssm_state_indices.copy_(
            torch.tensor(
                [0, 1] + [PAD_SLOT_ID] * (b_cap - 2), dtype=torch.int32, device=device
            )
        )
        graph.replay()
        out_after_cg = cg_out[0:1].clone()
        assert not torch.isnan(cg_out).any()

        # Verify padded slot 0 of another fresh request wasn't corrupted and
        # running the same decode token on a fresh identical sequence matches.
        _run_layer_step(
            layer,
            builder,
            vllm_config,
            x_pref[:19],
            _make_common_metadata(
                q_lens=[19],
                prior_lens=[0],
                is_prefilling=[True],
                conv_blocks=[15],
                req_idx=[14],
                device=device,
            ),
        )
        out_eager_ref = _run_layer_step(
            layer,
            builder,
            vllm_config,
            dec_token,
            _make_common_metadata(
                q_lens=[1],
                prior_lens=[19],
                is_prefilling=[False],
                conv_blocks=[15],
                req_idx=[14],
                device=device,
            ),
        )
        assert torch.equal(out_after_cg, out_eager_ref)
