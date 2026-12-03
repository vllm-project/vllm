# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariance tests for Kimi-K3 / Kimi-K3.1 KDA linear attention."""

import atexit
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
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
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM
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
_KIMI_CONFIG_TMPDIR: tempfile.TemporaryDirectory[str] | None = None


def _make_kimi_config() -> KimiLinearConfig:
    return KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        hidden_size=HIDDEN_SIZE,
        intermediate_size=HIDDEN_SIZE * 2,
        num_hidden_layers=1,
        num_attention_heads=NUM_HEADS,
        linear_attn_config={
            "num_heads": NUM_HEADS,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": CONV_SIZE,
            "gate_lower_bound": GATE_LOWER_BOUND,
            "use_full_rank_gate": True,
            "kda_layers": [1],
            "full_attn_layers": [],
        },
    )


def _get_kimi_model_dir() -> str:
    global _KIMI_CONFIG_TMPDIR
    if _KIMI_CONFIG_TMPDIR is None:
        _KIMI_CONFIG_TMPDIR = tempfile.TemporaryDirectory()
        atexit.register(_KIMI_CONFIG_TMPDIR.cleanup)
        _make_kimi_config().save_pretrained(_KIMI_CONFIG_TMPDIR.name)
    return _KIMI_CONFIG_TMPDIR.name


@dataclass
class _KDAHarness:
    vllm_config: VllmConfig
    layer: KimiK3DeltaAttention
    builder: KimiK3KDAMetadataBuilder
    device: torch.device

    def randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.bfloat16, device=self.device)

    def common(
        self,
        q_lens: list[int],
        prior_lens: list[int],
        conv_blocks: list[int],
        req_idx: list[int],
        *,
        is_prefilling: list[bool] | None = None,
    ) -> CommonAttentionMetadata:
        num_reqs = len(q_lens)
        qsl_cpu = torch.zeros(num_reqs + 1, dtype=torch.int32)
        torch.cumsum(torch.tensor(q_lens, dtype=torch.int32), dim=0, out=qsl_cpu[1:])
        seq_lens_cpu = torch.tensor(
            [p + q for p, q in zip(prior_lens, q_lens, strict=True)],
            dtype=torch.int32,
        )
        pref_flags = (
            is_prefilling
            if is_prefilling is not None
            else [q > 1 or p == 0 for q, p in zip(q_lens, prior_lens, strict=True)]
        )
        num_tokens = sum(q_lens)
        return CommonAttentionMetadata(
            query_start_loc=qsl_cpu.to(self.device),
            query_start_loc_cpu=qsl_cpu,
            seq_lens=seq_lens_cpu.to(self.device),
            seq_lens_cpu_upper_bound=seq_lens_cpu,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max(q_lens, default=0),
            max_seq_len=int(seq_lens_cpu.max().item()) if num_reqs else 0,
            block_table_tensor=torch.tensor(
                conv_blocks, dtype=torch.int32, device=self.device
            ).unsqueeze(1),
            slot_mapping=torch.zeros(num_tokens, dtype=torch.int64, device=self.device),
            is_prefilling=torch.tensor(pref_flags, dtype=torch.bool),
            req_idx=np.array(req_idx, dtype=np.intp),
        )

    def step(
        self,
        hidden_states: torch.Tensor,
        q_lens: list[int],
        prior_lens: list[int],
        conv_blocks: list[int],
        req_idx: list[int],
        *,
        is_prefilling: list[bool] | None = None,
    ) -> torch.Tensor:
        common = self.common(
            q_lens, prior_lens, conv_blocks, req_idx, is_prefilling=is_prefilling
        )
        metadata = self.builder.build(0, common)
        positions = torch.zeros(
            hidden_states.size(0), dtype=torch.int64, device=self.device
        )
        with (
            torch.inference_mode(),
            set_forward_context({LAYER_PREFIX: metadata}, self.vllm_config),
        ):
            return self.layer(hidden_states, positions)

    def prefill_one(self, x: torch.Tensor, slot: int) -> torch.Tensor:
        return self.step(x, [x.size(0)], [0], [slot + 1], [slot], is_prefilling=[True])


@contextmanager
def _kda_harness(
    *,
    max_num_seqs: int = 16,
    num_conv_blocks: int = 32,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    seed: int = 7,
) -> Iterator[_KDAHarness]:
    enable_batch_invariant_mode()
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=_get_kimi_model_dir(),
            skip_tokenizer_init=True,
            dtype=torch.bfloat16,
            max_model_len=2048,
        ),
        cache_config=CacheConfig(enable_prefix_caching=False),
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(cudagraph_mode=cudagraph_mode),
    )
    device = torch.device("cuda")
    torch.manual_seed(seed)
    with set_current_vllm_config(vllm_config):
        with set_default_torch_dtype(torch.bfloat16), device:
            layer = KimiK3DeltaAttention(
                _make_kimi_config(), vllm_config, prefix=LAYER_PREFIX
            )
        for param in layer.parameters():
            if param.dtype == torch.float32:
                param.data.uniform_(-0.2, 0.2)
            else:
                param.data.normal_(0.0, 0.02)

        layer.kv_cache = (
            torch.zeros(
                (num_conv_blocks, *layer.get_state_shape()[0]),
                dtype=layer.get_state_dtype()[0],
                device=device,
            ),
        )
        builder = KimiK3KDAMetadataBuilder(
            kv_cache_spec=MambaSpec(
                shapes=layer.get_state_shape(),
                dtypes=layer.get_state_dtype(),
                block_size=128,
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            ),
            layer_names=[LAYER_PREFIX],
            vllm_config=vllm_config,
            device=device,
        )
        yield _KDAHarness(vllm_config, layer, builder, device)


def test_backend_supports_batch_invariance_tracks_flashinfer(
    monkeypatch: pytest.MonkeyPatch,
):
    """KIMI_K3_KDA tracks FlashInfer readiness while shared GDN_ATTN stays False."""
    from vllm.models.kimi_k3.nvidia import kda_metadata

    assert not GDNAttentionBackend.supports_batch_invariance()
    monkeypatch.setattr(
        kda_metadata, "has_flashinfer_batch_invariant_kda", lambda: True
    )
    assert KimiK3KDAAttentionBackend.supports_batch_invariance()
    monkeypatch.setattr(
        kda_metadata, "has_flashinfer_batch_invariant_kda", lambda: False
    )
    assert not KimiK3KDAAttentionBackend.supports_batch_invariance()


def test_kimi_linear_mamba_state_spec_under_batch_invariance(
    monkeypatch: pytest.MonkeyPatch,
):
    """Under VLLM_BATCH_INVARIANT=1, KimiLinearForCausalLM allocates only conv_state."""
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
    assert KimiLinearForCausalLM.get_mamba_state_shape_from_config(cfg) == (
        (CONV_SIZE - 1, NUM_HEADS * HEAD_DIM * 3),
    )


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

    invalid_cases = [
        ({"enable_prefix_caching": True}, "--no-enable-prefix-caching"),
        ({"num_spec": 1}, "Speculative decoding"),
        ({"use_recoverssm": True}, "Speculative decoding"),
        ({"prefill_backend": "triton"}, "kda_prefill_backend"),
        ({"decode_backend": "native"}, "kda_decode_backend"),
        ({"recurrent_state_dtype": torch.bfloat16}, "recurrent state"),
        ({"gate_lower_bound": None}, "gate_lower_bound"),
        ({"local_num_heads": 14}, "local_num_heads"),
    ]
    for overrides, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            kda_bi.validate_kda_batch_invariant(**{**base_kwargs, **overrides})

    monkeypatch.setattr(kda_bi, "has_flashinfer_batch_invariant_kda", lambda: False)
    with pytest.raises(RuntimeError, match="FlashInfer >= 0.7.6"):
        kda_bi.validate_kda_batch_invariant(**base_kwargs)


@requires_flashinfer_kda
@pytest.mark.parametrize("seq_len", [1, 15, 16, 17, 48, 137])
def test_kda_layer_prefill_matches_decode_bitwise(
    default_vllm_config: VllmConfig, dist_init, seq_len: int
):
    """Single-shot prefill and token-by-token decode produce bit-identical bits."""
    del default_vllm_config
    with _kda_harness() as h:
        torch.manual_seed(100 + seq_len)
        x = h.randn(seq_len, HIDDEN_SIZE)
        out_prefill = h.prefill_one(x, slot=0)
        out_decode = torch.cat(
            [
                h.step(
                    x[t : t + 1],
                    [1],
                    [t],
                    [2],
                    [1],
                    is_prefilling=[t == 0],
                )
                for t in range(seq_len)
            ],
            dim=0,
        )
        assert torch.equal(out_prefill, out_decode)


@requires_flashinfer_kda
def test_kda_layer_batch_size_invariance(default_vllm_config: VllmConfig, dist_init):
    """A sequence outputs the exact same bits alone or inside a 24-seq batch."""
    del default_vllm_config
    with _kda_harness(max_num_seqs=32, num_conv_blocks=40) as h:
        torch.manual_seed(2025)
        prompt_len, decode_steps = 25, 10
        x_target = h.randn(prompt_len + decode_steps, HIDDEN_SIZE)

        ref_parts = [h.prefill_one(x_target[:prompt_len], slot=0)]
        for t in range(decode_steps):
            ref_parts.append(
                h.step(
                    x_target[prompt_len + t : prompt_len + t + 1],
                    [1],
                    [prompt_len + t],
                    [1],
                    [0],
                    is_prefilling=[False],
                )
            )
        ref = torch.cat(ref_parts, dim=0)

        batch_size, target_pos = 24, 13
        filler_lens = [17 + (i % 19) for i in range(batch_size)]
        filler_lens[target_pos] = prompt_len
        x_batched = torch.cat(
            [
                x_target[:prompt_len]
                if i == target_pos
                else h.randn(length, HIDDEN_SIZE)
                for i, length in enumerate(filler_lens)
            ],
            dim=0,
        )
        slots = [i + 1 for i in range(batch_size)]
        blocks = [i + 2 for i in range(batch_size)]
        pref_out = h.step(
            x_batched,
            filler_lens,
            [0] * batch_size,
            blocks,
            slots,
            is_prefilling=[True] * batch_size,
        )
        t_start = sum(filler_lens[:target_pos])
        batched_parts = [pref_out[t_start : t_start + prompt_len]]

        cur_lens = list(filler_lens)
        for t in range(decode_steps):
            dec_in = h.randn(batch_size, HIDDEN_SIZE)
            dec_in[target_pos] = x_target[prompt_len + t]
            dec_out = h.step(
                dec_in,
                [1] * batch_size,
                cur_lens,
                blocks,
                slots,
                is_prefilling=[False] * batch_size,
            )
            cur_lens = [c + 1 for c in cur_lens]
            batched_parts.append(dec_out[target_pos : target_pos + 1])

        assert torch.equal(torch.cat(batched_parts, dim=0), ref)


@requires_flashinfer_kda
def test_kda_layer_unaligned_chunked_prefill_and_mixed_batch(
    default_vllm_config: VllmConfig, dist_init
):
    """Unaligned chunked prefills mixed with decodes match single-shot prefill."""
    del default_vllm_config
    with _kda_harness(max_num_seqs=16) as h:
        torch.manual_seed(303)
        chunks = (5, 17, 33)
        x_seq = h.randn(sum(chunks), HIDDEN_SIZE)
        ref = h.prefill_one(x_seq, slot=0)

        # Seed two ongoing decode sequences at non-boundary positions (open=7, 15).
        h.step(
            h.randn(7 + 15, HIDDEN_SIZE),
            [7, 15],
            [0, 0],
            [2, 3],
            [1, 2],
            is_prefilling=[True, True],
        )

        chunk_outs = []
        offset = 0
        dec_priors = [7, 15]
        for chunk_len in chunks:
            mixed_out = h.step(
                torch.cat(
                    [h.randn(2, HIDDEN_SIZE), x_seq[offset : offset + chunk_len]],
                    dim=0,
                ),
                [1, 1, chunk_len],
                [dec_priors[0], dec_priors[1], offset],
                [2, 3, 4],
                [1, 2, 3],
                is_prefilling=[False, False, True],
            )
            dec_priors = [p + 1 for p in dec_priors]
            chunk_outs.append(mixed_out[2 : 2 + chunk_len])
            offset += chunk_len

        assert torch.equal(torch.cat(chunk_outs, dim=0), ref)


@requires_flashinfer_kda
def test_kda_layer_slot_recycling_after_short_request(
    default_vllm_config: VllmConfig, dist_init
):
    """Recycling a slot after a <16-token request resets its open state rows."""
    del default_vllm_config
    with _kda_harness(max_num_seqs=8) as h:
        torch.manual_seed(404)
        x_old = h.randn(5, HIDDEN_SIZE)

        h.prefill_one(x_old, slot=0)
        x_one = h.randn(1, HIDDEN_SIZE)
        assert torch.equal(h.prefill_one(x_one, slot=0), h.prefill_one(x_one, slot=1))

        h.prefill_one(x_old, slot=0)
        x_new = h.randn(23, HIDDEN_SIZE)
        assert torch.equal(h.prefill_one(x_new, slot=0), h.prefill_one(x_new, slot=2))


@requires_flashinfer_kda
def test_kda_layer_full_cudagraph_padded_decode(
    default_vllm_config: VllmConfig, dist_init
):
    """Full CUDA graph decode replays match eager decode across PAD_SLOT_ID padding."""
    del default_vllm_config
    with _kda_harness(max_num_seqs=16, cudagraph_mode=CUDAGraphMode.FULL) as h:
        torch.manual_seed(505)
        x_pref = h.randn(19 + 16 + 7, HIDDEN_SIZE)
        h.step(
            x_pref,
            [19, 16, 7],
            [0, 0, 0],
            [1, 2, 3],
            [0, 1, 2],
            is_prefilling=[True, True, True],
        )

        b_cap = 8
        assert current_platform.is_cuda()
        x_buf = torch.zeros((b_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=h.device)
        pos_buf = torch.zeros((b_cap,), dtype=torch.int64, device=h.device)
        cap_meta = h.builder.build(
            0,
            h.common(
                [1] * b_cap,
                [1] * b_cap,
                list(range(4, 4 + b_cap)),
                list(range(3, 3 + b_cap)),
                is_prefilling=[False] * b_cap,
            ),
        )
        with (
            torch.inference_mode(),
            set_forward_context({LAYER_PREFIX: cap_meta}, h.vllm_config),
        ):
            _ = h.layer(x_buf, pos_buf)

        graph = torch.cuda.CUDAGraph()
        with (
            torch.inference_mode(),
            set_forward_context({LAYER_PREFIX: cap_meta}, h.vllm_config),
            torch.cuda.graph(graph),
        ):
            cg_out = h.layer(x_buf, pos_buf)

        dec_token = h.randn(1, HIDDEN_SIZE)
        x_buf.zero_()
        x_buf[0] = dec_token[0]
        x_buf[1].normal_(0.0, 1.0)
        cap_meta.non_spec_state_indices_tensor.copy_(
            torch.tensor([1, 2] + [0] * (b_cap - 2), dtype=torch.int32, device=h.device)
        )
        assert cap_meta.bi_ssm_state_indices is not None
        cap_meta.bi_ssm_state_indices.copy_(
            torch.tensor(
                [0, 1] + [PAD_SLOT_ID] * (b_cap - 2),
                dtype=torch.int32,
                device=h.device,
            )
        )
        graph.replay()
        out_after_cg = cg_out[0:1].clone()
        assert not torch.isnan(cg_out).any()

        h.prefill_one(x_pref[:19], slot=14)
        out_eager_ref = h.step(
            dec_token,
            [1],
            [19],
            [15],
            [14],
            is_prefilling=[False],
        )
        assert torch.equal(out_after_cg, out_eager_ref)
