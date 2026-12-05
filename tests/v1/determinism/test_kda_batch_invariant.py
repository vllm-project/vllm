# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-invariance tests for Kimi-K3 / Kimi-K3.1 KDA linear attention."""

import atexit
import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vllm import LLM, SamplingParams, envs
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.forward_context import set_forward_context
from vllm.inputs import TokensPrompt
from vllm.model_executor.determinism import batch_invariant as bi_mod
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
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states import mamba_hybrid as mamba_hybrid_mod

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
        req_idx: list[int] | None,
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
            req_idx=None if req_idx is None else np.array(req_idx, dtype=np.intp),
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
    batch_invariant: bool = True,
    additional_config: dict | None = None,
    seed: int = 7,
) -> Iterator[_KDAHarness]:
    prev_env = os.environ.get("VLLM_BATCH_INVARIANT")
    had_env_cache = "VLLM_BATCH_INVARIANT" in envs.__dict__
    prev_env_cache = envs.__dict__.get("VLLM_BATCH_INVARIANT")
    was_enabled = bi_mod._batch_invariant_MODE
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
    envs.VLLM_BATCH_INVARIANT = batch_invariant
    if batch_invariant:
        bi_mod.enable_batch_invariant_mode()
    try:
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
            additional_config=additional_config or {},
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

            layer.kv_cache = tuple(
                torch.zeros(
                    (num_conv_blocks, *shape),
                    dtype=dtype,
                    device=device,
                )
                for shape, dtype in zip(
                    layer.get_state_shape(), layer.get_state_dtype(), strict=True
                )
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
    finally:
        if prev_env is None:
            os.environ.pop("VLLM_BATCH_INVARIANT", None)
        else:
            os.environ["VLLM_BATCH_INVARIANT"] = prev_env
        if had_env_cache:
            envs.__dict__["VLLM_BATCH_INVARIANT"] = prev_env_cache
        else:
            envs.__dict__.pop("VLLM_BATCH_INVARIANT", None)
        if (
            batch_invariant
            and not was_enabled
            and bi_mod._batch_invariant_LIB is not None
        ):
            bi_mod._batch_invariant_LIB._destroy()
            bi_mod._batch_invariant_LIB = None
            bi_mod._batch_invariant_MODE = False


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
    """Config rejection runs on CPU without importing flashinfer."""
    base_kwargs = dict(
        enable_prefix_caching=False,
        has_kv_transfer=False,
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
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setattr(kda_bi, "has_flashinfer_batch_invariant_kda", lambda: True)
    monkeypatch.setattr(kda_bi, "is_conv_state_dim_first", lambda: False)

    invalid_cases = [
        ({"enable_prefix_caching": True}, "--no-enable-prefix-caching"),
        ({"has_kv_transfer": True}, "--kv-transfer-config"),
        ({"num_spec": 1}, "Speculative decoding"),
        ({"use_recoverssm": True}, "Speculative decoding"),
        ({"prefill_backend": "triton"}, "kda_prefill_backend"),
        ({"decode_backend": "native"}, "kda_decode_backend"),
        ({"input_dtype": torch.float16}, "bfloat16"),
        ({"recurrent_state_dtype": torch.bfloat16}, "recurrent state"),
        ({"gate_lower_bound": None}, "gate_lower_bound"),
    ]
    for overrides, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            kda_bi.validate_kda_batch_invariant(**{**base_kwargs, **overrides})

    monkeypatch.setattr(kda_bi, "has_flashinfer_batch_invariant_kda", lambda: False)
    with pytest.raises(RuntimeError, match="FlashInfer >= 0.7.6"):
        kda_bi.validate_kda_batch_invariant(**base_kwargs)


@requires_flashinfer_kda
def test_validate_kda_batch_invariant_flashinfer_head_constraints():
    """Validator defers head-count support to FlashInfer `heads_supported`."""
    base_kwargs = dict(
        enable_prefix_caching=False,
        has_kv_transfer=False,
        num_spec=0,
        use_recoverssm=False,
        prefill_backend="auto",
        decode_backend="auto",
        head_dim=128,
        input_dtype=torch.bfloat16,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=torch.float32,
        gate_lower_bound=-5.0,
    )
    for supported_heads in (6, 12):
        kda_bi.validate_kda_batch_invariant(
            **base_kwargs, local_num_heads=supported_heads
        )
    for unsupported_heads in (14, 20):
        with pytest.raises(ValueError, match="local_num_heads"):
            kda_bi.validate_kda_batch_invariant(
                **base_kwargs, local_num_heads=unsupported_heads
            )
    with pytest.raises(ValueError, match="head_dim=128"):
        kda_bi.validate_kda_batch_invariant(
            **{**base_kwargs, "head_dim": 64}, local_num_heads=12
        )


def test_mamba_hybrid_marks_dummy_and_capture_batches_as_pad(
    monkeypatch: pytest.MonkeyPatch,
):
    """MambaHybridModelState emits PAD_SLOT_ID req_idx on dummy and capture batches."""
    captured: list[np.ndarray | None] = []
    monkeypatch.setattr(
        mamba_hybrid_mod,
        "build_attn_metadata",
        lambda **kwargs: captured.append(kwargs["req_idx"]) or {},
    )
    state = object.__new__(mamba_hybrid_mod.MambaHybridModelState)
    state.vllm_config = SimpleNamespace(num_speculative_tokens=0)
    state.model_config = SimpleNamespace(max_model_len=64)
    state._active_req_ids = {"real_req"}
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None

    device = torch.device("cpu")
    dummy_bufs = SimpleNamespace(
        device=device,
        seq_lens=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        input_ids=torch.zeros(8, dtype=torch.int32),
        positions=torch.zeros(8, dtype=torch.int64),
        is_padding=torch.zeros(8, dtype=torch.bool),
    )
    dummy_batch = InputBatch.make_dummy(2, 2, dummy_bufs)
    state.prepare_attn(
        dummy_batch,
        CUDAGraphMode.NONE,
        (torch.zeros((2, 1), dtype=torch.int32),),
        torch.zeros((1, 2), dtype=torch.int64),
        [],
        SimpleNamespace(),
        for_capture=False,
    )
    assert np.array_equal(captured[-1], np.array([PAD_SLOT_ID, PAD_SLOT_ID]))

    real_batch = InputBatch.make_dummy(1, 1, dummy_bufs)
    real_batch.req_ids = ["real_req"]
    real_batch.idx_mapping_np = np.array([3], dtype=np.intp)
    state.prepare_attn(
        real_batch,
        CUDAGraphMode.NONE,
        (torch.zeros((1, 1), dtype=torch.int32),),
        torch.zeros((1, 1), dtype=torch.int64),
        [],
        SimpleNamespace(),
        for_capture=False,
    )
    assert np.array_equal(captured[-1], np.array([3], dtype=np.intp))

    state.prepare_attn(
        real_batch,
        CUDAGraphMode.FULL,
        (torch.zeros((1, 1), dtype=torch.int32),),
        torch.zeros((1, 1), dtype=torch.int64),
        [],
        SimpleNamespace(),
        for_capture=True,
    )
    assert np.array_equal(captured[-1], np.array([PAD_SLOT_ID]))


@requires_flashinfer_kda
@pytest.mark.parametrize("seq_len", [1, 15, 16, 17, 48, 137])
def test_kda_layer_prefill_matches_decode_bitwise(
    default_vllm_config: VllmConfig, dist_init, seq_len: int
):
    """Single-shot prefill and token-by-token decode produce bit-identical bits."""
    del default_vllm_config, dist_init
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
    del default_vllm_config, dist_init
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
    del default_vllm_config, dist_init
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
    del default_vllm_config, dist_init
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
def test_kda_metadata_async_staging_and_missing_req_idx(
    default_vllm_config: VllmConfig, dist_init
):
    """Metadata requires valid req_idx and stages back-to-back batches safely."""
    del default_vllm_config, dist_init
    with _kda_harness(max_num_seqs=16, cudagraph_mode=CUDAGraphMode.FULL) as h:
        with pytest.raises(ValueError, match="req_idx"):
            h.builder.build(0, h.common([1], [1], [1], None, is_prefilling=[False]))
        with pytest.raises(ValueError, match="slot indices"):
            h.builder.build(0, h.common([1], [1], [1], [99], is_prefilling=[False]))

        torch.accelerator.synchronize()
        torch.cuda._sleep(5_000_000)
        m0 = h.builder.build(0, h.common([1], [1], [1], [0], is_prefilling=[False]))
        assert m0.bi_ssm_state_indices is not None
        snap0 = m0.bi_ssm_state_indices.clone()

        m1 = h.builder.build(0, h.common([1], [1], [2], [7], is_prefilling=[False]))
        assert m1.bi_ssm_state_indices is not None
        snap1 = m1.bi_ssm_state_indices.clone()
        torch.accelerator.synchronize()
        assert [snap0.item(), snap1.item()] == [0, 7]


@requires_flashinfer_kda
def test_kda_dummy_batch_preserves_slot_zero_state(
    default_vllm_config: VllmConfig, dist_init
):
    """Dummy decode and prefill steps leave live slot 0 state untouched."""
    del default_vllm_config, dist_init
    with _kda_harness(max_num_seqs=8, num_conv_blocks=16) as h:
        torch.manual_seed(606)
        x_prefix = h.randn(5, HIDDEN_SIZE)
        h.prefill_one(x_prefix, slot=0)
        h.prefill_one(x_prefix, slot=1)

        dummy_bufs = SimpleNamespace(
            device=h.device,
            seq_lens=torch.zeros(4, dtype=torch.int32, device=h.device),
            query_start_loc=torch.zeros(5, dtype=torch.int32, device=h.device),
            input_ids=torch.zeros(8, dtype=torch.int32, device=h.device),
            positions=torch.zeros(8, dtype=torch.int64, device=h.device),
            is_padding=torch.zeros(8, dtype=torch.bool, device=h.device),
        )
        dummy_dec = InputBatch.make_dummy(1, 1, dummy_bufs)
        # Null block table (0) must prevent InputBatch.make_dummy slot 0 mutation.
        h.step(
            h.randn(1, HIDDEN_SIZE),
            [1],
            [1],
            [0],
            dummy_dec.idx_mapping_np.tolist(),
            is_prefilling=[False],
        )
        # Multi-token dummy prefill marked with PAD_SLOT_ID must also skip slot 0.
        h.step(
            h.randn(4, HIDDEN_SIZE),
            [4],
            [0],
            [0],
            [PAD_SLOT_ID],
            is_prefilling=[True],
        )

        x_next = h.randn(1, HIDDEN_SIZE)
        out_slot0 = h.step(x_next, [1], [5], [1], [0], is_prefilling=[False])
        out_slot1 = h.step(x_next, [1], [5], [2], [1], is_prefilling=[False])
        assert torch.equal(out_slot0, out_slot1)


@requires_flashinfer_kda
def test_kda_layer_full_cudagraph_padded_decode(
    default_vllm_config: VllmConfig, dist_init
):
    """Full CUDA graph decode replays match eager via real builder padding."""
    del default_vllm_config, dist_init
    assert current_platform.is_cuda()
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
        x_buf = torch.zeros((b_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=h.device)
        pos_buf = torch.zeros((b_cap,), dtype=torch.int64, device=h.device)
        cap_meta = h.builder.build_for_cudagraph_capture(
            h.common(
                [1] * b_cap,
                [0] * b_cap,
                [0] * b_cap,
                [PAD_SLOT_ID] * b_cap,
                is_prefilling=[False] * b_cap,
            )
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
        h.builder.build(
            0,
            h.common(
                [1, 1] + [0] * (b_cap - 2),
                [19, 16] + [0] * (b_cap - 2),
                [1, 2] + [0] * (b_cap - 2),
                [0, 1],
                is_prefilling=[False] * b_cap,
            ),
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


@requires_flashinfer_kda
def test_kda_layer_matches_non_bi_reference_and_functional_call(
    default_vllm_config: VllmConfig, dist_init
):
    """BI layer tracks stock non-BI KDA weights and functional_call offload."""
    del default_vllm_config, dist_init
    with _kda_harness(batch_invariant=True, seed=91) as h_bi:
        state_dict = {k: v.detach().clone() for k, v in h_bi.layer.state_dict().items()}
        torch.manual_seed(91)
        x_seq = h_bi.randn(30, HIDDEN_SIZE)
        bi_pref = h_bi.prefill_one(x_seq[:25], slot=0)
        bi_dec = torch.cat(
            [
                h_bi.step(
                    x_seq[25 + t : 26 + t],
                    [1],
                    [25 + t],
                    [1],
                    [0],
                    is_prefilling=[False],
                )
                for t in range(5)
            ],
            dim=0,
        )
        bi_out = torch.cat([bi_pref, bi_dec], dim=0)

        # Simulate non-UVA CPU offload swapping A_log/dt_bias via functional_call.
        swapped = {
            "A_log": h_bi.layer.A_log.detach().clone(),
            "dt_bias": h_bi.layer.dt_bias.detach().clone(),
        }
        h_bi.layer.A_log.data = h_bi.layer.A_log.data.cpu()
        try:
            meta = h_bi.builder.build(
                0, h_bi.common([25], [0], [2], [1], is_prefilling=[True])
            )
            pos = torch.zeros(25, dtype=torch.int64, device=h_bi.device)
            with (
                torch.inference_mode(),
                set_forward_context({LAYER_PREFIX: meta}, h_bi.vllm_config),
            ):
                offload_out = torch.func.functional_call(
                    h_bi.layer, swapped, (x_seq[:25], pos)
                )
            assert torch.equal(offload_out, bi_pref)
        finally:
            h_bi.layer.A_log.data = swapped["A_log"]

    with _kda_harness(
        batch_invariant=False,
        additional_config={
            "kda_prefill_backend": "triton",
            "kda_decode_backend": "triton",
        },
        seed=91,
    ) as h_ref:
        h_ref.layer.load_state_dict(state_dict, strict=True)
        ref_pref = h_ref.prefill_one(x_seq[:25].to(h_ref.device), slot=0)
        ref_dec = torch.cat(
            [
                h_ref.step(
                    x_seq[25 + t : 26 + t].to(h_ref.device),
                    [1],
                    [25 + t],
                    [1],
                    [0],
                    is_prefilling=[False],
                )
                for t in range(5)
            ],
            dim=0,
        )
        ref_out = torch.cat([ref_pref, ref_dec], dim=0)
        torch.testing.assert_close(bi_out, ref_out, atol=5e-3, rtol=5e-3)


@requires_flashinfer_kda
def test_kda_hybrid_llm_greedy_batch_invariance(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end 3-KDA + 1-MLA LLM produces bit-identical greedy output B=1 vs B=8."""
    hidden, inter, vocab, heads, head_dim, kv_lora = 512, 1024, 1024, 8, 128, 512
    KimiLinearConfig(
        architectures=["KimiLinearForCausalLM"],
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=4,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        qk_nope_head_dim=head_dim,
        qk_rope_head_dim=64,
        v_head_dim=head_dim,
        kv_lora_rank=kv_lora,
        q_lora_rank=None,
        mla_use_nope=True,
        mla_use_output_gate=False,
        linear_attn_config={
            "num_heads": heads,
            "head_dim": head_dim,
            "short_conv_kernel_size": CONV_SIZE,
            "gate_lower_bound": GATE_LOWER_BOUND,
            "use_full_rank_gate": True,
            "kda_layers": [1, 2, 3],
            "full_attn_layers": [4],
        },
        tie_word_embeddings=False,
    ).save_pretrained(tmp_path)

    gen = torch.Generator(device="cpu").manual_seed(42)

    def bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).to(
            torch.bfloat16
        )

    weights = {
        "model.embed_tokens.weight": bf16(vocab, hidden),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": bf16(vocab, hidden),
    }
    proj = heads * head_dim
    for i in range(4):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = torch.ones(
            hidden, dtype=torch.bfloat16
        )
        weights[f"{p}.post_attention_layernorm.weight"] = torch.ones(
            hidden, dtype=torch.bfloat16
        )
        weights[f"{p}.mlp.gate_proj.weight"] = bf16(inter, hidden)
        weights[f"{p}.mlp.up_proj.weight"] = bf16(inter, hidden)
        weights[f"{p}.mlp.down_proj.weight"] = bf16(hidden, inter)
        sa = f"{p}.self_attn"
        if i < 3:
            for name in ("q_proj", "k_proj", "v_proj", "g_proj"):
                weights[f"{sa}.{name}.weight"] = bf16(proj, hidden)
            weights[f"{sa}.f_a_proj.weight"] = bf16(head_dim, hidden)
            weights[f"{sa}.f_b_proj.weight"] = bf16(proj, head_dim)
            weights[f"{sa}.b_proj.weight"] = bf16(heads, hidden)
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                weights[f"{sa}.{name}.weight"] = (
                    torch.randn(proj, 1, CONV_SIZE, generator=gen, dtype=torch.float32)
                    * 0.05
                )
            weights[f"{sa}.A_log"] = (
                torch.rand(heads, generator=gen, dtype=torch.float32) * -1.0 - 0.5
            )
            weights[f"{sa}.dt_bias"] = torch.zeros(proj, dtype=torch.float32)
            weights[f"{sa}.o_norm.weight"] = torch.ones(head_dim, dtype=torch.float32)
            weights[f"{sa}.o_proj.weight"] = bf16(hidden, proj)
        else:
            weights[f"{sa}.q_proj.weight"] = bf16(heads * (head_dim + 64), hidden)
            weights[f"{sa}.kv_a_proj_with_mqa.weight"] = bf16(kv_lora + 64, hidden)
            weights[f"{sa}.kv_a_layernorm.weight"] = torch.ones(
                kv_lora, dtype=torch.bfloat16
            )
            weights[f"{sa}.kv_b_proj.weight"] = bf16(heads * (head_dim * 2), kv_lora)
            weights[f"{sa}.o_proj.weight"] = bf16(hidden, proj)
    save_file(weights, os.path.join(tmp_path, "model.safetensors"))

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    llm = None
    try:
        llm = LLM(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enable_prefix_caching=False,
            attention_backend="TRITON_MLA",
            max_model_len=256,
            max_num_seqs=16,
            gpu_memory_utilization=0.25,
            compilation_config={"cudagraph_mode": "FULL"},
        )
        sp = SamplingParams(temperature=0.0, max_tokens=16, logprobs=1)
        target = TokensPrompt(
            prompt_token_ids=[((i * 37 + 11) % 900) + 10 for i in range(41)]
        )
        fillers = [
            TokensPrompt(
                prompt_token_ids=[
                    ((i * 13 + idx * 7 + 5) % 900) + 10
                    for i in range(7 + (idx * 11) % 60)
                ]
            )
            for idx in range(7)
        ]
        out_b1 = llm.generate([target], sp, use_tqdm=False)[0].outputs[0]
        out_b8 = llm.generate([target, *fillers], sp, use_tqdm=False)[0].outputs[0]
        assert list(out_b1.token_ids) == list(out_b8.token_ids)
        lp_b1 = [next(iter(s.values())).logprob for s in (out_b1.logprobs or [])]
        lp_b8 = [next(iter(s.values())).logprob for s in (out_b8.logprobs or [])]
        assert lp_b1 == lp_b8
    finally:
        if llm is not None:
            del llm
        cleanup_dist_env_and_memory()
