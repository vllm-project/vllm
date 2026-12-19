# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio encoder CUDA graphs keep the outputs of the eager audio tower."""

import pytest

from vllm.assets.audio import AudioAsset
from vllm.platforms import current_platform

from ...utils import check_logprobs_close

MODEL = "Qwen/Qwen3-ASR-0.6B"
PROMPT = (
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("mm_encoder_attn_backend", ["FLASH_ATTN", "TRITON_ATTN"])
def test_qwen3_asr_audio_encoder_cudagraph(vllm_runner, mm_encoder_attn_backend):
    audios = [
        [AudioAsset(name).audio_and_sample_rate]
        for name in ("mary_had_lamb", "winning_call")
    ]
    prompts = [PROMPT] * len(audios)
    outputs = {}
    for cudagraph_mm_encoder in (False, True):
        with vllm_runner(
            MODEL,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=2,
            limit_mm_per_prompt={"audio": 1},
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            compilation_config={"cudagraph_mm_encoder": cudagraph_mm_encoder},
        ) as vllm_model:
            outputs[cudagraph_mm_encoder] = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=64, num_logprobs=5, audios=audios
            )

    check_logprobs_close(
        outputs_0_lst=outputs[False],
        outputs_1_lst=outputs[True],
        name_0="eager_encoder",
        name_1="cudagraph_encoder",
    )


GLM_ASR_MODEL = "zai-org/GLM-ASR-Nano-2512"
GLM_ASR_PROMPT = (
    "<|user|>\n<|begin_of_audio|><|pad|><|end_of_audio|>"
    "can you transcribe the speech into a written format?<|assistant|>\n"
)


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
def test_glmasr_packed_encoder_cudagraph_unit(dist_init, tmp_path):
    """Verify GLM-ASR packed encoder graph replay, per-chunk 4:1 boundaries,
    mixed-length reordering, buffer reuse, and capacity fallbacks."""
    import json
    from typing import Any

    import torch

    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.models.glmasr import GlmAsrForConditionalGeneration
    from vllm.triton_utils import HAS_TRITON
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "glmasr_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glmasr",
                "architectures": ["GlmAsrForConditionalGeneration"],
                "projector_hidden_act": "gelu",
                "audio_token_id": 100,
                "audio_config": {
                    "model_type": "glmasr_encoder",
                    "hidden_size": 64,
                    "intermediate_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "hidden_act": "gelu",
                    "max_position_embeddings": 64,
                    "num_mel_bins": 16,
                    "partial_rotary_factor": 0.5,
                    "rope_parameters": {
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.5,
                        "rope_type": "default",
                    },
                },
                "text_config": {
                    "model_type": "llama",
                    "vocab_size": 512,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                },
            }
        )
    )

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    def build(attn_backend: str):
        vllm_cfg = VllmConfig(
            model_config=ModelConfig(
                str(cfg_dir),
                dtype="bfloat16",
                max_model_len=256,
                skip_tokenizer_init=True,
                mm_encoder_attn_backend=attn_backend,
            ),
            compilation_config=CompilationConfig(
                cudagraph_mm_encoder=True,
                encoder_cudagraph_token_budgets=[4, 12],
                encoder_cudagraph_max_vision_items_per_batch=3,
            ),
        )
        with set_current_vllm_config(vllm_cfg), set_default_torch_dtype(dtype):
            model_cls: Any = GlmAsrForConditionalGeneration
            m = model_cls(vllm_config=vllm_cfg).to(device).eval()
        torch.manual_seed(0)
        for name, param in m.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.data.zero_() if "bias" in name else param.data.fill_(1.0)
            else:
                param.data.normal_(std=0.05)
        return m, vllm_cfg

    def make_chunk(valid_mel_frames: int, padded_mel_frames: int, seed: int):
        # Note: conv1 (k=3,s=1,p=1) -> L, conv2 (k=3,s=2,p=1) -> (L - 1)//2 + 1.
        # E.g. valid_mel_frames=13 -> 7 conv tokens (1 merged + 3 remainder);
        #      valid_mel_frames=9  -> 5 conv tokens (1 merged + 1 remainder).
        gen = torch.Generator(device=device).manual_seed(seed)
        feat = torch.randn(
            (1, 16, padded_mel_frames), generator=gen, device=device, dtype=dtype
        )
        mask = torch.zeros((1, padded_mel_frames), dtype=torch.long)
        mask[:, :valid_mel_frames] = 1
        return feat, mask

    with torch.inference_mode():
        sdpa_m, _ = build("TORCH_SDPA")
        assert sdpa_m.get_encoder_cudagraph_config().modalities == []

        supported = current_platform.get_supported_vit_attn_backends()
        backends = [
            b.name
            for b in (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TRITON_ATTN)
            if b in supported and (b != AttentionBackendEnum.TRITON_ATTN or HAS_TRITON)
        ]
        assert backends, "Expected at least FLASH_ATTN or TRITON_ATTN on accelerator"

        # Chunk A: 13 mel frames -> 7 conv tokens -> 7 // 4 = 1 merged token
        # Chunk B:  9 mel frames -> 5 conv tokens -> 5 // 4 = 1 merged token
        # Naive concat `(7 + 5) // 4 = 3` is wrong; valid is `1 + 1 = 2`.
        c7_feat, c7_mask = make_chunk(13, 64, seed=11)
        c5_feat, c5_mask = make_chunk(9, 64, seed=23)
        # Longer single-chunk clip: 45 mel -> 23 conv -> 23 // 4 = 5 tokens.
        c23_feat, c23_mask = make_chunk(45, 64, seed=37)

        last_model = None
        for backend in backends:
            m, vllm_cfg = build(backend)
            last_model = m
            assert m.get_encoder_cudagraph_config().modalities == ["audio"]

            mgr = EncoderCudaGraphManager(
                vllm_config=vllm_cfg, device=device, dtype=dtype, model=m
            )
            with graph_capture(device=device):
                mgr.capture(graph_pool=current_platform.graph_pool_handle())

            assert not mgr.supports_batch(
                "audio",
                {"audio_embeds": [torch.zeros((2, 64), device=device, dtype=dtype)]},
            )

            # 1) Multi-chunk remainder boundary: 7 and 5 conv tokens -> 2 tokens.
            batch_rem = {
                "input_features": torch.cat([c7_feat, c5_feat], dim=0),
                "feature_attention_mask": torch.cat([c7_mask, c5_mask], dim=0),
                "chunk_counts": torch.tensor([2], dtype=torch.long),
            }
            eager_rem = m.embed_multimodal(**dict(batch_rem))
            assert len(eager_rem) == 1 and eager_rem[0].shape == (2, 64)
            before = mgr.get_cumulative_stats()
            cg_rem = mgr.execute(batch_rem)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 1
            assert after["graph_misses"] - before["graph_misses"] == 0
            assert len(cg_rem) == 1 and cg_rem[0].shape == (2, 64)
            torch.testing.assert_close(cg_rem[0], eager_rem[0], rtol=0.016, atol=0.016)

            # 2) Mixed-length 2-audio batch: item 0 has 2 tokens (2 chunks),
            # item 1 has 5 tokens (1 chunk) -> budget 12, reorder [1, 0].
            batch_mixed = {
                "input_features": torch.cat([c7_feat, c5_feat, c23_feat], dim=0),
                "feature_attention_mask": torch.cat(
                    [c7_mask, c5_mask, c23_mask], dim=0
                ),
                "chunk_counts": torch.tensor([2, 1], dtype=torch.long),
            }
            eager_mixed = m.embed_multimodal(**dict(batch_mixed))
            before = mgr.get_cumulative_stats()
            cg_mixed = mgr.execute(batch_mixed)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 2
            assert after["graph_misses"] - before["graph_misses"] == 0
            for actual, ref in zip(cg_mixed, eager_mixed):
                assert actual.shape == ref.shape and torch.isfinite(actual).all()
                torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
            retained = cg_mixed[0].clone()

            # 2b) True ragged per-chunk list[Tensor] inputs matching
            # GlmAsrFeatureInputs schema (2D [nmb, chunk_length] with distinct
            # odd physical widths 15, 9, 45). Verify neither eager nor CUDA
            # graph leaks cross-sample padding across odd conv2 boundaries.
            r15_feat, r15_mask = make_chunk(15, 15, seed=41)
            r9_feat, r9_mask = make_chunk(9, 9, seed=43)
            r45_feat, r45_mask = make_chunk(45, 45, seed=47)
            standalone_r15 = m.embed_multimodal(
                input_features=r15_feat,
                feature_attention_mask=r15_mask,
                chunk_counts=torch.tensor([1], dtype=torch.long),
            )[0]
            standalone_r9 = m.embed_multimodal(
                input_features=r9_feat,
                feature_attention_mask=r9_mask,
                chunk_counts=torch.tensor([1], dtype=torch.long),
            )[0]
            standalone_r45 = m.embed_multimodal(
                input_features=r45_feat,
                feature_attention_mask=r45_mask,
                chunk_counts=torch.tensor([1], dtype=torch.long),
            )[0]
            ref_ragged = (
                torch.cat([standalone_r15, standalone_r9], dim=0),
                standalone_r45,
            )
            batch_ragged_list = {
                "input_features": [r15_feat[0], r9_feat[0], r45_feat[0]],
                "feature_attention_mask": [r15_mask[0], r9_mask[0], r45_mask[0]],
                "chunk_counts": torch.tensor([2, 1], dtype=torch.long),
            }
            eager_ragged = m.embed_multimodal(**dict(batch_ragged_list))
            for actual, ref in zip(eager_ragged, ref_ragged):
                torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
            before = mgr.get_cumulative_stats()
            cg_ragged = mgr.execute(batch_ragged_list)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 2
            assert after["graph_misses"] - before["graph_misses"] == 0
            for actual, ref in zip(cg_ragged, ref_ragged):
                torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

            # 3) Immediately replay smaller budget=4 batch after budget=12 batch
            # to verify shared buffer prefix reuse has no stale residue.
            cg_rem_again = mgr.execute(batch_rem)
            torch.testing.assert_close(
                cg_rem_again[0], eager_rem[0], rtol=0.016, atol=0.016
            )
            torch.testing.assert_close(cg_mixed[0], retained, rtol=0, atol=0)

            # 4) Excess chunk count (8 chunks > max_chunks) falls back cleanly
            # to eager via `_replay_exceeds_capture`.
            many_feats = torch.cat([c5_feat] * 8, dim=0)
            many_masks = torch.cat([c5_mask] * 8, dim=0)
            batch_many_chunks = {
                "input_features": many_feats,
                "feature_attention_mask": many_masks,
                "chunk_counts": torch.tensor([8], dtype=torch.long),
            }
            eager_many = m.embed_multimodal(**dict(batch_many_chunks))
            before = mgr.get_cumulative_stats()
            cg_many = mgr.execute(batch_many_chunks)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 0
            assert after["graph_misses"] - before["graph_misses"] == 1
            torch.testing.assert_close(
                cg_many[0], eager_many[0], rtol=0.016, atol=0.016
            )

            # 5) Oversized output tokens (3 * 5 = 15 > max budget 12) runs eagerly.
            batch_over = {
                "input_features": torch.cat([c23_feat] * 3, dim=0),
                "feature_attention_mask": torch.cat([c23_mask] * 3, dim=0),
                "chunk_counts": torch.tensor([3], dtype=torch.long),
            }
            eager_over = m.embed_multimodal(**dict(batch_over))
            before = mgr.get_cumulative_stats()
            cg_over = mgr.execute(batch_over)
            after = mgr.get_cumulative_stats()
            assert after["graph_hits"] - before["graph_hits"] == 0
            assert after["graph_misses"] - before["graph_misses"] == 1
            torch.testing.assert_close(
                cg_over[0], eager_over[0], rtol=0.016, atol=0.016
            )

        if last_model is not None:
            with gpu_sync_allowed():
                last_model.multi_modal_projector.linear_1.to("cpu")
            assert last_model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
@pytest.mark.parametrize("mm_encoder_attn_backend", ["FLASH_ATTN", "TRITON_ATTN"])
def test_glmasr_audio_encoder_cudagraph(vllm_runner, mm_encoder_attn_backend):
    import numpy as np

    mary_audio, mary_sr = AudioAsset("mary_had_lamb").audio_and_sample_rate
    win_audio, win_sr = AudioAsset("winning_call").audio_and_sample_rate
    # Build a deterministic >30 s multi-chunk clip (chunk_counts=2) mixed with
    # single-chunk clips so E2E exercises per-chunk 4:1 gather on real weights.
    target_samples = int(35.0 * mary_sr)
    reps = target_samples // len(mary_audio) + 1
    long_audio = np.tile(mary_audio, reps)[:target_samples]

    audios = [
        [(mary_audio, mary_sr)],
        [(win_audio, win_sr)],
        [(long_audio, mary_sr)],
    ]
    prompts = [GLM_ASR_PROMPT] * len(audios)
    outputs = {}
    for cudagraph_mm_encoder in (False, True):
        with vllm_runner(
            GLM_ASR_MODEL,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=3,
            limit_mm_per_prompt={"audio": 1},
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            compilation_config={"cudagraph_mm_encoder": cudagraph_mm_encoder},
        ) as vllm_model:
            outputs[cudagraph_mm_encoder] = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=64, num_logprobs=5, audios=audios
            )

    check_logprobs_close(
        outputs_0_lst=outputs[False],
        outputs_1_lst=outputs[True],
        name_0="eager_encoder",
        name_1="cudagraph_encoder",
    )
