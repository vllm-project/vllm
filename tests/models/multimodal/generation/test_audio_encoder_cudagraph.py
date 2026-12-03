# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio encoder CUDA graphs keep the outputs of the eager audio tower."""

from functools import partial

import pytest
import torch

from vllm.assets.audio import AudioAsset
from vllm.platforms import current_platform

from ...utils import check_logprobs_close, dummy_hf_overrides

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


FIREREDASR2_MODEL = "vllm/FireRedASR2-LLM-vllm"


def _fireredasr2_dummy_hf_overrides(hf_config):
    # One decoder layer, and two Conformer blocks: dummy_hf_overrides does
    # not know the audio encoder config.
    hf_config = dummy_hf_overrides(
        hf_config, model_arch="FireRedASR2ForConditionalGeneration"
    )
    # Called more than once while the config loads; the first call gets a
    # config without the encoder fields.
    encoder_conf = getattr(hf_config, "audio_encoder_conf", None)
    if encoder_conf is not None:
        hf_config.audio_encoder_conf = {**encoder_conf, "n_layers_enc": 2}
    return hf_config


def _fireredasr2_token_len(num_frames: int) -> int:
    # As FireRedASR2FeatureExtractor: subsample the frame mask of the input
    # padded by 6 frames twice, then halve (adapter), at least 1.
    mask = torch.zeros(num_frames + 6)
    mask[:num_frames] = 1
    return max(1, int(mask[:-2:2][:-2:2].sum()) // 2)


def _check_fireredasr2_replay_and_fallback(worker, frame_lens, hits, misses):
    """Run one audio batch through the real manager; compare with the eager
    audio tower (embed_multimodal).

    Args:
        frame_lens: fbank frames (10 ms) of each audio in the batch.
        hits: expected graph hits for the batch.
        misses: expected eager fallbacks for the batch.

    """
    from vllm.utils.torch_utils import set_random_seed

    runner = worker.model_runner
    manager = (
        runner.model_state.encoder_runner.cudagraph_manager
        if hasattr(runner, "model_state")
        else runner.encoder_cudagraph_manager
    )
    assert manager is not None and manager.is_captured()
    assert manager.config.capture_axes == (
        (8, 4, 2, 1),
        (1024, 896, 768, 640, 512, 384, 256, 128),
    )
    model = runner.model
    set_random_seed(0)
    with torch.inference_mode():
        # Dummy weights (uniform in +-1e-3) make the tower output nearly the
        # adapter bias, whatever the input. Initialize the tower again in
        # place (the graphs read the same storage): unit-variance matmuls,
        # norms at weight 1 and bias 0.
        for module in (model.model.encoder, model.model.encoder_projector):
            for name, param in module.named_parameters():
                if param.dim() > 1:
                    param.normal_(0.0, param[0].numel() ** -0.5)
                else:
                    param.fill_(1.0 if name.endswith("weight") else 0.0)
        features = [
            torch.randn(n, 80, device=runner.device, dtype=torch.bfloat16)
            for n in frame_lens
        ]
        tokens = [_fireredasr2_token_len(n) for n in frame_lens]
        kwargs = {
            # The batched field stacks audios of the same length.
            "input_features": (
                torch.stack(features) if len(set(frame_lens)) == 1 else features
            ),
            "speech_lengths": torch.tensor(frame_lens, device=runner.device),
            # keep_on_cpu
            "fake_token_lengths": torch.tensor(tokens),
        }
        before = manager.get_cumulative_stats()
        actual = manager.execute(kwargs)
        after = manager.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == hits
        assert after["graph_misses"] - before["graph_misses"] == misses
        expected = model.embed_multimodal(**kwargs)
        assert len(actual) == len(expected) == len(frame_lens)
        for out, ref, n in zip(actual, expected, tokens):
            ref = ref[:n]
            assert out.shape == ref.shape and out.dtype == ref.dtype
            scale = ref.abs().max().item()
            assert torch.isfinite(out).all() and scale > 0
            if hits:
                # As in the unit tests: BF16, other GEMM shapes. Relative to
                # the output scale.
                torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2 * scale)
            else:
                # The eager fallback runs the eager tower's kernels.
                torch.testing.assert_close(out, ref, rtol=0, atol=0)


# (fbank frames of each audio, graph hits, eager fallbacks) per batch.
_FIREREDASR2_BATCHES = [
    # One replay of the (1, 384) graph.
    ([300], 1, 0),
    # Padded to the longest audio: one replay of the (4, 1024) graph.
    ([300, 1000, 129], 3, 0),
    # Longer than the largest frame bucket (1024 frames, 10.24 s).
    ([1100], 0, 1),
    # One long audio sends the whole batch to the eager encoder.
    ([300, 1100], 0, 2),
    # More audios than the largest batch bucket (8).
    ([200] * 9, 0, 9),
]


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
def test_fireredasr2_audio_encoder_cudagraph_replay_and_fallback(
    vllm_runner, monkeypatch
):
    """Replay matches the eager audio tower. A batch of at most 8 audios of
    at most 1024 frames (10.24 s) replays once; a longer audio or a ninth
    audio sends the batch to the eager encoder."""
    # collective_rpc below sends a `partial` function, which needs pickle
    # fallback since msgpack can't serialize it.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        FIREREDASR2_MODEL,
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=1,
        limit_mm_per_prompt={"audio": 1},
        compilation_config={"cudagraph_mm_encoder": True},
        # One decoder layer and two Conformer blocks with random weights.
        load_format="dummy",
        hf_overrides=_fireredasr2_dummy_hf_overrides,
    ) as vllm_model:
        # One server for all batches: each starts from the stats it left.
        for frame_lens, hits, misses in _FIREREDASR2_BATCHES:
            vllm_model.llm.collective_rpc(
                partial(
                    _check_fireredasr2_replay_and_fallback,
                    frame_lens=frame_lens,
                    hits=hits,
                    misses=misses,
                )
            )
