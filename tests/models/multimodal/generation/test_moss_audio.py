# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.assets.audio import AudioAsset
from vllm.model_executor.models.moss_audio import (
    MOSS_AUDIO_PLACEHOLDER,
    MossAudioEncoder,
    MossAudioEncoderConfig,
)
from vllm.platforms import current_platform

from ...registry import HF_EXAMPLE_MODELS
from ...utils import check_logprobs_close

CORE_MODEL = pytest.param(
    "OpenMOSS-Team/MOSS-Audio-4B-Instruct",
    marks=pytest.mark.core_model,
    id="4b-instruct",
)

EXTENDED_MODELS = [
    "OpenMOSS-Team/MOSS-Audio-4B-Thinking",
    "OpenMOSS-Team/MOSS-Audio-8B-Instruct",
    "OpenMOSS-Team/MOSS-Audio-8B-Thinking",
]

ACCURACY_MODELS = [CORE_MODEL, *EXTENDED_MODELS]

PARALLEL_SMOKE_CASES = [
    pytest.param({"tensor_parallel_size": 2}, id="tp2"),
    pytest.param({"pipeline_parallel_size": 2}, id="pp2"),
    pytest.param(
        {"tensor_parallel_size": 2, "pipeline_parallel_size": 2},
        id="tp2_pp2",
    ),
]

HF_ACCURACY_SKIP_REASON = (
    "HF AutoModelForCausalLM cannot load remote MOSS-Audio configs; "
    "vLLM generation coverage is provided by the smoke tests below."
)


@pytest.mark.core_model
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA sync debug mode"
)
@torch.inference_mode()
def test_moss_audio_encoder_without_host_sync(dist_init) -> None:
    """A padded batch matches per-clip encoding without blocking on the GPU."""
    torch.manual_seed(0)
    config = MossAudioEncoderConfig(
        d_model=64,
        output_dim=64,
        num_mel_bins=16,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        downsample_hidden_size=8,
        n_window=16,
        conv_chunksize=2,
        deepstack_encoder_layer_indexes=[0],
    )
    encoder = MossAudioEncoder(config).to(current_platform.device_type).eval()
    for parameter in encoder.parameters():
        parameter.normal_(std=0.2)

    # Multiples of 8 keep the strided convolutions from reading past a clip's end.
    feature_lens = torch.tensor([8, 24, 40, 64])
    features = torch.randn(
        4, config.num_mel_bins, 64, device=current_platform.device_type
    )
    singles = [encoder(features[i : i + 1], feature_lens[i : i + 1]) for i in range(4)]
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        hidden, deepstack = encoder(features, feature_lens)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)

    for actual, expected in (
        (hidden, [single[0] for single in singles]),
        (deepstack[0], [single[1][0] for single in singles]),
    ):
        torch.testing.assert_close(
            actual, torch.cat(expected, dim=1), rtol=1e-4, atol=1e-4
        )


@pytest.mark.core_model
def test_moss_audio_generation_smoke(vllm_runner) -> None:
    model = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")

    prompts = [f"{MOSS_AUDIO_PLACEHOLDER}\nBriefly describe this audio."]
    audios = [[AudioAsset("mary_had_lamb").audio_and_sample_rate[0]]]

    with vllm_runner(
        model,
        dtype="half",
        enforce_eager=True,
        max_model_len=1024,
        limit_mm_per_prompt={"audio": 1},
        trust_remote_code=True,
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(
            prompts,
            max_tokens=4,
            audios=audios,
        )

    assert len(outputs) == 1
    assert len(outputs[0][1]) > 0


@pytest.mark.skip(reason=HF_ACCURACY_SKIP_REASON)
@pytest.mark.parametrize("model", ACCURACY_MODELS)
@pytest.mark.parametrize("dtype", ["half"])
@pytest.mark.parametrize("max_tokens", [8])
@pytest.mark.parametrize("num_logprobs", [5])
def test_moss_audio_hf_vllm_accuracy(
    hf_runner,
    vllm_runner,
    model: str,
    dtype: str,
    max_tokens: int,
    num_logprobs: int,
) -> None:
    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")

    prompts = [f"{MOSS_AUDIO_PLACEHOLDER}\nTranscribe this audio."]
    audios = [[AudioAsset("mary_had_lamb").audio_and_sample_rate[0]]]

    with vllm_runner(
        model,
        dtype=dtype,
        enforce_eager=True,
        max_model_len=1024,
        limit_mm_per_prompt={"audio": 1},
        trust_remote_code=True,
    ) as vllm_model:
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            prompts,
            max_tokens,
            num_logprobs=num_logprobs,
            audios=audios,
        )

    with hf_runner(model, dtype=dtype, trust_remote_code=True) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            prompts,
            max_tokens,
            num_logprobs=num_logprobs,
            audios=audios,
        )

    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )


@pytest.mark.core_model
@pytest.mark.parametrize("parallel_kwargs", PARALLEL_SMOKE_CASES)
def test_moss_audio_parallel_smoke(vllm_runner, parallel_kwargs) -> None:
    model = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"
    required_gpus = parallel_kwargs.get(
        "tensor_parallel_size", 1
    ) * parallel_kwargs.get("pipeline_parallel_size", 1)
    if current_platform.device_count() < required_gpus:
        # TP/PP integration smoke runs on local or multi-GPU CI only.
        pytest.skip(f"Requires at least {required_gpus} GPUs")

    model_info = HF_EXAMPLE_MODELS.find_hf_info(model)
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")

    prompts = [f"{MOSS_AUDIO_PLACEHOLDER}\nBriefly describe this audio."]
    audios = [[AudioAsset("mary_had_lamb").audio_and_sample_rate[0]]]

    with vllm_runner(
        model,
        dtype="half",
        enforce_eager=True,
        max_model_len=1024,
        limit_mm_per_prompt={"audio": 1},
        trust_remote_code=True,
        **parallel_kwargs,
    ) as vllm_model:
        outputs = vllm_model.generate_greedy(
            prompts,
            max_tokens=4,
            audios=audios,
        )

    assert len(outputs) == 1
    assert len(outputs[0][1]) > 0
