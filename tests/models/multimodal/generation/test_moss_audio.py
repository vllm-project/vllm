# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from vllm.assets.audio import AudioAsset
from vllm.model_executor.models.moss_audio import (
    MOSS_AUDIO_BOS_TOKEN,
    MOSS_AUDIO_EOS_TOKEN,
    MOSS_AUDIO_PLACEHOLDER,
    MOSS_AUDIO_TOKEN,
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
    """Batches match per-clip encoding without blocking on the GPU."""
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
        deepstack_encoder_layer_indexes=[0, 1],
    )
    encoder = MossAudioEncoder(config).to(current_platform.device_type).eval()
    for parameter in encoder.parameters():
        parameter.normal_(std=0.2)

    # Capturing one layer each keeps the expected values independent of layer order.
    references = []
    for layer_idx in config.deepstack_encoder_layer_indexes:
        reference = MossAudioEncoder(
            replace(config, deepstack_encoder_layer_indexes=[layer_idx])
        )
        reference.load_state_dict(encoder.state_dict())
        references.append(reference.to(current_platform.device_type).eval())

    def encode_clip(clip: torch.Tensor, length: int) -> list[torch.Tensor]:
        outputs = [ref(clip[None], torch.tensor([length])) for ref in references]
        return [outputs[0][0], *(deepstack[0] for _, deepstack in outputs)]

    # Multiples of 8 keep the strided convolutions from reading past a clip's end.
    lengths = [8, 24, 40, 64]
    features = torch.randn(
        4, config.num_mel_bins, 64, device=current_platform.device_type
    )
    for args, clip_lengths in (
        ((features, torch.tensor(lengths)), lengths),
        ((features,), [64] * 4),
        ((features[0],), [64]),
    ):
        clips = [encode_clip(*clip) for clip in zip(features, clip_lengths)]
        expected = [torch.cat(parts, dim=1) for parts in zip(*clips)]
        previous_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            hidden, deepstack = encoder(*args)
        finally:
            torch.cuda.set_sync_debug_mode(previous_mode)
        torch.testing.assert_close([hidden, *deepstack], expected, rtol=1e-4, atol=1e-4)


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


def _create_tiny_moss_audio_checkpoint(model_dir: Path) -> None:
    """Create a deterministic tiny MOSS-Audio checkpoint with DeepStack."""
    (model_dir / "configuration_moss_audio.py").write_text(
        "from transformers import PreTrainedConfig, Qwen3Config\n"
        "\n"
        "class MossAudioConfig(PreTrainedConfig):\n"
        "    model_type = 'moss_audio'\n"
        "    is_composition = True\n"
        "    def __init__(self, audio_config=None, language_config=None,\n"
        "                 adapter_hidden_size=128, ignore_index=-100,\n"
        "                 deepstack_num_inject_layers=2, **kwargs):\n"
        "        self.audio_config = audio_config or {}\n"
        "        self.language_config = (\n"
        "            Qwen3Config(**language_config)\n"
        "            if isinstance(language_config, dict)\n"
        "            else language_config\n"
        "        )\n"
        "        self.adapter_hidden_size = adapter_hidden_size\n"
        "        self.ignore_index = ignore_index\n"
        "        self.deepstack_num_inject_layers = deepstack_num_inject_layers\n"
        "        for k in ('num_hidden_layers', 'eos_token_id', 'bos_token_id',\n"
        "                  'vocab_size'):\n"
        "            kwargs.setdefault(k, getattr(self.language_config, k, None))\n"
        "        kwargs.setdefault('tie_word_embeddings', False)\n"
        "        super().__init__(**kwargs)\n"
        "    def get_text_config(self, decoder=False):\n"
        "        return self.language_config\n"
    )

    vocab_size, hidden_size, inter_size, head_dim = 256, 64, 128, 32
    cfg = {
        "architectures": ["MossAudioModel"],
        "model_type": "moss_audio",
        "auto_map": {"AutoConfig": "configuration_moss_audio.MossAudioConfig"},
        "adapter_hidden_size": inter_size,
        "deepstack_num_inject_layers": 2,
        "audio_config": {
            "d_model": hidden_size,
            "output_dim": hidden_size,
            "num_mel_bins": 128,
            "encoder_layers": 2,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": inter_size,
            "downsample_rate": 8,
            "downsample_hidden_size": 16,
            "encoder_attention_window_size": 100,
            "max_source_positions": 1500,
            "n_window": 16,
            "conv_chunksize": 4,
            "deepstack_encoder_layer_indexes": [0, 1],
        },
        "language_config": {
            "model_type": "qwen3",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": head_dim,
            "max_position_embeddings": 512,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-6,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg))

    special = [MOSS_AUDIO_TOKEN, MOSS_AUDIO_BOS_TOKEN, MOSS_AUDIO_EOS_TOKEN]
    words = ["[UNK]", *special, "Describe", "this", "audio", "Hello", "world"]
    vocab = {tok: i for i, tok in enumerate(words)}
    for i in range(len(vocab), vocab_size):
        vocab[f"tok_{i}"] = i
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    TokenizersBackend(
        tokenizer_object=tok,
        unk_token="[UNK]",
        additional_special_tokens=special,
    ).save_pretrained(model_dir)

    gen = torch.Generator().manual_seed(1234)

    def w(shape: tuple[int, ...], std: float = 0.15) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)

    def ones(n: int) -> torch.Tensor:
        return torch.ones(n, dtype=torch.bfloat16)

    def zeros(n: int) -> torch.Tensor:
        return torch.zeros(n, dtype=torch.bfloat16)

    sd: dict[str, torch.Tensor] = {
        "audio_encoder.conv1.weight": w((16, 1, 3, 3), 0.2),
        "audio_encoder.conv1.bias": w((16,), 0.05),
        "audio_encoder.conv2.weight": w((16, 16, 3, 3), 0.2),
        "audio_encoder.conv2.bias": w((16,), 0.05),
        "audio_encoder.conv3.weight": w((16, 16, 3, 3), 0.2),
        "audio_encoder.conv3.bias": w((16,), 0.05),
        "audio_encoder.stem_proj.weight": w((hidden_size, 16 * 16), 0.1),
        "audio_encoder.stem_proj.bias": w((hidden_size,), 0.05),
        "audio_encoder.layer_norm.weight": ones(hidden_size),
        "audio_encoder.layer_norm.bias": zeros(hidden_size),
        "audio_adapter.gate_proj.weight": w((inter_size, hidden_size), 0.2),
        "audio_adapter.up_proj.weight": w((inter_size, hidden_size), 0.2),
        "audio_adapter.down_proj.weight": w((hidden_size, inter_size), 0.2),
        "language_model.model.embed_tokens.weight": w((vocab_size, hidden_size), 0.1),
        "language_model.lm_head.weight": w((vocab_size, hidden_size), 0.2),
        "language_model.model.norm.weight": ones(hidden_size),
    }
    for i in range(2):
        pfx = f"audio_encoder.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[f"{pfx}.self_attn.{proj}.weight"] = w((hidden_size, hidden_size))
            if proj != "k_proj":
                sd[f"{pfx}.self_attn.{proj}.bias"] = w((hidden_size,), 0.05)
        sd[f"{pfx}.self_attn_layer_norm.weight"] = ones(hidden_size)
        sd[f"{pfx}.self_attn_layer_norm.bias"] = zeros(hidden_size)
        sd[f"{pfx}.fc1.weight"] = w((inter_size, hidden_size))
        sd[f"{pfx}.fc1.bias"] = w((inter_size,), 0.05)
        sd[f"{pfx}.fc2.weight"] = w((hidden_size, inter_size))
        sd[f"{pfx}.fc2.bias"] = w((hidden_size,), 0.05)
        sd[f"{pfx}.final_layer_norm.weight"] = ones(hidden_size)
        sd[f"{pfx}.final_layer_norm.bias"] = zeros(hidden_size)
        ds_pfx = f"deepstack_audio_merger_list.{i}"
        sd[f"{ds_pfx}.gate_proj.weight"] = w((inter_size, hidden_size), 0.8)
        sd[f"{ds_pfx}.up_proj.weight"] = w((inter_size, hidden_size), 0.8)
        sd[f"{ds_pfx}.down_proj.weight"] = w((hidden_size, inter_size), 0.8)
    for i in range(4):
        pfx = f"language_model.model.layers.{i}"
        sd[f"{pfx}.input_layernorm.weight"] = ones(hidden_size)
        sd[f"{pfx}.post_attention_layernorm.weight"] = ones(hidden_size)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"{pfx}.self_attn.{proj}.weight"] = w((hidden_size, hidden_size))
        sd[f"{pfx}.self_attn.q_norm.weight"] = ones(head_dim)
        sd[f"{pfx}.self_attn.k_norm.weight"] = ones(head_dim)
        sd[f"{pfx}.mlp.gate_proj.weight"] = w((inter_size, hidden_size))
        sd[f"{pfx}.mlp.up_proj.weight"] = w((inter_size, hidden_size))
        sd[f"{pfx}.mlp.down_proj.weight"] = w((hidden_size, inter_size))
    save_file(sd, str(model_dir / "model.safetensors"))


@pytest.mark.core_model
def test_moss_audio_deepstack_compiled_matches_eager(
    vllm_runner, tmp_path: Path
) -> None:
    """Compiled + CUDA-graph execution must match eager DeepStack outputs."""
    _create_tiny_moss_audio_checkpoint(tmp_path)

    sr = 16000
    audio_padded = (np.sin(np.linspace(0, 100, sr)).astype(np.float32), sr)
    audio_unpadded = (np.sin(np.linspace(0, 400, sr * 4)).astype(np.float32), sr)
    audio_prompt = f"{MOSS_AUDIO_PLACEHOLDER} Describe this audio"
    text_prompt = "Hello world"

    def run(enforce_eager: bool):
        extra_kwargs = (
            {}
            if enforce_eager
            else {
                "compilation_config": {
                    "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]
                }
            }
        )
        with vllm_runner(
            str(tmp_path),
            dtype="bfloat16",
            enforce_eager=enforce_eager,
            max_model_len=256,
            max_num_seqs=8,
            gpu_memory_utilization=0.35,
            limit_mm_per_prompt={"audio": 1},
            mm_processor_kwargs={
                "audio_token_id": 1,
                "audio_start_id": 2,
                "audio_end_id": 3,
            },
            trust_remote_code=True,
            **extra_kwargs,
        ) as vllm_model:
            # Sequential requests exercise padded piecewise CG (18 -> 24),
            # unpadded compiled prefill (~55 > 32), and post-audio text-only.
            out_padded = vllm_model.generate_greedy_logprobs(
                [audio_prompt], max_tokens=4, num_logprobs=5, audios=[[audio_padded]]
            )
            out_unpadded = vllm_model.generate_greedy_logprobs(
                [audio_prompt], max_tokens=4, num_logprobs=5, audios=[[audio_unpadded]]
            )
            out_text = vllm_model.generate_greedy_logprobs(
                [text_prompt], max_tokens=4, num_logprobs=5
            )
            return [*out_padded, *out_unpadded, *out_text]

    eager_outputs = run(enforce_eager=True)
    compiled_outputs = run(enforce_eager=False)

    check_logprobs_close(
        outputs_0_lst=eager_outputs,
        outputs_1_lst=compiled_outputs,
        name_0="eager",
        name_1="compiled",
    )
