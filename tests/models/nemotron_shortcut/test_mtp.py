# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP head drafts from the target's input stream, where image and video
positions hold the vision embeddings."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models import supports_multimodal_embeddings
from vllm.models.nemotron_shortcut.nvidia.mtp import NemotronShortcutMTP


def test_mtp_merges_multimodal_embeddings():
    assert supports_multimodal_embeddings(NemotronShortcutMTP)
    table = torch.arange(8, dtype=torch.float32).repeat(3, 1).T  # row i holds i
    drafter = SimpleNamespace(get_input_embeddings=lambda input_ids: table[input_ids])
    input_ids = torch.tensor([1, 5, 6, 2])

    text_only = NemotronShortcutMTP.embed_input_ids(drafter, input_ids)
    assert torch.equal(text_only, table[input_ids])

    mm_embeds = [torch.full((2, 3), -1.0)]
    is_multimodal = torch.tensor([False, True, True, False])
    merged = NemotronShortcutMTP.embed_input_ids(
        drafter, input_ids, mm_embeds, is_multimodal=is_multimodal
    )
    assert torch.equal(merged[[0, 3]], table[[1, 2]])
    assert torch.equal(merged[[1, 2]], mm_embeds[0])

    with pytest.raises(ValueError, match="is_multimodal"):
        NemotronShortcutMTP.embed_input_ids(drafter, input_ids, mm_embeds)


@pytest.fixture
def mtp_checkpoint(tmp_path, dist_init):
    """Save real target and MTP tensors before post-load processing."""
    from safetensors.torch import save_file
    from transformers.models.pixtral import PixtralVisionConfig

    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    from .configuration_nemotron4 import Nemotron4Config
    from .utils import make_config

    text = make_config(
        layer_types=["linear_attention", "full_attention", "mlp"],
        hidden_size=512,
        head_dim=128,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        num_nextn_predict_layers=1,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    Nemotron4Config.register_for_auto_class()
    Nemotron4Config(
        text_config=text,
        vision_config=PixtralVisionConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
        ),
        image_token_id=text.vocab_size - 1,
        spatial_merge_size=2,
        vision_feature_layer=-1,
        multimodal_projector_bias=False,
        projector_hidden_act="gelu_fast",
        projector_norm_eps=1e-5,
    ).save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        enforce_eager=True,
        moe_backend="triton",
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        limit_mm_per_prompt={"image": 0, "video": 0},
    ).create_engine_config()
    weights = {}
    torch.manual_seed(0)
    with (
        torch.inference_mode(),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        target = initialize_model(config)
        draft = initialize_model(config, model_class=NemotronShortcutMTP)
        for model in (target, draft):
            for name, param in model.named_parameters():
                param.uniform_(-0.01, 0.01)
                if "norm" in name and param.ndim == 1:
                    param.fill_(1)
                if model is target:
                    name = name.replace(
                        "language_model.model.", "model.language_model."
                    )
                    name = name.replace("language_model.lm_head.", "lm_head.")
                    for prefix in ("vision_tower", "multi_modal_projector"):
                        if name.startswith(prefix + "."):
                            name = "model." + name
                elif name.startswith("model.embed_tokens.") or name.startswith(
                    "lm_head."
                ):
                    continue
                else:
                    name = "model.language_model.mtp." + name.removeprefix("model.")
                name = name.replace(
                    ".experts.routed_experts.w13_weight", ".experts.up_proj"
                )
                name = name.replace(
                    ".experts.routed_experts.w2_weight", ".experts.down_proj"
                )
                weights[name] = param.detach().cpu().contiguous()
    save_file(weights, tmp_path / "model.safetensors")
    return tmp_path


def _draft_reload_state(worker) -> bytes:
    target, draft = worker.get_model(), worker.get_draft_model()
    language_model = target.get_language_model()
    assert draft.lm_head is language_model.lm_head
    target_params = set(target.parameters())
    return pickle.dumps(
        (
            {
                n: (p.data_ptr(), p.detach().cpu().clone())
                for n, p in target.named_parameters()
            },
            {
                n: (p.data_ptr(), p.detach().cpu().clone())
                for n, p in draft.named_parameters()
            },
            {n for n, p in draft.named_parameters() if p in target_params},
        )
    )


def _load_draft_checkpoint(worker):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader import DefaultModelLoader

    config = worker.speculative_config.draft_model_config
    draft = worker.get_draft_model()
    loader = DefaultModelLoader(worker.vllm_config.load_config)
    language_model = worker.get_model().get_language_model()
    own_embed = draft.model.embed_tokens is not language_model.model.embed_tokens
    weights = (
        (name, value * 1.01)
        for name, value in loader.get_all_weights(config, draft)
        if name.startswith("model.language_model.mtp.")
        or (own_embed and name.startswith("model.language_model.embed_tokens."))
    )
    with set_current_vllm_config(worker.vllm_config):
        draft.load_weights(weights)


def test_draft_only_reload_preserves_target_weights(
    mtp_checkpoint, vllm_runner, monkeypatch
):
    """Reload MTP-owned weights without resending the shared target tensors."""
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        str(mtp_checkpoint),
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        load_format="safetensors",
        enforce_eager=True,
        moe_backend="triton",
        block_size=None,
        max_model_len=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=256 * 1024**2,
        kernel_config={"enable_jit_warmup": False, "enable_flashinfer_autotune": False},
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        weight_transfer_config={"backend": "ipc"},
        disable_log_stats=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as runner:
        runner.llm.init_weight_transfer_engine({"init_info": {"packed": False}})
        before = [
            pickle.loads(s) for s in runner.llm.collective_rpc(_draft_reload_state)
        ]
        runner.llm.start_draft_weight_update()
        runner.llm.collective_rpc(_load_draft_checkpoint)
        runner.llm.finish_weight_update()
        after = [
            pickle.loads(s) for s in runner.llm.collective_rpc(_draft_reload_state)
        ]
        for (old_target, old_draft, shared), (new_target, new_draft, new_shared) in zip(
            before, after
        ):
            assert shared == new_shared
            for name, (ptr, value) in old_target.items():
                assert new_target[name][0] == ptr
                torch.testing.assert_close(new_target[name][1], value, atol=0, rtol=0)
            for name, (ptr, value) in old_draft.items():
                assert new_draft[name][0] == ptr
                if name not in shared:
                    value = value * 1.01
                torch.testing.assert_close(new_draft[name][1], value, atol=0, rtol=0)
        (output,) = runner.llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}],
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
        assert len(output.outputs[0].token_ids) == 8
        metrics = {m.name: m for m in runner.llm.get_metrics()}
        assert metrics["vllm:spec_decode_num_drafts"].value > 0
