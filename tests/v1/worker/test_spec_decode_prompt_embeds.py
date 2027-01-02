# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import LlamaConfig, MBartConfig, Qwen3Config

from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.interfaces import SupportsMultiModalEmbeddings
from vllm.model_executor.models.nemotron_parse3_5_mtp import ParseAuxMTPModel
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.spec_decode import speculator as base_spec_module
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import speculator as mtp_module
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    StandaloneARSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as ar_module
from vllm.v1.worker.gpu.states import RequestState

_DEVICE = torch.device("cpu")
_HIDDEN_SIZE = 8


class _TextDraftModel(torch.nn.Module):
    def embed_input_ids(self, input_ids):
        return input_ids.float().unsqueeze(1).expand(-1, _HIDDEN_SIZE)

    def forward(self, *, input_ids, positions, hidden_states, inputs_embeds):
        self.forwarded_embeds = (
            inputs_embeds.clone() if inputs_embeds is not None else None
        )
        return self.forwarded_embeds if inputs_embeds is not None else hidden_states

    def compute_logits(self, hidden_states):
        return hidden_states


class _MultimodalDraftModel(torch.nn.Module, SupportsMultiModalEmbeddings):
    def embed_input_ids(
        self, input_ids, multimodal_embeddings=None, *, is_multimodal=None
    ):
        raise AssertionError("load_model should not embed tokens")


class _TargetDependentSpeculator(ar_module.TargetDependentARSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        return _TextDraftModel()


class _MultiModuleSpeculator(mtp_module.MultiModuleMTPSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        return _TextDraftModel()


class _CPUBufferPool:
    def __init__(self, *args):
        pass

    def copy_to_uva(self, array):
        return torch.from_numpy(array)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("spec-decode-prompt-embeds")
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=_HIDDEN_SIZE,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    ).save_pretrained(path)
    return str(path)


def _config(model_path, method=None, enable_prompt_embeds=True, draft_model_path=None):
    model_config = ModelConfig(
        model_path,
        dtype="float32",
        max_model_len=32,
        enforce_eager=True,
        skip_tokenizer_init=True,
        enable_prompt_embeds=enable_prompt_embeds,
    )
    parallel_config = ParallelConfig()
    spec_config = None
    if method is not None:
        spec_config = SpeculativeConfig(
            method=method,
            model=draft_model_path or model_path,
            num_speculative_tokens=2,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig.default_factory(
            max_model_len=32, max_num_seqs=1, max_num_batched_tokens=4
        ),
        speculative_config=spec_config,
        device_config=DeviceConfig(device="cpu"),
    )


@pytest.mark.parametrize(
    ("method", "enabled", "draft_model", "expected"),
    [
        ("mtp", True, _TextDraftModel, True),
        ("eagle3", True, _TextDraftModel, True),
        ("mtp", False, _TextDraftModel, False),
        ("eagle", True, _TextDraftModel, False),
        ("eagle", True, _MultimodalDraftModel, True),
        ("mtp", True, torch.nn.Module, False),
    ],
)
def test_load_model_detects_prompt_embeds_support(
    model_path, monkeypatch, method, enabled, draft_model, expected
):
    drafter = _TargetDependentSpeculator(_config(model_path, method, enabled), _DEVICE)
    monkeypatch.setattr(
        drafter, "load_draft_model", lambda target, attn_layers: draft_model()
    )
    drafter.load_model(torch.nn.Module())

    assert drafter.supports_prompt_embeds is expected
    assert (drafter.inputs_embeds is not None) is expected


@pytest.mark.parametrize(
    ("method", "speculator_cls"),
    [("dflash", DFlashSpeculator), ("draft_model", StandaloneARSpeculator)],
)
def test_parallel_and_standalone_drafters_disable_prompt_embeds(
    model_path, tmp_path, monkeypatch, method, speculator_cls
):
    draft_model_path = None
    if method == "dflash":
        Qwen3Config(
            architectures=["DFlashDraftModel"],
            hidden_size=_HIDDEN_SIZE,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            dflash_config={"mask_token_id": 0},
        ).save_pretrained(tmp_path)
        draft_model_path = str(tmp_path)
    config = _config(model_path, method, draft_model_path=draft_model_path)
    drafter = speculator_cls(config, _DEVICE)
    monkeypatch.setattr(
        drafter, "load_draft_model", lambda target, attn_layers: _TextDraftModel()
    )
    drafter.load_model(torch.nn.Module())

    assert not drafter.supports_prompt_embeds


def test_load_model_rejects_mismatched_prompt_embedding_widths(model_path, monkeypatch):
    config = _config(model_path, "mtp")
    draft_config = config.speculative_config.draft_model_config
    monkeypatch.setattr(
        draft_config.hf_text_config,
        "word_embed_proj_dim",
        _HIDDEN_SIZE + 1,
        raising=False,
    )
    drafter = _TargetDependentSpeculator(config, _DEVICE)
    drafter.load_model(torch.nn.Module())

    assert not drafter.supports_prompt_embeds
    assert drafter.inputs_embeds is None


@pytest.mark.parametrize(
    ("speculator_cls", "expected_support"),
    [(_TargetDependentSpeculator, True), (_MultiModuleSpeculator, False)],
)
def test_load_model_with_hc_residual_width(
    model_path, monkeypatch, speculator_cls, expected_support
):
    config = _config(model_path, "mtp")
    monkeypatch.setattr(base_spec_module, "_target_feeds_hc_residual", lambda _: True)
    draft_config = config.speculative_config.draft_model_config
    monkeypatch.setattr(draft_config.hf_config, "hc_mult", 4, raising=False)
    drafter = speculator_cls(config, _DEVICE)
    drafter.load_model(torch.nn.Module())

    assert drafter.hidden_size == 4 * _HIDDEN_SIZE
    assert drafter.inputs_embeds_size == _HIDDEN_SIZE
    assert drafter.supports_prompt_embeds is expected_support
    if expected_support:
        assert drafter.inputs_embeds.shape == (drafter.max_num_tokens, _HIDDEN_SIZE)
    else:
        assert drafter.inputs_embeds is None
        assert drafter.cached_draft_input_embeds is None


def test_parse_aux_mtp_uses_supplied_prompt_embeddings(model_path, dist_init):
    config = _config(model_path)
    config.model_config.hf_config.decoder = MBartConfig(
        vocab_size=4, d_model=_HIDDEN_SIZE
    )
    drafter = ParseAuxMTPModel(vllm_config=config)
    torch.nn.init.zeros_(drafter.model.embed_tokens.weight)
    for layer in (drafter.model.extra_proj, drafter.model.extra_head):
        torch.nn.init.eye_(layer.weight)
        torch.nn.init.zeros_(layer.bias)

    input_ids = torch.tensor([1])
    positions = torch.zeros_like(input_ids)
    hidden_states = torch.ones(1, _HIDDEN_SIZE)
    inputs_embeds = torch.full_like(hidden_states, 2)
    torch.testing.assert_close(
        drafter(input_ids, positions, hidden_states), hidden_states
    )
    torch.testing.assert_close(
        drafter(input_ids, positions, hidden_states, inputs_embeds=inputs_embeds),
        hidden_states + inputs_embeds,
    )


@pytest.mark.parametrize("has_prefill", [False, True])
@pytest.mark.parametrize("has_prompt_embeds", [False, True])
def test_prepare_draft_prompt_embeds_requires_live_embeds_and_prefill(
    model_path, monkeypatch, has_prefill, has_prompt_embeds
):
    monkeypatch.setattr(buffer_utils, "UvaBufferPool", _CPUBufferPool)
    state = DefaultModelState(_config(model_path), torch.nn.Module(), None, _DEVICE)
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, _DEVICE))
    batch.has_prefill = has_prefill
    if has_prompt_embeds:
        state.add_request(
            0,
            NewRequestData(
                req_id=batch.req_ids[0],
                prompt_token_ids=None,
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                packed_block_ids=(),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[0, 0],
                prompt_embeds=torch.ones(2, _HIDDEN_SIZE),
            ),
        )

    overlay = state.prepare_draft_prompt_embeds(batch)

    assert (overlay is not None) is (has_prompt_embeds and has_prefill)


@pytest.mark.skipif(
    not (
        torch.accelerator.is_available()
        and (current_platform.is_cuda_alike() or current_platform.is_xpu())
    ),
    reason="PromptEmbedsState overlay kernel requires a CUDA-alike or XPU device",
)
@pytest.mark.parametrize("run_draft", [False, True])
def test_default_model_state_frees_prompt_embeds_after_draft(model_path, run_draft):
    device = torch.device(current_platform.device_type)
    config = _config(model_path)
    state = DefaultModelState(config, _TextDraftModel(), None, device)
    state.defer_prompt_embeds_free = True
    req_states = RequestState(
        max_num_reqs=1,
        max_model_len=32,
        max_num_batched_tokens=4,
        num_speculative_steps=2,
        vocab_size=config.model_config.get_vocab_size(),
        device=device,
    )
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, device))
    batch.has_prefill = True
    req_id = batch.req_ids[0]
    embeds = torch.arange(2 * _HIDDEN_SIZE, dtype=torch.float32).view(2, _HIDDEN_SIZE)
    state.add_request(
        0,
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=None,
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            packed_block_ids=(),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[0, 0],
            prompt_embeds=embeds,
        ),
    )
    state.apply_staged_writes()

    target = state.prepare_inputs_embeds({}, batch, req_states)
    torch.testing.assert_close(target, embeds.to(device), atol=0, rtol=0)
    prompt_state = state.prompt_embeds_state
    assert prompt_state is not None and prompt_state.free_after_prefill
    assert req_id in prompt_state.tensors
    if run_draft:
        draft = torch.zeros_like(target)
        overlay = state.prepare_draft_prompt_embeds(batch)
        assert overlay is not None
        overlay(batch, draft)
        expected = torch.cat((embeds[1:], torch.zeros_like(embeds[:1]))).to(device)
        torch.testing.assert_close(draft, expected, atol=0, rtol=0)
        assert req_id in prompt_state.tensors

    state.finish_draft_prompt_embeds(batch)
    assert req_id not in prompt_state.tensors
    assert state.prepare_draft_prompt_embeds(batch) is None


@pytest.fixture
def text_drafter(model_path):
    drafter = _TargetDependentSpeculator(_config(model_path, "mtp"), _DEVICE)
    drafter.load_model(torch.nn.Module())
    assert not drafter.supports_mm_inputs
    assert drafter.supports_prompt_embeds
    drafter.input_buffers.input_ids[:2] = torch.tensor([1, 2])
    return drafter


def test_target_dependent_run_model_overlays_text_embeddings(text_drafter):
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, _DEVICE))

    def overlay(input_batch, embeds):
        assert input_batch is batch
        torch.testing.assert_close(
            embeds[:2], torch.tensor([[1.0], [2.0]]).expand(2, _HIDDEN_SIZE)
        )
        embeds[0].fill_(-5)

    expected = torch.tensor([[-5.0], [2.0]]).expand(2, _HIDDEN_SIZE)
    text_drafter._prepare_prefill_inputs_embeds(2, batch, None, overlay)
    torch.testing.assert_close(text_drafter.inputs_embeds[:2], expected)

    text_drafter._prefill(1, 2, None, None, None, skip_sample=True)
    torch.testing.assert_close(text_drafter.model.forwarded_embeds, expected)


def test_target_dependent_decode_reembeds_tokens_without_overlay(
    text_drafter, monkeypatch
):
    monkeypatch.setattr(ar_module, "update_draft_inputs", lambda *args, **kwargs: None)
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, _DEVICE))

    def overlay(input_batch, embeds):
        assert input_batch is batch
        embeds[0].fill_(-5)

    text_drafter._prepare_prefill_inputs_embeds(2, batch, None, overlay)
    text_drafter._prefill(1, 2, None, None, None, skip_sample=True)
    text_drafter.input_buffers.input_ids[0] = 3
    text_drafter._decode(1, 1, None, None, None, CUDAGraphMode.NONE, 2)

    torch.testing.assert_close(
        text_drafter.model.forwarded_embeds, torch.full((1, _HIDDEN_SIZE), 3.0)
    )


def test_multi_module_mtp_overlays_before_preparing_cached_inputs(
    model_path, monkeypatch
):
    drafter = _MultiModuleSpeculator(_config(model_path, "mtp"), _DEVICE)
    drafter.load_model(torch.nn.Module())
    batch = InputBatch.make_dummy(1, 2, InputBuffers(1, 2, _DEVICE))
    batch.has_prefill = True
    drafter.input_buffers.input_ids[:2] = torch.tensor([1, 2])
    monkeypatch.setattr(mtp_module, "prepare_input_buffers", lambda *args: None)
    prepared = []

    def prepare_hidden_states(
        num_reqs,
        max_query_len,
        hidden_states,
        target_hidden_states,
        cached_hidden_states,
        num_cached_tokens,
        input_embeds,
        *args,
    ):
        prepared.append(input_embeds[:2].clone())

    monkeypatch.setattr(
        mtp_module, "prepare_input_hidden_states_and_embeddings", prepare_hidden_states
    )

    def overlay(input_batch, embeds):
        assert input_batch is batch
        embeds[0].fill_(-5)

    drafter._prepare_inputs(
        torch.zeros(2, _HIDDEN_SIZE),
        batch,
        2,
        2,
        torch.ones(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.tensor([2]),
        torch.zeros(2, 1, dtype=torch.int32),
        prompt_embeds_overlay=overlay,
    )

    (embeds,) = prepared
    expected = torch.tensor([[-5.0], [2.0]]).expand(2, _HIDDEN_SIZE)
    torch.testing.assert_close(embeds, expected)
