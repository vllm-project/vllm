# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import sys

import pytest

from vllm.assets.video import VideoAsset
from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.multimodal.utils import encode_video_url
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.renderers.hf import HfRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.params import (
    EMPTY_MM_PARAMS,
    ChatParams,
    MMParams,
    RawMMParams,
    TokenizeParams,
)
from vllm.renderers.types import MultiModalRequestPolicy
from vllm.tokenizers.registry import cached_tokenizer_from_config

# Sentinel distinguishing "key absent" from an explicit `None`/`{}`.
_UNSET = object()

DEFAULT_KW = {"image": {"num_frames": 32, "fps": 2}}
REQ_KW = {"image": {"num_frames": 16}}
MERGED_KW = {"image": {"num_frames": 16, "fps": 2}}
MODEL_DEFAULT_KW = {"image": {"image_mode": "RGB", "rgba_background_color": [1, 2, 3]}}
MODEL_REQUEST_KW = {"image": {"image_mode": None}}
MODEL_MERGED_KW = {"image": {"image_mode": None, "rgba_background_color": [1, 2, 3]}}


def _make_model_config() -> ModelConfig:
    model_config = ModelConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
        max_model_len=4096,
    )
    model_config.multimodal_config = MultiModalConfig(media_io_kwargs=MODEL_DEFAULT_KW)
    return model_config


@pytest.fixture(scope="module")
def model_config_with_media_io_defaults() -> ModelConfig:
    return _make_model_config()


# =========================================================================
# Stub renderer -- skips the heavyweight BaseRenderer.__init__
# =========================================================================
class _StubRenderer(BaseRenderer):
    """Captures what the downstream stages of each render path receive."""

    tokenize_in_chat_template = False

    def __init__(self, rendered_prompt=None, model_config=None):
        # Deliberately no super().__init__: none of the tested paths touch
        # the resources, tokenizer, or cache created there.
        self._applied_extras: list[dict] = []
        self._chat_params_seen: list[ChatParams] = []
        self._mm_params_seen: list[MMParams] = []
        self._eng_prompts: list = []
        self.tokenizer = None
        if model_config is not None:
            self.model_config = model_config
        # The dict `render_messages` hands back. The chat-path merge helper
        # only touches prompts that carry multimodal payload, so tests for it
        # need a prompt that has `multi_modal_data`/`multi_modal_uuids`.
        self._rendered_prompt = (
            {"prompt_token_ids": [1]} if rendered_prompt is None else rendered_prompt
        )

    # -- chat downstream stages --------------------------------------
    def render_messages(self, messages, params, mm_params=EMPTY_MM_PARAMS):
        self._chat_params_seen.append(params)
        self._mm_params_seen.append(mm_params)
        # Shallow copy so the caller's fixture dict is never mutated by the
        # chat merge helper.
        return [], dict(self._rendered_prompt)

    # -- shared downstream stages ------------------------------------
    def tokenize_prompts(self, prompts, params):
        return list(prompts)

    async def tokenize_prompts_async(self, prompts, params):
        return list(prompts)

    def process_for_engine(
        self, prompt, arrival_time, *, skip_mm_cache=False, tok_params=None
    ):
        self._eng_prompts.append(prompt)
        return prompt

    async def process_for_engine_async(
        self, prompt, arrival_time, *, skip_mm_cache=False, tok_params=None
    ):
        self._eng_prompts.append(prompt)
        return prompt

    def _apply_prompt_params(self, prompts, mm_processor_kwargs, prompt_extras):
        self._applied_extras.append(dict(prompt_extras or {}))
        super()._apply_prompt_params(prompts, mm_processor_kwargs, prompt_extras)


# =========================================================================
# Builders / spies
# =========================================================================
def _render_chat(renderer, is_async, mm_params, prompt_extras=None):
    conversations = [[{"role": "user", "content": "hi"}]]
    kwargs = dict(mm_params=mm_params, prompt_extras=prompt_extras)
    if is_async:
        asyncio.run(
            renderer.render_chat_async(conversations, ChatParams(), object(), **kwargs)
        )
    else:
        renderer.render_chat(conversations, ChatParams(), object(), **kwargs)


def _render_cmpl(prompts, media_io_kwargs=_UNSET, is_async=False):
    renderer = _StubRenderer()
    kwargs = {}
    if media_io_kwargs is not _UNSET:
        kwargs["mm_params"] = RawMMParams(media_io_kwargs=media_io_kwargs)
    if is_async:
        asyncio.run(renderer.render_cmpl_async(prompts, object(), **kwargs))
    else:
        renderer.render_cmpl(prompts, object(), **kwargs)
    return renderer


def _install_merge_spy(monkeypatch):
    """Record `(defaults, overrides)` passed to `merge_media_io_kwargs`."""
    calls = []

    def spy(defaults, overrides):
        calls.append((defaults, overrides))
        return merge_media_io_kwargs(defaults, overrides)

    base_mod = sys.modules[BaseRenderer.__module__]
    monkeypatch.setattr(base_mod, "merge_media_io_kwargs", spy)
    return calls


@pytest.mark.asyncio
async def test_prepared_prompts_keep_token_limits_and_metadata(make_renderer):
    renderer = make_renderer()
    prompt = TokensPrompt(prompt_token_ids=[1, 2, 3])
    params = TokenizeParams(max_total_tokens=2)
    with pytest.raises(VLLMValidationError, match="maximum context length"):
        await renderer.render_prepared_prompts_async([prompt], params, arrival_time=1.0)

    (result,) = await renderer.render_prepared_prompts_async(
        [prompt],
        params.with_kwargs(truncate_prompt_tokens=2, truncation_side="right"),
        arrival_time=1.0,
        prompt_extras={"cache_salt": "salt"},
    )
    assert result["type"] == "token"
    assert result["prompt_token_ids"] == [1, 2]
    assert result["arrival_time"] == 1.0
    assert result["cache_salt"] == "salt"
    assert prompt == {"prompt_token_ids": [1, 2, 3]}


# =========================================================================
# Completion path
# =========================================================================
class TestCmplPath:
    """`render_cmpl` / `render_cmpl_async` contract.

    Request-level `media_io_kwargs` are merged into every multimodal
    completion prompt; `prompt_embeds` and text-only prompts are left
    untouched.  Priority is request > prompt default.
    """

    _run = staticmethod(_render_cmpl)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_multi_modal_data_merged(self, is_async):
        r = self._run([{"multi_modal_data": {"image": "<img>"}}], REQ_KW, is_async)
        assert r._eng_prompts[0]["media_io_kwargs"] == REQ_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_multi_modal_uuids_merged(self, is_async):
        r = self._run([{"multi_modal_uuids": {"image": ["uuid-0"]}}], REQ_KW, is_async)
        assert r._eng_prompts[0]["media_io_kwargs"] == REQ_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_text_only_untouched(self, is_async):
        r = self._run([{"prompt_token_ids": [1, 2]}], REQ_KW, is_async)
        assert "media_io_kwargs" not in r._eng_prompts[0]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_prompt_embeds_skipped(self, is_async):
        r = self._run([{"prompt_embeds": [[0.1, 0.2]]}], REQ_KW, is_async)
        assert "media_io_kwargs" not in r._eng_prompts[0]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_request_overrides_prompt_defaults(self, monkeypatch, is_async):
        calls = _install_merge_spy(monkeypatch)
        prompt = {
            "multi_modal_data": {"image": "<img>"},
            "media_io_kwargs": DEFAULT_KW,
        }
        r = self._run([prompt], REQ_KW, is_async)

        assert r._eng_prompts[0]["media_io_kwargs"] == MERGED_KW
        # (defaults=prompt-level, overrides=request-level)
        assert calls[-1] == (DEFAULT_KW, REQ_KW)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_request_preserves_per_prompt_overrides(self, make_renderer, is_async):
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"image": {"image_mode": "RGB", "timeout": 1}}
        )
        renderer = _StubRenderer(model_config=config)
        prompts = [
            {
                "multi_modal_data": {"image": "<img>"},
                "media_io_kwargs": {"image": {"image_mode": None}},
                "mm_processor_kwargs": {"num_crops": 2},
            },
            {"multi_modal_uuids": {"image": ["uuid-0"]}},
        ]
        mm_params = RawMMParams(media_io_kwargs={"image": {"timeout": 2}})
        if is_async:
            asyncio.run(
                renderer.render_cmpl_async(prompts, object(), mm_params=mm_params)
            )
        else:
            renderer.render_cmpl(prompts, object(), mm_params=mm_params)

        first, second = renderer._eng_prompts
        assert first["media_io_kwargs"]["image"] == {"image_mode": None, "timeout": 2}
        assert second["media_io_kwargs"]["image"] == {"image_mode": "RGB", "timeout": 2}
        assert first["mm_processor_kwargs"] == {"num_crops": 2}
        assert "mm_processor_kwargs" not in second

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_rejects_resolved_request_overrides(self, make_renderer, is_async):
        renderer = make_renderer()
        renderer.model_config.multimodal_config = MultiModalConfig(
            media_io_kwargs=MODEL_DEFAULT_KW
        )
        resolved = renderer.resolve_mm_params(
            RawMMParams(media_io_kwargs={"image": {"timeout": 2}})
        )
        prompt = TokensPrompt(
            prompt_token_ids=[1],
            multi_modal_uuids={"image": ["uuid-0"]},
            media_io_kwargs=MODEL_REQUEST_KW,
        )
        with pytest.raises(TypeError, match="RawMMParams"):
            if is_async:
                asyncio.run(renderer.render_cmpl_async([prompt], mm_params=resolved))
            else:
                renderer.render_cmpl([prompt], mm_params=resolved)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("key", ["media_io_kwargs", "mm_processor_kwargs"])
    def test_rejects_mm_extras_before_rendering_prompts(
        self, make_renderer, key, is_async
    ):
        renderer = make_renderer()
        extras = {key: REQ_KW}
        # The invalid extras must be rejected before the empty prompt batch.
        with pytest.raises(ValueError, match="mm_params"):
            if is_async:
                asyncio.run(renderer.render_cmpl_async([], prompt_extras=extras))
            else:
                renderer.render_cmpl([], prompt_extras=extras)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_unset_request_keeps_prompt_defaults(self, is_async):
        prompt = {
            "multi_modal_data": {"image": "<img>"},
            "media_io_kwargs": DEFAULT_KW,
        }
        r = self._run([prompt], _UNSET, is_async)
        assert r._eng_prompts[0]["media_io_kwargs"] == DEFAULT_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_empty_dict_is_noop(self, is_async):
        prompt = {
            "multi_modal_data": {"image": "<img>"},
            "media_io_kwargs": DEFAULT_KW,
        }
        r = self._run([prompt], {}, is_async)
        assert r._eng_prompts[0]["media_io_kwargs"] == DEFAULT_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_enc_dec_targets_merged_independently(self, is_async):
        enc = {"multi_modal_data": {"image": "<img>"}}
        dec = {"multi_modal_uuids": {"image": ["uuid-0"]}}
        prompt = {"encoder_prompt": enc, "decoder_prompt": dec}
        r = self._run([prompt], REQ_KW, is_async)

        out = r._eng_prompts[0]
        assert out["encoder_prompt"]["media_io_kwargs"] == REQ_KW
        assert out["decoder_prompt"]["media_io_kwargs"] == REQ_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_mixed_batch(self, is_async):
        prompts = [
            {"multi_modal_data": {"image": "<img>"}},
            {"prompt_token_ids": [1, 2]},
            {"prompt_embeds": [[0.1, 0.2]]},
        ]
        r = self._run(prompts, REQ_KW, is_async)
        assert r._eng_prompts[0]["media_io_kwargs"] == REQ_KW
        assert "media_io_kwargs" not in r._eng_prompts[1]
        assert "media_io_kwargs" not in r._eng_prompts[2]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_media_io_kwargs_not_forwarded_to_extras(self, is_async):
        r = self._run([{"multi_modal_data": {"image": "<img>"}}], REQ_KW, is_async)
        assert "media_io_kwargs" not in r._applied_extras[-1]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_prompt_extras_is_not_mutated(self, is_async, make_renderer):
        renderer = _StubRenderer(model_config=make_renderer().model_config)
        prompt: TokensPrompt = {
            "prompt_token_ids": [1],
            "multi_modal_data": {"image": "<img>"},
            "mm_processor_kwargs": {"num_crops": 2},
        }
        prompt_extras = {"cache_salt": "request-1"}
        mm_params = RawMMParams(media_io_kwargs=REQ_KW, mm_processor_kwargs={})

        if is_async:
            asyncio.run(
                renderer.render_cmpl_async(
                    [prompt],
                    object(),
                    mm_params=mm_params,
                    prompt_extras=prompt_extras,
                )
            )
        else:
            renderer.render_cmpl(
                [prompt],
                object(),
                mm_params=mm_params,
                prompt_extras=prompt_extras,
            )

        assert prompt_extras == {"cache_salt": "request-1"}
        assert renderer._applied_extras[-1] == prompt_extras
        assert renderer._eng_prompts[0]["mm_processor_kwargs"] == {}
        assert renderer._eng_prompts[0]["media_io_kwargs"] == REQ_KW
        assert renderer._eng_prompts[0]["cache_salt"] == "request-1"
        assert prompt["mm_processor_kwargs"] == {"num_crops": 2}

    def test_empty_prompts_raises(self):
        with pytest.raises(VLLMValidationError):
            self._run([], REQ_KW, is_async=False)
        with pytest.raises(VLLMValidationError):
            self._run([], REQ_KW, is_async=True)

    def test_sync_async_parity(self):
        prompt = {
            "multi_modal_data": {"image": "<img>"},
            "media_io_kwargs": DEFAULT_KW,
        }
        sync_r = self._run([prompt], REQ_KW, is_async=False)
        async_r = self._run([{**prompt}], REQ_KW, is_async=True)
        assert (
            sync_r._eng_prompts[0]["media_io_kwargs"]
            == async_r._eng_prompts[0]["media_io_kwargs"]
        )

    def test_model_defaults_applied_by_offline_renderer(
        self, model_config_with_media_io_defaults
    ):
        renderer = _StubRenderer(model_config=model_config_with_media_io_defaults)
        renderer.render_cmpl(
            [{"prompt": "hello", "multi_modal_data": {"image": "<img>"}}],
            object(),
        )

        assert renderer._eng_prompts[0]["media_io_kwargs"] == MODEL_DEFAULT_KW

    def test_online_renderer_forwards_request_media_io_kwargs(
        self, model_config_with_media_io_defaults
    ):
        model_config = model_config_with_media_io_defaults
        renderer = _StubRenderer(model_config=model_config)
        renderer.set_chat_template_config(None)
        renderer.set_mm_request_policy(
            MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        )
        online_renderer = OnlineRenderer(
            model_config=model_config,
            renderer=renderer,
            request_logger=None,
        )
        request = CompletionRequest(
            model=model_config.model,
            prompt="hello",
            media_io_kwargs=MODEL_REQUEST_KW,
        )

        outputs = asyncio.run(
            online_renderer.preprocess_cmpl(
                request,
                [{"prompt": "hello", "multi_modal_data": {"image": "<img>"}}],
                tok_params=object(),
            )
        )

        assert outputs[0]["media_io_kwargs"] == MODEL_MERGED_KW

    def test_online_renderer_chat_uses_model_defaults(
        self, model_config_with_media_io_defaults
    ):
        model_config = model_config_with_media_io_defaults
        renderer = _StubRenderer(
            rendered_prompt={"multi_modal_data": {"image": "<img>"}},
            model_config=model_config,
        )
        renderer.set_chat_template_config(None)
        renderer.set_mm_request_policy(
            MultiModalRequestPolicy(trust_request_mm_kwargs=True)
        )
        online_renderer = OnlineRenderer(
            model_config=model_config,
            renderer=renderer,
            request_logger=None,
        )
        request = ChatCompletionRequest(
            model=model_config.model,
            messages=[{"role": "user", "content": "hello"}],
            media_io_kwargs=MODEL_REQUEST_KW,
        )

        _, outputs = asyncio.run(
            online_renderer.preprocess_chat(
                request,
                request.messages,
                tok_params=object(),
            )
        )

        assert outputs[0]["media_io_kwargs"] == MODEL_MERGED_KW

    def test_model_defaults_applied_by_offline_chat_renderer(
        self, model_config_with_media_io_defaults
    ):
        renderer = _StubRenderer(
            rendered_prompt={"multi_modal_data": {"image": "<img>"}},
            model_config=model_config_with_media_io_defaults,
        )
        renderer.render_chat(
            [[{"role": "user", "content": "hello"}]],
            ChatParams(),
            object(),
        )

        assert renderer._eng_prompts[0]["media_io_kwargs"] == MODEL_DEFAULT_KW


# =========================================================================
# Prompt dict isolation
# =========================================================================
class TestPromptDictIsolation:
    """`render_prompt` must copy caller-owned prompt dicts.

    The downstream merge / extras stages write keys such as
    `media_io_kwargs` into the prompt. Returning the caller's object
    unchanged would leak those writes back, so reusing the same dict for a
    second request would pick up the first request's keys.
    """

    _run = staticmethod(_render_cmpl)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_reused_prompt_dict_not_polluted(self, is_async):
        prompt = {"multi_modal_data": {"image": "<img>"}}

        r1 = self._run([prompt], REQ_KW, is_async)
        # The caller's dict must be left alone.
        assert "media_io_kwargs" not in prompt
        assert r1._eng_prompts[-1]["media_io_kwargs"] == REQ_KW

        # A second request on the same dict, without request-level kwargs,
        # must not inherit the first request's media_io_kwargs.
        r2 = self._run([prompt], _UNSET, is_async)
        assert "media_io_kwargs" not in prompt
        assert "media_io_kwargs" not in r2._eng_prompts[-1]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_reused_enc_dec_prompt_dict_not_polluted(self, is_async):
        enc = {"multi_modal_data": {"image": "<img>"}}
        dec = {"multi_modal_uuids": {"image": ["uuid-0"]}}
        prompt = {"encoder_prompt": enc, "decoder_prompt": dec}

        r1 = self._run([prompt], REQ_KW, is_async)
        # Nested prompt dicts must not be mutated either.
        assert "media_io_kwargs" not in prompt
        assert "media_io_kwargs" not in enc
        assert "media_io_kwargs" not in dec
        assert r1._eng_prompts[-1]["encoder_prompt"]["media_io_kwargs"] == REQ_KW
        assert r1._eng_prompts[-1]["decoder_prompt"]["media_io_kwargs"] == REQ_KW

        r2 = self._run([prompt], _UNSET, is_async)
        assert "media_io_kwargs" not in r2._eng_prompts[-1]["encoder_prompt"]
        assert "media_io_kwargs" not in r2._eng_prompts[-1]["decoder_prompt"]


# =========================================================================
# Chat path
# =========================================================================
class TestChatPath:
    """Chat rendering resolves media defaults before parsing messages."""

    @staticmethod
    def _run(media_io_kwargs=None, model_config=None, is_async=False):
        renderer = _StubRenderer(model_config=model_config)
        mm_params = RawMMParams(media_io_kwargs=media_io_kwargs)
        _render_chat(renderer, is_async, mm_params)
        return renderer

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("key", ["media_io_kwargs", "mm_processor_kwargs"])
    def test_rejects_mm_extras_before_rendering_messages(self, key, is_async):
        renderer = _StubRenderer()
        with pytest.raises(ValueError, match="mm_params"):
            _render_chat(renderer, is_async, None, prompt_extras={key: REQ_KW})
        assert renderer._chat_params_seen == []

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize(
        ("override", "expected"), [(None, {"num_crops": 2}), ({}, {})]
    )
    def test_processor_kwargs_preserve_or_replace_prompt_defaults(
        self, make_renderer, is_async, override, expected
    ):
        prompt = {"prompt_token_ids": [1], "mm_processor_kwargs": {"num_crops": 2}}
        renderer = _StubRenderer(prompt, make_renderer().model_config)
        _render_chat(renderer, is_async, RawMMParams(mm_processor_kwargs=override))
        assert renderer._eng_prompts[0]["mm_processor_kwargs"] == expected

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("media", [None, {}, MODEL_REQUEST_KW])
    def test_explicit_mm_params_inherit_model_defaults(
        self, make_renderer, is_async, media
    ):
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(media_io_kwargs=MODEL_DEFAULT_KW)
        prompt = {"prompt_token_ids": [1], "multi_modal_data": {"image": "<img>"}}
        renderer = _StubRenderer(rendered_prompt=prompt, model_config=config)
        processor = {"num_crops": 2}
        mm_params = RawMMParams(media_io_kwargs=media, mm_processor_kwargs=processor)
        _render_chat(renderer, is_async, mm_params)

        expected = MODEL_MERGED_KW if media else MODEL_DEFAULT_KW
        assert renderer._mm_params_seen[-1].media_io_kwargs == expected
        assert renderer._mm_params_seen[-1].mm_processor_kwargs == processor
        assert renderer._eng_prompts[0]["media_io_kwargs"] == expected
        assert renderer._eng_prompts[0]["mm_processor_kwargs"] == processor

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_request_kwargs_merged_into_mm_params(self, is_async):
        r = self._run(REQ_KW, is_async=is_async)
        assert r._mm_params_seen[-1].media_io_kwargs == REQ_KW
        assert r._chat_params_seen[-1].chat_template_kwargs == {"tokenize": False}

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_request_overrides_chat_defaults(
        self, monkeypatch, is_async, make_renderer
    ):
        calls = _install_merge_spy(monkeypatch)
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(media_io_kwargs=DEFAULT_KW)
        r = self._run(REQ_KW, config, is_async)

        assert r._mm_params_seen[-1].media_io_kwargs == MERGED_KW
        assert calls[-1] == (DEFAULT_KW, REQ_KW)

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("request_kwargs", [None, {}])
    def test_unset_request_keeps_chat_defaults(
        self, is_async, make_renderer, request_kwargs
    ):
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(media_io_kwargs=DEFAULT_KW)
        r = self._run(request_kwargs, config, is_async)
        assert r._mm_params_seen[-1].media_io_kwargs == DEFAULT_KW

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_media_io_kwargs_not_forwarded_to_extras(self, is_async):
        r = self._run(REQ_KW, is_async=is_async)
        assert "media_io_kwargs" not in r._applied_extras[-1]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_prompt_extras_is_not_mutated(self, is_async, make_renderer):
        renderer = _StubRenderer(model_config=make_renderer().model_config)
        mm_params = RawMMParams(
            media_io_kwargs=REQ_KW, mm_processor_kwargs={"num_crops": 8}
        )
        prompt_extras = {"cache_salt": "request-1"}
        _render_chat(renderer, is_async, mm_params, prompt_extras)

        assert prompt_extras == {"cache_salt": "request-1"}
        assert renderer._applied_extras[-1] == prompt_extras
        assert renderer._mm_params_seen[-1] == renderer.resolve_mm_params(mm_params)
        assert renderer._eng_prompts[0]["mm_processor_kwargs"] == {"num_crops": 8}
        assert renderer._eng_prompts[0]["cache_salt"] == "request-1"

    def test_sync_async_parity(self):
        sync_r = self._run(REQ_KW, is_async=False)
        async_r = self._run(REQ_KW, is_async=True)
        assert sync_r._mm_params_seen[-1] == async_r._mm_params_seen[-1]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("defaults", [{}, MODEL_DEFAULT_KW])
    def test_video_request_filters_startup_options_independently_of_image_defaults(
        self, make_renderer, is_async, defaults
    ):
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(media_io_kwargs=defaults)
        renderer = _StubRenderer(
            rendered_prompt={"multi_modal_data": {"video": "<video>"}},
            model_config=config,
        )
        video = {"device": "cuda", "max_width": 1280, "num_frames": 8}
        raw = RawMMParams(media_io_kwargs={"video": video})
        _render_chat(renderer, is_async, raw)
        expected = {**defaults, "video": {"num_frames": 8}}
        assert renderer._mm_params_seen[-1] == MMParams(media_io_kwargs=expected)
        assert renderer._eng_prompts[-1]["media_io_kwargs"] == expected

        with pytest.raises(TypeError, match="RawMMParams"):
            _render_chat(renderer, is_async, MMParams(media_io_kwargs={"video": video}))

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_resolved_kwargs_used_as_base(self, make_renderer, is_async):
        config = make_renderer().model_config
        startup = {
            "device": "cuda",
            "max_width": 1280,
            "backend": "pynvvideocodec",
        }
        config.multimodal_config = MultiModalConfig(media_io_kwargs={"video": startup})
        prompt = {"multi_modal_data": {"video": "<video>"}}
        renderer = _StubRenderer(rendered_prompt=prompt, model_config=config)
        raw = RawMMParams(media_io_kwargs={"video": {"num_frames": 8}})
        _render_chat(renderer, is_async, raw)
        expected = {"video": {**startup, "num_frames": 8}}
        assert renderer._mm_params_seen[-1] == MMParams(media_io_kwargs=expected)
        assert renderer._eng_prompts[-1]["media_io_kwargs"] == expected

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_prompt_level_kwargs_are_overrides(self, make_renderer, is_async):
        """Prompt-level `media_io_kwargs` override the resolved chat config."""
        config = make_renderer().model_config
        config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"video": {"device": "cuda"}}
        )
        prompt_kw = {"video": {"num_frames": 16}}
        prompt = {
            "multi_modal_data": {"video": "<video>"},
            "media_io_kwargs": prompt_kw,
        }
        renderer = _StubRenderer(rendered_prompt=prompt, model_config=config)
        raw = RawMMParams(media_io_kwargs={"video": {"num_frames": 8}})
        _render_chat(renderer, is_async, raw)

        out = renderer._eng_prompts[-1]["media_io_kwargs"]["video"]
        assert out == {"device": "cuda", "num_frames": 16}
        # Prompt-level dict itself must not be mutated.
        assert prompt_kw == {"video": {"num_frames": 16}}


# =========================================================================
# Chat media I/O cache keys
# =========================================================================
class TestChatMediaIOCacheKey:
    """Chat media I/O kwargs contribute to UUID-backed multimodal cache keys.

    Changing a video frame count must produce a different hash even when the
    request reuses the same video UUID. The behavior is identical for sync and
    async rendering.
    """

    @staticmethod
    def _make_renderer() -> HfRenderer:
        model_config = ModelConfig(
            model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
            max_model_len=4096,
            mm_processor_cache_gb=4.0,
        )
        return HfRenderer(
            VllmConfig(model_config=model_config),
            cached_tokenizer_from_config(model_config),
        )

    @staticmethod
    def _make_messages() -> list[ChatCompletionMessageParam]:
        video_data_url = encode_video_url(VideoAsset("baby_reading").np_ndarrays)
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": video_data_url},
                        "uuid": "shared-video-uuid",
                    },
                    {"type": "text", "text": "Describe the video."},
                ],
            }
        ]

    @staticmethod
    def _get_hash(
        renderer: HfRenderer,
        messages: list[ChatCompletionMessageParam],
        mm_params: RawMMParams,
        is_async: bool,
    ) -> str:
        if is_async:
            _, inputs = asyncio.run(
                renderer.render_chat_async(
                    [[*messages]], ChatParams(), mm_params=mm_params
                )
            )
        else:
            _, inputs = renderer.render_chat(
                [[*messages]], ChatParams(), mm_params=mm_params
            )
        return inputs[0]["mm_hashes"]["video"][0]

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_same_video_uuid_different_frame_counts_produce_distinct_hashes(
        self, is_async
    ):
        renderer = self._make_renderer()
        messages = self._make_messages()
        mm_params_8 = RawMMParams(media_io_kwargs={"video": {"num_frames": 8}})
        mm_params_16 = RawMMParams(media_io_kwargs={"video": {"num_frames": 16}})

        hash_8 = self._get_hash(renderer, messages, mm_params_8, is_async)
        hash_16 = self._get_hash(renderer, messages, mm_params_16, is_async)

        assert hash_8 != hash_16
