# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace

from vllm.inputs.engine import mm_input
from vllm.renderers.base import BaseRenderer


class _EncDecRenderer(BaseRenderer):
    """Runs the real engine-input path down to a recorded multimodal stage."""

    def __init__(self):
        # Deliberately no super().__init__: the path under test needs only
        # the multimodal stage and the decoder start token.
        self.mm_processor = None
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(decoder_start_token_id=2)
        )
        self.metadata_only_seen: list[bool] = []
        self._process_multimodal_async = self._record_multimodal

    def render_messages(self, messages, params):
        raise NotImplementedError

    async def _record_multimodal(
        self, prompt_token_ids, mm_data, *, mm_metadata_only=False, **kwargs
    ):
        self.metadata_only_seen.append(mm_metadata_only)
        # A metadata-only result carries no tensors, so taking it would show.
        item = {} if mm_metadata_only else {"pixel_values": [0.5]}
        engine_input = mm_input(
            prompt_token_ids=list(prompt_token_ids),
            mm_kwargs={"image": [item]},
            mm_hashes={"image": ["hash-0"]},
            mm_placeholders={"image": []},
        )
        engine_input["encoder_prompt_token_ids"] = [7, 8]
        return engine_input


def _render(mm_metadata_only: bool):
    renderer = _EncDecRenderer()
    prompt = {
        "encoder_prompt": {
            "prompt_token_ids": [7, 8],
            "multi_modal_data": {"image": ["<img>"]},
        },
        "decoder_prompt": {"prompt_token_ids": [2, 9]},
    }
    engine_input = asyncio.run(
        renderer.process_for_engine_async(
            prompt, 0.0, mm_metadata_only=mm_metadata_only
        )
    )
    return renderer.metadata_only_seen, engine_input


def test_enc_dec_render_ignores_mm_metadata_only():
    """Encoder-decoder models have no metadata-only hook, so they render in full."""
    seen, metadata = _render(mm_metadata_only=True)
    _, full = _render(mm_metadata_only=False)

    assert seen == [False]
    assert metadata == full
    assert metadata["decoder_prompt"]["mm_kwargs"]["image"][0] == {
        "pixel_values": [0.5]
    }
