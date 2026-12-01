# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's `eplb_layer_end` for `eplb_config.prefill_only`. CPU only."""

import types

from vllm.models.deepseek_v41.amd.model import DeepseekV41LLMForCausalLM


def test_eplb_layer_end_stops_at_decoder_replay():
    eplb_layer_end = vars(DeepseekV41LLMForCausalLM)["eplb_layer_end"].fget
    model = types.SimpleNamespace(
        moe_layer_ids=list(range(40)),
        model=types.SimpleNamespace(
            decoder_replay_layers=object(), decoder_replay_start=19
        ),
    )
    # The replay starts at the last KV-source layer, which stays in place too.
    assert eplb_layer_end(model) == 19
    model.model.decoder_replay_layers = None
    assert eplb_layer_end(model) is None
