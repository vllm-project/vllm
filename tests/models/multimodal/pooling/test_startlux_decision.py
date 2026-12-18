# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for the StartLux decision config contract."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.model_executor.models.config import StartLuxDecisionConfig


def _model_config(decision, prompt_attention="bidirectional", labels=None):
    """A ModelConfig stand-in carrying only what the config hook reads."""
    hf_text = SimpleNamespace()
    hf = SimpleNamespace(decision_config=decision)
    return SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf_text,
        pooler_config=SimpleNamespace(use_activation=None),
    )


class TestStartLuxDecisionConfig(unittest.TestCase):
    def test_declares_letter_rows_and_bidirectional_attention(self):
        decision = {
            "letter_token_ids": [32, 33, 34],
            "prompt_attention": "bidirectional",
        }
        config = _model_config(decision)
        with patch(
            "vllm.model_executor.models.config._startlux_letter_token",
            side_effect=lambda model_config, token_id: f"tok{token_id}",
        ):
            StartLuxDecisionConfig.verify_and_update_model_config(config)
        for target in (config.hf_config, config.hf_text_config):
            # The loader reads both fields from the text config, so the hook
            # must write them to every config it can reach.
            self.assertEqual(target.classifier_from_token, ["tok32", "tok33", "tok34"])
            self.assertEqual(target.method, "no_post_processing")
            self.assertEqual(target.id2label, {0: 0, 1: 1, 2: 2})
            # Full attention layers read the whole prompt in both directions.
            self.assertIs(target.is_causal, False)
        self.assertEqual(config.hf_config.head_dtype, "float32")
        self.assertIs(config.pooler_config.use_activation, False)

    def test_causal_checkpoints_stay_causal(self):
        decision = {"letter_token_ids": [1, 2], "prompt_attention": "causal"}
        config = _model_config(decision)
        with patch(
            "vllm.model_executor.models.config._startlux_letter_token",
            side_effect=lambda model_config, token_id: f"tok{token_id}",
        ):
            StartLuxDecisionConfig.verify_and_update_model_config(config)
        self.assertIs(config.hf_config.is_causal, True)
        self.assertIs(config.hf_text_config.is_causal, True)

    def test_rejects_unknown_attention_mode(self):
        config = _model_config({"letter_token_ids": [1], "prompt_attention": "sliding"})
        with (
            patch(
                "vllm.model_executor.models.config._startlux_letter_token",
                side_effect=lambda model_config, token_id: "tok",
            ),
            self.assertRaisesRegex(ValueError, "prompt_attention"),
        ):
            StartLuxDecisionConfig.verify_and_update_model_config(config)

    def test_requires_a_decision_config(self):
        with self.assertRaisesRegex(ValueError, "decision_config.json"):
            StartLuxDecisionConfig.verify_and_update_model_config(_model_config(None))

    def test_requires_letter_ids(self):
        with self.assertRaisesRegex(ValueError, "letter token ids"):
            StartLuxDecisionConfig.verify_and_update_model_config(
                _model_config({"prompt_attention": "causal"})
            )

    def test_keeps_an_explicit_head_dtype(self):
        config = _model_config({"letter_token_ids": [1], "prompt_attention": "causal"})
        config.hf_config.head_dtype = "bfloat16"
        with patch(
            "vllm.model_executor.models.config._startlux_letter_token",
            side_effect=lambda model_config, token_id: "tok",
        ):
            StartLuxDecisionConfig.verify_and_update_model_config(config)
        self.assertEqual(config.hf_config.head_dtype, "bfloat16")

    def test_keeps_an_explicit_activation_choice(self):
        config = _model_config({"letter_token_ids": [1], "prompt_attention": "causal"})
        config.pooler_config.use_activation = True
        with patch(
            "vllm.model_executor.models.config._startlux_letter_token",
            side_effect=lambda model_config, token_id: "tok",
        ):
            StartLuxDecisionConfig.verify_and_update_model_config(config)
        self.assertIs(config.pooler_config.use_activation, True)


if __name__ == "__main__":
    unittest.main()
