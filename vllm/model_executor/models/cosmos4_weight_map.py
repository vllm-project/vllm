# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint tensor-name prefixes of a Cosmos4 VLM export and the module each one loads into."""

# Checkpoint prefix -> prefix inside ``Cosmos4ForConditionalGeneration`` of the plugin.
CHECKPOINT_PREFIXES: dict[str, str] = {
    "model.language_model.": "language_model.model.",
    "lm_head.": "language_model.lm_head.",
    "model.visual.": "visual.",
    "sound_und_model.encoder.encoder.": "audio_tower.",
    "sound_und_model.projector.": "audio_projector.",
}
