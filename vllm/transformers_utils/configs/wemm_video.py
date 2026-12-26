# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config for the WeMM-Video mixture-of-experts checkpoints.

The dense WeMM-Video checkpoints use the stock `qwen3_5` model type. The
35B-A3B checkpoint uses a custom `wemm_qwen3_5_moe` model type with the stock
Qwen3.5-MoE layout, and both declare the same architecture name. This config
loads that model type without remote code and points it at the MoE model class.
The Whisper and Q-Former settings stay a plain dict in `audio_config`, as in the
dense checkpoints.
"""

from transformers import Qwen3_5MoeConfig

_SHARED_ARCHITECTURE = "WeMMVideoForConditionalGeneration"
_MOE_ARCHITECTURE = "WeMMVideoMoeForConditionalGeneration"


class WeMMQwen3_5MoeConfig(Qwen3_5MoeConfig):
    model_type = "wemm_qwen3_5_moe"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures == [_SHARED_ARCHITECTURE]:
            self.architectures = [_MOE_ARCHITECTURE]
