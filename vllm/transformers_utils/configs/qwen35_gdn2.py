# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import Qwen3_5Config


class Qwen35GDN2Config(Qwen3_5Config):
    model_type = "qwen3_5_gdn2"
