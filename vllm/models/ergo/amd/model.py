# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..common.model import ErgoDecoderLayer as _ErgoDecoderLayer
from ..common.model import ErgoForCausalLM as _ErgoForCausalLM
from ..common.model import ErgoModel as _ErgoModel
from .moe import ErgoMoE


class ErgoDecoderLayer(_ErgoDecoderLayer):
    moe_cls = ErgoMoE


class ErgoModel(_ErgoModel):
    decoder_layer_cls = ErgoDecoderLayer


class ErgoForCausalLM(_ErgoForCausalLM):
    model_cls = ErgoModel
