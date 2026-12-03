# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.worker.gpu.spec_decode.solospec.config import SoloSpecSpeculatorConfig


class NemotronHSoloSpecSpeculatorConfig(SoloSpecSpeculatorConfig):
    """SoloSpec for a Nemotron-H target: the draft pass runs the draft forward
    of this model folder (`NemotronHSoloSpecSpeculator`)."""

    speculator_class = "vllm.models.nemotron_h.NemotronHSoloSpecSpeculator"
