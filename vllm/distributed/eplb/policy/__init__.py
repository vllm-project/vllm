# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import get_args

from vllm.config.parallel import EPLBPolicyOption

from .abstract import AbstractEplbPolicy, EplbStats, PhasedEplbStats
from .default import DefaultEplbPolicy
from .evenmoe import EvenMoeEplbPolicy
from .lpt_2d import Lpt2dEplbPolicy

EPLB_POLICIES: dict[str, type[AbstractEplbPolicy]] = {
    "default": DefaultEplbPolicy,
    "lpt_2d": Lpt2dEplbPolicy,
    "evenmoe": EvenMoeEplbPolicy,
}

# Ensure that the EPLB_POLICIES keys match the EPLBPolicyOption values
assert set(EPLB_POLICIES.keys()) == set(get_args(EPLBPolicyOption))

__all__ = [
    "AbstractEplbPolicy",
    "EplbStats",
    "PhasedEplbStats",
    "Lpt2dEplbPolicy",
    "DefaultEplbPolicy",
    "EPLB_POLICIES",
    "EvenMoeEplbPolicy",
]
