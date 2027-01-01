# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import get_args

from vllm.config.parallel import EPLBPolicyOption

from .abstract import AbstractEplbPolicy, EplbStats, PhasedEplbStats
from .default import DefaultEplbPolicy
from .lpt_2d import Lpt2dEplbPolicy
from .node_spread import NodeSpreadEplbPolicy

EPLB_POLICIES = {
    "default": DefaultEplbPolicy,
    "lpt_2d": Lpt2dEplbPolicy,
    "node_spread": NodeSpreadEplbPolicy,
}

# Ensure that the EPLB_POLICIES keys match the EPLBPolicyOption values
assert set(EPLB_POLICIES.keys()) == set(get_args(EPLBPolicyOption))

__all__ = [
    "AbstractEplbPolicy",
    "EplbStats",
    "PhasedEplbStats",
    "Lpt2dEplbPolicy",
    "DefaultEplbPolicy",
    "NodeSpreadEplbPolicy",
    "EPLB_POLICIES",
]
