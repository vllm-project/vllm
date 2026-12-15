# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import get_args

from vllm.config.parallel import EPLBPolicyOption

from .abstract import AbstractEplbPolicy, EplbStats
from .default import DefaultEplbPolicy
from .node_spread import NodeSpreadEplbPolicy

EPLB_POLICIES = {"default": DefaultEplbPolicy, "node_spread": NodeSpreadEplbPolicy}

# Ensure that the EPLB_POLICIES keys match the EPLBPolicyOption values
assert set(EPLB_POLICIES.keys()) == set(get_args(EPLBPolicyOption))

__all__ = [
    "AbstractEplbPolicy",
    "EplbStats",
    "DefaultEplbPolicy",
    "NodeSpreadEplbPolicy",
    "EPLB_POLICIES",
]
