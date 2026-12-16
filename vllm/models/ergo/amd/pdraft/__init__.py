# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's DSpark draft layers as persistent launches under `--monokernel`."""


def register() -> None:
    """Serve DSpark drafts with `drafter.ErgoAmdMonoQwen3DSparkForCausalLM`
    (the drafter routes' class with the launches) in this process."""
    from vllm.models.ergo.amd.akr_spec import register_drafter

    from .drafter import ErgoAmdMonoQwen3DSparkForCausalLM

    register_drafter(ErgoAmdMonoQwen3DSparkForCausalLM)
