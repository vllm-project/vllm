# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA entry point for the shared Kimi-K3 RecoverSSM kernels."""

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.common.kda_recoverssm import (
    KDARecoverSSMCommitContext as _SharedKDARecoverSSMCommitContext,
)
from vllm.models.kimi_k3.common.kda_recoverssm import (
    KDARecoverSSMRecords,
    _commit_kda_state_kernel,
    _compact_conv_state_kernel,
    _kda_gate,
    _kda_recoverssm_verify_kernel,
    _kda_recurrent_step,
    _prepare_commit_plan_kernel,
    kda_recoverssm_verify,
)


class KDARecoverSSMCommitContext(_SharedKDARecoverSSMCommitContext):
    """NVIDIA entry point preserving the module-level layout hook.

    Kernels are re-exported so existing tests and monkeypatches of
    `recoverssm.is_conv_state_dim_first` / private kernels keep working.
    """

    @staticmethod
    def _is_conv_state_dim_first() -> bool:
        return is_conv_state_dim_first()


__all__ = [
    "KDARecoverSSMCommitContext",
    "KDARecoverSSMRecords",
    "_commit_kda_state_kernel",
    "_compact_conv_state_kernel",
    "_kda_gate",
    "_kda_recurrent_step",
    "_kda_recoverssm_verify_kernel",
    "_prepare_commit_plan_kernel",
    "is_conv_state_dim_first",
    "kda_recoverssm_verify",
]
