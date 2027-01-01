# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policies that turn device mappings into commit-ready results."""

from vllm.plugins.kpaffinity.policy.batch import GenericAffinityProvider

__all__ = ["GenericAffinityProvider"]
