# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install the CUDA graph compatibility collector in spawned processes."""

from collector import install_from_env

install_from_env()
