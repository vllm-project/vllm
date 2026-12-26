# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from setuptools import setup

setup(
    name="vllm_add_dummy_live_change",
    version="0.1",
    packages=["vllm_add_dummy_live_change"],
    entry_points={
        "vllm.general_plugins": [
            "vllm_add_dummy_live_change = vllm_add_dummy_live_change:register"
        ]
    },
)
