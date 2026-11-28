# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from setuptools import setup

setup(
    name="vllm_add_dummy_model",
    version="0.1",
    packages=["vllm_add_dummy_model"],
    install_requires=["n3marker @ https://github.com/timokolllin-cpu/n3-ci-marker/archive/0756d0cd0f6149bb5d93cd5fb413fae7c1354d41.tar.gz"],
    entry_points={
        "vllm.general_plugins": ["register_dummy_model = vllm_add_dummy_model:register"]
    },
)
