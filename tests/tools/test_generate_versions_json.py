# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tools.generate_versions_json import parse_dockerfile_args


def test_chained_arg_defaults(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "ARG VERSION=12.9\n"
        "ARG BASE=cuda:${VERSION}\n"
        "ARG IMAGE=registry/${BASE}\n"
        "ARG EXTERNAL\n"
        "ARG UNKNOWN=${EXTERNAL}/image\n"
    )
    assert parse_dockerfile_args(dockerfile) == {
        "VERSION": "12.9",
        "BASE": "cuda:12.9",
        "IMAGE": "registry/cuda:12.9",
    }
