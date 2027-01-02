# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import secrets

import pytest

from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.serve.live_update.api_router import _read_private_file
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.live_update.plan import WORKER_EXTENSION


@pytest.fixture
def serve_args(tmp_path):
    key = tmp_path / "admin.key"
    key.write_text(secrets.token_hex(32))
    key.chmod(0o600)
    return make_arg_parser(FlexibleArgumentParser()).parse_args(
        [
            "--enforce-eager",
            "--uds",
            str(tmp_path / "engine.sock"),
            "--live-update-root",
            str(tmp_path),
        ]
    )


def test_opt_in_installs_only_the_live_update_worker(serve_args):
    assert not serve_args.worker_extension_cls
    validate_parsed_serve_args(serve_args)
    assert serve_args.worker_extension_cls == WORKER_EXTENSION


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("uds", None),
        ("enforce_eager", False),
        ("grpc", True),
        ("api_server_count", 2),
        ("worker_extension_cls", "another.Extension"),
        ("data_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("enable_fault_tolerance", True),
    ],
)
def test_refuse_incompatible_launch(serve_args, field, value):
    setattr(serve_args, field, value)
    with pytest.raises(ValueError, match="live-update-root"):
        validate_parsed_serve_args(serve_args)


def test_admin_key_must_be_separate(serve_args, tmp_path):
    serve_args.api_key = [(tmp_path / "admin.key").read_text()]
    with pytest.raises(ValueError, match="separate admin.key"):
        validate_parsed_serve_args(serve_args)


def test_insecure_directory_refused(serve_args, tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="owner-only"):
        validate_parsed_serve_args(serve_args)


def test_reject_symlink_non_private_and_oversized_artifacts(tmp_path):
    target = tmp_path / "artifact"
    target.write_bytes(b"abc")
    target.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(OSError):
        _read_private_file(link, 3)
    assert _read_private_file(target, 3) == b"abc"
    with pytest.raises(ValueError):
        _read_private_file(target, 2)
    target.chmod(0o644)
    with pytest.raises(ValueError):
        _read_private_file(target, 3)
