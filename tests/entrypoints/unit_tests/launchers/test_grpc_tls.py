# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
import subprocess
import sys
from types import ModuleType
from unittest.mock import Mock

import grpc
import pytest

from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.utils.grpc_tls import (
    bind_grpc_port,
    get_grpc_server_credentials,
    validate_grpc_tls_servicer_impl,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

_METHOD = "/test.Health/Check"
_ADDRESS = "127.0.0.1:0"


@pytest.fixture(scope="module")
def parser():
    return make_arg_parser(FlexibleArgumentParser())


def _create_cert(tmp_path, name):
    key = tmp_path / f"{name}.key"
    cert = tmp_path / f"{name}.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            f"/CN={name}",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    return key, cert


async def _check(channel):
    async with channel:
        return await channel.unary_unary(_METHOD)(b"", timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plaintext", "tls", "combined", "mtls"])
async def test_grpc_listener_authenticates_the_requested_transport(
    parser, tmp_path, mode
):
    flags = ["--grpc"]
    if mode != "plaintext":
        key, cert = _create_cert(tmp_path, "localhost")
        flags.extend(("--ssl-certfile", str(cert)))
        if mode == "combined":
            cert.write_bytes(cert.read_bytes() + key.read_bytes())
        else:
            flags.extend(("--ssl-keyfile", str(key)))
    if mode == "mtls":
        client_key, client_cert = _create_cert(tmp_path, "client")
        flags.extend(("--ssl-ca-certs", str(client_cert), "--ssl-cert-reqs", "2"))

    async def check(request, context):
        return b"SERVING"

    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "test.Health", {"Check": grpc.unary_unary_rpc_method_handler(check)}
            ),
        )
    )
    credentials = get_grpc_server_credentials(parser.parse_args(flags))
    port = bind_grpc_port(server, _ADDRESS, credentials)
    await server.start()
    address = f"localhost:{port}"
    try:
        if mode == "plaintext":
            assert await _check(grpc.aio.insecure_channel(address)) == b"SERVING"
        else:
            trust = cert.read_bytes()
            if mode == "mtls":
                channel = grpc.aio.secure_channel(
                    address, grpc.ssl_channel_credentials(trust)
                )
                credentials = grpc.ssl_channel_credentials(
                    trust, client_key.read_bytes(), client_cert.read_bytes()
                )
            else:
                channel = grpc.aio.insecure_channel(address)
                credentials = grpc.ssl_channel_credentials(trust)
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await _check(channel)
            assert error.value.code() == grpc.StatusCode.UNAVAILABLE
            assert await _check(grpc.aio.secure_channel(address, credentials)) == (
                b"SERVING"
            )
    finally:
        await server.stop(grace=None)


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--ssl-keyfile", "key.pem"], "--ssl-certfile is required"),
        (["--ssl-certfile", "cert.pem", "--ssl-cert-reqs", "1"], "reqs 0 or 2"),
        (["--ssl-certfile", "cert.pem", "--ssl-cert-reqs", "2"], "ssl-ca-certs"),
        (["--ssl-certfile", "cert.pem", "--ssl-ca-certs", "ca.pem"], "reqs 2"),
        (["--ssl-ciphers", "TLS_AES_256_GCM_SHA384"], "--ssl-ciphers is unsupported"),
        (["--enable-ssl-refresh"], "--enable-ssl-refresh is unsupported"),
    ],
)
def test_grpc_rejects_unsupported_or_incomplete_tls_settings(parser, flags, message):
    with pytest.raises(ValueError, match=message):
        get_grpc_server_credentials(parser.parse_args(["--grpc", *flags]))


def test_smg_rust_servicer_rejects_tls_and_allows_plaintext(parser, monkeypatch):
    smg = ModuleType("smg_grpc_servicer")
    smg_vllm = ModuleType("smg_grpc_servicer.vllm")
    resolve_impl = Mock(return_value="rust")
    monkeypatch.setattr(smg_vllm, "resolve_servicer_impl", resolve_impl, raising=False)
    monkeypatch.setattr(smg, "vllm", smg_vllm, raising=False)
    monkeypatch.setitem(sys.modules, "smg_grpc_servicer", smg)

    validate_grpc_tls_servicer_impl(parser.parse_args(["--grpc"]))
    resolve_impl.assert_not_called()

    args = parser.parse_args(["--grpc", "--ssl-certfile", "cert.pem"])
    with pytest.raises(ValueError, match="require the SMG Python servicer"):
        validate_grpc_tls_servicer_impl(args)


@pytest.mark.asyncio
async def test_grpc_does_not_fall_back_to_plaintext_when_secure_bind_fails(
    parser, tmp_path
):
    _, cert = _create_cert(tmp_path, "localhost")
    args = parser.parse_args(["--grpc", "--ssl-certfile", str(cert)])
    credentials = get_grpc_server_credentials(args)
    server = grpc.aio.server()
    with pytest.raises(RuntimeError, match="Failed to bind to address"):
        bind_grpc_port(server, _ADDRESS, credentials)
    await server.stop(grace=None)

    key, cert = _create_cert(tmp_path, "localhost")
    args = parser.parse_args(
        ["--grpc", "--ssl-certfile", str(cert), "--ssl-keyfile", str(key)]
    )
    credentials = get_grpc_server_credentials(args)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = f"127.0.0.1:{listener.getsockname()[1]}"
        server = grpc.aio.server()
        with pytest.raises(RuntimeError, match="Failed to bind to address"):
            bind_grpc_port(server, address, credentials)
        await server.stop(grace=None)
