# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import ssl
from pathlib import Path

import grpc

GRPC_TLS_ARGS = (
    "ssl_keyfile",
    "ssl_certfile",
    "ssl_ca_certs",
    "ssl_cert_reqs",
    "ssl_ciphers",
    "enable_ssl_refresh",
)


def validate_grpc_tls_servicer_impl(args: argparse.Namespace) -> None:
    """Keep TLS settings from being ignored by SMG's separate Rust server."""
    if not any(
        getattr(args, flag, None) not in (None, False) for flag in GRPC_TLS_ARGS
    ):
        return

    from smg_grpc_servicer import vllm as smg_vllm

    resolve_impl = getattr(smg_vllm, "resolve_servicer_impl", None)
    if resolve_impl is not None and resolve_impl(args) == "rust":
        raise ValueError(
            "Python gRPC TLS settings require the SMG Python servicer. "
            "Set SMG_VLLM_SERVICER_IMPL=python or pass --servicer-impl python."
        )


def get_grpc_server_credentials(
    args: argparse.Namespace,
) -> grpc.ServerCredentials | None:
    """Load the operator's TLS credentials, if configured."""
    if getattr(args, "ssl_ciphers", None) is not None:
        raise ValueError("--ssl-ciphers is unsupported with Python gRPC")
    if getattr(args, "enable_ssl_refresh", False):
        raise ValueError("--enable-ssl-refresh is unsupported with Python gRPC")

    certfile = getattr(args, "ssl_certfile", None)
    keyfile = getattr(args, "ssl_keyfile", None)
    ca_certs = getattr(args, "ssl_ca_certs", None)
    cert_reqs = getattr(args, "ssl_cert_reqs", ssl.CERT_NONE)
    if cert_reqs not in (ssl.CERT_NONE, ssl.CERT_REQUIRED):
        raise ValueError("Python gRPC supports only --ssl-cert-reqs 0 or 2")
    if certfile is None:
        if keyfile is not None or ca_certs is not None or cert_reqs != ssl.CERT_NONE:
            raise ValueError("--ssl-certfile is required to enable Python gRPC TLS")
        return None

    require_client_auth = cert_reqs == ssl.CERT_REQUIRED
    if require_client_auth and ca_certs is None:
        raise ValueError("--ssl-ca-certs is required with --ssl-cert-reqs 2")
    if ca_certs is not None and not require_client_auth:
        raise ValueError("--ssl-ca-certs requires --ssl-cert-reqs 2 with Python gRPC")

    certificate = Path(certfile).read_bytes()
    private_key = Path(keyfile).read_bytes() if keyfile is not None else certificate
    return grpc.ssl_server_credentials(
        [(private_key, certificate)],
        root_certificates=Path(ca_certs).read_bytes() if ca_certs is not None else None,
        require_client_auth=require_client_auth,
    )


def bind_grpc_port(
    server: grpc.aio.Server, address: str, credentials: grpc.ServerCredentials | None
) -> int:
    """Bind the listener using the configured transport."""
    if credentials is None:
        return server.add_insecure_port(address)
    return server.add_secure_port(address, credentials)
