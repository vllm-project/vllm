# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the installed Python HTTP launcher's TLS stack without a model."""

import argparse
import asyncio
import os
import socket
import ssl
import subprocess
import sys
import tempfile
from contextlib import closing
from http.client import HTTPSConnection
from pathlib import Path

HYBRID_GROUP = "X25519MLKEM768"
CLASSICAL_GROUP = "P-256"
TLS_REJECTED = 3


def group_env(directory: Path, group: str) -> dict[str, str]:
    conf = directory / f"{group}.cnf"
    conf.write_text(
        "openssl_conf = init\n[init]\nssl_conf = ssl\n"
        "[ssl]\nsystem_default = policy\n[policy]\nMinProtocol = TLSv1.3\n"
        f"Groups = {group}\n",
        encoding="utf-8",
    )
    return dict(os.environ, OPENSSL_CONF=str(conf))


def check_peer(port: int, cert: str) -> None:
    context = ssl.create_default_context(cafile=cert)
    try:
        with closing(
            HTTPSConnection("localhost", port, context=context, timeout=5)
        ) as conn:
            conn.request("GET", "/health")
            if conn.getresponse().status != 200:
                raise RuntimeError("The TLS listener did not return HTTP 200")
    except ssl.SSLError as error:
        print(error, file=sys.stderr)
        raise SystemExit(TLS_REJECTED) from None


async def probe(port: int, cert: Path, group: str, *, succeeds: bool) -> None:
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, __file__, "--probe", str(port), str(cert)],
        env=group_env(cert.parent, group),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode != (0 if succeeds else TLS_REJECTED):
        raise RuntimeError(f"Unexpected TLS probe result for {group}: {result.stderr}")
    print(f"TLS 1.3 {group}: {'HTTP 200' if succeeds else 'rejected'}", flush=True)


async def check_listener(directory: Path, *, hybrid_only: bool) -> None:
    from fastapi import FastAPI

    from vllm.entrypoints.launchers.launcher import serve_http

    app = FastAPI()
    app.state.engine_client = None

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    cert = directory / "cert.pem"
    with socket.create_server(("127.0.0.1", 0)) as sock:
        port = sock.getsockname()[1]
        serving = asyncio.create_task(
            serve_http(
                app,
                sock,
                port=port,
                log_level="warning",
                ssl_certfile=str(cert),
                ssl_keyfile=str(directory / "key.pem"),
            )
        )
        try:
            if hybrid_only:
                await probe(port, cert, CLASSICAL_GROUP, succeeds=False)
            await probe(
                port,
                cert,
                HYBRID_GROUP if hybrid_only else CLASSICAL_GROUP,
                succeeds=True,
            )
        finally:
            serving.cancel()
            shutdown = await asyncio.wait_for(serving, timeout=15)
            await asyncio.wait_for(shutdown, timeout=15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-hybrid", action="store_true")
    parser.add_argument("--hybrid-cert-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--probe", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe is not None:
        port, cert = args.probe
        check_peer(int(port), cert)
        return
    if args.hybrid_cert_dir is not None:
        asyncio.run(check_listener(args.hybrid_cert_dir, hybrid_only=True))
        return

    print(f"Python TLS runtime: {ssl.OPENSSL_VERSION}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost",
                "-out",
                str(directory / "cert.pem"),
                "-keyout",
                str(directory / "key.pem"),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        asyncio.run(check_listener(directory, hybrid_only=False))
        if ssl.OPENSSL_VERSION_INFO < (3, 5):
            message = "Hybrid TLS smoke test requires Python linked to OpenSSL >= 3.5"
            if args.require_hybrid:
                raise SystemExit(message)
            print(f"SKIP: {message}", flush=True)
            return

        subprocess.run(
            [sys.executable, __file__, "--hybrid-cert-dir", str(directory)],
            env=group_env(directory, HYBRID_GROUP),
            check=True,
            timeout=60,
        )


if __name__ == "__main__":
    main()
