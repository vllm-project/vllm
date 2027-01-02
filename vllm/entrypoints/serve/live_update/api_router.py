# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in management of trusted local code on a private Unix socket."""

import asyncio
import hashlib
import os
import secrets
import stat
from argparse import Namespace
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette._utils import get_route_path
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from vllm import envs
from vllm.tasks import SupportedTask
from vllm.v1.live_update.coordinator import (
    ConflictError,
    LiveUpdateCoordinator,
    Probe,
    UnavailableError,
)
from vllm.v1.live_update.plan import (
    _MAX_SOURCE_BYTES,
    MAX_MODULES,
    WORKER_EXTENSION,
    CodeChange,
    Kind,
    Level,
    Mode,
    _split_target,
)

_ENDPOINT = "/v1/admin/engine"
_SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Code(_StrictModel):
    kind: Kind
    mode: Mode = "body"
    target: str = Field(max_length=256)
    base_hash: _SHA256
    artifact_sha256: _SHA256

    def resolve(self, root: Path) -> CodeChange:
        module, _ = _split_target(self.target)
        package = Path(__file__).resolve().parents[3]
        path = package.joinpath(*module.split(".")[1:]).with_suffix(".py").resolve()
        if not path.is_relative_to(package):
            raise ValueError("Invalid module")
        with path.open("rb") as f:
            base = f.read(_MAX_SOURCE_BYTES + 1)
        if (
            len(base) > _MAX_SOURCE_BYTES
            or hashlib.sha256(base).hexdigest() != self.base_hash
        ):
            raise ConflictError("Base hash mismatch")
        candidate = _read_private_file(
            root / f"{self.artifact_sha256}.py", _MAX_SOURCE_BYTES
        )
        if hashlib.sha256(candidate).hexdigest() != self.artifact_sha256:
            raise ValueError("Artifact digest mismatch")
        return CodeChange(
            kind=self.kind,
            mode=self.mode,
            target=self.target,
            base=base.decode(),
            candidate=candidate.decode(),
        )


class _Spec(_StrictModel):
    code: list[_Code] = Field(max_length=MAX_MODULES)

    def resolve(self, root: Path) -> tuple[CodeChange, ...]:
        return tuple(item.resolve(root) for item in self.code)


class _Verify(_StrictModel):
    prompt_token_ids: list[int] = Field(default=[1], min_length=1, max_length=32)
    expected_token_id: int | None = Field(default=None, ge=0)


class _Update(_StrictModel):
    expected_instance_id: str
    expected_revision: int = Field(ge=0)
    operation_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    spec: _Spec
    max_level: Level = "L0"
    dry_run: bool = True
    verify: _Verify = Field(default_factory=_Verify)


def _read_private_file(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_size > limit
        ):
            raise ValueError("Expected a private regular file")
        data = f.read(limit + 1)
        if len(data) > limit:
            raise ValueError("File too large")
        return data


def validate_live_update(args: Namespace) -> bytes:
    if (
        not args.live_update_root
        or not args.uds
        or not args.enforce_eager
        or getattr(args, "api_server_count", None) not in (None, 1)
        or args.data_parallel_size != 1
        or args.pipeline_parallel_size != 1
        or args.prefill_context_parallel_size != 1
        or args.decode_context_parallel_size != 1
        or getattr(args, "enable_fault_tolerance", False)
        or getattr(args, "grpc", False)
        or getattr(args, "headless", False)
        or args.grpc_port is not None
        or envs.VLLM_SERVER_DEV_MODE
        or args.worker_extension_cls not in ("", WORKER_EXTENSION)
    ):
        raise ValueError(
            "--live-update-root requires one eager Python frontend with --uds, "
            "tensor parallelism only, and no other worker extension, gRPC, "
            "fault tolerance or server dev mode"
        )
    root = Path(args.live_update_root).resolve(strict=True)
    info = root.stat()
    if (
        not root.is_dir()
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
        or Path(args.uds).parent.resolve() != root
    ):
        raise ValueError("--uds must be in an owner-only --live-update-root")
    key = _read_private_file(root / "admin.key", 256).strip()
    if (
        len(key) < 32
        or not all(33 <= byte <= 126 for byte in key)
        or key.decode("ascii") in (args.api_key or [envs.VLLM_API_KEY])
    ):
        raise ValueError(
            "Use a separate admin.key of at least 32 visible ASCII characters"
        )
    args.worker_extension_cls = WORKER_EXTENSION
    return key


class _Admission:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] not in ("http", "websocket") or (
            scope["type"] == "http"
            and get_route_path(scope) == _ENDPOINT
            and scope["method"] in ("GET", "PUT")
        ):
            await self.app(scope, receive, send)
            return
        control: LiveUpdateCoordinator = scope["app"].state.live_update
        try:
            async with control.admit():
                await self.app(scope, receive, send)
        except UnavailableError:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1013})
            else:
                await JSONResponse({"error": "Restart required"}, 503)(
                    scope, receive, send
                )


def attach_router(
    app: FastAPI, args: Namespace, supported_tasks: tuple[SupportedTask, ...]
):
    if "generate" not in supported_tasks:
        raise ValueError("Live Update requires a generation engine")
    key = validate_live_update(args)
    root = Path(args.live_update_root).resolve()
    app.add_middleware(_Admission)

    def authorize(request: Request) -> LiveUpdateCoordinator:
        supplied = request.headers.get("X-vLLM-Admin-Key", "").encode()
        if not secrets.compare_digest(supplied, key):
            raise HTTPException(403, "Admin credential required")
        return request.app.state.live_update

    @app.get(_ENDPOINT)
    async def status(request: Request):
        return authorize(request).status()

    @app.put(_ENDPOINT)
    async def update(request: Request):
        control = authorize(request)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4096:
                raise HTTPException(413, "Update too large")
            body.extend(chunk)
        try:
            req = _Update.model_validate_json(body)
            changes = await asyncio.to_thread(req.spec.resolve, root)
            return await control.update(
                changes,
                expected_instance_id=req.expected_instance_id,
                expected_revision=req.expected_revision,
                operation_id=req.operation_id,
                dry_run=req.dry_run,
                max_level=req.max_level,
                verify=Probe(
                    tuple(req.verify.prompt_token_ids), req.verify.expected_token_id
                ),
            )
        except ConflictError as exc:
            raise HTTPException(409, str(exc)) from None
        except UnavailableError:
            raise HTTPException(503, "Restart required") from None
        except (OSError, ValueError):
            raise HTTPException(422, "Invalid or unsupported code update") from None
