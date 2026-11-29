# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import contextlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    "api_key,status,body,success",
    [
        (None, 200, '{"success": true}', True),
        ("test-key", 200, '{"success": true}', True),
        (None, 401, '{"detail": "Unauthorized"}', False),
        (None, 300, '{"success": true}', False),
        (None, 200, '{"success": false}', False),
        (None, 200, "{}", False),
        (None, 200, "not json", False),
    ],
)
def test_auto_tune_stops_on_failed_reset(tmp_path, api_key, status, body, success):
    """Do not measure the next request rate unless the prefix cache was reset."""
    commands = tmp_path / "bin"
    commands.mkdir()
    (tmp_path / "vllm").mkdir()
    stub = commands / "stub"
    stub.write_text(
        """#!/bin/bash
case "${0##*/}" in
    hostname) echo 127.0.0.1 ;;
    bc) cat >/dev/null; echo 0 ;;
    vllm)
        if [[ "$1" == serve ]]; then
            echo $$ >> "$BASE/server-pids"
            exec /bin/sleep 60
        fi
        echo benchmark >> "$BASE/benchmarks"
        echo 'Request throughput (req/s): 0.0'
        echo 'Request goodput (req/s): 0.0'
        echo 'P99 E2EL (ms): 1000'
        ;;
esac
"""
    )
    stub.chmod(0o755)
    for command in ("hostname", "bc", "vllm", "pip", "git", "sleep", "pkill"):
        (commands / command).symlink_to(stub)
    env = {
        **os.environ,
        "BASE": str(tmp_path),
        "SYSTEM": "GPU",
        "NUM_SEQS_LIST": "1",
        "NUM_BATCHED_TOKENS_LIST": "512",
        "PATH": f"{commands}:{Path(sys.executable).parent}:{os.environ['PATH']}",
    }
    env.pop("OPENAI_API_KEY", None)
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    authorizations = []
    script = Path(__file__).parents[2] / "benchmarks/auto_tune/auto_tune.sh"

    async def health(request):
        return web.Response()

    async def reset(request):
        authorizations.append(request.headers.get("Authorization"))
        return web.Response(status=status, text=body, content_type="application/json")

    async def run():
        app = web.Application()
        app.router.add_get("/health", health)
        app.router.add_post("/reset_prefix_cache", reset)
        # auto_tune.sh always starts its server on port 8004.
        async with TestServer(app, port=8004):
            return await asyncio.to_thread(
                subprocess.run,
                ["bash", str(script)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

    try:
        result = asyncio.run(run())
    finally:
        pid_file = tmp_path / "server-pids"
        if pid_file.exists():
            for pid in pid_file.read_text().splitlines():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(pid), signal.SIGTERM)

    assert authorizations == [f"Bearer {api_key}" if api_key else None]
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    assert (tmp_path / "benchmarks").read_text().splitlines() == ["benchmark"] * (
        2 if success else 1
    )
