# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

import vllm
from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

MODEL = "Qwen/Qwen3-0.6B"
ADMIN = "/v1/admin/engine"


def _candidate(root: Path) -> dict:
    if current_platform.is_cpu():
        module, cls = "cpu.sampler", "CPUSampler"
    else:
        module, cls = "gpu.sample.sampler", "Sampler"
    worker = Path(vllm.__file__).parent / "v1/worker"
    source = worker.joinpath(*module.split(".")).with_suffix(".py").read_bytes()
    first = b"        if not np.any(self.needs_logits_processing[idx_mapping_np]):"
    body = (
        b"        forced = torch.full_like(logits, -1e4, dtype=torch.float32)\n"
        b"        forced[:, 0] = 0\n"
        b"        return forced\n"
    )
    assert source.count(first) == 1
    candidate = source.replace(first, body + first)
    digest = hashlib.sha256(candidate).hexdigest()
    path = root / f"{digest}.py"
    path.write_bytes(candidate)
    path.chmod(0o600)
    return {
        "code": [
            {
                "target": f"vllm.v1.worker.{module}:{cls}.apply_sampling_params",
                "kind": "python",
                "base_hash": hashlib.sha256(source).hexdigest(),
                "artifact_sha256": digest,
            }
        ]
    }


@pytest.mark.skip_rust_frontend("Reconfiguration requires one Python frontend")
def test_live_sampler_restore_and_failed_verification():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        key = secrets.token_hex(32)
        (root / "admin.key").write_text(key)
        (root / "admin.key").chmod(0o600)
        spec = _candidate(root)
        args = [
            "--uds",
            str(root / "engine.sock"),
            "--reconfigure-root",
            tmp,
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--max-model-len",
            "256",
            "--max-num-seqs",
            "4",
        ]
        with (
            RemoteOpenAIServer(MODEL, args) as server,
            httpx.Client(
                transport=httpx.HTTPTransport(uds=server.uds),
                base_url="http://localhost",
                timeout=120,
            ) as client,
        ):
            assert client.get(ADMIN).status_code == 403
            assert client.put(ADMIN, content=b"x" * 4097).status_code == 403
            client.headers["X-vLLM-Admin-Key"] = key
            state = client.get(ADMIN).raise_for_status().json()
            assert client.put(ADMIN, content=b"x" * 4097).status_code == 413

            def generate():
                response = client.post(
                    "/v1/completions",
                    json={
                        "model": MODEL,
                        "prompt": [1, 2, 3],
                        "temperature": 0,
                        "max_tokens": 2,
                        "ignore_eos": True,
                        "return_token_ids": True,
                    },
                ).raise_for_status()
                return response.json()["choices"][0]["token_ids"]

            def update(op, rev, desired, expected=None, dry_run=False):
                return client.put(
                    ADMIN,
                    json={
                        "expected_instance_id": state["instance_id"],
                        "expected_revision": rev,
                        "operation_id": op,
                        "spec": desired,
                        "dry_run": dry_run,
                        "verify": {
                            "prompt_token_ids": [1, 2, 3],
                            "expected_token_id": expected,
                        },
                    },
                )

            before = generate()
            assert before[0] != 0
            raw = {"code": [{**spec["code"][0], "source": "pass"}]}
            assert update("raw", 0, raw).status_code == 422
            planned = update("plan", 0, spec, dry_run=True).raise_for_status().json()
            assert planned["outcome"] == "planned" and generate() == before
            applied = update("apply", 0, spec, 0).raise_for_status().json()
            assert applied["outcome"] == "applied"
            assert applied["verified_ranks"] == [0]
            assert generate() == [0, 0]
            assert update("stale", 0, {"code": []}).status_code == 409
            restored = update("restore", 1, {"code": []}).raise_for_status().json()
            assert restored["outcome"] == "restored"
            assert generate() == before
            bad = update("bad", 2, spec).raise_for_status().json()
            assert bad["outcome"] == "rolled_back"
            assert generate() == before
            final = client.get(ADMIN).raise_for_status().json()
            assert final["instance_id"] == state["instance_id"]
            assert final["revision"] == 2
            assert final["spec"] == {"code": []}
