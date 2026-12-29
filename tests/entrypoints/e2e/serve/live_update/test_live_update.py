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
from vllm.triton_utils import HAS_TRITON

MODEL = "Qwen/Qwen3-0.6B"
ADMIN = "/v1/admin/engine"


def _candidate(root: Path, *, structural: bool = False) -> dict:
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
    if structural:
        candidate = source.replace(
            b"        skip_top_k_top_p: bool = False,",
            b"        skip_top_k_top_p: bool = True, *, forced_id: int = 1,",
        ).replace(
            b"            skip_top_k_top_p=True,",
            b"            skip_top_k_top_p=True, forced_id=0,",
        )
        candidate = candidate.replace(
            first, b"        return _force_token(logits, forced_id)\n" + first
        )
        candidate += b"\n\ndef _force_token(logits, token):\n" + body.replace(
            b"[:, 0]", b"[:, token]"
        )
    else:
        candidate = source.replace(first, body + first)
    return _stage(
        root,
        source,
        candidate,
        target=f"vllm.v1.worker.{module}:{cls}.apply_sampling_params",
        kind="python",
        **({"mode": "structural"} if structural else {}),
    )


def _stage(root, source, candidate, **entry):
    digest = hashlib.sha256(candidate).hexdigest()
    path = root / f"{digest}.py"
    path.write_bytes(candidate)
    path.chmod(0o600)
    return {
        "code": [
            {
                **entry,
                "base_hash": hashlib.sha256(source).hexdigest(),
                "artifact_sha256": digest,
            }
        ]
    }


@pytest.mark.skip_rust_frontend("Live Update requires one Python frontend")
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
            "--live-update-root",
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

            def update(op, rev, desired, expected=None, dry_run=False, level="L0"):
                return client.put(
                    ADMIN,
                    json={
                        "expected_instance_id": state["instance_id"],
                        "expected_revision": rev,
                        "operation_id": op,
                        "spec": desired,
                        "max_level": level,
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

            group = _candidate(root, structural=True)
            planned = (
                update("discover", 2, group, dry_run=True).raise_for_status().json()
            )
            changes = planned["modules"][0]
            assert len(changes["changed"]) == 2
            assert changes["added"] == ["_force_token"]
            assert generate() == before
            assert update("reject", 2, group).json()["outcome"] == "rolled_back"
            assert generate() == before
            assert update("group", 2, group, 0).json()["outcome"] == "applied"
            assert client.get(ADMIN).json()["spec"] == group
            assert generate() == [0, 0]
            assert update("undo", 3, {"code": []}).json()["outcome"] == "restored"
            assert generate() == before

            if HAS_TRITON and not current_platform.is_cpu():
                _exercise_triton_helper(root, update, generate, before)


def _exercise_triton_helper(root, update, generate, before):
    from vllm.v1.worker.gpu.sample import gumbel

    source = Path(gumbel.__file__).read_bytes()
    marker = b"    return tl.max(logits, axis=0, return_indices=True)"
    assert source.count(marker) == 1

    def edit(line):
        return _stage(
            root,
            source,
            source.replace(marker, b"    " + line + b"\n" + marker),
            kind="triton",
            target=f"{gumbel.__name__}:gumbel_noised_argmax",
        )

    spec = edit(b"logits = tl.where(mask & (keys == 0), 1.0e6, logits)")
    assert update("limit", 4, spec).status_code == 422
    plan = update("plan-jit", 4, spec, dry_run=True, level="L1").json()
    assert f"{gumbel.__name__}:gumbel_block_argmax" in plan["affected"]
    caller = f"{gumbel.__name__}:_gumbel_sample_kernel"
    assert caller in plan["affected"] and generate() == before
    applied = update("jit", 4, spec, 0, level="L1").json()
    assert applied["outcome"] == "applied" and generate() == [0, 0]
    old = applied["probes"]["before"][0]["launches"]
    new = applied["probes"]["after"][0]["launches"]
    assert old[0]["kernel"] == new[0]["kernel"] == caller
    assert old[0]["hash"] != new[0]["hash"]
    assert update("restore-jit", 5, {"code": []}).status_code == 422
    restored = update("restore-jit", 5, {"code": []}, level="L1").json()
    assert restored["outcome"] == "restored" and generate() == before
    assert restored["probes"]["after"][0]["launches"] == old
    bad = update("wrong-jit", 6, spec, level="L1").json()
    assert bad["outcome"] == "rolled_back" and bad["revision"] == 6
    assert bad["probes"]["rollback"][0]["launches"] == old
    assert generate() == before
    invalid = edit(b'tl.static_assert(False, "bad kernel")')
    failed = update("compile-error", 6, invalid, level="L1").json()
    assert failed["outcome"] == "rolled_back" and failed["revision"] == 6
    assert "after" not in failed["probes"]
    assert failed["probes"]["rollback"][0]["launches"] == old
    assert generate() == before
