# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""crcr_report.py reports a release run of the torch commit that was tested,
under the release tag at that commit."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
_spec = importlib.util.spec_from_file_location(
    "crcr_report", ROOT / ".buildkite/scripts/crcr_report.py"
)
crcr_report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crcr_report)

RC4 = "a" * 40
RELEASE = "b" * 40
TAG_OBJECT = "c" * 40
LS_REMOTE = "\n".join(
    [
        f"{'d' * 40}\trefs/tags/v2.17.0-rc1",
        f"{RC4}\trefs/tags/v2.17.0-rc3",
        f"{RC4}\trefs/tags/v2.17.0-rc4",
        f"{RC4}\trefs/tags/ciflow/trunk/12345",
        f"{RELEASE}\trefs/tags/v2.16.0-rc9",
        f"{RELEASE}\trefs/tags/v2.16.0",
        # An annotated tag: its commit is on the peeled line.
        f"{TAG_OBJECT}\trefs/tags/v2.15.0",
        f"{'e' * 40}\trefs/tags/v2.15.0^{{}}",
    ]
)


@pytest.mark.parametrize(
    "sha, expected",
    [
        (RC4, "v2.17.0-rc4"),
        # A released wheel can be the build of the last candidate: the newest
        # candidate wins over the release's own tag.
        (RELEASE, "v2.16.0-rc9"),
        ("e" * 40, "v2.15.0"),
        ("f" * 40, None),
    ],
)
def test_release_tag_for(sha, expected):
    assert crcr_report.release_tag_for(sha, LS_REMOTE) == expected


def test_release_run_reports_the_torch_commit(tmp_path, monkeypatch, capsys):
    build = {
        "number": 7,
        "commit": "f" * 40,
        "pipeline": {"slug": "ci"},
        "jobs": [
            {"id": "j1", "type": "script", "state": "passed", "name": "A"},
            {"id": "j2", "type": "script", "state": "failed", "name": "B"},
        ],
    }
    build_json = tmp_path / "build.json"
    build_json.write_text(json.dumps(build))
    posted = []
    monkeypatch.setattr(
        crcr_report, "post", lambda url, token, body: posted.append(body) or (200, "")
    )
    monkeypatch.setattr(crcr_report, "_POST_INTERVAL_S", 0)
    monkeypatch.setattr(
        "sys.argv",
        [
            "crcr_report.py",
            "--build-json",
            str(build_json),
            "--callback-url",
            "https://relay.example/github/callback/",
            "--oidc-token",
            "t",
            "--release-tag",
            "v2.17.0-rc4",
            "--torch-sha",
            RC4,
        ],
    )
    assert crcr_report.main() == 0
    assert [b["workflow"]["job_name"] for b in posted] == ["A", "B"]
    for body in posted:
        assert body["event_type"] == "release"
        assert body["delivery_id"] == RC4
        assert body["pytorch_head_sha"] == RC4
        assert body["release_tag"] == "v2.17.0-rc4"
        assert body["workflow"]["status"] == "completed"


def test_release_tag_needs_torch_sha(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "crcr_report.py",
            "--build-json",
            "b.json",
            "--callback-url",
            "u",
            "--oidc-token",
            "t",
            "--release-tag",
            "v2.17.0-rc4",
        ],
    )
    with pytest.raises(SystemExit):
        crcr_report.main()
