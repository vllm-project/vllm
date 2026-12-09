#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pick the TheRock nightly a ROCm tip-of-tree stack installs.

build.sh runs this on the build host with its python3, so it uses the standard
library only. It takes the newest nightly of docker/Dockerfile.rocm_base's torch
release and prints the stack's build args as one line of JSON.
"""

import argparse
import http.client
import io
import json
import sys
import urllib.request
import zipfile
from urllib.parse import unquote, urljoin

INDEX_URL = "https://nightly.repo.amd.com/rocm/whl-next/"
# 75 (a fetch failed) retries the step.
EXIT_FETCH_FAILED = 75


def dockerfile_args(path: str) -> dict[str, str]:
    """The ARG defaults of a Dockerfile; the first definition wins."""
    args: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ARG ") and "=" in line:
                name, _, value = line[len("ARG ") :].partition("=")
                args.setdefault(name, value.split()[0].strip('"'))
    return args


def wheel_urls(project: str) -> dict[str, str]:
    """{file name: URL} of a project's files on the nightly index."""
    with urllib.request.urlopen(urljoin(INDEX_URL, f"{project}/"), timeout=60) as r:
        page, html = r.geturl(), r.read().decode()
    hrefs = (part.partition('"')[0] for part in html.split('href="')[1:])
    return {
        unquote(href.partition("#")[0].rpartition("/")[2]): urljoin(page, href)
        for href in hrefs
    }


class _RemoteFile(io.RawIOBase):
    """A remote file read by HTTP Range requests, so that zipfile fetches only
    a wheel's directory and METADATA."""

    def __init__(self, url: str):
        super().__init__()
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if self.pos >= end:
            return 0
        byte_range = {"Range": f"bytes={self.pos}-{end - 1}"}
        request = urllib.request.Request(self.url, headers=byte_range)
        with urllib.request.urlopen(request, timeout=120) as r:
            if r.status != 206:
                raise OSError(f"{self.url}: no range support ({r.status})")
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def pinned_version(wheel_url: str, project: str) -> str:
    """The version a remote wheel pins project to (Requires-Dist: project==v)."""
    with zipfile.ZipFile(io.BufferedReader(_RemoteFile(wheel_url), 1 << 20)) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        for line in z.read(name).decode().splitlines():
            spec = line.removeprefix("Requires-Dist:").partition(";")[0]
            pinned, eq, version = spec.replace(" ", "").partition("==")
            if line.startswith("Requires-Dist:") and eq and pinned == project:
                return version
    raise LookupError(f"{wheel_url} pins no {project}")


def select(date: str = "") -> dict[str, str]:
    """The build args of the newest nightly (or the one dated date, YYYYMMDD)."""
    args = dockerfile_args("docker/Dockerfile.rocm_base")
    base = {
        p: args[f"{p.upper()}_VERSION"].partition("+")[0]
        for p in ("torch", "torchvision", "torchaudio")
    }
    python = "cp" + args["PYTHON_VERSION"].replace(".", "")
    head, tail = f"torch-{base['torch']}+rocm", f"-{python}-{python}-linux_x86_64.whl"
    torches = {
        name[len(head) : -len(tail)]: url
        for name, url in wheel_urls("torch").items()
        if name.startswith(head) and name.endswith(tail)
    }
    nightlies = [s for s in torches if s.rpartition("a")[2] == date or not date]
    if not nightlies:
        raise LookupError(f"No {head}<nightly {date or 'any'}>{tail} at {INDEX_URL}")
    sdk = max(nightlies, key=lambda s: s.rpartition("a")[2])
    return {
        "ROCM_RELEASE_WHEELS_MULTIARCH_URL": INDEX_URL,
        "ROCM_SDK_VERSION": sdk,
        **{f"{p.upper()}_VERSION": f"{v}+rocm{sdk}" for p, v in base.items()},
        "TRITON_VERSION": pinned_version(torches[sdk], "triton"),
        "ROCM_RUNTIME": "sdk",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="", help="YYYYMMDD: this nightly only")
    try:
        print(json.dumps(select(parser.parse_args().date)))
    except (OSError, http.client.HTTPException) as error:
        print(f"Reading the nightly index failed: {error}", file=sys.stderr)
        return EXIT_FETCH_FAILED
    except LookupError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
