#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pick the TheRock nightly a ROCm tip-of-tree stack installs.

build.sh runs this on the build host with its python3, so it uses the standard
library only. It takes the newest nightly of docker/Dockerfile.rocm_base's torch
release that has every wheel the stack installs (a nightly is uploaded over
hours) and prints the stack's build args as one line of JSON.
"""

import argparse
import functools
import http.client
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from urllib.parse import unquote, urljoin

INDEX_URL = "https://nightly.repo.amd.com/rocm/whl-next/"
# 75 (a fetch failed) retries the step.
EXIT_FETCH_FAILED = 75
# How many of the newest nightlies to try.
NIGHTLIES = 7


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


@functools.cache
def versions(project: str, python: str) -> dict[str, str]:
    """{version: URL} of a project's sdists and Linux x86_64 wheels for python."""
    try:
        files = wheel_urls(project)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        return {}
    found = {}
    for name, url in files.items():
        if name.endswith(".tar.gz"):
            found[name.removesuffix(".tar.gz").rpartition("-")[2]] = url
        elif name.endswith("linux_x86_64.whl") and name.split("-")[-3] in (
            python,
            "py3",
        ):
            found[name.split("-")[1]] = url
    return found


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


def pins(wheel_url: str, extras: set[str]) -> dict[str, str]:
    """{project: version} a remote wheel pins with `==`, itself or in extras."""
    with zipfile.ZipFile(io.BufferedReader(_RemoteFile(wheel_url), 1 << 20)) as z:
        name = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        lines = z.read(name).decode().splitlines()
    found = {}
    for line in lines:
        if not line.startswith("Requires-Dist:"):
            continue
        spec, _, marker = line.removeprefix("Requires-Dist:").partition(";")
        project, eq, version = spec.replace(" ", "").partition("==")
        extra = marker.replace(" ", "").partition('extra=="')[2].rstrip('"')
        if eq and (not extra or extra in extras):
            found[project.partition("[")[0].lower().replace("_", "-")] = version
    return found


def select(date: str = "") -> tuple[dict[str, str], list[str]]:
    """The build args of the newest complete nightly (or the one dated date,
    YYYYMMDD), and the newer nightlies it skipped."""
    args = dockerfile_args("docker/Dockerfile.rocm_base")
    base = {
        p: args[f"{p.upper()}_VERSION"].partition("+")[0]
        for p in ("torch", "torchvision", "torchaudio")
    }
    python = "cp" + args["PYTHON_VERSION"].replace(".", "")
    arches = args["PYTORCH_ROCM_ARCH"].split(";")
    extras = {f"device-{arch}" for arch in arches}

    def day(sdk: str) -> str:
        return sdk.rpartition("a")[2]

    sdks = {
        version.partition("+rocm")[2]
        for version in versions("torch", python)
        if version.startswith(f"{base['torch']}+rocm")
    }
    nightlies = [s for s in sdks if day(s).isdigit() and date in ("", day(s))]

    def missing(wanted: dict[str, str]) -> list[str]:
        return [f"{p}=={v}" for p, v in wanted.items() if v not in versions(p, python)]

    skipped = []
    for sdk in sorted(nightlies, key=day, reverse=True)[:NIGHTLIES]:
        wanted = {p: f"{v}+rocm{sdk}" for p, v in base.items()}
        wanted |= {f"rocm-sdk-{p}": sdk for p in ("core", "libraries", "devel")}
        wanted |= {f"rocm-sdk-device-{arch}": sdk for arch in arches}
        if not (lacking := missing(wanted)):
            for p in ("torch", "torchvision"):
                wanted |= pins(versions(p, python)[wanted[p]], extras)
            lacking = missing(wanted)
        if not lacking:
            stack = {
                "ROCM_RELEASE_WHEELS_MULTIARCH_URL": INDEX_URL,
                "ROCM_SDK_VERSION": sdk,
                **{f"{p.upper()}_VERSION": wanted[p] for p in (*base, "triton")},
                "ROCM_RUNTIME": "sdk",
            }
            return stack, skipped
        skipped.append(f"{sdk}: no {', '.join(lacking)}")
    raise LookupError(
        f"No complete nightly of torch {base['torch']} {date} at {INDEX_URL}"
        + "".join(f"\n  {line}" for line in skipped)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="", help="YYYYMMDD: this nightly only")
    try:
        stack, skipped = select(parser.parse_args().date)
    except (OSError, http.client.HTTPException) as error:
        print(f"Reading the nightly index failed: {error}", file=sys.stderr)
        return EXIT_FETCH_FAILED
    except LookupError as error:
        print(error, file=sys.stderr)
        return 1
    for line in skipped:
        print(f"Skipped incomplete nightly {line}", file=sys.stderr)
    print(json.dumps(stack))
    return 0


if __name__ == "__main__":
    sys.exit(main())
