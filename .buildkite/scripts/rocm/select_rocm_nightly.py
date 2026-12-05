#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select the TheRock nightly a ROCm tip-of-tree stack installs.

build.sh runs this on the build host (ROCM_TOT=1) with the system python3, so it
uses the standard library only. It keeps docker/Dockerfile.rocm_base's torch,
torchvision and torchaudio releases, Python and GPU arches, and picks the newest
nightly date that has every wheel the stack installs. It prints the stack's build
args as one line of JSON.
"""

import argparse
import datetime
import http.client
import io
import json
import sys
import urllib.error
import urllib.request
import zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin

INDEX_URL = "https://nightly.repo.amd.com/rocm/whl-next/"
# Its own status for "no complete nightly"; 75 (a fetch failed) retries the step.
EXIT_NO_NIGHTLY = 10
EXIT_FETCH_FAILED = 75


class NoNightly(Exception):
    """No date in the window has every wheel the stack installs."""


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(v for name, v in attrs if name == "href" and v)


def fetch_page(url: str) -> tuple[str, str]:
    """GET url, following redirects; returns (final URL, text)."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.geturl(), response.read().decode()


class _RemoteFile(io.RawIOBase):
    """A seekable view of a remote file that reads by HTTP Range requests."""

    def __init__(self, url: str):
        super().__init__()
        self.url, self.pos = url, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        base = (0, self.pos, self.size)[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer):
        end = min(self.size, self.pos + len(buffer))
        if self.pos >= end:
            return 0
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise OSError(f"{self.url}: no range support ({response.status})")
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def wheel_requires(url: str) -> list[str]:
    """The Requires-Dist lines of a remote wheel, without downloading it."""
    raw = io.BufferedReader(_RemoteFile(url), buffer_size=1 << 20)
    with zipfile.ZipFile(raw) as wheel:
        (name,) = (
            n
            for n in wheel.namelist()
            if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
        )
        lines = wheel.read(name).decode().splitlines()
    return [
        line.partition(":")[2].strip()
        for line in lines
        if line.startswith("Requires-Dist:")
    ]


def dockerfile_args(text: str) -> dict[str, str]:
    """The global ARG defaults of a Dockerfile (those before its first FROM)."""
    args = {}
    for line in text.splitlines():
        if line.startswith("FROM "):
            break
        if line.startswith("ARG ") and "=" in line:
            name, _, value = line[len("ARG ") :].partition("=")
            quoted = value.startswith('"')
            args[name] = value[1:].partition('"')[0] if quoted else value.split(" ")[0]
    return args


def nightly_date(sdk: str) -> str:
    """`10.3.0a20261201` -> `20261201`; "" when it is not a nightly."""
    _, a, date = sdk.rpartition("a")
    return date if a and len(date) == 8 and date.isdigit() else ""


def _project(name: str) -> str:
    """The PEP 503 name: `amd_torch_device_gfx12_0` -> `amd-torch-device-gfx12-0`."""
    return name.lower().replace("_", "-").replace(".", "-")


class Index:
    """The nightly PEP 503 index; each project page is fetched once."""

    def __init__(self, url: str, python: str):
        self.url, self.python, self._pages = url, python, {}

    def versions(self, project: str) -> dict[str, str]:
        """{version: URL} of the project's Linux x86_64 files for this Python."""
        if project not in self._pages:
            try:
                page_url, html = fetch_page(urljoin(self.url, f"{project}/"))
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                page_url, html = "", ""
            parser = _Links()
            parser.feed(html)
            found = {}
            for href in parser.hrefs:
                filename = unquote(href.rpartition("/")[2].partition("#")[0])
                if filename.endswith(".tar.gz"):
                    found[filename[: -len(".tar.gz")].rpartition("-")[2]] = ""
                    continue
                parts = filename.removesuffix(".whl").split("-")
                if filename.endswith(".whl") and len(parts) in (5, 6):
                    python, platform = parts[-3], parts[-1]
                    if python in (self.python, "py3") and platform.endswith(
                        "linux_x86_64"
                    ):
                        found[parts[1]] = urljoin(page_url, href)
            self._pages[project] = found
        return self._pages[project]

    def missing(self, wanted: dict[str, str]) -> list[str]:
        """The `project==version` of wanted that the index lacks."""
        return [f"{p}=={v}" for p, v in wanted.items() if v not in self.versions(p)]


def _pins(requires: list[str], extra: str = "") -> dict[str, str]:
    """{project: version} of the `==` requirements under extra ("" = none)."""
    pins = {}
    for requirement in requires:
        spec, _, marker = (s.replace(" ", "") for s in requirement.partition(";"))
        name, eq, version = spec.partition("==")
        if eq and marker == (f'extra=="{extra}"' if extra else ""):
            pins[_project(name)] = version
    return pins


def resolve(index: Index, versions: dict[str, str], arches: list[str], sdk: str):
    """The stack's build args for nightly sdk, or the wheels it lacks.

    Args:
        index: The nightly index.
        versions: Base versions of torch, torchvision and torchaudio.
        arches: The GPU arches the stack installs device wheels for.
        sdk: The nightly's ROCm version, e.g. `10.3.0a20261201`.

    Returns:
        (build args, []) or (None, the missing `project==version`s).

    """
    local = f"+rocm{sdk}"
    wanted = {p: v + local for p, v in versions.items()}
    wanted |= {"rocm": sdk}
    wanted |= {f"rocm-sdk-{p}": sdk for p in ("core", "libraries", "devel")}
    wanted |= {f"rocm-sdk-device-{arch}": sdk for arch in arches}
    if missing := index.missing(wanted):
        return None, missing
    torch = wheel_requires(index.versions("torch")[wanted["torch"]])
    vision = wheel_requires(index.versions("torchvision")[wanted["torchvision"]])
    if f"rocm[libraries]=={sdk}" not in (r.replace(" ", "") for r in torch):
        return None, [f"torch {wanted['torch']} pinning rocm[libraries]=={sdk}"]
    triton = _pins(torch).get("triton", "")
    devices = {"triton": triton}
    for arch in arches:
        devices |= _pins(torch, f"device-{arch}") | _pins(vision, f"device-{arch}")
    if missing := index.missing(devices):
        return None, missing
    return {
        "ROCM_RELEASE_WHEELS_MULTIARCH_URL": index.url,
        "ROCM_SDK_VERSION": sdk,
        "TORCH_VERSION": wanted["torch"],
        "TORCHVISION_VERSION": wanted["torchvision"],
        "TORCHAUDIO_VERSION": wanted["torchaudio"],
        "TRITON_VERSION": triton,
        "ROCM_RUNTIME": "sdk",
    }, []


def select(index: Index, dockerfile: str, date: str, days: int, today):
    """The build args of the newest complete nightly, or the one dated date.

    Raises:
        NoNightly: No candidate date has every wheel; the message says why.

    """
    args = dockerfile_args(dockerfile)
    versions = {
        p: args[f"{p.upper()}_VERSION"].partition("+")[0]
        for p in ("torch", "torchvision", "torchaudio")
    }
    arches = args["PYTORCH_ROCM_ARCH"].split(";")
    oldest = (today - datetime.timedelta(days=days)).strftime("%Y%m%d")
    candidates = []
    for version in index.versions("torch"):
        base, _, sdk = version.partition("+rocm")
        day = nightly_date(sdk)
        if base == versions["torch"] and (day == date if date else day >= oldest):
            candidates.append((day, sdk))
    tried = []
    for _, sdk in sorted(candidates, reverse=True):
        stack, missing = resolve(index, versions, arches, sdk)
        if stack:
            return stack, tried
        tried.append(f"{sdk}: no {', '.join(missing)}")
    scope = f"dated {date}" if date else f"since {oldest}"
    raise NoNightly(
        f"No complete TheRock nightly {scope} for torch {versions['torch']} "
        f"({index.python}) at {index.url}" + "".join(f"\n  {line}" for line in tried)
    )


def annotation(stack: dict[str, str], tried: list[str]) -> str:
    """The Buildkite annotation naming the nightly this build tests."""
    pins = ", ".join(
        f"{p.lower()} `{stack[f'{p}_VERSION']}`"
        for p in ("TORCH", "TRITON", "TORCHVISION", "TORCHAUDIO")
    )
    skipped = "".join(f"\n\nSkipped incomplete nightly {line}" for line in tried)
    return (
        f":test_tube: **ROCm tip-of-tree**: TheRock nightly "
        f"`{stack['ROCM_SDK_VERSION']}` from "
        f"{stack['ROCM_RELEASE_WHEELS_MULTIARCH_URL']} with the SDK's own ROCr and "
        f"CLR: {pins}" + skipped
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dockerfile", default="docker/Dockerfile.rocm_base")
    parser.add_argument("--index-url", default=INDEX_URL)
    parser.add_argument("--date", default="", help="YYYYMMDD: this nightly only")
    parser.add_argument("--days", type=int, default=7, help="how far back to look")
    parser.add_argument("--annotation-file", help="default: stderr")
    args = parser.parse_args(argv)
    with open(args.dockerfile) as f:
        dockerfile = f.read()
    python = "cp" + dockerfile_args(dockerfile)["PYTHON_VERSION"].replace(".", "")
    today = datetime.date.today()
    try:
        stack, tried = select(
            Index(args.index_url, python), dockerfile, args.date, args.days, today
        )
    except NoNightly as error:
        print(error, file=sys.stderr)
        return EXIT_NO_NIGHTLY
    except (OSError, http.client.HTTPException) as error:
        print(f"Reading the nightly index failed: {error}", file=sys.stderr)
        return EXIT_FETCH_FAILED
    note = annotation(stack, tried)
    if args.annotation_file:
        with open(args.annotation_file, "w") as f:
            f.write(note + "\n")
    else:
        print(note, file=sys.stderr)
    print(json.dumps(stack))
    return 0


if __name__ == "__main__":
    sys.exit(main())
