# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import os
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "ci" / "image_layers.py"
spec = importlib.util.spec_from_file_location("image_layers", SCRIPT)
assert spec is not None and spec.loader is not None
image_layers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image_layers)

SITE = image_layers.SITE_PACKAGES


def make_csrc_wheel(path: Path, names: list[str]) -> Path:
    with zipfile.ZipFile(path, "w") as wheel:
        for name in names:
            member = zipfile.ZipInfo(name)
            member.external_attr = 0o755 << 16
            wheel.writestr(member, f"# {name}\n")
    return path


def make_python_install(out: Path, files: dict[str, str]) -> Path:
    """Lays out what `pip install --prefix <out>/usr/local` would create."""
    site = out / image_layers.PYTHON_LIB / "site-packages"
    dist_info = site / "vllm-0.1.dist-info"
    script = out / "usr/local/bin/vllm"
    for path in (dist_info, script.parent):
        path.mkdir(parents=True)
    script.write_text("#!/usr/local/bin/python3.99\nimport vllm\n")
    rows = [image_layers.record_row(script, os.path.relpath(script, site))]
    for name, text in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows.append(image_layers.record_row(path, name))
    rows.append(["vllm-0.1.dist-info/RECORD", "", ""])
    image_layers.write_rows(dist_info / "RECORD", rows)
    return out


def test_native_keeps_compiled_and_vendored_files_only(tmp_path):
    vendored = "vllm/third_party/deep_gemm/utils.py"
    names = ["vllm/_C.abi3.so", vendored, "vllm/envs.py", "vllm/__init__.py"]
    # csrc-build extracts these from the published wheel it reuses.
    names += ["vllm/vllm-rs", "vllm/_rust_parser.abi3.so"]
    wheel = make_csrc_wheel(tmp_path / "v.whl", [*names, "vllm-0.dist-info/METADATA"])
    out, record = tmp_path / "out", tmp_path / "record.csv"

    image_layers.lay_out_native(wheel, out, record)

    assert [row[0] for row in image_layers.read_rows(record)] == names[:2]
    assert os.access(out / SITE / "vllm/_C.abi3.so", os.X_OK)
    assert not (out / SITE / "vllm/envs.py").exists()
    assert list((out / SITE / vendored).parent.glob("__pycache__/*.pyc"))


def test_native_rejects_a_wheel_without_extensions(tmp_path):
    wheel = make_csrc_wheel(tmp_path / "v.whl", ["vllm/third_party/a.py"])
    with pytest.raises(SystemExit, match="No compiled extensions"):
        image_layers.lay_out_native(wheel, tmp_path / "out", tmp_path / "record.csv")


@pytest.mark.parametrize("extension", [[], ["_rust_parser.abi3.so"]])
def test_rust_links_the_frontend_and_takes_optional_extensions(tmp_path, extension):
    package = tmp_path / "vllm"
    package.mkdir()
    for name in ["vllm-rs", *extension, "unrelated.txt"]:
        (package / name).write_text(name)
    out, record = tmp_path / "out", tmp_path / "record.csv"

    image_layers.lay_out_rust(package, out, record)

    expected = [f"vllm/{name}" for name in ["vllm-rs", *extension]]
    assert [row[0] for row in image_layers.read_rows(record)] == expected
    link = out / "usr/local/bin/vllm-rs"
    assert os.readlink(link) == f"/{SITE}/vllm/vllm-rs"


def test_python_record_lists_every_layer(tmp_path):
    out = make_python_install(tmp_path / "out", {"vllm/a.py": "a = 1\n"})
    native = tmp_path / "native.csv"
    image_layers.write_rows(native, [["vllm/_C.abi3.so", "sha256=x", "1"]])
    rust = tmp_path / "rust.csv"
    image_layers.write_rows(rust, [["vllm/vllm-rs", "sha256=y", "2"]])

    image_layers.lay_out_python(out, [native, rust])

    site = out / SITE
    rows = image_layers.read_rows(site / "vllm-0.1.dist-info/RECORD")
    by_name = {row[0]: row for row in rows}
    assert by_name["vllm/_C.abi3.so"] == ["vllm/_C.abi3.so", "sha256=x", "1"]
    assert by_name["vllm/vllm-rs"] == ["vllm/vllm-rs", "sha256=y", "2"]
    assert by_name["vllm/a.py"] == image_layers.record_row(
        site / "vllm/a.py", "vllm/a.py"
    )
    # The rewritten script keeps a matching hash.
    script = out / "usr/local/bin/vllm"
    assert script.read_text() == "#!/usr/bin/python3\nimport vllm\n"
    name = "../../../bin/vllm"
    assert by_name[name] == image_layers.record_row(script, name)


def test_python_rejects_a_file_that_differs_from_another_layer(tmp_path):
    out = make_python_install(tmp_path / "out", {"vllm/a.py": "a = 1\n"})
    native = tmp_path / "native.csv"
    image_layers.write_rows(native, [["vllm/a.py", "sha256=other", "6"]])
    with pytest.raises(SystemExit, match="vllm/a.py differs"):
        image_layers.lay_out_python(out, [native])


METADATA = """Name: vllm
Requires-Dist: torch==2.0.0
Requires-Dist: Some_Pkg[cu13]>=1.2; python_version >= "3"
Requires-Dist: old-python-only; python_version < "3"
Requires-Dist: optional-dep; extra == "audio"
"""
CUDA = {"torch": "2.0.0+cu132", "some-pkg": "1.3rc1", "cuda-lib": "13.1"}


@pytest.mark.parametrize(
    "changed,unmet",
    [
        ({}, []),
        ({"torch": "2.0.1"}, ["torch==2.0.0: 2.0.1 is installed"]),
        ({"torch": None}, ["torch==2.0.0: not installed"]),
        ({"cuda-lib": None}, ['cuda-lib>=13; extra == "cu13": not installed']),
    ],
)
def test_unmet_requirements(tmp_path, changed, unmet):
    for name, version in (CUDA | changed).items():
        if version is None:
            continue
        dist_info = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n"
            'Requires-Dist: cuda-lib>=13; extra == "cu13"\n'
            'Requires-Dist: never-installed; extra == "other"\n'
        )
    metadata = tmp_path / "METADATA"
    metadata.write_text(METADATA)
    assert image_layers.unmet_requirements(metadata, tmp_path) == unmet
