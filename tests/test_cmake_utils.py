# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _get_cmake_bin() -> str:
    cmake = shutil.which("cmake")
    if cmake:
        return cmake
    venv_cmake = Path(sys.executable).parent / "cmake"
    if venv_cmake.is_file():
        return str(venv_cmake)
    return "cmake"


def _check_loose_intersection(
    tmp_path: Path,
    src_archs: str,
    tgt_archs: str,
    expected: str,
    *,
    compiler: str | None = None,
):
    repo_root = Path(__file__).parents[1]
    script = tmp_path / "test_cuda_archs.cmake"
    if compiler is None:
        select = f'cuda_archs_loose_intersection(actual "{src_archs}" "{tgt_archs}")'
    else:
        select = (
            f'set(CMAKE_CUDA_COMPILER_VERSION "{compiler}")\n'
            f'cuda_archs_for_compiler(actual "{tgt_archs}" {src_archs})'
        )
    script.write_text(
        f"""
cmake_minimum_required(VERSION 3.26)
include("{repo_root / "cmake" / "cuda.cmake"}")
{select}
if(NOT "${{actual}}" STREQUAL "{expected}")
  message(FATAL_ERROR "Expected '{expected}', got '${{actual}}'")
endif()
"""
    )

    subprocess.run([_get_cmake_bin(), "-P", script], check=True)


@pytest.mark.parametrize(
    ("src_archs", "tgt_archs", "expected"),
    [
        pytest.param(
            "10.7f", "7.5;8.0;8.6;8.9;9.0;10.0;12.0", "", id="cu134-release-list"
        ),
        pytest.param("10.7f", "10.0a", "", id="lower-minor-arch-specific"),
        pytest.param("12.1f", "12.0", "", id="lower-minor-plain"),
        pytest.param("10.3f", "10.0a;10.7a", "10.7a", id="skips-lower-minor"),
        pytest.param("12.0f", "12.1a", "12.1a", id="higher-minor"),
    ],
)
def test_family_arch_fallback_never_picks_lower_minor(
    tmp_path: Path, src_archs: str, tgt_archs: str, expected: str
):
    _check_loose_intersection(tmp_path, src_archs, tgt_archs, expected)


@pytest.mark.parametrize(
    ("src_archs", "tgt_archs", "expected"),
    [
        pytest.param(
            "7.5;8.0;8.6;9.0;9.0a", "8.0;8.9;9.0", "8.0;8.6;9.0;9.0a", id="plain-loose"
        ),
        pytest.param("8.0+PTX", "9.0", "8.0+PTX", id="ptx-cross-major"),
        pytest.param("8.0", "9.0", "", id="plain-no-cross-major"),
        pytest.param("9.0", "9.0a;9.0", "9.0a;9.0", id="plain-takes-tgt-suffix"),
        pytest.param("9.0a", "9.0", "9.0a", id="a-exact"),
        pytest.param("10.0a", "10.3", "", id="a-not-higher-minor"),
        pytest.param("9.0a", "10.0", "", id="sm90a-exact-only"),
        pytest.param("10.0f", "10.0a;10.7a", "10.0a;10.7a", id="f-each-target"),
        pytest.param("10.0f", "10.1", "", id="f-sm101-own-family"),
        pytest.param("10.1f", "10.3", "", id="f-sm101-no-fallback"),
        pytest.param("10.1f", "10.1a", "10.1a", id="f-sm101-exact"),
        pytest.param("10.0f+PTX", "10.3", "10.0f+PTX", id="f-keeps-ptx"),
        pytest.param("10.0a", "10.0f", "10.0a", id="no-downgrade-a-to-f"),
        pytest.param("10.0f", "10.7", "10.0f", id="no-downgrade-f-to-plain"),
        pytest.param("10.0f", "10.0", "10.0f", id="no-downgrade-f-to-plain-same"),
        pytest.param("8.0", "8.0f;8.9f", "8.0f;8.0", id="plain-source-reused"),
        pytest.param(
            "11.0+PTX",
            "11.0a;12.0",
            "11.0a+PTX;11.0+PTX",
            id="ptx-kept-with-target-suffix",
        ),
        pytest.param(
            "10.0;10.0f;10.0a", "10.0", "10.0;10.0a", id="strongest-source-suffix"
        ),
        pytest.param("8.0;8.0+PTX", "8.0;8.9", "8.0+PTX", id="plain-ptx-tie"),
        pytest.param("10.0f;10.0f+PTX", "10.3", "10.0f+PTX", id="family-ptx-tie"),
        pytest.param("10.0f", "10.0;10.7", "10.0f", id="deduplicated"),
        pytest.param("", "9.0", "", id="empty-src"),
        pytest.param("9.0", "", "", id="empty-tgt"),
        pytest.param("9.0a;", ";9.0;;", "9.0a", id="empty-list-elements"),
        pytest.param(
            "10.0;10.0a", "10.0", "10.0;10.0a", id="plain-preserved-with-arch-source"
        ),
        pytest.param(
            "10.0;10.0f", "10.0", "10.0;10.0f", id="plain-preserved-with-family-source"
        ),
        pytest.param(
            "10.0;10.0a", "10.0a", "10.0a", id="only-arch-target-does-not-add-plain"
        ),
        pytest.param(
            "10.0;10.0f",
            "10.0a",
            "10.0a",
            id="only-arch-target-from-family-does-not-add-plain",
        ),
        pytest.param("10.0a", "10.0", "10.0a", id="arch-source-does-not-invent-plain"),
        pytest.param(
            "10.0+PTX;10.0a", "10.0", "10.0+PTX;10.0a", id="preserved-plain-keeps-ptx"
        ),
        pytest.param(
            "10.0;10.0+PTX;10.0f+PTX",
            "10.0",
            "10.0+PTX;10.0f+PTX",
            id="preserved-plain-ptx-tie",
        ),
        pytest.param(
            "10.0;10.0a",
            "10.0;10.3",
            "10.0;10.0a",
            id="plain-preserves-forward-compatible-code",
        ),
        pytest.param(
            "10.0;10.0a",
            "10.0a;10.0",
            "10.0a;10.0",
            id="plain-preserved-in-target-order",
        ),
        pytest.param("10.0f", "10.7f", "10.0f", id="rubin-family-request"),
        pytest.param("10.0f", "10.7a", "10.7a", id="rubin-arch-specific-request"),
        pytest.param(
            "10.0f;10.3f", "10.7;10.0", "10.0f", id="rubin-reuses-selected-family"
        ),
        pytest.param(
            "10.0f;10.7f", "10.0;10.7", "10.0f;10.7f", id="rubin-native-family"
        ),
        pytest.param(
            "10.0f;10.3f+PTX",
            "10.0;10.7",
            "10.0f;10.3f+PTX",
            id="rubin-fallback-keeps-ptx",
        ),
        pytest.param("12.0f", "12.0;12.1", "12.0f", id="sm12x-family-reuse"),
        pytest.param("10.0f;10.7f", "10.7", "10.7f", id="exact-before-fallback"),
        pytest.param(
            "10.0f;10.7f", "10.7a;10.3a", "10.7a;10.3a", id="mixed-exact-fallback"
        ),
    ],
)
def test_cuda_archs_select_compatible_variants(
    tmp_path: Path, src_archs: str, tgt_archs: str, expected: str
):
    _check_loose_intersection(tmp_path, src_archs, tgt_archs, expected)
    if ";" in src_archs:
        _check_loose_intersection(
            tmp_path, ";".join(reversed(src_archs.split(";"))), tgt_archs, expected
        )


@pytest.mark.parametrize(
    ("compiler", "src_archs", "tgt_archs", "expected"),
    [
        ("12.9", "12.9: 10.0f", "10.1", ""),
        ("12.9", "12.8: 10.1a 12.9: 10.0f", "10.1", "10.1a"),
        ("13.5", "12.9: 10.0f 13.4: 10.7a", "10.7", "10.7a"),
        ("13.5", "13.0: 12.0f 12.1a", "12.1", "12.1a"),
        ("13.5", "12.8: 12.1a 13.0: 12.0f", "12.1", "12.0f"),
    ],
)
def test_cuda_archs_for_compiler_keeps_distinct_architectures(
    tmp_path: Path, compiler: str, src_archs: str, tgt_archs: str, expected: str
):
    _check_loose_intersection(
        tmp_path, src_archs, tgt_archs, expected, compiler=compiler
    )


@pytest.mark.parametrize(("src_archs", "tgt_archs"), [("sm_90", "9.0"), ("9.0", "90")])
def test_cuda_archs_reject_invalid_input(
    tmp_path: Path, src_archs: str, tgt_archs: str
):
    with pytest.raises(subprocess.CalledProcessError):
        _check_loose_intersection(tmp_path, src_archs, tgt_archs, "")


@pytest.mark.parametrize(
    ("compiler", "targets", "options", "expected"),
    [
        pytest.param(
            "13.5",
            "9.0;10.0;10.7",
            "PREFER_ARCHS 13.0: 10.0f",
            ["sm_90", "sm_100f"],
            id="prefer-family-with-generic-fallback",
        ),
        pytest.param(
            "13.5",
            "10.7+PTX",
            "PREFER_ARCHS 13.0: 10.0f",
            ["sm_100f", "compute_100f"],
            id="preferred-image-keeps-ptx",
        ),
        pytest.param(
            "12.9",
            "10.0",
            "EXTRA_ARCHS 12.9: 10.3a",
            ["sm_100", "sm_103a"],
            id="add-covered-specialization",
        ),
        pytest.param(
            "12.8",
            "10.0",
            "EXTRA_ARCHS 12.9: 10.3a",
            ["sm_100"],
            id="extra-needs-newer-compiler",
        ),
        pytest.param(
            "13.5",
            "9.0;10.0a;10.7",
            "EXTRA_ARCHS 12.9: 10.3a",
            ["sm_90", "sm_100a", "sm_107"],
            id="no-covering-image",
        ),
        pytest.param(
            "13.5",
            "10.0a",
            "EXTRA_ARCHS 10.0f 10.3a",
            ["sm_100a", "sm_100f"],
            id="extras-cannot-trigger-extras",
        ),
    ],
)
def test_optional_cuda_sources_images(tmp_path, compiler, targets, options, expected):
    flags = _source_flags(
        tmp_path,
        f"""
set(CMAKE_CUDA_COMPILER_VERSION "{compiler}")
set(CUDA_ARCHS "{targets}")
optional_cuda_sources(probe ARCHS ALL {options} SRCS probe.cu)
""",
    )
    assert [part.split(">")[0] for part in flags.split(",code=")[1:]] == expected


def _source_flags(tmp_path: Path, commands: str) -> str:
    cuda = Path(__file__).parents[1] / "cmake" / "cuda.cmake"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.26)\n"
        "project(arch_flags NONE)\n"
        f'include("{cuda.as_posix()}")\n'
        f"{commands}\n"
        "get_source_file_property(FLAGS probe.cu COMPILE_OPTIONS)\n"
        'message("FLAGS:${FLAGS}")\n'
    )
    proc = subprocess.run(
        [_get_cmake_bin(), "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stderr


@pytest.mark.parametrize("suffix", ["a", "f"])
def test_suffixed_ptx_generates_sass_and_ptx(tmp_path, suffix):
    flags = _source_flags(
        tmp_path,
        f'cuda_archs_loose_intersection(OUT "11.0+PTX" "11.0{suffix}")\n'
        'set_gencode_flags_for_srcs(SRCS probe.cu CUDA_ARCHS "${OUT}")',
    )
    assert f"arch=compute_110{suffix},code=sm_110{suffix}" in flags
    assert f"arch=compute_110{suffix},code=compute_110{suffix}" in flags


@pytest.mark.parametrize("suffix", ["a", "f"])
def test_plain_arch_kept_when_suffixed_variant_also_requested(
    tmp_path: Path, suffix: str
):
    """Keep sm_100 usable on B300 when a suffixed variant is also requested."""
    _check_loose_intersection(
        tmp_path,
        "7.5;8.0;8.6;8.7;8.9;9.0;10.0;11.0;12.0",
        f"7.5;8.0;8.6;8.7;8.9;9.0a;10.0;10.0{suffix};12.0;12.1",
        f"7.5;8.0;8.6;8.7;8.9;9.0a;10.0;10.0{suffix};12.0",
    )


def test_extract_archs_prefers_sass_target_over_corrupted_virtual_arch(
    tmp_path: Path,
):
    """Torch's autodetection can emit a bogus arch=compute_* half (e.g.
    capability 12.1 corrupted to arch=compute_20,code=sm_121); the SASS
    target must win, while PTX-only entries keep the virtual arch."""
    repo_root = Path(__file__).parents[1]
    script = tmp_path / "test_extract_archs.cmake"
    script.write_text(
        f"""
cmake_minimum_required(VERSION 3.26)
include("{repo_root / "cmake" / "cuda.cmake"}")
extract_unique_cuda_archs_ascending(actual
  "-gencode arch=compute_20,code=sm_121;\
-gencode arch=compute_80,code=sm_80;\
-gencode arch=compute_80,code=compute_80;\
-gencode arch=compute_90a,code=compute_90a;\
-gencode arch=compute_100f,code=sm_100f")
if(NOT "${{actual}}" STREQUAL "8.0;9.0a;10.0f;12.1")
  message(FATAL_ERROR "Expected '8.0;9.0a;10.0f;12.1', got '${{actual}}'")
endif()
"""
    )

    subprocess.run([_get_cmake_bin(), "-P", script], check=True)


def test_inkling2_kernels_include_hopper(tmp_path: Path):
    """Regression test for https://github.com/vllm-project/vllm/issues/69046.

    The vllm-openai:inkling-2-mini image shipped the Inkling2 kernels
    (csrc/inkling2/conv_mix.cu, allreduce_conv_mix.cu, seq_parallel.cu) only
    for sm_100: the CMakeLists.txt arch list had no 9.0a entry, so on H100
    (sm_90) launches failed with "no kernel image is available for execution
    on the device". Hopper support was added in #67880; pin the arch lists in
    CMakeLists.txt so that every standard Docker/release build (whose
    TORCH_CUDA_ARCH_LIST includes 9.0) still yields a 9.0a cubin.
    """
    repo_root = Path(__file__).parents[1]
    cmake_lists = (repo_root / "CMakeLists.txt").read_text()
    marker = "cuda_archs_loose_intersection(INKLING2_KERNEL_ARCHS"
    src_lists = []
    start = 0
    while True:
        i = cmake_lists.find(marker, start)
        if i < 0:
            break
        q1 = cmake_lists.index('"', i)
        q2 = cmake_lists.index('"', q1 + 1)
        src_lists.append(cmake_lists[q1 + 1 : q2])
        start = q2 + 1
    assert src_lists, "INKLING2_KERNEL_ARCHS block not found in CMakeLists.txt"
    # Standard build arch lists (docker/Dockerfile, docker/versions.json,
    # .buildkite/release-pipeline.yaml) all include 9.0.
    tgt_lists = (
        "7.5;8.0;8.6;8.9;9.0;10.0;11.0;12.0",  # Dockerfile default
        "7.5;8.0;8.6;8.9;9.0;10.0;12.0",  # release pipeline x86_64
        "8.0;8.7;8.9;9.0;10.0;11.0;12.0",  # release pipeline aarch64
    )
    for src_archs in src_lists:
        for tgt_archs in tgt_lists:
            script = tmp_path / "test_inkling2_archs.cmake"
            script.write_text(
                f"""
cmake_minimum_required(VERSION 3.26)
include("{repo_root / "cmake" / "utils.cmake"}")
cuda_archs_loose_intersection(actual "{src_archs}" "{tgt_archs}")
if(NOT "9.0a" IN_LIST actual)
  message(FATAL_ERROR "Inkling2 kernels miss Hopper (9.0a) for target list '{tgt_archs}': got '${{actual}}'")
endif()
"""
            )
            subprocess.run([_get_cmake_bin(), "-P", script], check=True)

def test_clear_cuda_gencode_flags(tmp_path: Path):
    repo_root = Path(__file__).parents[1]
    script = tmp_path / "test_clear_flags.cmake"
    script.write_text(
        f"""
cmake_minimum_required(VERSION 3.26)
include("{repo_root / "cmake" / "utils.cmake"}")
set(CMAKE_CUDA_FLAGS "-Wall -gencode arch=compute_80,code=sm_80")
clear_cuda_gencode_flags(CUDA_ARCH_FLAGS)
if(NOT "${{CMAKE_CUDA_FLAGS}}" STREQUAL "-Wall ")
  message(FATAL_ERROR "Expected '-Wall ', got '${{CMAKE_CUDA_FLAGS}}'")
endif()
if(NOT "${{CUDA_ARCH_FLAGS}}" STREQUAL "-gencode arch=compute_80,code=sm_80")
  message(FATAL_ERROR "Expected '-gencode arch=compute_80,code=sm_80', "
    "got '${{CUDA_ARCH_FLAGS}}'")
endif()
"""
    )

    subprocess.run([_get_cmake_bin(), "-P", script], check=True)


def test_hipify_records_original_sources_and_headers_without_modifying_them(tmp_path):
    project = tmp_path / "source"
    output = tmp_path / "build" / "csrc"
    project.mkdir()
    source = project / "probe.cu"
    header = project / "cuda_shared.h"
    source.write_text('#include "cuda_shared.h"\n__global__ void probe() {}\n')
    header.write_text("#include <cuda_runtime.h>\n")
    original = {path.name: path.read_bytes() for path in project.iterdir()}
    script = Path(__file__).parents[1] / "cmake" / "hipify.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "-p",
            str(project),
            "-o",
            str(output),
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert {path.name: path.read_bytes() for path in project.iterdir()} == original
    provenance = json.loads((output / "hipify-source-map.json").read_text())
    assert provenance[str(output / "probe.hip")] == str(source)
    assert provenance[str(output / "cuda_shared.h")] == str(header)
    assert provenance[str(output / "hip_shared.h")] == str(header)
    assert '#include "hip_shared.h"' in (output / "probe.hip").read_text()
