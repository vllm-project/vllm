# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
from unittest.mock import Mock

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tests.compile.backend import TestBackend
from vllm import LLM, SamplingParams, ir
from vllm.compilation.caching import compute_env_and_config_hashes
from vllm.compilation.passes.ir.lowering_pass import VllmIRLoweringPass
from vllm.config import get_current_vllm_config
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.model_executor import kernel_packages
from vllm.platforms import current_platform

SITE = "vllm.model_executor.layers.mamba.ops.ssd_chunk_scan._chunk_scan_fwd"
# A pass-through Solution with a setup step, fitting one-chunk prefills (K == 1).
KERNEL = """\
from vllm.model_executor.layers.mamba.ops import ssd_chunk_scan


def setup(context):
    return None


def run(state, **kwargs):
    return ssd_chunk_scan._chunk_scan_fwd.__wrapped__(**kwargs)
"""
SHAPES = {"cb": "KGSS", "x": "LHP", "dt": "HKS", "dA_cumsum": "HKS", "C": "LGN"}
SHAPES |= {"states": "KHPN", "cu_chunk_seqlens": "J", "out": "LHP", "seq_idx": "K"}
SHAPES |= {"D": "H"}
MAMBA2 = {
    "architectures": ["Mamba2ForCausalLM"],
    "model_type": "mamba2",
    "hidden_size": 256,
    "num_hidden_layers": 1,
    "num_heads": 8,
    "head_dim": 64,
    "n_groups": 1,
    "state_size": 64,
    "vocab_size": 1024,
    "torch_dtype": "bfloat16",
}


def package(root, kernel=KERNEL, chunks=1):
    definition = {
        "name": "chunk_scan",
        "op_type": "mamba",
        "tags": [f"fi_api:{SITE}"],
        "axes": {"K": {"type": "const", "value": chunks}},
        "inputs": {name: {"shape": list(axes)} for name, axes in SHAPES.items()},
        "outputs": {},
    }
    solution = {
        "name": "pass_through",
        "definition": "chunk_scan",
        "author": "test",
        "spec": {
            "language": "python",
            "target_hardware": ["any"],
            "entry_point": "kernel.py::run",
            "setup_entry_point": "kernel.py::setup",
            "destination_passing_style": True,
        },
        "sources": [{"path": "kernel.py", "content": kernel}],
    }
    files = {"definition.json": definition, "solution.json": solution}
    files = {name: json.dumps(doc).encode() for name, doc in files.items()}
    files["kernel.py"] = kernel.encode()
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    listing = "".join(f"{name}\0{d}\n" for name, d in sorted(digests.items()))
    bundle_sha256 = hashlib.sha256(listing.encode()).hexdigest()
    manifest = json.dumps({"files": digests, "bundle_sha256": bundle_sha256}).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    (root / digest / "bundle").mkdir(parents=True)
    (root / digest / "manifest.json").write_bytes(manifest)
    for name, data in files.items():
        (root / digest / "bundle" / name).write_bytes(data)
    return digest


class Doubler:
    @kernel_packages.kernel_site
    def forward(self, x, k=None, scale=2.0):
        return x * scale


def test_site_fit_rules(monkeypatch):
    stats = pytest.importorskip("flashinfer.trace_apply").stats
    site = f"{__name__}.Doubler.forward"
    inputs = {"x": {"shape": ["T", "H"]}, "k": {"optional": True}, "scale": {}}
    fixed = {"type": "const", "value": 2}
    pinned = {"inputs": inputs, "axes": {"T": fixed, "pitch": fixed}}  # pitch: unused
    absent = {"inputs": {**inputs, "ghost": {"optional": True}}}  # not a parameter
    routes = [
        (absent, lambda **kwargs: None, "a"),  # never fits: the next package is tried
        (pinned, lambda x, k, scale: x + 1, "b"),
        ({"inputs": inputs, "constraints": []}, lambda x, k, scale: x - 1, "c"),
    ]
    monkeypatch.setitem(kernel_packages._routes, site, routes)
    forward = Doubler().forward

    # A method, a parameter left at its default and an optional input at None fit.
    assert forward(torch.zeros(2, 4)).sum() == 8
    assert forward(torch.zeros(3, 4)).sum() == -12  # T is not 2: the next package
    assert forward(torch.ones(4)).sum() == 8  # no package fits: the stock function
    counts = stats()[site]
    assert counts == {"hit": 2, "fallback_rank_x": 1}

    # A compiler tracing the call: a pinned size is not matched against a symbolic
    # one, the package that fits is compiled in, and no request is counted.
    trace = make_fx(lambda x: forward(x), tracing_mode="symbolic")
    with ir.enable_torch_wrap(True):
        traced = trace(torch.zeros(2, 4))
    assert "sub" in traced.code and "add" not in traced.code
    assert stats()[site] == counts

    # The other rules that send a call back to the stock function.
    x, t = torch.zeros(2), {"shape": ["T"], "dtype": "float32"}
    misfits = {
        "": ({"x": t, "k": {"dtype": "float32"}}, {"x": x, "k": 1.0}),
        "dtype_x": ({"x": t}, {"x": x.half()}),
        "dtype_k": ({"x": t, "k": {"dtype": "float16"}}, {"x": x, "k": x}),  # no shape
        "axis_T": ({"x": t, "y": t}, {"x": x, "y": x[:1]}),
        "axis_4": ({"x": {"shape": [4]}}, {"x": x}),
        "missing_x": ({"x": {}}, {"x": None}),
        "extra_k": ({"x": {}}, {"x": x, "k": 1}),
    }
    for reason, (inputs, arguments) in misfits.items():
        assert kernel_packages._misfit({"inputs": inputs}, arguments) == reason
    scalar = {"inputs": {"k": {}}, "axes": {"k": fixed}}  # k: listed, then not
    for d in (scalar, {**scalar, "inputs": {}}, {"inputs": {}, "constraints": ["k>1"]}):
        assert kernel_packages._misfit(d, {"k": 2}) == "constraints"  # not checked


def test_package_is_compiled_into_a_lowered_norm(monkeypatch, default_vllm_config):
    trace_apply = pytest.importorskip("flashinfer.trace_apply")
    site = "vllm.ir.ops.layernorm.rms_norm"
    inputs = {"x": {"shape": ["T", "H"]}, "weight": {"shape": ["H"]}, "epsilon": {}}
    route = ({"inputs": inputs}, Mock(spec=[], side_effect=lambda x, **_: x + 1))
    config = get_current_vllm_config()
    lowering = VllmIRLoweringPass(config)
    keys = lambda: (lowering.uuid(), compute_env_and_config_hashes(config)[0])
    monkeypatch.setitem(kernel_packages._routes, site, [(*route, "d")])
    other = keys()
    monkeypatch.setitem(kernel_packages._routes, site, [(*route, "e")])
    assert all(a != b for a, b in zip(keys(), other))  # both compile cache keys
    device = current_platform.device_type
    x, weight = torch.randn(8, 16, device=device), torch.ones(16, device=device)

    fn = lambda x: ir.ops.rms_norm(x, weight, 1e-5)
    for wrap in (True, False):  # not wrapped, Dynamo inlines the site: vLLM's norm
        with ir.ops.rms_norm.set_priority(["native"]), ir.enable_torch_wrap(wrap):
            norm = torch.compile(fn, backend=TestBackend(lowering), fullgraph=True)
            assert torch.equal(norm(x), x + 1) == wrap
    assert route[1].call_count == 1  # traced once, when the node is lowered
    assert site not in trace_apply.stats()  # compiled in: no request is counted

    # A setup step is refused before it can keep state made from fake tensors.
    setup = Mock()
    run = trace_apply.SetupBoundCallable(
        lambda s, x, **_: x, setup, None, name="n", setup_inputs=(), state_param="s"
    )
    monkeypatch.setitem(kernel_packages._routes, site, [(route[0], run, "f")])
    with ir.ops.rms_norm.set_priority(["native"]), ir.enable_torch_wrap(True):
        with pytest.raises(Exception, match="has a setup step"):
            torch.compile(fn, backend=TestBackend(lowering), fullgraph=True)(x)
        with ir.enable_torch_wrap(False):  # a fusion pass traces its pattern: no error
            make_fx(ir.ops.rms_norm, tracing_mode="fake")(x, weight, 1e-5)
    setup.assert_not_called()


def test_package_serves_mamba2_chunk_scan(tmp_path, monkeypatch):
    # Skipped here, not at import: a run of this file alone then exits 0.
    packages = pytest.importorskip("flashinfer.trace_apply.packages")
    if not hasattr(packages, "installed_packages"):
        pytest.skip("needs FlashInfer 0.7.7+")
    from flashinfer.trace_apply import stats

    (tmp_path / "config.json").write_text(json.dumps(MAMBA2))
    root = tmp_path / "packages"
    # A package that fails to import, selected first under the same names: its
    # Definition (K == 3) must not be routed to the next package's kernel.
    digests = [package(root, "raise RuntimeError\n", 3), package(root)]
    monkeypatch.setenv("FLASHINFER_KERNEL_PACKAGE_ROOT", str(root))
    monkeypatch.setenv("FLASHINFER_KERNEL_PACKAGES", ",".join(digests))
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    # FlashInfer was imported before the env; load as its import does.
    packages.load_packages(root, digests, strict=False)
    args = dict(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=1024,
        gpu_memory_utilization=0.3,
    )
    count = lambda status: stats().get(SITE, {}).get(status, 0)
    try:
        llm = LLM(**args)
        sampling = SamplingParams(max_tokens=1)
        hits = count("hit")  # start-up warm-up calls are served and counted too
        llm.generate([{"prompt_token_ids": list(range(500, 508))}], sampling)
        assert count("hit") == hits + 1  # one chunk: the package
        fallbacks = count("fallback_axis_K")
        llm.generate([{"prompt_token_ids": list(range(600))}], sampling)
        # Three chunks: the stock function, not the first package's Definition.
        assert (count("hit"), count("fallback_axis_K")) == (hits + 1, fallbacks + 1)
        for rpc in ("reload_weights", "reset_weights"):
            with pytest.raises(ValueError, match=f"{rpc} would rewrite"):
                llm.collective_rpc(rpc)
        del llm
        cleanup_dist_env_and_memory()

        with pytest.raises(ValueError, match="sleep mode would rewrite"):
            LLM(**args, enable_sleep_mode=True)
    finally:
        kernel_packages._routes.clear()
        packages.release_packages()
        cleanup_dist_env_and_memory()
