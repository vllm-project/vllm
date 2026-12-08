# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.machinery
import multiprocessing
import random
import sys
import types
from types import SimpleNamespace

import pytest
import ray
import torch
import torch.distributed as dist

import vllm._aiter_ops as aiter_ops
import vllm.distributed as vllm_distributed
import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce  # noqa
from vllm.distributed.device_communicators import (
    quick_all_reduce as quick_all_reduce_module,
)
from vllm.distributed.device_communicators.quick_all_reduce import (
    KB,
    MB,
    QuickAllReduce,
    QuickReduceRegime,
)
from vllm.distributed.parallel_state import get_tp_group, graph_capture
from vllm.envs import disable_envs_cache
from vllm.platforms import current_platform

from ..utils import (
    cuda_communicator,
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
    set_random_seed,
)


def on_gfx942() -> bool:
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx942 as rocm_on_gfx942

        return rocm_on_gfx942()
    return False


def _quickreduce_tolerance(quant_level: QuickReduceRegime) -> dict:
    # With INT3 inputs of absmax 23, per-rank error peaks at 2.75,
    # doubled by the TP2 sum = 5.5.
    if quant_level == QuickReduceRegime.INT3:
        return {"atol": 5.5, "rtol": 0.1}
    return {"atol": 2.5, "rtol": 0.1}


set_random_seed(42)
_test_size_rng = random.Random(44)
# Size over 8MB is sufficient for custom quick allreduce.
test_sizes = [
    _test_size_rng.randint(8 * 1024 * 1024, 10 * 1024 * 1024) for _ in range(8)
]
for i, v in enumerate(test_sizes):
    test_sizes[i] -= v % 8


def _assert_quickreduce(fa, inp):
    assert fa is not None
    assert not fa.disabled
    assert fa.should_quick_allreduce(inp)


@pytest.fixture
def envs_cache_disabled():
    disable_envs_cache()
    yield
    disable_envs_cache()


def _make_quick_allreduce_for_test(
    min_size_mb: int | None = None,
    quantization_min_size: int | None = None,
) -> QuickAllReduce:
    quick_reduce = QuickAllReduce.__new__(QuickAllReduce)
    quick_reduce._flydsl_int4 = None
    quick_reduce.disabled = False
    quick_reduce.qr_max_size = 16 * MB
    quick_reduce.qr_min_size = min_size_mb * MB if min_size_mb is not None else None
    quick_reduce.qr_quant_level = QuickReduceRegime.INT4
    quick_reduce.qr_quantization_min_size = quantization_min_size
    quick_reduce.use_fp16_kernels = False
    quick_reduce.world_size = 2
    return quick_reduce


class _FakeFlyDSLInt4:
    def __init__(self):
        self.allreduce_calls = 0
        self.closed = False

    def allreduce(self, inp, out):
        self.allreduce_calls += 1

    def close(self):
        self.closed = True


def _bf16(num_elems: int) -> torch.Tensor:
    return torch.empty(num_elems, dtype=torch.bfloat16)


@pytest.mark.parametrize(
    "inp, quantization_min_size, expect_flydsl",
    [
        pytest.param(_bf16(MB), None, True, id="bf16"),
        pytest.param(torch.empty(MB, dtype=torch.float16), None, False, id="fp16"),
        pytest.param(_bf16(2 * MB)[::2], None, False, id="non_contiguous"),
        # Right size, but the data pointer is 8 bytes past a 16-byte boundary.
        pytest.param(_bf16(MB + 16)[4 : MB + 4], None, False, id="misaligned"),
        # Below the quantization min size the FP codec runs, which FlyDSL lacks.
        pytest.param(_bf16(MB), 4 * MB, False, id="fp_codec_below_quant_min"),
    ],
)
def test_flydsl_int4_dispatch_falls_back_to_hip(
    monkeypatch: pytest.MonkeyPatch,
    inp: torch.Tensor,
    quantization_min_size: int | None,
    expect_flydsl: bool,
):
    quick_reduce = _make_quick_allreduce_for_test(
        quantization_min_size=quantization_min_size
    )
    quick_reduce._ptr = 0
    fake = _FakeFlyDSLInt4()
    quick_reduce._flydsl_int4 = fake
    hip_calls = []
    monkeypatch.setattr(ops, "qr_all_reduce", lambda *args: hip_calls.append(args))

    quick_reduce.quick_all_reduce(inp)

    assert fake.allreduce_calls == int(expect_flydsl)
    assert len(hip_calls) == int(not expect_flydsl)


def test_close_closes_flydsl_int4():
    quick_reduce = _make_quick_allreduce_for_test()
    quick_reduce.disabled = True  # skip the HIP teardown
    fake = _FakeFlyDSLInt4()
    quick_reduce._flydsl_int4 = fake

    quick_reduce.close()

    assert fake.closed
    assert quick_reduce._flydsl_int4 is None


class _FakeFlyDSLPcie(_FakeFlyDSLInt4):
    def __init__(self, **options):
        super().__init__()
        self.min_bytes = options.get("min_bytes", 4 * MB)
        self.options = options
        self.preloaded = False
        self.algorithm = options.get("algorithm")
        self.rs_codec = options.get("rs_codec")
        self.ag_codec = options.get("ag_codec")

    def is_beneficial(self, nbytes: int) -> bool:
        return nbytes >= self.min_bytes

    def preload(self):
        self.preloaded = True


def _make_flydsl_pcie_for_test() -> QuickAllReduce:
    quick_reduce = QuickAllReduce.__new__(QuickAllReduce)
    quick_reduce.disabled = False
    quick_reduce.flydsl_only = True
    quick_reduce._flydsl_int4 = _FakeFlyDSLPcie()
    return quick_reduce


@pytest.mark.parametrize(
    "inp, expected",
    [
        pytest.param(_bf16(2 * MB), True, id="bf16_at_min"),
        pytest.param(_bf16(2 * MB - 8), False, id="bf16_below_min"),
        pytest.param(torch.empty(2 * MB, dtype=torch.float16), False, id="fp16"),
        pytest.param(_bf16(4 * MB)[::2], False, id="non_contiguous"),
    ],
)
def test_flydsl_pcie_takes_large_eager_bf16_only(inp: torch.Tensor, expected: bool):
    quick_reduce = _make_flydsl_pcie_for_test()

    assert quick_reduce.should_quick_allreduce(inp) is expected


def test_flydsl_pcie_leaves_graph_capture_to_other_backends(
    monkeypatch: pytest.MonkeyPatch,
):
    quick_reduce = _make_flydsl_pcie_for_test()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    assert not quick_reduce.should_quick_allreduce(_bf16(2 * MB))
    assert not quick_reduce.uses_flydsl_int4(_bf16(2 * MB))


def _make_flydsl_pcie_init_for_test() -> QuickAllReduce:
    quick_reduce = QuickAllReduce.__new__(QuickAllReduce)
    quick_reduce.disabled = True
    quick_reduce.flydsl_only = False
    quick_reduce._flydsl_int4 = None
    quick_reduce.group = None
    quick_reduce.device = torch.device("cpu")
    quick_reduce.rank = 0
    quick_reduce.world_size = 4
    return quick_reduce


@pytest.mark.parametrize("regime, codec", [("INT4", "int4"), ("INT6", "int6")])
def test_init_flydsl_pcie_configures_selected_codec_and_threshold(
    monkeypatch: pytest.MonkeyPatch, envs_cache_disabled, regime: str, codec: str
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", regime)
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", "8")
    monkeypatch.setattr(
        quick_all_reduce_module, "get_current_vllm_config_or_none", lambda: None
    )
    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "is_flydsl_quick_reduce_available",
        classmethod(lambda cls: True),
    )
    built = []

    def create(**kwargs):
        built.append(_FakeFlyDSLPcie(**kwargs))
        return built[-1]

    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "create_flydsl_quick_all_reduce_int4",
        staticmethod(create),
    )
    quick_reduce = _make_flydsl_pcie_init_for_test()

    quick_reduce._init_flydsl_pcie()

    assert built[0].options == {
        "group": None,
        "device": torch.device("cpu"),
        "rank": 0,
        "world_size": 4,
        "algorithm": "ring",
        "rs_codec": codec,
        "ag_codec": codec,
        "min_bytes": 8 * MB,
    }
    assert built[0].preloaded
    assert quick_reduce.flydsl_only
    assert not quick_reduce.disabled


@pytest.mark.parametrize("regime", ["FP", "NONE", "INT8", "INT3"])
def test_init_flydsl_pcie_only_selects_supported_lossy_codecs(
    monkeypatch: pytest.MonkeyPatch, envs_cache_disabled, regime: str
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", regime)
    monkeypatch.setattr(
        quick_all_reduce_module, "get_current_vllm_config_or_none", lambda: None
    )

    def fail_create(**kwargs):
        raise AssertionError("must not construct a FlyDSL communicator")

    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "create_flydsl_quick_all_reduce_int4",
        staticmethod(fail_create),
    )
    quick_reduce = _make_flydsl_pcie_init_for_test()

    quick_reduce._init_flydsl_pcie()

    assert quick_reduce.disabled
    assert not quick_reduce.flydsl_only


def test_init_flydsl_pcie_skips_fp16_model_without_constructing_communicator(
    monkeypatch: pytest.MonkeyPatch, envs_cache_disabled
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "INT6")
    monkeypatch.setattr(
        quick_all_reduce_module,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16)),
    )

    def fail_create(**kwargs):
        raise AssertionError("must not construct a FlyDSL communicator")

    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "create_flydsl_quick_all_reduce_int4",
        staticmethod(fail_create),
    )
    quick_reduce = _make_flydsl_pcie_init_for_test()

    quick_reduce._init_flydsl_pcie()

    assert quick_reduce.disabled
    assert not quick_reduce.flydsl_only
    assert quick_reduce._flydsl_int4 is None


def test_init_flydsl_pcie_stays_disabled_without_aiter(
    monkeypatch: pytest.MonkeyPatch, envs_cache_disabled
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "INT6")
    monkeypatch.setattr(
        quick_all_reduce_module, "get_current_vllm_config_or_none", lambda: None
    )
    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "is_flydsl_quick_reduce_available",
        classmethod(lambda cls: False),
    )
    quick_reduce = _make_flydsl_pcie_init_for_test()

    quick_reduce._init_flydsl_pcie()

    assert quick_reduce.disabled
    assert not quick_reduce.flydsl_only


def _use_pinned_aiter_flydsl_layout(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    flydsl_path = tmp_path / "aiter" / "ops" / "flydsl"
    flydsl_path.mkdir(parents=True)
    for filename in ("quick_allreduce_int4.py", "quick_allreduce_int4_ipc.py"):
        (flydsl_path / filename).touch()
    for package, path in (
        ("aiter", tmp_path / "aiter"),
        ("aiter.ops", tmp_path / "aiter" / "ops"),
        ("aiter.ops.flydsl", flydsl_path),
    ):
        module = types.ModuleType(package)
        module.__path__ = [str(path)]
        module.__spec__ = importlib.machinery.ModuleSpec(
            package, loader=None, is_package=True
        )
        monkeypatch.setitem(sys.modules, package, module)
    monkeypatch.delitem(sys.modules, "aiter.ops.flydsl.quick_allreduce", raising=False)
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(aiter_ops.rocm_aiter_ops, "_AITER_ENABLED", True)
    rocm_module = types.ModuleType("vllm.platforms.rocm")
    rocm_module.get_cdna_version = lambda: 3  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm_module)


def test_init_flydsl_int4_keeps_hip_quickreduce_with_pinned_aiter(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _use_pinned_aiter_flydsl_layout(monkeypatch, tmp_path)
    quick_reduce = _make_quick_allreduce_for_test()
    quick_reduce.group = None
    quick_reduce.device = torch.device("cpu")
    quick_reduce.rank = 0

    assert quick_reduce._init_flydsl_int4(None) is None
    assert quick_reduce._flydsl_int4 is None
    assert not quick_reduce.disabled


def test_init_flydsl_pcie_stays_disabled_with_pinned_aiter(
    monkeypatch: pytest.MonkeyPatch, tmp_path, envs_cache_disabled
):
    _use_pinned_aiter_flydsl_layout(monkeypatch, tmp_path)
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "INT6")
    monkeypatch.setattr(
        quick_all_reduce_module, "get_current_vllm_config_or_none", lambda: None
    )
    quick_reduce = _make_flydsl_pcie_init_for_test()

    quick_reduce._init_flydsl_pcie()

    assert quick_reduce.disabled
    assert not quick_reduce.flydsl_only
    assert quick_reduce._flydsl_int4 is None


def test_should_quick_allreduce_uses_builtin_min_size_when_unset():
    quick_reduce = _make_quick_allreduce_for_test(min_size_mb=None)

    below_builtin_min = torch.empty(MB // 4, dtype=torch.float16)
    at_builtin_min = torch.empty(MB // 2, dtype=torch.float16)

    assert not quick_reduce.should_quick_allreduce(below_builtin_min)
    assert quick_reduce.should_quick_allreduce(at_builtin_min)


def test_should_quick_allreduce_uses_min_size_override():
    quick_reduce = _make_quick_allreduce_for_test(min_size_mb=0)

    below_builtin_min = torch.empty(8, dtype=torch.float16)

    assert quick_reduce.should_quick_allreduce(below_builtin_min)


def test_quick_allreduce_min_size_env_unset(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.delenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", raising=False)

    assert QuickAllReduce._get_qr_min_size(qr_max_size=16 * MB) is None


def test_quick_allreduce_min_size_env_converts_mb_to_bytes(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", "4")

    assert QuickAllReduce._get_qr_min_size(qr_max_size=16 * MB) == 4 * MB


def test_quick_allreduce_min_size_env_rejects_negative(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", "-1")

    with pytest.raises(ValueError, match="must be non-negative"):
        QuickAllReduce._get_qr_min_size(qr_max_size=16 * MB)


def test_quick_allreduce_min_size_env_allows_equal_to_max(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", "16")

    assert QuickAllReduce._get_qr_min_size(qr_max_size=16 * MB) == 16 * MB


def test_quick_allreduce_min_size_env_rejects_larger_than_max(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", "17")

    with pytest.raises(ValueError, match="effective QuickReduce max size"):
        QuickAllReduce._get_qr_min_size(qr_max_size=16 * MB)


def test_quick_allreduce_quantization_min_size_env_unset(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.delenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", raising=False)

    assert QuickAllReduce._get_qr_quantization_min_size() is None


def test_quick_allreduce_quantization_min_size_env_converts_kb_to_bytes(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", "2048")

    assert QuickAllReduce._get_qr_quantization_min_size() == 2048 * KB


def test_quick_allreduce_quantization_min_size_env_rejects_negative(
    monkeypatch: pytest.MonkeyPatch,
    envs_cache_disabled,
):
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", "-1")

    with pytest.raises(ValueError, match="must be non-negative"):
        QuickAllReduce._get_qr_quantization_min_size()


def test_quick_allreduce_quantization_min_size_unset_uses_configured_codec():
    quick_reduce = _make_quick_allreduce_for_test(quantization_min_size=None)
    inp = torch.empty(8, dtype=torch.float16)

    assert quick_reduce._get_qr_quant_level(inp) == QuickReduceRegime.INT4.value


def test_quick_allreduce_quantization_min_size_uses_fp_below_threshold():
    quick_reduce = _make_quick_allreduce_for_test(quantization_min_size=2048)
    inp = torch.empty(1024 // 2, dtype=torch.float16)

    assert quick_reduce._get_qr_quant_level(inp) == QuickReduceRegime.FP.value


def test_quick_allreduce_quantization_min_size_uses_configured_codec_at_threshold():
    quick_reduce = _make_quick_allreduce_for_test(quantization_min_size=2048)
    inp = torch.empty(2048 // 2, dtype=torch.float16)

    assert quick_reduce._get_qr_quant_level(inp) == QuickReduceRegime.INT4.value


def test_quick_allreduce_quantization_min_size_does_not_change_eligibility():
    quick_reduce = _make_quick_allreduce_for_test(quantization_min_size=2 * MB)

    below_builtin_min = torch.empty(MB // 4, dtype=torch.float16)
    at_builtin_min = torch.empty(MB // 2, dtype=torch.float16)

    assert not quick_reduce.should_quick_allreduce(below_builtin_min)
    assert quick_reduce.should_quick_allreduce(at_builtin_min)


def test_quick_allreduce_passes_dynamic_quant_level(
    monkeypatch: pytest.MonkeyPatch,
):
    quick_reduce = _make_quick_allreduce_for_test(quantization_min_size=2 * KB)
    quick_reduce._ptr = object()
    inp = torch.empty(KB // 2, dtype=torch.float16)
    called_quant_level = None

    def fake_qr_all_reduce(
        fa,
        inp,
        out,
        quant_level,
        cast_bf2half,
    ):
        nonlocal called_quant_level
        called_quant_level = quant_level

    monkeypatch.setattr(ops, "qr_all_reduce", fake_qr_all_reduce)

    quick_reduce.quick_all_reduce(inp)

    assert called_quant_level == QuickReduceRegime.FP.value


def test_rocm_aiter_fused_rmsnorm_uses_aiter_qr_rmsnorm_for_prefill(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeAiterAllReduce:
        aiter_ca = SimpleNamespace(world_size=2, fully_connected=True)

        def use_1stage_fused_ar_rms(self, inp):
            return False

        def custom_fused_ar_rms(self, *args, **kwargs):
            raise AssertionError("expected fused QR+RMSNorm dispatch")

    class FakeQuickReduce:
        disabled = False

        def __init__(self):
            self.checked_input = None

        def uses_flydsl_int4(self, inp):
            return False

        def should_quick_allreduce(self, inp):
            self.checked_input = inp
            return True

        def _get_qr_quant_level(self, inp):
            return QuickReduceRegime.INT4.value

    qr_comm = FakeQuickReduce()
    device_comm = SimpleNamespace(cpu_group=object(), qr_comm=qr_comm)
    monkeypatch.setattr(
        vllm_distributed,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=device_comm),
    )
    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "get_aiter_allreduce",
        lambda: FakeAiterAllReduce(),
    )
    monkeypatch.setattr(aiter_ops.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(aiter_ops.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        aiter_ops.dist,
        "all_gather_object",
        lambda handles, handle, group: handles.__setitem__(0, handle),
    )

    calls = []
    fake_aiter = types.SimpleNamespace(
        init_custom_qr=lambda rank, world_size, qr_max_size: 123,
        qr_get_handle=lambda ptr: b"handle",
        qr_open_handles=lambda ptr, handles: None,
    )

    def fake_qr_all_reduce_rmsnorm(
        ptr,
        inp,
        residual,
        residual_out,
        out,
        weight,
        eps,
        hidden_dim,
        quant_level,
        cast_bf2half,
    ):
        calls.append(
            {
                "ptr": ptr,
                "inp": inp,
                "residual": residual,
                "residual_out": residual_out,
                "out": out,
                "weight": weight,
                "eps": eps,
                "hidden_dim": hidden_dim,
                "quant_level": quant_level,
                "cast_bf2half": cast_bf2half,
            }
        )
        out.copy_(inp)
        residual_out.copy_(residual)

    fake_aiter.qr_all_reduce_rmsnorm = fake_qr_all_reduce_rmsnorm
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(envs, "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", None)
    monkeypatch.setattr(envs, "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", True)

    # token_num > 80 forces vLLM's AITER fused AR+RMS wrapper onto its
    # non-1stage prefill path. hidden_dim=4096 bf16 gives an 8 KiB row, so four
    # independent RMSNorm rows fit in one 32 KiB QR tile.
    inp = torch.randn(81, 4096, dtype=torch.bfloat16)
    residual = torch.randn_like(inp)
    weight = torch.randn(4096, dtype=torch.bfloat16)

    out, residual_out = aiter_ops._rocm_aiter_fused_allreduce_rmsnorm_impl(
        inp, residual, weight, 1e-6
    )

    assert qr_comm.checked_input is inp
    assert len(calls) == 1
    assert calls[0]["ptr"] == 123
    assert calls[0]["inp"] is inp
    assert calls[0]["residual"] is residual
    assert calls[0]["out"] is out
    assert calls[0]["residual_out"] is residual_out
    assert calls[0]["weight"] is weight
    assert calls[0]["hidden_dim"] == 4096
    assert calls[0]["quant_level"] == QuickReduceRegime.INT4.value
    assert calls[0]["cast_bf2half"] is True
    torch.testing.assert_close(out, inp)
    torch.testing.assert_close(residual_out, residual)


def test_rocm_aiter_fused_rmsnorm_keeps_1stage_decode_path(
    monkeypatch: pytest.MonkeyPatch,
):
    calls = []

    class FakeAiterCA:
        world_size = 2
        fully_connected = True

        def custom_fused_ar_rms(
            self, inp, residual, weight, epsilon, *, use_1stage, gemma_norm
        ):
            calls.append(
                {
                    "inp": inp,
                    "residual": residual,
                    "weight": weight,
                    "eps": epsilon,
                    "use_1stage": use_1stage,
                    "gemma_norm": gemma_norm,
                }
            )
            return inp + 1, residual + 1

    class FakeAiterAllReduce:
        aiter_ca = FakeAiterCA()

        def use_1stage_fused_ar_rms(self, inp):
            return True

    monkeypatch.setattr(
        aiter_ops.rocm_aiter_ops,
        "get_aiter_allreduce",
        lambda: FakeAiterAllReduce(),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    inp = torch.randn(4, 4096, dtype=torch.bfloat16)
    residual = torch.randn_like(inp)
    weight = torch.randn(4096, dtype=torch.bfloat16)

    out, residual_out = aiter_ops._rocm_aiter_fused_allreduce_rmsnorm_impl(
        inp, residual, weight, 1e-6
    )

    assert len(calls) == 1
    assert calls[0]["inp"] is inp
    assert calls[0]["residual"] is residual
    assert calls[0]["weight"] is weight
    assert calls[0]["use_1stage"] is True
    assert calls[0]["gemma_norm"] is False
    torch.testing.assert_close(out, inp + 1)
    torch.testing.assert_close(residual_out, residual + 1)


@ray.remote(num_gpus=1, max_calls=1)
def graph_quickreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        m.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group().device_group
        fa = cuda_communicator(get_tp_group()).qr_comm
        assert fa is not None

        # A small all_reduce for warmup.
        # this is needed because device communicators might be created lazily
        # (e.g. NCCL). This will ensure that the communicator is initialized
        # before any communication happens, so that this group can be used for
        # graph capture immediately.
        data = torch.zeros(1)
        data = data.to(device=device)
        torch.distributed.all_reduce(data, group=group)
        torch.accelerator.synchronize()
        del data

        # we use the first group to communicate once
        # and the second group to communicate twice
        # and so on
        # this is used to demonstrate that each group can
        # communicate independently
        num_communication = rank // tp_size + 1

        for sz in test_sizes:
            for dtype in [torch.float16, torch.bfloat16]:
                with graph_capture(device=device) as graph_capture_context:
                    device_idx = torch.accelerator.current_device_index()
                    inp1 = torch.randint(1, 23, (sz,), dtype=dtype, device=device_idx)
                    inp2 = torch.randint(-23, 1, (sz,), dtype=dtype, device=device_idx)
                    _assert_quickreduce(fa, inp1)
                    _assert_quickreduce(fa, inp2)

                    torch.accelerator.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                        for _ in range(num_communication):
                            out1 = tensor_model_parallel_all_reduce(inp1)
                            dist.all_reduce(inp1, group=group)
                            out2 = tensor_model_parallel_all_reduce(inp2)
                            dist.all_reduce(inp2, group=group)
                graph.replay()
                tol = _quickreduce_tolerance(fa.qr_quant_level)
                torch.testing.assert_close(out1, inp1, **tol)
                torch.testing.assert_close(out2, inp2, **tol)


@ray.remote(num_gpus=1, max_calls=1)
def eager_quickreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        m.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)

        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)

        # Size over 8MB is sufficient for custom quick allreduce.
        sz = 16 * 1024 * 1024
        fa = cuda_communicator(get_tp_group()).qr_comm
        assert fa is not None
        inp = torch.tensor(
            [1.0 * ((i) % 23) for i in range(sz)], dtype=torch.float16, device=device
        )
        _assert_quickreduce(fa, inp)
        out = fa.quick_all_reduce(inp)
        tol = _quickreduce_tolerance(fa.qr_quant_level)
        torch.testing.assert_close(out, inp * tp_size, **tol)

        inp = torch.tensor(
            [1.0 * ((i) % 23) for i in range(sz)], dtype=torch.bfloat16, device=device
        )
        _assert_quickreduce(fa, inp)
        out = fa.quick_all_reduce(inp)
        torch.testing.assert_close(out, inp * tp_size, **tol)


@ray.remote(num_gpus=1, max_calls=1)
def bf16_cast_quickreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        m.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", "1")
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)

        sz = 16 * 1024 * 1024
        fa = cuda_communicator(get_tp_group()).qr_comm
        assert fa is not None
        inp = torch.tensor(
            [1.0 * (i % 23) for i in range(sz)], dtype=torch.bfloat16, device=device
        )
        _assert_quickreduce(fa, inp)
        assert fa.use_fp16_kernels
        out = fa.quick_all_reduce(inp)
        torch.testing.assert_close(out, inp * tp_size, atol=2.5, rtol=0.1)


@ray.remote(num_gpus=1, max_calls=1)
def flydsl_codec_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        m.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        aiter_ops.rocm_aiter_ops.refresh_env_variables()
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        tp_group = get_tp_group()
        flydsl = aiter_ops.rocm_aiter_ops.create_flydsl_quick_all_reduce_int4(
            group=tp_group.cpu_group,
            device=device,
            rank=rank,
            world_size=tp_size,
            algorithm="ring",
            rs_codec="int6",
            ag_codec="int6",
            min_bytes=4 * MB,
        )
        try:
            flydsl.preload()
            generator = torch.Generator(device=device).manual_seed(1234 + rank)
            inp = (
                16
                * torch.rand(
                    2 * MB, dtype=torch.bfloat16, device=device, generator=generator
                )
                - 8
            )
            reference = inp.clone()
            dist.all_reduce(reference, group=tp_group.device_group)
            out = torch.empty_like(inp)
            flydsl.allreduce(inp, out)
            error = out.float() - reference.float()
            sqnr = 20 * torch.log10(reference.float().norm() / error.norm())
            print(f"rank {rank} INT6/INT6 SQNR: {sqnr.item():.2f} dB", flush=True)
            assert sqnr.item() > 24
        finally:
            flydsl.close()


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="only test quick allreduce for rocm"
)
def test_flydsl_codec_allreduce_tp4(
    monkeypatch: pytest.MonkeyPatch, envs_cache_disabled
):
    if torch.accelerator.device_count() < 4:
        pytest.skip("Not enough GPUs to run the test.")
    try:
        with monkeypatch.context() as m:
            m.setenv("VLLM_ROCM_USE_AITER", "1")
            aiter_ops.rocm_aiter_ops.refresh_env_variables()
            if not aiter_ops.rocm_aiter_ops.is_flydsl_quick_reduce_available():
                pytest.skip("Installed AITER does not provide FlyDSL QuickReduce")
            multi_process_parallel(m, 4, 1, flydsl_codec_allreduce)
    finally:
        aiter_ops.rocm_aiter_ops.refresh_env_variables()


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="only test quick allreduce for rocm"
)
@pytest.mark.parametrize("quant_mode", ["FP", "INT8", "INT6", "INT4", "INT3"])
@pytest.mark.parametrize("tp_size", [2])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("test_target", [graph_quickreduce, eager_quickreduce])
def test_custom_quick_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pipeline_parallel_size,
    test_target,
    quant_mode,
):
    world_size = tp_size * pipeline_parallel_size
    if world_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")
    if test_target is graph_quickreduce and on_gfx942():
        pytest.xfail(
            "CUDA graph capture with quick reduce hits "
            "hipErrorStreamCaptureInvalidated on gfx942"
        )

    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", quant_mode)

    multi_process_parallel(monkeypatch, tp_size, pipeline_parallel_size, test_target)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="only test quick allreduce for rocm"
)
def test_custom_quick_allreduce_bf16_cast(monkeypatch: pytest.MonkeyPatch):
    if torch.accelerator.device_count() < 2:
        pytest.skip("Not enough GPUs to run the test.")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "FP")
    multi_process_parallel(monkeypatch, 2, 1, bf16_cast_quickreduce)


def qr_variable_input(rank, world_size):
    """When the tensor parallelism is set to 4 or 8, frequent changes
    in the input shape can cause QuickReduce to hang (this issue
    has been observed with the gpt_oss model).
    """
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    qr_max_size = None  # MB
    _ptr = ops.init_custom_qr(rank, world_size, qr_max_size)
    ranks = []
    for i in range(world_size):
        ranks.append(i)
    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        dist.init_process_group(
            backend="cpu:gloo,cuda:nccl",
            init_method="tcp://127.0.0.1:29500",
            rank=rank,
            world_size=world_size,
            device_id=device,
        )
    else:
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:29500",
            rank=rank,
            world_size=world_size,
        )
    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        cpu_group = torch.distributed.split_group(
            split_ranks=[ranks], backend="cpu:gloo,cuda:nccl"
        )
    else:
        cpu_group = torch.distributed.new_group(ranks, backend="nccl")

    handle = ops.qr_get_handle(_ptr)
    world_size = dist.get_world_size(group=cpu_group)
    handles = [None] * world_size
    dist.all_gather_object(handles, handle, group=cpu_group)
    ops.qr_open_handles(_ptr, handles)

    num = 1
    s1 = 1024
    while num < 50000:  # 50000 is sufficient to identify issues.
        dtype = torch.float16
        device_idx = torch.accelerator.current_device_index()
        if num % 2 == 0:
            s2 = 1024
            inp1 = torch.zeros((s1, s2), dtype=dtype, device=device_idx)
        else:
            s2 = 2048
            inp1 = torch.ones((s1, s2), dtype=dtype, device=device_idx)
        result = torch.empty_like(inp1)
        # FP = 0 INT8 = 1 INT6 = 2 INT4 = 3 INT3 = 4
        ops.qr_all_reduce(_ptr, inp1, result, 3, cast_bf2half=True)
        try:
            if inp1[0, 0] == 0:
                assert torch.all(result == 0)
            else:
                assert torch.all(result == world_size)
        except AssertionError:
            print("Assertion failed! Allreduce results are incorrect.")
            raise
        num += 1


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="only test quick allreduce for rocm"
)
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("pipeline_parallel_size", [1])
def test_custom_quick_allreduce_variable_input(tp_size, pipeline_parallel_size):
    world_size = tp_size * pipeline_parallel_size
    if world_size > torch.accelerator.device_count():
        pytest.skip("Not enough GPUs to run the test.")

    multiprocessing.set_start_method("spawn", force=True)
    # 60s is enough
    timeout = 60
    processes = []
    for rank in range(tp_size):
        p = multiprocessing.Process(target=qr_variable_input, args=(rank, tp_size))
        p.start()
        processes.append((rank, p))
    for _, p in processes:
        p.join(timeout=timeout)
        if p.is_alive():
            for _, proc in processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            raise RuntimeError(f"QuickReduce hang detected after {timeout} seconds!")


if __name__ == "__main__":
    test_custom_quick_allreduce_variable_input(tp_size=4, pipeline_parallel_size=1)
