# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 and SM90 kernels are opt-in: `is_ampere` and `is_hopper` hold
only on their GPU and once `specialized_decode_config` has accepted the
deployment, which is the one the kernels were validated on (TP8 with DSpark);
any other is refused with what it misses, and an A100 without the option is
told how to opt in."""

from types import SimpleNamespace

import pytest

from vllm.config import AttentionConfig, CUDAGraphMode
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.models.deepseek_v41.nvidia import specialized_decode
from vllm.models.deepseek_v41.nvidia.specialized_decode import ampere, hopper
from vllm.v1.attention.backends.registry import AttentionBackendEnum

TP = "tensor parallel size 8"
DSPARK = "DSpark speculative decoding"
DEFAULTS = "the default attention backend"
GRAPHS = "FULL CUDA graphs"
ADAPTERS = "no LoRA, KV transfer or batch invariance"
TOKENS = "at most 65535 batched tokens"
ALL_REDUCE = "vLLM's custom all-reduce"


def _config(
    *,
    decode_backend: str | None = "latency_specialized",
    tp: int = 8,
    nnodes: int = 1,
    pp: int = 1,
    dp: int = 1,
    ep: bool = False,
    dcp: int = 1,
    pcp: int = 1,
    ubatching: bool = False,
    spec: str | None = "dspark",
    adaptive: bool = False,
    backend: AttentionBackendEnum | None = None,
    indexer_kv_dtype: str = "auto",
    indexer_logits_dtype: str = "auto",
    mode: CUDAGraphMode | None = CUDAGraphMode.FULL_AND_PIECEWISE,
    lora: object | None = None,
    kv_transfer: object | None = None,
    batched_tokens: int = 4096,
) -> SimpleNamespace:
    """The deployment the SM80 and SM90 kernels serve, with one change."""
    return SimpleNamespace(
        additional_config=(
            {} if decode_backend is None else {"decode_backend": decode_backend}
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            nnodes=nnodes,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=ep,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            use_ubatching=ubatching,
        ),
        speculative_config=(
            None
            if spec is None
            else SimpleNamespace(method=spec, enable_adaptive_verification=adaptive)
        ),
        attention_config=AttentionConfig(
            backend=backend,
            indexer_kv_dtype=indexer_kv_dtype,
            indexer_logits_dtype=indexer_logits_dtype,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        kernel_config=SimpleNamespace(
            enable_flashinfer_autotune=None, enable_jit_warmup=True
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=batched_tokens),
        lora_config=lora,
        kv_transfer_config=kv_transfer,
    )


@pytest.fixture
def gpu(monkeypatch):
    """Set the GPU: its compute capability, and whether it is a CUDA one."""

    def set_gpu(capability: int, cuda: bool = True) -> None:
        platform = SimpleNamespace(
            is_cuda=lambda: cuda,
            get_device_capability=lambda: SimpleNamespace(to_int=lambda: capability),
        )
        monkeypatch.setattr(ampere, "current_platform", platform)
        monkeypatch.setattr(hopper, "current_platform", platform)

    return set_gpu


@pytest.fixture(autouse=True)
def platform_decode_off(monkeypatch):
    """Leave the process's switch off after each test, and run the deployment
    check without a TP group: every rank's collectives are ready."""
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(
        specialized_decode, "supports_ampere_all_reduce", lambda config: True
    )
    monkeypatch.setattr(specialized_decode, "nvlink_multicast", lambda: True)
    monkeypatch.setattr(
        specialized_decode, "get_tp_group", lambda: SimpleNamespace(cpu_group=None)
    )
    monkeypatch.setattr(
        specialized_decode.dist, "all_reduce", lambda tensor, op, group: None
    )
    yield
    specialized_decode.set_platform_decode(False)


@pytest.mark.parametrize(
    ("capability", "cuda", "enabled", "path"),
    [
        (80, True, True, "sm80"),
        (90, True, True, "sm90"),
        # Without the option an A100 or H100 runs none of the kernels.
        (80, True, False, None),
        (90, True, False, None),
        # The option is another model path on other GPUs (GB300's executor).
        (103, True, True, None),
        (89, True, True, None),
        # A ROCm GPU can also report capability 9.x.
        (90, False, True, None),
    ],
)
def test_predicates_need_the_gpu_and_the_option(gpu, capability, cuda, enabled, path):
    gpu(capability, cuda)
    specialized_decode.set_platform_decode(enabled)
    assert ampere.is_ampere() == (path == "sm80")
    assert hopper.is_hopper() == (path == "sm90")
    # The kernels' own hardware choices do not depend on the option.
    assert ampere.on_sm80() == (cuda and capability == 80)
    assert hopper.on_sm90() == (cuda and capability == 90)


@pytest.mark.parametrize("capability", [80, 90])
def test_validated_deployment_is_supported(gpu, capability):
    gpu(capability)
    assert specialized_decode.unsupported(_config()) == []


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        ({"tp": 1}, TP),
        ({"tp": 4}, TP),
        ({"nnodes": 2}, TP),
        ({"pp": 2}, TP),
        ({"dp": 2}, TP),
        ({"ep": True}, TP),
        ({"dcp": 2}, TP),
        ({"pcp": 2}, TP),
        ({"ubatching": True}, TP),
        ({"spec": None}, DSPARK),
        ({"spec": "mtp"}, DSPARK),
        ({"adaptive": True}, DSPARK),
        ({"backend": AttentionBackendEnum.FLASHMLA_SPARSE_DSV41}, DEFAULTS),
        ({"indexer_kv_dtype": "mxfp4"}, DEFAULTS),
        ({"indexer_kv_dtype": "fp8"}, DEFAULTS),
        ({"indexer_logits_dtype": "bfloat16"}, DEFAULTS),
        ({"mode": CUDAGraphMode.PIECEWISE}, GRAPHS),
        ({"mode": CUDAGraphMode.NONE}, GRAPHS),
        ({"mode": CUDAGraphMode.FULL}, GRAPHS),
        ({"mode": None}, GRAPHS),
        ({"lora": object()}, ADAPTERS),
        ({"kv_transfer": object()}, ADAPTERS),
    ],
)
@pytest.mark.parametrize("capability", [80, 90])
def test_other_deployments_are_named(gpu, capability, change, missing):
    gpu(capability)
    (need,) = specialized_decode.unsupported(_config(**change))
    assert need.startswith(missing)


@pytest.mark.parametrize("capability", [80, 90])
def test_the_models_own_config_is_supported(gpu, monkeypatch, capability):
    """The model's config resolves the indexer defaults before the model is
    built: the check reads the resolved values, not "auto"."""
    gpu(capability)
    # The logits default follows the GPU: as on SM80 and SM90, whatever this
    # host's is.
    monkeypatch.setattr("vllm.utils.deep_gemm.mqa_logits_use_mx_scales", lambda: False)
    config = _config()
    MODELS_CONFIG_MAP["DeepseekV41ForCausalLM"].verify_and_update_config(config)
    assert config.attention_config.indexer_logits_dtype == "float32"
    assert specialized_decode.unsupported(config) == []
    # The default, spelled out.
    assert specialized_decode.unsupported(_config(indexer_logits_dtype="float32")) == []


@pytest.mark.parametrize("capability", [80, 90])
def test_a_rank_without_the_collectives_is_refused(gpu, monkeypatch, capability):
    """The custom all-reduce's setup is rank-local: fully connected GPUs on
    SM80, NVLink multicast on SM90."""
    gpu(capability)
    monkeypatch.setattr(
        specialized_decode, "supports_ampere_all_reduce", lambda config: False
    )
    monkeypatch.setattr(specialized_decode, "nvlink_multicast", lambda: False)
    (need,) = specialized_decode.unsupported(_config())
    assert need.startswith(ALL_REDUCE)
    assert ("fully connected" in need) == (capability == 80)
    # Asked of the TP group the kernels take only.
    (need,) = specialized_decode.unsupported(_config(tp=1))
    assert need.startswith(TP)
    with pytest.raises(ValueError, match="needs vLLM's custom all-reduce"):
        specialized_decode.specialized_decode_config(_config())
    assert not specialized_decode.platform_decode_enabled()


@pytest.mark.parametrize("capability", [80, 90])
def test_batch_invariance_is_refused(gpu, monkeypatch, capability):
    gpu(capability)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert specialized_decode.unsupported(_config()) == [ADAPTERS]


def test_sm80_bounds_the_batched_tokens(gpu):
    """The SM80 sparse MLA launches a grid row per token, prefill included;
    SM90 prefills with FlashMLA."""
    gpu(80)
    assert specialized_decode.unsupported(_config(batched_tokens=65535)) == []
    assert specialized_decode.unsupported(_config(batched_tokens=65536)) == [TOKENS]
    gpu(90)
    assert specialized_decode.unsupported(_config(batched_tokens=65536)) == []


@pytest.mark.parametrize("capability", [80, 90])
def test_option_turns_the_kernels_on(gpu, capability):
    """No executor on SM80 and SM90: the option turns their layers on."""
    gpu(capability)
    assert specialized_decode.specialized_decode_config(_config()) is None
    assert specialized_decode.platform_decode_enabled()
    assert ampere.is_ampere() == (capability == 80)
    assert hopper.is_hopper() == (capability == 90)


@pytest.mark.parametrize("decode_backend", [None, "auto"])
def test_sm90_runs_the_stock_path_by_default(gpu, decode_backend):
    """Whatever the deployment: the stock path serves them all."""
    gpu(90)
    config = _config(decode_backend=decode_backend, tp=1, pp=4, spec=None)
    assert specialized_decode.specialized_decode_config(config) is None
    assert not specialized_decode.platform_decode_enabled()
    assert not hopper.is_hopper()


def test_sm80_without_the_option_names_it(gpu):
    """A100 has no stock path to fall back to."""
    gpu(80)
    with pytest.raises(ValueError, match="--monokernel"):
        specialized_decode.specialized_decode_config(_config(decode_backend=None))
    assert not ampere.is_ampere()


@pytest.mark.parametrize("capability", [80, 90])
def test_unsupported_deployment_is_refused_at_startup(gpu, capability):
    gpu(capability)
    with pytest.raises(ValueError, match="needs tensor parallel size 8"):
        specialized_decode.specialized_decode_config(_config(tp=2, pp=4))
    assert not specialized_decode.platform_decode_enabled()


@pytest.mark.parametrize(
    ("capability", "tp_size", "kernels"),
    [(80, 8, True), (90, 8, True), (103, 4, False), (100, 4, False)],
)
def test_deployments_of_a_gpu(gpu, capability, tp_size, kernels):
    """The kernels' deployment on SM80 and SM90, the executor's elsewhere."""
    gpu(capability)
    (deployment,) = specialized_decode.deployments()
    assert (deployment.tp_size, deployment.kernels) == (tp_size, kernels)


@pytest.fixture
def sm90_with_an_executor(gpu, monkeypatch):
    """An SM90 GPU whose option serves two deployments: its kernels at TP8
    and a decode executor at TP4."""
    gpu(90)
    kernels = specialized_decode.deployments()
    executor = specialized_decode.Deployment(
        tp_size=4,
        kernels=False,
        requirements=lambda config: {
            "DSpark speculative decoding": config.speculative_config is not None
        },
    )
    monkeypatch.setattr(specialized_decode, "deployments", lambda: (*kernels, executor))


def test_tensor_parallel_size_picks_the_deployment(sm90_with_an_executor):
    """One option, two deployments on a GPU: TP8 turns the kernels on, TP4
    gets the executor over the stock layers."""
    assert specialized_decode.specialized_decode_config(_config(tp=8)) is None
    assert hopper.is_hopper()

    config = specialized_decode.specialized_decode_config(_config(tp=4))
    assert isinstance(config, specialized_decode.DecodeConfig)
    assert not specialized_decode.platform_decode_enabled()
    assert not hopper.is_hopper()


def test_each_deployment_has_its_own_requirements(sm90_with_an_executor):
    # The stand-in executor takes LoRA; the kernels do not.
    assert specialized_decode.unsupported(_config(tp=4, lora=object())) == []
    assert specialized_decode.unsupported(_config(tp=8, lora=object())) == [ADAPTERS]
    assert specialized_decode.unsupported(_config(tp=4, spec=None)) == [DSPARK]


def test_a_size_without_a_deployment_names_the_sizes(sm90_with_an_executor):
    assert specialized_decode.unsupported(_config(tp=2)) == [
        "tensor parallel size 4 or 8"
    ]
    with pytest.raises(ValueError, match="needs tensor parallel size 4 or 8"):
        specialized_decode.specialized_decode_config(_config(tp=2))
    assert not specialized_decode.platform_decode_enabled()


def test_a_later_model_resets_the_switch(gpu):
    gpu(90)
    specialized_decode.specialized_decode_config(_config())
    assert hopper.is_hopper()
    specialized_decode.specialized_decode_config(_config(decode_backend="auto"))
    assert not hopper.is_hopper()
