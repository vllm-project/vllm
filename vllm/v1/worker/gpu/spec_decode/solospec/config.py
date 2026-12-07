# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Settings of SoloSpec: the user gives the adapter folder, and the folder's
settings file gives the rest."""

import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

# The settings file of an adapter folder: how the adapter was trained.
SETTINGS_FILE = "solospec_config.json"
# The files of a correlator folder (see `correlator.py`).
CORRELATOR_CONFIG_FILE = "config.json"
CORRELATOR_WEIGHTS_FILE = "model.safetensors"

# The keys of the adapter's PEFT config that set the scale of a LoRA product.
# The shapes of the factors give the ranks.
_SCALE_KEYS = ("lora_alpha", "alpha_pattern", "use_rslora")


class SoloSpecOptions(BaseModel):
    """The `speculator_options` of SoloSpec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_path: str = Field(min_length=1)
    """PEFT adapter folder (local path or Hugging Face Hub id) that turns the
    target model into the drafter. Its settings file sets everything else."""


class SoloSpecSettings(BaseModel):
    """The settings of an adapter, from the settings file of its folder. They
    describe how the adapter was trained, so they belong with it."""

    # Unknown keys, such as those of draft paths that SoloSpec does not have
    # (for example shared MoE routing) or typos, are kept, so that the
    # speculator can name them when it ignores them.
    model_config = ConfigDict(extra="allow", frozen=True)

    mask_token_id: int = Field(ge=0)
    """Token that fills the draft rows without a carried distribution."""
    carry_top_k: int = Field(default=8, ge=0)
    """Width of the verifier distributions carried into the next draft block.
    0 drafts from mask tokens only."""
    carry_last_verify_row: bool = True
    """Whether the carry also seeds the draft row that the last verify row
    predicts. Some training recipes leave that row a mask token; their
    adapters set False."""
    skip_layers: tuple[str, ...] = ()
    """Decoder blocks that the draft pass leaves out, by module name in the
    language model (`model.layers.<index>`), for an adapter trained without
    them."""
    block_size: int | None = Field(default=None, ge=2)
    """Rows of the draft blocks that the adapter was trained on, if known.
    `num_speculative_tokens` must then be below it."""
    correlator: str | None = Field(default=None, min_length=1)
    """Subfolder of the adapter folder with a LiLiCorr correlator, which picks
    the draft tokens of a block together (see `correlator.py`). None draws
    each draft token from its own row."""


@cache
def adapter_dir(adapter_path: str) -> str:
    """The local folder of `adapter_path`, which can be a Hugging Face Hub id.
    Resolved once for each process."""
    # vllm.lora imports torch, and every process imports this module.
    from vllm.lora.utils import get_adapter_absolute_path

    return get_adapter_absolute_path(adapter_path)


def load_settings(folder: str) -> SoloSpecSettings:
    """The settings file of the adapter in `folder`."""
    path = Path(folder) / SETTINGS_FILE
    if not path.is_file():
        raise ValueError(
            f"SoloSpec reads the adapter's settings from {path}, which does not "
            "exist. It needs at least mask_token_id."
        )
    return SoloSpecSettings.model_validate(json.loads(path.read_text()))


def resolve_correlator_dir(adapter_dir: str, name: str) -> Path:
    """The correlator folder `name` of the adapter in `adapter_dir`. The
    correlator ships with the adapter, so the folder must be inside the
    adapter folder, also after links are resolved."""
    root = Path(adapter_dir).resolve()
    folder = (root / name).resolve()
    if root not in folder.parents:
        raise ValueError(
            f"The correlator folder {name!r} of the adapter in {root} is not a "
            "folder inside it."
        )
    return folder


def load_correlator_config(folder: Path) -> dict[str, Any]:
    """The config file of the correlator in `folder`."""
    return json.loads((folder / CORRELATOR_CONFIG_FILE).read_text())


def unmet_correlator_requirements(
    folder: Path, hidden_size: int, num_steps: int
) -> list[str]:
    """The requirements of the correlator in `folder` that it does not meet,
    by name, for a target with `hidden_size` and `num_steps` drafts."""
    files = (CORRELATOR_CONFIG_FILE, CORRELATOR_WEIGHTS_FILE)
    if missing := [name for name in files if not (folder / name).is_file()]:
        return [f"the correlator files {missing} in {folder}"]
    config = load_correlator_config(folder)
    requirements = {
        "an unquantized correlator": not config.get("quantization_config"),
        # A head for other hidden states would fail only in its first product.
        f"a correlator for hidden states of {hidden_size} values, not "
        f"{config.get('hidden_size')}": config.get("hidden_size") == hidden_size,
        # The head would refuse the drafts only in the first draft pass, after
        # the target has loaded.
        "num_speculative_tokens below the correlator's block_size "
        f"{config['block_size']}": num_steps < config["block_size"],
    }
    return [name for name, met in requirements.items() if not met]


def unmet_requirements(
    vllm_config: "VllmConfig", settings: SoloSpecSettings
) -> list[str]:
    """The requirements of SoloSpec that this setup does not meet, by name."""
    # Imported here, as in adapter_dir: every process imports this module.
    from vllm import envs
    from vllm.platforms import current_platform
    from vllm.utils.platform_utils import is_uva_available
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    cache_config = vllm_config.cache_config
    offload_config = vllm_config.offload_config
    vocab_size = vllm_config.model_config.get_vocab_size()
    attention_config = vllm_config.attention_config
    # The backend of the full-attention layers, which the draft pass runs.
    backend = attention_config.backend_per_kind.get(
        KVCacheSpecKind.FULL_ATTENTION, attention_config.backend
    )
    requirements = {
        # The adapter is applied to whole layers on one device.
        "one GPU (all parallel sizes 1)": (
            vllm_config.parallel_config.world_size_across_dp == 1
        ),
        # Request adapters change the target that the draft adapter is for.
        "no request LoRA adapters": vllm_config.lora_config is None,
        # The draft pass reads the committed Mamba state from its slot.
        "no ReplaySSM": not cache_config.use_replayssm,
        # Prefix caching places recurrent state by sequence length, which the
        # draft block changes.
        "no prefix caching (--no-enable-prefix-caching)": (
            not cache_config.enable_prefix_caching
        ),
        "the FlashInfer attention backend": (
            backend is None or backend.name == "FLASHINFER"
        ),
        # FlashInfer runs a non-causal block on an NVFP4 KV cache with XQA only.
        "no NVFP4 KV cache, except on compute capability 12.x": (
            not cache_config.cache_dtype.startswith("nvfp4")
            or current_platform.is_device_capability_family(120)
        ),
        # The draft pass runs the attention layers again, which would save
        # their KV a second time.
        "no KV transfer": vllm_config.kv_transfer_config is None,
        # Prefetch offloading gives the target weights GPU buffers, but not the
        # adapter factors, which stay on the CPU.
        "no prefetch weight offloading": (
            offload_config.prefetch.offload_group_size == 0
            or offload_config.offload_backend == "uva"
        ),
        # Without UVA, CPU offloading moves a layer's weights to the GPU in the
        # layer's forward, which the draft pass does not call.
        "CPU weight offloading through UVA only": (
            offload_config.uva.cpu_offload_gb == 0
            or (is_uva_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA)
        ),
        # The draft logits are read at the mask token.
        f"mask_token_id below the vocabulary size {vocab_size}": (
            settings.mask_token_id < vocab_size
        ),
        f"num_speculative_tokens below the adapter's block_size "
        f"{settings.block_size}": (
            settings.block_size is None
            or vllm_config.num_speculative_tokens < settings.block_size
        ),
    }
    return [name for name, met in requirements.items() if not met]


class SoloSpecSpeculatorConfig(SpeculatorConfig):
    """The target model drafts for itself through a LoRA adapter.

    There is no draft checkpoint: the draft pass runs the target's own layers
    over its KV cache, with the adapter applied and without committing state.
    """

    base_method = "solospec"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.solospec.speculator.SoloSpecSpeculator"
    )
    supported_options = frozenset({"speculator_options"})
    parallel_drafting = True

    @classmethod
    def configure(cls, spec: "SpeculativeConfig") -> None:
        """Refuses a draft model and requires `num_speculative_tokens`."""
        if spec.model not in (None, cls.base_method):
            raise ValueError(
                "SoloSpec drafts with the target model; do not set a draft model."
            )
        if spec.num_speculative_tokens is None:
            raise ValueError("SoloSpec requires num_speculative_tokens.")
        super().configure(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        """Validates `speculator_options` (`adapter_path` only) and refuses
        adaptive verification."""
        if spec.enable_adaptive_verification:
            raise ValueError("SoloSpec does not support adaptive verification.")
        options = SoloSpecOptions.model_validate(spec.speculator_options or {})
        spec.speculator_options = options.model_dump()

    def hash_factors(self) -> list[Any]:
        """What sets the draft model: the adapter's skipped layers, the names
        and shapes of its LoRA factors, which give the adapted layers and their
        ranks, the scale settings of its PEFT config (the adapter path is in
        the speculator options), and the correlator's config and draft length.
        Reads the tensor file's header only."""
        # Imported here, as in adapter_dir: every process imports this module.
        import safetensors

        folder = Path(self.adapter_dir)
        peft = json.loads((folder / "adapter_config.json").read_text())
        scale = {key: peft.get(key) for key in _SCALE_KEYS}
        with safetensors.safe_open(
            folder / "adapter_model.safetensors", framework="pt"
        ) as f:
            names = sorted(f.keys())
            factors = [(name, f.get_slice(name).get_shape()) for name in names]
        hashed: list[Any] = [self.settings.skip_layers, scale, factors]
        if (correlator := self.correlator_dir) is not None:
            hashed += [load_correlator_config(correlator), self.num_speculative_tokens]
        return hashed

    @property
    def options(self) -> SoloSpecOptions:
        """The user's options."""
        return SoloSpecOptions.model_validate(self.spec_config.speculator_options)

    @property
    def adapter_dir(self) -> str:
        """The local folder of the adapter."""
        return adapter_dir(self.options.adapter_path)

    @property
    def settings(self) -> SoloSpecSettings:
        """The settings file of the adapter folder."""
        return load_settings(self.adapter_dir)

    @property
    def correlator_dir(self) -> Path | None:
        """The folder of the adapter's correlator, if it has one."""
        name = self.settings.correlator
        return None if name is None else resolve_correlator_dir(self.adapter_dir, name)

    @property
    def num_lookahead_tokens(self) -> int:
        """The rows of a draft block, the pending token and one per draft: the
        draft pass writes their KV to these lookahead slots."""
        return self.num_speculative_tokens + 1

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        """1: mid-prefill, the block starts at the next prompt token."""
        return 1

    def max_num_draft_seqs(self, max_num_batched_tokens: int) -> int:
        """The draft blocks that fit in the batch's token budget."""
        return max_num_batched_tokens // self.num_lookahead_tokens
