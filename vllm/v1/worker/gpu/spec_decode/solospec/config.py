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
    from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadConfig

# The settings file of an adapter folder: how the adapter was trained.
SETTINGS_FILE = "solospec_config.json"
# The settings keys of a tree head's config, besides `litetree_enabled`
# (`TreeHeadConfig.from_draft_config`).
TREE_HEAD_KEYS = frozenset(
    {
        "litetree_num_drafts",
        "litetree_num_candidates",
        "litetree_bigram_entries_per_token",
        "litetree_nucleus_top_p",
        "litetree_sampled_token_weight",
    }
)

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
    litetree_enabled: bool = False
    """Whether a LiteTree tree head arranges the drafts as a draft tree. The
    folder then holds the head's weights (`tree_head/model.safetensors`), and
    the other `litetree_*` keys give its config, as in a LiteTree drafter's
    `dflash_config`."""
    block_size: int | None = Field(default=None, ge=2)
    """Rows of the draft blocks that the adapter was trained on, if known.
    `num_speculative_tokens` must then be below it."""


@cache
def adapter_dir(adapter_path: str) -> str:
    """The local folder of `adapter_path`, which can be a Hugging Face Hub id.
    Resolved once for each process."""
    # vllm.lora imports torch, and every process imports this module.
    from vllm.lora.utils import get_adapter_absolute_path

    return get_adapter_absolute_path(adapter_path)


@cache
def load_settings(folder: str) -> SoloSpecSettings:
    """The settings file of the adapter in `folder`. Read once for each
    process, as the folder is resolved once (`adapter_dir`): the scheduler
    resolves the speculator's config on every step."""
    path = Path(folder) / SETTINGS_FILE
    if not path.is_file():
        raise ValueError(
            f"SoloSpec reads the adapter's settings from {path}, which does not "
            "exist. It needs at least mask_token_id."
        )
    return SoloSpecSettings.model_validate(json.loads(path.read_text()))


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
    def specialize(cls, spec: "SpeculativeConfig") -> type[SpeculatorConfig]:
        """`SoloSpecTreeSpeculatorConfig` when the adapter's settings turn on a
        tree head, else this config."""
        options = spec.speculator_options
        path = options.get("adapter_path") if isinstance(options, dict) else None
        # Invalid options are refused by apply_options.
        if not (isinstance(path, str) and path):
            return cls
        if not load_settings(adapter_dir(path)).litetree_enabled:
            return cls
        return SoloSpecTreeSpeculatorConfig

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
        ranks, and the scale settings of its PEFT config (the adapter path is
        in the speculator options). Reads the tensor file's header only."""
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
        return [self.settings.skip_layers, scale, factors]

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


class SoloSpecTreeSpeculatorConfig(SoloSpecSpeculatorConfig):
    """SoloSpec with a LiteTree tree head in the adapter folder: the drafts
    of a step form a draft tree, which the target verifies in one forward
    pass and accepts by sample-and-match (see
    `vllm/v1/worker/gpu/spec_decode/tree_utils/`)."""

    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.solospec.tree.SoloSpecTreeSpeculator"
    )
    proposes_draft_trees = True

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        """Validates `speculator_options` and refuses a config that the tree
        head does not support."""
        super().apply_options(spec)
        num_drafts = cls(spec).tree_head_config.num_drafts
        requirements = {
            # The tree head is trained for this number of draft tokens.
            f"num_speculative_tokens={num_drafts}, the litetree_num_drafts of "
            "the tree head": spec.num_speculative_tokens == num_drafts,
            "no num_speculative_tokens_per_batch_size": (
                not spec.uses_dynamic_speculative_decoding()
            ),
            # The tree nodes are one-hot drafts, and sample-and-match takes the
            # place of the rejection sampler's acceptance test.
            "draft_sample_method='greedy'": spec.draft_sample_method == "greedy",
            "rejection_sample_method='standard'": (
                spec.rejection_sample_method == "standard"
            ),
        }
        if unmet := [name for name, met in requirements.items() if not met]:
            raise ValueError(
                f"SoloSpec with a tree head requires {'; '.join(unmet)}. The "
                f"adapter's {SETTINGS_FILE} turns the tree head on "
                "(litetree_enabled)."
            )

    @property
    def tree_head_config(self) -> "TreeHeadConfig":
        """The tree head's config, from the `litetree_*` keys of the adapter's
        settings."""
        # Imported here: the head network is Nemotron-H model code.
        from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadConfig

        try:
            return TreeHeadConfig.from_draft_config(self.settings.model_dump())
        except ValueError as error:
            path = Path(self.adapter_dir) / SETTINGS_FILE
            raise ValueError(
                f"SoloSpec reads the tree head's keys from {path}: {error}"
            ) from error
