# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Settings of SoloSpec: the user gives the adapter folder, and the folder's
settings file gives the rest."""

import json
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import vllm.envs as envs
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

# The settings file of an adapter folder: how the adapter was trained.
SETTINGS_FILE = "solospec_config.json"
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

    # Unknown keys are kept, so that the speculator can name them when it
    # ignores them.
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
    moe_routing: Literal["per_token", "shared"] = "per_token"
    """How the draft pass routes MoE layers: each row as the target routes a
    token (`per_token`), or one set of experts for each draft block
    (`shared`, see `routing.py`), which reads fewer expert weights."""
    moe_top_k: int | None = Field(default=None, ge=1)
    """`shared`: the experts of a block's set. Default: as many as the
    target routes a token to."""
    moe_shared_row_weights: (
        tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...] | None
    ) = None
    """`shared`: the weight of each block row in the block's expert score,
    the pending token's row first. Default: the pending token has none, and
    the first draft rows weigh most."""
    moe_shared_reserved: tuple[tuple[int, int], ...] = ()
    """`shared`: (row, count) pairs. The block's set holds the `count` best
    experts of each `row`; an earlier pair has priority."""
    moe_shared_weight_power: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    """`shared`: each row weights the experts of the set by its router
    probability to this power."""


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


def unmet_requirements(
    vllm_config: "VllmConfig", settings: SoloSpecSettings
) -> list[str]:
    """The requirements of SoloSpec that this setup does not meet, by name."""
    # Imported here: every process imports this module, the workers call this.
    import torch

    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    cache_config = vllm_config.cache_config
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    offload_config = vllm_config.offload_config
    attention_config = vllm_config.attention_config
    # The backend of the full-attention layers, which the draft pass runs.
    backend = attention_config.backend_per_kind.get(
        KVCacheSpecKind.FULL_ATTENTION, attention_config.backend
    )
    vocab_size = model_config.get_vocab_size()
    block_len = 1 + vllm_config.num_speculative_tokens
    row_weights = settings.moe_shared_row_weights
    requirements = {
        # The adapter is applied to whole layers on one device.
        "tensor, pipeline, data and decode context parallel size 1": (
            parallel_config.tensor_parallel_size == 1
            and parallel_config.pipeline_parallel_size == 1
            and parallel_config.data_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
        ),
        "no expert load balancing": not parallel_config.enable_eplb,
        # Request adapters change the target that the draft adapter is for.
        "no request LoRA adapters": vllm_config.lora_config is None,
        # With ReplaySSM, FlashInfer writes the committed SSM state, a
        # checkpoint and a ring, to a slot that the draft pass reads. It
        # replays BF16 rings only.
        "ReplaySSM only on the FlashInfer Mamba backend (--mamba-backend "
        "flashinfer) and with a BF16 model": (
            not cache_config.use_replayssm
            or (
                vllm_config.use_flashinfer_replayssm
                and model_config.dtype == torch.bfloat16
            )
        ),
        # Prefix caching places recurrent state by sequence length, which the
        # draft block changes.
        "no prefix caching (--no-enable-prefix-caching)": (
            not cache_config.enable_prefix_caching
        ),
        # The draft block writes temporary KV into the target's cache.
        "no KV transfer": vllm_config.kv_transfer_config is None,
        # Prefetch offloading moves weights in each decoder layer's forward;
        # the draft pass runs Mamba and attention layers without it.
        "no prefetch weight offloading": (
            offload_config.prefetch.offload_group_size == 0
            or offload_config.offload_backend == "uva"
        ),
        "the FlashInfer attention backend": (
            backend is None or backend.name == "FLASHINFER"
        ),
        "no adaptive verification": not speculative_config.enable_adaptive_verification,
        # Local argmax reduction cannot leave out the mask token.
        "no local argmax reduction": not speculative_config.use_local_argmax_reduction,
        f"mask_token_id below the vocabulary size {vocab_size}": (
            settings.mask_token_id < vocab_size
        ),
        "moe_top_k only with moe_routing 'shared'": (
            settings.moe_top_k is None or settings.moe_routing == "shared"
        ),
        f"moe_shared_row_weights with a weight for each of the {block_len} rows "
        "of a draft block, one of them positive": (
            settings.moe_routing != "shared"
            or row_weights is None
            or (len(row_weights) >= block_len and sum(row_weights[:block_len]) > 0)
        ),
        # Shared routing builds the MoE layers with its own router, in place
        # of the simulator's.
        "no MoE routing simulation (VLLM_MOE_ROUTING_SIMULATION_STRATEGY) with "
        "shared routing": (
            settings.moe_routing != "shared"
            or not envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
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
        """Validates `speculator_options`: `adapter_path` only."""
        options = SoloSpecOptions.model_validate(spec.speculator_options or {})
        spec.speculator_options = options.model_dump()

    def hash_factors(self) -> list[Any]:
        """What sets the draft model: the adapter's skipped layers and MoE
        routing, the names and shapes of its LoRA factors, which give the
        adapted layers and their ranks, the scale settings of its PEFT config
        (the adapter path is in the speculator options), and whether CuTe DSL
        is installed: with it, the draft model's graph can call a fused kernel
        in place of a layer's own (the compiler's factors have the GPU). Reads
        the tensor file's header only."""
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
        return [
            self.settings.skip_layers,
            self.settings.moe_routing,
            scale,
            factors,
            has_cutedsl(),
        ]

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
    def replayssm_draft_state_blocks(self) -> int:
        """1: with ReplaySSM, the draft pass reads the committed SSM state from
        one more state block of each request."""
        return 1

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
