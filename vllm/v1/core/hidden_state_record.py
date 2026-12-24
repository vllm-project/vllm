# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where the P/D hidden-state handoff keeps its record.

The prefiller (P) hands the decoder (D) a per-request "record" of hidden states
from the last prompt positions (see `RecordLayout` and
`vllm.v1.worker.gpu.hidden_state_handoff`). It travels in the request's own KV
blocks: in the token slots just past the prompt, `N .. N + tail - 1` for an
`N`-token prompt, of the target model's layers of one attention cache group
(the "carrier"): a full-attention group if there is one, else a sliding-window
group (whose newest blocks, covering the slots past the prompt, are kept and
transferred).

Those slots are free on both sides while the record lives there: P writes it
right after the forward pass that completes the prompt (the request then
finishes), and D reads it in the step that samples token `N`, before its first
decode step writes slot `N`. Draft layers do not carry it, since drafters write
past the prompt. The scheduler reserves the `tail` slots past the prompt on
both sides and P hands over the blocks covering them, so any connector that
transfers whole blocks carries the record with the KV.

A P/D request carries a record when its slots fit under `max_model_len`
(`HiddenStateHandoffScheduler.add_request`); P and D decide that alike from the
prompt length and the configuration they agree on
(`get_hidden_state_handoff_compat`).
A prompt too close to `max_model_len` takes the path without the handoff: P
stops where the connector's backoff says and D recomputes the rest.

Each slot holds the record bytes in every KV head (one copy per head), so a
decoder at a different TP size, which receives a different head slice of each
block, still finds a whole record in each of its heads.

The slots past the prompt are unused KV as far as attention is concerned, but
kernels may still load them (masked), and blocks are reused with their contents.
So each record byte is stored as two bytes holding a nibble each (0x0 - 0xF),
which read as small finite values in any KV cache format (including FP8 and
scale bytes), never as NaN or Inf.
"""

from collections.abc import Container, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.config.utils import hash_factors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

# Auxiliary hidden-state layers the target captures for an EAGLE3-style
# drafter when the drafter config names none (models' default).
_DEFAULT_NUM_AUX_LAYERS = 3

# Stored bytes per record byte (one nibble each; see the module docstring).
RECORD_ENCODING_EXPANSION = 2


@dataclass(frozen=True)
class RecordLayout:
    """A record is `[num_slots, hidden_size]`:

    * slot 0: the model output at the last prompt position (sampling).
    * With a hidden-state drafter (EAGLE, EAGLE3, MTP, DFlash, DSpark), the
      drafter's inputs for the last `window` prompt positions: the target
      hidden states handed to the drafter, then each auxiliary layer's.
      `window` is the drafter's prefill lookahead: 1, or k for k-module MTP.
      Token-only drafters (ngram, draft model) need no drafter inputs.
    """

    hidden_size: int
    # Prompt positions of drafter inputs stored (0: no hidden-state drafter).
    window: int = 0
    # EAGLE3 auxiliary hidden states per position.
    num_aux: int = 0

    @property
    def num_slots(self) -> int:
        return 1 + self.window * (1 + self.num_aux)


def get_record_layout(vllm_config: VllmConfig) -> RecordLayout:
    hidden_size = vllm_config.model_config.get_hidden_size()
    spec_config = vllm_config.speculative_config
    if spec_config is None or not (
        spec_config.uses_target_hidden_states or spec_config.uses_aux_hidden_states
    ):
        # Token-only drafters read token ids (their own KV comes with the
        # transfer).
        return RecordLayout(hidden_size)
    num_aux = 0
    if spec_config.uses_aux_hidden_states:
        # The worker checks the count against the model's.
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
            get_eagle3_aux_layers_from_config,
        )

        aux_layers = get_eagle3_aux_layers_from_config(spec_config)
        num_aux = len(aux_layers) if aux_layers else _DEFAULT_NUM_AUX_LAYERS
    window = max(1, vllm_config.num_prefill_lookahead_tokens)
    return RecordLayout(hidden_size, window, num_aux)


def _carrier_preference(group: KVCacheGroup) -> int | None:
    """0 for a full-attention group (incl. MLA and R-SWA), 1 for a
    sliding-window one, None for a group that cannot carry the record: its
    layers must keep one dense token per cache slot. Ring buffers, compressed,
    sparse-index and host-resident caches cannot."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )

    if group.host_resident or not group.enable_kv_transfer:
        return None
    if not all(
        isinstance(spec, AttentionSpec)
        and spec.tokens_per_state == 1
        and spec.cache_role is None
        for spec in group.kv_cache_specs.values()
    ):
        return None
    for preference, manager_cls in enumerate(
        (FullAttentionManager, SlidingWindowManager)
    ):
        if issubclass(group.manager_cls, manager_cls):
            return preference
    return None


def _layer_index(layer_name: str) -> int | None:
    """A layer's index in the model, or None if its name has no single one."""
    indices = [int(part) for part in layer_name.split(".") if part.isdigit()]
    return indices[0] if len(indices) == 1 else None


def get_record_producer_pp_size(vllm_config: VllmConfig) -> int:
    """The prefiller's pipeline-parallel size: this instance's own on P; on D,
    `kv_connector_extra_config["hidden_state_handoff_producer_pp_size"]`
    (default 1). The prefiller keeps the records on its last stage, which has
    the hidden states."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    if kv_transfer_config.is_kv_producer:
        return vllm_config.parallel_config.pipeline_parallel_size
    return int(
        kv_transfer_config.get_from_extra_config(
            "hidden_state_handoff_producer_pp_size", 1
        )
    )


def resolve_record_layers(
    vllm_config: VllmConfig,
    groups: Sequence[KVCacheGroup],
    draft_layers: Container[str],
    last_stage_layers: Container[str] | None,
) -> tuple[tuple[str, int], ...]:
    """The target model's layers holding the record, in model order, each with
    the bytes one head of one token slot holds: those of the preferred carrier
    group among `groups` (the whole model's) on the prefiller's last pipeline
    stage. On P that stage is `last_stage_layers`; on D (None) it is derived
    from the prefiller's pipeline-parallel size."""
    pp_size = get_record_producer_pp_size(vllm_config)
    if last_stage_layers is None and pp_size > 1:
        from vllm.distributed.utils import get_pp_indices

        num_layers = vllm_config.model_config.get_total_num_hidden_layers()
        start, end = get_pp_indices(num_layers, pp_size - 1, pp_size)
        last_stage_layers = {
            name
            for group in groups
            for name in group.layer_names
            if (index := _layer_index(name)) is not None and start <= index < end
        }
    candidates: list[tuple[int, dict[str, int]]] = []
    for group in groups:
        preference = _carrier_preference(group)
        if preference is None:
            continue
        layers = {
            name: spec.state_content_size_bytes
            for name, spec in group.kv_cache_specs.items()
            if name not in draft_layers
            and (last_stage_layers is None or name in last_stage_layers)
        }
        if layers:
            candidates.append((preference, layers))
    if not candidates:
        raise NotImplementedError(
            "P/D hidden-state handoff needs a transferred full-attention or "
            "sliding-window KV cache group with target-model layers on the "
            "prefiller's last pipeline stage."
        )
    layers = min(candidates, key=lambda c: c[0])[1]
    return tuple(sorted(layers.items(), key=lambda item: _layer_index(item[0]) or 0))


def get_record_carrier_group(kv_cache_config: KVCacheConfig) -> int:
    """The ID of the cache group whose blocks carry the record."""
    name = kv_cache_config.hidden_state_record_layers[0][0]
    groups = kv_cache_config.global_kv_cache_groups or kv_cache_config.kv_cache_groups
    return next(i for i, g in enumerate(groups) if name in g.kv_cache_specs)


def get_record_tail_tokens(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> int:
    """Token slots past the prompt that hold the record."""
    layout = get_record_layout(vllm_config)
    record_bytes = (
        layout.num_slots
        * layout.hidden_size
        * get_dtype_size(vllm_config.model_config.dtype)
        * RECORD_ENCODING_EXPANSION
    )
    head_bytes = sum(size for _, size in kv_cache_config.hidden_state_record_layers)
    return cdiv(record_bytes, head_bytes)


class HiddenStateHandoffScheduler:
    """The scheduler's side of the handoff: which requests carry a record and
    the token slots it takes past the prompt. A record travels from the
    prefiller's forward to the decoder's load."""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig):
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        self.group_id = get_record_carrier_group(kv_cache_config)
        self.tail_tokens = get_record_tail_tokens(vllm_config, kv_cache_config)
        self.max_model_len = vllm_config.model_config.max_model_len
        self.loads_records = not kv_transfer_config.is_kv_producer
        # The drafter covers a sample-only row's last `window` prompt positions,
        # all but one past the token the row schedules.
        self.draft_slots = max(get_record_layout(vllm_config).window - 1, 0)

    @classmethod
    def create(
        cls, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> "HiddenStateHandoffScheduler | None":
        kv_transfer_config = vllm_config.kv_transfer_config
        if kv_transfer_config is None or not kv_transfer_config.hidden_state_handoff:
            return None
        return cls(vllm_config, kv_cache_config)

    def add_request(self, request: "Request") -> None:
        """Set `request.hidden_state_record_tokens`: a P/D request whose record
        this instance writes (a prefiller's `do_remote_decode` request) or
        loads (a decoder's `do_remote_prefill` request) carries one if its
        slots fit under max_model_len."""
        params = request.kv_transfer_params
        role = "do_remote_prefill" if self.loads_records else "do_remote_decode"
        if (
            params
            and params.get(role)
            and request.num_prompt_tokens + self.tail_tokens <= self.max_model_len
        ):
            request.hidden_state_record_tokens = self.tail_tokens

    def tail(self, request: "Request", load: bool) -> int:
        """The record's slots an allocation, a KV load or P's hand-over covers:
        P's forward writes the record and D's load from P brings it, so P's own
        loads (bidirectional transfers) and D's later steps cover none."""
        return request.hidden_state_record_tokens if load == self.loads_records else 0

    def loaded(self, request: "Request", loaded_group_ids: Container[int]) -> bool:
        """Whether a finished load brought the request's record."""
        return bool(self.tail(request, load=True)) and self.group_id in loaded_group_ids

    def add_step(
        self, request: "Request", num_tokens: int, scheduler_output: "SchedulerOutput"
    ) -> None:
        """Hand the worker the request (`hidden_state_record_req_ids`) if this
        step's forward completes its prompt on P, which then writes its record,
        or if D samples from its record in this step."""
        if self.loads_records:
            if not request.sample_from_hidden_state_record:
                return
            assert num_tokens == 1
            request.sample_from_hidden_state_record = False
        elif not (
            request.num_computed_tokens - num_tokens
            < request.num_prompt_tokens
            <= request.num_computed_tokens
        ):
            return
        if scheduler_output.hidden_state_record_req_ids is None:
            scheduler_output.hidden_state_record_req_ids = set()
        scheduler_output.hidden_state_record_req_ids.add(request.request_id)


# Connectors that transfer the record with the KV.
_SUPPORTED_CONNECTORS = (
    "NixlConnector",
    "NixlPullConnector",
    "NixlPushConnector",
    "MooncakeConnector",
    "MooncakePullConnector",
)


def verify_hidden_state_handoff(vllm_config: VllmConfig) -> None:
    """Raise if the P/D hidden-state handoff is enabled
    (`kv_connector_extra_config["hidden_state_handoff"]`) with a feature it
    does not support."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None or not kv_transfer_config.hidden_state_handoff:
        return
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    unsupported = {
        f"the {kv_transfer_config.kv_connector} KV connector": (
            kv_transfer_config.kv_connector not in _SUPPORTED_CONNECTORS
        ),
        f"kv_role {kv_transfer_config.kv_role}": (
            kv_transfer_config.kv_role not in ("kv_producer", "kv_consumer")
        ),
        "pooling models": model_config is not None
        and model_config.runner_type == "pooling",
        # No attention KV to carry the record.
        "attention-free models": model_config is not None
        and model_config.is_attention_free,
        "multimodal multi-module MTP": model_config is not None
        and model_config.is_multimodal_model
        and vllm_config.num_prefill_lookahead_tokens > 1,
        "NIXL host buffers": kv_transfer_config.kv_buffer_device == "cpu",
        # Layer-wise sends start before the forward pass writes the record.
        "Mooncake layer-wise transfers": kv_transfer_config.get_from_extra_config(
            "transfer_mode", "request"
        )
        == "layerwise",
        "decode context parallelism": (
            parallel_config.decode_context_parallel_size > 1
        ),
        "prefill context parallelism": (
            parallel_config.prefill_context_parallel_size > 1
        ),
        # A prefiller keeps the records on its last stage.
        "pipeline parallelism on the decoder": (
            parallel_config.pipeline_parallel_size > 1
            and not kv_transfer_config.is_kv_producer
        ),
        "HiSparse": vllm_config.attention_config.hisparse_config is not None,
    }
    if names := [name for name, on in unsupported.items() if on]:
        raise ValueError(
            "The P/D hidden-state handoff does not support "
            f"{', '.join(names)}; disable it on both the prefiller and the "
            "decoder."
        )


def get_hidden_state_handoff_compat(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> str:
    """What a prefiller and decoder must agree on for the decoder to read the
    records the prefiller writes: empty with the handoff off, else a digest of
    the record's layout (its layers with their bytes per head, which the
    decoder derives from the prefiller's pipeline partition, and the hidden
    states it holds) and of `max_model_len`, which decides the requests that
    carry one."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None or not kv_transfer_config.hidden_state_handoff:
        return ""
    layout = get_record_layout(vllm_config)
    return hash_factors(
        {
            "layers": kv_cache_config.hidden_state_record_layers,
            "hidden_size": layout.hidden_size,
            "window": layout.window,
            "num_aux": layout.num_aux,
            "dtype": str(vllm_config.model_config.dtype),
            "max_model_len": vllm_config.model_config.max_model_len,
        }
    )


def describe_hidden_state_handoff_mismatch(local: str, remote: str) -> str | None:
    """Why a remote instance whose `get_hidden_state_handoff_compat` is
    `remote` cannot exchange KV with this one (`local`), or None if it can."""
    if local == remote:
        return None
    if not local or not remote:
        return (
            f"the P/D hidden-state handoff is {'on' if local else 'off'} here but "
            f"{'on' if remote else 'off'} on the remote; set "
            '"hidden_state_handoff" in kv_connector_extra_config alike on both.'
        )
    return (
        "the P/D hidden-state record layout differs from the remote's. The "
        "prefiller and the decoder need the same model, dtype, drafter and "
        "max_model_len, and the decoder needs the prefiller's pipeline "
        'partition: "hidden_state_handoff_producer_pp_size" in '
        "kv_connector_extra_config and the same VLLM_PP_LAYER_PARTITION."
    )
