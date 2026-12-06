# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Granite Switch: a Granite model with adapter switching.

A Granite Switch checkpoint carries its LoRA adapters baked in and selects one
per token from a control-token signal, so every field that describes the
adapter population is frozen into `config.json` when the checkpoint is built.
This config class is the on-disk contract: it is what makes a checkpoint
self-describing, and its validation is what turns a malformed checkpoint into a
startup error instead of silently wrong routing.
"""

from typing import Any

from transformers import GraniteMoeHybridConfig

# Layer slots the switch reserves at the front of `num_hidden_layers` and
# `layer_types` on disk when adapters are present: the counting head and the
# memory head, each a paged-KV attention layer. The config drops them on load,
# so in memory both describe the decoder layers only, and `to_dict` puts them
# back. Same name and convention as the Transformers config.
SWITCH_LAYER_SLOTS = 2


class GraniteSwitchConfig(GraniteMoeHybridConfig):
    """Configuration class for the GraniteSwitch model.

    Extends the Granite base config with parameters for adapter switching. The
    switch engine is the Kerdock/Delsarte-Goethals coded-memory MultiSwitch.
    Control tokens are handled exclusively via token exchange: the switch reads
    `input_ids`, decides the active adapter, and rewrites each control token
    to its substitute id (from `adapter_substitute_token_ids`) before the
    decoder embeds the sequence. The decoder is unaware of the substitution.

    Args:
        num_adapters: Number of adapter slots (LoRA and probe). Default 0
            (no adapters). Counts real slots only, not the base; index 0
            always means "base / no adapter".
        adapter_token_ids: Token ids for adapter control. Length
            `num_adapters` (one token per slot), or `num_adapters + 1`
            with a leading base-reset token. Must be unique.
            `adapter_token_ids[i]` activates slot `i + 1`, a LoRA adapter
            or a probe; output 0 is base, which needs no token.
        adapter_substitute_token_ids: Token ids whose embeddings replace the
            control-token embeddings before the decoder runs. Same length rule
            as `adapter_token_ids`. Required when `num_adapters > 0`.
        control_token_gain: Attention gain separating control from non-control
            tokens. Default 15.0.
        switch_head_dim: Dimension of the switch attention Q/K/V vectors.
            Default 32.
        ms_code_m: Code parameter of the coded memory head. The codebook holds
            `2 ** (2 * m - 1)` vectors of dimension `2 ** m` for kerdock.
            Default 6.
        ms_code_type: Codebook family, `"kerdock"` or `"dg1"`.
            Default `"kerdock"`.
        ms_memory_gain: Attention gain applied to the memory head's code
            vectors. Default 28.0.
        ms_counting_head_dim: Head dimension of the counting head, whose
            `1 / (1 + n)` signal recovers the write address. Default 32.
        adapter_names: Ordered adapter names, for name-to-index mapping.
        max_lora_rank: Maximum rank across all adapters. Every adapter's
            weights are padded to this rank on disk. Default 8.
        adapter_ranks: Per-adapter ranks; length must equal `num_adapters`.
        lora_target_modules: Module *group* names to apply LoRA to, drawn from
            `qkv_proj`, `o_proj`, `shared_input_linear` and
            `shared_output_linear`. Defaults to the groups the architecture
            actually has.
        cross_stream_rank: LoRA rank of the layer-level `cross_stream`
            injection site. Required when `dual_stream` is True, and must be
            `None` otherwise, since the site is not allocated at all.
        dual_stream: Whole-checkpoint decoder mode. `False` (default) is
            ordinary LoRA/aLoRA, one stream. `True` is Shadow Residual, where
            every adapter runs a base stream plus an adapter stream and takes
            K/V from the base stream. A checkpoint holds either Shadow Residual
            adapters or LoRA/aLoRA adapters, never both, so this is a single
            flag rather than a per-adapter list.
        adapter_kinds: Per slot, `"lora"` (default) or `"probe"`. A probe
            slot holds a linear head over a hidden state instead of a LoRA; the
            switch routes its positions out of the LoRA stream and into that
            head. Length `num_adapters`.
        probe_label_token_ids: Per slot, the token ids of the label words a
            probe's verdict is emitted as; `None` on LoRA slots. Required
            when any slot is a probe. Length `num_adapters`.
        probe_read_layers: Per slot, the zero-based decoder layer a probe
            reads (switch cache slots excluded); `None` reads the final
            post-norm hidden state, and is the only value a LoRA slot may
            have. Length `num_adapters`.
        fused_add_norm: Whether the decoder applies the residual add and the
            following norm as one fused operation, which fixes the
            floating-point reduction order the checkpoint was built against.
        num_local_experts: Number of sparse MoE experts. 0 (default) selects
            the dense Granite 4 configuration.
        position_embedding_type: Positional encoding; the switch model is
            attention-only with RoPE.
        layer_types: Per-layer type list. Pinned to all-attention when unset;
            see the note in `__init__`.
        kwargs: Additional arguments forwarded to the parent config.

    """

    model_type = "granite_switch"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """Reject SingleSwitch checkpoints; MultiSwitch is the only engine.

        A checkpoint built for the earlier SingleSwitch engine cannot run as
        MultiSwitch: MultiSwitch reserves `SWITCH_LAYER_SLOTS == 2` cache
        slots where SingleSwitch reserved 1, so a single-sized checkpoint has
        one decoder layer too few and its weights cannot map. There is no
        auto-migration; it must be rebuilt.

        This is the one seam that still sees the raw on-disk config, so the
        rejection lives here. Two shapes identify such a checkpoint (with
        adapters present):

        * an explicit `switch_type` that is not `"multi"`; or
        * no `switch_type` key AND no `ms_code_m` key, which marks a
          checkpoint predating the coded engine. `ms_code_m` is serialized by
          every MultiSwitch checkpoint, so its absence is the reliable marker.

        A stale `switch_type` key on a real MultiSwitch checkpoint is
        stripped before delegating, so the removed parameter never reaches the
        parent.
        """
        if config_dict.get("num_adapters", 0) > 0:
            st = config_dict.get("switch_type")
            legacy_single = st is None and "ms_code_m" not in config_dict
            if (st is not None and st != "multi") or legacy_single:
                raise ValueError(
                    "This checkpoint was built for the SingleSwitch engine, "
                    "which has been removed. MultiSwitch is now the only "
                    "engine, and a SingleSwitch checkpoint cannot be loaded as "
                    "MultiSwitch because it was sized for a different "
                    "decoder-layer count. A loadable checkpoint must set "
                    "switch_type to 'multi' or omit it entirely, and must "
                    "carry ms_code_m; rebuild it from its source adapters."
                )
        if "switch_type" in config_dict:
            config_dict = {k: v for k, v in config_dict.items() if k != "switch_type"}
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        num_adapters: int = 0,
        adapter_token_ids: list[int] | None = None,
        adapter_substitute_token_ids: list[int] | None = None,
        # Switch attention parameters
        control_token_gain: float = 15.0,
        switch_head_dim: int = 32,
        # MultiSwitch (coded engine) parameters
        ms_code_m: int = 6,
        ms_code_type: str = "kerdock",
        ms_memory_gain: float = 28.0,
        ms_counting_head_dim: int = 32,
        # Adapter parameters
        adapter_names: list[str] | None = None,
        max_lora_rank: int = 8,
        adapter_ranks: list[int] | None = None,
        lora_target_modules: list[str] | None = None,
        # Shadow Residual (SR) parameters
        cross_stream_rank: int | None = None,
        dual_stream: bool = False,
        # Probe parameters
        adapter_kinds: list[str] | None = None,
        probe_label_token_ids: list[list[int] | None] | None = None,
        probe_read_layers: list[int | None] | None = None,
        # Residual-norm convention
        fused_add_norm: bool = False,
        # Parent class defaults (Granite 4 dense configuration)
        num_local_experts: int = 0,
        position_embedding_type: str = "rope",
        layer_types: list[str] | None = None,
        **kwargs: Any,
    ):
        # This model is attention-only, but the hybrid parent fills an unset
        # ``layer_types`` with all-mamba, which would size the per-layer cache
        # wrongly. Pin it here. Length must equal ``num_hidden_layers`` (switch
        # slots included - they are attention too) for the parent's check.
        num_hidden_layers = kwargs.pop("num_hidden_layers", 32)
        if layer_types is None:
            layer_types = ["full_attention"] * num_hidden_layers
        if num_adapters > 0:
            if num_hidden_layers <= SWITCH_LAYER_SLOTS:
                raise ValueError(
                    f"num_hidden_layers ({num_hidden_layers}) must exceed the "
                    f"{SWITCH_LAYER_SLOTS} switch slots it counts, so that at "
                    "least one decoder layer remains."
                )
            num_hidden_layers -= SWITCH_LAYER_SLOTS
            layer_types = layer_types[SWITCH_LAYER_SLOTS:]
        # Older checkpoints name the attention head size projection_head_dim.
        projection_head_dim = kwargs.pop("projection_head_dim", None)

        super().__init__(
            num_hidden_layers=num_hidden_layers,
            num_local_experts=num_local_experts,
            position_embedding_type=position_embedding_type,
            layer_types=layer_types,
            **kwargs,
        )

        # The fused QKV projection and the KV cache are sized from this; some
        # bases set it apart from hidden_size // num_attention_heads.
        self.head_dim = (
            kwargs.get("head_dim")
            or projection_head_dim
            or self.hidden_size // self.num_attention_heads
        )

        # The parent's fixed 1024 default is the wrong width for dense bases and
        # cannot express the "no shared MLP" sentinel (0) that pure sparse-MoE
        # bases need, so resolve it here. An explicit value (including 0) is
        # honored; only an unset one is resolved.
        if kwargs.get("shared_intermediate_size") is None:
            self.shared_intermediate_size = (
                0 if num_local_experts > 0 else self.intermediate_size
            )

        if num_adapters < 0:
            raise ValueError(f"num_adapters must be >= 0, got {num_adapters}")
        self.num_adapters = num_adapters

        # MultiSwitch (Kerdock/DG coded-memory) params.
        self.ms_code_m = ms_code_m
        self.ms_code_type = ms_code_type
        self.ms_memory_gain = ms_memory_gain
        self.ms_counting_head_dim = ms_counting_head_dim

        # Allowed control-token-list lengths. MultiSwitch accepts num_adapters
        # (no base slot) OR num_adapters+1 (leading base-reset token that writes
        # expert_id 0, enabling return-to-base mid-request).
        _allowed_lens = (num_adapters, num_adapters + 1)

        if num_adapters > 0 and adapter_token_ids is not None:
            if len(adapter_token_ids) not in _allowed_lens:
                raise ValueError(
                    f"adapter_token_ids length ({len(adapter_token_ids)}) must "
                    f"be one of {_allowed_lens} (num_adapters={num_adapters})."
                )
            # Token exchange builds the control -> substitute lookup keyed by
            # adapter token id; duplicates would silently collapse to one slot.
            if len(set(adapter_token_ids)) != len(adapter_token_ids):
                raise ValueError(
                    f"adapter_token_ids must be unique; got {adapter_token_ids}"
                )
        self.adapter_token_ids = adapter_token_ids

        # adapter_substitute_token_ids is required when num_adapters > 0.
        if num_adapters > 0:
            if adapter_substitute_token_ids is None:
                raise ValueError(
                    "adapter_substitute_token_ids is required when "
                    "num_adapters > 0. Every adapter needs a substitute token "
                    "id whose embedding replaces the control-token embedding "
                    "before the decoder runs."
                )
            if len(adapter_substitute_token_ids) not in _allowed_lens:
                raise ValueError(
                    f"adapter_substitute_token_ids length "
                    f"({len(adapter_substitute_token_ids)}) must be one of "
                    f"{_allowed_lens} (num_adapters={num_adapters})."
                )
            if adapter_token_ids is not None and len(
                adapter_substitute_token_ids
            ) != len(adapter_token_ids):
                raise ValueError(
                    "adapter_token_ids and adapter_substitute_token_ids must "
                    f"have the same length; got {len(adapter_token_ids)} and "
                    f"{len(adapter_substitute_token_ids)}."
                )
            if any(sid < 0 for sid in adapter_substitute_token_ids):
                raise ValueError(
                    "adapter_substitute_token_ids must all be >= 0 (real token "
                    f"ids); got {adapter_substitute_token_ids}"
                )
            if adapter_token_ids is None:
                raise ValueError(
                    "adapter_token_ids is required when "
                    "adapter_substitute_token_ids is provided (token exchange "
                    "maps control ids to substitute ids)."
                )
        self.adapter_substitute_token_ids = adapter_substitute_token_ids

        # Switch attention parameters
        self.control_token_gain = control_token_gain
        self.switch_head_dim = switch_head_dim
        self.fused_add_norm = fused_add_norm

        # Shadow Residual (SR). An explicit check is needed because transformers
        # silently keeps unknown config keys, so a pre-fusion checkpoint would
        # otherwise load into a fused model and quietly mismatch keys.
        if kwargs.get("unfused_qkv"):
            raise ValueError(
                "This checkpoint sets unfused_qkv=True, so it carries the old "
                "unfused Shadow Residual weight layout. Only the fused layout "
                "is supported: qkv_proj and shared_mlp.input_linear must be "
                "single pre-fused tensors. Rebuild the checkpoint."
            )
        self.dual_stream = bool(dual_stream)
        self.cross_stream_rank = cross_stream_rank
        if self.dual_stream and cross_stream_rank is None:
            raise ValueError(
                "cross_stream_rank is required when dual_stream is True "
                "(the cross_stream site must be allocated)."
            )
        if not self.dual_stream and cross_stream_rank is not None:
            raise ValueError(
                f"cross_stream_rank must be None when dual_stream is False; "
                f"got {cross_stream_rank}. The cross_stream site only exists "
                "in a Shadow Residual checkpoint."
            )

        self.adapter_names = adapter_names

        if num_adapters > 0:
            if adapter_ranks is None:
                raise ValueError("adapter_ranks must be provided when num_adapters > 0")
            if len(adapter_ranks) != num_adapters:
                raise ValueError(
                    f"adapter_ranks length ({len(adapter_ranks)}) must equal "
                    f"num_adapters ({num_adapters})"
                )
            if max(adapter_ranks) != max_lora_rank:
                raise ValueError(
                    f"max(adapter_ranks)={max(adapter_ranks)} must equal "
                    f"max_lora_rank={max_lora_rank}"
                )

        self.max_lora_rank = max_lora_rank
        self.adapter_ranks = adapter_ranks

        # Each slot is a LoRA adapter or a probe head, fired by the same
        # control token and adapter index either way.
        valid_kinds = ("lora", "probe")
        if adapter_kinds is None:
            adapter_kinds = ["lora"] * num_adapters
        else:
            if len(adapter_kinds) != num_adapters:
                raise ValueError(
                    f"adapter_kinds length ({len(adapter_kinds)}) must equal "
                    f"num_adapters ({num_adapters})."
                )
            invalid = [k for k in adapter_kinds if k not in valid_kinds]
            if invalid:
                raise ValueError(
                    f"adapter_kinds values must be one of {valid_kinds}; got "
                    f"invalid entries {invalid}"
                )
        self.adapter_kinds = adapter_kinds

        if probe_label_token_ids is not None:
            if len(probe_label_token_ids) != num_adapters:
                raise ValueError(
                    f"probe_label_token_ids length ({len(probe_label_token_ids)}) "
                    f"must equal num_adapters ({num_adapters}); it is indexed by "
                    "adapter_index - 1, with None on non-probe slots."
                )
            for i, (kind, ids) in enumerate(zip(adapter_kinds, probe_label_token_ids)):
                if kind == "probe":
                    if not ids:
                        raise ValueError(
                            f"probe slot {i} must declare its label token ids; "
                            f"got {ids!r}."
                        )
                    if any(tid < 0 for tid in ids):
                        raise ValueError(
                            f"probe_label_token_ids[{i}] must all be >= 0 (real "
                            f"token ids); got {ids}"
                        )
                elif ids:
                    raise ValueError(
                        f"non-probe slot {i} must have no label token ids; got {ids!r}."
                    )
        elif "probe" in adapter_kinds:
            raise ValueError(
                "adapter_kinds declares a probe slot but probe_label_token_ids "
                "is unset. A probe emits its verdict as a label word, so the "
                "per-label token ids are required; rebuild the checkpoint."
            )
        self.probe_label_token_ids = probe_label_token_ids

        if probe_read_layers is not None:
            if len(probe_read_layers) != num_adapters:
                raise ValueError(
                    f"probe_read_layers length ({len(probe_read_layers)}) must "
                    f"equal num_adapters ({num_adapters})."
                )
            num_decoder_layers = self.num_hidden_layers
            for i, (kind, layer) in enumerate(zip(adapter_kinds, probe_read_layers)):
                if layer is None:
                    continue
                if kind != "probe":
                    raise ValueError(
                        f"non-probe slot {i} must have no read layer; got {layer!r}."
                    )
                # bool is an int subclass, so reject it explicitly.
                if (
                    not isinstance(layer, int)
                    or isinstance(layer, bool)
                    or not 0 <= layer < num_decoder_layers
                ):
                    raise ValueError(
                        f"probe_read_layers[{i}] = {layer!r} must be an int in "
                        f"0..{num_decoder_layers - 1}; omit it for the final "
                        "layer."
                    )
        self.probe_read_layers = probe_read_layers

        # Derived: per-slot label counts (0 on LoRA slots) and the padded width
        # of the probe-head bank.
        self.probe_num_labels_per_slot = [
            len(ids) if ids else 0 for ids in (probe_label_token_ids or [])
        ] or [0] * num_adapters
        self.max_probe_labels = max(self.probe_num_labels_per_slot, default=0)

        # Derived: the control-token ids that mark a probe slot. The model
        # reads a probe's verdict where one of these appears in input_ids.
        ctrl_ids = adapter_token_ids or []
        token_offset = len(ctrl_ids) - num_adapters
        self.probe_control_token_ids = [
            ctrl_ids[i + token_offset]
            for i, kind in enumerate(adapter_kinds)
            if kind == "probe" and adapter_token_ids is not None
        ]

        # Default LoRA target module groups, determined by the architecture.
        # Empty when num_adapters == 0 (no LoRA to apply).
        if lora_target_modules is None:
            lora_target_modules = []

            if self.num_adapters > 0:
                # Attention modules: the switch model is attention-only, so
                # every layer has them.
                lora_target_modules.extend(["qkv_proj", "o_proj"])

                # MLP modules: only where a shared_mlp exists to hold them.
                # Pure sparse MoE bases have none, and asking for the groups
                # anyway would build zero-width LoRA projections.
                if self.shared_intermediate_size > 0:
                    lora_target_modules.extend(
                        ["shared_input_linear", "shared_output_linear"]
                    )

        self.lora_target_modules = lora_target_modules

    def to_dict(self) -> dict[str, Any]:
        """Serialize with the switch slots counted back in, as on disk."""
        output = super().to_dict()
        if self.num_adapters > 0:
            output["num_hidden_layers"] = self.num_hidden_layers + SWITCH_LAYER_SLOTS
            output["layer_types"] = ["full_attention"] * SWITCH_LAYER_SLOTS + list(
                output["layer_types"]
            )
        return output
