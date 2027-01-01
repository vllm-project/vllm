# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager draft worker for the pinned Qwen3.8-27B JetSpec++ experiment.

The proposal and refinement arithmetic comes from Hao AI Lab's MIT-licensed
JetSpec reference at 41a30357dc7fa8953a6cebee3e3fa8b4aaa40875. The target
forward pass, verification, and scheduling belong to the caller.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .target_tail_consumer import TargetTailPrefix, accept, discard_if_missing

if TYPE_CHECKING:
    from .native_forecast import ForecastNativeA1
    from .native_graph import NativeJ3Graph
    from .native_redraft import NativeMissRedraft

TAP_IDS = (5, 19, 33, 47, 61)
BLOCK_SIZE = 16
DRAFT_TOKENS = BLOCK_SIZE - 1


@dataclass(frozen=True)
class DraftBlock:
    """One anchor and its proposed continuation, scoped to a request round."""

    generation: int
    round_index: int
    anchor_token: int
    token_ids: torch.Tensor
    _result: Any = field(repr=False)
    after_miss: bool = False


@dataclass(frozen=True)
class DraftForecast:
    """An outcome-keyed publication for the round currently being verified."""

    source: DraftBlock
    rows: dict[tuple[int, int], DraftBlock]


@dataclass(frozen=True)
class DraftSnapshot:
    """Read-only committed input and decoder state for a forecast."""

    source: DraftBlock
    context_ids: torch.Tensor
    true_taps: torch.Tensor
    prefix: Any
    prompt_index: int


@dataclass
class DraftSequence:
    """State owned by the verifier's control stream for one request."""

    generation: int
    context_ids: torch.Tensor
    true_taps: torch.Tensor
    anchor_token: int
    prompt_index: int
    round_index: int = 0
    active: DraftBlock | None = None
    selected: DraftBlock | None = None
    after_miss: bool = False
    closed: bool = False
    decoder_view: SimpleNamespace = field(default_factory=SimpleNamespace)
    target_tail: TargetTailPrefix | None = field(default=None, repr=False)
    target_tail_disabled: bool = False
    last_accepted_drafts: int | None = None
    native_redrafts: int = 0


def _verify_file(root: Path, name: str, digest: str) -> None:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Pinned artifact path escapes its directory: {name}")
    with (root / path).open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA256 mismatch for {root / path}")


def _reference_config(reference_root: Path, release_root: Path) -> dict:
    engine = reference_root / "jetspec" / "engines" / "jetspec_plus_plus"
    models = json.loads((engine / "config" / "model.json").read_text(encoding="utf-8"))
    config = models["qwen3.8-27b-p2-cal28"]
    target = config["target"]
    if target["dtype"] != "bf16" or tuple(target["taps"]) != TAP_IDS:
        raise ValueError("Expected the pinned BF16 Qwen3.8-27B configuration")

    for artifact in config["artifacts"]:
        for file in artifact["files"]:
            _verify_file(release_root, file["remote"]["value"], file["sha256"])

    manifest_path = engine / "artifacts" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    calibration = next(
        artifact
        for artifact in manifest["artifacts"]
        if artifact["name"] == "qwen3p8_27b_calibration_release"
    )
    for file in calibration["files"]:
        _verify_file(
            release_root / "calibration",
            file["destination_path"]["value"],
            file["sha256"]["value"],
        )
    return config


def _load_target_slice(target_root: Path, config: dict, device: torch.device):
    """Load the frozen decoder, embeddings and head without the target body."""
    from jetspec.engines.jetspec_plus_plus.draft.reference.models.decoder import (
        load_target_tensors,
    )
    from jetspec.engines.jetspec_plus_plus.draft.reference.models.hybrid import (
        HybridC1RMSNorm,
        HybridLayer,
        text_config,
    )

    pins = (
        config["decoder_slice"]["target_files"]
        | config["target_release"]["slice"]["target_files"]
    )
    _verify_file(target_root, "config.json", pins["config.json"])
    target_config = text_config(
        json.loads((target_root / "config.json").read_text(encoding="utf-8"))
    )
    indices = range(TAP_IDS[-1] + 1, target_config.num_hidden_layers)
    with torch.device("meta"):
        layers = {
            index: HybridLayer(target_config, target_config.layer_types[index])
            for index in indices
        }
        embedding = nn.Embedding(target_config.vocab_size, target_config.hidden_size)
        norm = HybridC1RMSNorm(target_config.hidden_size, target_config.rms_norm_eps)
        lm_head = nn.Linear(
            target_config.hidden_size, target_config.vocab_size, bias=False
        )

    modules = {
        **{
            f"model.language_model.layers.{index}": layer
            for index, layer in layers.items()
        },
        "model.language_model.embed_tokens": embedding,
        "model.language_model.norm": norm,
        "lm_head": lm_head,
    }
    names = [
        f"{prefix}.{name}"
        for prefix, module in modules.items()
        for name in module.state_dict()
    ]
    tensors = load_target_tensors(
        target_root,
        names,
        file_pins=pins,
        prefixes=tuple(f"{prefix}." for prefix in modules),
    )
    for prefix, module in modules.items():
        module.load_state_dict(
            {
                name: tensors.pop(f"{prefix}.{name}").to(device, torch.bfloat16)
                for name in module.state_dict()
            },
            strict=True,
            assign=True,
        )
        module.eval().requires_grad_(False)

    target_model = SimpleNamespace(layers=layers, embed_tokens=embedding, norm=norm)
    return SimpleNamespace(
        config=target_config, model=target_model, lm_head=lm_head, _cache=None
    )


class DraftRuntime:
    """Build and maintain serial and forecast proposal state on one draft device.

    `forecast` uses a separate driver and decoder cache. The caller hands off
    the snapshot using its device stream or waits on a device event before
    using it on a different stream. The caller also owns publication readiness.
    """

    def __init__(
        self,
        reference_root: str | Path,
        target_root: str | Path,
        release_root: str | Path,
        *,
        device: str | torch.device,
        schedule: str = "J1-R1",
        dataset: str = "math500",
        rows: int = 4,
        rows_min: int = 0,
        seed: int = 9504,
        batch_rows: bool = False,
    ) -> None:
        if not 1 <= rows <= BLOCK_SIZE:
            raise ValueError(f"Outcome cache size must be in 1..{BLOCK_SIZE}")
        if not 0 <= rows_min <= rows:
            raise ValueError("The minimum number of outcomes must fit the cache")
        reference_root = Path(reference_root).resolve(strict=True)
        target_root = Path(target_root).resolve(strict=True)
        release_root = Path(release_root).resolve(strict=True)
        pinned = _reference_config(reference_root, release_root)
        if str(reference_root) not in sys.path:
            sys.path.insert(0, str(reference_root))

        import jetspec

        if not Path(jetspec.__file__).resolve().is_relative_to(reference_root):
            raise RuntimeError(
                "JetSpec was imported from outside the pinned reference tree"
            )

        from jetspec.engines.jetspec_plus_plus.draft.drafter import (
            build_protocol_hypothesis_contexts,
            build_random_context_block_token_ids,
        )
        from jetspec.engines.jetspec_plus_plus.draft.method.cache_rows import (
            joint_rule,
            select_rows,
        )
        from jetspec.engines.jetspec_plus_plus.draft.method.passes import reference_pass
        from jetspec.engines.jetspec_plus_plus.draft.reference.artifacts import (
            dataset_entry,
            load_heads_bundle,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.drafter import (
            anchor_offers,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.models.adapter import (
            load_adapter,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.models.decoder import (
            refresh_decoder_logits,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.models.drafter import (
            load_drafter,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.models.hybrid import (
            HybridAnchorDecoder,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.round import (
            JetSpecPPConfig,
            RoundDriver,
            RoundResult,
            draft_forward,
            resolve_tau,
        )
        from jetspec.engines.jetspec_plus_plus.draft.reference.scoring import blend

        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.accelerator.current_device_index())
        self._generations = itertools.count()
        self._forecast_lock = Lock()
        self._native_j3: NativeJ3Graph | None = None
        self._native_forecast: ForecastNativeA1 | None = None
        self._native_redraft: NativeMissRedraft | None = None
        self.native_forecasts = 0
        self.config = JetSpecPPConfig(
            schedule=schedule,
            seed=seed,
            rows_min=rows_min,
            rows_cap=rows,
            pin_agreed=False,
        )
        self.batch_rows = batch_rows
        if batch_rows:
            from .batch_forecast import supports_batched_rows

            if not supports_batched_rows(self.config):
                raise ValueError("Batched forecasting currently requires J1-R1")

        bundle = load_heads_bundle(release_root / "calibration")
        if (
            bundle.decoder_manifest["target_files"]
            != pinned["decoder_slice"]["target_files"]
        ):
            raise ValueError(
                "Calibration decoder pins differ from the pinned target slice"
            )
        raw = bundle.thresholds
        coefficients = dataset_entry(raw["e04_kscore_blend"], dataset)
        rule = dataset_entry(raw["e04_rowrule_joint"], dataset)
        coverage = str(self.config.anchor_coverage)
        q_hat = dataset_entry(raw["anchor_predictor"]["pooled"], dataset)[coverage][
            "value"
        ]
        if (
            type(q_hat) not in (int, float)
            or not math.isfinite(q_hat)
            or not 0 <= q_hat <= 1
        ):
            raise ValueError("Anchor coverage threshold must be finite and in [0, 1]")
        self._blend_coefficients = {
            key: entry["value"] for key, entry in coefficients.items()
        }
        self._row_tau = rule["tau"]
        self._row_temperature = rule["temperature"]["value"]
        self._anchor_threshold = q_hat

        target = _load_target_slice(target_root, pinned, self.device)
        dtype = torch.bfloat16
        head = load_drafter(
            release_root, device=self.device, dtype=dtype, model_family="27b"
        )
        adapter = load_adapter(
            release_root / "adapter", device=self.device, dtype=dtype
        )
        if (
            tuple(head.target_layer_ids) != TAP_IDS
            or tuple(adapter.target_layer_ids) != TAP_IDS
        ):
            raise ValueError(
                "The drafter and adapter must both use the five release taps"
            )
        if (
            head.config.num_target_layers != target.config.num_hidden_layers
            or head.config.hidden_size != target.config.hidden_size
            or head.config.vocab_size != target.config.vocab_size
            or head.config.rope_theta != target.config.rope_theta
        ):
            raise ValueError(
                "The released drafter's geometry differs from the target slice"
            )

        self.hidden_size = target.config.hidden_size
        self.vocab_size = target.config.vocab_size
        decoder = HybridAnchorDecoder(target, tap_ids=TAP_IDS)
        forecast_decoder = HybridAnchorDecoder(target, tap_ids=TAP_IDS)
        self._driver = RoundDriver(target, head, adapter, decoder, self.config)
        self._forecast_driver = RoundDriver(
            target, head, adapter, forecast_decoder, self.config
        )
        self._anchor_offers = anchor_offers
        self._blend = blend
        self._refresh_decoder_logits = refresh_decoder_logits
        self._hypothesis_contexts = build_protocol_hypothesis_contexts
        self._joint_rule = joint_rule
        self._select_rows = select_rows
        self._resolve_tau = resolve_tau
        self._round_result = RoundResult
        self._draft_forward = draft_forward
        self._noise_ids = build_random_context_block_token_ids
        self._reference_pass = reference_pass

    def _taps(self, true_taps: torch.Tensor, rows: int) -> torch.Tensor:
        width = len(TAP_IDS) * self.hidden_size
        if true_taps.shape not in (
            (rows, width),
            (1, rows, width),
            (rows, len(TAP_IDS), self.hidden_size),
        ):
            raise ValueError(
                f"Expected {rows} rows of {width} concatenated target taps"
            )
        return (
            true_taps.detach().reshape(1, rows, width).to(self.device, torch.bfloat16)
        )

    def _token(self, token: int) -> int:
        token = int(token)
        if not 0 <= token < self.vocab_size:
            raise ValueError(f"Token ID {token} is outside the target vocabulary")
        return token

    def _decoder_taps(self, sequence: DraftSequence) -> None:
        sequence.decoder_view.taps = sequence.true_taps[0].reshape(
            -1, len(TAP_IDS), self.hidden_size
        )

    @torch.inference_mode()
    def start(
        self,
        prompt_token_ids,
        true_taps: torch.Tensor,
        anchor_token: int,
        *,
        prompt_index: int = 0,
    ) -> DraftSequence:
        """Admit prompt taps and its first generated token as the untapped anchor."""
        ids = torch.as_tensor(prompt_token_ids, device=self.device, dtype=torch.long)
        if (
            ids.ndim not in (1, 2)
            or (ids.ndim == 2 and ids.shape[0] != 1)
            or not ids.numel()
        ):
            raise ValueError("Expected one nonempty prompt")
        anchor_token = self._token(anchor_token)
        taps = self._taps(true_taps, ids.numel()).clone()
        context = torch.cat(
            (ids.reshape(1, -1), ids.new_tensor([[anchor_token]])), dim=1
        )
        sequence = DraftSequence(
            next(self._generations), context, taps, anchor_token, prompt_index
        )
        self._decoder_taps(sequence)
        return sequence

    def accept_target_tail(
        self,
        sequence: DraftSequence,
        *,
        committed: int,
        recurrent: torch.Tensor,
        conv_history: torch.Tensor,
        key_delta: torch.Tensor,
        value_delta: torch.Tensor,
    ) -> bool:
        if self._native_j3 is None:
            return False
        return accept(
            self,
            sequence,
            self._native_j3.max_context,
            committed=committed,
            recurrent=recurrent,
            conv_history=conv_history,
            key_delta=key_delta,
            value_delta=value_delta,
        )

    @torch.inference_mode()
    def propose(self, sequence: DraftSequence) -> DraftBlock:
        """Consume a forecast hit or draft from the current verified prefix."""
        if sequence.closed:
            raise ValueError("Cannot propose for a closed sequence")
        discard_if_missing(self, sequence)
        if sequence.active is not None:
            return sequence.active
        if sequence.selected is not None:
            sequence.active, sequence.selected = sequence.selected, None
            return sequence.active
        if sequence.after_miss:
            result = self._draft_on_miss(sequence)
        else:
            result = self._driver.run(
                sequence.context_ids,
                sequence.true_taps,
                prompt_index=sequence.prompt_index,
                anchor=sequence.anchor_token,
                admission=True,
                sequence=sequence.decoder_view,
            )
        sequence.active = DraftBlock(
            sequence.generation,
            sequence.round_index,
            sequence.anchor_token,
            result.ids[0, 1:],
            result,
            sequence.after_miss,
        )
        return sequence.active

    def _draft_on_miss(self, sequence: DraftSequence):
        """Run a single J0 on verified taps; defer its adapter work to forecasting."""
        if self._native_redraft is not None:
            native = self._native_redraft.propose(sequence)
            if native is not None:
                sequence.native_redrafts += 1
                return native
        driver = self._driver
        ids = self._noise_ids(
            sequence.context_ids,
            block_size=BLOCK_SIZE,
            seed=self.config.seed,
            prompt_index=sequence.prompt_index,
            mode="kth",
            device_gather=True,
        )
        ids[:, 0] = sequence.anchor_token
        forward = self._draft_forward(
            driver.head,
            driver.embed_tokens,
            driver.lm_head,
            ids,
            sequence.true_taps,
        )
        result = self._reference_pass(forward.logits, ids, sequence.anchor_token)
        return self._round_result(
            result.tokens,
            forward.logits,
            result.p_top1,
            None,
            "J0d0",
            ("J0",),
            (),
            effective_passes=1,
        )

    @torch.inference_mode()
    def snapshot(self, sequence: DraftSequence) -> DraftSnapshot:
        """Snapshot the active proposal and immutable prefix before verification."""
        if sequence.closed or sequence.active is None:
            raise ValueError(
                "A live proposal is required before taking a forecast snapshot"
            )
        prefix = self._driver.decoder._prefix(
            sequence.decoder_view, sequence.true_taps.shape[1]
        )
        return DraftSnapshot(
            sequence.active,
            sequence.context_ids,
            sequence.true_taps,
            prefix,
            sequence.prompt_index,
        )

    @torch.inference_mode()
    def forecast(
        self,
        snapshot: DraftSnapshot,
        block: DraftBlock,
        *,
        publish: Callable[[DraftForecast], None] | None = None,
        should_refine: Callable[[], bool] | None = None,
    ) -> DraftForecast:
        """Draft the next block for likely verification results in the snapshot."""
        if snapshot.source is not block:
            raise ValueError(
                "Forecast block differs from the snapshot's active proposal"
            )
        if publish is not None and not self.batch_rows:
            raise ValueError("Early forecast publication requires batched rows")

        published: DraftForecast | None = None

        def publish_rows(rows: dict[tuple[int, int], DraftBlock]) -> None:
            nonlocal published
            assert publish is not None
            published = DraftForecast(block, rows)
            publish(published)

        with self._forecast_lock:
            if self.device.type == "cuda":
                stream = torch.cuda.current_stream(self.device)
                for tensor in (
                    snapshot.context_ids,
                    snapshot.true_taps,
                    block._result.ids,
                    block._result.predicted,
                    block._result.p_top1,
                    *(tensor for state in snapshot.prefix.states for tensor in state),
                ):
                    if tensor is not None:
                        tensor.record_stream(stream)
            rows = self._forecast_rows(
                snapshot,
                block,
                publish=publish_rows if publish is not None else None,
                should_refine=should_refine,
            )
            if published is not None and published.rows is rows:
                return published
            return DraftForecast(block, rows)

    def _forecast_rows(
        self,
        snapshot: DraftSnapshot,
        block: DraftBlock,
        *,
        publish: Callable[[dict[tuple[int, int], DraftBlock]], None] | None = None,
        should_refine: Callable[[], bool] | None = None,
    ) -> dict[tuple[int, int], DraftBlock]:
        if self._native_forecast is not None:
            native = self._native_forecast.forecast(snapshot)
            if native is not None:
                self.native_forecasts += 1
                return native
            if self._native_forecast.bridge.stage_a_only:
                return {}
        driver = self._forecast_driver
        exact = snapshot.true_taps
        view = SimpleNamespace(
            taps=exact[0].reshape(-1, len(TAP_IDS), self.hidden_size)
        )
        driver.decoder._prefixes[id(view)] = snapshot.prefix
        try:
            result = block._result
            predicted = result.predicted
            if predicted is None:
                predicted = driver.predict(exact, result.ids)
            logits, _, _ = self._refresh_decoder_logits(
                driver.decoder,
                view,
                length=exact.shape[1],
                tail_hidden=None,
                tail_counts=[0],
                block_hidden=predicted,
                slot_counts=[BLOCK_SIZE],
            )
            offers = self._anchor_offers(
                logits,
                block.token_ids,
                q_hat=self._anchor_threshold,
                cap=self.config.anchor_cap,
            )
            prediction = self._blend(
                result.p_top1[0],
                logits,
                block.token_ids,
                offers.probabilities,
                offers.valid.sum(-1),
                coefficients=self._blend_coefficients,
            )
            label = result.label
            if self._native_forecast is not None and label == "J3":
                label = "J2"
            tau = self._resolve_tau(self._row_tau, label)
            score, passing = self._joint_rule(
                tau,
                self._row_temperature,
                floor=self.config.rows_min,
                fill_zero=self.config.rows_fill_zero,
            )(prediction[1:], offers)
            cap = self.config.rows_cap
            requested, keys = self._select_rows(score, passing, offers, cap, cap)
            selected_keys = keys[: min(int(requested), cap)].tolist()
            if (
                self.batch_rows
                and selected_keys
                and (len(selected_keys) > 1 or publish is not None)
            ):
                from .batch_forecast import run_batched_rows

                return run_batched_rows(
                    self,
                    snapshot,
                    view,
                    result,
                    predicted,
                    selected_keys,
                    publish=publish,
                    should_refine=should_refine,
                )
            candidates = {}
            for accepted, anchor in selected_keys:
                consumed = accepted + 1
                context, _, _ = self._hypothesis_contexts(
                    exact,
                    predicted_hidden=predicted,
                    k_hypotheses=[consumed],
                    adapted_position_embedding=driver.head.adapted_position_embedding,
                    block_size=BLOCK_SIZE,
                )
                row = driver.run(
                    snapshot.context_ids,
                    exact,
                    prompt_index=snapshot.prompt_index,
                    anchor=anchor,
                    target_context=context,
                    tail_tokens=result.ids[:, :consumed],
                    tail_hidden=predicted[:, :consumed],
                    sequence=view,
                )
                candidates[accepted, anchor] = DraftBlock(
                    block.generation,
                    block.round_index + 1,
                    anchor,
                    row.ids[0, 1:],
                    row,
                )
            return candidates
        finally:
            driver.decoder.drop_sequence(view)

    @torch.inference_mode()
    def commit(
        self,
        sequence: DraftSequence,
        block: DraftBlock,
        *,
        accepted_count: int,
        bonus_token: int,
        true_taps: torch.Tensor,
        candidates: DraftForecast | None = None,
        forecast_attempted: bool = False,
    ) -> bool:
        """Commit verified taps and choose a finished publication if it matches."""
        if sequence.closed or sequence.active is not block:
            raise ValueError("Only the live round's active proposal can be committed")
        if not 0 <= accepted_count <= DRAFT_TOKENS:
            raise ValueError(f"Accepted draft count must be in 0..{DRAFT_TOKENS}")
        bonus_token = self._token(bonus_token)
        accepted_taps = self._taps(true_taps, accepted_count + 1)
        selected = None
        if candidates is not None and candidates.source is block:
            selected = candidates.rows.get((accepted_count, bonus_token))

        if selected is not None and (
            selected.generation != sequence.generation
            or selected.round_index != sequence.round_index + 1
            or selected.anchor_token != bonus_token
        ):
            raise ValueError("Forecast candidate has inconsistent round metadata")

        suffix = block.token_ids[:accepted_count].reshape(1, -1)
        ids = sequence.context_ids
        context = torch.cat((ids, suffix, ids.new_tensor([[bonus_token]])), dim=1)
        all_taps = torch.cat((sequence.true_taps, accepted_taps), dim=1)
        sequence.context_ids = context
        sequence.true_taps = all_taps
        sequence.anchor_token = bonus_token
        sequence.active = None
        sequence.selected = selected
        sequence.after_miss = selected is None and (
            forecast_attempted or candidates is not None
        )
        sequence.last_accepted_drafts = accepted_count
        sequence.round_index += 1
        self._decoder_taps(sequence)
        return selected is not None

    def close(self, sequence: DraftSequence) -> None:
        """Drop the serial decoder cache after the request has finished."""
        self._driver.decoder.drop_sequence(sequence.decoder_view)
        sequence.target_tail = None
        sequence.active = None
        sequence.selected = None
        sequence.closed = True
