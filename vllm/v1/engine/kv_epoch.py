# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which KV epoch an engine's weights get, from the calls that change them."""

from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import KVEpoch

logger = init_logger(__name__)

# Worker methods that change the weights the KV is computed from.
WEIGHT_CHANGING_METHODS = frozenset(
    {
        "start_weight_update",
        "start_draft_weight_update",
        "update_weights",
        "reload_weights",
        "reset_weights",
        "load_model",
    }
)
# Weight-changing methods that run outside a start/finish update session, so
# the worker does not report a failure in them as an incomplete update.
SESSIONLESS_WEIGHT_METHODS = frozenset(
    {"reload_weights", "reset_weights", "load_model"}
)


class KVEpochTracker:
    """Keys KV by a weight version only while the weights are known to be
    that version; otherwise by an epoch no other engine shares.

    A version set while the weights are incomplete (an update session or a
    reload failed partway) is kept and committed when an update session
    finishes. A version already committed before the draft weights changed is
    not committed again, since KV cached under it holds the old draft's KV.
    """

    def __init__(
        self,
        kv_epoch: KVEpoch,
        has_incomplete_update: Callable[[], bool],
        on_epoch_change: Callable[[], None],
    ):
        self.kv_epoch = kv_epoch
        self._has_incomplete_update = has_incomplete_update
        self._on_epoch_change = on_epoch_change
        self._pending_version: str | None = None
        self._weights_partial = False
        self._committed_version: str | None = None
        self._draft_changed = False
        self._draft_session = False

    def before_rpc(self, method: str) -> None:
        if method not in WEIGHT_CHANGING_METHODS:
            return
        # Fail closed: until a version is committed, KV computed from here on,
        # including by a failed or partial update, is shared with no other
        # engine. Custom worker methods are not detected; callers that use them
        # set a weight version once the weights are in place.
        self._set_epoch(None)
        if method == "start_draft_weight_update":
            self._draft_changed = True
            self._draft_session = True
        elif method == "start_weight_update":
            self._draft_session = False
            self._pending_version = None
        elif method in SESSIONLESS_WEIGHT_METHODS:
            self._pending_version = None

    def after_rpc(self, method: str, succeeded: bool) -> None:
        if method in SESSIONLESS_WEIGHT_METHODS:
            self._weights_partial = not succeeded
        elif method == "finish_weight_update" and succeeded:
            if not self._draft_session:
                # A finished target update session sends the complete weights.
                self._weights_partial = False
            if self._pending_version is not None:
                self.set_weight_version(self._pending_version)

    def weights_discarded(self) -> None:
        self._pending_version = None
        self._set_epoch(None)

    def set_weight_version(self, version: str) -> None:
        if self._weights_partial or self._has_incomplete_update():
            if self._pending_version != version:
                logger.warning(
                    "Weight version %s set while the weights are incomplete; "
                    "reusable KV stays unversioned until a weight update "
                    "finishes.",
                    version,
                )
            self._pending_version = version
            return
        self._pending_version = None
        if self._draft_changed and version == self._committed_version:
            logger.warning(
                "Weight version %s was in use before the draft weights changed; "
                "reusable KV stays unversioned until a new version is set.",
                version,
            )
            return
        self._draft_changed = False
        self._committed_version = version
        self._set_epoch(version)

    def _set_epoch(self, version: str | None) -> None:
        if version is None:
            self.kv_epoch.invalidate()
        else:
            self.kv_epoch.commit(version)
        self._on_epoch_change()
