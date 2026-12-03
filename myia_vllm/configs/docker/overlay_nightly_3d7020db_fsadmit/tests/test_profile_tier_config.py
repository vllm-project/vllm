# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment contract: the tier configuration of the production profile must
still build through upstream's factory.

Prod hands the fs tier to vLLM as a JSON blob inside ``--kv-transfer-config``
(``medium-swift15-27b-fstier.yml``). Upstream resolves it in
``SecondaryTierFactory``: ``type`` is looked up in the registry and, when it
is not a registered name, imported from ``module_path``; both keys are then
dropped and every remaining key is passed as a keyword to the tier class. A
renamed or removed parameter therefore fails at engine **boot**, not at test
time -- which is what this file is for.

It reads the profile prod actually runs (mounted read-only at ``/profiles``),
so the contract cannot drift from the deployed configuration.
"""

import inspect
import json
import re
import sys
from pathlib import Path

PROFILE = Path("/profiles/medium-swift15-27b-fstier.yml")
TIER_MODULE_DIR = "/opt/kv_tier"  # the profile's PYTHONPATH entry


def _fs_tier_config() -> dict:
    text = PROFILE.read_text(encoding="utf-8")
    match = re.search(r"--kv-transfer-config\s+'(\{.*?\})'", text)
    assert match, "no --kv-transfer-config in the production profile"
    extra = json.loads(match.group(1))["kv_connector_extra_config"]
    (tier_config,) = extra["secondary_tiers"]
    return tier_config


def test_profile_tier_resolves_to_our_out_of_tree_class():
    sys.path.insert(0, TIER_MODULE_DIR)
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

    tier_cls = SecondaryTierFactory.get_tier_class(_fs_tier_config())
    assert tier_cls.__name__ == "TouchOnHitFsTier"
    assert issubclass(tier_cls, SecondaryTierManager)


def test_profile_keys_name_parameters_upstream_still_has():
    """What the factory forwards, once its two routing keys are dropped, must
    name a parameter of the base class our tier forwards to."""
    sys.path.insert(0, TIER_MODULE_DIR)
    import lru_fs_tier

    forwarded = set(_fs_tier_config()) - {"type", "module_path"}
    params = inspect.signature(lru_fs_tier.FileSystemTierManager.__init__).parameters
    unknown = forwarded - set(params)
    assert not unknown, f"upstream no longer accepts {sorted(unknown)}"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
