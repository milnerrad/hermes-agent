"""Source-bound staged transforms; official plugin integration without browser requests."""
import importlib.util
import json
import os
from pathlib import Path
from copy import deepcopy
from contextlib import nullcontext

import pytest


@pytest.fixture
def payload():
    root = os.environ.get("MIGRATION_FIXES_INPUTS")
    if not root:
        pytest.skip("explicit pinned migration inputs required")
    path = Path(root) / "config_transform.py"
    spec = importlib.util.spec_from_file_location("staged_browser_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_root_transform_only_replaces_generated_suppression(payload):
    before = {"platform_toolsets": {"cli": ["file", "browser", "file"], "telegram": ["browser", "terminal"]}}
    after = {"agent": {"disabled_toolsets": ["memory", "browser", "memory"]},
             "platform_toolsets": {"cli": ["file", "file", "camofox"], "telegram": ["terminal", "camofox"]},
             "_left_core_scoped": ["camofox"], "untouched": {"x": 3}}
    result = payload.propose(before, after, "root-camofox")
    assert result["agent"]["disabled_toolsets"] == ["memory", "memory", "browser_control"]
    assert result["platform_toolsets"]["cli"] == ["file", "file", "camofox", "browser"]
    assert result["untouched"] == after["untouched"]
    assert after["agent"]["disabled_toolsets"] == ["memory", "browser", "memory"]
    assert payload.propose(before, result, "root-camofox") == result


def test_specialist_transform_preserves_other_exclusions(payload):
    before = {"browser": {"backend": "off"}}
    after = {"agent": {"disabled_toolsets": ["memory", "memory"]}, "plugins": {"enabled": []}}
    out = payload.propose(before, after, "browser-off")
    assert out["agent"]["disabled_toolsets"] == ["memory", "memory", "browser", "camofox"]
    assert out["plugins"] == after["plugins"]
    assert payload.propose(before, out, "browser-off") == out
