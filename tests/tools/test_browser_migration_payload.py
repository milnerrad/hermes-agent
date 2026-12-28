"""Source-bound staged transforms; official plugin integration without browser requests."""
import importlib.util
import os
from pathlib import Path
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


@pytest.fixture
def official_plugin(tmp_path, monkeypatch, payload):
    import shutil
    import hermes_yaml as yaml
    import sys
    from hermes_cli.plugins import PluginContext, PluginManager, _plugin_home_scope
    from hermes_cli.plugins_manifest import parse_manifest_file
    from agent import browser_page_registry
    home = tmp_path / "synthetic-home"
    home.mkdir()
    shutil.copytree(Path(os.environ["MIGRATION_FIXES_INPUTS"]) / "plugins", home / "plugins")
    (home / "config.yaml").write_text(yaml.safe_dump({"browser": {"backend": "local"}, "plugins": {"enabled": ["camofox"]}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CAMOFOX_URL", "http://127.0.0.1:9377")
    monkeypatch.delenv("CAMOFOX_API_KEY", raising=False)
    monkeypatch.delenv("HERMES_PLUGIN_HOST", raising=False)
    path = home / "plugins/camofox"
    manifest = parse_manifest_file(path / "plugin.yaml", path, "user", "")
    manager = PluginManager(scope_key=str(home))
    ctx = PluginContext(manifest, manager)
    name = "_migration_official_camofox"
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    with _plugin_home_scope(home):
        module.register(ctx)
        assert [p.name for p in browser_page_registry.list_providers()] == ["camofox"]
        yield home, module


def migrated_config(before, tmp_path):
    import hermes_yaml as yaml
    from hermes_cli.left_core_migration import LEFT_CORE
    from hermes_cli.left_core_migration.migrate import _record_migration
    home = tmp_path / "conversion"
    home.mkdir(exist_ok=True)
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump(before))
    _record_migration(home, next(row for row in LEFT_CORE if row.plugin == "camofox"))
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("platform", ["cli", "telegram", "discord"])
@pytest.mark.parametrize("delegated", [False, True])
@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("case", ["root", "defaults", "explicit-exclusion", "off", "disabled-camofox", "disabled-vault", "disabled-all"])
def test_effective_model_browser_surface(payload, official_plugin, tmp_path, platform, delegated, search, case):
    from tools.toolsets import _get_platform_tools
    from tools.schemas import get_tool_definitions
    from tools.calls import _dispatch_bridge_tool
    from tools.deferral import ToolSearchConfig, assemble_tool_defs
    from tools.registry import registry
    from agent.delegation_context import delegated_child_context, is_delegated_child_context
    before = {"platform_toolsets": {"cli": ["file", "browser", "file"], "telegram": ["browser", "terminal"]}}
    if case == "defaults":
        before = {}
    if case == "explicit-exclusion":
        before["platform_toolsets"] = {p: ["file"] for p in ("cli", "telegram", "discord")}
    if case == "off":
        before["browser"] = {"backend": "off"}
    if case == "disabled-all":
        before["agent"] = {"disabled_toolsets": ["browser"]}
    after = migrated_config(before, tmp_path)
    result = payload.propose(before, after, "browser-off" if case == "off" else "root-camofox")
    assert payload.propose(before, result, "browser-off" if case == "off" else "root-camofox") == result
    import hermes_yaml as yaml
    from hermes_cli.left_core_migration import LEFT_CORE
    from hermes_cli.left_core_migration.migrate import _record_migration
    converted_path = tmp_path / "conversion/config.yaml"
    converted_path.write_text(yaml.safe_dump(result))
    _record_migration(converted_path.parent, next(row for row in LEFT_CORE if row.plugin == "camofox"))
    assert yaml.safe_load(converted_path.read_text()) == result
    disabled = result.get("agent", {}).get("disabled_toolsets", [])
    if case == "disabled-camofox":
        disabled = disabled + ["camofox"]
    if case == "disabled-vault":
        disabled = disabled + ["browser"]
    enabled = sorted(_get_platform_tools(result, platform, include_default_mcp_servers=False))
    context = delegated_child_context(session_id="synthetic-child") if delegated else nullcontext()
    with context:
        definitions = get_tool_definitions(enabled, disabled, quiet_mode=True, skip_tool_search_assembly=True)
        names = {d["function"]["name"] for d in definitions if d["function"]["name"].startswith("browser_")}
        registered = {entry.name for entry in registry._snapshot_entries() if entry.toolset == "camofox"}
        assert len(registered) == 11
        nav = registered - {"browser_import_cookies"}
        assert len(nav) == 10
        expected = set() if case in {"explicit-exclusion", "off", "disabled-all"} else nav | {"browser_vault"}
        if case == "disabled-camofox":
            expected -= nav
        if case == "disabled-vault":
            expected.discard("browser_vault")
        assert names == expected
        assert not names.intersection({"browser_exec", "browser_cdp", "browser_dialog", "browser_import_cookies"})
        if {"browser_type", "browser_vault"} <= names:
            typed = next(d["function"] for d in definitions if d["function"]["name"] == "browser_type")
            assert "action=list first" in typed["description"]
        browser_definitions = [d for d in definitions if d["function"]["name"] in names]
        assembled = assemble_tool_defs(browser_definitions, config=ToolSearchConfig.from_raw({"enabled": "on" if search else "off", "defer_tools": sorted(nav)}))
        visible = {d["function"]["name"] for d in assembled.tool_defs}
        if not search:
            assert visible == names
        else:
            assert not visible.intersection({"browser_exec", "browser_cdp", "browser_dialog"})
            for name in nav:
                schema = next(entry.schema for entry in registry._snapshot_entries() if entry.name == name)
                parameters = schema.get("parameters", {})
                arguments = {key: {"integer": 1, "number": 1, "boolean": True, "array": [], "object": {}}.get(parameters.get("properties", {}).get(key, {}).get("type"), parameters.get("properties", {}).get(key, {}).get("enum", ["synthetic"])[0]) for key in parameters.get("required", [])}
                error, target = _dispatch_bridge_tool("tool_call", {"name": name, "arguments": arguments}, enabled, disabled)
                assert (target is not None and target[0] == name and error is None) == (name in names)
        if delegated:
            assert is_delegated_child_context()


def test_fresh_default_and_supported_no_browser_config(payload):
    from tools.toolsets import _select_tool_names
    from tools.toolsets import _get_platform_tools
    assert {"browser_exec", "browser_cdp", "browser_dialog", "browser_vault"} <= _select_tool_names(["browser"], [], True)
    assert payload.propose({}, {}, "unchanged") == {}
    for platform in ("cli", "telegram", "discord"):
        assert not any(n.startswith("browser_") for n in _select_tool_names(sorted(_get_platform_tools({"platform_toolsets": {platform: ["file"]}}, platform, include_default_mcp_servers=False)), [], True))


def test_original_plugin_optout_survives_scope_and_payload(payload, tmp_path):
    before = {"platform_toolsets": {"cli": ["browser", "file"]}, "known_plugin_toolsets": {"cli": ["camofox"]}, "_left_core_scoped": ["camofox"]}
    after = migrated_config(before, tmp_path)
    result = payload.propose(before, after, "root-camofox")
    assert "camofox" not in result["platform_toolsets"]["cli"]
    assert "browser" in result["platform_toolsets"]["cli"]


def test_official_backend_refuses_foreign_home_and_plugin_host(official_plugin, tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, _plugin_home_scope
    from hermes_cli.plugins_manifest import parse_manifest_file
    from agent import browser_page_registry
    home, module = official_plugin
    path = home / "plugins/camofox"
    manifest = parse_manifest_file(path / "plugin.yaml", path, "user", "")
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with _plugin_home_scope(foreign):
        assert browser_page_registry.list_providers() == []
        from hermes_cli.plugins_cmd_catalog import browser_page_backend_provenance_error
        assert browser_page_backend_provenance_error(manifest)
        from _migration_official_camofox.camofox_vault import make_page_backend
        assert PluginContext(manifest, PluginManager(scope_key=str(foreign))).register_browser_page_backend(make_page_backend()) is None
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugin_host_wire import PluginHostUnsupported
    remote = RemotePluginContext(None, "camofox", {"manifest": {"name": "camofox"}})
    with pytest.raises(PluginHostUnsupported):
        remote.register_browser_page_backend(make_page_backend())


@pytest.mark.parametrize("index", range(6))
def test_actual_sanitized_home_policy_payloads(payload, official_plugin, tmp_path, index):
    import difflib
    import json
    import hermes_yaml as yaml
    from tools.toolsets import _get_platform_tools
    from tools.schemas import get_tool_definitions
    rows = json.loads((Path(os.environ["MIGRATION_FIXES_INPUTS"]) / "sanitized-homes.json").read_text())
    row = rows[index]
    before = row["sanitized"]
    after = migrated_config(before, tmp_path)
    result = payload.propose(before, after, row["policy"])
    assert payload.propose(before, result, row["policy"]) == result
    for platform in ("cli", "telegram", "discord"):
        enabled = sorted(_get_platform_tools(result, platform, include_default_mcp_servers=False))
        disabled = result.get("agent", {}).get("disabled_toolsets", [])
        definitions = get_tool_definitions(enabled, disabled, quiet_mode=True, skip_tool_search_assembly=True)
        browser_names = {d["function"]["name"] for d in definitions if d["function"]["name"].startswith("browser_")}
        if row["policy"] == "root-camofox":
            assert {"browser_navigate", "browser_type", "browser_vault"} <= browser_names
            assert not {"browser_exec", "browser_cdp", "browser_dialog"} & browser_names
        elif row["policy"] == "browser-off" or (platform in before.get("platform_toolsets", {}) and ("nuhs-buddy" in row["home"] or "darren-doctor" in row["home"])):
            assert not browser_names
    output = Path(os.environ["MIGRATION_FIXES_OUTPUT"]) / ("root" if index == 0 else Path(row["home"]).parent.name)
    output.mkdir(parents=True)
    for name, value in (("before", before), ("upstream-scoped", after), ("proposed", result)):
        (output / (name + ".yaml")).write_text(yaml.safe_dump(value, sort_keys=False))
    old, new = yaml.safe_dump(after, sort_keys=False), yaml.safe_dump(result, sort_keys=False)
    (output / "browser-policy.diff").write_text("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile="upstream-scoped.yaml", tofile="proposed.yaml")))
