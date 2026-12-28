"""Keep a plugin browser's core vault without exposing native CDP execution."""
from tools.toolsets import _select_tool_names
from tools.toolsets import resolve_toolset


def test_native_control_exclusion_preserves_vault():
    selected = _select_tool_names(["browser"], ["browser_control"], True)
    assert selected == {"browser_vault"}
    assert set(resolve_toolset("browser_control")) == {"browser_exec", "browser_cdp", "browser_dialog"}
