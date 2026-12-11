"""GALAXY_MCP_EXCLUDE_TOOLS is checked against the server's tools at startup."""

import pytest

from galaxy_mcp import server


def test_known_names_pass(monkeypatch):
    monkeypatch.setenv("GALAXY_MCP_EXCLUDE_TOOLS", "list_history_ids, get_tool_panel")
    server.check_excluded_tools()


def test_unset_passes(monkeypatch):
    monkeypatch.delenv("GALAXY_MCP_EXCLUDE_TOOLS", raising=False)
    server.check_excluded_tools()


def test_a_misspelled_name_is_refused(monkeypatch):
    monkeypatch.setenv("GALAXY_MCP_EXCLUDE_TOOLS", "list_history_id,get_user")
    with pytest.raises(ValueError, match="names no such tool: list_history_id$"):
        server.check_excluded_tools()
