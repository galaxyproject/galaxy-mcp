"""GALAXY_MCP_EXCLUDE_TOOLS is checked against the server's tools whenever it starts."""

import pytest
from fastmcp import Client

from galaxy_mcp import server


@pytest.mark.asyncio
async def test_known_names_pass():
    await server.check_excluded_tools(server.mcp, {"list_history_ids", "get_tool_panel"})


@pytest.mark.asyncio
async def test_a_misspelled_name_is_refused():
    with pytest.raises(server.ExcludedToolsError, match="names no such tool: list_history_id$"):
        await server.check_excluded_tools(server.mcp, {"list_history_id", "get_user"})


@pytest.mark.asyncio
async def test_an_embedded_server_refuses_to_start(monkeypatch):
    monkeypatch.setattr(server, "_excluded_tools", {"list_history_id"})
    with pytest.raises(RuntimeError, match="names no such tool: list_history_id"):
        async with Client(server.mcp):
            pass


@pytest.mark.asyncio
async def test_a_tool_a_transform_adds_is_known(monkeypatch):
    async def generated(name):
        return object() if name == "search" else None

    monkeypatch.setattr(server.mcp, "get_tool", generated)
    await server.check_excluded_tools(server.mcp, {"search"})
