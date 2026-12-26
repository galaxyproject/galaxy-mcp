"""Several Galaxies in one session: connect(name=...), and `server` on every other tool.

Each case drives a real client, so what is checked is what a caller sees: the tool list it
is given, the Galaxy that answers a call, and the sentence it gets when it has to choose.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import mcp.types as mt
import pytest
from fastmcp import Client, Context

from galaxy_mcp import server
from galaxy_mcp.client import GalaxyInstance

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / "contract" / "server-selection.json").read_text()
)
# What the contract says never reaches Galaxy, and so never takes server.
OFF_GALAXY_TOOLS = {name: use == "none" for name, use in CONTRACT["tools"]["use"].items()}
US = "https://us.example/"
EU = "https://eu.example/"
REFUSING = "https://refusing.example/"
OPERATOR = "https://operator.example/"


def _galaxy(name: str, calls: list[str]) -> Mock:
    """A Galaxy that says who it is and records what it was asked to do."""

    def create_history(history_name):
        calls.append(f"{name} create_history {history_name}")
        return {"id": f"h-{name}", "name": history_name}

    gi = Mock(spec=GalaxyInstance)
    gi.users = Mock()
    gi.users.get_current_user.return_value = {"id": f"user-{name}", "username": name}
    gi.config = Mock()
    gi.config.get_config.return_value = {"version_major": "26.1"}
    gi.config.get_version.return_value = {"version_major": "26.1"}
    gi.histories = Mock()
    gi.histories.create_history.side_effect = create_history
    return gi


@pytest.fixture
def galaxies(monkeypatch):
    monkeypatch.setattr(server, "auth_provider", None)
    calls: list[str] = []
    refusing = _galaxy("refusing", calls)
    refusing.users.get_current_user.side_effect = Exception("401 Unauthorized")
    by_url = {US: _galaxy("us", calls), EU: _galaxy("eu", calls), REFUSING: refusing}
    with patch.object(server, "GalaxyInstance", side_effect=lambda url, **_: by_url[url]):
        yield calls


def _data(result) -> dict:
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def _properties(tools, name: str) -> list[str]:
    return list(next(tool for tool in tools if tool.name == name).input_schema["properties"])


@pytest.mark.asyncio
async def test_one_connection_is_as_before(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        before = await client.list_tools()
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        assert await client.list_tools() == before
        assert "server" not in _properties(before, "get_user")
        user = _data(await client.call_tool_mcp("get_user", {}))
        assert user["data"]["username"] == "us"
        assert "server" not in user


@pytest.mark.asyncio
async def test_a_named_connection_sits_beside_the_first(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        plain = await client.list_tools()
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        named = _data(
            await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        )
        assert named["data"]["name"] == "eu"
        assert named["data"]["servers"] == ["default", "eu"]

        tools = await client.list_tools()
        assert [tool.name for tool in tools] == [tool.name for tool in plain]
        for tool, was in zip(tools, plain, strict=True):
            extra = [] if tool.name == "connect" or OFF_GALAXY_TOOLS.get(tool.name) else ["server"]
            assert list(tool.input_schema["properties"]) == [
                *was.input_schema["properties"],
                *extra,
            ]
            assert "server" not in tool.input_schema.get("required", [])

        # A read with no server uses the connection made without a name.
        unnamed = _data(await client.call_tool_mcp("get_user", {}))
        assert unnamed == _data(await client.call_tool_mcp("get_user", {"server": "default"}))
        eu = _data(await client.call_tool_mcp("get_user", {"server": "eu"}))
        assert eu["data"]["username"] == "eu"
        assert eu["server"] == "eu"
        assert _data(await client.call_tool_mcp("get_user", {}))["server"] == "default"
        # A null server is no server: the read still uses the default.
        assert (
            _data(await client.call_tool_mcp("get_user", {"server": None}))["server"] == "default"
        )


@pytest.mark.asyncio
async def test_a_write_has_to_name_its_galaxy(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})

        refused = await client.call_tool_mcp("create_history", {"history_name": "x"})
        assert refused.is_error
        assert refused.content[0].text == (
            "Error calling tool 'create_history': Several Galaxies are connected (default, eu). "
            "Pass server to choose one for create_history."
        )
        unknown = await client.call_tool_mcp("get_user", {"server": "au"})
        assert unknown.content[0].text == (
            "Error calling tool 'get_user': Unknown server \"au\". Connected: default, eu."
        )
        assert galaxies == []

        made = _data(
            await client.call_tool_mcp("create_history", {"history_name": "x", "server": "eu"})
        )
        assert made["server"] == "eu"
        assert galaxies == ["eu create_history x"]


@pytest.mark.asyncio
async def test_names_are_checked_and_a_failed_one_leaves_the_rest(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        for name in ("default", "EU", "has space"):
            bad = await client.call_tool_mcp("connect", {"url": EU, "api_key": "k", "name": name})
            assert bad.is_error
            assert "not a usable connection name" in bad.content[0].text
        missing = await client.call_tool_mcp("connect", {"name": "eu"})
        assert "needs the Galaxy's url" in missing.content[0].text
        # None of that touched the connection already made.
        assert _data(await client.call_tool_mcp("get_user", {}))["data"]["username"] == "us"


@pytest.fixture
def nested_tool():
    """An untagged tool that reaches Galaxy only through another tool, as code mode does."""

    async def nested(ctx: Context) -> dict:
        inner = await ctx.fastmcp.call_tool("get_user", {"server": "eu"})
        return {"success": True, "inner": inner.structured_content}

    server.mcp.tool(nested)
    yield
    server.mcp.local_provider.remove_tool("nested")


@pytest.mark.asyncio
async def test_a_tool_that_calls_galaxy_tools_leaves_the_routing_to_them(galaxies, nested_tool):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        assert "server" not in _properties(await client.list_tools(), "nested")
        outer = _data(await client.call_tool_mcp("nested", {}))
        assert "server" not in outer
        assert outer["inner"]["data"]["username"] == "eu"
        assert outer["inner"]["server"] == "eu"


@pytest.mark.asyncio
async def test_a_tool_that_never_reaches_galaxy_takes_no_server(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        assert "server" not in _properties(await client.list_tools(), "search_iwc_workflows")
        refused = await client.call_tool_mcp(
            "search_iwc_workflows", {"query": "rna", "server": "bogus"}
        )
        assert refused.is_error


async def _default_is_gone_but_kept(client, galaxies):
    """With the unnamed connection lost, nothing meant for it may reach a named Galaxy."""
    tools = await client.list_tools()
    assert "server" in _properties(tools, "get_user")
    write = await client.call_tool_mcp("create_history", {"history_name": "x"})
    assert write.is_error
    assert "Pass server to choose one for create_history" in write.content[0].text
    for args in ({}, {"server": "default"}):
        read = await client.call_tool_mcp("get_user", args)
        assert read.is_error
        assert read.content[0].text.startswith(
            f"Error calling tool 'get_user': {CONTRACT['sentences']['not_connected']} "
        )
    eu = _data(await client.call_tool_mcp("get_user", {"server": "eu"}))
    assert eu["server"] == "eu"
    assert galaxies == []


@pytest.mark.asyncio
async def test_a_failed_connect_never_hands_the_default_to_a_named_galaxy(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        failed = await client.call_tool_mcp("connect", {"url": REFUSING, "api_key": "wrong"})
        assert failed.is_error
        await _default_is_gone_but_kept(client, galaxies)


@pytest.mark.asyncio
async def test_an_evicted_default_is_never_handed_to_a_named_galaxy(galaxies, monkeypatch):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        # Another session's connection pushes this one's unnamed connection out.
        monkeypatch.setattr(server, "_MAX_SESSION_CONNECTIONS", 1)
        server._set_session_connection("another-session", url=US, api_key="k", gi=Mock())
        await _default_is_gone_but_kept(client, galaxies)


@pytest.fixture
def answers_without_galaxy():
    """A Galaxy tool that answers without asking for its connection."""

    def answers_without_galaxy() -> dict:
        return {"success": True}

    server.mcp.tool(tags={"core", "read"})(answers_without_galaxy)
    yield
    server.mcp.local_provider.remove_tool("answers_without_galaxy")


@pytest.mark.asyncio
async def test_an_unknown_server_is_refused_before_the_tool_runs(galaxies, answers_without_galaxy):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        refused = await client.call_tool_mcp("answers_without_galaxy", {"server": "bogus"})
        assert refused.is_error
        assert 'Unknown server "bogus". Connected: default, eu.' in refused.content[0].text


@pytest.mark.asyncio
async def test_the_client_hears_of_a_new_tool_list_only_when_it_changes(galaxies):
    changes: list[str] = []

    async def heard(message):
        if isinstance(message, mt.ToolListChangedNotification):
            changes.append("changed")

    async def connect(args):
        await client.call_tool_mcp("connect", args)
        await client.ping()  # lets a notification sent during the call arrive
        return len(changes)

    async with Client(server.mcp, mode="legacy", message_handler=heard) as client:
        await client.list_tools()  # as a client does before it calls anything
        assert await connect({"url": US, "api_key": "k-us"}) == 0
        assert await connect({"url": EU, "api_key": "k-eu", "name": "eu"}) == 1
        assert await connect({"url": US, "api_key": "k-us", "name": "us2"}) == 1
        assert await connect({"url": REFUSING, "api_key": "wrong"}) == 1
        # A failed connect under a name drops that connection: a change once none is left.
        assert await connect({"url": REFUSING, "api_key": "wrong", "name": "us2"}) == 1
        assert await connect({"url": REFUSING, "api_key": "wrong", "name": "eu"}) == 2


@pytest.mark.asyncio
async def test_a_session_whose_named_connections_were_evicted_hears_of_it(galaxies, monkeypatch):
    changes: list[str] = []

    async def heard(message):
        if isinstance(message, mt.ToolListChangedNotification):
            changes.append("changed")

    async with Client(server.mcp, mode="legacy", message_handler=heard) as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        assert "server" in _properties(await client.list_tools(), "get_user")
        heard_so_far = len(changes)
        # Another session's named connection pushes this session's out.
        monkeypatch.setattr(server, "_MAX_SESSION_CONNECTIONS", 1)
        server._set_named_connection("another-session", "x", url=EU, api_key="k", gi=Mock())
        # The next call of any kind tells the client.
        await client.call_tool_mcp("get_user", {})
        await client.ping()
        assert len(changes) == heard_so_far + 1
        assert "server" not in _properties(await client.list_tools(), "get_user")


@pytest.mark.asyncio
async def test_a_session_that_keeps_using_its_named_connection_keeps_it(galaxies, monkeypatch):
    monkeypatch.setattr(server, "_MAX_SESSION_CONNECTIONS", 2)
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        server._set_named_connection("another-session", "x", url=EU, api_key="k", gi=Mock())
        # Used after the other session connected, so the other session is now the older one.
        await client.call_tool_mcp("create_history", {"history_name": "a", "server": "eu"})
        server._set_named_connection("a-third-session", "x", url=EU, api_key="k", gi=Mock())
        result = await client.call_tool_mcp("create_history", {"history_name": "b", "server": "eu"})
        assert not result.is_error
        assert server._get_named_connections("another-session") == {}
    assert galaxies == ["eu create_history a", "eu create_history b"]


@pytest.mark.asyncio
async def test_a_forgotten_session_hears_of_a_connect(galaxies):
    from galaxy_mcp.middleware import ServerSelectionMiddleware

    changes: list[str] = []

    async def heard(message):
        if isinstance(message, mt.ToolListChangedNotification):
            changes.append("changed")

    selection = next(m for m in server.mcp.middleware if isinstance(m, ServerSelectionMiddleware))
    async with Client(server.mcp, mode="legacy", message_handler=heard) as client:
        await client.list_tools()
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.ping()
        assert changes == []
        # Forgotten, as among more sessions than are remembered.
        selection._advertised.clear()
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.ping()
        assert changes == ["changed"]


@pytest.mark.asyncio
async def test_a_name_needs_an_unnamed_connection_beside_it(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        refused = await client.call_tool_mcp(
            "connect", {"url": EU, "api_key": "k-eu", "name": "eu"}
        )
        assert refused.is_error
        assert "connect without a name first" in refused.content[0].text
        assert galaxies == []


def _connections(result) -> list[dict]:
    return _data(result)["data"]["connections"]


@pytest.mark.asyncio
async def test_the_connections_are_listed_without_their_keys(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us-secret"})
        assert _properties(await client.list_tools(), "get_galaxy_connections") == []
        one = await client.call_tool_mcp("get_galaxy_connections", {})
        assert _connections(one) == [
            {"server": "default", "url": US, "default": True, "connected": True}
        ]
        assert "server" not in _data(one)

        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu-secret", "name": "eu"})
        assert _properties(await client.list_tools(), "get_galaxy_connections") == []
        several = await client.call_tool_mcp("get_galaxy_connections", {})
        assert _connections(several) == [
            {"server": "default", "url": US, "default": True, "connected": True},
            {"server": "eu", "url": EU, "default": False, "connected": True},
        ]
        assert "server" not in _data(several)
        assert "secret" not in several.content[0].text
        refused = await client.call_tool_mcp("get_galaxy_connections", {"server": "eu"})
        assert refused.is_error
        assert galaxies == []


@pytest.mark.asyncio
async def test_a_lost_default_is_listed_as_not_connected(galaxies):
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        await client.call_tool_mcp("connect", {"url": REFUSING, "api_key": "wrong"})
        connections = _connections(await client.call_tool_mcp("get_galaxy_connections", {}))
        assert [(c["server"], c["default"], c["connected"]) for c in connections] == [
            ("default", True, False),
            ("eu", False, True),
        ]


@pytest.mark.asyncio
async def test_a_listed_url_carries_no_credentials(galaxies):
    secret_url = "https://someone:hunter2@us.example/?key=abc#frag"
    with patch.object(
        server, "GalaxyInstance", side_effect=lambda url, **_: _galaxy("us", galaxies)
    ):
        async with Client(server.mcp, mode="legacy") as client:
            await client.call_tool_mcp("connect", {"url": secret_url, "api_key": "k"})
            listed = await client.call_tool_mcp("get_galaxy_connections", {})
    assert _connections(listed)[0]["url"] == "https://us.example/"
    for secret in ("someone", "hunter2", "abc", "frag"):
        assert secret not in listed.content[0].text


@pytest.mark.asyncio
async def test_a_lost_default_falls_back_to_the_operators_galaxy(galaxies):
    """As with one connection: the Galaxy the operator configured, never a named one."""
    server.galaxy_state.update(
        {"url": OPERATOR, "api_key": "k-op", "gi": _galaxy("operator", galaxies), "connected": True}
    )
    async with Client(server.mcp, mode="legacy") as client:
        await client.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await client.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        assert (await client.call_tool_mcp("connect", {"url": REFUSING, "api_key": "x"})).is_error

        connections = _connections(await client.call_tool_mcp("get_galaxy_connections", {}))
        assert connections == [
            {"server": "default", "url": OPERATOR, "default": True, "connected": True},
            {"server": "eu", "url": EU, "default": False, "connected": True},
        ]
        assert "k-op" not in json.dumps(connections)
        read = _data(await client.call_tool_mcp("get_user", {}))
        assert (read["data"]["username"], read["server"]) == ("operator", "default")
        refused = await client.call_tool_mcp("create_history", {"history_name": "x"})
        assert "Pass server to choose one for create_history" in refused.content[0].text
        assert galaxies == []
        await client.call_tool_mcp("create_history", {"history_name": "x", "server": "default"})
        assert galaxies == ["operator create_history x"]


@pytest.mark.asyncio
async def test_a_session_lists_only_its_own_connections(galaxies):
    async with Client(server.mcp, mode="legacy") as a, Client(server.mcp, mode="legacy") as b:
        await a.call_tool_mcp("connect", {"url": US, "api_key": "k-us"})
        await a.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu", "name": "eu"})
        await b.call_tool_mcp("connect", {"url": EU, "api_key": "k-eu-b"})

        assert [
            (c["server"], c["url"])
            for c in _connections(await a.call_tool_mcp("get_galaxy_connections", {}))
        ] == [("default", US), ("eu", EU)]
        assert _connections(await b.call_tool_mcp("get_galaxy_connections", {})) == [
            {"server": "default", "url": EU, "default": True, "connected": True}
        ]
        borrowed = await b.call_tool_mcp("create_history", {"history_name": "x", "server": "eu"})
        assert borrowed.content[0].text == (
            "Error calling tool 'create_history': Unknown server \"eu\". Connected: default."
        )
        await a.call_tool_mcp("create_history", {"history_name": "a", "server": "default"})
        await b.call_tool_mcp("create_history", {"history_name": "b", "server": "default"})
        assert galaxies == ["us create_history a", "eu create_history b"]
