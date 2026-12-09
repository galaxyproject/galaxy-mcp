"""The server-selection rule, replayed from contract/server-selection.json."""

import json
from pathlib import Path

import pytest

from galaxy_mcp.servers import (
    DEFAULT_SERVER,
    SERVER_PARAMETER,
    ServerSelectionError,
    galaxy_use,
    is_usable_name,
    pick_server,
    server_parameter_description,
    shown_url,
)

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[2] / "contract" / "server-selection.json").read_text()
)


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda case: case["name"])
def test_selection_follows_the_contract(case):
    def pick():
        return pick_server(
            case["connections"],
            tool=case["tool"],
            read_only=case["read_only"],
            server=case["server"],
            default=case["default"],
        )

    if "error" in case["expect"]:
        with pytest.raises(ServerSelectionError) as refused:
            pick()
        assert str(refused.value) == case["expect"]["error"]
    else:
        assert pick() == case["expect"]["server"]


def test_parameter_is_described_in_the_contracts_words():
    parameter = CONTRACT["parameter"]
    assert parameter["name"] == SERVER_PARAMETER

    def fill(template):
        return template.replace("{aliases}", "us, eu").replace("{default}", "us")

    assert server_parameter_description(["us", "eu"]) == fill(parameter["description"])
    assert server_parameter_description(["us", "eu"], "us") == fill(
        parameter["description_with_default"]
    )


def test_a_name_is_a_galaxys_host_or_an_alias_as_the_contract_lists_them():
    names = CONTRACT["names"]
    assert [name for name in names["usable"] if not is_usable_name(name)] == []
    assert [name for name in names["unusable"] if is_usable_name(name)] == []
    # Python's own: the connection made without a name already answers to this one.
    assert not is_usable_name(DEFAULT_SERVER)


@pytest.mark.asyncio
async def test_every_tool_does_with_galaxy_what_the_contract_says():
    from galaxy_mcp import server

    use = CONTRACT["tools"]["use"]
    for tool in await server.mcp.list_tools():
        if tool.name == "connect":
            continue
        assert tool.name in use, tool.name
        assert galaxy_use(tool.name, tool.tags or ()) == use[tool.name], tool.name


@pytest.mark.parametrize(
    "case", CONTRACT["urls"]["cases"], ids=lambda case: case["given"] or "empty"
)
def test_a_galaxy_address_is_shown_as_the_contract_says(case):
    assert shown_url(case["given"]) == case["shown"]
