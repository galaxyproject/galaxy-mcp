"""The server-selection rule, replayed from the contract the TypeScript server also replays."""

import json
from pathlib import Path

import pytest

from galaxy_mcp.servers import (
    SERVER_PARAMETER,
    ServerSelectionError,
    pick_server,
    server_parameter_description,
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
