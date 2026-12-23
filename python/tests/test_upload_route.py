"""Where a Galaxy's uploads go, replayed from contract/upload-route.json."""

import json
from pathlib import Path

import pytest

from galaxy_mcp.tus_upload import upload_route

CONTRACT = Path(__file__).resolve().parents[2] / "contract" / "upload-route.json"


@pytest.mark.parametrize("case", json.loads(CONTRACT.read_text(encoding="utf-8"))["cases"])
def test_upload_route_matches_the_contract(case):
    assert upload_route(case["galaxy_url"]) == (case["origin"], case["prefix"])
