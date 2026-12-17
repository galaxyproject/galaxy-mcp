"""The checked-in golden envelopes still describe what the tools return.

The files under ``contract/envelopes`` are the contract the TypeScript MCP server and
CLI are held to. They are only worth anything while they say what this server actually
emits, so this regenerates every case and compares. A tool whose envelope changes fails
here first -- before the other language's replay -- with the command to regenerate.
"""

from __future__ import annotations

import unicodedata
from types import SimpleNamespace
from typing import Any

import pytest

from .envelope_fixtures import (
    FIXTURE_ROOT,
    REGENERATE_COMMAND,
    Case,
    _json_body_matcher,
    _same_json,
    build,
    route,
    run_case,
)
from .python_unicode import PINNED_UNICODE_VERSION
from .test_helpers import invoke_workflow_fn

# Goldens whose contents depend on the interpreter's Unicode tables, so they are only
# reproducible on the pinned Unicode edition (see tests/python_unicode.py). Python 3.14
# carries Unicode 16.0, where U+A7CB is a letter, so these cases differ there.
UNICODE_DEPENDENT = frozenset(
    {
        "recommend_iwc_workflows/letter_added_after_unicode_15.json",
        "search_tools_by_name/sigma_after_a_letter_assigned_after_unicode_15.json",
    }
)


@pytest.fixture(scope="module")
def generated() -> dict[str, str]:
    return build()


def _stale(generated: dict[str, str], names: Any) -> list[str]:
    return [
        name
        for name in sorted(names)
        if (FIXTURE_ROOT / name).exists()
        and (FIXTURE_ROOT / name).read_text(encoding="utf-8") != generated[name]
    ]


def test_every_case_is_written_down(generated: dict[str, str]) -> None:
    missing = sorted(name for name in generated if not (FIXTURE_ROOT / name).exists())
    assert not missing, (
        f"no golden file for {', '.join(missing)}; run `{REGENERATE_COMMAND}` from python/"
    )


def test_nothing_stale_is_left_behind(generated: dict[str, str]) -> None:
    on_disk = {path.relative_to(FIXTURE_ROOT).as_posix() for path in FIXTURE_ROOT.rglob("*.json")}
    extra = sorted(on_disk - set(generated))
    assert not extra, (
        f"{', '.join(extra)} belongs to no case any more; run `{REGENERATE_COMMAND}` from python/"
    )


def test_the_unicode_dependent_cases_exist(generated: dict[str, str]) -> None:
    # A renamed or removed case must not leave a dead entry that exempts nothing.
    unknown = sorted(UNICODE_DEPENDENT - set(generated))
    assert not unknown, f"UNICODE_DEPENDENT names no case: {', '.join(unknown)}"


def test_the_envelopes_still_match(generated: dict[str, str]) -> None:
    stale = _stale(generated, set(generated) - UNICODE_DEPENDENT)
    assert not stale, (
        f"{', '.join(stale)} no longer match what the server returns; run "
        f"`{REGENERATE_COMMAND}` from python/ and review the diff -- the "
        "TypeScript surfaces are compared against these files"
    )


def test_the_unicode_dependent_envelopes_still_match(generated: dict[str, str]) -> None:
    if unicodedata.unidata_version != PINNED_UNICODE_VERSION:
        pytest.skip(
            f"these goldens are written for Unicode {PINNED_UNICODE_VERSION}; this "
            f"interpreter carries {unicodedata.unidata_version}"
        )
    stale = _stale(generated, UNICODE_DEPENDENT)
    assert not stale, (
        f"{', '.join(stale)} no longer match what the server returns; run "
        f"`{REGENERATE_COMMAND}` from python/ and review the diff -- the "
        "TypeScript surfaces are compared against these files"
    )


# The body matcher is what makes a json_body route prove an argument reached a write, so
# it has to be shown to refuse things, not just to let the goldens through.
@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        (1, 1, True),
        (1, 1.0, True),  # one JSON number, as JavaScript sees it
        (True, 1, False),
        (1, True, False),
        (False, 0, False),
        (None, 0, False),
        ({"a": [1, {"b": True}]}, {"a": [1, {"b": True}]}, True),
        ({"a": [1, {"b": True}]}, {"a": [1, {"b": 1}]}, False),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([1, 2], [1], False),
    ],
)
def test_same_json_compares_the_way_the_ts_replay_does(a: Any, b: Any, same: bool) -> None:
    assert _same_json(a, b) is same


@pytest.mark.parametrize(
    ("body", "matches"),
    [
        (b'{"version": 1, "inputs": {}}', True),
        (b'{"inputs": {}}', False),
        (b'{"version": 2}', False),
        (b'{"version": true}', False),
        (b"not json", False),
        (b"[1]", False),
        (None, False),
    ],
)
def test_json_body_matcher_refuses_a_body_without_the_value(
    body: bytes | None, matches: bool
) -> None:
    ok, _reason = _json_body_matcher({"version": 1})(SimpleNamespace(body=body))
    assert ok is matches


@pytest.mark.parametrize("version", [None, True])
def test_a_json_body_route_does_not_answer_a_post_without_the_value(
    version: bool | None,
) -> None:
    # with_version's table, called without the version and with a bool standing in for
    # it: if the matcher were not wired into run_case, both would succeed.
    case = Case(
        tool="invoke_workflow",
        name="with_version_missing",
        note="",
        input={},
        call=lambda: invoke_workflow_fn("wf000001", history_id="h0000", version=version),
        routes=[
            route(
                "/api/workflows/wf000001/invocations",
                {"id": "inv00002"},
                method="POST",
                json_body={"version": 1},
            )
        ],
    )
    with pytest.raises(ValueError, match="Invoke workflow failed"):
        run_case(case)
