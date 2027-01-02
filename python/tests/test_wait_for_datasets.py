"""wait_for_datasets: one bounded wait on the datasets of a history."""

import asyncio
from urllib.parse import parse_qs, urlsplit

import pytest
import responses
from bioblend.galaxy import GalaxyInstance

from galaxy_mcp import server
from galaxy_mcp.server import galaxy_state
from tests.test_helpers import wait_for_datasets_fn

BASE = "http://localhost:8080"
HISTORY = "0123456789abcdef"
CONTENTS = f"{BASE}/api/histories/{HISTORY}/contents"
A = "aaaaaaaaaaaaaaaa"
B = "bbbbbbbbbbbbbbbb"


@pytest.fixture(autouse=True)
def connected(monkeypatch):
    monkeypatch.setattr(server, "_WAIT_POLL_SECONDS", 0.01)
    galaxy_state["connected"] = True
    galaxy_state["gi"] = GalaxyInstance(url=BASE, key="test_key")
    yield
    galaxy_state["connected"] = False
    galaxy_state["gi"] = None


def row(dataset_id, state, hid=1):
    return {"id": dataset_id, "hid": hid, "name": f"{hid}.txt", "state": state}


def answers(*pages):
    for page in pages:
        responses.add(responses.GET, CONTENTS, json=page)


def filters():
    """Each request's last filter: which datasets it asked for."""
    queries = [parse_qs(urlsplit(call.request.url).query) for call in responses.calls]
    return [(query["q"][-1], query["qv"][-1]) for query in queries]


def wait(**kwargs):
    return asyncio.run(wait_for_datasets_fn(HISTORY, **kwargs))


@responses.activate
def test_waits_until_the_named_datasets_finish():
    answers([row(A, "running"), row(B, "ok", 2)], [row(A, "ok"), row(B, "ok", 2)])

    result = wait(dataset_ids=[A, B])

    assert result.data == {
        "done": True,
        "datasets": [row(A, "ok"), row(B, "ok", 2)],
        "missing": [],
    }
    assert result.message == "2 of 2 datasets are ready."
    assert filters() == [("type_id-in", f"dataset-{A},dataset-{B}")] * 2


@responses.activate
def test_without_ids_waits_for_those_processing_when_it_began():
    answers([row(A, "queued")], [row(A, "running")], [row(A, "ok")])

    assert wait().data["done"] is True
    assert filters() == [
        ("state-in", "new,upload,queued,running,setting_metadata"),
        ("type_id-in", f"dataset-{A}"),
        ("type_id-in", f"dataset-{A}"),
    ]


@responses.activate
def test_says_to_call_again_when_time_runs_out(monkeypatch):
    monkeypatch.setattr(server, "_WAIT_POLL_SECONDS", 3)
    answers([row(A, "running")])

    result = wait(dataset_ids=[A, B], timeout_seconds=1)

    assert result.data["done"] is False
    assert result.data["missing"] == [B]
    assert result.message == (
        "1 of 2 datasets are still processing. Deleted or not in this history: 1. "
        "Call wait_for_datasets again, with the ids in data.datasets as dataset_ids, to keep "
        "waiting."
    )
    assert len(responses.calls) == 1


@responses.activate
def test_is_not_done_while_more_than_50_were_processing():
    page = [row(f"{n:016x}", "running", n) for n in range(1, 52)]
    answers(page, [{**dataset, "state": "ok"} for dataset in page[:50]])

    result = wait()

    assert result.data["done"] is False
    assert result.message.startswith(
        "50 of 50 datasets are ready, and others may still be processing"
    )


@pytest.mark.parametrize("state", ["error", "paused", "empty", "deferred", "discarded"])
@responses.activate
def test_does_not_wait_for_a_dataset_that_will_not_change(state):
    answers([row(A, state)])

    result = wait(dataset_ids=[A])

    assert result.data["done"] is True
    assert result.message.startswith("0 of 1 datasets are ready. The rest will not change")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"timeout_seconds": 0}, "timeout_seconds must be 1 to 45"),
        ({"timeout_seconds": 46}, "timeout_seconds must be 1 to 45"),
        ({"dataset_ids": []}, "dataset_ids takes 1 to 50 ids"),
        ({"dataset_ids": [A] * 51}, "dataset_ids takes 1 to 50 ids"),
        ({"dataset_ids": ["reads.fastq"]}, "'reads.fastq' is not a Galaxy id"),
    ],
)
@responses.activate
def test_refuses_what_it_cannot_send(kwargs, message):
    with pytest.raises(ValueError, match=message):
        wait(**kwargs)
    assert not responses.calls
