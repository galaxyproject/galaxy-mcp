"""wait_for_datasets: a bounded wait on a history's datasets, which only reads."""

import asyncio
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import anyio
import pytest
import requests
import responses
from bioblend.galaxy import GalaxyInstance

from galaxy_mcp import server
from galaxy_mcp.server import galaxy_state
from tests.test_helpers import wait_for_datasets_fn

BASE = "http://localhost:8080"
HISTORY = "0123456789abcdef"
CONTENTS = f"{BASE}/api/histories/{HISTORY}/contents"


@pytest.fixture(autouse=True)
def connected():
    galaxy_state["connected"] = True
    galaxy_state["gi"] = GalaxyInstance(url=BASE, key="test_key")
    galaxy_state["url"] = f"{BASE}/"
    galaxy_state["api_key"] = "test_key"
    yield
    galaxy_state["connected"] = False
    galaxy_state["gi"] = None


def wait(*args, **kwargs):
    return asyncio.run(wait_for_datasets_fn(*args, **kwargs))


@pytest.fixture
def clock(monkeypatch):
    """A clock that only moves when the tool sleeps."""
    now = [100.0]
    slept = []
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])

    async def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(server.anyio, "sleep", sleep)
    return slept


def dataset(dataset_id, hid, state):
    return {"id": dataset_id, "hid": hid, "name": f"data {hid}", "state": state, "accessible": True}


def contents(*rows, status=200):
    responses.add(responses.GET, CONTENTS, json=list(rows), status=status)


@responses.activate
def test_waits_until_what_was_processing_is_done(clock):
    contents(dataset("d1", 1, "ok"), dataset("d2", 2, "running"))
    contents(dataset("d1", 1, "ok"), dataset("d2", 2, "running"), dataset("d3", 3, "queued"))
    contents(dataset("d1", 1, "ok"), dataset("d2", 2, "ok"), dataset("d3", 3, "queued"))

    result = wait(HISTORY)

    # d3 arrived after the call began, so it does not extend the wait.
    assert result.data == {
        "done": True,
        "ready": 1,
        "processing": 0,
        "failed": 0,
        "empty": 0,
        "deferred": 0,
        "missing": [],
        "waited_seconds": 6,
        "items": [],
    }
    assert result.message == "Nothing that was processing when this call began is still processing."
    assert clock == [3, 3]
    query = responses.calls[0].request.url
    for part in ("v=dev", "q=deleted&q=history_content_type", "qv=false&qv=dataset"):
        assert part in query
    # Later reads ask for what was processing, by id.
    assert [call.request.params["qv"] for call in responses.calls[1:]] == ["dataset-d2"] * 2


@responses.activate
def test_keeps_one_galaxy_for_the_whole_wait(monkeypatch, clock):
    contents(dataset("d1", 1, "running"))
    contents(dataset("d1", 1, "ok"))

    async def sleep(seconds):
        clock.append(seconds)
        # The session reconnects elsewhere while the wait sleeps.
        galaxy_state["gi"] = GalaxyInstance(url="https://elsewhere.example", key="other")

    monkeypatch.setattr(server.anyio, "sleep", sleep)
    result = wait(HISTORY, timeout_seconds=5)

    assert result.data["done"] is True
    assert all(call.request.url.startswith(BASE) for call in responses.calls)


def slow_page(request):
    time.sleep(1.5)
    return 200, {}, json.dumps([dataset("d1", 1, "ok")])


# The slow reads below are left behind and finish after the test: each test has its own
# mock, so they are not counted in the next test's calls.


def test_a_first_read_that_outlasts_the_timeout_is_unconfirmed():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add_callback(responses.GET, CONTENTS, callback=slow_page)
        started = time.monotonic()

        with pytest.raises(ValueError, match="did not answer for every dataset within 1s"):
            wait(HISTORY, timeout_seconds=1)
        assert time.monotonic() - started < 1.4


def test_a_read_still_out_at_the_timeout_leaves_the_last_one(monkeypatch):
    monkeypatch.setattr(server, "_WAIT_POLL_SECONDS", 0.1)
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add(responses.GET, CONTENTS, json=[dataset("d1", 1, "running")])
        mock.add_callback(responses.GET, CONTENTS, callback=slow_page)

        result = wait(HISTORY, timeout_seconds=1)

        assert result.data["done"] is False
        assert result.data["waited_seconds"] == 1


def test_a_read_still_out_does_not_hold_up_another_galaxy_call():
    gi = server._make_thread_safe(GalaxyInstance(url=BASE, key="test_key"))
    galaxy_state["gi"] = gi
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add_callback(responses.GET, CONTENTS, callback=slow_page)
        mock.add(responses.GET, f"{BASE}/api/version", json={"version_major": "26.0"})

        with pytest.raises(ValueError, match="did not answer"):
            wait(HISTORY, timeout_seconds=1)
        # The read is still out for another half second; the next call does not wait on it.
        started = time.monotonic()
        gi.make_get_request(f"{BASE}/api/version")
        assert time.monotonic() - started < 0.3


@responses.activate
def test_no_read_is_sent_after_the_deadline(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(server.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(server, "_WAIT_POLL_SECONDS", 0.05)

    def first_read(request):
        now[0] += 0.9
        return 200, {}, json.dumps([dataset("d1", 1, "running")])

    async def sleep(seconds):
        now[0] += 0.2

    monkeypatch.setattr(server.anyio, "sleep", sleep)
    responses.add_callback(responses.GET, CONTENTS, callback=first_read)

    result = wait(HISTORY, timeout_seconds=1)

    assert result.data["done"] is False
    assert result.data["waited_seconds"] == 1
    assert len(responses.calls) == 1


@responses.activate
def test_a_cancelled_wait_asks_nothing_more():
    contents(dataset("d1", 1, "running"))

    async def cancelled_while_it_sleeps():
        with anyio.move_on_after(0.2):
            await wait_for_datasets_fn(HISTORY)

    started = time.monotonic()
    asyncio.run(cancelled_while_it_sleeps())

    assert time.monotonic() - started < 1
    assert len(responses.calls) == 1


@responses.activate
def test_reads_through_the_client_lock_wrapper():
    galaxy_state["gi"] = server._make_thread_safe(GalaxyInstance(url=BASE, key="test_key"))
    contents(dataset("d1", 1, "ok"))

    assert wait(HISTORY, timeout_seconds=5).data["done"] is True
    # The request times out with the wait.
    assert 0 < responses.calls[0].request.req_kwargs["timeout"] <= 5


@responses.activate
def test_a_read_that_waits_on_the_client_lock_past_the_timeout_is_not_sent():
    galaxy_state["gi"] = server._make_thread_safe(GalaxyInstance(url=BASE, key="test_key"))
    contents(dataset("d1", 1, "ok"))
    started = time.monotonic()

    with server._gi_lock, pytest.raises(ValueError, match="did not answer"):
        wait(HISTORY, timeout_seconds=1)
    assert time.monotonic() - started < 1.4
    # Nor once the lock is free.
    time.sleep(0.3)
    assert len(responses.calls) == 0


class WatchedLock:
    """The client lock, counting the threads waiting on it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiting = 0

    def acquire(self, blocking=True, timeout=-1):
        self.waiting += 1
        try:
            return self.lock.acquire(blocking, timeout)
        finally:
            self.waiting -= 1

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()

    def __exit__(self, *exc):
        self.release()


@responses.activate
def test_a_client_lock_held_past_the_deadline_leaves_no_thread_waiting(monkeypatch):
    lock = WatchedLock()
    monkeypatch.setattr(server, "_gi_lock", lock)
    contents(dataset("d1", 1, "ok"))

    with lock:
        with pytest.raises(ValueError, match="did not answer"):
            wait(HISTORY, timeout_seconds=1)
        time.sleep(0.2)
        assert lock.waiting == 0
    assert len(responses.calls) == 0


@responses.activate
def test_a_wait_cancelled_while_it_waits_for_the_client_lock_sends_nothing():
    galaxy_state["gi"] = server._make_thread_safe(GalaxyInstance(url=BASE, key="test_key"))
    contents(dataset("d1", 1, "ok"))

    async def cancelled_while_it_waits():
        with anyio.move_on_after(0.2):
            await wait_for_datasets_fn(HISTORY)

    with server._gi_lock:
        asyncio.run(cancelled_while_it_waits())
    # The read left behind now gets the lock, and must not send.
    time.sleep(0.3)
    assert len(responses.calls) == 0


@responses.activate
def test_stops_at_the_timeout_and_says_to_call_again(clock):
    contents(dataset("d1", 1, "running"))

    result = wait(HISTORY, timeout_seconds=7)

    assert result.data["done"] is False
    assert result.data["waited_seconds"] == 6
    assert result.data["items"] == [{"id": "d1", "hid": 1, "name": "data 1", "state": "running"}]
    assert result.message.startswith("1 dataset(s) still processing after 6s.")
    assert "Call wait_for_datasets again" in result.message


@responses.activate
def test_named_ids_report_failed_and_missing_ones(clock):
    contents(dataset("d1", 1, "ok"), dataset("d2", 2, "error"), dataset("d3", 3, "deferred"))

    result = wait(HISTORY, dataset_ids=["d1", "d2", "d3", "d9"])

    assert result.data["ready"] == 1
    assert result.data["failed"] == 1
    assert result.data["missing"] == ["d9"]
    assert [item["id"] for item in result.data["items"]] == ["d2", "d3"]
    assert result.message == (
        "Nothing is still processing, but 1 dataset(s) failed, are paused or were discarded. "
        "1 dataset(s) are deferred and not ready. Their states are in items. 1 requested "
        "id(s) were not found in this history, or are not accessible to you. Inspect them with "
        "get_job_details before continuing."
    )
    assert clock == []


@responses.activate
def test_reads_past_the_first_page_of_a_long_history(clock):
    contents(*(dataset(f"e{k}", 2000 - k, "ok") for k in range(1000)))
    contents(dataset("old", 2, "running"))

    result = wait(HISTORY, timeout_seconds=1)

    assert result.data["done"] is False
    assert result.data["processing"] == 1
    # The second page is the hids at or below the lowest of the first.
    assert "offset" not in responses.calls[0].request.params
    second = parse_qs(urlsplit(responses.calls[1].request.url).query)
    assert second["q"][-1] == "hid-le"
    assert second["qv"][-1] == "1001"


@responses.activate
def test_a_dataset_deleted_between_pages_moves_nothing_over_the_boundary(clock):
    # A history of 1001 datasets, only the oldest running; the newest is deleted after the
    # first page is read. Paging by offset would then skip the running one.
    rows = [dataset(f"e{hid}", hid, "running" if hid == 1 else "ok") for hid in range(1001, 0, -1)]

    def galaxy(request):
        query = parse_qs(urlsplit(request.url).query)
        shown = rows
        if "hid-le" in query["q"]:
            below = int(query["qv"][query["q"].index("hid-le")])
            shown = [row for row in shown if row["hid"] <= below]
        start = int(query.get("offset", ["0"])[0])
        page = shown[start : start + int(query["limit"][0])]
        if not responses.calls[:-1]:
            del rows[0]
        return 200, {}, json.dumps(page)

    responses.add_callback(responses.GET, CONTENTS, callback=galaxy)

    result = wait(HISTORY, timeout_seconds=1)

    assert result.data["processing"] == 1
    assert result.data["items"] == [{"id": "e1", "hid": 1, "name": "data 1", "state": "running"}]


@responses.activate
def test_a_dataset_without_a_hid_does_not_end_the_paging(clock):
    # Galaxy answers a null hid as -1; the next page starts at the lowest real hid.
    contents(dataset("n", -1, "ok"), *(dataset(f"e{hid}", hid, "ok") for hid in range(1000, 1, -1)))
    contents(dataset("e2", 2, "ok"), dataset("e1", 1, "running"))

    result = wait(HISTORY, timeout_seconds=1)

    assert result.data["processing"] == 1
    second = parse_qs(urlsplit(responses.calls[1].request.url).query)
    assert second["qv"][-1] == "2"


@responses.activate
def test_pages_that_cannot_be_followed_by_hid_leave_the_states_unconfirmed(clock):
    # A thousand rows on one hid: the next page would start where this one did.
    contents(*(dataset(f"e{k}", 5, "ok") for k in range(1000)))

    with pytest.raises(ValueError, match="cannot be followed by hid.*states are unconfirmed"):
        wait(HISTORY)


@responses.activate
def test_reads_named_datasets_alone_by_id(clock):
    contents(dataset("e0", 2, "ok"), dataset("e1", 1, "ok"))

    result = wait(HISTORY, dataset_ids=["e0", "e1"])

    assert result.data["ready"] == 2
    assert len(responses.calls) == 1
    assert responses.calls[0].request.params == {
        "v": "dev",
        "q": "type_id-in",
        "qv": "dataset-e0,dataset-e1",
        "keys": "id,hid,name,state,deleted,accessible",
    }


@responses.activate
def test_reads_many_named_datasets_fifty_ids_at_a_time(clock):
    ids = [f"{k:032x}" for k in range(120)]
    contents()

    wait(HISTORY, dataset_ids=ids)

    assert [len(call.request.params["qv"].split(",")) for call in responses.calls] == [50, 50, 20]


@responses.activate
def test_a_discarded_dataset_is_not_ready(clock):
    contents(dataset("d1", 1, "discarded"))

    result = wait(HISTORY, dataset_ids=["d1"])

    assert result.data["done"] is True
    assert result.data["failed"] == 1
    assert result.data["ready"] == 0


@responses.activate
def test_an_empty_dataset_is_finished_but_empty(clock):
    contents(dataset("d1", 1, "empty"), dataset("d2", 2, "ok"))

    result = wait(HISTORY, dataset_ids=["d1", "d2"])

    assert result.data["done"] is True
    assert (result.data["ready"], result.data["empty"], result.data["deferred"]) == (1, 1, 0)
    assert result.message == (
        "Nothing is still processing. 1 dataset(s) finished but are empty. Their states are in "
        "items."
    )


@responses.activate
def test_says_when_items_hold_only_the_first_states(clock):
    contents(*(dataset(f"d{k}", k, "deferred") for k in range(1, 51)), dataset("e1", 51, "empty"))

    result = wait(HISTORY, dataset_ids=[*(f"d{k}" for k in range(1, 51)), "e1"])

    assert len(result.data["items"]) == 50
    assert "Their states are in items, the first 50 of 51." in result.message


@responses.activate
def test_a_deferred_dataset_is_not_ready(clock):
    contents(dataset("d1", 1, "deferred"))

    result = wait(HISTORY, dataset_ids=["d1"])

    assert result.data["done"] is True
    assert (result.data["ready"], result.data["deferred"]) == (0, 1)
    assert "1 dataset(s) are deferred and not ready" in result.message


@responses.activate
def test_a_state_galaxy_adds_later_is_still_processing(clock):
    contents(dataset("d1", 1, "some_new_state"))

    result = wait(HISTORY, dataset_ids=["d1"], timeout_seconds=1)

    assert result.data["processing"] == 1


@responses.activate
def test_all_named_ready(clock):
    contents(dataset("d1", 1, "ok"))

    assert (
        # One dataset, named twice and in either case.
        wait(HISTORY, dataset_ids=["D1", "d1"]).message == "All 1 dataset(s) are ready."
    )


@responses.activate
def test_a_dataset_the_caller_cannot_access_is_not_ready(clock):
    # Galaxy's inaccessible view: the state is there, the data is not the caller's to use.
    contents(dataset("d1", 1, "ok"), {**dataset("d2", 2, "ok"), "accessible": False})

    result = wait(HISTORY, dataset_ids=["d1", "d2"])

    assert result.data["ready"] == 1
    assert result.data["missing"] == ["d2"]
    assert result.message.endswith(
        "1 requested id(s) were not found in this history, or are not accessible to you."
    )


@responses.activate
def test_a_dataset_the_caller_cannot_access_is_not_waited_for(clock):
    contents(dataset("d1", 1, "ok"), {**dataset("d2", 2, "running"), "accessible": False})

    assert wait(HISTORY).data["processing"] == 0


@pytest.mark.parametrize("status", [400, 404])
@responses.activate
def test_a_history_galaxy_does_not_have(status, clock):
    contents(status=status)

    with pytest.raises(ValueError, match=f"Galaxy has no history with id '{HISTORY}'"):
        wait(HISTORY)


@responses.activate
def test_a_400_with_named_ids_names_both_ids(clock):
    contents(status=400)

    with pytest.raises(ValueError, match="^Galaxy could not decode history_id .* or one of"):
        wait(HISTORY, dataset_ids=["d1"])


@responses.activate
def test_a_read_that_fails_leaves_the_states_unconfirmed(clock):
    contents(status=502)

    with pytest.raises(ValueError, match="failed: .*502.*states are unconfirmed"):
        wait(HISTORY)


@pytest.mark.parametrize(
    ("kwargs", "reply", "message"),
    [
        ({}, {"json": {"err_msg": "Uncaught exception", "err_code": 0}}, "failed: Uncaught exc"),
        (
            {"dataset_ids": ["d1"]},
            {"json": {"err_msg": "Uncaught exception", "err_code": 0}},
            "failed: Uncaught exc",
        ),
        ({}, {"json": {"d1": "ok"}}, "is not a list of them"),
        ({}, {"body": "<html>Bad gateway</html>"}, "GET: invalid JSON"),
    ],
)
@responses.activate
def test_a_reply_that_is_not_datasets_leaves_the_states_unconfirmed(kwargs, reply, message, clock):
    responses.add(responses.GET, CONTENTS, status=200, **reply)

    with pytest.raises(ValueError, match=f"{message}.*states are unconfirmed; call wait_for"):
        wait(HISTORY, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"timeout_seconds": 0}, "timeout_seconds must be 1 to 45; 0 was given"),
        ({"timeout_seconds": 46}, "timeout_seconds must be 1 to 45; 46 was given"),
        ({"dataset_ids": []}, "dataset_ids takes 1 to 200 ids; 0 were given"),
        ({"dataset_ids": ["d"] * 201}, "dataset_ids takes 1 to 200 ids; 201 were given"),
        ({"dataset_ids": ["7"]}, "'7' looks like a history item number"),
    ],
)
def test_refused_before_anything_is_sent(kwargs, message):
    with pytest.raises(ValueError, match=message):
        wait(HISTORY, **kwargs)


def test_a_history_id_that_is_not_an_id():
    with pytest.raises(ValueError, match="'my history' is not a Galaxy id"):
        wait("my history")


@responses.activate
def test_a_read_that_never_completes_is_worded_as_bioblend_words_it():
    responses.add(responses.GET, CONTENTS, body=requests.exceptions.ConnectionError("refused"))

    with pytest.raises(ValueError) as failure:
        wait(HISTORY, timeout_seconds=1)

    assert str(failure.value) == (
        "Wait for datasets failed: refused, 0 attempts left: . Their states are unconfirmed; "
        "call wait_for_datasets again."
    )
