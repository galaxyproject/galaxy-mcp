"""get_run_status: one read of a run you started, added up to one state."""

import pytest
import responses
from bioblend.galaxy import GalaxyInstance

from galaxy_mcp import server
from galaxy_mcp.server import galaxy_state
from tests.test_helpers import get_run_status_fn

BASE = "http://localhost:8080"
INVOCATION = "0123456789abcdef"
JOB_A = "aaaaaaaaaaaaaaaa"
JOB_B = "bbbbbbbbbbbbbbbb"


@pytest.fixture(autouse=True)
def connected():
    galaxy_state["connected"] = True
    galaxy_state["gi"] = GalaxyInstance(url=BASE, key="test_key")
    galaxy_state["url"] = f"{BASE}/"
    galaxy_state["api_key"] = "test_key"
    yield
    galaxy_state["connected"] = False
    galaxy_state["gi"] = None


def job(job_id, state, **extra):
    return {"id": job_id, "state": state, "tool_id": "cat1", "history_id": "h0001", **extra}


def add(path, body=None, status=200, **kwargs):
    responses.add(responses.GET, f"{BASE}/api/{path}", json=body, status=status, **kwargs)


class TestToolRunByJobs:
    @responses.activate
    def test_adds_the_jobs_up_and_lists_their_outputs_once(self):
        # Two jobs of one mapped run: each its own dataset, both in the same collection.
        collection = {"out_file1": {"id": "c1", "src": "hdca"}}
        add(
            f"jobs/{JOB_A}",
            job(
                JOB_A,
                "ok",
                outputs={"out_file1": {"id": "d1", "src": "hda"}},
                output_collections=collection,
            ),
        )
        add(
            f"jobs/{JOB_B}",
            job(
                JOB_B,
                "running",
                outputs={"out_file1": {"id": "d2", "src": "hda"}},
                output_collections=collection,
            ),
        )
        add("tools/cat1", {"id": "cat1", "name": "Concatenate datasets"})

        result = get_run_status_fn(job_ids=[JOB_A, JOB_B])

        assert result.data == {
            "kind": "tool",
            "id": None,
            "name": "Concatenate datasets",
            "state": "running",
            "history_id": "h0001",
            "job_counts": {
                "completed": 1,
                "failed": 0,
                "running": 1,
                "queued": 0,
                "other": 0,
                "total": 2,
            },
            "job_ids": [JOB_A, JOB_B],
            "outputs": [
                {"name": "out_file1", "id": "d1", "src": "hda"},
                {"name": "out_file1", "id": "c1", "src": "hdca"},
                {"name": "out_file1", "id": "d2", "src": "hda"},
            ],
            "reason": None,
        }
        assert result.message.startswith("The run is in progress.")

    @responses.activate
    def test_a_library_output_keeps_its_src(self):
        add(f"jobs/{JOB_A}", job(JOB_A, "ok", outputs={"out": {"id": "l1", "src": "ldda"}}))

        outputs = get_run_status_fn(job_ids=[JOB_A]).data["outputs"]

        assert outputs == [{"name": "out", "id": "l1", "src": "ldda"}]

    @responses.activate
    def test_reads_the_tool_name_once(self):
        add(f"jobs/{JOB_A}", job(JOB_A, "running"))
        add("tools/cat1", {"name": "Concatenate datasets"})

        for _ in range(3):
            assert get_run_status_fn(job_ids=[JOB_A]).data["name"] == "Concatenate datasets"

        assert sum("/api/tools/" in call.request.url for call in responses.calls) == 1

    @responses.activate
    def test_answers_with_every_job_so_a_second_check_reads_them_all(self):
        ids = [f"{n:016x}" for n in range(1, 22)]
        for job_id in ids:
            add(f"jobs/{job_id}", job(job_id, "ok"))

        assert get_run_status_fn(job_ids=ids).data["job_ids"] == ids

    @responses.activate
    def test_a_failure_among_many_jobs_is_the_first_asked(self):
        ids = [f"{n:016x}" for n in range(1, 13)]
        for job_id in ids:
            add(f"jobs/{job_id}", job(job_id, "ok"))
        responses.replace(responses.GET, f"{BASE}/api/jobs/{ids[3]}", json={}, status=404)
        responses.replace(responses.GET, f"{BASE}/api/jobs/{ids[9]}", json={}, status=500)

        with pytest.raises(ValueError, match=ids[3]):
            get_run_status_fn(job_ids=ids)

    @responses.activate
    def test_a_failed_job_says_why_from_its_record(self):
        add(f"jobs/{JOB_A}", job(JOB_A, "error", exit_code=1))
        add("tools/cat1", status=500)

        # A job named twice is one job.
        result = get_run_status_fn(job_ids=[JOB_A, JOB_A])

        assert result.data["state"] == "failed"
        assert result.data["job_counts"]["total"] == 1
        assert result.data["job_ids"] == [JOB_A]
        assert result.data["reason"] == "A job exited with code 1."
        # A tool that will not give its name leaves the state as read.
        assert result.data["name"] == "Tool run"

    @responses.activate
    def test_a_failed_job_without_an_exit_code_gives_no_reason(self):
        add(f"jobs/{JOB_A}", job(JOB_A, "error", exit_code=None))
        add("tools/cat1", {"name": "Concatenate datasets"})

        result = get_run_status_fn(job_ids=[JOB_A])

        assert result.data["state"] == "failed"
        assert result.data["reason"] is None

    @pytest.mark.parametrize(
        ("states", "expected"),
        [
            (["ok", "ok"], "completed"),
            (["queued", "ok"], "queued"),
            (["finishing", "ok"], "running"),
            (["deleted", "ok"], "cancelled"),
            (["deleting", "ok"], "cancelled"),
            (["deleted", "error"], "failed"),
            (["error", "running"], "failing"),
            (["stopped", "ok"], "cancelled"),
            (["skipped"], "empty"),
            (["paused"], "paused"),
            (["error", "paused"], "failed"),
        ],
    )
    @responses.activate
    def test_states_add_up(self, states, expected):
        ids = [JOB_A, JOB_B][: len(states)]
        for job_id, state in zip(ids, states, strict=True):
            add(f"jobs/{job_id}", job(job_id, state))
        add("tools/cat1", {"name": "Concatenate datasets"})

        assert get_run_status_fn(job_ids=ids).data["state"] == expected

    @pytest.mark.parametrize("status", [400, 404])
    @responses.activate
    def test_a_job_galaxy_does_not_have_is_named(self, status):
        add(f"jobs/{JOB_A}", {"err_msg": "no"}, status=status)

        with pytest.raises(ValueError, match=f"Galaxy has no job with id '{JOB_A}'"):
            get_run_status_fn(job_ids=[JOB_A])

    def test_too_many_jobs_are_refused(self):
        with pytest.raises(ValueError, match="at most 100 jobs at once; 101 were given"):
            get_run_status_fn(job_ids=[JOB_A] * 101)


class TestWorkflowRun:
    def invocation(self, state, **extra):
        return {
            "id": INVOCATION,
            "state": state,
            "history_id": "h0001",
            "workflow_id": "w0001",
            **extra,
        }

    @responses.activate
    def test_reads_an_invocation_first_and_counts_its_jobs(self):
        add(
            f"invocations/{INVOCATION}",
            self.invocation(
                "scheduled",
                outputs={"Counts table": {"id": "d5", "src": "hda"}},
                output_collections={"Trimmed reads": {"id": "c2", "src": "hdca"}},
            ),
        )
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 3}},
        )

        result = get_run_status_fn(invocation_id=INVOCATION)

        assert result.data["kind"] == "workflow"
        assert result.data["name"] == "RNA-seq QC"
        assert result.data["state"] == "completed"
        assert result.data["job_counts"]["total"] == 3
        assert result.data["outputs"] == [
            {"name": "Counts table", "id": "d5", "src": "hda"},
            {"name": "Trimmed reads", "id": "c2", "src": "hdca"},
        ]
        # The workflow's name is asked of the version the invocation ran.
        assert responses.calls[1].request.url.endswith("/api/workflows/w0001?instance=True")
        assert len(responses.calls) == 3

    @pytest.mark.parametrize(
        ("state", "populated", "job_states", "expected"),
        [
            # Galaxy 26.x says completed for a run whose jobs failed; get_invocations says failed.
            ("completed", "ok", {"ok": 2, "error": 1}, "failed"),
            ("scheduled", "ok", {"running": 1, "error": 1}, "failing"),
            ("failed", "failed", {"running": 1, "error": 1}, "failing"),
            ("scheduled", "ok", {"finishing": 1, "ok": 1}, "running"),
            ("scheduled", "ok", {"paused": 1, "ok": 1}, "paused"),
            ("scheduled", "new", {"ok": 2}, "queued"),
            # Galaxy's own "completed" is not a success when nothing came back ok.
            ("completed", "ok", {"ok": 1, "paused": 1}, "paused"),
            ("completed", "ok", {"skipped": 2}, "empty"),
            ("completed", "ok", {"stopped": 1}, "cancelled"),
            ("scheduled", "ok", {"ok": 1, "deleted": 1}, "cancelled"),
        ],
    )
    @responses.activate
    def test_agrees_with_get_invocations_outcome(self, state, populated, job_states, expected):
        add(f"invocations/{INVOCATION}", self.invocation(state))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": populated, "states": job_states},
        )

        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == expected

    @responses.activate
    def test_sub_workflows_on_a_galaxy_of_unknown_version_are_not_called_completed(self):
        steps = [{"subworkflow_invocation_id": "5e5e5e5e5e5e5e5e"}]
        add(f"invocations/{INVOCATION}", self.invocation("scheduled", steps=steps))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 2}},
        )
        add("version", status=500)

        result = get_run_status_fn(invocation_id=INVOCATION)

        assert result.data["state"] == "unknown"
        assert "sub-workflow" in result.data["reason"]

    @responses.activate
    def test_a_failure_beside_uncounted_sub_workflows_is_still_failing(self):
        steps = [{"subworkflow_invocation_id": "5e5e5e5e5e5e5e5e"}]
        add(f"invocations/{INVOCATION}", self.invocation("scheduled", steps=steps))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 1, "error": 1}},
        )
        add("version", status=500)

        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == "failing"

    @responses.activate
    def test_reads_the_version_of_the_galaxy_it_started_on(self, monkeypatch):
        # The session reconnects to a Galaxy 26.0 while the run is read; the run's own
        # Galaxy is 25.0, whose summary leaves the running sub-workflow job out.
        sub = "5e5e5e5e5e5e5e5e"
        add(
            f"invocations/{INVOCATION}",
            self.invocation("scheduled", steps=[{"subworkflow_invocation_id": sub}]),
        )
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 1}},
        )
        add("version", {"version_major": "25.0", "version_minor": "1"})
        add(f"invocations/{sub}", {"id": sub, "state": "scheduled"})
        add(
            f"invocations/{sub}/jobs_summary",
            {"id": sub, "populated_state": "ok", "states": {"running": 1}},
        )
        other = "http://elsewhere:8080"
        responses.add(
            responses.GET,
            f"{other}/api/version",
            json={"version_major": "26.0", "version_minor": "0"},
        )
        first = dict(galaxy_state)
        reconnected = {**first, "gi": GalaxyInstance(url=other, key="k2"), "url": f"{other}/"}
        calls = iter([first])
        monkeypatch.setattr(server, "ensure_connected", lambda: next(calls, reconnected))

        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == "running"

    @responses.activate
    def test_more_sub_workflows_than_are_read_is_unknown_and_says_so(self):
        subs = [f"5e{n:014x}" for n in range(21)]
        steps = [{"subworkflow_invocation_id": sub} for sub in subs]
        add(f"invocations/{INVOCATION}", self.invocation("scheduled", steps=steps))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 1}},
        )
        add("version", {"version_major": "25.0", "version_minor": "1"})
        for sub in subs:
            add(f"invocations/{sub}", {"id": sub, "state": "scheduled"})
            add(
                f"invocations/{sub}/jobs_summary",
                {"id": sub, "populated_state": "ok", "states": {"ok": 1}},
            )

        result = get_run_status_fn(invocation_id=INVOCATION)

        assert result.data["state"] == "unknown"
        assert result.data["reason"].startswith("This run has more than 20 sub-workflows")

    @responses.activate
    def test_a_failure_beside_more_sub_workflows_than_are_read_is_still_failing(self):
        subs = [f"5e{n:014x}" for n in range(21)]
        steps = [{"subworkflow_invocation_id": sub} for sub in subs]
        add(f"invocations/{INVOCATION}", self.invocation("scheduled", steps=steps))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"error": 1}},
        )
        add("version", {"version_major": "25.0", "version_minor": "1"})
        for sub in subs:
            add(f"invocations/{sub}", {"id": sub, "state": "scheduled"})
            add(
                f"invocations/{sub}/jobs_summary",
                {"id": sub, "populated_state": "ok", "states": {"ok": 1}},
            )

        # The 21st sub-workflow is not read, and its jobs may still run.
        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == "failing"

    @responses.activate
    def test_scheduling_alone_is_not_completion(self):
        add(f"invocations/{INVOCATION}", self.invocation("ready"))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "new", "states": {"ok": 2}},
        )

        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == "queued"

    @responses.activate
    def test_a_failed_invocation_gives_galaxy_s_reason(self):
        add(
            f"invocations/{INVOCATION}",
            self.invocation(
                "failed",
                messages=[
                    {"reason": "when_not_boolean", "workflow_step_id": 2, "details": "Type is: str"}
                ],
            ),
        )
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "failed", "states": {}},
        )

        result = get_run_status_fn(invocation_id=INVOCATION)

        assert result.data["state"] == "failed"
        assert result.data["reason"] == "when not boolean: Type is: str"

    @responses.activate
    def test_a_long_reason_is_cut_at_800_characters(self):
        details = "x" * 780 + "\U0001f600" * 30
        add(
            f"invocations/{INVOCATION}",
            self.invocation(
                "failed", messages=[{"reason": "when_not_boolean", "details": details}]
            ),
        )
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "failed", "states": {}},
        )

        reason = get_run_status_fn(invocation_id=INVOCATION).data["reason"]

        assert len(reason) == 800
        assert reason.endswith("\U0001f600" * 2)

    @responses.activate
    def test_cancelling_is_still_running(self):
        add(f"invocations/{INVOCATION}", self.invocation("cancelling"))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "new", "states": {"ok": 1}},
        )

        result = get_run_status_fn(invocation_id=INVOCATION)

        assert result.data["state"] == "running"
        assert "Cancellation was requested" in result.data["reason"]

    @responses.activate
    def test_cancelling_keeps_a_failure_already_seen(self):
        add(f"invocations/{INVOCATION}", self.invocation("cancelling"))
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(
            f"invocations/{INVOCATION}/jobs_summary",
            {"id": INVOCATION, "populated_state": "ok", "states": {"error": 1, "running": 1}},
        )

        assert get_run_status_fn(invocation_id=INVOCATION).data["state"] == "failing"

    @responses.activate
    def test_an_id_that_names_no_invocation_is_named(self):
        add(
            f"invocations/{INVOCATION}",
            {"err_msg": "Object not found", "err_code": 404001},
            status=404,
        )

        with pytest.raises(ValueError, match="no workflow invocation with id"):
            get_run_status_fn(invocation_id=INVOCATION)
        assert len(responses.calls) == 1


class TestRefusals:
    @pytest.mark.parametrize("value", ["5", "#12"])
    def test_a_hid_is_refused_before_anything_is_sent(self, value):
        with pytest.raises(ValueError, match="looks like a history item number"):
            get_run_status_fn(invocation_id=value)

    def test_a_non_id_is_refused(self):
        with pytest.raises(ValueError, match="'../histories' is not a Galaxy id"):
            get_run_status_fn(job_ids=["../histories"])

    def test_neither_or_both_are_refused(self):
        with pytest.raises(ValueError, match="neither was given"):
            get_run_status_fn()
        with pytest.raises(ValueError, match="not both"):
            get_run_status_fn(invocation_id=INVOCATION, job_ids=[JOB_A])

    @responses.activate
    def test_a_read_that_fails_otherwise_is_not_a_missing_run(self):
        add(f"invocations/{INVOCATION}", {"err_msg": "busy"}, status=503)

        with pytest.raises(ValueError, match="failed: .*503.*do not submit"):
            get_run_status_fn(invocation_id=INVOCATION)

    @pytest.mark.parametrize(
        "summary",
        [
            {"err_msg": "Uncaught exception", "err_code": 0},
            {"id": "fedcba9876543210", "populated_state": "ok", "states": {"ok": 1}},
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": 1, "error": "2"}},
            {"id": INVOCATION, "populated_state": "ok", "states": {"ok": True}},
            {"id": INVOCATION, "populated_state": "ok"},
        ],
    )
    @responses.activate
    def test_a_summary_that_is_not_this_one_is_unconfirmed(self, summary):
        add(
            f"invocations/{INVOCATION}",
            {"id": INVOCATION, "state": "scheduled", "workflow_id": "w0001"},
        )
        add("workflows/w0001", {"name": "RNA-seq QC"})
        add(f"invocations/{INVOCATION}/jobs_summary", summary)

        with pytest.raises(ValueError, match="do not submit it again"):
            get_run_status_fn(invocation_id=INVOCATION)

    @responses.activate
    def test_a_reply_that_is_not_json_is_unconfirmed(self):
        responses.add(
            responses.GET, f"{BASE}/api/invocations/{INVOCATION}", body="<html>Bad gateway</html>"
        )

        with pytest.raises(ValueError, match="GET: invalid JSON .*do not submit it again"):
            get_run_status_fn(invocation_id=INVOCATION)
