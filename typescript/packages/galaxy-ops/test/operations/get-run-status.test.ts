import { describe, it, expect } from "vitest";
import { getRunStatus, getRunStatusOp } from "../../src/operations/get-run-status";
import { runWithEnvelope } from "../../src/operations/registry";
import { createGalaxyContext } from "../../src/context";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";
import { GalaxyConnectionError, GalaxyNotFoundError, GalaxyValidationError } from "../../src/errors";

const INVOCATION = "0123456789abcdef";
const JOB_A = "aaaaaaaaaaaaaaaa";
const JOB_B = "bbbbbbbbbbbbbbbb";

type Reply = { data?: unknown; status?: number };
/** A Galaxy that answers the paths it is given, and 404 to everything else. */
function galaxy(routes: Record<string, Reply>) {
  const asked: string[] = [];
  const client = mockClient({
    GET: (template, init) => {
      const path = template.replace(/\{(\w+)\}/g, (_: string, key: string) => init.params.path[key]);
      const query = init?.params?.query ? `?${new URLSearchParams(init.params.query)}` : "";
      asked.push(path + query);
      const reply = routes[path] ?? { status: 404, data: undefined };
      const status = reply.status ?? 200;
      return status < 300
        ? { data: reply.data, response: { status } }
        : { error: "{}", response: { status } };
    },
  });
  return { ctx: { client, poll: DEFAULT_POLL } as GalaxyContext, asked };
}

const job = (id: string, state: string, extra: Record<string, unknown> = {}) => ({
  id,
  state,
  tool_id: "cat1",
  history_id: "h0001",
  ...extra,
});

describe("get_run_status", () => {
  it("adds a tool run's jobs up and lists each output once", async () => {
    const collection = { out_file1: { id: "c1", src: "hdca" } };
    const { ctx } = galaxy({
      // Two jobs of one mapped run: each its own dataset, both in the same collection.
      [`/api/jobs/${JOB_A}`]: {
        data: job(JOB_A, "ok", { outputs: { out_file1: { id: "d1", src: "hda" } }, output_collections: collection }),
      },
      [`/api/jobs/${JOB_B}`]: {
        data: job(JOB_B, "running", { outputs: { out_file1: { id: "d2", src: "hda" } }, output_collections: collection }),
      },
      "/api/tools/cat1": { data: { name: "Concatenate datasets" } },
    });
    const out = await getRunStatus({ jobIds: [JOB_A, JOB_B] }, ctx);
    expect(out).toEqual({
      kind: "tool",
      id: null,
      name: "Concatenate datasets",
      state: "running",
      history_id: "h0001",
      job_counts: { completed: 1, failed: 0, running: 1, queued: 0, other: 0, total: 2 },
      job_ids: [JOB_A, JOB_B],
      outputs: [
        { name: "out_file1", id: "d1", src: "hda" },
        { name: "out_file1", id: "c1", src: "hdca" },
        { name: "out_file1", id: "d2", src: "hda" },
      ],
      reason: null,
    });
  });

  it("keeps a library output's src", async () => {
    const { ctx } = galaxy({ [`/api/jobs/${JOB_A}`]: { data: job(JOB_A, "ok", { outputs: { out: { id: "l1", src: "ldda" } } }) } });
    expect((await getRunStatus({ jobIds: [JOB_A] }, ctx)).outputs).toEqual([{ name: "out", id: "l1", src: "ldda" }]);
  });

  it("reads the tool's name once per connection", async () => {
    const { ctx, asked } = galaxy({
      [`/api/jobs/${JOB_A}`]: { data: job(JOB_A, "running") },
      "/api/tools/cat1": { data: { name: "Concatenate datasets" } },
    });
    for (let n = 0; n < 3; n++) {
      expect((await getRunStatus({ jobIds: [JOB_A] }, ctx)).name).toBe("Concatenate datasets");
    }
    expect(asked.filter((path) => path.startsWith("/api/tools/"))).toHaveLength(1);
  });

  it("answers with every job, so a second check reads them all", async () => {
    const ids = Array.from({ length: 21 }, (_, n) => (n + 1).toString(16).padStart(16, "0"));
    const { ctx } = galaxy(Object.fromEntries(ids.map((id) => [`/api/jobs/${id}`, { data: job(id, "ok") }])));
    expect((await getRunStatus({ jobIds: ids }, ctx)).job_ids).toEqual(ids);
  });

  it("reads many jobs a few at a time, and a failure is the first asked", async () => {
    const ids = Array.from({ length: 20 }, (_, n) => (n + 1).toString(16).padStart(16, "0"));
    let inFlight = 0;
    let most = 0;
    const client = mockClient({
      GET: async (_template, init) => {
        const id = init.params.path.job_id ?? "";
        inFlight++;
        most = Math.max(most, inFlight);
        await new Promise((resolve) => setTimeout(resolve, 1));
        inFlight--;
        if (id === ids[3]) return { error: "{}", response: { status: 404 } };
        if (id === ids[9]) return { error: "{}", response: { status: 500 } };
        return { data: job(id, "ok"), response: { status: 200 } };
      },
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    await expect(getRunStatus({ jobIds: ids }, ctx)).rejects.toThrow(ids[3]!);
    expect(most).toBeGreaterThan(1);
    expect(most).toBeLessThanOrEqual(6);
  });

  it("says why a failed job failed, and keeps the state when the tool's name is out of reach", async () => {
    const { ctx } = galaxy({
      [`/api/jobs/${JOB_A}`]: {
        data: job(JOB_A, "error", { exit_code: 1 }),
      },
      "/api/tools/cat1": { status: 500 },
    });
    // A job named twice is one job.
    const out = await getRunStatus({ jobIds: [JOB_A, JOB_A] }, ctx);
    expect(out.state).toBe("failed");
    expect(out.job_counts?.total).toBe(1);
    expect(out.job_ids).toEqual([JOB_A]);
    expect(out.reason).toBe("A job exited with code 1.");
    expect(out.name).toBe("Tool run");
  });

  it.each([
    [["ok", "ok"], "completed"],
    [["queued", "ok"], "queued"],
    [["finishing", "ok"], "running"],
    [["deleted", "ok"], "cancelled"],
    [["deleting", "ok"], "cancelled"],
    [["deleted", "error"], "failed"],
    [["error", "running"], "failing"],
    [["stopped", "ok"], "cancelled"],
    [["skipped"], "empty"],
    [["paused"], "paused"],
    [["error", "paused"], "failed"],
  ])("jobs in %j add up to %s", async (states, expected) => {
    const ids = [JOB_A, JOB_B].slice(0, states.length);
    const { ctx } = galaxy(Object.fromEntries(ids.map((id, n) => [`/api/jobs/${id}`, { data: job(id, states[n]!) }])));
    expect((await getRunStatus({ jobIds: ids }, ctx)).state).toBe(expected);
  });

  it("reads an invocation first, names its workflow version and counts its jobs", async () => {
    const { ctx, asked } = galaxy({
      [`/api/invocations/${INVOCATION}`]: {
        data: { id: INVOCATION, state: "scheduled", history_id: "h0001", workflow_id: "w0001", outputs: { Counts: { id: "d5", src: "hda" } } },
      },
      "/api/workflows/w0001": { data: { name: "RNA-seq QC" } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "ok", states: { ok: 3 } } },
    });
    const out = await getRunStatus({ invocationId: INVOCATION }, ctx);
    expect(out).toMatchObject({ kind: "workflow", name: "RNA-seq QC", state: "completed", outputs: [{ name: "Counts", id: "d5", src: "hda" }] });
    expect(asked).toEqual([
      `/api/invocations/${INVOCATION}`,
      "/api/workflows/w0001?instance=true",
      `/api/invocations/${INVOCATION}/jobs_summary`,
    ]);
  });

  it.each([
    ["completed", "ok", { ok: 2, error: 1 }, "failed"],
    ["scheduled", "ok", { running: 1, error: 1 }, "failing"],
    ["failed", "failed", { running: 1, error: 1 }, "failing"],
    ["scheduled", "ok", { finishing: 1, ok: 1 }, "running"],
    ["scheduled", "ok", { paused: 1, ok: 1 }, "paused"],
    ["scheduled", "new", { ok: 2 }, "queued"],
    ["completed", "ok", { ok: 1, paused: 1 }, "paused"],
    ["completed", "ok", { skipped: 2 }, "empty"],
    ["completed", "ok", { stopped: 1 }, "cancelled"],
    ["scheduled", "ok", { ok: 1, deleted: 1 }, "cancelled"],
  ])("an invocation %s (populated %s) with jobs %j is %s, as get_invocations has it", async (state, populated, states, expected) => {
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state, workflow_id: "w0001" } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: populated, states } },
    });
    expect((await getRunStatus({ invocationId: INVOCATION }, ctx)).state).toBe(expected);
  });

  it("does not call sub-workflows completed on a Galaxy of unknown version", async () => {
    const steps = [{ subworkflow_invocation_id: "5e5e5e5e5e5e5e5e" }];
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "scheduled", workflow_id: "w0001", steps } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "ok", states: { ok: 2 } } },
    });
    const out = await getRunStatus({ invocationId: INVOCATION }, ctx);
    expect(out.state).toBe("unknown");
    expect(out.reason).toMatch(/^Galaxy did not report the jobs of every sub-workflow/);
  });

  it("keeps a failure beside uncounted sub-workflows failing, not settled", async () => {
    const steps = [{ subworkflow_invocation_id: "5e5e5e5e5e5e5e5e" }];
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "scheduled", workflow_id: "w0001", steps } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "ok", states: { ok: 1, error: 1 } } },
    });
    expect((await getRunStatus({ invocationId: INVOCATION }, ctx)).state).toBe("failing");
  });

  it("calls a run with more sub-workflows than it reads unknown, and says so", async () => {
    const subs = Array.from({ length: 21 }, (_, n) => "5e" + n.toString(16).padStart(14, "0"));
    const steps = subs.map((sub) => ({ subworkflow_invocation_id: sub }));
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "scheduled", workflow_id: "w0001", steps } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "ok", states: { ok: 1 } } },
      ...Object.fromEntries(
        subs.flatMap((sub) => [
          [`/api/invocations/${sub}`, { data: { id: sub, state: "scheduled" } }],
          [`/api/invocations/${sub}/jobs_summary`, { data: { id: sub, populated_state: "ok", states: { ok: 1 } } }],
        ]),
      ),
    });
    const version = { version: { raw: "25.0", major: 25, minor: 0 }, source: "server" } as const;
    const out = await getRunStatus({ invocationId: INVOCATION }, { ...ctx, galaxyVersion: async () => version } as GalaxyContext);
    expect(out.state).toBe("unknown");
    expect(out.reason).toMatch(/^This run has more than 20 sub-workflows/);
  });

  it("keeps a failure beside more sub-workflows than it reads failing, not settled", async () => {
    const subs = Array.from({ length: 21 }, (_, n) => "5e" + n.toString(16).padStart(14, "0"));
    const steps = subs.map((sub) => ({ subworkflow_invocation_id: sub }));
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "scheduled", workflow_id: "w0001", steps } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: {
        data: { id: INVOCATION, populated_state: "ok", states: { error: 1 } },
      },
      ...Object.fromEntries(
        subs.flatMap((sub) => [
          [`/api/invocations/${sub}`, { data: { id: sub, state: "scheduled" } }],
          [`/api/invocations/${sub}/jobs_summary`, { data: { id: sub, populated_state: "ok", states: { ok: 1 } } }],
        ]),
      ),
    });
    const version = { version: { raw: "25.0", major: 25, minor: 0 }, source: "server" } as const;
    const out = await getRunStatus({ invocationId: INVOCATION }, { ...ctx, galaxyVersion: async () => version } as GalaxyContext);
    // The 21st sub-workflow is not read, and its jobs may still run.
    expect(out.state).toBe("failing");
  });

  it.each([
    [{ ok: 1 }, "running"],
    [{ error: 1, running: 1 }, "failing"],
  ])("calls a cancelling invocation with jobs %j %s", async (states, expected) => {
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "cancelling", workflow_id: "w0001" } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "ok", states } },
    });
    expect((await getRunStatus({ invocationId: INVOCATION }, ctx)).state).toBe(expected);
  });

  it("does not call a scheduling invocation completed", async () => {
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "ready", workflow_id: "w0001" } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "new", states: { ok: 2 } } },
    });
    expect((await getRunStatus({ invocationId: INVOCATION }, ctx)).state).toBe("queued");
  });

  it("cuts a long reason at 800 characters without splitting one", async () => {
    const details = "x".repeat(780) + "\u{1f600}".repeat(30);
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: {
        data: { id: INVOCATION, state: "failed", workflow_id: "w0001", messages: [{ reason: "when_not_boolean", details }] },
      },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: { id: INVOCATION, populated_state: "failed", states: {} } },
    });
    const reason = (await getRunStatus({ invocationId: INVOCATION }, ctx)).reason!;
    expect(Array.from(reason)).toHaveLength(800);
    expect(reason.endsWith("\u{1f600}".repeat(2))).toBe(true);
  });

  it("says where the right id comes from when no invocation has this one", async () => {
    const { ctx, asked } = galaxy({ [`/api/invocations/${INVOCATION}`]: { status: 404 } });
    const err = await getRunStatus({ invocationId: INVOCATION }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyNotFoundError);
    expect(err.message).toMatch(/no workflow invocation with id/);
    expect(err.http).toBeUndefined();
    expect(asked).toHaveLength(1);
  });

  it("names a job Galaxy does not have", async () => {
    const { ctx } = galaxy({});
    await expect(getRunStatus({ jobIds: [JOB_A] }, ctx)).rejects.toThrow(`Galaxy has no job with id '${JOB_A}'`);
  });

  it("does not report a run missing when the read failed some other way", async () => {
    const { ctx } = galaxy({ [`/api/invocations/${INVOCATION}`]: { status: 503 } });
    const err = await getRunStatus({ invocationId: INVOCATION }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.http?.status).toBe(503);
  });

  it.each([
    [{ err_msg: "Uncaught exception", err_code: 0 }],
    [{ id: "fedcba9876543210", populated_state: "ok", states: { ok: 1 } }],
    [{ id: INVOCATION, populated_state: "ok", states: { ok: 1, error: "2" } }],
    [{ id: INVOCATION, populated_state: "ok", states: { ok: true } }],
    [{ id: INVOCATION, populated_state: "ok" }],
  ])("leaves a run unconfirmed when its summary is not this one: %j", async (summary) => {
    const { ctx } = galaxy({
      [`/api/invocations/${INVOCATION}`]: { data: { id: INVOCATION, state: "scheduled", workflow_id: "w0001" } },
      [`/api/invocations/${INVOCATION}/jobs_summary`]: { data: summary },
    });
    const err = await getRunStatus({ invocationId: INVOCATION }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.message).toMatch(/do not submit it again/);
  });

  it("leaves a run unconfirmed when Galaxy answers with something that is not JSON", async () => {
    const { ctx } = galaxy({ [`/api/invocations/${INVOCATION}`]: { data: "<html>Bad gateway</html>" } });
    const err = await getRunStatus({ invocationId: INVOCATION }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.message).toMatch(/GET: invalid JSON .*do not submit it again/);
  });

  it("leaves a run unconfirmed when Galaxy's reply breaks off", async () => {
    const brokenOff = new ReadableStream({
      start(body) {
        body.enqueue(new TextEncoder().encode("{"));
        body.error(new TypeError("terminated"));
      },
    });
    const ctx = createGalaxyContext({
      baseUrl: "https://galaxy.example",
      apiKey: "key",
      serverVersion: "26.1",
      fetchImpl: async () => new Response(brokenOff, { status: 200 }),
    });
    const out = await runWithEnvelope(getRunStatusOp, { invocationId: INVOCATION }, ctx);
    expect(out).toMatchObject({ success: false, message: expect.stringMatching(/terminated.*do not submit it again/) });
  });

  it.each([
    [{}, /neither was given/],
    [{ invocationId: INVOCATION, jobIds: [JOB_A] }, /not both/],
    [{ jobIds: Array(101).fill(JOB_A) }, /at most 100 jobs at once; 101 were given/],
    [{ invocationId: "#12" }, /looks like a history item number/],
    [{ jobIds: ["../histories"] }, /is not a Galaxy id/],
  ])("refuses %j before anything is sent", async (input, message) => {
    const { ctx, asked } = galaxy({});
    const err = await getRunStatus(input, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyValidationError);
    expect(err.message).toMatch(message);
    expect(asked).toEqual([]);
  });
});
