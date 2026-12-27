import { describe, it, expect } from "vitest";
import { waitForJob } from "../src/wait";
import { mockClient } from "./util/mock-client";
import { createGalaxyContext, DEFAULT_POLL } from "../src/context";
import { JobFailedError } from "../src/errors";
import type { GalaxyContext } from "../src/context";

const fastPoll = { ...DEFAULT_POLL, intervalMs: 0, maxIntervalMs: 0, jitter: 0, timeoutMs: 5000 };
const ctxWith = (client: any): GalaxyContext => ({ client, poll: fastPoll });

function jobStates(states: string[]) {
  let i = 0;
  return mockClient({
    GET: () => {
      const state = states[Math.min(i, states.length - 1)]!;
      i++;
      return { data: { id: "j1", state }, response: { status: 200 } };
    },
  });
}

describe("waitForJob", () => {
  it("resolves with the terminal job on ok", async () => {
    const job = await waitForJob("j1", ctxWith(jobStates(["new", "running", "ok"])));
    expect(job.state).toBe("ok");
  });

  it("throws JobFailedError when the job reaches error", async () => {
    await expect(waitForJob("j1", ctxWith(jobStates(["running", "error"])))).rejects.toBeInstanceOf(
      JobFailedError,
    );
  });

  // skipped and stopped are settled: the wait used to keep polling them until it timed out.
  it.each(["skipped", "stopped", "failed", "deleted"])("stops on %s and says which state", async (state) => {
    const ctx = ctxWith(jobStates(["running", state]));
    ctx.poll.timeoutMs = 60_000;
    const failure = await waitForJob("j1", ctx).catch((e) => e);
    expect(failure).toBeInstanceOf(JobFailedError);
    expect(String(failure.message)).toContain(state);
  });

  it("honors an aborted signal", async () => {
    const ac = new AbortController();
    ac.abort();
    const ctx: GalaxyContext = { client: jobStates(["new"]), poll: fastPoll, signal: ac.signal };
    await expect(waitForJob("j1", ctx)).rejects.toThrow(/abort/i);
  });

  // Ctrl-C while the job's state is being read: the request is ended, so the wait cannot go on
  // to report the state Galaxy would have answered with.
  it("ends a request in flight when the signal aborts", async () => {
    const ac = new AbortController();
    const fetchImpl = (async (req: Request) => {
      ac.abort();
      await new Promise<void>((resolve, reject) => {
        if (req.signal.aborted) return reject(req.signal.reason);
        setTimeout(resolve, 10);
      });
      return Response.json({ id: "j1", state: "ok" });
    }) as unknown as typeof fetch;
    const ctx = createGalaxyContext({
      baseUrl: "https://g.example",
      apiKey: "K",
      poll: fastPoll,
      signal: ac.signal,
      fetchImpl,
    });
    await expect(waitForJob("j1", ctx)).rejects.toThrow(/abort/i);
  });

  it("times out if never terminal", async () => {
    const ctx = ctxWith(jobStates(["new"]));
    ctx.poll.timeoutMs = 5; // ms
    await expect(waitForJob("j1", ctx)).rejects.toThrow(/timed out/i);
  });
});
