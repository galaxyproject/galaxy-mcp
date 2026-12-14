import { getEventListeners } from "node:events";
import { afterEach, beforeEach, describe, it, expect, vi } from "vitest";
import { waitForDatasets } from "../../src/operations/wait-for-datasets";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";
import { GalaxyConnectionError, GalaxyNotFoundError, GalaxyValidationError } from "../../src/errors";

const HISTORY = "0123456789abcdef";

const dataset = (id: string, hid: number, state: string) => ({ id, hid, name: `data ${hid}`, state, accessible: true });

/** A history whose contents answer with each reply in turn, the last one for good. */
function history(...replies: ({ status: number } | { data: unknown } | ReturnType<typeof dataset>[])[]) {
  const asked: { path: string; query: unknown }[] = [];
  const client = mockClient({
    GET: (path, init) => {
      asked.push({ path, query: init?.params?.query });
      const reply = replies[Math.min(asked.length - 1, replies.length - 1)]!;
      if (Array.isArray(reply)) return { data: reply, response: { status: 200 } };
      return "data" in reply ? { data: reply.data, response: { status: 200 } } : { error: "{}", response: { status: reply.status } };
    },
  });
  return { ctx: { client, poll: DEFAULT_POLL } as GalaxyContext, asked };
}

describe("wait_for_datasets", () => {
  beforeEach(() => vi.useFakeTimers({ now: 0 }));
  afterEach(() => vi.useRealTimers());

  /** Run the wait to its end, moving the clock a poll at a time. */
  async function settle<T>(promise: Promise<T>): Promise<T> {
    let result: { value?: T; error?: unknown } | undefined;
    promise.then((value) => (result = { value }), (error) => (result = { error }));
    while (!result) await vi.advanceTimersByTimeAsync(1000);
    if ("error" in result) throw result.error;
    return result.value as T;
  }

  it("does not call a discarded dataset ready", async () => {
    const { ctx } = history([dataset("d1", 1, "discarded")]);
    // One dataset, named twice and in either case.
    const out = await waitForDatasets({ historyId: HISTORY, datasetIds: ["D1", "d1"] }, ctx);
    expect(out).toMatchObject({ done: true, failed: 1, ready: 0, missing: [] });
  });

  it("reads past the first page of a long history", async () => {
    const page = (start: number, n: number, state: string) =>
      Array.from({ length: n }, (_, k) => dataset(`e${start + k}`, start + k, state));
    const { ctx, asked } = history(page(0, 1000, "ok"), page(1000, 2, "running"));
    const out = await waitForDatasets({ historyId: HISTORY, timeoutSeconds: 1 }, ctx);
    expect(out).toMatchObject({ done: false, processing: 2 });
    // The second page is the hids at or below the lowest of the first.
    expect(asked.map((a) => (a.query as { qv: string[] }).qv)).toEqual([
      ["false", "dataset"],
      ["false", "dataset", "0"],
    ]);
    expect(asked.map((a) => (a.query as { q: string[] }).q.at(-1))).toEqual(["history_content_type", "hid-le"]);
  });

  it("moves nothing over a page boundary when a dataset is deleted between pages", async () => {
    // A history of 1001 datasets, only the oldest running; the newest is deleted after the
    // first page is read. Paging by offset would then skip the running one.
    const rows = Array.from({ length: 1001 }, (_, k) => dataset(`e${1001 - k}`, 1001 - k, k === 1000 ? "running" : "ok"));
    let reads = 0;
    const client = mockClient({
      GET: (_path, init) => {
        const query = init.params.query as { q: string[]; qv: string[]; limit: number; offset?: number };
        const at = query.q.indexOf("hid-le");
        const shown = at === -1 ? rows : rows.filter((row) => row.hid <= Number(query.qv[at]));
        const start = query.offset ?? 0;
        const page = shown.slice(start, start + query.limit);
        if (reads++ === 0) rows.shift();
        return { data: page, response: { status: 200 } };
      },
    });
    const out = await waitForDatasets({ historyId: HISTORY, timeoutSeconds: 1 }, { client, poll: DEFAULT_POLL } as GalaxyContext);
    expect(out).toMatchObject({ processing: 1, items: [{ id: "e1", hid: 1, name: "data 1", state: "running" }] });
  });

  it("pages past a dataset without a hid", async () => {
    // Galaxy answers a null hid as -1; the next page starts at the lowest real hid.
    const first = [dataset("n", -1, "ok"), ...Array.from({ length: 999 }, (_, k) => dataset(`e${1000 - k}`, 1000 - k, "ok"))];
    const { ctx, asked } = history(first, [dataset("e2", 2, "ok"), dataset("e1", 1, "running")]);
    const out = await waitForDatasets({ historyId: HISTORY, timeoutSeconds: 1 }, ctx);
    expect(out).toMatchObject({ processing: 1 });
    expect((asked[1]!.query as { qv: string[] }).qv.at(-1)).toBe("2");
  });

  it("leaves the states unconfirmed when its pages cannot be followed by hid", async () => {
    // A thousand rows on one hid: the next page would start where this one did.
    const { ctx } = history(Array.from({ length: 1000 }, (_, k) => dataset(`e${k}`, 5, "ok")));
    const err = await settle(waitForDatasets({ historyId: HISTORY }, ctx)).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.message).toMatch(/cannot be followed by hid.*states are unconfirmed/);
  });

  it("reads named datasets alone, by id", async () => {
    const { ctx, asked } = history([dataset("e0", 2, "ok"), dataset("e1", 1, "ok")]);
    const out = await waitForDatasets({ historyId: HISTORY, datasetIds: ["e0", "e1"] }, ctx);
    expect(out).toMatchObject({ done: true, ready: 2 });
    expect(asked).toEqual([
      {
        path: "/api/histories/{history_id}/contents",
        query: { v: "dev", q: ["type_id-in"], qv: ["dataset-e0,dataset-e1"], keys: "id,hid,name,state,deleted,accessible" },
      },
    ]);
  });

  it("reads many named datasets fifty ids at a time", async () => {
    const ids = Array.from({ length: 120 }, (_, k) => k.toString(16).padStart(32, "0"));
    const { ctx, asked } = history([]);
    await waitForDatasets({ historyId: HISTORY, datasetIds: ids }, ctx);
    expect(asked.map((a) => (a.query as { qv: string[] }).qv[0]!.split(",").length)).toEqual([50, 50, 20]);
  });

  it("waits for what was processing when it began, not what arrived since", async () => {
    const { ctx, asked } = history(
      [dataset("d1", 1, "ok"), dataset("d2", 2, "running")],
      [dataset("d1", 1, "ok"), dataset("d2", 2, "running"), dataset("d3", 3, "queued")],
      [dataset("d1", 1, "ok"), dataset("d2", 2, "ok"), dataset("d3", 3, "queued")],
    );
    const out = await settle(waitForDatasets({ historyId: HISTORY }, ctx));
    expect(out).toEqual({ done: true, ready: 1, processing: 0, failed: 0, empty: 0, deferred: 0, missing: [], waited_seconds: 6, items: [] });
    expect(asked).toHaveLength(3);
    expect(asked[0]).toEqual({
      path: "/api/histories/{history_id}/contents",
      query: {
        v: "dev",
        order: "hid-dsc",
        limit: 1000,
        keys: "id,hid,name,state,deleted,accessible",
        q: ["deleted", "history_content_type"],
        qv: ["false", "dataset"],
      },
    });
    // Later reads ask for what was processing, by id.
    expect(asked.slice(1).map((a) => (a.query as { qv: string[] }).qv)).toEqual([["dataset-d2"], ["dataset-d2"]]);
  });

  it("asks nothing more once cancelled while it pauses, and answers with the last read", async () => {
    const { ctx, asked } = history([dataset("d1", 1, "running")]);
    const cancel = new AbortController();
    const wait = waitForDatasets({ historyId: HISTORY }, { ...ctx, signal: cancel.signal });
    await vi.advanceTimersByTimeAsync(1000);
    cancel.abort();
    const out = await wait;
    expect(asked).toHaveLength(1);
    expect(out).toMatchObject({ done: false, processing: 1, waited_seconds: 1 });
  });

  it("leaves no listener on the caller's signal after pauses that ran their course", async () => {
    const { ctx } = history([dataset("d1", 1, "running")], [dataset("d1", 1, "running")], [dataset("d1", 1, "ok")]);
    const signal = new AbortController().signal;
    await settle(waitForDatasets({ historyId: HISTORY }, { ...ctx, signal }));
    expect(getEventListeners(signal, "abort")).toHaveLength(0);
  });

  it("leaves the states unconfirmed when the first read outlasts the timeout", async () => {
    const asked: unknown[] = [];
    const page = Array.from({ length: 1000 }, (_, k) => dataset(`e${k}`, 2000 - k, "ok"));
    const client = mockClient({
      GET: async (path) => {
        asked.push(path);
        await new Promise((resolve) => setTimeout(resolve, 1500));
        return { data: page, response: { status: 200 } };
      },
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const err = await settle(waitForDatasets({ historyId: HISTORY, timeoutSeconds: 1 }, ctx)).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.message).toMatch(/did not answer for every dataset within 1s/);
    // The second page is not asked for once the time is up.
    expect(asked).toHaveLength(1);
  });

  it("stops before a poll would pass the timeout", async () => {
    const { ctx } = history([dataset("d1", 1, "running")]);
    const out = await settle(waitForDatasets({ historyId: HISTORY, timeoutSeconds: 7 }, ctx));
    expect(out.done).toBe(false);
    expect(out.waited_seconds).toBe(6);
    expect(out.items).toEqual([{ id: "d1", hid: 1, name: "data 1", state: "running" }]);
  });

  it("says when items hold only the first states", async () => {
    const rows = [...Array.from({ length: 50 }, (_, k) => dataset(`d${k + 1}`, k + 1, "deferred")), dataset("e1", 51, "empty")];
    const { ctx } = history(rows);
    const ids = rows.map((row) => row.id);
    const result = await settle(waitForDatasets({ historyId: HISTORY, datasetIds: ids }, ctx));
    expect(result.items).toHaveLength(50);
  });

  it("reports named ids that failed or are missing, failed ones first", async () => {
    const { ctx } = history([dataset("d1", 1, "ok"), dataset("d2", 2, "error"), dataset("d3", 3, "deferred")]);
    const out = await settle(waitForDatasets({ historyId: HISTORY, datasetIds: ["d1", "d2", "d3", "d9"] }, ctx));
    expect(out).toMatchObject({ ready: 1, failed: 1, deferred: 1, missing: ["d9"] });
    expect(out.items.map((item) => item.id)).toEqual(["d2", "d3"]);
  });

  it("does not call a dataset the caller cannot access ready, or wait for it", async () => {
    // Galaxy's inaccessible view: the state is there, the data is not the caller's to use.
    const { ctx } = history([dataset("d1", 1, "ok"), { ...dataset("d2", 2, "ok"), accessible: false }]);
    const out = await waitForDatasets({ historyId: HISTORY, datasetIds: ["d1", "d2"] }, ctx);
    expect(out).toMatchObject({ ready: 1, missing: ["d2"] });
    const running = history([dataset("d1", 1, "ok"), { ...dataset("d2", 2, "running"), accessible: false }]);
    expect((await waitForDatasets({ historyId: HISTORY }, running.ctx)).processing).toBe(0);
  });

  it.each([400, 404])("says Galaxy has no such history on a %i", async (status) => {
    const { ctx } = history({ status });
    const err = await settle(waitForDatasets({ historyId: HISTORY }, ctx)).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyNotFoundError);
    expect(err.message).toBe(`Galaxy has no history with id '${HISTORY}'. Take the id from get_histories.`);
  });

  it("names both kinds of id when Galaxy cannot decode one of them", async () => {
    const { ctx } = history({ status: 400 });
    const err = await waitForDatasets({ historyId: HISTORY, datasetIds: ["d1"] }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyValidationError);
    expect(err.message).toMatch(/^Galaxy could not decode history_id .* or one of dataset_ids\./);
  });

  it("leaves the states unconfirmed when the read fails otherwise", async () => {
    const { ctx } = history({ status: 502 });
    const err = await settle(waitForDatasets({ historyId: HISTORY }, ctx)).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.http?.status).toBe(502);
  });

  it.each([
    [{}, { err_msg: "Uncaught exception", err_code: 0 }, "Wait for datasets failed: Uncaught exception"],
    [{ datasetIds: ["d1"] }, { err_msg: "Uncaught exception", err_code: 0 }, "Wait for datasets failed: Uncaught exception"],
    [{}, { d1: "ok" }, "is not a list of them"],
    [{}, "<html>Bad gateway</html>", "GET: invalid JSON"],
  ])("leaves the states unconfirmed when %j is answered with %j", async (input, data, message) => {
    const { ctx } = history({ data });
    const err = await settle(waitForDatasets({ historyId: HISTORY, ...input }, ctx)).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyConnectionError);
    expect(err.message).toContain(message);
    expect(err.message).toMatch(/states are unconfirmed; call wait_for_datasets again\.$/);
  });

  it.each([
    [{ timeoutSeconds: 0 }, "timeout_seconds must be 1 to 45; 0 was given"],
    [{ timeoutSeconds: 46 }, "timeout_seconds must be 1 to 45; 46 was given"],
    [{ datasetIds: [] }, "dataset_ids takes 1 to 200 ids; 0 were given"],
    [{ datasetIds: ["7"] }, "'7' looks like a history item number"],
    [{ historyId: "my history" }, "'my history' is not a Galaxy id"],
  ])("refuses %j before anything is sent", async (input, message) => {
    const { ctx, asked } = history([]);
    const err = await waitForDatasets({ historyId: HISTORY, ...input }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyValidationError);
    expect(err.message).toContain(message);
    expect(asked).toEqual([]);
  });
});
