import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { waitForDatasets, waitForDatasetsOp, type WaitedDataset } from "../../src/operations/wait-for-datasets";
import { runWithEnvelope } from "../../src/operations/registry";
import { DEFAULT_POLL, type GalaxyContext } from "../../src/context";
import { GalaxyValidationError } from "../../src/errors";
import { mockClient } from "../util/mock-client";

const historyId = "0123456789abcdef";
const A = "aaaaaaaaaaaaaaaa";
const B = "bbbbbbbbbbbbbbbb";
const row = (id: string, state: string, hid = 1): WaitedDataset => ({ id, hid, name: `${hid}.txt`, state });

/** A Galaxy that answers each read with the next page; `asked` is each request's last filter. */
function galaxy(...pages: unknown[]) {
  const asked: [string, string][] = [];
  const client = mockClient({
    GET: (_path, init) => {
      const { q, qv } = init.params.query;
      asked.push([q.at(-1), qv.at(-1)]);
      return { data: pages[asked.length - 1], response: { status: 200 } };
    },
  });
  return { ctx: { client, poll: DEFAULT_POLL } as GalaxyContext, asked };
}

describe("wait_for_datasets", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());
  const settle = async <T>(pending: Promise<T>): Promise<T> => {
    await vi.runAllTimersAsync();
    return pending;
  };

  it("waits until the named datasets finish", async () => {
    const { ctx, asked } = galaxy([row(A, "running"), row(B, "ok", 2)], [row(A, "ok"), row(B, "ok", 2)]);
    const out = await settle(runWithEnvelope(waitForDatasetsOp, { historyId, datasetIds: [A, B], timeoutSeconds: 30 }, ctx));
    expect(out).toMatchObject({
      data: { done: true, datasets: [row(A, "ok"), row(B, "ok", 2)], missing: [] },
      message: "2 of 2 datasets are ready.",
    });
    expect(asked).toEqual(Array(2).fill(["type_id-in", `dataset-${A},dataset-${B}`]));
  });

  it("without ids, waits for those processing when it began", async () => {
    const { ctx, asked } = galaxy([row(A, "queued")], [row(A, "running")], [row(A, "ok")]);
    expect((await settle(waitForDatasets({ historyId }, ctx))).done).toBe(true);
    expect(asked).toEqual([
      ["state-in", "new,upload,queued,running,setting_metadata"],
      ["type_id-in", `dataset-${A}`],
      ["type_id-in", `dataset-${A}`],
    ]);
  });

  it("stops at the timeout and is not done", async () => {
    const { ctx, asked } = galaxy(...Array(20).fill([row(A, "running")]));
    const out = await settle(waitForDatasets({ historyId, datasetIds: [A, B], timeoutSeconds: 10 }, ctx));
    expect(out).toMatchObject({ done: false, missing: [B] });
    // At 0, 3, 6 and 9 seconds.
    expect(asked).toHaveLength(4);
  });

  // gxy's Ctrl-C only aborts the signal.
  it("stops waiting as soon as the signal aborts", async () => {
    const { ctx, asked } = galaxy(...Array(20).fill([row(A, "running")]));
    const ac = new AbortController();
    let failure: unknown;
    void waitForDatasets({ historyId, datasetIds: [A], timeoutSeconds: 45 }, { ...ctx, signal: ac.signal }).catch(
      (e) => (failure = e),
    );
    await vi.advanceTimersByTimeAsync(1000);
    ac.abort();
    await vi.advanceTimersByTimeAsync(0);
    expect(String(failure)).toMatch(/aborted/);
    expect(asked).toHaveLength(1);
  });

  it("is not done while more than 50 were processing", async () => {
    const page = Array.from({ length: 51 }, (_, n) => row(n.toString(16).padStart(16, "0"), "running", n));
    const { ctx } = galaxy(page, page.slice(0, 50).map((dataset) => ({ ...dataset, state: "ok" })));
    expect((await settle(waitForDatasets({ historyId }, ctx))).done).toBe(false);
  });

  it.each(["error", "paused", "empty", "deferred", "discarded"])("does not wait for a dataset in %s", async (state) => {
    const { ctx, asked } = galaxy([row(A, state)]);
    expect((await settle(waitForDatasets({ historyId, datasetIds: [A] }, ctx))).done).toBe(true);
    expect(asked).toHaveLength(1);
  });

  it.each([
    [{ timeoutSeconds: 0 }, "timeout_seconds must be 1 to 45"],
    [{ timeoutSeconds: 46 }, "timeout_seconds must be 1 to 45"],
    [{ datasetIds: [] }, "dataset_ids takes 1 to 50 ids"],
    [{ datasetIds: Array(51).fill(A) }, "dataset_ids takes 1 to 50 ids"],
    [{ datasetIds: ["reads.fastq"] }, "'reads.fastq' is not a Galaxy id"],
  ])("refuses %j before anything is sent", async (input, message) => {
    const { ctx, asked } = galaxy();
    const err = await waitForDatasets({ historyId, ...input }, ctx).catch((e) => e);
    expect(err).toBeInstanceOf(GalaxyValidationError);
    expect(err.message).toContain(message);
    expect(asked).toEqual([]);
  });
});
