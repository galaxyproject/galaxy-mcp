import { describe, expect, it } from "vitest";
import { updatePurpose, updatePurposeOp } from "../../src/operations/update-purpose";
import { runWithEnvelope } from "../../src/operations/registry";
import { DEFAULT_POLL, type GalaxyContext } from "../../src/context";
import { GalaxyValidationError } from "../../src/errors";
import { mockClient } from "../util/mock-client";

const historyId = "0123456789abcdef";
const NOTE = "AI assistant: Check read quality before trimming";

describe("update_purpose", () => {
  it("rewrites the assistant's notes and leaves one a person wrote", async () => {
    const puts: [string, unknown][] = [];
    const client = mockClient({
      GET: () => ({
        data: [
          { id: "d1", annotation: null },
          { id: "d2", annotation: "Rerun this one" },
          { id: "d3", annotation: "AI assistant: Trim reads" },
        ],
        response: { status: 200 },
      }),
      PUT: (path, init) => {
        puts.push([path, init.body]);
        return { data: [{ id: "d1", annotation: NOTE }, { id: "d3", annotation: NOTE }], response: { status: 200 } };
      },
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const out = await runWithEnvelope(
      updatePurposeOp,
      { historyId, purpose: "Check read quality before trimming", datasetIds: ["d1", "d2", "d3", "d4"] },
      ctx,
    );
    expect(puts).toEqual([
      [
        `/api/histories/${historyId}/contents`,
        {
          items: [
            { history_content_type: "dataset", id: "d1" },
            { history_content_type: "dataset", id: "d3" },
          ],
          annotation: NOTE,
        },
      ],
    ]);
    expect(out).toMatchObject({
      data: { updated: ["d1", "d3"], kept: ["d2"], missing: ["d4"] },
      message: 'Updated 2 note(s). Left 1 that did not start with "AI assistant: ". No such dataset in this history: 1.',
    });
  });

  it("counts only the notes Galaxy's reply shows", async () => {
    const queries: unknown[] = [];
    const client = mockClient({
      GET: () => ({ data: [{ id: "d1", annotation: null }, { id: "d2", annotation: null }], response: { status: 200 } }),
      PUT: (_path, init) => {
        queries.push(init.params.query);
        return { data: [{ id: "d1", annotation: NOTE }, { id: "d2", annotation: null }], response: { status: 200 } };
      },
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const out = await runWithEnvelope(
      updatePurposeOp,
      { historyId, purpose: "Check read quality before trimming", datasetIds: ["d1", "d2"] },
      ctx,
    );
    expect(queries).toEqual([{ keys: "id,annotation" }]);
    // The count is in the message only: data is what the Python server's is.
    expect(out.data).toEqual({ updated: ["d1"], kept: [], missing: [] });
    expect(out.message).toBe("Updated 1 note(s). Galaxy's reply did not show the note on 1.");
  });

  it("leaves a note that Galaxy does not show, which may be a person's", async () => {
    // Galaxy's "inaccessible" view of a dataset whose data the user may not read.
    const client = mockClient({
      GET: () => ({ data: [{ id: "d1", accessible: false, name: "reads" }], response: { status: 200 } }),
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const out = await runWithEnvelope(updatePurposeOp, { historyId, purpose: "Reads pass QC", datasetIds: ["d1"] }, ctx);
    expect(out).toMatchObject({
      data: { updated: [], kept: ["d1"], missing: [] },
      message: "Updated 0 note(s). Left 1 whose note Galaxy did not show.",
    });
  });

  it.each([
    [NOTE, [historyId], 0],
    [null, [], 1],
  ])("counts the history when Galaxy's reply shows the note %j", async (annotation, updated, unshown) => {
    const client = mockClient({
      GET: () => ({ data: { id: historyId, annotation: null }, response: { status: 200 } }),
      PUT: () => ({ data: { id: historyId, annotation }, response: { status: 200 } }),
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const out = await updatePurpose({ historyId, purpose: "Check read quality before trimming" }, ctx);
    expect(out).toEqual({ updated, kept: [], missing: [], hidden: 0, unshown });
  });

  it("reads many datasets twenty ids at a time", async () => {
    const named = Array.from({ length: 45 }, (_, n) => `d${n}`);
    const reads: { limit: number; qv: string[] }[] = [];
    const client = mockClient({
      GET: (_path, init) => {
        const { limit, qv } = init.params.query;
        reads.push({ limit, qv });
        const ids = (qv[0] as string).split(",").map((typeId) => typeId.slice("dataset-".length));
        return { data: ids.map((id) => ({ id, annotation: null })), response: { status: 200 } };
      },
      PUT: () => ({ data: named.map((id) => ({ id, annotation: NOTE })), response: { status: 200 } }),
    });
    const ctx = { client, poll: DEFAULT_POLL } as GalaxyContext;
    const out = await updatePurpose({ historyId, purpose: "Check read quality before trimming", datasetIds: named }, ctx);
    expect(reads.map((read) => read.limit)).toEqual([20, 20, 5]);
    expect(reads[2]!.qv).toEqual([named.slice(40).map((id) => `dataset-${id}`).join(",")]);
    expect(out).toMatchObject({ updated: named, kept: [], missing: [] });
  });

  it("refuses an empty purpose before anything is sent", async () => {
    const ctx = { client: mockClient({}), poll: DEFAULT_POLL } as GalaxyContext;
    await expect(updatePurpose({ historyId, purpose: "  " }, ctx)).rejects.toThrow(
      new GalaxyValidationError("purpose is empty. Nothing was sent to Galaxy."),
    );
  });

  it("refuses an empty dataset_ids before anything is sent", async () => {
    const ctx = { client: mockClient({}), poll: DEFAULT_POLL } as GalaxyContext;
    await expect(updatePurpose({ historyId, purpose: "RNA-seq of sample A", datasetIds: [] }, ctx)).rejects.toThrow(
      new GalaxyValidationError("dataset_ids must name at least one dataset. Nothing was sent to Galaxy."),
    );
  });
});
