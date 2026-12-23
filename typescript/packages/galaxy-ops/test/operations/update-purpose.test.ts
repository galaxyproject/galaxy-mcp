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
        return { data: [], response: { status: 200 } };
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
      message: 'Updated 2 note(s). Left 1 that did not start with "AI assistant: ". Not in this history: 1.',
    });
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
