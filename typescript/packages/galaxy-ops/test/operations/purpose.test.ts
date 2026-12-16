/**
 * Purpose notes: the annotation run_tool's and create_history's purpose writes.
 */
import { describe, it, expect } from "vitest";
import { purposeGiven, purposeNote, saveRunPurpose } from "../../src/operations/purpose";
import { GalaxyValidationError } from "../../src/errors";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({
  client,
  poll: DEFAULT_POLL,
});
const NOTE = "AI assistant: Check read quality";

describe("purposeNote", () => {
  it("takes an empty purpose as none", () => {
    expect(purposeNote("", 300)).toBeNull();
    expect(purposeNote("  ", 300)).toBeNull();
    expect(purposeGiven("  ")).toBe(false);
  });

  it("strips the purpose and marks it as the assistant's", () => {
    expect(purposeNote("  Check read quality \n", 300)).toBe(NOTE);
    expect(purposeNote(null, 300)).toBeNull();
    expect(purposeNote(undefined, 300)).toBeNull();
  });

  it("counts code points, as Python's len does", () => {
    expect(purposeNote("🧬".repeat(300), 300)).toBe(`AI assistant: ${"🧬".repeat(300)}`);
  });

  const notOneParagraph = ["two\nlines", "tab\there", "two\u2028lines", "two\u2029paragraphs", "x".repeat(301)];
  it.each(notOneParagraph)("refuses %j", (purpose) => {
    expect(() => purposeNote(purpose, 300)).toThrow(
      new GalaxyValidationError(
        "purpose must be one paragraph of 1 to 300 characters, without line breaks or " +
          "control characters. Nothing was sent to Galaxy.",
      ),
    );
  });
});

describe("saveRunPurpose", () => {
  // A FastQC run mapped over a one-sample list: two datasets and the two collections that
  // gather them. FastQC has no collection output of its own.
  const MAPPED_FASTQC = {
    outputs: [{ id: "d1" }, { id: "d2" }, { id: "d1" }, { name: "no id" }],
    output_collections: [],
    implicit_collections: [{ id: "c1" }, { id: "c2" }, { id: "c1" }],
  };
  const kept = (ids: string[]) => ids.map((id) => ({ id, annotation: NOTE }));

  /** Galaxy's replies: the batch echoes each dataset; a collection echoes from 27.0 and says {} before. */
  const galaxy = (collectionsKeep: boolean, puts: [string, unknown, unknown][] = []) =>
    mockClient({
      PUT: (path, init) => {
        puts.push([path, init?.params?.query, init?.body]);
        if (path === "/api/histories/h1/contents") {
          const items = (init?.body as { items: { id: string }[] }).items;
          return {
            data: kept(items.map((item) => item.id)),
            response: { status: 200 },
          };
        }
        return {
          data: collectionsKeep ? { annotation: NOTE } : {},
          response: { status: 200 },
        };
      },
    });

  it("before 27.0, only the datasets keep the purpose", async () => {
    const puts: [string, unknown, unknown][] = [];
    const saved = await saveRunPurpose(ctxWith(galaxy(false, puts)), "h1", MAPPED_FASTQC, NOTE);
    expect(puts).toEqual([
      [
        "/api/histories/h1/contents",
        { keys: "id,annotation" },
        {
          items: [
            { history_content_type: "dataset", id: "d1" },
            { history_content_type: "dataset", id: "d2" },
          ],
          annotation: NOTE,
        },
      ],
      ["/api/histories/h1/contents/dataset_collections/c1", undefined, { annotation: NOTE }],
      ["/api/histories/h1/contents/dataset_collections/c2", undefined, { annotation: NOTE }],
    ]);
    expect(saved).toBe(2);
  });

  it("from 27.0, the collections keep it too", async () => {
    expect(await saveRunPurpose(ctxWith(galaxy(true)), "h1", MAPPED_FASTQC, NOTE)).toBe(4);
  });

  it("counts each requested dataset once, however the reply lists it", async () => {
    const client = mockClient({
      PUT: () => ({ data: kept(["d1", "d1", "d9"]), response: { status: 200 } }),
    });
    expect(await saveRunPurpose(ctxWith(client), "h1", { outputs: [{ id: "d1" }] }, NOTE)).toBe(1);
  });

  it("passes over a collection list that is not a list", async () => {
    const reply = { outputs: [{ id: "d1" }], output_collections: true, implicit_collections: "c1" };
    const puts: [string, unknown, unknown][] = [];
    expect(await saveRunPurpose(ctxWith(galaxy(true, puts)), "h1", reply, NOTE)).toBe(1);
    expect(puts).toHaveLength(1);
  });

  it("reaches every dataset in one request, and a failed purpose is not a failed run", async () => {
    const outputs = Array.from({ length: 150 }, (_, n) => ({ id: `d${n}` }));
    const puts: [string, unknown, unknown][] = [];
    expect(await saveRunPurpose(ctxWith(galaxy(true, puts)), "h1", { outputs }, NOTE)).toBe(150);
    expect(puts).toHaveLength(1);
    const refused = mockClient({
      PUT: () => ({ error: "no", response: { status: 403 } }),
    });
    expect(await saveRunPurpose(ctxWith(refused), "h1", { outputs }, NOTE)).toBe(0);
  });
});
