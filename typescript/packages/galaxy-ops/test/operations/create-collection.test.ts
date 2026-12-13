/**
 * create_collection posts what bioblend's histories.create_dataset_collection posts:
 * POST /api/histories/{id}/contents with type "dataset_collection" and copy_elements, so
 * the datasets are copied into the collection and the originals stay where they are.
 */
import { describe, it, expect } from "vitest";
import { z } from "zod";
import { createCollection, createCollectionOp, collectionElementIdentifiers } from "../../src/operations/create-collection";
import { GalaxyConnectionError, GalaxyValidationError } from "../../src/errors";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

const CREATED = {
  id: "c1",
  hid: 7,
  name: "Samples",
  collection_type: "list:paired",
  element_count: 2,
  history_id: "h1",
};

describe("create_collection", () => {
  it("is a write op on collections", () => {
    expect(createCollectionOp.readOnly).toBe(false);
    expect(createCollectionOp.domain).toBe("collections");
  });

  it("posts a list:paired as a pair per sample, copying the datasets", async () => {
    let captured: { path: string; body: unknown } | undefined;
    const client = mockClient({
      POST: (path, init) => {
        captured = { path, body: init?.body };
        return { data: CREATED, response: { status: 200 } };
      },
    });
    const out = await createCollection(
      {
        historyId: "h1",
        name: " Samples ",
        collectionType: "list:paired",
        elements: [
          { name: "s1", forward: "f1", reverse: "r1" },
          { name: "s2", forward: "f2", reverse: "r2" },
        ],
      },
      ctxWith(client),
    );
    expect(captured?.path).toBe("/api/histories/h1/contents");
    expect(captured?.body).toEqual({
      name: "Samples",
      type: "dataset_collection",
      collection_type: "list:paired",
      copy_elements: true,
      element_identifiers: [
        {
          name: "s1",
          src: "new_collection",
          collection_type: "paired",
          element_identifiers: [
            { name: "forward", src: "hda", id: "f1" },
            { name: "reverse", src: "hda", id: "r1" },
          ],
        },
        {
          name: "s2",
          src: "new_collection",
          collection_type: "paired",
          element_identifiers: [
            { name: "forward", src: "hda", id: "f2" },
            { name: "reverse", src: "hda", id: "r2" },
          ],
        },
      ],
    });
    expect(out).toEqual({ id: "c1", hid: 7, name: "Samples", collection_type: "list:paired", element_count: 2, history_id: "h1" });
  });

  it("builds a list and a single pair", () => {
    expect(collectionElementIdentifiers("list", [{ name: "a", dataset: "d" }])).toEqual([{ name: "a", src: "hda", id: "d" }]);
    expect(collectionElementIdentifiers("paired", [{ forward: "f", reverse: "r" }])).toEqual([
      { name: "forward", src: "hda", id: "f" },
      { name: "reverse", src: "hda", id: "r" },
    ]);
  });

  it.each([
    ["list", [], "elements must name at least one element."],
    ["list", [{ name: "a", file: "d" }], "An element takes name, dataset, forward and reverse; got 'file'."],
    ["list", [{ name: "a", dataset: " " }], "An element's name, dataset, forward and reverse must not be empty."],
    ["list", [{ dataset: "d" }], "Every element of a list collection needs a name."],
    ["list", [{ name: "a", dataset: "d" }, { name: "a", dataset: "e" }], "Element names must be unique."],
    ["list", [{ name: "a", forward: "f" }], "Each list element takes a name and a dataset."],
    ["paired", [{ forward: "f", reverse: "r" }, { forward: "g", reverse: "s" }], "A paired collection takes exactly one element with forward and reverse, and no name."],
    ["paired", [{ name: "s1", forward: "f", reverse: "r" }], "A paired collection takes exactly one element with forward and reverse, and no name."],
    ["list:paired", [{ name: "a", forward: "f" }], "Each list:paired element takes a name, forward and reverse."],
  ] as const)("refuses a %s it cannot describe before sending: %j", async (collectionType, elements, sentence) => {
    let sent = false;
    const client = mockClient({ POST: () => ((sent = true), { data: CREATED, response: { status: 200 } }) });
    const failure = await createCollection(
      { historyId: "h1", name: "x", collectionType, elements: elements as never },
      ctxWith(client),
    ).catch((e: unknown) => e);
    expect(failure).toBeInstanceOf(GalaxyValidationError);
    expect((failure as Error).message).toBe(`${sentence} Nothing was sent to Galaxy.`);
    expect(sent).toBe(false);
  });

  it("keeps an element's own __proto__ key through parsing, so it is refused like any unknown key", () => {
    const parsed = z
      .object(createCollectionOp.input)
      .parse(JSON.parse('{"historyId":"h1","name":"x","collectionType":"list","elements":[{"name":"a","dataset":"d","__proto__":"extra"}]}'));
    expect(() => collectionElementIdentifiers(parsed.collectionType, parsed.elements)).toThrow(
      "An element takes name, dataset, forward and reverse; got '__proto__'. Nothing was sent to Galaxy.",
    );
  });

  it.each(["", " "])("refuses an empty history id %j before sending", async (historyId) => {
    let sent = false;
    const client = mockClient({ POST: () => ((sent = true), { data: CREATED, response: { status: 200 } }) });
    await expect(
      createCollection({ historyId, name: "x", collectionType: "list", elements: [{ name: "a", dataset: "d" }] }, ctxWith(client)),
    ).rejects.toThrow(new GalaxyValidationError("history_id must not be empty. Nothing was sent to Galaxy."));
    expect(sent).toBe(false);
  });

  it("refuses an empty name and more elements than the cap", async () => {
    const client = mockClient({});
    await expect(
      createCollection({ historyId: "h1", name: " ", collectionType: "list", elements: [{ name: "a", dataset: "d" }] }, ctxWith(client)),
    ).rejects.toThrow("name must not be empty. Nothing was sent to Galaxy.");
    const many = Array.from({ length: 501 }, (_, n) => ({ name: `s${n}`, dataset: `d${n}` }));
    await expect(
      createCollection({ historyId: "h1", name: "x", collectionType: "list", elements: many }, ctxWith(client)),
    ).rejects.toThrow("A collection takes at most 500 elements in one call; got 501. Nothing was sent to Galaxy.");
  });

  it("turns Galaxy's 400 into a validation failure that keeps the reply's facts", async () => {
    const client = mockClient({
      POST: () => ({
        // A 16-hex id that does not decrypt; a shorter one is refused earlier, as 400008.
        error: { err_msg: "Wrong  id ( 0123456789abcdef ) specified, unable to decode.", err_code: 400009 },
        response: { status: 400 },
      }),
    });
    const failure = await createCollection(
      { historyId: "h1", name: "x", collectionType: "list", elements: [{ name: "a", dataset: "0123456789abcdef" }] },
      ctxWith(client),
    ).catch((e: unknown) => e);
    expect(failure).toBeInstanceOf(GalaxyValidationError);
    expect((failure as GalaxyValidationError).http?.status).toBe(400);
    expect((failure as Error).cause).toBeInstanceOf(GalaxyConnectionError);
  });
});
