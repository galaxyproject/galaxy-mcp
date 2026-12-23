import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyValidationError } from "../errors";
import { legacyGet, legacyPut } from "../legacy";
import { HISTORY_PURPOSE_MAX_CHARS, ITEM_PURPOSE_MAX_CHARS, PURPOSE_NOTE_PREFIX, purposeNote } from "./purpose";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

export interface UpdatedPurpose {
  updated: string[];
  kept: string[];
  missing: string[];
}

const input = {
  historyId: z.string().describe("Encoded id of the history"),
  purpose: z
    .string()
    .describe(
      "The new note, in place of the old one: what the history or dataset is for and, once known, what was found. " +
        "One paragraph, at most 1000 characters for a history and 300 for datasets. No personal details",
    ),
  datasetIds: z
    .array(z.string())
    .nullish()
    .describe("Encoded ids of datasets in that history, not collections, to write the note on them instead of the history"),
};
type In = { historyId: string; purpose: string; datasetIds?: string[] | null };
type Annotated = { id: string; annotation?: string | null };

async function run({ historyId, purpose, datasetIds }: In, ctx: GalaxyContext): Promise<UpdatedPurpose> {
  // An empty list is not "no list": it must not fall through to the history's note.
  if (datasetIds?.length === 0) {
    throw new GalaxyValidationError("dataset_ids must name at least one dataset. Nothing was sent to Galaxy.");
  }
  const named = datasetIds ? [...new Set(datasetIds)] : null;
  const note = purposeNote(purpose, named ? ITEM_PURPOSE_MAX_CHARS : HISTORY_PURPOSE_MAX_CHARS);
  if (note === null) throw new GalaxyValidationError("purpose is empty. Nothing was sent to Galaxy.");
  const history = `/api/histories/${encodeURIComponent(historyId)}`;

  const items = named
    ? await legacyGet<Annotated[]>(ctx, `${history}/contents`, {
        params: {
          query: {
            keys: "id,annotation",
            v: "dev",
            limit: named.length,
            q: ["type_id-in"],
            qv: [named.map((id) => `dataset-${id}`).join(",")],
          },
        },
      })
    : [await legacyGet<Annotated>(ctx, history, { params: { query: { keys: "id,annotation" } } })];
  const notes = new Map(items.map((item) => [item.id, item.annotation ?? ""]));
  const asked = named ?? [...notes.keys()];
  const found = asked.filter((id) => notes.has(id));
  const updated = found.filter((id) => !notes.get(id) || notes.get(id)!.startsWith(PURPOSE_NOTE_PREFIX));

  if (updated.length) {
    if (named) {
      const contents = updated.map((id) => ({ history_content_type: "dataset", id }));
      await legacyPut(ctx, `${history}/contents`, {
        params: { query: { keys: "id" } },
        body: { items: contents, annotation: note },
      });
    } else {
      await legacyPut(ctx, history, { params: { query: { keys: "id" } }, body: { annotation: note } });
    }
  }
  return {
    updated,
    kept: found.filter((id) => !updated.includes(id)),
    missing: asked.filter((id) => !notes.has(id)),
  };
}

export const updatePurposeOp: Operation<typeof input, UpdatedPurpose> = {
  name: "update_purpose",
  domain: "histories",
  summary:
    "Rewrite the note on a history or its datasets, e.g. to add what was found. Use it when the plan changes " +
    "or the analysis ends, and for datasets that have no note. A note that does not start with " +
    '"AI assistant: " is left as it is.',
  input,
  readOnly: false,
  run,
  // server.py, update_purpose.
  project: ({ updated, kept, missing }) => ({
    message:
      `Updated ${updated.length} note(s).` +
      (kept.length ? ` Left ${kept.length} that did not start with "${PURPOSE_NOTE_PREFIX}".` : "") +
      (missing.length ? ` Not in this history: ${missing.length}.` : ""),
  }),
  failure: {
    shape: (facts) => (facts.method === "GET" ? "raise-for-status" : "bioblend-write"),
    action: "Update purpose",
    context: (i) => ({ history_id: i.historyId }),
  },
};

register(updatePurposeOp as AnyOperation);

export const updatePurpose = (i: In, ctx: GalaxyContext) => runOperation(updatePurposeOp, i, ctx);
