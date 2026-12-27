import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyValidationError } from "../errors";
import { legacyGet, legacyPut } from "../legacy";
import { pyStrip } from "../python-str";
import { HISTORY_PURPOSE_MAX_CHARS, ITEM_PURPOSE_MAX_CHARS, PURPOSE_NOTE_PREFIX, purposeNote } from "./purpose";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

export interface UpdatedPurpose {
  updated: string[];
  kept: string[];
  missing: string[];
  /** How many of `kept` Galaxy gave no note for. The envelope says it in the message only. */
  hidden: number;
  /** How many notes were written that Galaxy's reply did not show. The envelope says it in the message only. */
  unshown: number;
}

/** The named datasets' notes are read this many ids to a request, so that no query string grows long. */
const IDS_PER_READ = 20;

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
  if (pyStrip(historyId) === "") throw new GalaxyValidationError("history_id is empty. Nothing was sent to Galaxy.");
  // An empty list is not "no list": it must not fall through to the history's note.
  if (datasetIds?.length === 0) {
    throw new GalaxyValidationError("dataset_ids must name at least one dataset. Nothing was sent to Galaxy.");
  }
  const named = datasetIds ? [...new Set(datasetIds)] : null;
  const note = purposeNote(purpose, named ? ITEM_PURPOSE_MAX_CHARS : HISTORY_PURPOSE_MAX_CHARS);
  if (note === null) throw new GalaxyValidationError("purpose is empty. Nothing was sent to Galaxy.");
  const history = `/api/histories/${encodeURIComponent(historyId)}`;

  const items: Annotated[] = [];
  if (named) {
    for (let start = 0; start < named.length; start += IDS_PER_READ) {
      const batch = named.slice(start, start + IDS_PER_READ);
      const query = {
        keys: "id,annotation",
        v: "dev",
        limit: batch.length,
        q: ["type_id-in"],
        qv: [batch.map((id) => `dataset-${id}`).join(",")],
      };
      items.push(...(await legacyGet<Annotated[]>(ctx, `${history}/contents`, { params: { query } })));
    }
  } else {
    items.push(await legacyGet<Annotated>(ctx, history, { params: { query: { keys: "id,annotation" } } }));
  }
  const notes = new Map(items.map((item) => [item.id, item.annotation]));
  const asked = named ?? [...notes.keys()];
  const found = asked.filter((id) => notes.has(id));
  // Galaxy leaves the annotation out for a dataset whose data the user may not read, yet would
  // overwrite it: such a note may be a person's, so it is left.
  const hidden = found.filter((id) => notes.get(id) === undefined);
  const writable = found.filter(
    (id) => !hidden.includes(id) && (notes.get(id) || PURPOSE_NOTE_PREFIX).startsWith(PURPOSE_NOTE_PREFIX),
  );

  // Asked for keys=id,annotation, Galaxy answers with each note it kept: only those count.
  let replied: Annotated[] = [];
  if (writable.length) {
    const query = { keys: "id,annotation" };
    if (named) {
      const contents = writable.map((id) => ({ history_content_type: "dataset", id }));
      replied = await legacyPut<Annotated[]>(ctx, `${history}/contents`, {
        params: { query },
        body: { items: contents, annotation: note },
      });
    } else {
      replied = [await legacyPut<Annotated>(ctx, history, { params: { query }, body: { annotation: note } })];
    }
  }
  const saved = new Set(replied.filter((item) => item.annotation === note).map((item) => item.id));
  const updated = writable.filter((id) => saved.has(id));
  return {
    updated,
    kept: found.filter((id) => !writable.includes(id)),
    missing: asked.filter((id) => !notes.has(id)),
    hidden: hidden.length,
    unshown: writable.length - updated.length,
  };
}

export const updatePurposeOp: Operation<typeof input, UpdatedPurpose> = {
  name: "update_purpose",
  domain: "histories",
  summary:
    "Rewrite the note on a history or its datasets, e.g. to add what was found. Use it when the plan changes " +
    "or the analysis ends, and for datasets that have no note. A note that does not start with " +
    '"AI assistant: " is left as it is. Otherwise the whole note is replaced, with anything a person added to ' +
    "it: read it first (annotation in get_history_details or get_dataset_details) and repeat what still holds.",
  input,
  readOnly: false,
  run,
  // server.py, update_purpose.
  project: ({ updated, kept, missing, hidden, unshown }) => ({
    data: { updated, kept, missing },
    message:
      `Updated ${updated.length} note(s).` +
      (unshown ? ` Galaxy's reply did not show the note on ${unshown}.` : "") +
      (kept.length > hidden ? ` Left ${kept.length - hidden} that did not start with "${PURPOSE_NOTE_PREFIX}".` : "") +
      (hidden ? ` Left ${hidden} whose note Galaxy did not show.` : "") +
      (missing.length ? ` No such dataset in this history: ${missing.length}.` : ""),
  }),
  failure: {
    shape: (facts) => (facts.method === "GET" ? "raise-for-status" : "bioblend-write"),
    action: "Update purpose",
    context: (i) => ({ history_id: i.historyId }),
  },
};

register(updatePurposeOp as AnyOperation);

export const updatePurpose = (i: In, ctx: GalaxyContext) => runOperation(updatePurposeOp, i, ctx);
