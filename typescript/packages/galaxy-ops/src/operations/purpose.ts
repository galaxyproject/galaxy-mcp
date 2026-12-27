import type { GalaxyContext } from "../context";
import { GalaxyValidationError } from "../errors";
import { legacyPut } from "../legacy";
import { pyStrip } from "../python-str";

/**
 * A purpose is why a run was submitted or what a history is for, saved as an annotation so
 * it stays next to the result in Galaxy. The prefix marks the notes these tools wrote. The
 * checks and sentences are the Python server's word for word (server.py, _purpose_note);
 * change both.
 */
export const PURPOSE_NOTE_PREFIX = "AI assistant: ";
export const ITEM_PURPOSE_MAX_CHARS = 300;
export const HISTORY_PURPOSE_MAX_CHARS = 1000;
// Control characters, and the line and paragraph separators, which also break a line.
// eslint-disable-next-line no-control-regex
const CONTROL_CHARACTER = /[\x00-\x1f\x7f-\x9f\u2028\u2029]/;

/** The annotation a purpose is saved as, or null without one. Refused before sending. */
export function purposeNote(purpose: string | null | undefined, maxChars: number): string | null {
  if (!purposeGiven(purpose)) return null;
  // A note read back from Galaxy and sent again starts with the prefix already.
  const given = pyStrip(purpose);
  const text = given.startsWith(PURPOSE_NOTE_PREFIX) ? given.slice(PURPOSE_NOTE_PREFIX.length) : given;
  // Code points, as Python's len counts them.
  if ([...text].length > maxChars || CONTROL_CHARACTER.test(text)) {
    throw new GalaxyValidationError(
      `purpose must be one paragraph of 1 to ${maxChars} characters, without line breaks or ` +
        "control characters. Nothing was sent to Galaxy.",
    );
  }
  return PURPOSE_NOTE_PREFIX + text;
}

/** Whether a purpose was given: an empty one means none. */
export const purposeGiven = (purpose: string | null | undefined): purpose is string =>
  purpose != null && pyStrip(purpose) !== "";

/** The ids of the records in one of a tool run reply's lists, in order, each once. */
function itemIds(items: unknown): string[] {
  const ids: string[] = [];
  for (const item of Array.isArray(items) ? items : []) {
    const id = item !== null && typeof item === "object" ? (item as { id?: unknown }).id : undefined;
    if (typeof id === "string" && id && !ids.includes(id)) ids.push(id);
  }
  return ids;
}

const contentsPath = (historyId: string, ...rest: string[]) =>
  ["/api/histories", historyId, "contents", ...rest].map((part, n) => (n ? encodeURIComponent(part) : part)).join("/");

/**
 * Annotate the outputs a run reply lists with its purpose; how many kept it.
 *
 * The datasets take one batch update, which also reaches a run mapped over hundreds of
 * elements; asked for keys=id,annotation, Galaxy answers with each dataset's annotation, so
 * only the ones that kept the purpose count. The batch reply never shows a collection's
 * annotation, so each output collection takes its own update and counts when Galaxy answers
 * with the annotation: Galaxy older than 27.0 drops it and answers {}. The datasets of a
 * collection Galaxy fills only when the job ends are not in the reply, and are not
 * annotated. A purpose that fails is never a reason to fail the run, which has already been
 * submitted.
 */
export async function saveRunPurpose(
  ctx: GalaxyContext,
  historyId: string,
  reply: unknown,
  note: string,
): Promise<number> {
  const r = (reply !== null && typeof reply === "object" ? reply : {}) as Record<string, unknown>;
  let saved = 0;
  const datasets = itemIds(r["outputs"]);
  if (datasets.length) {
    try {
      const kept = await legacyPut<unknown>(ctx, contentsPath(historyId), {
        params: { query: { keys: "id,annotation" } },
        body: {
          items: datasets.map((id) => ({
            history_content_type: "dataset",
            id,
          })),
          annotation: note,
        },
      });
      // Each requested dataset counts once, however Galaxy's reply lists it.
      const counted = new Set<string>();
      for (const item of Array.isArray(kept) ? kept : []) {
        if (item === null || typeof item !== "object") continue;
        const { id, annotation } = item as { id?: unknown; annotation?: unknown };
        if (typeof id === "string" && datasets.includes(id) && annotation === note) counted.add(id);
      }
      saved += counted.size;
    } catch {
      // The run stands; the sentence says how many outputs kept the purpose.
    }
  }
  const collections = itemIds([
    ...(Array.isArray(r["output_collections"]) ? r["output_collections"] : []),
    ...(Array.isArray(r["implicit_collections"]) ? r["implicit_collections"] : []),
  ]);
  for (const collectionId of collections) {
    try {
      const updated = await legacyPut<Record<string, unknown>>(
        ctx,
        contentsPath(historyId, "dataset_collections", collectionId),
        { body: { annotation: note } },
      );
      if (updated?.["annotation"] === note) saved += 1;
    } catch {
      // As above.
    }
  }
  return saved;
}

/** The clause run_tool's sentence ends with when a purpose was given. */
export const purposeClause = (saved: number): string =>
  saved ? `. Purpose saved on ${saved} output(s).` : ". The purpose could not be saved on the outputs.";
