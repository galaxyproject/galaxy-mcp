/**
 * Read a chosen set of a history's datasets by id, in the order they were chosen.
 *
 * Not an operation: nothing registers it as a tool, so the shared surface and its parity with
 * the Python server are unchanged. It is the read behind galaxy-mcp's optional
 * `show_datasets` card, where an agent picks the datasets and Galaxy supplies what they are.
 *
 * It asks the contents index for exactly these datasets with its `type_id-in` filter, so a
 * chosen id from another history simply does not come back. The legacy `?ids=` filter would
 * be the obvious read, but Galaxy (26.1) decodes those ids twice and rejects every one. An id
 * Galaxy cannot decode at all fails the read with Galaxy's own message.
 */
import type { GalaxyContext } from "./context";
import { GalaxyValidationError, httpError } from "./errors";

export const MAX_SELECTED_DATASETS = 20;
/** Long enough for any real dataset name; a longer one is cut so twenty always fit the budget. */
const MAX_NAME_LENGTH = 200;

export interface SelectedDatasetsArgs {
  historyId: string;
  /** Dataset ids as get_history_contents reports them (`id`, not `hid`). */
  datasetIds: string[];
}

export interface SelectedDatasetFields {
  id: string;
  hid?: number;
  name?: string;
  extension?: string;
  state?: string;
  deleted?: boolean;
  visible?: boolean;
  create_time?: string;
  update_time?: string;
  file_size?: number;
  /** Galaxy's own flag; absent when Galaxy did not send it. */
  accessible?: boolean;
  /** Set when `name` was cut to MAX_NAME_LENGTH characters. */
  name_truncated?: boolean;
}

/**
 * One chosen id and what became of it: `available` with its fields; `inaccessible` when Galaxy
 * returned it but says the user cannot access it; `unavailable` when it did not come back from
 * this history at all (not there, or deleted from the database). Every id is looked up as a
 * dataset, and collections and datasets share one encoded id space, so a collection's id can
 * come back as an unrelated dataset of the same history rather than as `unavailable`.
 */
export interface SelectedDataset {
  id: string;
  status: "available" | "inaccessible" | "unavailable";
  dataset?: SelectedDatasetFields;
}

export interface SelectedDatasets {
  history_id: string;
  selected: SelectedDataset[];
  available: number;
}

const FIELDS = ["hid", "name", "extension", "state", "deleted", "visible", "create_time", "update_time", "file_size", "accessible"] as const;

function project(item: Record<string, unknown>, id: string): SelectedDatasetFields {
  const out: Record<string, unknown> = { id };
  for (const key of FIELDS) if (item[key] !== undefined && item[key] !== null) out[key] = item[key];
  if (typeof out.name === "string" && out.name.length > MAX_NAME_LENGTH) {
    out.name = out.name.slice(0, MAX_NAME_LENGTH);
    out.name_truncated = true;
  }
  return out as unknown as SelectedDatasetFields;
}

/**
 * Ids per contents request: 50 ids of 32 hex digits keep the request line well under the 8 kB a
 * proxy commonly allows (usegalaxy.eu answers 414 beyond it).
 */
export const IDS_PER_READ = 50;

/**
 * A history's datasets with these ids, with these keys, whatever the history's size, in one
 * request per IDS_PER_READ ids, stopping when `signal` aborts. An id that is not in the history
 * does not come back; one Galaxy cannot decode fails the read with a 400. server.py's _read_history_datasets is the same read.
 */
export async function readHistoryDatasets(
  ctx: GalaxyContext,
  historyId: string,
  ids: string[],
  keys: readonly string[],
  signal?: AbortSignal,
): Promise<Record<string, unknown>[]> {
  const rows: Record<string, unknown>[] = [];
  for (let start = 0; start < ids.length; start += IDS_PER_READ) {
    signal?.throwIfAborted();
    const batch = ids.slice(start, start + IDS_PER_READ);
    const { data, error, response } = await ctx.client.GET("/api/histories/{history_id}/contents", {
      signal,
      params: {
        path: { history_id: historyId },
        query: {
          v: "dev",
          q: ["type_id-in"],
          qv: [batch.map((id) => `dataset-${id}`).join(",")],
          keys: keys.join(","),
        },
      },
    });
    if (error || !Array.isArray(data)) throw httpError(response, error);
    rows.push(...(data as Record<string, unknown>[]));
  }
  return rows;
}

export async function getSelectedDatasets(args: SelectedDatasetsArgs, ctx: GalaxyContext): Promise<SelectedDatasets> {
  // A repeated id is shown once, where it was first chosen.
  const ids = [...new Set(args.datasetIds)];
  if (ids.length === 0) throw new GalaxyValidationError("dataset_ids must name at least one dataset");
  if (ids.length > MAX_SELECTED_DATASETS) {
    throw new GalaxyValidationError(`dataset_ids can name at most ${MAX_SELECTED_DATASETS} datasets (got ${ids.length})`);
  }

  const returned = new Map<string, Record<string, unknown>>();
  for (const item of await readHistoryDatasets(ctx, args.historyId, ids, ["id", ...FIELDS])) {
    if (typeof item?.id === "string") returned.set(item.id, item);
  }
  const selected = ids.map((id): SelectedDataset => {
    const item = returned.get(id);
    if (!item) return { id, status: "unavailable" };
    // Galaxy's inaccessible view still names the item, so it is shown; only an explicit
    // `accessible: true` counts as access.
    return { id, status: item.accessible === true ? "available" : "inaccessible", dataset: project(item, id) };
  });
  return { history_id: args.historyId, selected, available: selected.filter((s) => s.status === "available").length };
}
