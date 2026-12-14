import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyConnectionError, GalaxyError, GalaxyNotFoundError, GalaxyValidationError } from "../errors";
import { pyFormatError } from "../python-failure";
import { DATASET_TERMINAL_STATES } from "../terminal-states";
import { isEncodedId } from "./encoded-id";
import { getJson, LOOKS_LIKE_HID } from "./get-run-status";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

// A dataset is still on its way to an answer until it reaches one of Galaxy's terminal states,
// or is paused -- which it stays until somebody acts, as do the failed ones. Word for word as
// server.py's _wait_pending and _WAIT_FAILED.
const pending = (state: string) =>
  state !== "paused" && !(DATASET_TERMINAL_STATES as readonly string[]).includes(state);
const FAILED = new Set(["error", "failed_metadata", "paused", "discarded"]);
export const WAIT_POLL_MS = 3000;
const PAGE = 1000;
const KEYS = ["id", "hid", "name", "state", "deleted", "accessible"];
const LISTED = 50;
const MAX_IDS = 200;
/**
 * Ids per contents request: 50 ids of 32 hex digits keep the request line well under the 8 kB a
 * proxy commonly allows (usegalaxy.eu answers 414 beyond it).
 */
const IDS_PER_READ = 50;

export interface WaitItem {
  id: string;
  hid?: number;
  name?: string;
  state: string;
}

export interface WaitSummary {
  done: boolean;
  ready: number;
  processing: number;
  failed: number;
  /** Finished with no data: Galaxy counts these as done. */
  empty: number;
  /** Not ready: Galaxy has not fetched their data. */
  deferred: number;
  missing: string[];
  waited_seconds: number;
  items: WaitItem[];
}

/**
 * Without ids, the history's non-deleted datasets, newest first, page by page: the one read
 * that has to find what is processing. With ids, those datasets alone. Null when `deadline`
 * passes before every answer is in: each request is given only the time left. A dataset the
 * caller cannot access is left out, as a deleted one is: Galaxy's inaccessible view still gives
 * its state, but nobody can use what it holds. Only an explicit `accessible: true` counts as
 * access, as in getSelectedDatasets.
 */
async function readDatasets(
  ctx: GalaxyContext,
  historyId: string,
  ids: string[] | null,
  deadline: number,
): Promise<WaitItem[] | null> {
  const left = deadline - Date.now();
  if (left <= 0) return null;
  const time = new AbortController();
  const timer = setTimeout(() => time.abort(), left);
  const stop = () => time.abort();
  ctx.signal?.addEventListener("abort", stop, { once: true });
  if (ctx.signal?.aborted) stop();
  let rows: unknown[];
  try {
    rows =
      ids === null
        ? await readHistory(ctx, historyId, time.signal)
        : await readNamed(ctx, historyId, ids, time.signal);
  } catch (err) {
    if (time.signal.aborted) return null;
    const status = err instanceof GalaxyError ? err.http?.status : undefined;
    if (status === 400 && ids !== null) {
      throw new GalaxyValidationError(
        `Galaxy could not decode history_id '${historyId}' or one of dataset_ids. Take the ` +
          "history's id from get_histories and each dataset's id from get_history_contents.",
      );
    }
    if (status === 400 || status === 404) {
      throw new GalaxyNotFoundError(`Galaxy has no history with id '${historyId}'. Take the id from get_histories.`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
    ctx.signal?.removeEventListener("abort", stop);
  }
  if (time.signal.aborted) return null;
  return rows.flatMap((raw) => {
    const value = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
    if (typeof value.id !== "string" || value.deleted === true || value.accessible !== true) return [];
    // Keys in the other server's order: id, hid, name, state.
    return [
      {
        id: value.id,
        ...(typeof value.hid === "number" && Number.isInteger(value.hid) && { hid: value.hid }),
        ...(typeof value.name === "string" && { name: value.name }),
        state: typeof value.state === "string" ? value.state : "unknown",
      },
    ];
  });
}

/** Refuse, before anything is sent, a value that cannot name a dataset. */
function checkDatasetId(value: string): void {
  if (LOOKS_LIKE_HID.test(value.trim())) {
    throw new GalaxyValidationError(
      `'${value}' looks like a history item number (hid), not a dataset id. Pass each ` +
        "dataset's id as get_history_contents reports it. Nothing was sent to Galaxy.",
    );
  }
  if (!isEncodedId(value)) {
    throw new GalaxyValidationError(
      `'${value}' is not a Galaxy id: Galaxy's ids are hex strings, as get_history_contents ` +
        "reports them. Nothing was sent to Galaxy.",
    );
  }
}

/**
 * One read of a history's contents: its rows, or a refusal of a reply that is not a list of
 * them (server.py's _wait_rows), so a state is never read off anything else.
 */
async function readRows(
  ctx: GalaxyContext,
  historyId: string,
  query: Record<string, unknown>,
  signal: AbortSignal,
): Promise<unknown[]> {
  signal.throwIfAborted();
  const path = "/api/histories/{history_id}/contents";
  const init = { signal, params: { path: { history_id: historyId }, query: { v: "dev", ...query } } };
  const rows = await getJson(ctx, path, init, "Wait for datasets", UNCONFIRMED);
  if (!Array.isArray(rows)) {
    throw new GalaxyConnectionError(
      `Galaxy answered the read of the datasets of history '${historyId}' with something that ` +
        `is not a list of them, so no state was read from it. ${UNCONFIRMED}`,
    );
  }
  return rows;
}

/**
 * The datasets with these ids, whatever the history's size, in one request per IDS_PER_READ
 * ids. An id that is not in the history does not come back; one Galaxy cannot decode fails
 * the read with a 400. server.py's _read_history_datasets.
 */
async function readNamed(ctx: GalaxyContext, historyId: string, ids: string[], signal: AbortSignal) {
  const rows: unknown[] = [];
  for (let start = 0; start < ids.length; start += IDS_PER_READ) {
    const batch = ids.slice(start, start + IDS_PER_READ);
    const qv = batch.map((id) => `dataset-${id}`).join(",");
    rows.push(...(await readRows(ctx, historyId, { q: ["type_id-in"], qv: [qv], keys: KEYS.join(",") }, signal)));
  }
  return rows;
}

/** A row's hid to page by, leaving out the -1 Galaxy answers for a dataset with no hid, which no later page would hold. */
const hidOf = (row: unknown): number | null => {
  const hid = (row as { hid?: unknown } | null)?.hid;
  return typeof hid === "number" && Number.isInteger(hid) && hid !== -1 ? hid : null;
};

/**
 * Every page of the history's datasets, newest first. Paged by hid, not by offset: each page
 * after the first asks for the hids at or below the lowest one the last page held, so a dataset
 * deleted or added between two pages moves nothing over the boundary. A dataset at the boundary
 * comes back twice and is kept once. server.py's _wait_read_history.
 */
async function readHistory(ctx: GalaxyContext, historyId: string, signal: AbortSignal): Promise<unknown[]> {
  const rows: unknown[] = [];
  const seen = new Set<string>();
  let below: number | null = null;
  for (;;) {
    const q = ["deleted", "history_content_type"];
    const qv = ["false", "dataset"];
    if (below !== null) q.push("hid-le"), qv.push(String(below));
    const page = await readRows(
      ctx,
      historyId,
      { order: "hid-dsc", limit: PAGE, keys: KEYS.join(","), q, qv },
      signal,
    );
    for (const row of page) {
      const id = (row as { id?: unknown } | null)?.id;
      if (typeof id === "string") {
        if (seen.has(id)) continue;
        seen.add(id);
      }
      rows.push(row);
    }
    if (page.length < PAGE) return rows;
    const hids = page.map(hidOf).filter((hid): hid is number => hid !== null);
    const lowest = hids.length ? Math.min(...hids) : null;
    // A full page with no hid to go on, or all at the hid it started from, cannot be followed:
    // the rest of the history would be skipped or read forever.
    if (lowest === null || lowest === below) {
      throw new GalaxyConnectionError(
        `Galaxy answered the datasets of history '${historyId}' in pages that cannot be followed ` +
          `by hid, so no state was read from them. ${UNCONFIRMED}`,
      );
    }
    below = lowest;
  }
}

/** Said after a failed read, as server.py's wait_for_datasets says it. */
const UNCONFIRMED = "Their states are unconfirmed; call wait_for_datasets again.";

function summarize(datasets: WaitItem[], wanted: string[], waited: number): WaitSummary {
  const byId = new Map(datasets.map((dataset) => [dataset.id, dataset]));
  const chosen = wanted.flatMap((id) => byId.get(id) ?? []);
  const processing = chosen.filter((d) => pending(d.state));
  const failed = chosen.filter((d) => FAILED.has(d.state));
  // Galaxy counts an empty dataset as finished; a deferred one has no data yet.
  const empty = chosen.filter((d) => d.state === "empty");
  const deferred = chosen.filter((d) => d.state === "deferred");
  return {
    done: processing.length === 0,
    ready: chosen.filter((d) => d.state === "ok").length,
    processing: processing.length,
    failed: failed.length,
    empty: empty.length,
    deferred: deferred.length,
    missing: wanted.filter((id) => !byId.has(id)),
    waited_seconds: waited,
    items: [...failed, ...processing, ...deferred, ...empty].slice(0, LISTED),
  };
}

function message(summary: WaitSummary, everything: boolean): string {
  let missing = "";
  if (summary.missing.length) {
    missing = ` ${summary.missing.length} requested id(s) were not found in this history, or are not accessible to you.`;
  }
  if (!summary.done) {
    return (
      `${summary.processing} dataset(s) still processing after ${summary.waited_seconds}s.${missing} ` +
      "Call wait_for_datasets again to keep waiting, and continue the user's request when they " +
      "are ready; do not ask the user to watch them."
    );
  }
  let notes = "";
  if (summary.empty) notes += ` ${summary.empty} dataset(s) finished but are empty.`;
  if (summary.deferred) notes += ` ${summary.deferred} dataset(s) are deferred and not ready.`;
  if (notes) {
    const listed = summary.items.length;
    const shown = summary.failed + summary.processing + summary.deferred + summary.empty;
    notes += listed === shown ? " Their states are in items." : ` Their states are in items, the first ${listed} of ${shown}.`;
  }
  if (summary.failed) {
    return (
      `Nothing is still processing, but ${summary.failed} dataset(s) failed, are paused or were discarded.${notes}${missing} ` +
      "Inspect them with get_job_details before continuing."
    );
  }
  if (notes) return `Nothing is still processing.${notes}${missing}`;
  if (everything) return `Nothing that was processing when this call began is still processing.${missing}`;
  return missing ? `${summary.ready} dataset(s) are ready.${missing}` : `All ${summary.ready} dataset(s) are ready.`;
}

/** Resolves after `ms`, or as soon as the signal aborts; either way it leaves no listener behind. */
function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) return resolve();
    const done = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal?.addEventListener("abort", done, { once: true });
  });
}

const input = {
  historyId: z.string().describe("Encoded id of the history that holds the datasets"),
  datasetIds: z
    .array(z.string())
    .nullish()
    .describe(
      "Encoded dataset (hda) ids to wait for, at most 200; not collection ids -- for a " +
        "collection, call get_run_status for the run that writes it. Omit to wait " +
        "for every dataset in the history that is still processing.",
    ),
  timeoutSeconds: z.number().int().default(30).describe("About how long to wait in this call, 1-45 seconds; default 30"),
};
type In = { historyId: string; datasetIds?: string[] | null; timeoutSeconds?: number };

async function run(i: In, ctx: GalaxyContext): Promise<WaitSummary> {
  // server.py, wait_for_datasets: refused there before anything is sent, in these words.
  const timeoutSeconds = i.timeoutSeconds ?? 30;
  if (!Number.isInteger(timeoutSeconds) || timeoutSeconds < 1 || timeoutSeconds > 45) {
    throw new GalaxyValidationError(
      `timeout_seconds must be 1 to 45; ${timeoutSeconds} was given. Nothing was sent to Galaxy.`,
    );
  }
  const datasetIds = i.datasetIds ?? null;
  if (datasetIds !== null && (datasetIds.length < 1 || datasetIds.length > MAX_IDS)) {
    throw new GalaxyValidationError(
      `dataset_ids takes 1 to ${MAX_IDS} ids; ${datasetIds.length} were given. Omit it ` +
        "to wait for every dataset still processing. Nothing was sent to Galaxy.",
    );
  }
  if (!isEncodedId(i.historyId)) {
    throw new GalaxyValidationError(
      `'${i.historyId}' is not a Galaxy id: Galaxy's ids are hex strings, as get_histories ` +
        "reports them. Nothing was sent to Galaxy.",
    );
  }

  for (const datasetId of datasetIds ?? []) checkDatasetId(datasetId);

  const started = Date.now();
  const deadline = started + timeoutSeconds * 1000;
  // Without ids, the datasets that were processing when the call began, so that datasets
  // added meanwhile do not extend the wait.
  // Galaxy decodes an id in either case and answers in lowercase: each id once, as answered.
  let wanted = datasetIds && [...new Set(datasetIds.map((id) => id.toLowerCase()))];
  let summary: WaitSummary | null = null;
  for (;;) {
    const datasets = await readDatasets(ctx, i.historyId, wanted, deadline);
    const now = Date.now();
    const waited = Math.round((now - started) / 1000);
    if (datasets === null) {
      if (summary === null) {
        throw new GalaxyConnectionError(
          `Galaxy did not answer for every dataset within ${timeoutSeconds}s. ${UNCONFIRMED}`,
        );
      }
      // A later read ran out: the last complete one stands.
      return { ...summary, waited_seconds: waited };
    }
    wanted ??= datasets.filter((d) => pending(d.state)).map((d) => d.id);
    summary = summarize(datasets, wanted, waited);
    if (summary.done || now + WAIT_POLL_MS > deadline || ctx.signal?.aborted) {
      return summary;
    }
    await pause(WAIT_POLL_MS, ctx.signal);
    // Cancelled while it paused: the last read stands, and nothing more is asked of Galaxy.
    if (ctx.signal?.aborted) return { ...summary, waited_seconds: Math.round((Date.now() - started) / 1000) };
  }
}

export const waitForDatasetsOp: Operation<typeof input, WaitSummary> = {
  name: "wait_for_datasets",
  domain: "datasets",
  summary:
    "Wait up to about timeoutSeconds (at most 45) for a history's uploads or job outputs to " +
    "finish. It then reports their states. Use it after starting uploads or jobs: call it again while done is false, " +
    "and continue with the next step as soon as the inputs are ready, instead of asking the " +
    "user to watch. Reads only; never changes Galaxy. Without datasetIds it waits for the " +
    "datasets that were still processing when the call began, so datasets added meanwhile do " +
    "not extend the wait.",
  input,
  run,
  project: (out, i) => ({ message: message(out, i.datasetIds == null) }),
  failure: {
    shape: "bioblend-get",
    sentence: (text, status) => `${pyFormatError("Wait for datasets", text, status)}. ${UNCONFIRMED}`,
  },
};

register(waitForDatasetsOp as AnyOperation);

export const waitForDatasets = (i: In, ctx: GalaxyContext) =>
  runOperation(waitForDatasetsOp, { ...i, timeoutSeconds: i.timeoutSeconds ?? 30 }, ctx);
