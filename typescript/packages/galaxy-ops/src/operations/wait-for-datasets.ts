import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyValidationError, httpError } from "../errors";
import { pyFormatError } from "../python-failure";
import { delay } from "../wait";
import { isEncodedId } from "./encoded-id";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

/**
 * Galaxy's Dataset.non_ready_states. A dataset in any other state stays in it until someone acts.
 * Shared with server.py's _DATASET_PROCESSING_STATES.
 */
const PROCESSING = ["new", "upload", "queued", "running", "setting_metadata"];
const MAX_DATASETS = 50;
const POLL_MS = 3000;

// server.py, _WAIT_BAD_ID: appended to a 400, byte for byte.
const BAD_ID =
  "Galaxy could not read one of the ids: history_id and dataset_ids take the id that " +
  "get_histories and get_history_contents report on this Galaxy, not an item's number in " +
  "the history (hid)";

export interface WaitedDataset {
  id: string;
  hid: number;
  name: string;
  state: string;
}

export interface DatasetsWait {
  done: boolean;
  datasets: WaitedDataset[];
  missing: string[];
  /** Others were processing than the 50 waited for. The envelope says it in the message only. */
  more: boolean;
}

/** The id, hid, name and state of a history's datasets that match one more filter. */
async function read(ctx: GalaxyContext, historyId: string, field: string, value: string): Promise<WaitedDataset[]> {
  const { data, error, response } = await ctx.client.GET("/api/histories/{history_id}/contents", {
    params: {
      path: { history_id: historyId },
      query: {
        v: "dev",
        order: "hid-asc",
        // One more than is waited for, to know whether there are others.
        limit: MAX_DATASETS + 1,
        q: ["deleted", "history_content_type", field],
        qv: ["False", "dataset", value],
      },
    },
  });
  if (error || !data) throw httpError(response, error);
  return (data as unknown as WaitedDataset[]).map(({ id, hid, name, state }) => ({ id, hid, name, state }));
}

/** server.py, _wait_message. */
function message({ datasets, missing, more }: DatasetsWait): string {
  const asked = datasets.length + missing.length;
  const processing = datasets.filter((d) => PROCESSING.includes(d.state)).length;
  const ready = datasets.filter((d) => d.state === "ok").length;
  let absent = missing.length ? ` Deleted or not in this history: ${missing.length}.` : "";
  if (processing) {
    return (
      `${processing} of ${asked} datasets are still processing.${absent} ` +
      "Call wait_for_datasets again, with the ids in data.datasets as dataset_ids, to keep waiting." +
      (more ? " Others are processing too: once these are done, call it without dataset_ids." : "")
    );
  }
  if (more) {
    return (
      `${ready} of ${asked} datasets are ready, and others may still be processing. ` +
      "Call wait_for_datasets again to wait for those."
    );
  }
  if (!asked) {
    return (
      "No dataset in this history is processing now. A run that just started may not have " +
      "created its datasets yet; for a workflow, read its outcome with get_invocations."
    );
  }
  if (ready + missing.length < asked) absent += " The rest will not change by themselves.";
  return `${ready} of ${asked} datasets are ready.${absent}`;
}

const input = {
  historyId: z.string().describe("Encoded id of the history that holds the datasets"),
  datasetIds: z
    .array(z.string())
    .nullish()
    .describe(
      "Encoded dataset ids to wait for, at most 50, not collection ids. Omit to wait for the " +
        "datasets now processing, the oldest 50 of them",
    ),
  timeoutSeconds: z
    .number()
    .int()
    .default(30)
    .describe("How long to wait in this call, 1 to 45 seconds (default 30)"),
};
type In = { historyId: string; datasetIds?: string[] | null; timeoutSeconds?: number };

const byId = (ids: string[]) => ids.map((id) => `dataset-${id}`).join(",");

async function run(i: In, ctx: GalaxyContext): Promise<DatasetsWait> {
  const timeoutSeconds = i.timeoutSeconds ?? 30;
  const datasetIds = i.datasetIds ?? null;
  if (timeoutSeconds < 1 || timeoutSeconds > 45) {
    throw new GalaxyValidationError(`timeout_seconds must be 1 to 45 (got ${timeoutSeconds})`);
  }
  if (datasetIds && (datasetIds.length < 1 || datasetIds.length > MAX_DATASETS)) {
    throw new GalaxyValidationError(`dataset_ids takes 1 to ${MAX_DATASETS} ids (got ${datasetIds.length})`);
  }
  for (const value of [i.historyId, ...(datasetIds ?? [])]) {
    if (!isEncodedId(value)) {
      throw new GalaxyValidationError(
        `'${value}' is not a Galaxy id: Galaxy's ids are hex strings, as get_histories ` +
          "and get_history_contents report them. Nothing was sent to Galaxy.",
      );
    }
  }
  const deadline = Date.now() + timeoutSeconds * 1000;
  let more = false;
  let wanted = datasetIds;
  for (;;) {
    let datasets: WaitedDataset[] = wanted
      ? await read(ctx, i.historyId, "type_id-in", byId(wanted))
      : await read(ctx, i.historyId, "state-in", PROCESSING.join(","));
    // From here on, these datasets: ones added meanwhile do not extend the wait.
    if (!wanted) {
      more = datasets.length > MAX_DATASETS;
      datasets = datasets.slice(0, MAX_DATASETS);
      wanted = datasets.map((dataset) => dataset.id);
    }
    const processing = datasets.some((dataset) => PROCESSING.includes(dataset.state));
    if (!processing || Date.now() + POLL_MS > deadline) {
      const found = new Set(datasets.map((dataset) => dataset.id));
      return { done: !processing && !more, datasets, missing: wanted.filter((id) => !found.has(id)), more };
    }
    await delay(POLL_MS, ctx.signal);
  }
}

export const waitForDatasetsOp: Operation<typeof input, DatasetsWait> = {
  name: "wait_for_datasets",
  domain: "datasets",
  summary:
    "Wait for uploads or job outputs in a history to finish, then report their states. Use it " +
    "after an upload or run_tool, instead of asking the user to watch. Call it again as its " +
    "message says while done is false. It does not tell whether a workflow finished: later steps may not " +
    "have created their datasets yet. Nor does it wait for a collection whose datasets the job has not " +
    "created yet: read that job with get_job_details.",
  input,
  run,
  project: ({ more, ...data }) => ({ data, message: message({ ...data, more }) }),
  // server.py, _wait_read: a requests GET, get_history_contents' sentence for a 404,
  // and the tool's own after a 400.
  failure: {
    shape: "raise-for-status",
    action: "Wait for datasets",
    context: (i) => ({ history_id: i.historyId }),
    sentence: (text, status, i) => {
      if (status === 404) {
        return `History ID '${i.historyId}' not found. Make sure to pass a valid history ID string.`;
      }
      if (status === 400) {
        return `${pyFormatError("Wait for datasets", text, status, { history_id: i.historyId })}. ${BAD_ID}`;
      }
      return undefined;
    },
  },
};

register(waitForDatasetsOp as AnyOperation);

export const waitForDatasets = (i: In, ctx: GalaxyContext) =>
  runOperation(waitForDatasetsOp, { ...i, timeoutSeconds: i.timeoutSeconds ?? 30 }, ctx);
