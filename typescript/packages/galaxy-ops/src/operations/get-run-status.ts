import { z } from "zod";
import type { GalaxyContext } from "../context";
import {
  GalaxyConnectionError,
  GalaxyError,
  GalaxyNotFoundError,
  GalaxyValidationError,
  transportFailure,
} from "../errors";
import { invocationOutcome, jobTally } from "../invocation-outcome";
import { legacyGet } from "../legacy";
import { pyBytesRepr, pyFormatError } from "../python-failure";
import { pyStr } from "../python-values";
import { JOB_FAILED_STATES } from "../terminal-states";
import { satisfiesRequirement } from "../version";
import { stepsInOrder } from "../workflow-steps";
import { isEncodedId, isThisRecord, notThatRecord } from "./encoded-id";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

export type RunState =
  | "accepted"
  | "queued"
  | "running"
  | "failing"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled"
  | "empty"
  | "unknown";

export interface RunJobCounts {
  completed: number;
  failed: number;
  running: number;
  queued: number;
  other: number;
  total: number;
}

export interface RunOutput {
  name: string;
  id: string;
  /** hda or hdca, or what else Galaxy names (an ldda for a library). */
  src: string;
}

export interface RunStatus {
  kind: "tool" | "workflow";
  /** The invocation id asked about, or null when the run was named by its jobs. */
  id: string | null;
  name: string;
  state: RunState;
  history_id: string | null;
  job_counts: RunJobCounts | null;
  job_ids: string[] | null;
  outputs: RunOutput[] | null;
  reason: string | null;
}

/** What a run's state means, word for word as server.py's _RUN_STATE_SENTENCES. */
const RUN_STATE_SENTENCES: Record<RunState, string> = {
  accepted: "Galaxy accepted the run and is preparing its jobs.",
  queued: "Waiting for jobs to start or for remaining steps to be scheduled.",
  running: "The run is in progress. Check it again later for its latest state.",
  failing:
    "Part of the run failed while other jobs are still running. Inspect what failed with " +
    "get_job_details and get_job_logs, and check the run again for the rest.",
  paused:
    "Jobs are paused, usually because an input failed. They will not run until someone " +
    "resumes them in Galaxy; inspect their inputs with get_job_details.",
  completed: "Every job completed successfully. Read the outputs to review the results.",
  failed:
    "Galaxy reported a failed job or step. Inspect the failed jobs with get_job_details and " +
    "get_job_logs before considering a new run.",
  cancelled: "The run was cancelled, or its jobs were deleted.",
  empty: "No jobs ran. This is not evidence of a successful analysis.",
  // Only a run with sub-workflows, and no failure seen, on a Galaxy whose jobs summary leaves
  // their jobs out: from 26.0 on it counts them (invocation_job_source_iter).
  unknown:
    "Galaxy before 26.0 leaves sub-workflow jobs out of a run's job counts, and this Galaxy " +
    "is older or its version could not be read, so this run's state is unknown; check each " +
    "sub-workflow's invocation with get_invocations.",
};

const MAX_OUTPUTS = 50;
/** Galaxy's WarningReason values (schema/invocation.py): messages that are not why a run stopped. */
const WARNING_REASONS = new Set(["workflow_output_not_found"]);
const MAX_JOBS_ASKED = 100;

/** The state's sentence; a completed run with jobs that did not run says how many. server.py's _run_message. */
function runMessage(run: RunStatus): string {
  const skipped = run.job_counts?.other ?? 0;
  if (run.state === "completed" && skipped) {
    return (
      `Every job that ran completed successfully; ${skipped} were skipped and did not run. ` +
      "Read the outputs to review the results."
    );
  }
  return RUN_STATE_SENTENCES[run.state];
}
const LOOKS_LIKE_HID = /^#?\d{1,6}$/;
/**
 * Said after a failed read that is not "no such run": the state is unconfirmed, and a second
 * submission would run the analysis twice. server.py's _RUN_UNCONFIRMED, word for word.
 */
const RUN_UNCONFIRMED =
  "The run's state is unconfirmed; check it again with get_run_status, and do not submit it again.";

type Json = Record<string, unknown>;

/**
 * A GET whose body is read as text and parsed here, so a 200 that is not JSON -- a proxy's
 * HTML page -- fails as bioblend's GET fails it on the other server ("GET: invalid JSON"),
 * worded for `action` and followed by `unconfirmed`, and a 200 that carries Galaxy's error
 * body (server.py's _refuse_error_body) fails the same way, with Galaxy's message.
 */
export async function getJson(
  ctx: GalaxyContext,
  path: string,
  init: object,
  action: string,
  unconfirmed: string,
): Promise<unknown> {
  const raw = await legacyGet<unknown>(ctx, path, { ...init, parseAs: "text" }).catch((err: unknown) => {
    // A body that breaks off while it is read fails as a request that never completed.
    throw err instanceof GalaxyError ? err : transportFailure({ method: "GET", url: path }, err);
  });
  let answer = raw;
  if (typeof raw === "string") {
    try {
      answer = JSON.parse(raw);
    } catch {
      const said = raw ? `GET: invalid JSON : ${pyBytesRepr(raw)}` : "GET: empty response";
      throw new GalaxyConnectionError(`${pyFormatError(action, `${said}, 0 attempts left: ${raw}`, 200)}. ${unconfirmed}`);
    }
  }
  if (answer && typeof answer === "object" && "err_msg" in answer) {
    const body = answer as { err_msg: unknown; err_code?: unknown };
    const said = pyFormatError(action, pyStr(body.err_msg), null, { err_code: body.err_code }, { statusIsKnown: false });
    throw new GalaxyConnectionError(`${said}. ${unconfirmed}`);
  }
  return answer;
}

/**
 * One read get_run_status makes: its answer, or `notFound` (when given) for a 400 (an id Galaxy
 * cannot decode) or a 404. Nothing is sent once the call is cancelled, and a cancel aborts it.
 */
async function runRead(ctx: GalaxyContext, path: string, init: object, notFound?: string): Promise<unknown> {
  ctx.signal?.throwIfAborted();
  try {
    return await getJson(ctx, path, { ...init, signal: ctx.signal }, "Get run status", RUN_UNCONFIRMED);
  } catch (err) {
    if (!(err instanceof GalaxyError)) throw err;
    const status = err.http?.status;
    if (status === 400 || status === 404) {
      if (notFound) throw new GalaxyNotFoundError(notFound);
      // Not a missing run: the state is unconfirmed, as for any other failed read. The facts
      // travel along, because the sentence is still worded from them.
      const unconfirmed = new GalaxyConnectionError(err.message, status, err);
      unconfirmed.http = err.http;
      throw unconfirmed;
    }
    throw err;
  }
}

const text = (value: unknown): string | null =>
  typeof value === "string" && value.trim() ? value.trim() : null;
const record = (value: unknown): Json =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Json) : {};
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

/** Output name to {id, src} maps, as a job and an invocation give them: each once, the first 50. */
function runOutputs(...groups: [unknown, "hda" | "hdca"][]): RunOutput[] | null {
  const listed: RunOutput[] = [];
  const seen = new Set<string>();
  for (const [value, groupSrc] of groups) {
    // In the step order both servers agree on, so both keep the same first outputs.
    for (const [name, ref] of stepsInOrder(record(value))) {
      const id = text(record(ref).id);
      const src = text(record(ref).src) ?? groupSrc;
      if (id && !seen.has(`${src}:${id}`)) {
        seen.add(`${src}:${id}`);
        listed.push({ name, id, src });
      }
    }
  }
  return listed.length ? listed.slice(0, MAX_OUTPUTS) : null;
}

function countJobs(states: Record<string, number>): RunJobCounts {
  const counts: RunJobCounts = { completed: 0, failed: 0, running: 0, queued: 0, other: 0, total: 0 };
  for (const [state, count] of Object.entries(states)) {
    counts.total += count;
    if (state === "ok") counts.completed += count;
    else if ((JOB_FAILED_STATES as readonly string[]).includes(state)) counts.failed += count;
    else if (state === "running" || state === "finishing") counts.running += count;
    else if (["new", "resubmitted", "upload", "waiting", "queued"].includes(state)) counts.queued += count;
    else counts.other += count;
  }
  return counts;
}

/**
 * One word for a set of jobs. `populated` is whether every job the run will have exists.
 * Failed, paused and still moving are counted as get_invocations counts them (jobTally).
 */
function jobsState(states: Record<string, number>, counts: RunJobCounts, populated: boolean): RunState {
  const { failed, paused, active, cancelled } = jobTally(states);
  if (failed) return active ? "failing" : "failed";
  if (active) return active === counts.queued ? "queued" : "running";
  // A job deleted while the run is still scheduling does not end the run.
  if (cancelled && populated) return "cancelled";
  if (paused) return "paused";
  if (!populated) return counts.total ? "queued" : "accepted";
  return counts.completed ? "completed" : "empty";
}

/**
 * Why a failed job failed, from its exit code: the job's record (without full) has no messages,
 * and its logs are get_job_logs'.
 */
function jobFailure(job: Json): string | null {
  const exitCode = job.exit_code;
  if (typeof exitCode === "number" && Number.isInteger(exitCode) && exitCode !== 0) {
    return `A job exited with code ${exitCode}.`;
  }
  return null;
}

function newRun(kind: "tool" | "workflow", id: string | null): RunStatus {
  return {
    kind,
    id,
    name: kind === "tool" ? "Tool run" : "Workflow run",
    state: "unknown",
    history_id: null,
    job_counts: null,
    job_ids: null,
    outputs: null,
    reason: null,
  };
}

/**
 * Fill a tool run in from the jobs run_tool answered with, each counted once. Galaxy decodes an
 * id in either case and answers in lowercase, so ids are read in lowercase.
 */
async function readJobs(ctx: GalaxyContext, run: RunStatus, asked: string[]): Promise<void> {
  const jobIds = [...new Set(asked.map((id) => id.toLowerCase()))];
  // A few at a time, so a hundred jobs answer well within a client's timeout.
  const jobs = await readInOrder(jobIds, async (jobId) => {
    const job = await runRead(
      ctx,
      "/api/jobs/{job_id}",
      { params: { path: { job_id: jobId } } },
      `Galaxy has no job with id '${jobId}'. Pass the ids of the jobs run_tool answered with (its data.jobs).`,
    );
    if (!isThisRecord(job, jobId)) throw new GalaxyConnectionError(`${notThatRecord("job", jobId)} ${RUN_UNCONFIRMED}`);
    return job as Json;
  });
  const states: Record<string, number> = {};
  let reason: string | null = null;
  for (const job of jobs) {
    const state = text(job.state) ?? "unknown";
    states[state] = (states[state] ?? 0) + 1;
    if ((state === "error" || state === "failed") && reason === null) reason = jobFailure(job);
  }
  run.job_counts = countJobs(states);
  run.state = jobsState(states, run.job_counts, true);
  // Every one, so checking again with them checks the whole run.
  run.job_ids = jobIds.length ? jobIds : null;
  const groups: [unknown, "hda" | "hdca"][] = [];
  for (const job of jobs) groups.push([job.outputs, "hda"], [job.output_collections, "hdca"]);
  run.outputs = runOutputs(...groups);
  if ((run.state === "failed" || run.state === "failing") && reason) run.reason = reason;
  const first = jobs[0] ?? {};
  run.history_id = text(first.history_id);
  const toolId = text(first.tool_id);
  if (toolId) {
    run.name = (await runName(ctx, "/api/tools/{tool_id}", { params: { path: { tool_id: toolId } } })) ?? run.name;
  }
}

const JOB_READS = 6;

/**
 * A run's label, or null when Galaxy will not give it or the call is cancelled: the name only
 * labels the run.
 */
async function runName(ctx: GalaxyContext, path: string, init: object): Promise<string | null> {
  if (ctx.signal?.aborted) return null;
  try {
    return text(record(await legacyGet(ctx, path, { ...init, signal: ctx.signal })).name);
  } catch {
    return null;
  }
}

/** Each item read, a few at a time, answered in order; a failure is the first in that order. */
async function readInOrder<T>(ids: string[], read: (id: string) => Promise<T>): Promise<T[]> {
  const settled: PromiseSettledResult<T>[] = new Array(ids.length);
  let next = 0;
  const worker = async () => {
    while (next < ids.length) {
      const at = next++;
      settled[at] = await read(ids[at]!).then(
        (value) => ({ status: "fulfilled", value }) as const,
        (reason: unknown) => ({ status: "rejected", reason }) as const,
      );
    }
  };
  await Promise.all(Array.from({ length: Math.min(JOB_READS, ids.length) }, worker));
  return settled.map((result) => {
    if (result.status === "rejected") throw result.reason;
    return result.value;
  });
}

const isCount = (value: unknown) => typeof value === "number" && Number.isInteger(value) && value >= 0;

/**
 * An invocation's jobs summary, refused unless it is that invocation's and every count in it is
 * a whole number: a state is never read off anything else. server.py's _jobs_summary.
 */
async function jobsSummary(ctx: GalaxyContext, invocationId: string): Promise<Json> {
  const byId = { params: { path: { invocation_id: invocationId } } };
  const summary = await runRead(ctx, "/api/invocations/{invocation_id}/jobs_summary", byId);
  const states = record(summary).states;
  if (
    !isThisRecord(summary, invocationId) ||
    !states ||
    typeof states !== "object" ||
    Array.isArray(states) ||
    !Object.values(states).every(isCount)
  ) {
    throw new GalaxyConnectionError(
      `Galaxy answered the read of the jobs summary of invocation '${invocationId}' with ` +
        "something that is not that summary (no matching id, or job counts that are not " +
        `whole numbers), so no state was read from it. ${RUN_UNCONFIRMED}`,
    );
  }
  return summary as Json;
}

/**
 * `pending`, unless the call's own signal aborts first. The version probe is shared by every
 * call, so a cancelled call stops waiting on it rather than aborting it.
 */
function untilAborted<T>(pending: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return pending;
  signal.throwIfAborted();
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason);
    signal.addEventListener("abort", abort, { once: true });
    pending.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}

/**
 * Whether the jobs summary counts every job of this invocation: always without sub-workflows,
 * and from Galaxy 26.0 with them. A Galaxy that will not say its version is taken to be older.
 * server.py's _counts_subworkflow_jobs.
 */
async function countsSubworkflowJobs(ctx: GalaxyContext, invocation: Json): Promise<boolean> {
  if (!list(invocation.steps).some((step) => record(step).subworkflow_invocation_id)) return true;
  const probe = ctx.galaxyVersion?.();
  const version = (probe && (await untilAborted(probe, ctx.signal)))?.version;
  return !!version && satisfiesRequirement(version, ">=26.0");
}

async function readInvocation(ctx: GalaxyContext, run: RunStatus, invocationId: string): Promise<void> {
  const notFound =
    `Galaxy has no workflow invocation with id '${invocationId}'. Pass the invocation id ` +
    "invoke_workflow answered with, or a tool run's job ids as job_ids -- not a history or " +
    "dataset id.";
  const byId = { params: { path: { invocation_id: invocationId } } };
  const answer = await runRead(ctx, "/api/invocations/{invocation_id}", byId, notFound);
  if (!isThisRecord(answer, invocationId)) {
    throw new GalaxyConnectionError(`${notThatRecord("invocation", invocationId)} ${RUN_UNCONFIRMED}`);
  }
  const invocation = record(answer);
  const workflowId = text(invocation.workflow_id);
  if (workflowId) {
    // An invocation's workflow_id names the Workflow version, not the StoredWorkflow.
    const init = { params: { path: { workflow_id: workflowId }, query: { instance: true } } };
    run.name = (await runName(ctx, "/api/workflows/{workflow_id}", init)) ?? run.name;
  }
  await readInvocationState(ctx, run, invocationId, invocation, true);
}

/**
 * Fill a workflow run's state in from one read of its invocation; `readAgain` allows one more
 * read, decided the same way, when the jobs summary cannot tell a cancel from a failure.
 * server.py's _read_invocation_state.
 */
async function readInvocationState(
  ctx: GalaxyContext,
  run: RunStatus,
  invocationId: string,
  invocation: Json,
  readAgain: boolean,
): Promise<void> {
  const state = invocation.state as string;
  run.history_id = text(invocation.history_id);
  run.outputs = runOutputs([invocation.outputs, "hda"], [invocation.output_collections, "hdca"]);
  if (state === "cancelled" || state === "failed") {
    run.state = state;
    const reasons: string[] = [];
    // Galaxy files warnings among the messages; only a failure or a cancellation says why.
    const messages = list(invocation.messages)
      .map(record)
      .filter((message) => !WARNING_REASONS.has(message.reason as string));
    for (const message of messages.slice(0, 3)) {
      const reason = text(message.reason);
      const parts = [reason ? reason.replaceAll("_", " ") : null, text(message.details)].filter(
        (part): part is string => part !== null,
      );
      if (parts.length) reasons.push(parts.join(": "));
    }
    // 800 characters as Python counts them, by code point, so no surrogate pair is split.
    run.reason = Array.from(reasons.join("; ")).slice(0, 800).join("") || null;
    // A failed invocation can still have jobs running: read on, so it is failing until they
    // settle, as get_invocations has it.
    if (state === "cancelled") return;
  }
  // The invocation was just read, so a failure here is no reason to call it missing.
  const summary = await jobsSummary(ctx, invocationId);
  const states = summary.states as Record<string, number>;
  const populatedState = summary.populated_state;
  run.job_counts = countJobs(states);
  // 'scheduled' and a populated_state of 'ok' say every step was expanded into jobs, not that
  // those jobs succeeded. A populated_state of 'failed' says no more will be.
  const populated =
    ((state === "scheduled" || state === "completed") && populatedState === "ok") || populatedState === "failed";
  // A failure is the one get_invocations reports for the same invocation, failing while other
  // jobs still move; anything else is read off the jobs, since that outcome can pass on
  // Galaxy's own "completed". A step that failed to expand into jobs fails it the same way --
  // but the summary says 'failed' for a cancelled invocation too, and the invocation can be
  // cancelled after it was read, so not while a cancellation shows.
  const tally = jobTally(states);
  if (
    readAgain &&
    populatedState === "failed" &&
    state !== "failed" &&
    state !== "cancelling" &&
    !(tally.failed || tally.cancelled)
  ) {
    // Nothing shows why: a cancel at a workflow pause deletes no job, as only unfinished ones
    // are. The invocation, read again, says which it was, and is the one answered.
    const byId = { params: { path: { invocation_id: invocationId } } };
    const again = await runRead(ctx, "/api/invocations/{invocation_id}", byId);
    if (!isThisRecord(again, invocationId)) {
      throw new GalaxyConnectionError(`${notThatRecord("invocation", invocationId)} ${RUN_UNCONFIRMED}`);
    }
    run.job_counts = null;
    run.reason = null;
    return readInvocationState(ctx, run, invocationId, record(again), false);
  }
  const cancelling = state === "cancelling" || tally.cancelled > 0;
  const scheduling = populatedState === "failed" && !cancelling ? "failed" : state;
  const outcome = invocationOutcome(scheduling, states);
  if (!(await countsSubworkflowJobs(ctx, invocation))) {
    // A failure seen stands; with sub-workflow jobs uncounted, some may still run.
    run.state = outcome === "failing" || outcome === "failed" ? "failing" : "unknown";
    return;
  }
  if (outcome === "failing" || outcome === "failed") run.state = outcome;
  else run.state = jobsState(states, run.job_counts, populated);
  // A failure already seen stands while the cancellation goes through.
  if (state === "cancelling" && run.state !== "failing") {
    run.state = "running";
    run.reason = "Cancellation was requested; Galaxy has not yet confirmed that the run stopped.";
  }
}

/**
 * Refuse, before anything is sent, a value that cannot be a Galaxy id: a history item number
 * (hid), when `hidHint` says what to pass instead, or anything but hex. server.py's _check_id.
 */
export function checkId(value: string, reportedBy: string, hidHint?: string): void {
  if (hidHint && LOOKS_LIKE_HID.test(value.trim())) {
    throw new GalaxyValidationError(
      `'${value}' looks like a history item number (hid), ${hidHint} Nothing was sent to Galaxy.`,
    );
  }
  if (!isEncodedId(value)) {
    throw new GalaxyValidationError(
      `'${value}' is not a Galaxy id: Galaxy's ids are hex strings, as ${reportedBy}. Nothing was sent to Galaxy.`,
    );
  }
}

const input = {
  invocationId: z.string().nullish().describe("The workflow invocation id invoke_workflow answered with"),
  jobIds: z.array(z.string()).nullish().describe("The ids of the jobs run_tool answered with, at most 100"),
};
type In = { invocationId?: string | null; jobIds?: string[] | null };

async function run(i: In, ctx: GalaxyContext): Promise<RunStatus> {
  // server.py, get_run_status: every refusal here is worded there and sent before anything is
  // asked of Galaxy, so none of them carries a status.
  const jobIds = i.jobIds ?? null;
  if (i.invocationId != null && jobIds !== null) {
    throw new GalaxyValidationError(
      "get_run_status takes an invocation_id or job_ids, not both. Nothing was sent to Galaxy.",
    );
  }
  if (!i.invocationId && !jobIds?.length) {
    throw new GalaxyValidationError(
      "get_run_status needs an invocation_id (the id invoke_workflow answered with) or " +
        "job_ids (the ids of the jobs run_tool answered with); neither was given.",
    );
  }
  if (jobIds !== null && jobIds.length > MAX_JOBS_ASKED) {
    throw new GalaxyValidationError(
      `get_run_status reads at most ${MAX_JOBS_ASKED} jobs at once; ` +
        `${jobIds.length} were given. Nothing was sent to Galaxy.`,
    );
  }
  const invocationId = i.invocationId ?? null;
  for (const handle of jobIds ?? [invocationId as string]) {
    checkId(
      handle,
      "invoke_workflow and run_tool report them",
      "not a run. Pass the invocation id invoke_workflow answered with, or the ids of the jobs " +
        "run_tool answered with as job_ids.",
    );
  }

  const status = newRun(jobIds !== null ? "tool" : "workflow", invocationId);
  if (jobIds !== null) await readJobs(ctx, status, jobIds);
  else await readInvocation(ctx, status, invocationId as string);
  return status;
}

export const getRunStatusOp: Operation<typeof input, RunStatus> = {
  name: "get_run_status",
  domain: "jobs",
  summary:
    "Check how a run you started is going: one read of its state, never a new submission. " +
    "Pass the run as run_tool or invoke_workflow answered with it: jobIds for a tool run (the " +
    "ids in run_tool's data.jobs), or invocationId for a workflow run (its id from " +
    "invoke_workflow). Give one of the two. The answer adds the run's jobs up to one state: " +
    "accepted, queued, running, failing (a job failed while others still run), paused (jobs " +
    "wait on a failed input until resumed), completed, failed, cancelled, empty (no jobs ran, " +
    "which is not a success) or unknown. It counts the jobs by state and lists the outputs by name: " +
    "a tool run's datasets (hda) and collections (hdca), or a workflow's labelled outputs. Pass " +
    "dataset (hda) ids to wait_for_datasets; for a collection, call get_run_status again for " +
    "the same run until it settles. A failed run carries Galaxy's reason when its records " +
    "give one; get_job_logs has the logs.",
  input,
  run,
  project: (out) => ({ message: runMessage(out) }),
  failure: {
    shape: "bioblend-get",
    sentence: (text, status) => `${pyFormatError("Get run status", text, status)}. ${RUN_UNCONFIRMED}`,
  },
};

register(getRunStatusOp as AnyOperation);

export const getRunStatus = (i: In, ctx: GalaxyContext) => runOperation(getRunStatusOp, i, ctx);
