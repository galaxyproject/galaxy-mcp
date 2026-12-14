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
  cancelled: "The run was cancelled, or its jobs were stopped.",
  empty: "No jobs ran. This is not evidence of a successful analysis.",
  unknown:
    "Galaxy reports job states that do not add up to one answer; check the jobs with " +
    "get_job_details before relying on this run.",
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
export const LOOKS_LIKE_HID = /^#?\d{1,6}$/;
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

/** One read get_run_status makes: its answer, or `notFound` (when given) for a 400 (an id Galaxy cannot decode) or a 404. */
async function runRead(ctx: GalaxyContext, path: string, init: object, notFound?: string): Promise<unknown> {
  try {
    return await getJson(ctx, path, init, "Get run status", RUN_UNCONFIRMED);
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
  if (cancelled) return "cancelled";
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
    const read = () => legacyGet(ctx, "/api/tools/{tool_id}", { params: { path: { tool_id: toolId } } });
    run.name = (await runName(ctx, "tool", toolId, read)) ?? run.name;
  }
}

const MAX_SUBINVOCATIONS = 20;
// Why a run's sub-workflow jobs were not all counted: a later check can learn the version, but
// never reads more sub-workflows. server.py's _RUN_UNCOUNTED.
const UNCOUNTED = {
  version:
    "Galaxy did not report the jobs of every sub-workflow in this run; check them with " +
    "get_invocations before relying on it.",
  too_many:
    `This run has more than ${MAX_SUBINVOCATIONS} sub-workflows, more than get_run_status ` +
    "reads; check them with get_invocations before relying on it.",
};
const JOB_READS = 6;

// The names runs are labelled with, read once: a run is checked again and again, and a
// tool's or a workflow's name does not change under it. Kept per connection, since a workflow
// is the caller's own. server.py's _RUN_NAMES.
const names = new WeakMap<object, Map<string, string>>();
const MAX_NAMES = 512;

/** A run's label, or null when Galaxy will not give it: the name only labels the run. */
async function runName(ctx: GalaxyContext, kind: string, id: string, read: () => Promise<unknown>) {
  let known = names.get(ctx.client);
  if (!known) names.set(ctx.client, (known = new Map()));
  const key = `${kind}:${id}`;
  if (!known.has(key)) {
    let name: string | null;
    try {
      name = text(record(await read()).name);
    } catch {
      return null;
    }
    if (!name) return null;
    if (known.size >= MAX_NAMES) known.clear();
    known.set(key, name);
  }
  return known.get(key)!;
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

const summaryStates = (summary: Json): Record<string, number> => ({ ...(summary.states as Record<string, number>) });

const subinvocationIds = (invocation: Json): string[] =>
  list(invocation.steps).flatMap((step) => text(record(step).subworkflow_invocation_id) ?? []);

/**
 * The jobs of these sub-invocations and of theirs, for a Galaxy before 26.0, whose jobs summary
 * leaves them out (invocation_job_source_iter: "TODO: Handle subworkflows"). Their job states
 * added up; "failed" if one failed to schedule, another populated state if one is not fully
 * scheduled, null if all are; and whether every one was read -- at most MAX_SUBINVOCATIONS are.
 * server.py's _subworkflow_jobs.
 */
async function subworkflowJobs(
  ctx: GalaxyContext,
  subIds: string[],
): Promise<{ states: Record<string, number>; populated: string | null; everyOne: boolean }> {
  const queue = [...subIds];
  const seen = new Set<string>();
  const states: Record<string, number> = {};
  let populated: string | null = null;
  while (queue.length) {
    const subId = queue.shift()!;
    if (seen.has(subId)) continue;
    if (seen.size >= MAX_SUBINVOCATIONS) return { states, populated, everyOne: false };
    seen.add(subId);
    const sub = await runRead(ctx, "/api/invocations/{invocation_id}", { params: { path: { invocation_id: subId } } });
    if (!isThisRecord(sub, subId)) throw new GalaxyConnectionError(`${notThatRecord("invocation", subId)} ${RUN_UNCONFIRMED}`);
    queue.push(...subinvocationIds(record(sub)));
    const summary = await jobsSummary(ctx, subId);
    for (const [subState, count] of Object.entries(summaryStates(summary))) {
      states[subState] = (states[subState] ?? 0) + count;
    }
    const subPopulated = summary.populated_state;
    if (subPopulated === "failed") populated = "failed";
    else if (subPopulated !== "ok" && populated === null) populated = text(subPopulated) ?? "new";
  }
  return { states, populated, everyOne: true };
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
  const state = invocation.state as string;
  run.history_id = text(invocation.history_id);
  run.outputs = runOutputs([invocation.outputs, "hda"], [invocation.output_collections, "hdca"]);
  const workflowId = text(invocation.workflow_id);
  if (workflowId) {
    // An invocation's workflow_id names the Workflow version, not the StoredWorkflow.
    const read = () =>
      legacyGet(ctx, "/api/workflows/{workflow_id}", {
        params: { path: { workflow_id: workflowId }, query: { instance: true } },
      });
    run.name = (await runName(ctx, "workflow", workflowId, read)) ?? run.name;
  }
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
  const states = summaryStates(summary);
  let populatedState = summary.populated_state;
  // Before 26.0 a jobs summary leaves sub-workflows' jobs out, so they are added here; from
  // 26.0 it counts them itself. A run whose sub-workflow jobs are not all counted -- the server
  // would not say its version, which a later check may learn, or the run has more
  // sub-invocations than are read -- is never called completed or empty.
  let uncounted: keyof typeof UNCOUNTED | null = null;
  const subIds = subinvocationIds(invocation);
  if (subIds.length) {
    const version = (await ctx.galaxyVersion?.())?.version;
    if (!version) uncounted = "version";
    else if (!satisfiesRequirement(version, ">=26.0")) {
      const sub = await subworkflowJobs(ctx, subIds);
      for (const [subState, count] of Object.entries(sub.states)) states[subState] = (states[subState] ?? 0) + count;
      if (populatedState !== "failed" && sub.populated) populatedState = sub.populated;
      if (!sub.everyOne) uncounted = "too_many";
    }
  }
  run.job_counts = countJobs(states);
  // 'scheduled' and a populated_state of 'ok' say every step was expanded into jobs, not that
  // those jobs succeeded.
  const populated = (state === "scheduled" || state === "completed") && populatedState === "ok";
  // A failure is the one get_invocations reports for the same invocation, failing while other
  // jobs still move; anything else is read off the jobs, since that outcome can pass on
  // Galaxy's own "completed". A step that failed to expand into jobs fails it the same way.
  const scheduling = populatedState === "failed" ? "failed" : state;
  const outcome = invocationOutcome(scheduling, states);
  if (outcome === "failing" || outcome === "failed") run.state = outcome;
  else run.state = jobsState(states, run.job_counts, populated);
  // A failure stands, but jobs that were not counted may still run, so it is not settled.
  if (uncounted && run.state === "failed") run.state = "failing";
  if (uncounted && (run.state === "completed" || run.state === "empty")) {
    run.state = "unknown";
    run.reason = UNCOUNTED[uncounted];
  }
  // A failure already seen stands while the cancellation goes through.
  if (state === "cancelling" && run.state !== "failing") {
    run.state = "running";
    run.reason = "Cancellation was requested; Galaxy has not yet confirmed that the run stopped.";
  }
}

/** Refuse, before anything is sent, a value that cannot name a run or a job. */
function checkRunHandle(value: string): void {
  if (LOOKS_LIKE_HID.test(value.trim())) {
    throw new GalaxyValidationError(
      `'${value}' looks like a history item number (hid), not a run. Pass the invocation ` +
        "id invoke_workflow answered with, or the ids of the jobs run_tool answered with as " +
        "job_ids. Nothing was sent to Galaxy.",
    );
  }
  if (!isEncodedId(value)) {
    throw new GalaxyValidationError(
      `'${value}' is not a Galaxy id: Galaxy's ids are hex strings, as invoke_workflow and ` +
        "run_tool report them. Nothing was sent to Galaxy.",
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
  for (const handle of jobIds ?? [invocationId as string]) checkRunHandle(handle);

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
