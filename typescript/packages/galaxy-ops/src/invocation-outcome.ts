/**
 * What an invocation amounts to once its jobs are counted.
 *
 * Galaxy's invocation `state` describes scheduling, not results: 26.x reports `completed` for a
 * run whose jobs failed, and `scheduled` while every job is still queued. The jobs summary
 * (`GET /api/invocations/{id}/jobs_summary`) says what happened, and this reads one off the other.
 */

import { JOB_CANCELLED_STATES, JOB_FAILED_STATES, JOB_SETTLED_STATES } from "./terminal-states";

/** How many of an invocation's jobs are in each state, as jobs_summary counts them. */
export type JobStates = Record<string, number>;

/** Invocation states after which nothing more is scheduled. */
const SCHEDULING_DONE = new Set(["scheduled", "cancelled", "failed", "completed"]);

const counted = (jobStates: JobStates, wanted: (state: string) => boolean) =>
  Object.entries(jobStates).reduce((sum, [state, n]) => (n && wanted(state) ? sum + n : sum), 0);

/**
 * How many jobs failed, are paused, are still moving (any state that is not settled, paused
 * aside) and were cancelled. get_run_status adds a tool run's jobs up with the same tally.
 */
export function jobTally(jobStates: JobStates): { failed: number; paused: number; active: number; cancelled: number } {
  return {
    failed: counted(jobStates, (s) => (JOB_FAILED_STATES as readonly string[]).includes(s)),
    paused: counted(jobStates, (s) => s === "paused"),
    active: counted(jobStates, (s) => s !== "paused" && !(JOB_SETTLED_STATES as readonly string[]).includes(s)),
    cancelled: counted(jobStates, (s) => (JOB_CANCELLED_STATES as readonly string[]).includes(s)),
  };
}

/**
 * The outcome `state` amounts to: `failing` while a job (or the scheduling itself) has failed
 * and other jobs still move,
 * `failed` once everything settled with a failure, `cancelled` for a stop someone asked for (of
 * the invocation, or of its jobs), `completed` when every job came back ok, and Galaxy's own
 * state otherwise.
 *
 * A paused job does not move until someone resumes it. Galaxy pauses the jobs downstream of a
 * failed one, so a failure with paused jobs behind it is `failed`; paused jobs without a failure
 * leave Galaxy's own state, since the run is neither over nor going anywhere by itself.
 */
export function invocationOutcome(state: string | undefined, jobStates: JobStates): string | undefined {
  const { failed, paused, active, cancelled } = jobTally(jobStates);
  if (!SCHEDULING_DONE.has(state ?? "") || active) {
    if (failed || state === "failed") return "failing";
    // Galaxy completes an invocation whose stopped job still runs: it is scheduled.
    return state === "completed" ? "scheduled" : state;
  }
  if (state === "cancelled") return "cancelled";
  if (failed || state === "failed") return "failed";
  if (cancelled) return "cancelled";
  if (paused) return state;
  return jobStates["ok"] ? "completed" : state;
}

/**
 * `invocation` with its jobs' states and the outcome they give it. Without a readable jobs
 * summary there is no outcome to give, and the invocation is answered as Galaxy sent it.
 */
export function withOutcome<T>(invocation: T, jobStates: JobStates | undefined): T {
  if (!jobStates || !invocation || typeof invocation !== "object" || Array.isArray(invocation)) {
    return invocation;
  }
  const record = invocation as Record<string, unknown>;
  const outcome = invocationOutcome(record["state"] as string | undefined, jobStates);
  return { ...record, job_states: jobStates, outcome } as T;
}
