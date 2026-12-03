/**
 * What a person sees while gxy waits: one status line that can change in place, and the lines
 * printed around it.
 *
 * On a terminal the line is redrawn each second (`\r` and erase-line). Any other line that has to
 * print while it is live clears it first and draws it again after, so the two never overwrite each
 * other. When stderr is not a terminal (a pipe, a log file) nothing is ever redrawn: control
 * characters in a log are noise, so the waits print a line now and then instead (`approvalWait`).
 *
 * Everything goes through the stream it is given (`deps.io.stderr`), never `console`, and time
 * comes from the `now` it is given plus plain timers, so a test drives it with fake ones.
 */
import { formatCountdown } from "./commands/common";
import { debugSetting } from "./debug";

const CLEAR_LINE = "\r\x1b[2K";
/** Up one line, for the line a typed Enter leaves behind (`lineEchoed`). */
const UP_ONE_LINE = "\x1b[1A";

let stamps = 0;
/**
 * A number that is larger each time it is asked for, to tell which of two things came first
 * (`lineEchoed`). Not a clock: a fake or a coarse one cannot tell two things in one millisecond.
 */
export function nextStamp(): number {
  return ++stamps;
}

/** The part of a stream a status line needs: `isTTY` is absent on a pipe or a file. */
export interface StatusStream {
  write(s: string): void;
  isTTY?: boolean;
}

/**
 * Whether the person asked for no moving text, as `gh` lets them (`GH_SPINNER_DISABLED`), for a
 * screen reader that would read every redraw out, or a terminal that keeps each one. `GXY_NO_PROGRESS`
 * set to anything but empty or `0` does it, and so does `CI` set to anything but empty, `0` or
 * `false`: a CI log is read as a file, whatever it thinks it is attached to.
 */
function progressDisabled(env: Record<string, string | undefined>): boolean {
  // `GXY_DEBUG` prints its own lines to the same stream, which a line redrawn in place would
  // overwrite; with it on, the waits print a line now and then, as in a log.
  if (debugSetting(env.GXY_DEBUG) !== "off") return true;
  const off = env.GXY_NO_PROGRESS;
  if (off && off !== "0") return true;
  const ci = env.CI;
  return !!ci && ci !== "0" && ci.toLowerCase() !== "false";
}

/**
 * Whether a live line is safe: a terminal, not one that says it cannot move the cursor, and not
 * one the person opted out of redrawing on (`GXY_NO_PROGRESS`, `CI`). When this is false the waits
 * print a line now and then instead.
 */
export function canRedraw(
  stream: { isTTY?: boolean },
  env: Record<string, string | undefined>,
): boolean {
  return stream.isTTY === true && env.TERM !== "dumb" && !progressDisabled(env);
}

export interface StatusLine {
  /** Print a whole line. A live status line is cleared first and drawn again after it. */
  print(line: string): void;
  /** Show or replace the live line (no newline). Does nothing when the stream cannot redraw. */
  show(text: string): void;
  /** Remove the live line, leaving the cursor at the start of an empty line. Safe to repeat. */
  clear(): void;
  /**
   * Account for a line the person typed (Enter) while the live line was showing: the terminal
   * echoed its newline, so the cursor is one line below the text, which stays above as a copy.
   * Moves up, clears that copy and draws the live line there, so it carries on in place. Does
   * nothing when no live line is showing, so a log or a pipe never gets the escape codes.
   *
   * `arrivedAt` is the `nextStamp()` taken when the line was read. A line read before the live line
   * began (typed ahead, and buffered by whoever read before) was echoed before it, so there is no
   * copy under it and the call does nothing.
   */
  lineEchoed(arrivedAt: number): void;
  /** Whether lines are redrawn in place. */
  readonly live: boolean;
}

export function createStatusLine(out: StatusStream, redraw: boolean): StatusLine {
  let current: string | undefined;
  let liveSince = 0;
  return {
    live: redraw,
    print(line) {
      if (current !== undefined) {
        out.write(`${CLEAR_LINE}${line}\n${current}`);
      } else {
        out.write(`${line}\n`);
      }
    },
    show(text) {
      if (!redraw) return;
      if (current === undefined) liveSince = nextStamp();
      current = text;
      out.write(`${CLEAR_LINE}${text}`);
    },
    lineEchoed(arrivedAt) {
      if (current === undefined || arrivedAt < liveSince) return;
      out.write(`${UP_ONE_LINE}${CLEAR_LINE}${current}`);
    },
    clear() {
      if (current === undefined) return;
      current = undefined;
      out.write(CLEAR_LINE);
    },
  };
}

/** One second, the tick of the countdown on a terminal. */
const TICK_MS = 1000;
/** When, in the time the code has left, a log gets a reminder. */
const REMINDERS_MS = [5 * 60_000, 60_000] as const;

/**
 * Keep the person informed while the code waits to be approved. The first line is
 * `Waiting for approval (code expires in 9:59)…`:
 *
 * - on a terminal it is that one line, redrawn every second;
 * - otherwise it is printed once, and `Still waiting for approval (code expires in 5:00)…` follows
 *   when 5:00 and when 1:00 remain, for a code that lives that long.
 *
 * Returns what ends it: it removes the live line and stops the timers, and is safe to call twice.
 * Call it on every way out of the wait (approved, failed, cancelled).
 */
export function approvalWait(
  status: StatusLine,
  expiresAt: Date,
  now: () => Date,
): { stop(): void } {
  const text = () =>
    `Waiting for approval (code expires in ${formatCountdown(expiresAt.getTime() - now().getTime())})…`;
  const timers = new Set<NodeJS.Timeout>();
  let stopped = false;
  const later = (ms: number, fn: () => void) => {
    const timer = setTimeout(() => {
      timers.delete(timer);
      if (!stopped) fn();
    }, ms);
    timers.add(timer);
  };
  if (status.live) {
    // The next tick is aimed at a millisecond after the shown second changes, not a second after
    // the last tick, so a timer that runs a little late never lets a second go by unshown. A code
    // with a whole number of seconds left has no change to aim at, so its first wait is half a second.
    const tick = () => {
      status.show(text());
      const left = expiresAt.getTime() - now().getTime();
      const into = left % TICK_MS;
      if (left > 0) later(into === 0 ? TICK_MS / 2 : into + 1, tick);
    };
    tick();
  } else {
    status.print(text());
    const total = expiresAt.getTime() - now().getTime();
    for (const left of REMINDERS_MS) {
      if (total > left)
        later(total - left, () => {
          status.print(`Still waiting for approval (code expires in ${formatCountdown(left)})…`);
        });
    }
  }
  return {
    stop() {
      stopped = true;
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
      status.clear();
    },
  };
}
