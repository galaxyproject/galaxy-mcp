/** The status line, the redraw opt-outs, and the slow-request notice, on their own. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { approvalWait, canRedraw, createStatusLine, nextStamp } from "../../src/auth/status-line";
import { withSlowNotice } from "../../src/auth/slow-request";
import { screenOf } from "./harness";

const CLEAR = "\r\x1b[2K";

describe("canRedraw", () => {
  const tty = { isTTY: true };
  it("is true only for a terminal", () => {
    expect(canRedraw(tty, {})).toBe(true);
    expect(canRedraw({}, {})).toBe(false);
    expect(canRedraw({ isTTY: false }, {})).toBe(false);
  });

  it("is false for TERM=dumb", () => {
    expect(canRedraw(tty, { TERM: "dumb" })).toBe(false);
  });

  it("is false when GXY_NO_PROGRESS is set to anything but empty or 0", () => {
    expect(canRedraw(tty, { GXY_NO_PROGRESS: "1" })).toBe(false);
    expect(canRedraw(tty, { GXY_NO_PROGRESS: "yes" })).toBe(false);
    expect(canRedraw(tty, { GXY_NO_PROGRESS: "0" })).toBe(true);
    expect(canRedraw(tty, { GXY_NO_PROGRESS: "" })).toBe(true);
  });

  it("is false in CI, unless CI is empty, 0 or false", () => {
    expect(canRedraw(tty, { CI: "true" })).toBe(false);
    expect(canRedraw(tty, { CI: "1" })).toBe(false);
    expect(canRedraw(tty, { CI: "0" })).toBe(true);
    expect(canRedraw(tty, { CI: "false" })).toBe(true);
    expect(canRedraw(tty, { CI: "FALSE" })).toBe(true);
    expect(canRedraw(tty, { CI: "" })).toBe(true);
  });
});

describe("the status line", () => {
  function line(redraw: boolean) {
    const chunks: string[] = [];
    const status = createStatusLine({ write: (s) => void chunks.push(s) }, redraw);
    return { status, raw: () => chunks.join("") };
  }

  it("prints a plain line with a newline when nothing is live", () => {
    const { status, raw } = line(true);
    status.print("hello");
    expect(raw()).toBe("hello\n");
  });

  it("draws the live text with a clear-line and no newline", () => {
    const { status, raw } = line(true);
    status.show("waiting 3");
    status.show("waiting 2");
    expect(raw()).toBe(`${CLEAR}waiting 3${CLEAR}waiting 2`);
    expect(screenOf(raw())).toEqual(["waiting 2"]);
  });

  it("clears the live line, prints, and draws it again", () => {
    const { status, raw } = line(true);
    status.show("waiting");
    status.print("! a line");
    expect(raw()).toBe(`${CLEAR}waiting${CLEAR}! a line\nwaiting`);
    expect(screenOf(raw())).toEqual(["! a line", "waiting"]);
  });

  it("removes the live line on clear, once, and prints plainly after it", () => {
    const { status, raw } = line(true);
    status.show("waiting");
    status.clear();
    status.clear();
    status.print("done");
    expect(raw()).toBe(`${CLEAR}waiting${CLEAR}done\n`);
    expect(screenOf(raw())).toEqual(["done", ""]);
  });

  it("never draws, clears or redraws when the stream cannot", () => {
    const { status, raw } = line(false);
    status.show("waiting");
    status.print("a");
    status.clear();
    status.lineEchoed(nextStamp());
    expect(raw()).toBe("a\n");
  });

  // The terminal echoes Enter as a newline, which leaves the status line above the cursor.
  it("goes up, clears the echoed copy and draws the live line there when Enter was echoed", () => {
    const { status, raw } = line(true);
    status.show("waiting");
    status.lineEchoed(nextStamp());
    expect(raw()).toBe(`${CLEAR}waiting\x1b[1A${CLEAR}waiting`);
    // What the terminal does around it: the echo (`\r\n`) goes between the two writes.
    const typed = `${CLEAR}waiting\r\n\x1b[1A${CLEAR}waiting`;
    expect(screenOf(`${CLEAR}waiting\r\n`)).toEqual(["waiting", ""]);
    expect(screenOf(typed)).toEqual(["waiting", ""]);
    status.show("waiting 2");
    expect(screenOf(`${CLEAR}waiting\r\n\x1b[1A${CLEAR}waiting${CLEAR}waiting 2`)).toEqual([
      "waiting 2",
      "",
    ]);
  });

  it("writes nothing for an echoed line when no live line is showing", () => {
    const { status, raw } = line(true);
    status.lineEchoed(nextStamp());
    status.show("waiting");
    status.clear();
    status.lineEchoed(nextStamp());
    expect(raw()).toBe(`${CLEAR}waiting${CLEAR}`);
  });

  // An Enter typed ahead and read from a buffer was echoed before the live line was drawn, so there
  // is no copy under it: moving up would land on whatever is printed above.
  it("writes nothing for a line that arrived before the live line began", () => {
    const { status, raw } = line(true);
    const early = nextStamp();
    status.show("waiting");
    status.lineEchoed(early);
    status.show("waiting 2");
    status.lineEchoed(early);
    expect(raw()).toBe(`${CLEAR}waiting${CLEAR}waiting 2`);
    // A line that arrives while it is showing is still accounted for.
    status.lineEchoed(nextStamp());
    expect(raw()).toContain("\x1b[1A");
  });

  it("counts a live line that begins again after a clear from then on", () => {
    const { status, raw } = line(true);
    status.show("waiting");
    status.clear();
    const between = nextStamp();
    status.show("again");
    status.lineEchoed(between);
    expect(raw()).toBe(`${CLEAR}waiting${CLEAR}${CLEAR}again`);
  });
});

describe("approvalWait", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-11-30T12:00:00Z"));
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  const run = (redraw: boolean, lives: number) => {
    const chunks: string[] = [];
    const status = createStatusLine({ write: (s) => void chunks.push(s) }, redraw);
    const wait = approvalWait(status, new Date(Date.now() + lives * 1000), () => new Date());
    return { wait, raw: () => chunks.join("") };
  };

  it("counts down to 0:00 on a terminal and stops ticking there", async () => {
    const { wait, raw } = run(true, 3);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(screenOf(raw())).toEqual(["Waiting for approval (code expires in 0:00)…"]);
    const written = raw().length;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(raw().length).toBe(written);
    wait.stop();
    expect(screenOf(raw())).toEqual([""]);
  });

  it("shows every second even when the code does not expire on a whole second", async () => {
    // 10.4 s to live: the shown second changes 0.4 s in and every second after, so none is skipped.
    const { wait, raw } = run(true, 10.4);
    await vi.advanceTimersByTimeAsync(6000);
    const shown = raw().match(/expires in 0:(\d\d)/g);
    expect(shown).toEqual([
      "expires in 0:10",
      "expires in 0:09",
      "expires in 0:08",
      "expires in 0:07",
      "expires in 0:06",
      "expires in 0:05",
      "expires in 0:04",
    ]);
    wait.stop();
  });

  it("shows the second after a whole number of seconds, with no gap", async () => {
    const { wait, raw } = run(true, 10);
    await vi.advanceTimersByTimeAsync(2600);
    expect(raw().match(/expires in 0:(\d\d)/g)).toEqual([
      "expires in 0:10",
      "expires in 0:09",
      "expires in 0:08",
      "expires in 0:07",
    ]);
    wait.stop();
  });

  it("leaves no timer behind once stopped, and stopping twice is harmless", async () => {
    const live = run(true, 600);
    live.wait.stop();
    live.wait.stop();
    const quiet = run(false, 900);
    quiet.wait.stop();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("prints reminders at 5:00 and 1:00 when it cannot redraw, and no more", async () => {
    const { raw } = run(false, 900);
    await vi.advanceTimersByTimeAsync(900_000);
    expect(raw()).toBe(
      "Waiting for approval (code expires in 15:00)…\n" +
        "Still waiting for approval (code expires in 5:00)…\n" +
        "Still waiting for approval (code expires in 1:00)…\n",
    );
  });

  it("gives a code of exactly 5:00 only the 1:00 reminder", async () => {
    const { raw } = run(false, 300);
    await vi.advanceTimersByTimeAsync(300_000);
    expect(raw()).toBe(
      "Waiting for approval (code expires in 5:00)…\nStill waiting for approval (code expires in 1:00)…\n",
    );
  });
});

describe("withSlowNotice", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  /** A fetch that answers after `ms` of the fake clock, or fails then. */
  const after =
    (ms: number, fails = false): typeof fetch =>
    () =>
      new Promise((resolve, reject) =>
        setTimeout(() => {
          if (fails) reject(new TypeError("fetch failed"));
          else resolve(new Response("{}"));
        }, ms),
      );

  it("calls the hook once, at 5 s, with the limit the request has, for a request that is slow", async () => {
    const seen: number[] = [];
    const f = withSlowNotice(after(12_000), { limitMs: 30_000, onSlow: (l) => seen.push(l) });
    const done = f("http://x/");
    await vi.advanceTimersByTimeAsync(4999);
    expect(seen).toEqual([]);
    await vi.advanceTimersByTimeAsync(1);
    expect(seen).toEqual([30_000]);
    await vi.advanceTimersByTimeAsync(7000);
    await done;
    expect(seen).toEqual([30_000]);
  });

  it("says nothing for a request that answers in time, and leaves no timer", async () => {
    const seen: number[] = [];
    const f = withSlowNotice(after(4000), { limitMs: 30_000, onSlow: (l) => seen.push(l) });
    const done = f("http://x/");
    await vi.advanceTimersByTimeAsync(4000);
    await done;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(seen).toEqual([]);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("says nothing for a request that fails before the time, and passes the failure on", async () => {
    const seen: number[] = [];
    const f = withSlowNotice(after(1000, true), { limitMs: 30_000, onSlow: (l) => seen.push(l) });
    const done = f("http://x/");
    // Awaited below, once the timers have moved: awaiting it here would wait on the fake clock.
    // eslint-disable-next-line vitest/valid-expect
    const outcome = expect(done).rejects.toThrow("fetch failed");
    await vi.advanceTimersByTimeAsync(1000);
    await outcome;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(seen).toEqual([]);
  });

  it("tells once for each slow request, not once in all", async () => {
    const seen: number[] = [];
    const f = withSlowNotice(after(7000), { limitMs: 15_000, onSlow: (l) => seen.push(l) });
    const a = f("http://x/a");
    const b = f("http://x/b");
    await vi.advanceTimersByTimeAsync(7000);
    await Promise.all([a, b]);
    expect(seen).toEqual([15_000, 15_000]);
  });

  it("returns the fetch itself when there is nobody to tell", () => {
    const inner = after(1);
    expect(withSlowNotice(inner, { limitMs: 30_000 })).toBe(inner);
  });

  it("does not let a hook that throws break the request", async () => {
    const f = withSlowNotice(after(6000), {
      limitMs: 30_000,
      onSlow: () => {
        throw new Error("stderr closed");
      },
    });
    const done = f("http://x/");
    await vi.advanceTimersByTimeAsync(6000);
    await expect(done).resolves.toBeInstanceOf(Response);
  });
});
