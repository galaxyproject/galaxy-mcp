/**
 * What a person sees while `login` waits: the approval countdown (redrawn on a terminal, a line now
 * and then in a log), what the poll loop reports, the "approved" line, and the notice for a slow
 * request. The poll loop itself is tested against a real fake Galaxy in oauth-polling.test.ts; here
 * the wait is a promise the test settles and feeds events to, under fake timers, so every second
 * of it is deterministic.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loginCommand } from "../../src/auth/commands/login";
import {
  AuthError,
  type PollEvent,
  RefusedTokenError,
  type TokenGrant,
} from "../../src/auth/types";
import { DAY, FAKE_TOKEN, HOST, harness, screenOf, type Harness } from "./harness";

const HOST_ARG = "https://dev.galaxy.example.org";
const CLEAR = "\r\x1b[2K";
// eslint-disable-next-line no-control-regex -- a carriage return or an escape code is what a live line leaves
const ESC_OR_CR = /[\r\x1b]/;
const GRANT: TokenGrant = { accessToken: FAKE_TOKEN, expiresIn: 3600, scopes: [] };

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date(DAY));
});
afterEach(() => {
  vi.useRealTimers();
});

/**
 * A harness on the fake clock whose wait for approval the test controls: `emit` sends the poll loop's
 * events, `resolve` and `reject` end it, and a Ctrl-C rejects it as the real one does. The code
 * lives for `lives` seconds from now (the harness's default is 14:52).
 */
function waiting(
  opts: {
    tty?: boolean;
    interactive?: boolean;
    env?: Record<string, string>;
    lives?: number;
    colour?: boolean;
  } = {},
) {
  // Plain marks unless the test is about colour, so a terminal run reads the same as a log.
  const h = harness({
    tty: opts.tty,
    interactive: opts.interactive,
    env: { ...(opts.colour ? {} : { NO_COLOR: "1" }), ...opts.env },
  });
  h.deps.now = () => new Date();
  if (opts.lives !== undefined)
    h.server.pending.expiresAt = new Date(Date.now() + opts.lives * 1000);
  const ctl: {
    emit: (e: PollEvent) => void;
    resolve: (g: TokenGrant) => void;
    reject: (e: Error) => void;
  } = { emit: () => {}, resolve: () => {}, reject: () => {} };
  h.server.pending.waitForApproval = (signal, onEvent) =>
    new Promise<TokenGrant>((resolve, reject) => {
      ctl.emit = (e) => onEvent?.(e);
      ctl.resolve = resolve;
      ctl.reject = reject;
      signal?.addEventListener(
        "abort",
        () => {
          reject(new Error("aborted"));
        },
        { once: true },
      );
    });
  return { h, ctl };
}

/** Start `login`; call `settle` to let it reach the wait for approval. */
function startLogin(h: Harness, signal?: AbortSignal) {
  return loginCommand({ host: HOST_ARG, signal }, h.deps);
}
/** Let `login` run on to where it is waiting (nothing else moves the fake clock). */
const settle = () => vi.advanceTimersByTimeAsync(0);

const live = (lines: string[]) => lines.filter((l) => l.includes("Waiting for approval"));

describe("the approval countdown on a terminal", () => {
  it("is one line, redrawn in place each second", async () => {
    const { h } = waiting({ tty: true });
    void startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(0);
    expect(live(screenOf(h.cap.err))).toEqual(["Waiting for approval (code expires in 14:52)…"]);
    await vi.advanceTimersByTimeAsync(3000);
    // The same line, three seconds on, and still only one of them on screen.
    expect(live(screenOf(h.cap.err))).toEqual(["Waiting for approval (code expires in 14:49)…"]);
    expect(h.cap.err).toContain(`${CLEAR}Waiting for approval (code expires in 14:50)…`);
    expect(h.cap.err.match(/Waiting for approval/g)).toHaveLength(4);
  });

  // A terminal echoes the Enter it reads as a newline, which moves the cursor under the countdown
  // and leaves the countdown above it. The harness's stdin has no terminal, so the test echoes.
  it("does not show a second copy when the Enter that opens the browser is echoed under it", async () => {
    const { h } = waiting({ tty: true, interactive: true });
    void startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    h.cap.stderr.write("\r\n"); // the echo
    h.stdin.write("\n");
    await vi.advanceTimersByTimeAsync(0);
    expect(h.opened).toEqual(["https://dev.galaxy.example.org/login/device"]);
    expect(live(screenOf(h.cap.err))).toEqual(["Waiting for approval (code expires in 14:50)…"]);
    await vi.advanceTimersByTimeAsync(3000);
    expect(live(screenOf(h.cap.err))).toEqual(["Waiting for approval (code expires in 14:47)…"]);
    expect(screenOf(h.cap.err).at(-1)).toBe("");
  });

  // The Galaxy URL prompt reads stdin through the same reader. An Enter typed ahead of its answer is
  // buffered by it, and echoed before any countdown: reading it later must not move the cursor up
  // onto the lines above.
  it("leaves the lines above alone for an Enter typed ahead and read from the buffer", async () => {
    const { h } = waiting({ tty: true, interactive: true });
    h.stdin.write("dev.galaxy.example.org\n\n");
    void loginCommand({}, h.deps);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    // As today, the buffered Enter is still taken as the answer to the offer.
    expect(h.opened).toEqual(["https://dev.galaxy.example.org/login/device"]);
    expect(h.cap.err).not.toContain("\x1b[1A");
    const screen = screenOf(h.cap.err);
    expect(live(screen)).toEqual(["Waiting for approval (code expires in 14:50)…"]);
    expect(screen.filter((l) => l.includes("Press Enter"))).toHaveLength(1);
    expect(screen.some((l) => l.includes("One-time code:"))).toBe(true);
  });

  it("writes no cursor movement for that Enter when the countdown is not redrawn", async () => {
    for (const { tty, env } of [
      { tty: false, env: {} },
      { tty: true, env: { GXY_NO_PROGRESS: "1" } },
      { tty: true, env: { TERM: "dumb" } },
    ]) {
      const { h } = waiting({ tty, interactive: true, env });
      void startLogin(h);
      await settle();
      h.stdin.write("\n");
      await vi.advanceTimersByTimeAsync(0);
      expect(h.opened).toEqual(["https://dev.galaxy.example.org/login/device"]);
      expect(h.cap.err).not.toContain("\x1b");
    }
  });

  it("is cleared when the login is approved, and what follows is printed on a clean line", async () => {
    const { h, ctl } = waiting({ tty: true });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    ctl.resolve(GRANT);
    expect(await done).toBe(0);
    const screen = screenOf(h.cap.err);
    expect(live(screen)).toEqual([]);
    expect(screen).toContain("✓ Approved.");
    expect(screen.some((l) => l.startsWith("✓ Logged in to"))).toBe(true);
    // Nothing is left ticking once the wait is over.
    const written = h.cap.err.length;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(h.cap.err.length).toBe(written);
  });

  it("is cleared when the wait fails, and the error is the last thing on screen", async () => {
    const { h, ctl } = waiting({ tty: true });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    ctl.reject(new AuthError("expired", "The login code expired before it was approved."));
    expect(await done).toBe(77);
    const screen = screenOf(h.cap.err);
    expect(live(screen)).toEqual([]);
    expect(screen.filter(Boolean).at(-1)).toBe("✗ The login code expired before it was approved.");
    expect(screen).not.toContain("✓ Approved.");
  });

  it("is cleared on Ctrl-C, which says Cancelled and exits 130", async () => {
    const { h } = waiting({ tty: true });
    const ac = new AbortController();
    const done = startLogin(h, ac.signal);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    ac.abort();
    expect(await done).toBe(130);
    const screen = screenOf(h.cap.err);
    expect(live(screen)).toEqual([]);
    expect(screen.filter(Boolean).at(-1)).toBe("Cancelled.");
  });

  it("is put round any other line printed while it is live, not overwritten by it", async () => {
    const { h, ctl } = waiting({ tty: true });
    void startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(0);
    ctl.emit({
      kind: "retry",
      why: { type: "status", status: 503 },
      delayMs: 8000,
      attempt: 3,
      max: 10,
    });
    expect(h.cap.err).toContain(
      `${CLEAR}! https://dev.galaxy.example.org answered 503; trying again in 8 s (3 of 10).\nWaiting for approval (code expires in 14:52)…`,
    );
    const screen = screenOf(h.cap.err);
    expect(screen.at(-1)).toBe("Waiting for approval (code expires in 14:52)…");
    expect(screen).toContain(
      "! https://dev.galaxy.example.org answered 503; trying again in 8 s (3 of 10).",
    );
  });

  it("is not drawn when TERM says the terminal cannot move the cursor", async () => {
    const { h, ctl } = waiting({ tty: true, env: { TERM: "dumb" } });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(5000);
    expect(h.cap.err).not.toContain("\x1b");
    expect(h.cap.err).not.toContain("\r");
    expect(h.cap.err.match(/Waiting for approval/g)).toHaveLength(1);
    ctl.resolve(GRANT);
    await done;
  });
});

describe("opting out of the live countdown on a terminal", () => {
  it.each([
    ["GXY_NO_PROGRESS=1", { GXY_NO_PROGRESS: "1" }],
    ["CI=true", { CI: "true" }],
  ])("%s gives a terminal the log behaviour: one line, then reminders", async (_what, env) => {
    const { h, ctl } = waiting({ tty: true, env });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(9 * 60_000 + 52_000);
    expect(h.cap.err).not.toMatch(ESC_OR_CR);
    expect(h.cap.err.match(/Waiting for approval/g)).toHaveLength(1);
    expect(h.cap.err).toContain("Still waiting for approval (code expires in 5:00)…\n");
    ctl.resolve(GRANT);
    await done;
  });

  it.each([
    ["GXY_NO_PROGRESS=0", { GXY_NO_PROGRESS: "0" }],
    ["CI=false", { CI: "false" }],
    ["an empty GXY_NO_PROGRESS", { GXY_NO_PROGRESS: "" }],
  ])("%s does not opt out", async (_what, env) => {
    const { h, ctl } = waiting({ tty: true, env });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(2000);
    expect(h.cap.err).toContain(CLEAR);
    ctl.resolve(GRANT);
    await done;
  });

  it("still colours the marks, since colour has its own switches", async () => {
    const { h, ctl } = waiting({ tty: true, colour: true, env: { GXY_NO_PROGRESS: "1" } });
    const done = startLogin(h);
    await settle();
    ctl.resolve(GRANT);
    await done;
    expect(h.cap.err).toContain("\x1b[32m✓\x1b[39m Approved.");
  });
});

describe("the approval wait in a log or a pipe", () => {
  it("prints the first line once and no control characters", async () => {
    const { h } = waiting();
    void startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(h.cap.err).toContain("Waiting for approval (code expires in 14:52)…\n");
    expect(h.cap.err.match(/Waiting for approval/g)).toHaveLength(1);
    expect(h.cap.err).not.toMatch(ESC_OR_CR);
  });

  it("reminds at 5:00 and at 1:00 left, once each", async () => {
    const { h, ctl } = waiting();
    const done = startLogin(h);
    await settle();
    // 14:52 left, so 5:00 left is 9:52 in.
    await vi.advanceTimersByTimeAsync(9 * 60_000 + 51_000);
    expect(h.cap.err).not.toContain("Still waiting");
    await vi.advanceTimersByTimeAsync(1000);
    expect(h.cap.err).toContain("Still waiting for approval (code expires in 5:00)…\n");
    await vi.advanceTimersByTimeAsync(4 * 60_000 - 1);
    expect(h.cap.err.match(/Still waiting/g)).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(h.cap.err).toContain("Still waiting for approval (code expires in 1:00)…\n");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(h.cap.err.match(/Still waiting/g)).toHaveLength(2);
    ctl.resolve(GRANT);
    await done;
  });

  it("skips the reminders a short-lived code never reaches", async () => {
    const { h, ctl } = waiting({ lives: 200 });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(190_000);
    // 3:20 to live: no 5:00 reminder, but the 1:00 one still comes.
    expect(h.cap.err).not.toContain("(code expires in 5:00)");
    expect(h.cap.err).toContain("Still waiting for approval (code expires in 1:00)…");
    ctl.resolve(GRANT);
    await done;
  });

  it("sends no reminder for a code that lives under a minute", async () => {
    const { h, ctl } = waiting({ lives: 45 });
    const done = startLogin(h);
    await settle();
    await vi.advanceTimersByTimeAsync(40_000);
    expect(h.cap.err).not.toContain("Still waiting");
    ctl.resolve(GRANT);
    await done;
  });

  it.each(["approved", "failed", "cancelled"] as const)(
    "stops reminding once the wait is %s",
    async (how) => {
      const { h, ctl } = waiting();
      const ac = new AbortController();
      const done = startLogin(h, ac.signal);
      await settle();
      await vi.advanceTimersByTimeAsync(60_000);
      if (how === "approved") ctl.resolve(GRANT);
      else if (how === "failed") ctl.reject(new AuthError("denied", "The login was denied."));
      else ac.abort();
      await done;
      await vi.advanceTimersByTimeAsync(20 * 60_000);
      expect(h.cap.err).not.toContain("Still waiting");
    },
  );
});

describe("what the poll loop reports", () => {
  const feed = async (event: PollEvent, tty = false) => {
    const { h, ctl } = waiting({ tty });
    const done = startLogin(h);
    await settle();
    ctl.emit(event);
    ctl.resolve(GRANT);
    await done;
    return screenOf(h.cap.err).filter(Boolean);
  };

  it("says what a 5xx or 429 was, when it will try again, and how many failures it has had", async () => {
    const lines = await feed({
      kind: "retry",
      why: { type: "status", status: 503 },
      delayMs: 7200,
      attempt: 3,
      max: 10,
    });
    expect(lines).toContain(`! ${HOST} answered 503; trying again in 8 s (3 of 10).`);
    const throttled = await feed({
      kind: "retry",
      why: { type: "status", status: 429 },
      delayMs: 10_000,
      attempt: 1,
      max: 10,
    });
    expect(throttled).toContain(`! ${HOST} answered 429; trying again in 10 s (1 of 10).`);
  });

  it("says a request timed out, with the limit it had", async () => {
    const lines = await feed({
      kind: "retry",
      why: { type: "timeout", limitMs: 30_000 },
      delayMs: 10_000,
      attempt: 2,
      max: 10,
    });
    expect(lines).toContain(
      `! ${HOST} did not answer within 30 s; trying again in 10 s (2 of 10).`,
    );
  });

  it("says the server could not be reached, and why", async () => {
    const lines = await feed({
      kind: "retry",
      why: { type: "network", detail: "connect ECONNREFUSED 127.0.0.1:9" },
      delayMs: 20_000,
      attempt: 4,
      max: 10,
    });
    expect(lines).toContain(
      `! Could not reach ${HOST} (connect ECONNREFUSED 127.0.0.1:9); trying again in 20 s (4 of 10).`,
    );
  });

  it("strips terminal control characters from a network detail", async () => {
    const lines = await feed({
      kind: "retry",
      why: { type: "network", detail: "bad\x1b[2Jnews" },
      delayMs: 1000,
      attempt: 1,
      max: 10,
    });
    expect(lines.join("\n")).not.toContain("\x1b");
  });

  it("says when the server is answering again", async () => {
    expect(await feed({ kind: "recovered" })).toContain(`✓ ${HOST} is answering again.`);
  });

  it("says when Galaxy asked to be polled less often, with the new interval", async () => {
    expect(await feed({ kind: "slow_down", intervalMs: 10_000 })).toContain(
      "Galaxy asked gxy to poll less often; now checking every 10 s.",
    );
  });

  it("prints one line per event, none repeated by the countdown", async () => {
    const { h, ctl } = waiting();
    const done = startLogin(h);
    await settle();
    ctl.emit({ kind: "slow_down", intervalMs: 10_000 });
    await vi.advanceTimersByTimeAsync(30_000);
    ctl.emit({ kind: "slow_down", intervalMs: 15_000 });
    ctl.resolve(GRANT);
    await done;
    expect(h.cap.err.match(/poll less often/g)).toHaveLength(2);
    expect(h.cap.err).toContain("now checking every 15 s.");
  });

  it("never puts a token or a device code in what it says", async () => {
    const { h, ctl } = waiting({ tty: true });
    const done = startLogin(h);
    await settle();
    ctl.emit({
      kind: "retry",
      why: { type: "status", status: 502 },
      delayMs: 5000,
      attempt: 1,
      max: 10,
    });
    ctl.emit({ kind: "recovered" });
    ctl.resolve(GRANT);
    await done;
    expect(h.cap.err).not.toContain(FAKE_TOKEN);
  });
});

describe("after approval", () => {
  it("says so as soon as the token arrives, before the login is checked and kept", async () => {
    const { h, ctl } = waiting();
    // The live check is slow: the person has to know the approval worked while it runs.
    let finish: (w: { username: string }) => void = () => {};
    h.deps.whoami = () => new Promise((resolve) => void (finish = resolve));
    const done = startLogin(h);
    await settle();
    ctl.resolve(GRANT);
    await vi.advanceTimersByTimeAsync(0);
    expect(h.cap.err).toContain("✓ Approved.\n");
    expect(h.cap.err).not.toContain("Logged in");
    finish({ username: "aioue" });
    expect(await done).toBe(0);
    expect(h.cap.err.indexOf("✓ Approved.")).toBeLessThan(h.cap.err.indexOf("✓ Logged in"));
    expect(h.cap.err.match(/Approved/g)).toHaveLength(1);
  });

  it("is not said when the wait fails", async () => {
    const { h, ctl } = waiting();
    const done = startLogin(h);
    await settle();
    ctl.reject(new AuthError("denied", "The login was denied on the approval page."));
    expect(await done).toBe(77);
    expect(h.cap.err).not.toContain("Approved");
  });

  it("is not said for a token the client refused", async () => {
    const { h, ctl } = waiting();
    const done = startLogin(h);
    await settle();
    ctl.reject(new RefusedTokenError(`${HOST} sent a login token that gxy can't use: x.`));
    expect(await done).toBe(76);
    expect(h.cap.err).not.toContain("Approved");
  });
});

describe("a request that is slow to answer", () => {
  it("is reported for discovery, naming the Galaxy and the real limit", async () => {
    const { h, ctl } = waiting();
    const done = startLogin(h);
    await settle();
    h.hooksSeen.discover[0]!.onSlowRequest!(30_000);
    expect(h.cap.err).toContain(
      "Still waiting for https://dev.galaxy.example.org to answer (gives up after 30 s)…\n",
    );
    ctl.resolve(GRANT);
    await done;
  });

  it("is reported for the live check after approval, with the limit that check has", async () => {
    const { h, ctl } = waiting();
    h.deps.whoami = (_b, _t, _s, hooks) => {
      hooks?.onSlowRequest?.(15_000);
      return Promise.resolve({ username: "aioue" });
    };
    const done = startLogin(h);
    await settle();
    ctl.resolve(GRANT);
    await done;
    expect(h.cap.err).toContain(
      "Still waiting for https://dev.galaxy.example.org to answer (gives up after 15 s)…",
    );
  });

  it("is reported for the live check of a pasted key", async () => {
    const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
    h.deps.whoami = (_b, _t, _s, hooks) => {
      hooks?.onSlowRequest?.(15_000);
      return Promise.resolve({ username: "aioue" });
    };
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(0);
    expect(h.cap.err).toContain(
      "Still waiting for https://dev.galaxy.example.org to answer (gives up after 15 s)…",
    );
  });

  it("is put round the live countdown on a terminal", async () => {
    const { h } = waiting({ tty: true });
    void startLogin(h);
    await settle();
    h.hooksSeen.discover[0]!.onSlowRequest!(30_000);
    const screen = screenOf(h.cap.err);
    expect(screen).toContain(
      "Still waiting for https://dev.galaxy.example.org to answer (gives up after 30 s)…",
    );
    expect(screen.at(-1)).toContain("Waiting for approval");
  });
});
