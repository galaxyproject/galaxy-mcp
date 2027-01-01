/**
 * How the device login waits: the interval and `slow_down` (RFC 8628 §3.5), transient
 * failures, Retry-After, the local deadline and cancelling.
 *
 * Timing tests fake only `setTimeout` and `clearTimeout`, so the sockets still run for real.
 * They do not guess how long the sockets need: the client's `fetch` is wrapped to know when
 * a request has been answered in full, and after each step of the fake clock `tick` waits for
 * exactly that. What remains after it is in-process work with no I/O left to wait for.
 *
 * `setImmediate` is left real: `until` needs real event-loop turns to see the sockets finish.
 * The client's own deadline is a plain `setTimeout`, not `AbortSignal.timeout`, so that these
 * fake timers can move it (oauth.ts).
 */
import { ReadableStream } from "node:stream/web";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { discover as discoverWith, type DiscoverOptions } from "../../src/auth/oauth";
import type { BaseUrl, PendingDeviceLogin, PollEvent } from "../../src/auth/types";
import { abortReason } from "../../src/auth/abort";
import { answeredStatus, wasAnswered } from "../../src/auth/network";
import { createDebug } from "../../src/auth/debug";
import { useFakeGalaxies, type FakeGalaxy } from "../support/fake-galaxy";
import { authErrorOf, expectNoSecrets } from "./harness";

/** Discovery with no floor on the poll interval: the fake asks for 10 ms, and the real floor is 1 s. */
const discover = (baseUrl: BaseUrl, options: DiscoverOptions = {}) =>
  discoverWith(baseUrl, { minIntervalMs: 0, ...options });

const start = useFakeGalaxies();
let galaxy: FakeGalaxy;
const url = () => galaxy.baseUrl as BaseUrl;
const tokenRequests = () => galaxy.requestsTo("/oauth/token").length;

afterEach(() => {
  vi.useRealTimers();
});

/** The URL a `fetch` was given, whichever way it was given. */
const urlOf = (input: Parameters<typeof fetch>[0]): string =>
  input instanceof Request ? input.url : input.toString();

/** Real event-loop turns until `condition` holds, or fail after a generous bound. */
async function until(condition: () => boolean, what: string): Promise<void> {
  const deadline = performance.now() + 10_000;
  while (!condition()) {
    if (performance.now() > deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise((resolve) => setImmediate(resolve));
  }
}
const turn = () => new Promise((resolve) => setImmediate(resolve));

/** A `fetch` that knows how many requests are still waiting for their answer (body included). */
function tracked() {
  let inflight = 0;
  const impl: typeof fetch = async (input, init) => {
    inflight += 1;
    try {
      const res = await fetch(input, init);
      await res.clone().arrayBuffer();
      return res;
    } finally {
      inflight -= 1;
    }
  };
  return { fetch: impl, idle: () => inflight === 0 };
}

/** Discovery through a tracked `fetch`. */
async function connect() {
  const net = tracked();
  return { server: await discover(url(), { fetch: net.fetch }), net };
}

/** Slack on top of an interval, so a step lands just after the timer it means to fire. */
const JUST_AFTER = 100;

/**
 * Start waiting under fake timers. `tick(ms)` moves the clock, then waits for any poll it fired to be answered.
 *
 * The fake `setTimeout` is the one Node's own `fetch` (undici) sees too. Before it sends a request on a socket
 * it has used already, the undici in Node 26.8 (8.10.x; 26.13's 8.12.x no longer does) waits for a
 * `setTimeout(0)`. When a step ends on the very timer that starts a poll, the clock has stopped by the time
 * undici sets that one, so it is due a millisecond ahead and the request would wait for a clock nobody moves.
 * So `tick` moves the clock one more millisecond before it waits.
 */
function startWaiting(
  pending: PendingDeviceLogin,
  net: { idle: () => boolean },
  signal?: AbortSignal,
  onEvent?: (event: PollEvent) => void,
) {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const done = pending.waitForApproval(signal, onEvent);
  return {
    done,
    async tick(ms: number) {
      await vi.advanceTimersByTimeAsync(ms);
      await vi.advanceTimersByTimeAsync(1);
      await until(net.idle, "the poll to be answered");
      await turn();
      await turn();
    },
  };
}

describe("polling", () => {
  beforeEach(async () => {
    galaxy = await start({ interval: 0.01 });
  });

  it("keeps polling while pending, then succeeds once approved", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    const done = pending.waitForApproval();
    await vi.waitFor(() => {
      expect(tokenRequests()).toBeGreaterThanOrEqual(3);
    });
    galaxy.approve(pending.userCode, { scopes: ["read"] });
    await expect(done).resolves.toMatchObject({ scopes: ["read"] });
  });

  // RFC 8628 §3.2: `interval` is the least the client waits between polls to the token endpoint.
  it("waits the server's interval before the first poll and between polls", async () => {
    galaxy = await start({ interval: 2 });
    const { server, net } = await connect();
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);
    const pending = galaxy.pendingCodes()[0]!;

    await w.tick(2000 - JUST_AFTER);
    expect(tokenRequests()).toBe(0);
    await w.tick(2 * JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await w.tick(2000 - 2 * JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await w.tick(2 * JUST_AFTER);
    expect(tokenRequests()).toBe(2);

    galaxy.approve(pending);
    await vi.advanceTimersByTimeAsync(2000 + JUST_AFTER);
    await expect(w.done).resolves.toMatchObject({ scopes: [] });
  });

  it("adds 5 seconds to the interval after slow_down", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    galaxy.slowDown(1);
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);

    await w.tick(1000 + JUST_AFTER); // first poll: slow_down
    expect(tokenRequests()).toBe(1);
    // The interval is now 6 s: not yet. It stays 6 s from here on (the last wait is 6 s too), because
    // slow_down sets a new interval rather than delaying one poll.
    await w.tick(6000 - 2 * JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await w.tick(3 * JUST_AFTER);
    expect(tokenRequests()).toBe(2);

    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(6000 + JUST_AFTER);
    await expect(w.done).resolves.toBeDefined();
  });
});

// Giving openid-client a signal replaces its own `expires_in` deadline (oauth.ts), so the deadline
// is the client's, and these show that it still ends the wait.
describe("the local deadline", () => {
  it("rejects with expired when the code's lifetime passes, even if the server never says so", async () => {
    // The server stays pending: its clock is the real one, which this test never moves.
    galaxy = await start({ interval: 100, deviceExpiresIn: 250 });
    const { server, net } = await connect();
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined); // it rejects while the clock is still being moved

    await w.tick(100_000 + JUST_AFTER);
    expect(tokenRequests()).toBeGreaterThanOrEqual(1);
    await vi.advanceTimersByTimeAsync(200_000);
    expect((await authErrorOf(w.done)).kind).toBe("expired");
  });

  it("still ends at the deadline when the server keeps failing, so only the local timer can end it", async () => {
    galaxy = await start({ interval: 100, deviceExpiresIn: 250 });
    const { server, net } = await connect();
    galaxy.failTokenPolls(1000, { status: 502 });
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined); // it rejects while the clock is still being moved

    await w.tick(100_000 + JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await vi.advanceTimersByTimeAsync(300_000);
    const e = await authErrorOf(w.done);
    expect(e.kind).toBe("expired");
    // An outage that outlasts the code must not read as nobody approving it.
    expect(e.message).toContain("HTTP 502");
  });

  // A request in flight at the deadline is ended with it, and not left for the library's own 30 s
  // timeout. Real timers: the code's lifetime is the shortest the client allows, 1 s.
  it("ends a poll that never answers when the code expires", async () => {
    galaxy = await start({ interval: 0.01, deviceExpiresIn: 1 });
    const server = await discover(url());
    galaxy.failTokenPolls(1000, { hang: true });
    const pending = await server.startDeviceLogin();
    const started = Date.now();
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("expired");
    expect(Date.now() - started).toBeLessThan(5000);
  });
});

// The server chooses these numbers, and `setTimeout` fires at once for more than 2^31 ms.
describe("numbers the server chooses", () => {
  it("polls an interval of years every 60 s at most", async () => {
    galaxy = await start({ interval: 3e6 });
    const { server, net } = await connect();
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);
    await w.tick(60_000 + JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(60_000 + JUST_AFTER);
    await expect(w.done).resolves.toBeDefined();
  });

  it("never polls sooner than a second, however small an interval is asked for", async () => {
    galaxy = await start({ interval: 0.001 });
    const net = tracked();
    const server = await discoverWith(url(), { fetch: net.fetch }); // the real floor
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);
    await w.tick(900);
    expect(tokenRequests()).toBe(0);
    await w.tick(200);
    expect(tokenRequests()).toBe(1);
    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(1100);
    await expect(w.done).resolves.toBeDefined();
  });

  it("caps a Retry-After of years at 60 s", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    galaxy.failTokenPolls(1, { status: 429, headers: { "retry-after": "99999999999" } });
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);
    await w.tick(1000 + JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await w.tick(58_000);
    expect(tokenRequests()).toBe(1);
    await w.tick(2000 + JUST_AFTER);
    expect(tokenRequests()).toBe(2);
    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(1100);
    await expect(w.done).resolves.toBeDefined();
  });

  // RFC 9110 §10.2.3 allows an HTTP date. The clock `Date.now` reads is real here (only timers are
  // faked), so the date is 30 s from the real now.
  it("honours a Retry-After given as an HTTP date", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    const at = new Date(Date.now() + 30_000).toUTCString();
    galaxy.failTokenPolls(1, { status: 429, headers: { "retry-after": at } });
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);
    await w.tick(1000 + JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    await w.tick(25_000);
    expect(tokenRequests()).toBe(1);
    await w.tick(6000);
    expect(tokenRequests()).toBe(2);
    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(1100);
    await expect(w.done).resolves.toBeDefined();
  });
});

// RFC 8628 §3.5 from the server's side: the fake answers `slow_down` to a poll that comes before
// the interval is up, so a client that ignored `interval` would be told so.
describe("a server that enforces the interval", () => {
  it("is never polled too fast", async () => {
    galaxy = await start({ interval: 0.1, enforceInterval: true });
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    const done = pending.waitForApproval();
    await vi.waitFor(() => {
      expect(tokenRequests()).toBeGreaterThanOrEqual(3);
    });
    galaxy.approve(pending.userCode);
    await done;
    expect(galaxy.tooFastPolls()).toBe(0);
  });
});

const eventsOf = () => {
  const events: PollEvent[] = [];
  return { events, onEvent: (e: PollEvent) => void events.push(e) };
};

// A login waits as long as the code lives, so one dropped connection or 5xx must not end it. What
// does end it at once is a failure that retrying cannot fix: an OAuth error that is not
// `authorization_pending` or `slow_down`, a 4xx other than 429, or a certificate error.
describe("transient failures", () => {
  beforeEach(async () => {
    galaxy = await start({ interval: 0.01 });
  });

  it("keeps polling through connection resets, then succeeds", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(2, { reset: true });
    galaxy.approve(pending.userCode, { scopes: ["read"] });
    await expect(pending.waitForApproval()).resolves.toMatchObject({ scopes: ["read"] });
    expect(tokenRequests()).toBeGreaterThan(2);
  });

  // A 400 is the "still waiting" answer, and a 200 the token's.
  it.each([
    ["a pending answer", 400],
    ["a 200", 200],
  ])("keeps polling when the connection drops in the middle of %s", async (_what, status) => {
    let drops = 2;
    const server = await discover(url(), {
      fetch: async (input, init) => {
        const res = await fetch(input, init);
        if (!res.url.endsWith("/oauth/token") || drops-- <= 0) return res;
        const body = new ReadableStream({
          start(c) {
            c.enqueue(new TextEncoder().encode('{"error":"auth'));
            c.error(new TypeError("terminated", { cause: new Error("other side closed") }));
          },
        });
        return new Response(body, { status, headers: res.headers });
      },
    });
    const pending = await server.startDeviceLogin();
    const { events, onEvent } = eventsOf();
    const done = pending.waitForApproval(undefined, onEvent);
    await vi.waitFor(() => {
      expect(tokenRequests()).toBeGreaterThan(2);
    });
    galaxy.approve(pending.userCode, { scopes: ["read"] });
    await expect(done).resolves.toMatchObject({ scopes: ["read"] });
    expect(events[0]).toMatchObject({
      kind: "retry",
      why: { type: "network", detail: "other side closed" },
    });
  });

  it.each([502, 503, 504])("keeps polling through an HTML %i", async (status) => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(2, { status });
    galaxy.approve(pending.userCode);
    const grant = await pending.waitForApproval();
    expect(galaxy.issuedTokens()).toContain(grant.accessToken);
  });

  // openid-client's own 30 s limit on a request arrives as `OAUTH_TIMEOUT`, not as a `TimeoutError`.
  // RFC 8628 §3.5: after a connection timeout the client reduces its polling frequency, then retries.
  // A real timeout, a short one: `AbortSignal.timeout` is not faked. The limit covers every request
  // here, the real ones to the fake Galaxy too, so it is 1 s: a busy machine can take 150 ms over them.
  it("retries a poll that times out, then succeeds", async () => {
    const server = await discover(url(), { requestTimeoutMs: 1000 });
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { hang: true });
    galaxy.approve(pending.userCode, { scopes: ["read"] });
    await expect(pending.waitForApproval()).resolves.toMatchObject({ scopes: ["read"] });
    expect(tokenRequests()).toBeGreaterThanOrEqual(2);
  });

  // The same limit when the headers arrive and the body then stalls: `response.json()` rejects with
  // the `TimeoutError`, which oauth4webapi wraps as a parse error (`OAUTH_PARSE_ERROR`). That is the
  // network not answering, so it is retried like any other timeout and not a protocol failure.
  it("retries a poll whose body stalls after the headers, then succeeds", async () => {
    let stalled = 0;
    const stalling: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/token") || stalled > 0) return fetch(input, init);
      stalled += 1;
      const signal = init!.signal!;
      const body = new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode("{"));
          signal.addEventListener(
            "abort",
            () => {
              controller.error(signal.reason);
            },
            { once: true },
          );
        },
      });
      return Promise.resolve(
        new Response(body, { status: 200, headers: { "content-type": "application/json" } }),
      );
    };
    const server = await discover(url(), { fetch: stalling, requestTimeoutMs: 1000 });
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { scopes: ["read"] });
    await expect(pending.waitForApproval()).resolves.toMatchObject({ scopes: ["read"] });
    expect(stalled).toBe(1);
    expect(tokenRequests()).toBeGreaterThanOrEqual(1);
  });

  it("keeps polling through a 500 with an OAuth error body", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { status: 500, body: JSON.stringify({ error: "server_error" }) });
    galaxy.approve(pending.userCode);
    const grant = await pending.waitForApproval();
    expect(galaxy.issuedTokens()).toContain(grant.accessToken);
  });

  it("fails at once on an OAuth error that is not pending or slow_down", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.setTokenOverride({ status: 400, body: JSON.stringify({ error: "server_error" }) });
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("protocol");
    expect(tokenRequests()).toBe(1);
  });

  it("fails at once on a 4xx that is not 429", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(5, { status: 403 });
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("protocol");
    expect(tokenRequests()).toBe(1);
  });

  it("fails at once on a certificate error, naming how to fix it", async () => {
    let attempts = 0;
    const tlsFetch: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/token")) return fetch(input, init);
      attempts += 1;
      return Promise.reject(
        Object.assign(new TypeError("fetch failed"), {
          cause: Object.assign(new Error("self-signed certificate"), {
            code: "DEPTH_ZERO_SELF_SIGNED_CERT",
          }),
        }),
      );
    };
    const server = await discover(url(), { fetch: tlsFetch });
    const pending = await server.startDeviceLogin();
    const e = await authErrorOf(pending.waitForApproval());
    expect(e.kind).toBe("network");
    expect(e.message).toContain("NODE_EXTRA_CA_CERTS");
    expect(attempts).toBe(1);
  });

  // A TypeError with a code is the library or Node refusing what we asked, not the network: retrying
  // would only repeat it until the code expired.
  it("fails at once on a coded TypeError, which is not the network", async () => {
    let attempts = 0;
    const broken: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/token")) return fetch(input, init);
      attempts += 1;
      return Promise.reject(
        Object.assign(new TypeError("bad argument"), { code: "ERR_INVALID_ARG_TYPE" }),
      );
    };
    const server = await discover(url(), { fetch: broken });
    const pending = await server.startDeviceLogin();
    await authErrorOf(pending.waitForApproval());
    expect(attempts).toBe(1);
  });

  // A bug that throws the same uncoded TypeError on every poll looks like the network, so it is
  // retried, but only a few times: not until the code expires and the failure is called "expired".
  describe("a failure that never goes away", () => {
    /** A token endpoint that fails with an uncoded TypeError, except on the calls `answer` names. */
    const flaky = (answer: (call: number) => boolean) => {
      let calls = 0;
      const impl: typeof fetch = (input, init) => {
        if (!urlOf(input).endsWith("/oauth/token")) return fetch(input, init);
        calls += 1;
        if (answer(calls)) return fetch(input, init);
        return Promise.reject(new TypeError("Cannot read properties of undefined"));
      };
      return { fetch: impl, calls: () => calls };
    };
    const idle = { idle: () => true };

    it("is reported as itself after 10 polls, not as an expired code", async () => {
      const net = flaky(() => false);
      const server = await discover(url(), { fetch: net.fetch });
      const w = startWaiting(await server.startDeviceLogin(), idle);
      const outcome = authErrorOf(w.done);
      for (let i = 0; i < 20 && net.calls() < 10; i++) await w.tick(60_000);
      const e = await outcome;
      expect(e.kind).toBe("network");
      expect(net.calls()).toBe(10);
    });

    // A line of the trace never carries an error's message (see debug.ts), and the message of an
    // error with no status can be anything, here one that quotes a secret nobody registered.
    it("does not put the message of a transient error in the debug trace", async () => {
      const PLANTED = "planted-secret-in-an-error-message-9f3a";
      let calls = 0;
      const leaky: typeof fetch = (input, init) => {
        if (!urlOf(input).endsWith("/oauth/token")) return fetch(input, init);
        calls += 1;
        return Promise.reject(new TypeError(`Cannot parse ${PLANTED} as a response`));
      };
      const lines: string[] = [];
      const debug = createDebug({ GXY_DEBUG: "1" }, { write: (l) => void lines.push(l) });
      const server = await discover(url(), { fetch: leaky, debug });
      const w = startWaiting(await server.startDeviceLogin(), idle);
      const outcome = authErrorOf(w.done);
      for (let i = 0; i < 20 && calls < 10; i++) await w.tick(60_000);
      await outcome;
      const trace = lines.join("");
      expect(trace).toMatch(/oauth: transient failure 1 of 10; server asked for at least \d+ ms/);
      expect(trace).toContain("oauth: poll: ");
      expect(trace).not.toContain(PLANTED);
    });

    // The same limit for a server that never answers: a network failure that was not answered.
    it("is the network, not answered, after 10 polls that timed out", async () => {
      let calls = 0;
      const silent: typeof fetch = (input, init) => {
        if (!urlOf(input).endsWith("/oauth/token")) return fetch(input, init);
        calls += 1;
        return Promise.reject(new DOMException("The operation timed out.", "TimeoutError"));
      };
      const server = await discover(url(), { fetch: silent, requestTimeoutMs: 1500 });
      const w = startWaiting(await server.startDeviceLogin(), idle);
      const outcome = authErrorOf(w.done);
      for (let i = 0; i < 20 && calls < 10; i++) await w.tick(60_000);
      const e = await outcome;
      expect(e.kind).toBe("network");
      expect(e.message).toContain("did not answer within 1.5 s");
      expect(wasAnswered(e)).toBe(false);
      expect(answeredStatus(e)).toBeUndefined();
      expect(calls).toBe(10);
      expectNoSecrets(e, galaxy.deviceCodes());
    });

    // A 5xx on every poll is the server being unavailable, as it is at discovery.
    it.each([
      ["an HTML page", undefined],
      ["an OAuth error", JSON.stringify({ error: "temporarily_unavailable" })],
    ] as const)("is the network, naming the 503, after 10 polls that got %s", async (_w, body) => {
      const { server, net } = await connect();
      const w = startWaiting(await server.startDeviceLogin(), net);
      galaxy.failTokenPolls(100, { status: 503, body });
      const outcome = authErrorOf(w.done);
      // The backoff is 10 ms doubled per failure, at most 5.12 s: steps of 6 s fire one poll each.
      for (let i = 0; i < 30 && tokenRequests() < 10; i++) await w.tick(6000);
      const e = await outcome;
      expect(e.kind).toBe("network");
      expect(e.message).toContain("503");
      expect(e.message).toContain("10 polls");
      expect(e.message).toContain("It may be restarting");
      expect(wasAnswered(e)).toBe(true);
      expect(answeredStatus(e)).toBe(503);
      expect(tokenRequests()).toBe(10);
      expectNoSecrets(e, galaxy.deviceCodes());
    });

    // A 429 is the server asking for less, not a restart, so it is worded as whoami words it.
    it("calls 10 polls that got 429 rate limiting, not a restart", async () => {
      const { server, net } = await connect();
      const w = startWaiting(await server.startDeviceLogin(), net);
      galaxy.failTokenPolls(100, { status: 429 });
      const outcome = authErrorOf(w.done);
      for (let i = 0; i < 30 && tokenRequests() < 10; i++) await w.tick(6000);
      const e = await outcome;
      expect(e.kind).toBe("network");
      expect(e.message).toContain(
        "is rate-limiting requests (HTTP 429). Wait a minute and try again.",
      );
      expect(e.message).not.toMatch(/restarting|polls in a row/);
      expect(wasAnswered(e)).toBe(true);
      expect(answeredStatus(e)).toBe(429);
      expect(tokenRequests()).toBe(10);
      expectNoSecrets(e, galaxy.deviceCodes());
    });

    it("counts only consecutive failures: an answer from the server starts again", async () => {
      // 9 failures, one authorization_pending, 9 more, then approval: 18 failures in all.
      const net = flaky((n) => n === 10 || n >= 20);
      const server = await discover(url(), { fetch: net.fetch });
      const w = startWaiting(await server.startDeviceLogin(), idle);
      const code = galaxy.pendingCodes()[0]!;
      for (let i = 0; i < 40 && net.calls() < 19; i++) await w.tick(60_000);
      galaxy.approve(code);
      await w.tick(60_000);
      await expect(w.done).resolves.toMatchObject({ scopes: [] });
    });
  });

  it("waits out a 429's Retry-After before polling again", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    galaxy.failTokenPolls(1, { status: 429, headers: { "retry-after": "20" } });
    const w = startWaiting(await server.startDeviceLogin(), net);
    w.done.catch(() => undefined);

    await w.tick(1000 + JUST_AFTER); // first poll: 429
    expect(tokenRequests()).toBe(1);
    await w.tick(19_000); // 20 s have not passed since the 429
    expect(tokenRequests()).toBe(1);
    await w.tick(2000 + JUST_AFTER);
    expect(tokenRequests()).toBe(2);

    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(1000 + JUST_AFTER);
    await expect(w.done).resolves.toBeDefined();
  });
});

// A cancel must stop the polling at once and leave nothing on the server. The poll loop is the
// client's own because openid-client's waits ignore the signal for up to 5 s and its timers keep
// the process alive after a Ctrl-C (oauth.ts).
describe("cancelling", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it("aborts at once when the signal is already aborted, without polling", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    const controller = new AbortController();
    controller.abort();
    await expect(pending.waitForApproval(controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
    expect(tokenRequests()).toBe(0);
  });

  it("aborts polling with the signal's reason and polls no more", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    const controller = new AbortController();
    const w = startWaiting(await server.startDeviceLogin(), net, controller.signal);
    w.done.catch(() => undefined);

    await w.tick(1000 + JUST_AFTER);
    expect(tokenRequests()).toBe(1);
    controller.abort(new Error("user pressed ctrl-c"));
    await expect(w.done).rejects.toThrow("user pressed ctrl-c");
    await vi.advanceTimersByTimeAsync(10_000);
    expect(tokenRequests()).toBe(1);
  });

  it("rejects with the reason when the signal aborts during discovery", async () => {
    const controller = new AbortController();
    const slowFetch: typeof fetch = (_input, init) =>
      new Promise((_resolve, reject) => {
        const signal = init?.signal;
        if (!signal) return;
        signal.addEventListener(
          "abort",
          () => {
            reject(abortReason(signal));
          },
          { once: true },
        );
      });
    const p = discover(url(), { fetch: slowFetch, signal: controller.signal });
    controller.abort(new Error("ctrl-c"));
    await expect(p).rejects.toThrow("ctrl-c");
  });

  it("creates no device code when the signal was aborted before startDeviceLogin", async () => {
    const controller = new AbortController();
    const server = await discover(url());
    controller.abort(new Error("ctrl-c"));
    await expect(server.startDeviceLogin(undefined, controller.signal)).rejects.toThrow("ctrl-c");
    expect(galaxy.requestsTo("/oauth/device_authorization")).toHaveLength(0);
  });

  // `openid-client` builds its own timeout for each request, so the signal has to be handed to the
  // `fetch` it calls. A signal given only to `waitForApproval` (discovery got none) must end a
  // request the server never answers, not wait for the library's 30 s.
  it("ends a poll the server never answers when only waitForApproval was given a signal", async () => {
    const server = await discover(url());
    galaxy.failTokenPolls(1, { hang: true });
    const pending = await server.startDeviceLogin();
    const controller = new AbortController();
    const done = pending.waitForApproval(controller.signal);
    done.catch(() => undefined);
    await vi.waitFor(() => {
      expect(tokenRequests()).toBe(1);
    });
    controller.abort(new Error("ctrl-c"));
    await expect(done).rejects.toThrow("ctrl-c");
  }, 5000);

  it("ends the device authorization request when only startDeviceLogin was given a signal", async () => {
    let seen: AbortSignal | undefined;
    const hanging: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/device_authorization")) return fetch(input, init);
      seen = init?.signal ?? undefined;
      return new Promise((_resolve, reject) => {
        seen?.addEventListener(
          "abort",
          () => {
            reject(abortReason(seen!));
          },
          { once: true },
        );
      });
    };
    const server = await discover(url(), { fetch: hanging });
    const controller = new AbortController();
    const p = server.startDeviceLogin(undefined, controller.signal);
    p.catch(() => undefined);
    await vi.waitFor(() => {
      expect(seen).toBeDefined();
    });
    controller.abort(new Error("ctrl-c"));
    await expect(p).rejects.toThrow("ctrl-c");
  }, 5000);

  // The signal that cancelled a login must not reach a revocation, or a token minted just before
  // the Ctrl-C could not be taken back (login.ts). The signal given to discovery is the login's.
  it("does not let the discovery signal reach a later revocation", async () => {
    const controller = new AbortController();
    const server = await discover(url(), { signal: controller.signal });
    const token = galaxy.issueToken();
    controller.abort();
    await server.revoke(token);
    expect(galaxy.isTokenValid(token)).toBe(false);
  });

  it("ends a revocation the server never answers when revoke's own signal aborts", async () => {
    let asked = false;
    const hanging: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/revoke")) return fetch(input, init);
      asked = true;
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener(
          "abort",
          () => {
            reject(abortReason(init.signal!));
          },
          { once: true },
        );
      });
    };
    const server = await discover(url(), { fetch: hanging });
    const controller = new AbortController();
    const p = server.revoke("fake-access-token-1", controller.signal);
    p.catch(() => undefined);
    await vi.waitFor(() => {
      expect(asked).toBe(true);
    });
    controller.abort(new Error("gave up"));
    await expect(p).rejects.toThrow();
  });

  // A token the client refused is revoked on its own 5 s limit, so a server that never answers the
  // revocation cannot hold up the error that says the token exists.
  it("gives up on revoking a refused token after 5 s and says to revoke it by hand", async () => {
    const net = tracked();
    const hangingRevoke: typeof fetch = (input, init) => {
      if (!urlOf(input).endsWith("/oauth/revoke")) return net.fetch(input, init);
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener(
          "abort",
          () => {
            reject(abortReason(init.signal!));
          },
          { once: true },
        );
      });
    };
    const server = await discover(url(), { fetch: hangingRevoke });
    const w = startWaiting(await server.startDeviceLogin(), net);
    const outcome = authErrorOf(w.done);
    galaxy.approve(galaxy.pendingCodes()[0]!, {
      accessToken: "fake-canary-token-9",
      tokenResponse: { token_type: "mac" },
    });
    await w.tick(1000);
    await until(() => galaxy.requestsTo("/oauth/token").length > 0, "the poll");
    await w.tick(4000);
    const settled = vi.fn();
    outcome.then(settled, settled);
    await turn();
    expect(settled).not.toHaveBeenCalled();
    await w.tick(1500);
    const e = await outcome;
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("Revoking it failed");
    expect(e.message).toContain("user preferences");
    expectNoSecrets(e, ["fake-canary-token-9", ...galaxy.deviceCodes()]);
  });
});

// What the wait reports for the person to read (the command words it, and prints it): each failed
// poll with the time to the next, the first answer after failures, and a `slow_down`.
describe("what the wait reports", () => {
  beforeEach(async () => {
    galaxy = await start({ interval: 0.01 });
  });

  it("reports each 5xx, with the failures so far and the wait before the next poll, then the recovery", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(3, { status: 503 });
    galaxy.approve(pending.userCode);
    const { events, onEvent } = eventsOf();
    await pending.waitForApproval(undefined, onEvent);
    const retries = events.filter((e) => e.kind === "retry");
    expect(retries).toHaveLength(3);
    expect(retries.map((e) => [e.why, e.attempt, e.max])).toEqual([
      [{ type: "status", status: 503 }, 1, 10],
      [{ type: "status", status: 503 }, 2, 10],
      [{ type: "status", status: 503 }, 3, 10],
    ]);
    // The backoff doubles from the interval (10 ms), so each line can say how long is left.
    expect(retries.map((e) => e.delayMs)).toEqual([20, 40, 80]);
    // The recovery comes once, after the last retry and not before it.
    expect(events.filter((e) => e.kind === "recovered")).toHaveLength(1);
    expect(events.at(-1)).toEqual({ kind: "recovered" });
  });

  it("reports a 429 as the status it was", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { status: 429 });
    galaxy.approve(pending.userCode);
    const { events, onEvent } = eventsOf();
    await pending.waitForApproval(undefined, onEvent);
    expect(events[0]).toMatchObject({ kind: "retry", why: { type: "status", status: 429 } });
  });

  it("reports a poll that timed out with the limit the request had", async () => {
    const server = await discover(url(), { requestTimeoutMs: 1000 });
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { hang: true });
    galaxy.approve(pending.userCode);
    const { events, onEvent } = eventsOf();
    await pending.waitForApproval(undefined, onEvent);
    expect(events[0]).toMatchObject({ kind: "retry", why: { type: "timeout", limitMs: 1000 } });
    expect(events.at(-1)).toEqual({ kind: "recovered" });
  });

  it("reports a connection that could not be made, with the reason and no secret", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { reset: true });
    galaxy.approve(pending.userCode);
    const { events, onEvent } = eventsOf();
    await pending.waitForApproval(undefined, onEvent);
    const first = events[0];
    expect(first).toMatchObject({ kind: "retry", why: { type: "network" } });
    const detail = first?.kind === "retry" && first.why.type === "network" ? first.why.detail : "";
    expect(detail).not.toBe("");
    expectNoSecrets(events, [...galaxy.deviceCodes(), ...galaxy.issuedTokens()]);
  });

  it("reports nothing for a poll that gets the ordinary pending answer", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    const { events, onEvent } = eventsOf();
    const done = pending.waitForApproval(undefined, onEvent);
    await vi.waitFor(() => {
      expect(tokenRequests()).toBeGreaterThanOrEqual(3);
    });
    galaxy.approve(pending.userCode);
    await done;
    expect(events).toEqual([]);
  });

  it("reports a recovery that is a pending answer, not only a token", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { status: 502 });
    const { events, onEvent } = eventsOf();
    const done = pending.waitForApproval(undefined, onEvent);
    await vi.waitFor(() => {
      expect(events.some((e) => e.kind === "recovered")).toBe(true);
    });
    galaxy.approve(pending.userCode);
    await done;
    expect(events.map((e) => e.kind)).toEqual(["retry", "recovered"]);
  });

  it("does not report a failure again as recovered when the next poll fails too", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(2, { status: 500 });
    galaxy.approve(pending.userCode);
    const { events, onEvent } = eventsOf();
    await pending.waitForApproval(undefined, onEvent);
    expect(events.map((e) => e.kind)).toEqual(["retry", "retry", "recovered"]);
  });

  it("reports the new interval after slow_down, once for each", async () => {
    galaxy = await start({ interval: 1 });
    const { server, net } = await connect();
    galaxy.slowDown(2);
    const { events, onEvent } = eventsOf();
    const w = startWaiting(await server.startDeviceLogin(), net, undefined, onEvent);
    w.done.catch(() => undefined);
    await w.tick(1000 + JUST_AFTER);
    expect(events).toEqual([{ kind: "slow_down", intervalMs: 6000 }]);
    await w.tick(6000 + JUST_AFTER);
    expect(events).toEqual([
      { kind: "slow_down", intervalMs: 6000 },
      { kind: "slow_down", intervalMs: 11_000 },
    ]);
    galaxy.approve(galaxy.pendingCodes()[0]!);
    await vi.advanceTimersByTimeAsync(11_000 + JUST_AFTER);
    await expect(w.done).resolves.toBeDefined();
  });

  it("reports nine retries and no tenth when the server never recovers, then fails as before", async () => {
    galaxy = await start({ interval: 1, deviceExpiresIn: 3600 });
    const { server, net } = await connect();
    galaxy.failTokenPolls(1000, { status: 503 });
    const { events, onEvent } = eventsOf();
    const w = startWaiting(await server.startDeviceLogin(), net, undefined, onEvent);
    w.done.catch(() => undefined);
    let finished = false;
    const outcome = authErrorOf(w.done).finally(() => {
      finished = true;
    });
    // `finished` is set by the `.finally` above, which the linter cannot see.
    // eslint-disable-next-line @typescript-eslint/no-unnecessary-condition
    for (let i = 0; i < 20 && !finished; i++) await w.tick(60_000);
    const e = await outcome;
    expect(e.kind).toBe("network");
    expect(e.message).toBe(
      `${galaxy.baseUrl} answered 503 to 10 polls in a row. It may be restarting; try again in a moment.`,
    );
    expect(events.map((x) => (x.kind === "retry" ? x.attempt : x.kind))).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8, 9,
    ]);
    expect(events.every((x) => x.kind === "retry" && x.max === 10)).toBe(true);
  });

  it("keeps waiting when the listener throws", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.failTokenPolls(1, { status: 503 });
    galaxy.approve(pending.userCode);
    await expect(
      pending.waitForApproval(undefined, () => {
        throw new Error("stderr is closed");
      }),
    ).resolves.toBeDefined();
  });
});

// A request that has not answered after a few seconds is reported once, with the limit it has. The
// limit is `requestTimeoutMs`, so a test that lowers it shows the notice names the real one.
describe("a request that is slow to answer", () => {
  /** A fetch that holds each answer back for `ms`, on the real clock. */
  const delayed =
    (ms: number): typeof fetch =>
    async (input, init) => {
      await new Promise((resolve) => setTimeout(resolve, ms));
      return fetch(input, init);
    };

  beforeEach(async () => {
    galaxy = await start({ interval: 0.01 });
  });

  it("is reported for discovery and for the device code request, each once, with the limit", async () => {
    const limits: number[] = [];
    const server = await discover(url(), {
      fetch: delayed(150),
      slowRequestAfterMs: 40,
      requestTimeoutMs: 20_000,
      onSlowRequest: (l) => limits.push(l),
    });
    expect(limits).toEqual([20_000]);
    await server.startDeviceLogin();
    expect(limits).toEqual([20_000, 20_000]);
  });

  it("is not reported for requests that answer in time", async () => {
    const limits: number[] = [];
    const server = await discover(url(), {
      slowRequestAfterMs: 5000,
      onSlowRequest: (l) => limits.push(l),
    });
    await server.startDeviceLogin();
    expect(limits).toEqual([]);
  });

  it("is reported for one slow poll, and only that one", async () => {
    let polls = 0;
    const slowFirstPoll: typeof fetch = async (input, init) => {
      if (urlOf(input).endsWith("/oauth/token") && polls++ === 0) {
        await new Promise((resolve) => setTimeout(resolve, 150));
      }
      return fetch(input, init);
    };
    const limits: number[] = [];
    const server = await discover(url(), {
      fetch: slowFirstPoll,
      slowRequestAfterMs: 40,
      onSlowRequest: (l) => limits.push(l),
    });
    const pending = await server.startDeviceLogin();
    expect(limits).toEqual([]);
    galaxy.approve(pending.userCode);
    await pending.waitForApproval();
    expect(polls).toBeGreaterThanOrEqual(1);
    expect(limits).toEqual([30_000]);
  });

  it("is not reported for a revocation, which has a shorter limit of its own", async () => {
    const limits: number[] = [];
    const server = await discover(url(), {
      fetch: delayed(150),
      slowRequestAfterMs: 40,
      onSlowRequest: (l) => limits.push(l),
    });
    limits.length = 0;
    await server.revoke("some-token");
    expect(limits).toEqual([]);
  });
});
