/**
 * `whoami`, the live check of a token, against the fake Galaxy over a real socket: what it counts as
 * a user, how it tells a bad token from a bad address or a Galaxy that is down, and that nothing
 * reaches the key before the address is shown to be a Galaxy.
 */
import { createServer, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { inspect } from "node:util";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createWhoami, probeGalaxy } from "../../src/auth/whoami";
import { discover } from "../../src/auth/oauth";
import { answeredStatus, wasAnswered } from "../../src/auth/network";
import { startFakeGalaxy, useFakeGalaxies, type FakeGalaxy } from "../support/fake-galaxy";
import type { BaseUrl } from "../../src/auth/types";
import { version } from "../../package.json";
import { authErrorOf } from "./harness";

const start = useFakeGalaxies();
let galaxy: FakeGalaxy;
beforeEach(async () => {
  galaxy = await start();
});
const base = () => galaxy.baseUrl as BaseUrl;

const certificateError = () =>
  new TypeError("fetch failed", {
    cause: Object.assign(new Error("self-signed certificate"), {
      code: "DEPTH_ZERO_SELF_SIGNED_CERT",
    }),
  });
/** A `fetch` that fails every request the way a certificate failure does. */
const tlsFailure = (async () => {
  throw certificateError();
}) as unknown as typeof fetch;
/** The same, except that it answers the version probe, so the failure comes at the user lookup. */
const tlsFailureAfterProbe = (async (input: Request | string | URL) => {
  if (String(input instanceof Request ? input.url : input).endsWith("/api/version"))
    return Response.json({ version_major: "26.1" });
  throw certificateError();
}) as typeof fetch;

describe("whoami", () => {
  it("returns the user and whether they are an admin", async () => {
    expect(await createWhoami()(base(), galaxy.issueToken({ admin: true }))).toEqual({
      username: "fake-user",
      email: "fake-user@example.org",
      isAdmin: true,
    });
    expect((await createWhoami()(base(), galaxy.issueToken())).isAdmin).toBe(false);
  });

  it("refuses the anonymous record Galaxy answers with 200 for a key it does not know", async () => {
    // Observed on Galaxy 26.1: 200 and no `username`. A status code alone says nothing here, so
    // success means a record with a real user in it (whoami.ts).
    expect((await authErrorOf(createWhoami()(base(), "not-a-real-token"))).kind).toBe(
      "not_logged_in",
    );
  });

  // A refusal says the token is bad and a 5xx says Galaxy is down. The next two are neither, and are
  // named for what they are: otherwise a person re-creates a good key for nothing.
  it.each([
    ["a 401", 401, "not_logged_in"],
    ["a 503", 503, "network"],
  ] as const)("treats %s as %s", async (_what, status, kind) => {
    galaxy.setUsersCurrentStatus(status);
    expect((await authErrorOf(createWhoami()(base(), "fake-token-xyz"))).kind).toBe(kind);
  });

  // Galaxy answers a bad key with 401, and puts `err_msg` and `err_code` in its own 403s.
  it.each([
    ["err_msg and err_code", { err_msg: "Provided API key is not valid.", err_code: 403002 }],
    ["err_msg", { err_msg: "No." }],
    ["err_code", { err_code: 403002 }],
  ])("treats a 403 with Galaxy's %s as a bad token", async (_what, body) => {
    galaxy.setUsersCurrentStatus(403, body);
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.kind).toBe("not_logged_in");
  });

  // GALAXY_API_KEY set from a file, say. Operations accept such a key, so this must too.
  it.each(["\n", "\r\n", " \t"])("accepts a good key followed by %j", async (end) => {
    const who = await createWhoami()(base(), `${galaxy.issueToken()}${end}`);
    expect(who.username).toBe("fake-user");
  });

  // The error for putting such a key in a header quotes it in full. It comes from GALAXY_API_KEY or a
  // `hosts.yml` edited by hand, as `login` refuses it.
  it.each([
    ["a line break", "first-SECRET\nsecond-SECRET"],
    ["curly quotes", "\u201cSECRET\u201d"],
  ])("calls a key with %s a bad token, without showing or sending it", async (_what, token) => {
    const e = await authErrorOf(createWhoami()(base(), token));
    expect(e.kind).toBe("not_logged_in");
    expect(inspect(e, { depth: 9 })).not.toContain("SECRET");
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  // What a firewall sends when it limits requests. The token is as good as it was, but a proxy that
  // puts its own page over Galaxy's refusal looks just the same, so the message allows for both.
  it.each([
    ["an HTML page", "<html><h1>403 Forbidden</h1></html>", "text/html"],
    ["an empty body", "", "text/plain"],
    ["somebody else's JSON", '{"message":"Forbidden"}', "application/json"],
    ["JSON null", "null", "application/json"],
  ])("does not blame the token for a 403 with %s", async (_what, body, type) => {
    galaxy.setRoute("GET", "/api/users/current", {
      status: 403,
      body,
      headers: { "content-type": type },
    });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect([e.kind, wasAnswered(e), answeredStatus(e)]).toEqual(["network", true, 403]);
    expect(e.message).toBe(
      `${base()} answered HTTP 403, but not with one of Galaxy's own errors, so a firewall or proxy in front of it probably blocked the request. The token may still be fine, so keep it. Wait a few minutes and try again. If it keeps happening, ask the people who run that Galaxy: a proxy can also hide Galaxy's own refusal of a token.`,
    );
  });

  it("says the same of a 403 to the version probe, and sends no token", async () => {
    galaxy.setVersionOverride({ status: 403, body: "<h1>403</h1>", contentType: "text/html" });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect([e.kind, answeredStatus(e)]).toEqual(["network", 403]);
    expect(e.message).toContain("probably blocked the request");
    expect(e.message).toContain("check the address");
    expect(e.message).toContain("No token was sent.");
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  it("calls a 404 a non-Galaxy address, not a bad token", async () => {
    galaxy.setUsersCurrentStatus(404);
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("does not look like a Galaxy API");
    expect(e.message).not.toMatch(/invalid|expired/);
  });

  it("calls a 429 rate limiting, to retry later, not a bad token", async () => {
    galaxy.setUsersCurrentStatus(429);
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.kind).toBe("network");
    expect(e.message).toMatch(/rate-limiting/);
  });

  it("stops when the signal is already aborted, sending no token", async () => {
    const controller = new AbortController();
    controller.abort(new Error("ctrl-c"));
    await expect(createWhoami()(base(), galaxy.issueToken(), controller.signal)).rejects.toThrow(
      "ctrl-c",
    );
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  // The key travels in a header, so a client that followed a redirect would hand it to whatever origin
  // the redirect named.
  it("never gives the key to the origin a Galaxy redirects to", async () => {
    const elsewhere = await start();
    galaxy.setRedirect("/api/users/current", `${elsewhere.baseUrl}/api/users/current`);
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    // A wrong address, not a refused key: the person is not sent to re-create a good one.
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("redirects (HTTP 302)");
    expect(e.message).not.toMatch(/did not accept|invalid|expired/);
    expect(elsewhere.requests).toEqual([]);
  });

  // The proxy hint is for a request that got no answer. A 5xx or a 429 is an answer, so `fail` is
  // told not to offer it (`wasAnswered`); a failure to connect is not marked.
  it("marks a 5xx and a 429 as answered by the server, and a connection failure not", async () => {
    for (const status of [503, 429]) {
      galaxy.setUsersCurrentStatus(status);
      const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
      expect([e.kind, wasAnswered(e)], `HTTP ${status}`).toEqual(["network", true]);
      expect(answeredStatus(e), `HTTP ${status}`).toBe(status);
    }
    const down = await authErrorOf(createWhoami(tlsFailure)(base(), "fake-token-xyz"));
    expect([down.kind, wasAnswered(down)]).toEqual(["network", false]);
  });
});

/** Answers the version probe, and answers the user lookup never, until its request is aborted. */
function stallingAfterProbe() {
  const lookups: AbortSignal[] = [];
  const fetchImpl = ((input: Request | string | URL, init?: RequestInit) => {
    const req = input instanceof Request ? input : new Request(input, init);
    if (req.url.endsWith("/api/version"))
      return Promise.resolve(Response.json({ version_major: "26.1" }));
    lookups.push(req.signal);
    return new Promise<Response>((_, reject) => {
      req.signal.addEventListener("abort", () => {
        reject(req.signal.reason as Error);
      });
    });
  }) as typeof fetch;
  return { fetchImpl, lookups };
}

// A Galaxy or a proxy that accepts the connection and then says nothing must not hang a script
// that nothing will Ctrl-C.
describe("a request that is never answered", () => {
  it("gives up on the user lookup at the timeout, as a network error", async () => {
    const { fetchImpl, lookups } = stallingAfterProbe();
    const e = await authErrorOf(createWhoami(fetchImpl, 50)(base(), "fake-token-xyz"));
    expect(e.kind).toBe("network");
    expect(e.message).toBe(
      `${base()} did not answer within 0.05 s. Check the connection and try again.`,
    );
    expect(lookups).toHaveLength(1);
  });

  it("gives up on the version probe at the timeout too", async () => {
    const hang = ((_input: Request | string | URL, init?: RequestInit) =>
      new Promise<Response>((_, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(init.signal!.reason as Error);
        });
      })) as typeof fetch;
    const e = await authErrorOf(createWhoami(hang, 50)(base(), "fake-token-xyz"));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("did not answer within 0.05 s");
  });
});

// The headers of a 200 arrive and then the connection drops or stalls, as on bad wifi. Nobody refused
// the token and the address is right, so it is a failed request like any other, not "log in again".
describe("an answer that stops part-way through its body", () => {
  /** Serve `/api/version` and the user lookup; the one named `broken` sends half a body, then `end`. */
  async function serve(broken: "probe" | "lookup", end: (res: ServerResponse) => void) {
    const server = createServer((req, res) => {
      const probe = req.url?.endsWith("/api/version") === true;
      const body = probe ? '{"version_major":"26.1"}' : '{"id":"1","username":"fake-user"}';
      res.writeHead(200, { "content-type": "application/json", "content-length": body.length });
      if (probe !== (broken === "probe")) {
        res.end(body);
        return;
      }
      res.write(body.slice(0, 8));
      end(res);
    });
    await new Promise<void>((ok) => server.listen(0, "127.0.0.1", ok));
    servers.push(server);
    return `http://127.0.0.1:${(server.address() as AddressInfo).port}` as BaseUrl;
  }
  const servers: Server[] = [];
  afterEach(() => {
    for (const s of servers.splice(0)) {
      s.closeAllConnections();
      s.close();
    }
  });
  const drops = (res: ServerResponse) => setTimeout(() => res.destroy(), 20);
  const stalls = () => {};

  it.each([
    ["the user lookup is cut off", "lookup", drops, "Could not reach"],
    ["the user lookup stalls", "lookup", stalls, "did not answer within 0.3 s"],
    ["the version probe is cut off", "probe", drops, "Could not reach"],
    ["the version probe stalls", "probe", stalls, "did not answer within 0.3 s"],
  ] as const)("is a network error when %s", async (_what, broken, end, says) => {
    const url = await serve(broken, end);
    const e = await authErrorOf(createWhoami(fetch, 300)(url, "fake-token-xyz"));
    expect([e.kind, wasAnswered(e)]).toEqual(["network", false]);
    expect(e.message).toContain(url);
    expect(e.message).toContain(says);
    expect(e.message).not.toMatch(/did not accept|does not look like/);
  });

  // Who sent a 403 is told from its body, so without one it can't be blamed on a firewall either.
  it("is a network error, not a blocked request, when a 403 to the probe is cut off", async () => {
    galaxy.setRoute("GET", "/api/version", {
      status: 403,
      body: '{"err_msg":"No.","err_code":403002}',
      truncate: true,
    });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect([e.kind, wasAnswered(e)]).toEqual(["network", false]);
    expect(e.message).toMatch(/^Could not reach/);
  });

  it("is still not a user record when the whole body arrives and is not JSON", async () => {
    galaxy.setRoute("GET", "/api/users/current", { status: 200, body: "<html>Log in</html>" });
    expect((await authErrorOf(createWhoami()(base(), "fake-token-xyz"))).kind).toBe(
      "not_logged_in",
    );
  });
});

// The probe is shared by every call for one Galaxy. A call that is cancelled stops waiting, and
// when none is left the probe's request is aborted: it would otherwise hold the process open
// after Ctrl-C until its own timeout.
describe("cancelling while the version probe is in flight", () => {
  /** A `fetch` whose version probe hangs until aborted, recording the signal it was given. */
  function hangingProbe() {
    const probes: AbortSignal[] = [];
    const fetchImpl = ((input: Request | string | URL, init?: RequestInit) => {
      const req = input instanceof Request ? input : new Request(input, init);
      if (!req.url.endsWith("/api/version"))
        return Promise.resolve(new Response("{}", { status: 500 }));
      probes.push(init?.signal ?? req.signal);
      return new Promise<Response>((_, reject) => {
        (init?.signal ?? req.signal).addEventListener("abort", () => {
          reject((init?.signal ?? req.signal).reason as Error);
        });
      });
    }) as typeof fetch;
    return { fetchImpl, probes };
  }
  const tick = () => new Promise((r) => setTimeout(r, 10));

  it("aborts the probe's request when the only caller is cancelled", async () => {
    const { fetchImpl, probes } = hangingProbe();
    const ac = new AbortController();
    const p = createWhoami(fetchImpl)(base(), "fake-token-xyz", ac.signal).catch((x: unknown) => x);
    await tick();
    expect(probes).toHaveLength(1);
    expect(probes[0]!.aborted).toBe(false);
    ac.abort(new Error("ctrl-c"));
    expect(((await p) as Error).message).toBe("ctrl-c");
    expect(probes[0]!.aborted).toBe(true);
  });

  it("keeps the probe going while another caller still waits on it, and aborts it when none does", async () => {
    const { fetchImpl, probes } = hangingProbe();
    const who = createWhoami(fetchImpl);
    const first = new AbortController();
    const second = new AbortController();
    const a = who(base(), "fake-token-xyz", first.signal).catch((x: unknown) => x);
    const b = who(base(), "fake-token-xyz", second.signal).catch((x: unknown) => x);
    await tick();
    first.abort(new Error("first"));
    expect(((await a) as Error).message).toBe("first");
    expect(probes).toHaveLength(1);
    expect(probes[0]!.aborted, "the second caller is still waiting").toBe(false);
    second.abort(new Error("second"));
    expect(((await b) as Error).message).toBe("second");
    expect(probes[0]!.aborted).toBe(true);
  });

  it("sends a new probe for a call made after the last one was cancelled", async () => {
    const { fetchImpl, probes } = hangingProbe();
    const who = createWhoami(fetchImpl);
    const first = new AbortController();
    const a = who(base(), "fake-token-xyz", first.signal).catch((x: unknown) => x);
    await tick();
    first.abort(new Error("first"));
    await a;
    const second = new AbortController();
    const b = who(base(), "fake-token-xyz", second.signal).catch((x: unknown) => x);
    await tick();
    expect(probes).toHaveLength(2);
    expect(probes[1]!.aborted).toBe(false);
    second.abort(new Error("second"));
    await b;
  });
});

// Before any key is sent, an anonymous `GET /api/version` shows the address is a Galaxy's API. A wrong
// address often redirects (http to https, a missing path prefix), and a Galaxy behind a `remote_user`
// proxy answers an HTML login page: sending the key along would hand it to whatever answers. Each
// refusal here also shows that no `/api/users/current` request, which carries the key, was made.
describe("version probe before the token is sent", () => {
  it("runs once per Galaxy, anonymously", async () => {
    const token = galaxy.issueToken();
    const who = createWhoami();
    await who(base(), token);
    await who(base(), token);
    const probes = galaxy.requestsTo("/api/version");
    expect(probes).toHaveLength(1);
    expect(probes[0]!.headers["x-api-key"]).toBeUndefined();
  });

  it("stops at a redirect, offering the address it points to, and sends no token", async () => {
    galaxy.setVersionMode("redirect");
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("https://elsewhere.example");
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  it("stops at an answer that is not a Galaxy version, and sends no token", async () => {
    galaxy.setVersionMode("html");
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("does not look like a Galaxy API");
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });
});

// A Galaxy that is switched off or restarting answers 5xx from the proxy in front of it. The address
// is right, so nobody is sent to check it, and what the server says is shown. At that point nothing
// has shown that it is a Galaxy, so what it says is untrusted.
describe("a Galaxy that is down", () => {
  const OFF = "This Galaxy is switched off until 07:00.";
  const down = (status: number, body: string, contentType?: string) => {
    galaxy.setVersionOverride({ status, body, contentType });
    return authErrorOf(createWhoami()(base(), "fake-token-xyz"));
  };
  const saying = (err_msg: unknown) => down(503, JSON.stringify({ err_msg }));
  const bare = (status = 503) =>
    `${base()} answered HTTP ${status}. It may be down or restarting; try again later. No token was sent.`;

  it("is a network error the server answered, with its message, and is sent no token", async () => {
    const e = await saying(OFF);
    expect(e.message).toBe(`${bare()} The server said: ${OFF}`);
    expect([e.kind, wasAnswered(e), answeredStatus(e)]).toEqual(["network", true, 503]);
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  it.each([
    ["an HTML page", "<html>Service Unavailable</html>", "text/html"],
    ["plain text", "no healthy upstream", "text/plain"],
    ["an empty body", "", undefined],
    ["JSON null", "null", undefined],
    ["a JSON string", '"err_msg"', undefined],
    ["no err_msg", '{"error":"down"}', undefined],
    ["an empty err_msg", '{"err_msg":""}', undefined],
    ["a blank err_msg", '{"err_msg":" \\n\\t "}', undefined],
    ["an err_msg of control characters", '{"err_msg":"\\u001b\\u0007\\u200b"}', undefined],
    ["a null err_msg", '{"err_msg":null}', undefined],
    ["an err_msg that is an object", '{"err_msg":{"a":1}}', undefined],
    ["an err_msg that is a number", '{"err_msg":503}', undefined],
  ])("quotes nothing from %s", async (_what, body, contentType) => {
    const e = await down(502, body, contentType);
    expect(e.message).toBe(bare(502));
    expect([e.kind, answeredStatus(e)]).toEqual(["network", 502]);
  });

  it("puts the message on one line, without terminal escape codes", async () => {
    const e = await saying("Down.\r\n\u001b[2J\u001b]0;title\u0007Back\n\n  at\u202e 7.\n");
    expect(e.message).toBe(`${bare()} The server said: Down. [2J]0;titleBack at 7.`);
  });

  it("caps a long message", async () => {
    const said = async (length: number) => (await saying("x".repeat(length))).message;
    expect(await said(500)).toBe(`${bare()} The server said: ${"x".repeat(500)}`);
    expect(await said(501)).toBe(`${bare()} The server said: ${"x".repeat(500)}...`);
    expect(await said(100_000)).toBe(await said(501));
    // The cut falls inside the emoji, and half a character is not left behind.
    expect((await saying(`${"x".repeat(499)}😀`)).message).toBe(
      `${bare()} The server said: ${"x".repeat(499)}...`,
    );
  });

  it("counts a plain 500 as down", async () => {
    expect((await down(500, "")).message).toBe(bare(500));
  });

  it.each([404, 200])("is still a wrong address on a %i, whatever it says", async (status) => {
    const e = await down(status, JSON.stringify({ err_msg: OFF }));
    expect([e.kind, wasAnswered(e)]).toEqual(["protocol", false]);
    expect(e.message).toContain("does not look like a Galaxy API");
    expect(e.message).not.toContain(OFF);
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
  });

  it("shows the message of a 5xx to the user lookup too", async () => {
    galaxy.setUsersCurrentStatus(503, { err_msg: OFF });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.message).toBe(`${base()} answered HTTP 503. The server said: ${OFF}`);
    expect([e.kind, answeredStatus(e)]).toEqual(["network", 503]);
  });

  // The lookup carries the token, so its reply could quote it.
  it.each([
    ["as it is", "fake-token-xyz"],
    ["split by a character that is not printed", "fake-\u200btoken-xyz"],
    ["in base64", btoa("fake-token-xyz")],
    ["broken across lines", "fake\n-tok\r\nen-x\nyz"],
    ["in base64 that the cap cuts short", `${"x".repeat(465)} ${btoa("fake-token-xyz")}`],
  ])("does not quote a reply to the user lookup that repeats the token %s", async (_how, echo) => {
    galaxy.setUsersCurrentStatus(500, { err_msg: `bad header x-api-key: ${echo}` });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.message).toBe(`${base()} answered HTTP 500.`);
  });

  it("quotes a reply to the user lookup that only sounds like a credential", async () => {
    galaxy.setUsersCurrentStatus(503, { err_msg: "Basic maintenance until 07:00." });
    const e = await authErrorOf(createWhoami()(base(), "fake-token-xyz"));
    expect(e.message).toContain("The server said: Basic maintenance until 07:00.");
  });

  it("does not quote the token when the reply spells it with JSON escapes", async () => {
    const fetchImpl = (async (input: Request | string | URL) =>
      String(input instanceof Request ? input.url : input).endsWith("/api/version")
        ? Response.json({ version_major: "26.1" })
        : new Response('{"err_msg":"bad key \\u0066ake-token-xyz"}', {
            status: 500,
            headers: { "content-type": "application/json" },
          })) as typeof fetch;
    const e = await authErrorOf(createWhoami(fetchImpl)(base(), "fake-token-xyz"));
    expect(e.message).toBe(`${base()} answered HTTP 500.`);
  });
});

describe("network and TLS failures", () => {
  it("an unreachable host is a network error that names neither the CA setting nor the proxy", async () => {
    const dead = await startFakeGalaxy();
    const url = dead.baseUrl as BaseUrl;
    await dead.close();
    const e = await authErrorOf(probeGalaxy(url));
    expect(e.kind).toBe("network");
    expect(e.message).not.toContain("NODE_USE_ENV_PROXY");
    // A refused connection has nothing to do with certificates, so the CA advice would mislead.
    expect(e.message).not.toContain("NODE_EXTRA_CA_CERTS");
    expect(e.message).toMatch(/^Could not reach http:\/\/127\.0\.0\.1:\d+: .*ECONNREFUSED.*\.$/);
  });

  it("a certificate failure in the version probe names NODE_EXTRA_CA_CERTS", async () => {
    const e = await authErrorOf(probeGalaxy("https://galaxy.example.org" as BaseUrl, tlsFailure));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("NODE_EXTRA_CA_CERTS");
    expect(e.message).not.toContain("NODE_USE_ENV_PROXY");
  });

  it("a certificate failure in the user lookup names NODE_EXTRA_CA_CERTS", async () => {
    const e = await authErrorOf(
      createWhoami(tlsFailureAfterProbe)("https://galaxy.example.org" as BaseUrl, "fake-token-xyz"),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain("self-signed certificate");
    expect(e.message).toContain("NODE_EXTRA_CA_CERTS");
    expect(e.message).not.toContain("NODE_USE_ENV_PROXY");
  });

  // Node puts the host name in a DNS error's message, so a name containing "ssl" is not a TLS problem.
  it("a DNS failure for a host named ssl-... is not reported as a certificate problem", async () => {
    const dnsFailure = (async () => {
      throw new TypeError("fetch failed", {
        cause: Object.assign(new Error("getaddrinfo ENOTFOUND ssl-galaxy.example.org"), {
          code: "ENOTFOUND",
        }),
      });
    }) as unknown as typeof fetch;
    const e = await authErrorOf(
      probeGalaxy("https://ssl-galaxy.example.org" as BaseUrl, dnsFailure),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain("Could not reach");
    expect(e.message).not.toContain("secure connection");
  });
});

// So a Galaxy admin can tell `gxy` from a browser in their logs (user-agent.ts). The expected value is
// built from package.json, not from the constant under test, so a change to the string's shape fails.
describe("User-Agent", () => {
  it("is gxy/<package version> (galaxy-cli) on whoami, the probe and every OAuth call", async () => {
    const token = galaxy.issueToken();
    await createWhoami()(base(), token);
    const server = await discover(base());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode);
    await pending.waitForApproval();
    await server.revoke(token);

    const paths = galaxy.requests.map((r) => new URL(r.url, "http://x").pathname);
    for (const expected of [
      "/api/version",
      "/api/users/current",
      "/oauth/device_authorization",
      "/oauth/token",
      "/oauth/revoke",
    ]) {
      expect(paths).toContain(expected);
    }
    for (const r of galaxy.requests)
      expect(r.headers["user-agent"], r.url).toBe(`gxy/${version} (galaxy-cli)`);
  });
});

// A request that has not answered after a few seconds is reported once, with the limit it has. The
// thresholds are shortened here so the test runs in real time; the 5 s is tested with fake timers
// in status-line.test.ts.
describe("a slow answer", () => {
  const slowFetch =
    (ms: number): typeof fetch =>
    async (input, init) => {
      await new Promise((resolve) => setTimeout(resolve, ms));
      return fetch(input, init);
    };

  it("is reported once for each request that is slow, with the limit the live check has", async () => {
    const limits: number[] = [];
    const whoami = createWhoami(slowFetch(150), 12_000, 40);
    await whoami(base(), galaxy.issueToken(), undefined, { onSlowRequest: (l) => limits.push(l) });
    // The version probe and the user lookup are two requests, and both were slow.
    expect(limits).toEqual([12_000, 12_000]);
  });

  it("is not reported when the answers come quickly, and needs no hook", async () => {
    const limits: number[] = [];
    const whoami = createWhoami(undefined, 12_000, 5000);
    await whoami(base(), galaxy.issueToken(), undefined, { onSlowRequest: (l) => limits.push(l) });
    expect(limits).toEqual([]);
    await createWhoami(slowFetch(80), 12_000, 20)(base(), galaxy.issueToken());
  });
});
