/**
 * The OAuth client against the fake Galaxy over a real socket: what it asks for, what it refuses
 * and how it classifies what comes back. How it waits, and how it is cancelled, is in
 * oauth-polling.test.ts.
 */
import { inspect } from "node:util";
import { ReadableStream } from "node:stream/web";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { discover as discoverWith, type DiscoverOptions } from "../../src/auth/oauth";
import { abortReason } from "../../src/auth/abort";
import { answeredStatus, wasAnswered } from "../../src/auth/network";
import {
  AuthError,
  CLIENT_ID,
  RefusedTokenError,
  type AuthServer,
  type BaseUrl,
} from "../../src/auth/types";
import {
  startFakeGalaxy,
  useFakeGalaxies,
  type Approval,
  type FakeGalaxy,
} from "../support/fake-galaxy";
import { authErrorOf, expectNoSecrets } from "./harness";

/** Discovery with no floor on the poll interval: the fake asks for 10 ms, and the real floor is 1 s. */
const discover = (baseUrl: BaseUrl, options: DiscoverOptions = {}) =>
  discoverWith(baseUrl, { minIntervalMs: 0, ...options });

const start = useFakeGalaxies();
let galaxy: FakeGalaxy;
const url = () => galaxy.baseUrl as BaseUrl;

describe("discover", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it("reads the metadata and reports what the server offers", async () => {
    const server = await discover(url());
    expect(server.issuer).toBe(galaxy.baseUrl);
    expect(server.supportsDeviceFlow).toBe(true);
    expect(server.supportsRevocation).toBe(true);
    expect(galaxy.requests[0]?.url).toBe("/.well-known/oauth-authorization-server");
  });

  it("reports no device flow when the metadata has no device endpoint, and refuses to start one", async () => {
    galaxy.setDeviceFlow(false);
    const server = await discover(url());
    expect(server.supportsDeviceFlow).toBe(false);
    expect((await authErrorOf(server.startDeviceLogin())).kind).toBe("unsupported");
    expect(galaxy.requestsTo("/oauth/device_authorization")).toHaveLength(0);
  });

  it("reports no revocation when the metadata has no revocation endpoint", async () => {
    galaxy.setRevocationEndpoint(false);
    const server = await discover(url());
    expect(server.supportsRevocation).toBe(false);
    expect((await authErrorOf(server.revoke("fake-access-token-1"))).kind).toBe("unsupported");
  });

  // `unsupported` is what a caller turns into the hint to paste a key instead. Broken metadata
  // (`protocol`) and metadata for another issuer (`insecure`, RFC 8414 §3.3) are not a Galaxy that
  // merely lacks the feature, so they are other kinds and get no such hint.
  it.each([
    ["404 (what Galaxy 26.1 sends)", "not-found", "unsupported"],
    ["a page that is not JSON", "not-json", "unsupported"],
    ["malformed JSON", "malformed", "protocol"],
    ["another issuer", "wrong-issuer", "insecure"],
  ] as const)("classifies metadata that is %s as %s", async (_what, mode, kind) => {
    galaxy.setMetadataMode(mode);
    expect((await authErrorOf(discover(url()))).kind).toBe(kind);
  });

  // Only "there is no such document" (a 404, or a page that is not JSON) is a Galaxy without device
  // login. A proxy that is briefly down is not, and a redirect is somebody else's answer.
  it("is a network error, not 'unsupported', when the metadata answers 503", async () => {
    galaxy.setMetadataMode("unavailable");
    const e = await authErrorOf(discover(url()));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("503");
    // The proxy hint would be wrong for an answer.
    expect(wasAnswered(e)).toBe(true);
    expect(answeredStatus(e)).toBe(503);
  });

  // openid-client gives this the code it gives a body that is not JSON.
  it("is a network error when the connection drops in the middle of the metadata or the code", async () => {
    galaxy.setRoute("GET", "/.well-known/oauth-authorization-server", {
      body: JSON.stringify({ issuer: url() }),
      truncate: true,
    });
    const metadata = await authErrorOf(discover(url()));
    galaxy = await start();
    const server = await discover(url());
    galaxy.setRoute("POST", "/oauth/device_authorization", {
      body: "{}".padEnd(99),
      truncate: true,
    });
    const code = await authErrorOf(server.startDeviceLogin());
    for (const e of [metadata, code]) {
      expect([e.kind, wasAnswered(e)]).toEqual(["network", false]);
      expect(e.message).toMatch(/^Could not reach/);
    }
  });

  it("is a network error that was answered, naming the status, when the metadata answers 502", async () => {
    galaxy.setRedirect("/.well-known/oauth-authorization-server", "/x", 502);
    const e = await authErrorOf(discover(url()));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("502");
    expect(wasAnswered(e)).toBe(true);
    expect(answeredStatus(e)).toBe(502);
  });

  // `setRedirect` answers with any status, which is all these two need.
  it.each([
    ["429", "network"],
    ["403", "protocol"],
  ] as const)("classifies a %s from the metadata as %s", async (status, kind) => {
    galaxy.setRedirect("/.well-known/oauth-authorization-server", "/x", Number(status));
    const e = await authErrorOf(discover(url()));
    expect(e.kind).toBe(kind);
    expect(e.message).toContain(status);
    // The status tells a login that is told to retry later from one that is rate limited.
    expect(answeredStatus(e)).toBe(Number(status));
  });

  // A 429 is not a restart: it is worded as whoami words it.
  it("words a 429 from the metadata as rate limiting, not a restart", async () => {
    galaxy.setRedirect("/.well-known/oauth-authorization-server", "/x", 429);
    const e = await authErrorOf(discover(url()));
    expect(e.message).toContain("is rate-limiting requests (HTTP 429)");
    expect(e.message).not.toContain("restarting");
  });

  it("is a protocol error naming the host, not 'unsupported', when the metadata redirects", async () => {
    galaxy.setRedirect(
      "/.well-known/oauth-authorization-server",
      "https://login.sso.example/start?next=%0A",
    );
    const e = await authErrorOf(discover(url()));
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("login.sso.example");
    // Nothing was followed.
    expect(galaxy.requests).toHaveLength(1);
  });

  it("is a protocol error when a device endpoint comes with no token endpoint", async () => {
    galaxy.setMetadataOverrides({ token_endpoint: undefined });
    const e = await authErrorOf(discover(url()));
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("token_endpoint");
    expect(galaxy.requestsTo("/oauth/device_authorization")).toHaveLength(0);
  });

  it("is a network error, naming neither the CA setting nor the proxy, when nothing is listening", async () => {
    const dead = await startFakeGalaxy();
    const deadUrl = dead.baseUrl as BaseUrl;
    await dead.close();
    const e = await authErrorOf(discover(deadUrl));
    expect(e.kind).toBe("network");
    expect(e.message).not.toContain("NODE_USE_ENV_PROXY");
    // A refused connection is not a certificate problem, so the CA advice would only mislead.
    expect(e.message).not.toContain("NODE_EXTRA_CA_CERTS");
    expect(e.message).toBe(`Could not reach ${deadUrl}: connect ECONNREFUSED ${deadUrl.slice(7)}.`);
    // Nothing answered, so the proxy hint fits.
    expect(wasAnswered(e)).toBe(false);
    expect(answeredStatus(e)).toBeUndefined();
  });
});

describe("a Galaxy under a path prefix", () => {
  it("finds the metadata by RFC 8414 path insertion", async () => {
    galaxy = await start({ pathPrefix: "/galaxy" });
    const server = await discover(url());
    expect(server.issuer).toBe(galaxy.baseUrl);
    expect(galaxy.requests[0]?.url).toBe("/.well-known/oauth-authorization-server/galaxy");

    const pending = await server.startDeviceLogin();
    expect(pending.verificationUri.startsWith(`${galaxy.baseUrl}/`)).toBe(true);
    expect(galaxy.requestsTo("/galaxy/oauth/device_authorization")).toHaveLength(1);
  });
});

// Polling sends the device code to the token endpoint and logout sends the token to the revocation
// endpoint, so metadata that points any of the three at another origin is refused before anything
// is sent (oauth.ts).
describe("endpoints must be on the issuer's origin", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it.each(["device_authorization_endpoint", "token_endpoint", "revocation_endpoint"])(
    "refuses a %s on another origin",
    async (field) => {
      galaxy.setMetadataOverrides({ [field]: "http://127.0.0.1:1/elsewhere" });
      const e = await authErrorOf(discover(url()));
      expect(e.kind).toBe("insecure");
      expect(e.message).toContain(field);
    },
  );

  it("refuses an endpoint that is not a URL", async () => {
    galaxy.setMetadataOverrides({ token_endpoint: "not a url" });
    expect((await authErrorOf(discover(url()))).kind).toBe("insecure");
  });

  it("accepts endpoints on the same origin under another path", async () => {
    galaxy.setMetadataOverrides({ revocation_endpoint: `${galaxy.baseUrl}/somewhere/else` });
    await expect(discover(url())).resolves.toMatchObject({ supportsRevocation: true });
  });
});

describe("device login", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it("runs the happy path: code out, approval in, token with granted scopes", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin(["read", "write"]);
    expect(pending.userCode).toBe(galaxy.pendingCodes()[0]);
    expect(pending.verificationUri).toBe(`${galaxy.baseUrl}/oauth/device`);
    expect(pending.expiresAt.getTime()).toBeGreaterThan(Date.now());

    galaxy.approve(pending.userCode, { scopes: ["read"], expiresIn: 1800 });
    const grant = await pending.waitForApproval();
    expect(grant).toEqual({
      accessToken: galaxy.issuedTokens()[0],
      expiresIn: 1800,
      scopes: ["read"],
    });
  });

  // The client is public: it holds no secret and says so, so there is nothing to leak to a server
  // that asks for one.
  it("sends the public client id and scope, and no secret or Authorization header", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin(["read", "write"]);
    galaxy.approve(pending.userCode);
    await pending.waitForApproval();

    const device = galaxy.requestsTo("/oauth/device_authorization")[0]!;
    expect(device.form).toEqual({ client_id: CLIENT_ID, scope: "read write" });
    const token = galaxy.requestsTo("/oauth/token")[0]!;
    expect(token.form.client_id).toBe(CLIENT_ID);
    expect(token.form.grant_type).toBe("urn:ietf:params:oauth:grant-type:device_code");
    for (const r of galaxy.requests) {
      expect(r.headers.authorization).toBeUndefined();
      expect(r.form.client_secret).toBeUndefined();
      expect(r.form.client_assertion).toBeUndefined();
    }
  });

  // No `scope` parameter at all, not an empty one, is how the client asks for the server's default.
  it("sends scope only when scopes are given", async () => {
    const server = await discover(url());
    await server.startDeviceLogin();
    await server.startDeviceLogin([]);
    for (const r of galaxy.requestsTo("/oauth/device_authorization"))
      expect(r.form).toEqual({ client_id: CLIENT_ID });
  });

  // The fake knows one client id and answers anything else `invalid_client`, on all three
  // endpoints, so a request that dropped it would fail here.
  it("uses the client id from the options on every request", async () => {
    galaxy = await start({ clientId: "other-client" });
    const server = await discover(url(), { clientId: "other-client" });
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode);
    const grant = await pending.waitForApproval();
    await server.revoke(grant.accessToken);
    for (const suffix of ["/oauth/device_authorization", "/oauth/token", "/oauth/revoke"])
      expect(galaxy.requestsTo(suffix)[0]!.form.client_id).toBe("other-client");
    expect(galaxy.isTokenValid(grant.accessToken)).toBe(false);
  });

  it("gets invalid_client from a Galaxy that does not know the client id", async () => {
    const server = await discover(url(), { clientId: "unregistered" });
    const e = await authErrorOf(server.startDeviceLogin());
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("invalid_client");
  });

  // RFC 6749 §5.1: a server omits `scope` when it granted what was requested, so absence is not "none".
  it("falls back to the requested scopes when the response has no scope, and has no expiry without expires_in", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin(["read"]);
    galaxy.approve(pending.userCode, { scopes: undefined, expiresIn: null });
    const grant = await pending.waitForApproval();
    expect(grant.scopes).toEqual(["read"]);
    expect(grant.expiresIn).toBeUndefined();
  });

  // `now + expires_in` must stay a valid date, and a login must not be stored already expired.
  it("caps a huge expires_in at ten years", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { expiresIn: 1e20 });
    const grant = await pending.waitForApproval();
    expect(grant.expiresIn).toBe(10 * 365 * 24 * 3600);
    expect(Number.isNaN(new Date(Date.now() + grant.expiresIn! * 1000).getTime())).toBe(false);
  });

  it.each([0, -5])("refuses an expires_in of %s, without echoing the token", async (value) => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { expiresIn: value });
    const e = await authErrorOf(pending.waitForApproval());
    expect(e.kind).toBe("protocol");
    expect(e.message).not.toContain(galaxy.issuedTokens()[0]!);
  });

  // The client library already rejects a negative one; zero is ours, so only it has our wording.
  it("says an expires_in of zero is unusable", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { expiresIn: 0 });
    expect((await authErrorOf(pending.waitForApproval())).message).toContain(
      "sent a login token that gxy can't use: its expiry time is missing or invalid.",
    );
  });

  it("refuses an expires_in that is not a number", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { expiresIn: "soon" as unknown as number });
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("protocol");
  });

  it("has no scopes when none were requested or returned", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { scopes: undefined });
    expect((await pending.waitForApproval()).scopes).toEqual([]);
  });

  it("rejects with denied when the user denies", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.deny(pending.userCode);
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("denied");
  });

  // The server chooses `verification_uri` and a person is sent there, so the client checks it
  // (verification-uri.ts) and a caller never sees one that is off the Galaxy.
  describe("the approval page", () => {
    const deviceResponse = (verification_uri: string) =>
      JSON.stringify({
        device_code: "fake-device-code-x",
        user_code: "FAKE-9999",
        verification_uri,
        expires_in: 600,
        interval: 5,
      });

    it.each([
      ["another host", "https://evil.example/oauth/device"],
      ["another port", "http://127.0.0.1:1/oauth/device"],
      ["a non-http scheme", "javascript:alert(1)"],
      ["not a URL", "nonsense"],
    ])("is refused as insecure when it is %s", async (_what, uri) => {
      galaxy.setDeviceAuthorizationOverride({ status: 200, body: deviceResponse(uri) });
      const server = await discover(url());
      const e = await authErrorOf(server.startDeviceLogin());
      expect(e.kind).toBe("insecure");
    });

    it("is returned as the URL parser normalises it, without the tab and newline it strips", async () => {
      galaxy.setDeviceAuthorizationOverride({
        status: 200,
        body: deviceResponse(`${galaxy.baseUrl}/oauth/de\tvi\nce`),
      });
      const server = await discover(url());
      const pending = await server.startDeviceLogin();
      expect(pending.verificationUri).toBe(`${galaxy.baseUrl}/oauth/device`);
    });
  });

  // `setTimeout` fires at once for more than 2^31 ms, so a server's huge number must not become a
  // hot loop or an instant expiry.
  it("clamps an expires_in of years to an hour", async () => {
    galaxy.setDeviceAuthorizationOverride({
      status: 200,
      body: JSON.stringify({
        device_code: "fake-device-code-x",
        user_code: "FAKE-9999",
        verification_uri: `${galaxy.baseUrl}/oauth/device`,
        expires_in: 3e9,
      }),
    });
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    const seconds = (pending.expiresAt.getTime() - Date.now()) / 1000;
    expect(seconds).toBeGreaterThan(3500);
    expect(seconds).toBeLessThanOrEqual(3600);
  });

  it("rejects with expired when the server says the code expired", async () => {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.expire(pending.userCode);
    expect((await authErrorOf(pending.waitForApproval())).kind).toBe("expired");
  });

  it.each([
    ["malformed JSON", "{nope"],
    ["no user code", JSON.stringify({ device_code: "x", verification_uri: "y", expires_in: 5 })],
  ])("rejects with protocol when the device authorization response has %s", async (_what, body) => {
    galaxy.setDeviceAuthorizationOverride({ status: 200, body });
    const server = await discover(url());
    expect((await authErrorOf(server.startDeviceLogin())).kind).toBe("protocol");
  });
});

// A token goes into an HTTP header and, for `auth env`, into a shell (token-shape.ts), so one with
// whitespace, control characters or non-ASCII is a broken response or a hostile one. It is refused
// without being quoted back, because it is a secret and not one that can be used.
describe("the token Galaxy issues", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  async function grantWith(accessToken: string) {
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { accessToken });
    return pending.waitForApproval();
  }

  it("is used when it is printable ASCII without whitespace", async () => {
    await expect(grantWith("fake-ok_token.1")).resolves.toMatchObject({
      accessToken: "fake-ok_token.1",
    });
  });

  const unusable: [string, string][] = [
    ["whitespace", "abc def"],
    ["a curly quote", "abc‘def"],
    ["a control character", "tok\u0000en"],
    ["non-ASCII letters", "tökén"],
  ];

  it.each([...unusable, ["nothing at all", ""]])(
    "is refused as a protocol error when it has %s",
    async (_what, bad) => {
      const e = await authErrorOf(grantWith(bad));
      expect(e.kind).toBe("protocol");
    },
  );

  // The empty token is left out: every message contains "", so it cannot be "not echoed".
  it.each(unusable)("is not echoed in the error when it has %s", async (_what, bad) => {
    const e = await authErrorOf(grantWith(bad));
    expect(e.message).not.toContain(bad);
  });
});

describe("revocation", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  // RFC 7009 §2.1: a form post carrying `token` and `token_type_hint`; a public client sends no credentials.
  it("sends the token as a form post to the revocation endpoint, with no Authorization header", async () => {
    const server = await discover(url());
    const token = galaxy.issueToken();
    await server.revoke(token);
    const req = galaxy.requestsTo("/oauth/revoke")[0]!;
    expect(req.form).toEqual({ token, token_type_hint: "access_token", client_id: CLIENT_ID });
    expect(req.headers.authorization).toBeUndefined();
  });

  it("treats a token Galaxy does not know as revoked (RFC 7009 answers 200)", async () => {
    const server = await discover(url());
    await expect(server.revoke("fake-unknown-token")).resolves.toBeUndefined();
  });
});

// What the OAuth client refuses or hides: redirects with credentials, plain http, hostile server text.

describe("no request reaches another origin through a redirect", () => {
  // A client that followed a redirect would carry the device code, the token or the key to an origin
  // the person never chose. `redirect()` makes the Galaxy answer the named path with a redirect to
  // another origin, which stands for anything a hostile or misconfigured Galaxy could point at.
  type Step = { galaxy: FakeGalaxy; server: AuthServer; redirect: () => void };
  const rows: [what: string, path: string, act: (s: Step) => Promise<unknown>][] = [
    [
      "the metadata",
      "/.well-known/oauth-authorization-server",
      ({ galaxy, redirect }) => (redirect(), discover(galaxy.baseUrl as BaseUrl)),
    ],
    [
      "the device authorization endpoint",
      "/oauth/device_authorization",
      ({ server, redirect }) => (redirect(), server.startDeviceLogin()),
    ],
    [
      "the token endpoint",
      "/oauth/token",
      async ({ server, redirect }) => {
        const pending = await server.startDeviceLogin();
        redirect();
        return pending.waitForApproval();
      },
    ],
    [
      "the revocation endpoint",
      "/oauth/revoke",
      ({ server, redirect }) => (redirect(), server.revoke("fake-access-token-1")),
    ],
  ];

  it.each(rows)("a redirect from %s is refused", async (_what, path, act) => {
    const galaxy = await start();
    const other = await start();
    const server = await discover(galaxy.baseUrl as BaseUrl);
    await authErrorOf(
      act({
        galaxy,
        server,
        redirect: () => {
          galaxy.setRedirect(path, `${other.baseUrl}${path}`);
        },
      }),
    );
    // No device code, token or key was sent to the other origin.
    expect(other.requests).toEqual([]);
  });
});

/** The URL a `fetch` was given, whichever way it was given. */
const urlOf = (input: Parameters<typeof fetch>[0]): string =>
  input instanceof Request ? input.url : input.toString();

/** A `fetch` that never answers a request whose URL ends with `suffix`, until the library's own timeout ends it. */
const silentOn =
  (suffix: string): typeof fetch =>
  (input, init) => {
    if (!urlOf(input).endsWith(suffix)) return fetch(input, init);
    return new Promise((_resolve, reject) => {
      const signal = init?.signal;
      if (signal?.aborted) reject(abortReason(signal));
      signal?.addEventListener(
        "abort",
        () => {
          reject(abortReason(signal));
        },
        { once: true },
      );
    });
  };

// openid-client gives every request 30 s by default and reports a request that gets no answer as
// `OAUTH_TIMEOUT`. That is the network not answering, in any phase, and not the server breaking the
// protocol. These use a real timeout, a short one, because `AbortSignal.timeout` is not faked.
describe("a request that gets no answer", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  const rows: [what: string, suffix: string, act: (server: AuthServer) => Promise<unknown>][] = [
    ["the device authorization", "/oauth/device_authorization", (s) => s.startDeviceLogin()],
    ["the revocation", "/oauth/revoke", (s) => s.revoke("fake-access-token-1")],
  ];

  it("is a network error, not a protocol one, at discovery", async () => {
    const e = await authErrorOf(
      discover(url(), {
        fetch: silentOn("/.well-known/oauth-authorization-server"),
        requestTimeoutMs: 100,
      }),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain("did not answer within 0.1 s");
    expect(wasAnswered(e)).toBe(false);
  });

  // 1 s where the test also makes real requests (discovery here): the limit covers them too, and
  // a busy machine can take 100 ms over one.
  it.each(rows)("is a network error, not a protocol one, for %s", async (_what, suffix, act) => {
    const server = await discover(url(), { fetch: silentOn(suffix), requestTimeoutMs: 1000 });
    const e = await authErrorOf(act(server));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("did not answer within 1 s");
    expect(wasAnswered(e)).toBe(false);
    expectNoSecrets(e, galaxy.deviceCodes());
  });
});

/**
 * A `fetch` that answers a request whose URL ends with `suffix` with `status` and JSON headers,
 * then never finishes the body: the stream errors with the abort reason when the library's own
 * timeout fires, as undici's does when a server stalls mid-body.
 */
const stalledBodyOn =
  (suffix: string, status = 200): typeof fetch =>
  (input, init) => {
    if (!urlOf(input).endsWith(suffix)) return fetch(input, init);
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
      new Response(body, { status, headers: { "content-type": "application/json" } }),
    );
  };

// The limit also covers reading the body. When it runs out there, `response.json()` rejects with the
// `TimeoutError` and oauth4webapi wraps that as a parse error, which must not read as a server that
// breaks the protocol.
describe("a response whose body stalls after its headers", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it("is a network error, not a protocol one, at the device authorization", async () => {
    const server = await discover(url(), {
      fetch: stalledBodyOn("/oauth/device_authorization"),
      requestTimeoutMs: 1000,
    });
    const e = await authErrorOf(server.startDeviceLogin());
    expect(e.kind).toBe("network");
    expect(e.message).toContain("did not answer within 1 s");
    expect(wasAnswered(e)).toBe(false);
    expectNoSecrets(e, galaxy.deviceCodes());
  });

  it("is a network error, not a protocol one, at discovery", async () => {
    const e = await authErrorOf(
      discover(url(), {
        fetch: stalledBodyOn("/.well-known/oauth-authorization-server"),
        requestTimeoutMs: 150,
      }),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain("did not answer within 0.15 s");
  });

  it("is a network error for the revocation too", async () => {
    const server = await discover(url(), {
      fetch: stalledBodyOn("/oauth/revoke", 503),
      requestTimeoutMs: 1000,
    });
    // A 503 head is the server being unavailable, whatever the body does.
    const e = await authErrorOf(server.revoke("fake-access-token-1"));
    expect(e.kind).toBe("network");
  });

  // Our own abort is dealt with before the error is classified, even when its reason is itself a
  // `TimeoutError` (a caller that used `AbortSignal.timeout`).
  it.each([
    ["an Error", new Error("ctrl-c")],
    ["a TimeoutError", new DOMException("caller's own limit", "TimeoutError")],
  ])("is not mistaken for a timeout when the caller aborts with %s", async (_what, reason) => {
    const ctrlC = new AbortController();
    const server = await discover(url(), { fetch: stalledBodyOn("/oauth/device_authorization") });
    const p = server.startDeviceLogin(undefined, ctrlC.signal);
    setTimeout(() => {
      ctrlC.abort(reason);
    }, 50);
    await expect(p).rejects.toBe(reason);
  });
});

// `requestTimeoutMs` becomes seconds for openid-client, which turns it back into milliseconds for
// `AbortSignal.timeout`, and that throws for anything but an integer.
describe("requestTimeoutMs", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it.each([1001, 1500.5, NaN, Infinity, 0, -5, 1e30])(
    "%s does not make a request throw",
    async (requestTimeoutMs) => {
      const server = await discover(url(), { requestTimeoutMs });
      const pending = await server.startDeviceLogin();
      galaxy.approve(pending.userCode);
      await expect(pending.waitForApproval()).resolves.toMatchObject({ scopes: [] });
      await expect(server.revoke("fake-access-token-1")).resolves.toBeUndefined();
    },
  );

  // Rounded up, never down, to a value that round-trips through seconds exactly.
  it.each([
    [0.4, "0.001 s"],
    [1001, "1.002 s"],
    [150, "0.15 s"],
  ])("%s ms times out after %s", async (requestTimeoutMs, said) => {
    const e = await authErrorOf(
      discover(url(), { fetch: silentOn("/oauth-authorization-server"), requestTimeoutMs }),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain(`did not answer within ${said}`);
  });

  // 0 would have aborted discovery at once and given every later request no limit at all: each
  // request is made with a signal, and one that takes a moment is not cut off.
  it.each([0, -5, NaN])("%s means the default limit, not an instant one or none", async (ms) => {
    const signals: (AbortSignal | undefined)[] = [];
    const slow: typeof fetch = async (input, init) => {
      signals.push(init?.signal ?? undefined);
      await new Promise((resolve) => setTimeout(resolve, 50));
      return fetch(input, init);
    };
    const server = await discover(url(), { fetch: slow, requestTimeoutMs: ms });
    await server.startDeviceLogin();
    expect(signals).toHaveLength(2);
    expect(signals.every((signal) => signal !== undefined && !signal.aborted)).toBe(true);
  });
});

// A 5xx or 429 at any step is the server being unavailable: the network, and an answered one.
describe("a server that answers 5xx", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  const bodies = [
    ["an HTML page", "<html>Bad Gateway</html>"],
    ["an OAuth error", JSON.stringify({ error: "temporarily_unavailable" })],
  ] as const;

  it.each(bodies)(
    "is the network when the device authorization answers 503 with %s",
    async (_w, body) => {
      galaxy.setDeviceAuthorizationOverride({ status: 503, body });
      const server = await discover(url());
      const e = await authErrorOf(server.startDeviceLogin());
      expect(e.kind).toBe("network");
      expect(e.message).toContain("503");
      expect(wasAnswered(e)).toBe(true);
      expect(answeredStatus(e)).toBe(503);
    },
  );

  it("is the network when the revocation answers 503", async () => {
    const server = await discover(url());
    galaxy.setRedirect("/oauth/revoke", "/x", 503);
    const e = await authErrorOf(server.revoke("fake-access-token-1"));
    expect(e.kind).toBe("network");
    expect(e.message).toContain("503");
    expect(wasAnswered(e)).toBe(true);
    expect(answeredStatus(e)).toBe(503);
  });
});

// RFC 6749 §10.3: an access token is a secret. An error object is printed by anything that logs
// it, so what is attached as a cause may not hold a response, a body or a token.
describe("the cause of an error", () => {
  beforeEach(async () => {
    galaxy = await start();
  });

  it("keeps the error chain and its codes, and drops the response and the body", async () => {
    galaxy.setDeviceAuthorizationOverride({
      status: 400,
      body: JSON.stringify({ error: "invalid_client", extra: "fake-secret-in-body" }),
    });
    const server = await discover(url());
    const e = await authErrorOf(server.startDeviceLogin());
    const cause = e.cause as Error & Record<string, unknown>;
    expect(cause).toBeInstanceOf(Error);
    expect(cause.name).toBe("ResponseBodyError");
    expect(Object.keys(cause).filter((k) => k !== "name" && k !== "code")).toEqual([]);
    expect(cause.response).toBeUndefined();
    expect(cause.cause).toBeUndefined();
    expect(inspect(e, { depth: Infinity, showHidden: true })).not.toMatch(
      /\[response\]|fake-secret/,
    );
  });

  // V8's `JSON.parse` error quotes the first bytes of its input, so a body that is not JSON and
  // starts with a device code or a token would put them in the message of the error's cause.
  describe("when a response that is not JSON starts with a secret", () => {
    const DEVICE_CODE = "fake-canary-device-code-77";
    const ACCESS = "fake-canary-access-token-88";
    // What V8 would quote: the first ten bytes.
    const quoted = (secret: string) => secret.slice(0, 10);

    function causeMessages(e: Error): string[] {
      const out: string[] = [];
      for (let c = e.cause; c instanceof Error; c = c.cause) out.push(c.message);
      return out;
    }

    it("keeps it out of the cause at the device authorization", async () => {
      galaxy.setDeviceAuthorizationOverride({
        status: 200,
        body: `${DEVICE_CODE}&user_code=ABCD`,
      });
      const server = await discover(url());
      const e = await authErrorOf(server.startDeviceLogin());
      expect(causeMessages(e)).toContain("the response body is not valid JSON");
      expectNoSecrets(e, [DEVICE_CODE, quoted(DEVICE_CODE)]);
    });

    it("keeps it out of the cause at a poll", async () => {
      const server = await discover(url());
      await server.startDeviceLogin();
      galaxy.setTokenOverride({ status: 200, body: `${ACCESS}&token_type=bearer` });
      const pending = await server.startDeviceLogin();
      const e = await authErrorOf(pending.waitForApproval());
      expect(e.kind).toBe("protocol");
      expect(causeMessages(e)).toContain("the response body is not valid JSON");
      expectNoSecrets(e, [ACCESS, quoted(ACCESS), ...galaxy.deviceCodes()]);
    });

    // A `SyntaxError` the fetch itself throws is the other way in: through the top-level message
    // that `mapError` prints, and through the cause.
    it("keeps it out of the message and the cause of a SyntaxError from the fetch", async () => {
      const throwing: typeof fetch = (input, init) => {
        if (!urlOf(input).endsWith("/oauth/device_authorization")) return fetch(input, init);
        return Promise.reject(
          new SyntaxError(`Unexpected token 'f', "${quoted(DEVICE_CODE)}"... is not valid JSON`),
        );
      };
      const server = await discover(url(), { fetch: throwing });
      const e = await authErrorOf(server.startDeviceLogin());
      expectNoSecrets(e, [quoted(DEVICE_CODE)]);
      expect(causeMessages(e)).toContain("the response body is not valid JSON");
    });
  });

  it("keeps a TLS code down the chain so the person is told what to do", async () => {
    const tls = Object.assign(new Error("self-signed certificate"), {
      code: "DEPTH_ZERO_SELF_SIGNED_CERT",
      hostname: "galaxy.example.org",
    });
    const failing = (async () => {
      throw new TypeError("fetch failed", { cause: new Error("socket", { cause: tls }) });
    }) as unknown as typeof fetch;
    const e = await authErrorOf(
      discover("https://galaxy.example.org" as BaseUrl, { fetch: failing }),
    );
    const deepest = (e.cause as Error).cause as Error & { code?: string };
    expect((deepest.cause as Error & { code?: string }).code).toBe("DEPTH_ZERO_SELF_SIGNED_CERT");
    expect(deepest.cause).not.toHaveProperty("hostname");
    expect(e.message).toContain("NODE_EXTRA_CA_CERTS");
  });
});

// A token the server issued and this client cannot use is still live in the person's account,
// and they never see it: it is revoked (RFC 7009) before the login fails.
describe("a token that is issued but cannot be used", () => {
  const TOKEN = "fake-canary-token-9";

  async function refused(
    options: { galaxy?: FakeGalaxy; approval?: Approval; revokeStatus?: number } = {},
  ) {
    if (options.galaxy) galaxy = options.galaxy;
    else galaxy = await start();
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    if (options.revokeStatus) galaxy.setRedirect("/oauth/revoke", "/x", options.revokeStatus);
    galaxy.approve(pending.userCode, { accessToken: TOKEN, ...options.approval });
    const e = await authErrorOf(pending.waitForApproval());
    return { e, revocations: galaxy.requestsTo("/oauth/revoke") };
  }

  const bad: [what: string, approval: Approval, why: string][] = [
    [
      "an unknown token_type",
      { tokenResponse: { token_type: "mac" } },
      "its token type is not one gxy supports",
    ],
    [
      "a non-numeric expires_in",
      { tokenResponse: { expires_in: "abc" } },
      "its expiry time is missing or invalid",
    ],
    [
      "whitespace in the token",
      { accessToken: "tok en" },
      "the access token has spaces or characters gxy cannot store",
    ],
  ];

  it.each(bad)(
    "with %s is revoked, then refused as a protocol error",
    async (_what, approval, why) => {
      const { e, revocations } = await refused({ approval });
      const token = approval.accessToken ?? TOKEN;
      expect(e).toBeInstanceOf(RefusedTokenError);
      expect(e).toBeInstanceOf(AuthError);
      expect(e.name).toBe("RefusedTokenError");
      expect(e.kind).toBe("protocol");
      expect(e.message).toBe(
        `${galaxy.baseUrl} sent a login token that gxy can't use: ${why}. The token was revoked and nothing was saved.`,
      );
      expect(revocations).toHaveLength(1);
      expect(revocations[0]!.form.token).toBe(token);
      expect(galaxy.isTokenValid(token)).toBe(false);
      expect(e.cause).toBeUndefined();
      expectNoSecrets(e, [token, ...galaxy.deviceCodes()]);
    },
  );

  // RFC 6749 §5.1: the response may carry a refresh token, and RFC 7009 §2 says servers MUST
  // support revoking it. It could mint a new access token, so it is taken back as well.
  describe("with a refresh token in the same response", () => {
    const REFRESH = "fake-canary-refresh-token-9";
    const approval: Approval = {
      tokenResponse: { token_type: "mac", refresh_token: REFRESH, scope: "fake-canary-scope-9" },
    };

    it("revokes both, each with its own hint, and shows neither", async () => {
      const { e, revocations } = await refused({ approval });
      expect(e.kind).toBe("protocol");
      expect(e.message).toContain("Both tokens were revoked and nothing was saved.");
      expect(revocations.map((r) => [r.form.token, r.form.token_type_hint])).toEqual(
        expect.arrayContaining([
          [TOKEN, "access_token"],
          [REFRESH, "refresh_token"],
        ]),
      );
      expect(revocations).toHaveLength(2);
      expect(galaxy.isTokenValid(TOKEN)).toBe(false);
      expect(e.cause).toBeUndefined();
      expectNoSecrets(e, [TOKEN, REFRESH, "fake-canary-scope-9", ...galaxy.deviceCodes()]);
    });

    it("says which is left to revoke by hand when revoking fails", async () => {
      const { e, revocations } = await refused({ approval, revokeStatus: 500 });
      expect(e.message).toContain("Revoking the access token and the refresh token failed");
      expect(e.message).toContain("revoke them in Galaxy's user preferences");
      expect(revocations).toHaveLength(2);
      expectNoSecrets(e, [TOKEN, REFRESH, ...galaxy.deviceCodes()]);
    });

    it("says to revoke them by hand when Galaxy publishes no revocation endpoint", async () => {
      const { e, revocations } = await refused({
        galaxy: await start({ revocationEndpoint: false }),
        approval,
      });
      expect(e.message).toContain("revoke them in Galaxy's user preferences");
      expect(revocations).toHaveLength(0);
      expectNoSecrets(e, [TOKEN, REFRESH, ...galaxy.deviceCodes()]);
    });

    it.each([
      ["an empty string", ""],
      ["not a string", 5],
    ])("revokes only the access token when the refresh token is %s", async (_what, value) => {
      const { e, revocations } = await refused({
        approval: { tokenResponse: { token_type: "mac", refresh_token: value } },
      });
      // A non-string refresh token is a bad response too, and is refused the same way.
      expect(e.message).toContain("The token was revoked and nothing was saved.");
      expect(revocations).toHaveLength(1);
      expect(revocations[0]!.form.token).toBe(TOKEN);
    });

    it("revokes both when the response is refused after the library accepted it", async () => {
      const { e, revocations } = await refused({
        approval: { accessToken: "tok en", tokenResponse: { refresh_token: REFRESH } },
      });
      expect(e.message).toContain("Both tokens were revoked and nothing was saved.");
      expect(revocations).toHaveLength(2);
      expectNoSecrets(e, ["tok en", REFRESH, ...galaxy.deviceCodes()]);
    });
  });

  it("says to revoke it by hand when Galaxy publishes no revocation endpoint", async () => {
    const { e, revocations } = await refused({
      galaxy: await start({ revocationEndpoint: false }),
      approval: { tokenResponse: { token_type: "mac" } },
    });
    expect(e).toBeInstanceOf(RefusedTokenError);
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("no revocation endpoint");
    expect(e.message).toContain("user preferences");
    expect(revocations).toHaveLength(0);
    expect(galaxy.isTokenValid(TOKEN)).toBe(true);
    expectNoSecrets(e, [TOKEN, ...galaxy.deviceCodes()]);
  });

  it("says to revoke it by hand when revoking fails", async () => {
    const { e, revocations } = await refused({
      approval: { tokenResponse: { token_type: "mac" } },
      revokeStatus: 500,
    });
    expect(e).toBeInstanceOf(RefusedTokenError);
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("Revoking it failed");
    expect(e.message).toContain("user preferences");
    expect(revocations).toHaveLength(1);
    expect(revocations[0]!.form.token).toBe(TOKEN);
    expectNoSecrets(e, [TOKEN, ...galaxy.deviceCodes()]);
  });

  it("is still revoked when the login was cancelled with Ctrl-C a moment before", async () => {
    galaxy = await start();
    const ctrlC = new AbortController();
    // The Ctrl-C lands as the token response arrives, before the client has read it.
    const cancelling: typeof fetch = async (input, init) => {
      const res = await fetch(input, init);
      if (!urlOf(input).endsWith("/oauth/token") || res.status !== 200) return res;
      const text = await res.text();
      ctrlC.abort(new Error("ctrl-c"));
      return new Response(text, { status: res.status, headers: res.headers });
    };
    const server = await discover(url(), { fetch: cancelling });
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { accessToken: TOKEN, tokenResponse: { token_type: "mac" } });
    const e = await authErrorOf(pending.waitForApproval(ctrlC.signal));
    expect(ctrlC.signal.aborted).toBe(true);
    expect(e.kind).toBe("protocol");
    expect(e.message).toContain("The token was revoked and nothing was saved.");
    expect(galaxy.isTokenValid(TOKEN)).toBe(false);
  });

  // Galaxy issues no `id_token`. One that fails the library's own checks makes it throw without the
  // body in its error, so the tokens are found from the response itself, revoked, and refused.
  describe("with an id_token in the response", () => {
    const REFRESH = "fake-canary-refresh-token-9";
    const b64 = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");
    const jwt = (claims: Record<string, unknown>, header: Record<string, unknown> = {}) =>
      `${b64({ alg: "RS256", typ: "JWT", ...header })}.${b64(claims)}.${Buffer.from("junk").toString("base64url")}`;
    const now = () => Math.floor(Date.now() / 1000);
    const claims = (over: Record<string, unknown> = {}) => ({
      iss: galaxy.baseUrl,
      aud: CLIENT_ID,
      sub: "u1",
      iat: now(),
      exp: now() + 600,
      ...over,
    });

    const cases: [what: string, idToken: () => string][] = [
      ["a string that is not a JWT", () => "not-a-jwt"],
      [
        "a well-formed JWT with the wrong issuer",
        () => jwt(claims({ iss: "https://evil.example" })),
      ],
      ["a JWT whose audience lacks the client id", () => jwt(claims({ aud: ["someone-else"] }))],
      ["an expired JWT", () => jwt(claims({ exp: now() - 3600, iat: now() - 7200 }))],
      ["a JWT with a claim missing", () => jwt({ iss: galaxy.baseUrl, aud: CLIENT_ID })],
      ["a JWT with a non-RS256 alg header", () => jwt(claims(), { alg: "none" })],
    ];

    // RFC 6749 §5.1: a client ignores response parameters it does not use. This client uses only
    // the access token, so an id_token the library accepts changes nothing.
    it("is ignored when it passes the library's checks", async () => {
      galaxy = await start();
      const server = await discover(url());
      const pending = await server.startDeviceLogin();
      galaxy.approve(pending.userCode, {
        accessToken: TOKEN,
        tokenResponse: { id_token: jwt(claims()) },
      });
      const grant = await pending.waitForApproval();
      expect(grant.accessToken).toBe(TOKEN);
      expect(galaxy.requestsTo("/oauth/revoke")).toHaveLength(0);
      expect(galaxy.isTokenValid(TOKEN)).toBe(true);
    });

    it.each(cases)("%s is revoked with its refresh token, then refused", async (_what, idToken) => {
      galaxy = await start();
      const server = await discover(url());
      const pending = await server.startDeviceLogin();
      galaxy.approve(pending.userCode, {
        accessToken: TOKEN,
        tokenResponse: { id_token: idToken(), refresh_token: REFRESH },
      });
      const e = await authErrorOf(pending.waitForApproval());
      const revocations = galaxy.requestsTo("/oauth/revoke");
      expect(e).toBeInstanceOf(RefusedTokenError);
      expect(e.kind).toBe("protocol");
      expect(e.message).toContain("Both tokens were revoked and nothing was saved.");
      expect(revocations.map((r) => [r.form.token, r.form.token_type_hint])).toEqual(
        expect.arrayContaining([
          [TOKEN, "access_token"],
          [REFRESH, "refresh_token"],
        ]),
      );
      expect(revocations).toHaveLength(2);
      expect(galaxy.isTokenValid(TOKEN)).toBe(false);
      expect(e.cause).toBeUndefined();
      expectNoSecrets(e, [TOKEN, REFRESH, idToken(), ...galaxy.deviceCodes()]);
    });

    it("revokes the access token when there is no refresh token", async () => {
      galaxy = await start();
      const server = await discover(url());
      const pending = await server.startDeviceLogin();
      galaxy.approve(pending.userCode, {
        accessToken: TOKEN,
        tokenResponse: { id_token: "not-a-jwt" },
      });
      const e = await authErrorOf(pending.waitForApproval());
      expect(e).toBeInstanceOf(RefusedTokenError);
      expect(e.message).toContain("The token was revoked and nothing was saved.");
      expect(galaxy.requestsTo("/oauth/revoke")).toHaveLength(1);
      expect(galaxy.isTokenValid(TOKEN)).toBe(false);
      expectNoSecrets(e, [TOKEN, ...galaxy.deviceCodes()]);
    });
  });

  // RFC 6749 §5.1 token responses are JSON. One that is not has no token to find, so there is
  // nothing to revoke: the error is the protocol one, and carries none of the body.
  it("revokes nothing from a 2xx token response that is not JSON, and shows none of it", async () => {
    galaxy = await start();
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.setTokenOverride({ status: 200, body: `${TOKEN}&token_type=bearer` });
    const e = await authErrorOf(pending.waitForApproval());
    expect(e.kind).toBe("protocol");
    expect(e).not.toBeInstanceOf(RefusedTokenError);
    expect(galaxy.requestsTo("/oauth/revoke")).toHaveLength(0);
    expectNoSecrets(e, [TOKEN, TOKEN.slice(0, 10), ...galaxy.deviceCodes()]);
  });

  it("is not revoked when the response has no token to revoke", async () => {
    galaxy = await start();
    const server = await discover(url());
    const pending = await server.startDeviceLogin();
    galaxy.approve(pending.userCode, { tokenResponse: { access_token: "" } });
    const e = await authErrorOf(pending.waitForApproval());
    expect(e.kind).toBe("protocol");
    expect(galaxy.requestsTo("/oauth/revoke")).toHaveLength(0);
  });
});

describe("revoke and cancelling", () => {
  it("rethrows the caller's abort reason rather than reporting the network", async () => {
    const galaxy = await start();
    const server = await discover(galaxy.baseUrl as BaseUrl);
    const reason = new Error("ctrl-c");
    const ac = new AbortController();
    ac.abort(reason);
    await expect(server.revoke("fake-access-token-1", ac.signal)).rejects.toBe(reason);
  });
});

describe("plain http", () => {
  // A token would cross the network unencrypted. The spy shows that the refusal comes before any request.
  it("is refused to a non-loopback host without making a request", async () => {
    const fetchSpy = vi.fn<typeof fetch>();
    const e = await authErrorOf(
      discover("http://galaxy.example.org" as BaseUrl, { fetch: fetchSpy }),
    );
    expect(e.kind).toBe("insecure");
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});

describe("network and TLS errors name the fixes", () => {
  // The fix named for a private CA is to trust it. Turning verification off is never suggested: it
  // is the check that protects the token this connection is about to carry.
  it("a certificate failure names NODE_EXTRA_CA_CERTS and never suggests turning verification off", async () => {
    const cause = Object.assign(new Error("self-signed certificate in certificate chain"), {
      code: "SELF_SIGNED_CERT_IN_CHAIN",
    });
    const failing = (async () => {
      throw new TypeError("fetch failed", { cause });
    }) as unknown as typeof fetch;
    const e = await authErrorOf(
      discover("https://galaxy.example.org" as BaseUrl, { fetch: failing }),
    );
    expect(e.kind).toBe("network");
    expect(e.message).toContain("self-signed certificate");
    expect(e.message).toContain("NODE_EXTRA_CA_CERTS");
    expect(e.message).not.toContain("NODE_USE_ENV_PROXY");
    expect(e.message).not.toMatch(/NODE_TLS_REJECT_UNAUTHORIZED|insecure|--no-verify|disable/i);
  });
});

describe("server text in errors is sanitised", () => {
  // Server text reaches the person's terminal, and a terminal acts on escape sequences: this
  // response tries to retitle the window and clear the screen from inside an error message.
  it("strips terminal control characters from an OAuth error and its description", async () => {
    const galaxy = await start();
    galaxy.setDeviceAuthorizationOverride({
      status: 400,
      body: JSON.stringify({
        error: "bad\u001b]0;pwned\u0007thing",
        error_description: "line\r\nbreak \u001b[2J",
      }),
    });
    const server = await discover(galaxy.baseUrl as BaseUrl);
    const e = await authErrorOf(server.startDeviceLogin());
    expect(e.message).toContain("bad]0;pwnedthing");
    // eslint-disable-next-line no-control-regex -- the assertion is that no control character is left
    expect(e.message).not.toMatch(/[\u0000-\u001f\u007f-\u009f]/);
  });
});
