/**
 * With `GXY_DEBUG` on, no secret appears in anything `gxy auth` writes, in any scenario the fake
 * Galaxy can stage. The real wiring (`createAuthDeps`: the real store over a temp `hosts.yml`, the
 * real `discover` and `whoami`, over HTTP to the fake) runs each scenario, and the secrets are
 * generated: the access token, the refresh token and the pasted key are random strings with the
 * characters that change how a value is encoded (`+ / = .`), so their base64 and URL-encoded
 * forms differ from the plain one and are searched for as well.
 *
 * Each scenario runs twice, with the debug trace on and off, which also shows what the trace must
 * not do: change stdout, or change stderr apart from its own lines.
 */
import fc from "fast-check";
import { mkdtemp, rm } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { describe, expect, it } from "vitest";
import { loginCommand } from "../../src/auth/commands/login";
import { logoutCommand } from "../../src/auth/commands/logout";
import { statusCommand } from "../../src/auth/commands/status";
import { tokenCommand } from "../../src/auth/commands/token";
import { createAuthDeps } from "../../src/auth/deps";
import type { AuthDeps } from "../../src/auth/types";
import {
  startFakeGalaxy,
  type Approval,
  type FakeGalaxy,
  type FakeGalaxyOptions,
} from "../support/fake-galaxy";
import { Capture } from "./harness";

interface Secrets {
  access: string;
  refresh: string;
  pasted: string;
}

interface Step {
  name: string;
  code: number;
  out: string;
  err: string;
  /** The command's job is to print the access token on stdout (`token`). */
  handsOutToken: boolean;
  /** Run with the global `--format json`: stdout must parse. */
  json: boolean;
}

interface Transcript {
  steps: Step[];
  /** Everything that is secret by the end of the run, including what the fake Galaxy issued. */
  secrets: string[];
  /** Where the temp config dir and the Galaxy were, to make two runs comparable. */
  places: { dir: string; baseUrl: string };
  /** How many requests the fake Galaxy received at each path suffix we count. */
  tokenPolls: number;
}

interface Ctx {
  galaxy: FakeGalaxy;
  s: Secrets;
  /** Run one command through the real wiring and keep what it wrote. */
  command(
    name: string,
    run: (deps: AuthDeps) => Promise<number>,
    opts?: { stdin?: string; handsOutToken?: boolean; json?: boolean },
  ): Promise<void>;
  /** Answer the next device login the way a person would: approve, deny, or let it expire. */
  answer(how: Approval | "deny" | "expire", afterMs?: number): void;
  login(opts?: { withToken?: boolean; stdin?: string; json?: boolean }): Promise<void>;
  status(opts?: { timeoutMs?: number }): Promise<void>;
  token(): Promise<void>;
  logout(opts?: { json?: boolean }): Promise<void>;
}

interface Scenario {
  name: string;
  galaxy?: FakeGalaxyOptions;
  requestTimeoutMs?: number;
  /** How many generated sets of secrets; fewer for a scenario that waits in real time. */
  runs?: number;
  run(c: Ctx): Promise<void>;
}

/** The approval that issues the generated tokens, with a refresh token in the response. */
const issuing = (s: Secrets, more: Approval = {}): Approval => ({
  accessToken: s.access,
  scopes: ["read"],
  expiresIn: 3600,
  tokenResponse: { refresh_token: s.refresh },
  ...more,
});

const scenarios: Scenario[] = [
  {
    name: "an approved login, then status, token and logout (which revokes)",
    async run(c) {
      c.answer(issuing(c.s));
      await c.login();
      await c.status();
      await c.token();
      await c.logout();
    },
  },
  {
    name: "an approval that takes a while, so the polls get authorization_pending",
    async run(c) {
      c.answer(issuing(c.s), 80);
      await c.login();
    },
  },
  {
    name: "--format json: an approved login, then logout (which revokes)",
    async run(c) {
      c.answer(issuing(c.s));
      await c.login({ json: true });
      await c.logout({ json: true });
    },
  },
  {
    name: "--format json: a denied login, --with-token with a refused key, and logout with nothing stored",
    async run(c) {
      c.answer("deny");
      await c.login({ json: true });
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n`, json: true });
      await c.logout({ json: true });
    },
  },
  {
    name: "--format json: --with-token with a good key, then logout",
    async run(c) {
      c.galaxy.issueToken({ accessToken: c.s.pasted });
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n`, json: true });
      await c.logout({ json: true });
    },
  },
  {
    name: "a denied login",
    async run(c) {
      c.answer("deny");
      await c.login();
    },
  },
  {
    name: "a login whose code expires",
    async run(c) {
      c.answer("expire");
      await c.login();
    },
  },
  {
    name: "a login whose polls get 503 twice first",
    async run(c) {
      c.galaxy.failTokenPolls(2, { status: 503, headers: { "retry-after": "0" } });
      c.answer(issuing(c.s));
      await c.login();
    },
  },
  {
    name: "a login whose polls get a connection reset first",
    async run(c) {
      c.galaxy.failTokenPolls(1, { reset: true });
      c.answer(issuing(c.s));
      await c.login();
    },
  },
  {
    name: "a login whose first poll times out",
    requestTimeoutMs: 300,
    async run(c) {
      c.galaxy.failTokenPolls(1, { hang: true });
      c.answer(issuing(c.s));
      await c.login();
    },
  },
  {
    name: "a login told to slow down",
    runs: 1,
    async run(c) {
      c.galaxy.slowDown(1);
      c.answer(issuing(c.s));
      await c.login();
    },
  },
  {
    name: "a token with expires_in 0, which is refused and revoked",
    async run(c) {
      c.answer(issuing(c.s, { tokenResponse: { expires_in: 0, refresh_token: c.s.refresh } }));
      await c.login();
      await c.status();
    },
  },
  {
    name: "a token response with a bad id_token, which is refused and revoked",
    async run(c) {
      c.answer(
        issuing(c.s, {
          tokenResponse: { id_token: "header.payload.signature", refresh_token: c.s.refresh },
        }),
      );
      await c.login();
    },
  },
  {
    name: "a refused token whose revocation fails",
    async run(c) {
      c.galaxy.setRedirect("/oauth/revoke", "/elsewhere", 302);
      c.answer(issuing(c.s, { tokenResponse: { token_type: "mac", refresh_token: c.s.refresh } }));
      await c.login();
    },
  },
  {
    name: "a refused token from a Galaxy with no revocation endpoint",
    async run(c) {
      c.galaxy.setRevocationEndpoint(false);
      c.answer(issuing(c.s, { tokenResponse: { token_type: "mac", refresh_token: c.s.refresh } }));
      await c.login();
    },
  },
  {
    name: "--with-token with a key Galaxy accepts, then status, token and logout",
    async run(c) {
      c.galaxy.issueToken({ accessToken: c.s.pasted });
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n` });
      await c.status();
      await c.token();
      await c.logout();
    },
  },
  {
    name: "--with-token with a key Galaxy refuses",
    async run(c) {
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n` });
      await c.status();
    },
  },
  {
    name: "--with-token with a key Galaxy answers 403 for",
    async run(c) {
      c.galaxy.setInvalidKeyResponse("forbidden");
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n` });
    },
  },
  {
    name: "--with-token to something that is not a Galaxy",
    async run(c) {
      c.galaxy.setVersionMode("html");
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n` });
      c.galaxy.setVersionMode("redirect");
      await c.login({ withToken: true, stdin: `${c.s.pasted}\n` });
    },
  },
  {
    name: "status, token and logout with nothing stored",
    async run(c) {
      await c.status();
      await c.token();
      await c.logout();
    },
  },
  {
    name: "status when Galaxy turns the token away, answers 500 or never answers",
    async run(c) {
      c.answer(issuing(c.s));
      await c.login();
      c.galaxy.setInvalidKeyResponse("forbidden");
      c.galaxy.setUsersCurrentStatus(403);
      await c.status();
      c.galaxy.setUsersCurrentStatus(500);
      await c.status();
      c.galaxy.setUsersCurrentStatus(null);
      c.galaxy.hangUsersCurrent(true);
      await c.status({ timeoutMs: 300 });
    },
  },
  {
    name: "logout when the revocation fails, and when Galaxy has no revocation endpoint",
    async run(c) {
      c.answer(issuing(c.s));
      await c.login();
      c.galaxy.setRedirect("/oauth/revoke", "/elsewhere", 302);
      await c.logout();
      c.answer(issuing(c.s, { accessToken: `${c.s.access}-2` }));
      await c.login();
      c.galaxy.setRedirect("/oauth/revoke", null);
      c.galaxy.setRevocationEndpoint(false);
      await c.logout();
    },
  },
  {
    name: "a Galaxy with no OAuth metadata, broken metadata, or metadata for another issuer",
    async run(c) {
      for (const mode of [
        "not-found",
        "not-json",
        "malformed",
        "unavailable",
        "wrong-issuer",
      ] as const) {
        c.galaxy.setMetadataMode(mode);
        await c.login();
      }
      c.galaxy.setMetadataMode("ok");
      c.galaxy.setDeviceFlow(false);
      await c.login();
    },
  },
  {
    name: "metadata that sends the token endpoint to another origin",
    async run(c) {
      c.galaxy.setMetadataOverrides({ token_endpoint: "https://evil.example/oauth/token" });
      await c.login();
    },
  },
  {
    name: "a device authorization that answers garbage or an approval page elsewhere",
    async run(c) {
      c.galaxy.setDeviceAuthorizationOverride({
        status: 200,
        body: `{"device_code": "${c.s.refresh}`,
      });
      await c.login();
      c.galaxy.setDeviceAuthorizationOverride({
        status: 200,
        body: JSON.stringify({
          device_code: c.s.refresh,
          user_code: "AAAA-BBBB",
          verification_uri: "https://evil.example/device",
          expires_in: 600,
          interval: 1,
        }),
      });
      await c.login();
    },
  },
  {
    name: "a token endpoint that answers a body starting with a secret",
    async run(c) {
      c.galaxy.setTokenOverride({ status: 200, body: `${c.s.access} is not json` });
      await c.login();
    },
  },
  {
    name: "a Galaxy under a path prefix",
    galaxy: { pathPrefix: "/galaxy" },
    async run(c) {
      c.answer(issuing(c.s));
      await c.login();
      await c.status();
      await c.logout();
    },
  },
];

/** The base64 and URL-encoded forms of a secret, worked out here and not by the code under test. */
function formsOf(secret: string): string[] {
  const std = Buffer.from(secret).toString("base64");
  return [
    secret,
    encodeURIComponent(secret),
    new URLSearchParams({ k: secret }).toString().slice(2),
    JSON.stringify(secret).slice(1, -1),
    std,
    std.replace(/=+$/, ""),
    Buffer.from(secret).toString("base64url"),
    Buffer.from(`user:${secret}`).toString("base64").slice(8, 24),
    Buffer.from(`${secret}`).toString("hex"),
  ];
}

/** The forms of the secrets found in `text`, for a failure that says which one leaked and where. */
function leaksIn(text: string, secrets: string[]): string[] {
  return secrets.flatMap((s) => formsOf(s).filter((f) => f.length >= 8 && text.includes(f)));
}

/** Run one scenario against a fresh fake Galaxy and a fresh config directory. */
async function play(
  scenario: Scenario,
  s: Secrets,
  debug: string | undefined,
): Promise<Transcript> {
  const galaxy = await startFakeGalaxy({ interval: 0.01, ...scenario.galaxy });
  // Under the home directory (the tests' own, see safe-env.ts), so that paths show as `~/…`.
  const dir = await mkdtemp(join(homedir(), "gxy-debug-"));
  const steps: Step[] = [];
  const responders: NodeJS.Timeout[] = [];
  const env = {
    GXY_CONFIG_DIR: join(dir, "cfg"),
    GXY_NO_KEYRING: "1",
    ...(debug === undefined ? {} : { GXY_DEBUG: debug }),
  };
  const ctx: Ctx = {
    galaxy,
    s,
    async command(name, run, opts = {}) {
      const cap = new Capture();
      const stdin = new PassThrough();
      if (opts.stdin !== undefined) stdin.end(opts.stdin);
      const deps = createAuthDeps("gxy", () => ({ format: opts.json ? "json" : undefined }), {
        env,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: cap.stdout,
        stderr: cap.stderr,
        oauth: { minIntervalMs: 0, requestTimeoutMs: scenario.requestTimeoutMs ?? 2000 },
      });
      const code = await run(deps);
      steps.push({
        name,
        code,
        out: cap.out,
        err: cap.err,
        handsOutToken: opts.handsOutToken ?? false,
        json: opts.json ?? false,
      });
    },
    answer(how, afterMs = 0) {
      // The code is shown when the login has asked for it; whoever is at the approval page answers then.
      const timer = setInterval(() => {
        const [code] = galaxy.pendingCodes();
        if (code === undefined) return;
        clearInterval(timer);
        setTimeout(() => {
          if (how === "deny") galaxy.deny(code);
          else if (how === "expire") galaxy.expire(code);
          else galaxy.approve(code, how);
        }, afterMs);
      }, 5);
      responders.push(timer);
    },
    login: (o = {}) =>
      ctx.command(
        o.withToken ? "login --with-token" : "login",
        (deps) =>
          loginCommand({ host: galaxy.baseUrl, browser: false, withToken: o.withToken }, deps),
        { stdin: o.stdin, json: o.json },
      ),
    status: (o = {}) =>
      ctx.command("status", (deps) =>
        statusCommand({ host: galaxy.baseUrl, timeoutMs: o.timeoutMs }, deps),
      ),
    token: () =>
      ctx.command("token", (deps) => tokenCommand({ host: galaxy.baseUrl }, deps), {
        handsOutToken: true,
      }),
    logout: (o = {}) =>
      ctx.command("logout", (deps) => logoutCommand({ host: galaxy.baseUrl }, deps), {
        json: o.json,
      }),
  };
  try {
    await scenario.run(ctx);
    return {
      steps,
      secrets: [s.access, s.refresh, s.pasted, ...galaxy.deviceCodes(), ...galaxy.issuedTokens()],
      places: { dir, baseUrl: galaxy.baseUrl },
      tokenPolls: galaxy.requestsTo("/oauth/token").length,
    };
  } finally {
    for (const t of responders) clearInterval(t);
    await galaxy.close();
    await rm(dir, { recursive: true, force: true });
  }
}

/** No secret in any stderr, and none in a stdout that is not `token`'s. */
function expectClean(t: Transcript): void {
  for (const step of t.steps) {
    expect(leaksIn(step.err, t.secrets), `${step.name} stderr`).toEqual([]);
    if (!step.handsOutToken)
      expect(leaksIn(step.out, t.secrets), `${step.name} stdout`).toEqual([]);
  }
}

/** Every non-empty line of stdout is a JSON value (a whole-document value is one line too). */
function expectJson(out: string, what: string, succeeded: boolean): void {
  // A failure prints its error on stderr and leaves stdout empty.
  if (succeeded) expect(out.trim(), `${what} is not empty`).not.toBe("");
  expect(out, `${what} has no trace`).not.toContain("[debug ");
  try {
    JSON.parse(out);
  } catch {
    for (const line of out.split("\n").filter(Boolean)) {
      expect(() => JSON.parse(line), `${what}: ${line}`).not.toThrow();
    }
  }
}

/** A path under the home directory as the trace shows it. */
const tilde = (path: string) => `~${path.slice(homedir().length)}`;

const DEBUG_LINE = /^\[debug \+\d+ms\] [a-z]+: .*$/;

/** stderr without the trace's own lines, and with this run's port and directory made generic. */
function withoutTrace(text: string, places: Transcript["places"]): string {
  return (
    text
      .split("\n")
      .filter((line) => !line.startsWith("[debug "))
      .join("\n")
      .replaceAll(places.baseUrl, "BASE")
      .replaceAll(new URL(places.baseUrl).host, "HOST")
      .replaceAll(places.dir, "DIR")
      .replaceAll(tilde(places.dir), "DIR")
      // What the clock decides: the countdown, and the expiry to the minute.
      .replace(/expires in \d+:\d\d/g, "expires in M:SS")
      .replace(/"expires_at":"[^"]+"/g, '"expires_at":"WHEN"')
      .replace(/expires \d{4}-\d\d-\d\d \d\d:\d\d UTC/g, "expires WHEN")
  );
}

const secretsArb = fc
  .uniqueArray(fc.stringMatching(/^[A-Za-z0-9_+/=.~-]{24,40}$/), { minLength: 3, maxLength: 3 })
  .map(([access, refresh, pasted]) => ({ access: access!, refresh: refresh!, pasted: pasted! }));

describe("with GXY_DEBUG=1, no scenario writes a secret", () => {
  it.each(scenarios.map((s) => [s.name, s] as const))(
    "%s",
    async (_name, scenario) => {
      await fc.assert(
        fc.asyncProperty(secretsArb, async (s) => {
          const on = await play(scenario, s, "1");
          const off = await play(scenario, s, undefined);
          expect(on.steps.map((x) => x.name)).toEqual(off.steps.map((x) => x.name));
          on.steps.forEach((step, i) => {
            const was = off.steps[i]!;
            const where = `${step.name} (#${i})`;
            // No secret, or any form of one, anywhere it was not asked for.
            expect(leaksIn(step.err, on.secrets), `${where} stderr`).toEqual([]);
            if (!step.handsOutToken) {
              expect(leaksIn(step.out, on.secrets), `${where} stdout`).toEqual([]);
            }
            // `--format json` stdout is JSON and nothing else, trace or no trace.
            if (step.json) expectJson(step.out, `${where} stdout`, step.code === 0);
            // The trace is on stderr and only there: stdout and the exit code are what they are without it,
            // and so is the rest of stderr.
            expect(withoutTrace(step.out, on.places), `${where} stdout`).toBe(
              withoutTrace(was.out, off.places),
            );
            expect(step.code, `${where} exit code`).toBe(was.code);
            expect(withoutTrace(step.err, on.places), `${where} stderr minus the trace`).toBe(
              withoutTrace(was.err, off.places),
            );
            // The trace is there (so the check above is not about nothing) and every line has the format.
            const trace = step.err.split("\n").filter((l) => l.startsWith("[debug "));
            expect(trace.length, `${where} has a trace`).toBeGreaterThan(1);
            for (const line of trace) expect(line).toMatch(DEBUG_LINE);
            expect(trace.join("\n"), `${where} trace shows no home directory`).not.toContain(
              homedir(),
            );
            expect(was.err, `${where} without GXY_DEBUG`).not.toContain("[debug ");
          });
        }),
        { seed: 20260707, numRuns: scenario.runs ?? 4 },
      );
    },
    60_000,
  );
});

describe("stdout with GXY_DEBUG=1", () => {
  it("is only the token for `auth token`, and the trace is on stderr", async () => {
    const s = {
      access: "tok/en+with=chars.0123456789abcdef",
      refresh: "r".repeat(30),
      pasted: "p".repeat(30),
    };
    const t = await play(scenarios[0]!, s, "1");
    const token = t.steps.find((x) => x.name === "token")!;
    expect(token.out).toBe(`${s.access}\n`);
    expect(token.err).toMatch(/^\[debug \+\d+ms\] start: /);
    expect(token.err).toContain("store: get");
    expect(token.err).not.toContain(s.access);
  });
});

describe("with GXY_DEBUG unset, empty, 0 or false", () => {
  const s = { access: "a".repeat(30), refresh: "r".repeat(30), pasted: "p".repeat(30) };
  const lively = scenarios.filter((x) =>
    /^(an approved login|a login whose polls get 503)/.test(x.name),
  );

  it.each(lively.map((x) => [x.name, x] as const))(
    "%s: the output is byte for byte what it is without the feature",
    async (_name, scenario) => {
      const baseline = await play(scenario, s, undefined);
      for (const value of ["", "0", "false", "FALSE"]) {
        const run = await play(scenario, s, value);
        for (const [i, step] of run.steps.entries()) {
          const was = baseline.steps[i]!;
          expect(
            withoutTrace(step.out, run.places),
            `${step.name} stdout, GXY_DEBUG=${JSON.stringify(value)}`,
          ).toBe(withoutTrace(was.out, baseline.places));
          expect(step.code).toBe(was.code);
          expect(step.err).not.toContain("[debug ");
          expect(withoutTrace(step.err, run.places)).toBe(withoutTrace(was.err, baseline.places));
        }
      }
    },
    30_000,
  );
});

describe("the trace of an approved login and of a 503 retry", () => {
  const s = {
    access: "access-token-AAAA+/=1234567890",
    refresh: "refresh-token-BBBB+/=1234567890",
    pasted: "pasted-key-CCCC+/=1234567890",
  };
  /** The trace of a run, with the times taken out so it can be compared and shown. */
  const traceOf = (t: Transcript, step: string) =>
    t.steps
      .find((x) => x.name === step)!
      .err.split("\n")
      .filter((l) => l.startsWith("[debug "))
      .map((l) =>
        l
          .replace(/^\[debug \+\d+ms\] /, "")
          .replace(/\(\d+ ms\)/g, "(N ms)")
          .replaceAll(t.places.baseUrl, "BASE")
          .replaceAll(t.places.dir, "DIR")
          .replaceAll(tilde(t.places.dir), "DIR")
          .replace(/node v[\d.]+, [a-z0-9]+\/[a-z0-9_]+/, "node V, OS/ARCH"),
      );

  it("shows the discovery, the poll interval and outcomes, the backend and the files", async () => {
    const t = await play(scenarios[0]!, s, "1");
    const trace = traceOf(t, "login");
    // The same, as the lines that matter, in order.
    const wanted = [
      /^oauth: discovered issuer /,
      /^http: POST BASE\/oauth\/device_authorization \(form fields: client_id\b/,
      /^oauth: device code issued, expires in 600 s, server interval 0\.01 s$/,
      /^oauth: polling every 10 ms \(floor 0 ms\)$/,
      /^oauth: poll: token issued, expires_in 3600, refresh token present$/,
      /^http: GET BASE\/api\/users\/current -> 200, content-type=application\/json/,
      /^whoami: BASE -> accepted \(N ms\)$/,
      /^file: write DIR\/cfg\/hosts\.yml -> ok \(N ms\)$/,
      /^store: put BASE \(device login\) -> stored in the file; warning: GXY_NO_KEYRING is set; token saved in plain text at DIR\/cfg\/hosts\.yml/,
    ];
    let from = 0;
    for (const re of wanted) {
      const at = trace.findIndex((l, i) => i >= from && re.test(l));
      expect(at, `${String(re)} in\n${trace.join("\n")}`).toBeGreaterThanOrEqual(0);
      from = at + 1;
    }
    // The poll's form names its fields and nothing else.
    expect(trace.some((l) => /POST BASE\/oauth\/token \(form fields: .*device_code/.test(l))).toBe(
      true,
    );
    expectClean(t);
  });

  it("shows authorization_pending while the person has not approved yet", async () => {
    const scenario = scenarios.find((x) => x.name.includes("takes a while"))!;
    const trace = traceOf(await play(scenario, s, "1"), "login");
    expect(trace).toContain("oauth: poll: error=authorization_pending (HTTP 400)");
    expect(trace).toContain("oauth: next poll in 10 ms");
  });

  it("shows a 503 retry as the poll's outcome, the failure count and the backoff", async () => {
    const scenario = scenarios.find((x) => x.name.includes("503 twice"))!;
    const t = await play(scenario, s, "1");
    const trace = traceOf(t, "login");
    expect(trace.filter((l) => l.startsWith("oauth: poll: HTTP 503"))).toHaveLength(2);
    expect(trace).toContainEqual(
      expect.stringMatching(
        /^oauth: transient failure 1 of 10 \(HTTP 503\); server asked for at least 0 ms, next poll in \d+ ms$/,
      ),
    );
    expect(trace).toContainEqual(
      expect.stringMatching(/^oauth: transient failure 2 of 10 \(HTTP 503\)/),
    );
    expect(trace).toContainEqual(
      expect.stringMatching(
        /^http: POST BASE\/oauth\/token -> 503, content-type=text\/html, content-length=unknown, retry-after=0 \(N ms\)$/,
      ),
    );
    expect(trace).toContainEqual(
      "oauth: poll: token issued, expires_in 3600, refresh token present",
    );
    expectClean(t);
  });

  it("keeps the retry lines of the messages and traces every poll they watch", async () => {
    const scenario = scenarios.find((x) => x.name.includes("503 twice"))!;
    const t = await play(scenario, s, "1");
    const step = t.steps.find((x) => x.name === "login")!;
    const user = withoutTrace(step.err, t.places);
    expect(user).toMatch(/! BASE answered 503; trying again in [\d.]+ s \(1 of 10\)\./);
    expect(user).toMatch(/! BASE answered 503; trying again in [\d.]+ s \(2 of 10\)\./);
    // Each retry line is the user's own and carries no trace prefix; the trace saw every poll the retries covered.
    const polls = traceOf(t, "login").filter((l) => /^http: POST BASE\/oauth\/token -> /.test(l));
    expect(polls).toHaveLength(t.tokenPolls);
    expect(polls).toHaveLength(3);
    // On stderr, the retry line and the trace line for the failed poll are whole lines of their own.
    for (const line of step.err.split("\n")) {
      if (line.includes("trying again in")) expect(line).not.toContain("[debug ");
    }
  });

  it("shows slow_down and a refusal, and the error kind", { timeout: 30_000 }, async () => {
    const slow = await play(
      scenarios.find((x) => x.name.includes("slow down"))!,
      s,
      "1",
    );
    const trace = traceOf(slow, "login");
    expect(trace.filter((l) => l === "oauth: poll: error=slow_down (HTTP 400)")).toHaveLength(1);
    // Five seconds more, as RFC 8628 says, on the server's 10 ms.
    expect(trace).toContain("oauth: next poll in 5010 ms");

    const refused = await play(
      scenarios.find((x) => x.name.includes("expires_in 0"))!,
      s,
      "1",
    );
    const rtrace = traceOf(refused, "login");
    expect(rtrace.some((l) => l.startsWith("oauth: refusing the issued token: "))).toBe(true);
    expect(rtrace.at(-1)).toBe("error: RefusedTokenError kind=protocol");
  });
});
