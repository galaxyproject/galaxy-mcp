/**
 * What a person and a script see: the lines, the summary, the exit code, `--json`, the command's
 * name in each fix, and that a failing check does not end the run.
 */
import { describe, expect, it, vi } from "vitest";
import { AuthError } from "../../src/auth/types";
import { formatFinding, formatSummary } from "../../src/doctor/run";
import type { Finding } from "../../src/doctor/types";
import { doctorHarness, fakeLogin, HOME } from "./harness";
import { HOST, NOW, at, galaxyFetch, refused, row, runJson, type Row } from "./helpers";

const stored = (over = {}) => [{ login: fakeLogin({ baseUrl: HOST, token: "tok-aaaaaaaa", ...over }), storage: "file" as const }];
const healthy = (o: Parameters<typeof doctorHarness>[0] = {}) =>
  doctorHarness({ now: () => NOW, stored: stored(), fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }), ...o });

describe("the lines", () => {
  const f = (over: Partial<Finding>): Finding => ({ id: "x", title: "Thing", status: "ok", summary: "fine", ...over });
  it("are one per check with a mark, and a Fix under a warning or a failure only", () => {
    expect(formatFinding(f({}))).toBe("✓ Thing: fine");
    expect(formatFinding(f({ status: "warn", summary: "meh", fix: "do this" }))).toBe("! Thing: meh\n  Fix: do this");
    expect(formatFinding(f({ status: "fail", summary: "bad", fix: "do that", detail: "more\nlines" }))).toBe("✗ Thing: bad\n  more\n  lines\n  Fix: do that");
    expect(formatFinding(f({ status: "skip", summary: "n/a", fix: "never shown" }))).toBe("- Thing: n/a");
  });
  it("end in a summary of the counts", () => {
    expect(formatSummary([f({}), f({ status: "warn" }), f({ status: "fail" }), f({ status: "fail" }), f({ status: "skip" })])).toBe("5 checks, 1 warning, 2 problems");
    expect(formatSummary([f({})])).toBe("1 check, 0 warnings, 0 problems");
  });
  it("go to stderr, stdout stays empty, and the summary is last", async () => {
    const h = healthy();
    expect(await h.run()).toBe(0);
    expect(h.cap.out).toBe("");
    const lines = h.cap.err.trimEnd().split("\n");
    expect(lines[0]).toMatch(/^✓ Node\.js: /);
    expect(lines.slice(-2)).toEqual(["", "6 checks, 0 warnings, 0 problems"]);
    expect(h.cap.err).toContain("✓ Login: logged in as ann");
  });
});

describe("the marks", () => {
  const failing = (o = {}) =>
    healthy({ stored: stored({ expiresAt: at(2 * 3_600_000) }), fetch: async () => { throw refused(); }, ...o });
  it("are coloured on a terminal, and nothing else is", async () => {
    const h = failing({ tty: true });
    await h.run();
    expect(h.cap.err).toMatch(/^\x1b\[32m✓\x1b\[39m Node\.js: /);
    expect(h.cap.err).toContain("\n\x1b[33m!\x1b[39m Stored logins: ");
    expect(h.cap.err).toContain("\n\x1b[31m✗\x1b[39m Galaxy: ");
    const plain = failing();
    await plain.run();
    expect(h.cap.err.replace(/\x1b\[3[1239]m(?=[✓!✗ ])/g, "")).toBe(plain.cap.err);
  });
  it("are plain in a pipe, with NO_COLOR and in --json", async () => {
    for (const h of [failing(), failing({ tty: true, env: { NO_COLOR: "1" } })]) {
      await h.run();
      expect(h.cap.err).toContain("✗ Galaxy: ");
      expect(h.all()).not.toContain("\x1b");
    }
    const h = failing({ tty: true });
    await h.run({ json: true });
    expect(h.all()).not.toContain("\x1b");
  });
});

describe("a narrow terminal", () => {
  it("wraps the lines under their marks, and keeps each fix's command whole", async () => {
    const spaced = `${HOME}/My Config/gxy`;
    const info = { isFile: true, isDirectory: false, isSymlink: false, uid: 1000 };
    const h = healthy({
      tty: true,
      env: { NO_COLOR: "1" },
      inspect: {
        [spaced]: { ...info, isFile: false, isDirectory: true, mode: 0o777 },
        [`${spaced}/hosts.yml`]: { ...info, mode: 0o666 },
      },
    });
    h.deps.configDir = spaced;
    h.cap.stderr.columns = 40;
    expect(await h.run()).toBe(1);
    const lines = h.cap.err.trimEnd().split("\n");
    expect(h.cap.err).toContain(
      "chmod 600 ~/'My Config/gxy/hosts.yml'  # after checking nobody else has changed it\n",
    );
    expect(h.cap.err).toContain("chmod 700 ~/'My Config/gxy'\n");
    // Only a command or a single word, such as an address, may be longer than the terminal.
    const breakable = lines.filter((l) => !/chmod|gxy auth/.test(l) && /\S \S/.test(l.replace(/^[✓!✗-] /, "")));
    expect(breakable.length).toBeGreaterThan(5);
    for (const line of breakable) expect(line.length, line).toBeLessThanOrEqual(40);
    for (const line of lines.slice(0, -2)) expect(line).toMatch(/^(?:[✓!✗-] | {2})\S| {3}/);
  });
});

describe("the exit code", () => {
  it("is 0 when everything passes", async () => {
    expect(await healthy().run()).toBe(0);
  });
  it("is 0 with warnings only (a login expiring within a day)", async () => {
    const h = healthy({ stored: stored({ expiresAt: at(2 * 3_600_000) }) });
    expect(await h.run()).toBe(0);
    expect(h.cap.err).toContain("! Stored logins:");
    expect(h.cap.err).toContain("  Fix: gxy auth login --host");
    expect(h.cap.err).toMatch(/1 warning, 0 problems/);
  });
  it("is 1 when any check fails", async () => {
    const h = healthy({ fetch: async () => { throw refused(); } });
    expect(await h.run()).toBe(1);
    expect(h.cap.err).toContain("✗ Galaxy:");
    expect(h.cap.err).toMatch(/0 warnings, 1 problem$/m);
  });
  it("is the same with --json", async () => {
    expect((await runJson(healthy())).code).toBe(0);
    expect((await runJson(healthy({ fetch: async () => { throw refused(); } }))).code).toBe(1);
  });
  it("is 130 on Ctrl-C", async () => {
    const h = healthy();
    const ac = new AbortController();
    ac.abort();
    expect(await h.run({ signal: ac.signal })).toBe(130);
    expect(h.cap.err).toContain("Cancelled.");
  });
  it("lets one failing check leave the others to run, and turns a crash into a failure", async () => {
    const h = healthy();
    vi.spyOn(h.store, "list").mockRejectedValue(new Error("boom"));
    const { rows, code } = await runJson(h);
    expect(code).toBe(1);
    expect(row(rows, "logins").status).toBe("fail");
    expect(row(rows, "node").status).toBe("ok");
    // The login the configuration needs could not be read, but the Galaxy is still asked.
    expect(row(rows, "reach").status).toBe("skip");
  });
});

describe("--json", () => {
  it("is a stable array of {id, status, summary, detail?, fix?} on stdout, and only that", async () => {
    const h = healthy({ env: { GXY_NO_KEYRING: "1" }, stored: stored({ expiresAt: at(3_600_000) }) });
    const { rows } = await runJson(h);
    expect(rows.map((r) => r.id)).toEqual(["node", "config", "logins", "reach", "clock", "login"]);
    for (const r of rows) {
      expect(Object.keys(r).every((k) => ["id", "status", "summary", "detail", "fix"].includes(k))).toBe(true);
      expect(["ok", "warn", "fail", "skip"]).toContain(r.status);
      expect(typeof r.summary).toBe("string");
    }
    expect(row(rows, "logins")).toMatchObject({ status: "warn", fix: expect.any(String), detail: expect.any(String) });
    expect(h.cap.out.endsWith("\n")).toBe(true);
    // No check lines on stderr in this mode.
    expect(h.cap.err).not.toMatch(/^[✓!✗-] /m);
  });
  it("keeps one id per check, and suffixes the Galaxy's host when there are several to check", async () => {
    const h = doctorHarness({
      now: () => NOW,
      stored: [...stored(), { login: fakeLogin({ baseUrl: "https://other.example.org" as never, token: "tok-bbbbbbbb" }), storage: "file" as const }],
      fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann", "tok-bbbbbbbb": "bob" } }),
    });
    const ids = (await runJson(h)).rows.map((r: Row) => r.id);
    expect(ids).toEqual(["node", "config", "logins", "reach:dev.galaxy.example.org", "clock:dev.galaxy.example.org", "login:dev.galaxy.example.org", "reach:other.example.org", "clock:other.example.org", "login:other.example.org"]);
  });
});

describe("the command's name", () => {
  it.each(["gxy", "galaxy-cli"])("is %s in every fix, never the other", async (name) => {
    const other = name === "gxy" ? "galaxy-cli" : "gxy";
    // Every kind of fix that names a command: expired, expiring, none configured, rejected, ambiguous.
    const runs = [
      doctorHarness({ commandName: name, now: () => NOW, stored: stored({ expiresAt: at(-3_600_000) }), fetch: galaxyFetch() }),
      doctorHarness({ commandName: name, now: () => NOW, stored: stored({ expiresAt: at(3_600_000) }), fetch: galaxyFetch({ users: {} }) }),
      doctorHarness({ commandName: name }),
      doctorHarness({ commandName: name, env: { GALAXY_URL: HOST, GALAXY_API_KEY: "bad-key-12345678" }, globals: { apiKey: "bad-key-12345678" }, stored: stored(), fetch: galaxyFetch() }),
    ];
    let said = "";
    for (const h of runs) {
      await h.run();
      said += h.cap.err;
    }
    expect(said).toContain(`${name} auth login`);
    expect(said).not.toMatch(new RegExp(`\\b${other} (auth|doctor)`));
  });
});
