/**
 * Each check on its own, in process: its pass, warn and fail paths, its time limit, and what it
 * says to do. Everything it touches is injected (harness.ts), so none of this needs a network, a
 * keyring or a clock.
 */
import { describe, expect, it, vi } from "vitest";
import { KEYCHAIN_ADVICE, KeyringUnavailableError } from "../../src/auth/keyring-store";
import { AuthError } from "../../src/auth/types";
import { resolveConnection, describeKeySource } from "../../src/config";
import { doctorHarness, fakeLogin, HOME, CONFIG_DIR, versionResponse } from "./harness";
import { HOST, NOW, OTHER, at, galaxyFetch, hang, refused, row, runJson, tlsError } from "./helpers";

const login = (over = {}, storage: "keyring" | "file" = "keyring") => ({ login: fakeLogin({ baseUrl: HOST, ...over }), storage });
const HOUR = 3_600_000;
type HO = NonNullable<Parameters<typeof doctorHarness>[0]>;

describe("Node", () => {
  const run = async (version: string) => row((await runJson(doctorHarness({ node: { version, platform: "linux", arch: "arm64" } }))).rows, "node");
  it.each(["v22.19.0", "v22.20.3", "v24.1.0", "v23.0.0"])("passes on %s and reports the platform", async (v) => {
    const r = await run(v);
    expect(r.status).toBe("ok");
    expect(r.summary).toContain("linux arm64");
    expect(r.summary).toContain(v);
  });
  it.each(["v22.18.9", "v20.11.0", "v18.0.0"])("fails on %s, saying what to install", async (v) => {
    const r = await run(v);
    expect(r.status).toBe("fail");
    expect(r.summary).toContain(">=22.19");
    expect(r.fix).toContain("22.19");
  });
});

describe("Configuration", () => {
  const config = async (o: Parameters<typeof doctorHarness>[0]) => {
    const h = doctorHarness({ fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }), ...o });
    return { h, ...(await runJson(h)) };
  };

  it("names the Galaxy and the key, and where each came from, in config.ts's order", async () => {
    const profiles = { p1: { galaxy_url: "https://prof.example.org", galaxy_user_key: "profile-key-1234" } };
    const cases: [string, Parameters<typeof doctorHarness>[0], RegExp][] = [
      ["flag", { globals: { url: "https://flag.example.org", apiKey: "flag-key-12345678" } }, /flag\.example\.org \(from --url\); key from --api-key/],
      ["profile", { globals: { profile: "p1" }, profiles }, /prof\.example\.org \(from --profile p1\); key from --profile p1/],
      ["env", { env: { GALAXY_URL: "https://env.example.org", GALAXY_API_KEY: "env-key-12345678" } }, /env\.example\.org \(from GALAXY_URL\); key from GALAXY_API_KEY/],
      ["dotenv", { dotenv: { GALAXY_URL: "https://dot.example.org", GALAXY_API_KEY: "dot-key-12345678" } }, /dot\.example\.org \(from \.env\); key from \.env/],
      ["stored", { stored: [login({ token: "tok-aaaaaaaa" })] }, /dev\.galaxy\.example\.org \(from the only stored login\); key from stored login/],
    ];
    for (const [, o, expected] of cases) {
      const { rows } = await config(o);
      expect(row(rows, "config").status).toBe("ok");
      expect(row(rows, "config").summary).toMatch(expected);
    }
  });

  // Not a copy of the rule: the answer is compared with the one `resolveConnection` itself gives.
  it("agrees with resolveConnection on which key is used", async () => {
    const scenarios: HO[] = [
      { env: { GALAXY_URL: "https://env.example.org", GALAXY_API_KEY: "env-key-12345678" }, stored: [login({ baseUrl: normalise("https://env.example.org"), token: "tok-aaaaaaaa" })] },
      { dotenv: { GALAXY_URL: "https://dot.example.org", GALAXY_API_KEY: "dot-key-12345678" }, stored: [login({ token: "tok-aaaaaaaa" })] },
      { globals: { url: "https://dev.galaxy.example.org" }, stored: [login({ token: "tok-aaaaaaaa" }), login({ baseUrl: OTHER, token: "tok-bbbbbbbb" })] },
    ];
    for (const s of scenarios) {
      const h = doctorHarness(s);
      const { rows } = await runJson(h);
      const src = { ...h.deps.loadSources(), storedBaseUrls: (s.stored ?? []).map((x) => x.login.baseUrl) };
      const stored = (s.stored ?? []).find((x) => src.storedBaseUrls.includes(x.login.baseUrl) && (s.globals?.url ?? "https://dev.galaxy.example.org").includes(x.login.baseUrl.slice(8)));
      const conn = resolveConnection(s.globals ?? {}, { ...src, now: NOW, ...(stored ? { storedLogin: stored.login } : {}) });
      expect(row(rows, "config").summary).toContain(`key from ${describeKeySource(conn.keySource, s.globals)}`);
    }
  });

  it("warns that an exported GALAXY_API_KEY shadows a stored login for the same Galaxy", async () => {
    const { rows } = await config({ env: { GALAXY_URL: HOST, GALAXY_API_KEY: "tok-aaaaaaaa" }, stored: [login({ token: "tok-zzzzzzzz" })] });
    const r = row(rows, "config.shadowed-login");
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("GALAXY_API_KEY");
    expect(r.summary).toContain("dev.galaxy.example.org");
    expect(r.fix).toBe("Unset GALAXY_API_KEY to use the stored login, or leave it set if you meant to use that key instead.");
  });
  it("does not warn when the exported key is for a Galaxy with no stored login", async () => {
    const { rows } = await config({ env: { GALAXY_URL: OTHER, GALAXY_API_KEY: "tok-aaaaaaaa" }, stored: [login()] });
    expect(rows.find((r) => r.id === "config.shadowed-login")).toBeUndefined();
  });

  it("warns when a .env supplies the Galaxy or the key, naming it under ~", async () => {
    const { rows } = await config({ dotenv: { GALAXY_URL: HOST, GALAXY_API_KEY: "tok-aaaaaaaa" } });
    const r = row(rows, "config.dotenv");
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("~/project/.env");
    expect(r.summary).toContain("the key and the Galaxy");
    expect(r.fix).toMatch(/remove GALAXY_URL/);
  });
  it("says nothing of .env when a stored login outranks its key", async () => {
    const { rows } = await config({ dotenv: { GALAXY_API_KEY: "dot-key-12345678" }, stored: [login({ token: "tok-aaaaaaaa" })] });
    expect(rows.find((r) => r.id === "config.dotenv")).toBeUndefined();
    expect(row(rows, "config").detail).toContain("ranks above GALAXY_API_KEY");
  });

  it("flags the deprecated --api-key, and never prints its value", async () => {
    const { rows, h } = await config({ globals: { url: HOST, apiKey: "tok-aaaaaaaa" } });
    const r = row(rows, "config.api-key-flag");
    expect(r.status).toBe("warn");
    expect(r.fix).toContain("gxy auth login");
    expect(h.all()).not.toContain("tok-aaaaaaaa");
  });

  it("fails with the way out when nothing is configured", async () => {
    const { rows, code, h } = await config({});
    expect(row(rows, "config")).toMatchObject({ status: "fail", fix: expect.stringContaining("gxy auth login --host") });
    expect(code).toBe(1);
    // Nothing to ask, so nothing is asked.
    expect(h.fetched).toEqual([]);
    expect(row(rows, "reach").status).toBe("skip");
  });
  it("fails when several logins are stored and none is named, and still checks each", async () => {
    const { rows, h } = await config({ stored: [login({ token: "tok-aaaaaaaa", username: "ann" }), login({ baseUrl: OTHER, token: "tok-bbbbbbbb", username: "bob" })], fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann", "tok-bbbbbbbb": "bob" } }) });
    expect(row(rows, "config")).toMatchObject({ status: "fail", fix: expect.stringContaining("--url") });
    expect(row(rows, "login:dev.galaxy.example.org").summary).toContain("logged in as ann");
    expect(row(rows, "login:other.example.org").summary).toContain("logged in as bob");
    expect(h.fetched.filter((u) => u.includes("other.example.org") && u.endsWith("/api/version")).length).toBeGreaterThan(0);
  });
  it("fails for an expired stored login, naming the login command, and sends no key", async () => {
    const { rows, h } = await config({ stored: [login({ token: "tok-aaaaaaaa", expiresAt: at(-HOUR) })], now: () => NOW });
    expect(row(rows, "config")).toMatchObject({ status: "fail", fix: expect.stringContaining(`gxy auth login --host ${HOST}`) });
    expect(row(rows, "login").status).toBe("skip");
    expect(h.fetched.every((u) => u.endsWith("/api/version"))).toBe(true);
  });
  it("fails for a profile that is not in ~/.planemo.yml", async () => {
    const { rows } = await config({ globals: { profile: "nope" } });
    expect(row(rows, "config")).toMatchObject({ status: "fail", summary: expect.stringContaining("Unknown --profile nope") });
  });
  it("uses --host in place of --url", async () => {
    const h = doctorHarness({ globals: { url: OTHER }, stored: [login({ token: "tok-aaaaaaaa" }), login({ baseUrl: OTHER, token: "tok-bbbbbbbb" })], fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }) });
    const { rows } = await runJson(h, { host: HOST });
    expect(row(rows, "config").summary).toContain("dev.galaxy.example.org (from --host)");
    expect(row(rows, "config").summary).not.toContain("--url");
    expect(h.fetched.some((u) => u.includes("other.example.org"))).toBe(false);
  });
  it("still says --url for the global --url, and --host only when --host chose the Galaxy", async () => {
    const o = { stored: [login({ token: "tok-aaaaaaaa" })], fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }) };
    const viaUrl = await runJson(doctorHarness({ ...o, globals: { url: HOST } }));
    expect(row(viaUrl.rows, "config").summary).toContain("(from --url)");
    const viaHost = await runJson(doctorHarness(o), { host: HOST });
    expect(row(viaHost.rows, "config").summary).toContain("(from --host)");
  });
  it("refuses a --host that is not an address with 64, before asking anything", async () => {
    for (const bad of ["not a url", "ftp://x.example.org", "https://user:pw@x.example.org"]) {
      const h = doctorHarness();
      expect(await h.run({ host: bad })).toBe(64);
      expect(h.fetched).toEqual([]);
      expect(h.cap.out).toBe("");
      expect(h.cap.err).not.toContain("pw@");
    }
  });
});
const normalise = (u: string) => HOST.replace("https://dev.galaxy.example.org", u) as typeof HOST;

describe("Stored logins", () => {
  const logins = async (o: Parameters<typeof doctorHarness>[0]) => {
    const h = doctorHarness({ now: () => NOW, ...o });
    const { rows } = await runJson(h);
    return { h, r: row(rows, "logins"), rows };
  };

  it("says none are stored", async () => {
    expect((await logins({})).r).toMatchObject({ status: "ok", summary: "none stored" });
  });
  it("lists each host with its storage, method and expiry", async () => {
    const { r } = await logins({ stored: [login({ expiresAt: at(3 * 24 * HOUR) }), { ...login({ baseUrl: OTHER, username: "bob" }), storage: "file" }] });
    expect(r.status).toBe("ok");
    expect(r.summary).toBe("2 stored (dev.galaxy.example.org, other.example.org)");
    expect(r.detail).toMatch(/dev\.galaxy\.example\.org: user aioue, system keyring \(gxy:https:\/\/dev\.galaxy\.example\.org\), pasted API key, expires in 3d 0h/);
    expect(r.detail).toMatch(/other\.example\.org: user bob, plaintext file ~\/\.config\/gxy\/hosts\.yml \(readable only by you\), pasted API key, no expiry/);
  });
  it.each([
    ["expires in 23 hours", 23 * HOUR, "warn", /expires in 23h/],
    ["expires in 25 hours", 25 * HOUR, "ok", undefined],
    ["has expired", -HOUR, "warn", /has expired/],
  ] as const)("a login that %s is %s", async (_n, ms, status, re) => {
    const { r } = await logins({ stored: [login({ expiresAt: at(ms) })] });
    expect(r.status).toBe(status);
    if (re) {
      expect(r.summary).toMatch(re);
      expect(r.fix).toContain(`gxy auth login --host ${HOST}`);
    }
  });
  it("does not call a login with under a minute left expired: it says it is about to expire", async () => {
    const { r } = await logins({ stored: [login({ expiresAt: at(30_000) })] });
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("about to expire (under a minute left)");
    expect(r.summary).not.toContain("has expired");
    expect(r.fix).toContain(`gxy auth login --host ${HOST}`);
  });
  it("says an unreadable expiry is unreadable, not that the login has expired", async () => {
    const { r } = await logins({ stored: [login({ expiresAt: "next tuesday" })] });
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("unreadable expiry time");
    expect(r.summary).not.toContain("has expired");
  });
  it("warns that GXY_NO_KEYRING switches off the keyring a login's token is in, and never asks it", async () => {
    const h = doctorHarness({ env: { GXY_NO_KEYRING: "1" }, stored: [login()] });
    const get = vi.spyOn(h.store, "get");
    const { rows } = await runJson(h);
    const r = row(rows, "logins");
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("GXY_NO_KEYRING");
    expect(r.detail).toContain("System keyring: off");
    // Only the configuration's own read of the one login it needs; the check made none.
    expect(get.mock.calls.length).toBeLessThanOrEqual(1);
  });
  it.each(["0", "false", ""])("treats GXY_NO_KEYRING=%j as not set", async (v) => {
    const { r } = await logins({ env: { GXY_NO_KEYRING: v }, stored: [login()] });
    expect(r.status).toBe("ok");
  });
  it("gives up on a keyring that never answers, says so, and the run carries on", async () => {
    const h = doctorHarness({ stored: [login()], timeouts: { keyringMs: 60, slowAfterMs: 10 } });
    vi.spyOn(h.store, "get").mockImplementation(() => hang());
    const t0 = Date.now();
    const { rows } = await runJson(h);
    expect(Date.now() - t0).toBeLessThan(2000);
    const r = row(rows, "logins");
    expect(r.status).toBe("warn");
    expect(r.summary).toMatch(/did not answer.*timed out/);
    expect(r.fix).toContain("unlock the keyring");
    expect(r.fix).not.toContain("macOS");
    expect(h.cap.err).toMatch(/Checking the system keyring… \(gives up after 0\.1 s\)/);
    expect(row(rows, "node").status).toBe("ok");
    expect(rows.map((x) => x.id)).toContain("reach");
  });
  it("reads the stored logins and each keyring token once for the whole run, not once per check", async () => {
    const h = doctorHarness({ stored: [login({ token: "tok-aaaaaaaa" })], now: () => NOW, fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }) });
    const get = vi.spyOn(h.store, "get");
    const list = vi.spyOn(h.store, "list");
    const { rows, code } = await runJson(h);
    // Stored logins, the configuration and the login check each wanted it.
    expect(row(rows, "login").summary).toBe("logged in as ann with the stored login");
    expect(get).toHaveBeenCalledTimes(1);
    expect(list).toHaveBeenCalledTimes(1);
    expect(code).toBe(0);
  });
  it("pays a keyring that never answers once, not once per check", async () => {
    const h = doctorHarness({ stored: [login()], timeouts: { keyringMs: 150, slowAfterMs: 10 } });
    const get = vi.spyOn(h.store, "get").mockImplementation(() => hang());
    const t0 = Date.now();
    await runJson(h);
    expect(get).toHaveBeenCalledTimes(1);
    // Three reads at 150 ms each would be over 450 ms; the later two answer at once.
    expect(Date.now() - t0).toBeLessThan(400);
  });
  it("announces a slow read of the stored logins", async () => {
    const h = doctorHarness({ stored: [login()], timeouts: { storeMs: 200, slowAfterMs: 10 } });
    const list = h.store.list.bind(h.store);
    vi.spyOn(h.store, "list").mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 60));
      return list();
    });
    await runJson(h);
    expect(h.cap.err).toMatch(/Checking the stored logins… \(gives up after 0\.2 s\)/);
  });
  it("announces a wait for the stored login of the Galaxy the configuration names", async () => {
    // A Galaxy with no listed login is asked of the store directly, so this read is not one already made.
    const h = doctorHarness({ globals: { url: OTHER }, stored: [login()], timeouts: { slowAfterMs: 10 } });
    const get = h.store.get.bind(h.store);
    vi.spyOn(h.store, "get").mockImplementation(async (u) => {
      if (u === OTHER) await new Promise((r) => setTimeout(r, 60));
      return get(u);
    });
    await runJson(h);
    expect(h.cap.err).toMatch(/Checking the stored login for this Galaxy… \(gives up after \d+(\.\d)? s\)/);
  });
  it("is quiet about a slow read under --quiet", async () => {
    const h = doctorHarness({ globals: { url: OTHER, quiet: true }, stored: [login()], timeouts: { slowAfterMs: 10 } });
    const get = h.store.get.bind(h.store);
    vi.spyOn(h.store, "get").mockImplementation(async (u) => {
      if (u === OTHER) await new Promise((r) => setTimeout(r, 60));
      return get(u);
    });
    await runJson(h);
    expect(h.cap.err).not.toContain("Checking");
  });
  it("reports a keyring that refuses, with the reason", async () => {
    const h = doctorHarness({ stored: [login()] });
    vi.spyOn(h.store, "get").mockRejectedValue(new AuthError("not_logged_in", "The token is in the system keyring, which is not available: locked"));
    const r = row((await runJson(h)).rows, "logins");
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("cannot be read from the system keyring (The token is in the system keyring, which is not available: locked)");
  });
  it("says to allow access, not to unlock the keyring, when the macOS Keychain refused", async () => {
    const h = doctorHarness({ stored: [login()] });
    const cause = new KeyringUnavailableError("gxy could not use this login in the macOS Keychain (User canceled the operation).", { refused: true });
    // As the store words it: its own advice is to run "this" again, which for doctor is no use.
    vi.spyOn(h.store, "get").mockRejectedValue(
      new AuthError("not_logged_in", `The token is out of reach: ${cause.message} ${KEYCHAIN_ADVICE}.`, { cause }),
    );
    const r = row((await runJson(h)).rows, "logins");
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("User canceled the operation");
    expect(r.summary).not.toContain("Always Allow");
    expect(r.fix).toContain(`gxy auth status --host ${HOST} in a terminal and choose Always Allow`);
    expect(r.fix).toContain("unlock the Keychain");
    expect(r.fix).not.toMatch(/start the keyring/);
  });
  it("on a Mac, says the keyring that never answers may be asking for access, and where to answer it", async () => {
    const h = doctorHarness({ stored: [login()], timeouts: { keyringMs: 20, slowAfterMs: 10 }, node: { version: "v22.20.0", platform: "darwin", arch: "arm64" } });
    vi.spyOn(h.store, "get").mockImplementation(() => hang());
    const r = row((await runJson(h)).rows, "logins");
    expect(r.fix).toContain(`if macOS is asking for access, run gxy auth status --host ${HOST} in a terminal and choose Always Allow`);
  });
  it("fails on a store it cannot read, names the file under ~, and still runs the other checks", async () => {
    const h = doctorHarness({});
    vi.spyOn(h.store, "list").mockRejectedValue(new AuthError("store", `${CONFIG_DIR}/hosts.yml is corrupt: no \`hosts\` key`));
    const { rows, code } = await runJson(h);
    const r = row(rows, "logins");
    expect(r.status).toBe("fail");
    expect(r.summary).toContain("~/.config/gxy/hosts.yml is corrupt");
    expect(r.summary).not.toContain(HOME);
    expect(r.fix).toContain("doctor changes nothing");
    expect(code).toBe(1);
    expect(rows.map((x) => x.id)).toEqual(expect.arrayContaining(["node", "config", "reach", "clock", "login"]));
  });
  it("bounds a store that hangs", async () => {
    const h = doctorHarness({ timeouts: { storeMs: 40 } });
    vi.spyOn(h.store, "list").mockImplementation(() => hang());
    const r = row((await runJson(h)).rows, "logins");
    expect(r.status).toBe("fail");
    expect(r.summary).toContain("timed out");
  });
  it("warns about entries the store skipped", async () => {
    const { r } = await logins({ storeWarnings: [`${CONFIG_DIR}/hosts.yml: skipped https://x.example.org, written by a newer gxy`] });
    expect(r.status).toBe("warn");
    expect(r.summary).toContain("~/.config/gxy/hosts.yml: skipped");
  });
});

describe("Credential file", () => {
  const FILE = `${CONFIG_DIR}/hosts.yml`;
  const info = (mode: number, over = {}) => ({ isFile: true, isDirectory: false, isSymlink: false, mode, uid: 1000, ...over });
  const dir = (mode: number) => ({ isFile: false, isDirectory: true, isSymlink: false, mode, uid: 1000 });
  const perms = async (inspect: Parameters<typeof doctorHarness>[0] extends infer O ? O extends { inspect?: infer I } ? I : never : never, uid: number | "none" = 1000) => {
    const h = doctorHarness({ inspect, ...(uid === "none" ? { uid: undefined } : { uid }) });
    return (await runJson(h)).rows.find((r) => r.id === "credential-file");
  };
  it("is private: ok", async () => {
    expect(await perms({ [FILE]: info(0o100600), [CONFIG_DIR]: dir(0o40700) })).toMatchObject({ status: "ok" });
  });
  it("warns about a file others can read, with the chmod, and changes nothing", async () => {
    expect(await perms({ [FILE]: info(0o100644), [CONFIG_DIR]: dir(0o40700) })).toMatchObject({ status: "warn", summary: "~/.config/gxy/hosts.yml is readable by others (mode 644)", fix: "chmod 600 ~/.config/gxy/hosts.yml" });
  });
  it("puts each fix on its own line, so pasting them never makes one command", async () => {
    const r = await perms({ [FILE]: info(0o100644), [CONFIG_DIR]: dir(0o40755) });
    expect(r).toMatchObject({ status: "warn", fix: "chmod 600 ~/.config/gxy/hosts.yml\nchmod 700 ~/.config/gxy" });
    expect(r?.fix).not.toMatch(/ chmod /);
  });
  it("shell-quotes a path that has a space or a quote in it, and keeps the ~", async () => {
    const odd = "/home/test/my dir/it's here";
    const h = doctorHarness({ inspect: { [`${odd}/hosts.yml`]: info(0o100644), [odd]: dir(0o40755) }, uid: 1000 });
    h.deps.configDir = odd;
    const { rows } = await runJson(h);
    expect(row(rows, "credential-file").fix).toBe("chmod 600 ~/'my dir/it'\\''s here/hosts.yml'\nchmod 700 ~/'my dir/it'\\''s here'");
  });
  it("puts the caution for a world-writable file after a #, so the line still runs", async () => {
    const r = await perms({ [FILE]: info(0o100666), [CONFIG_DIR]: dir(0o40700) });
    expect(r?.fix).toBe("chmod 600 ~/.config/gxy/hosts.yml  # after checking nobody else has changed it");
  });
  it("warns about a directory open to others", async () => {
    expect(await perms({ [FILE]: info(0o100600), [CONFIG_DIR]: dir(0o40755) })).toMatchObject({ status: "warn", fix: "chmod 700 ~/.config/gxy" });
  });
  it.each([
    ["writable by others", info(0o100666), /writable by others \(mode 666\)/],
    ["another user's", info(0o100600, { uid: 0 }), /belongs to another user/],
    ["a symlink", info(0o120777, { isFile: false, isSymlink: true }), /not a plain file/],
  ])("fails for a file that is %s", async (_n, i, re) => {
    expect(await perms({ [FILE]: i })).toMatchObject({ status: "fail", summary: expect.stringMatching(re) });
  });
  it("does not call a loose file 'readable only by you' under Stored logins", async () => {
    const detail = async (mode: number) => {
      const h = doctorHarness({ stored: [{ ...login({ token: "tok-aaaaaaaa" }), storage: "file" }], inspect: { [FILE]: info(mode), [CONFIG_DIR]: dir(0o40700) }, now: () => NOW, fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }) });
      const { rows } = await runJson(h);
      return { logins: row(rows, "logins"), file: row(rows, "credential-file") };
    };
    const loose = await detail(0o100644);
    expect(loose.file.summary).toContain("mode 644");
    expect(loose.logins.detail).toContain("plaintext file (not private to you: see Credential file)");
    expect(loose.logins.detail).not.toContain("readable only by you");
    const tight = await detail(0o100600);
    expect(tight.logins.detail).toContain("plaintext file ~/.config/gxy/hosts.yml (readable only by you)");
  });
  it("is silent when there is no file, or no uid to judge by (Windows)", async () => {
    expect(await perms({})).toBeUndefined();
    expect(await perms({ [FILE]: info(0o100666) }, "none")).toBeUndefined();
  });
});

describe("Galaxy", () => {
  const stored = [login({ token: "tok-aaaaaaaa", username: "ann" })];
  const go = async (o: Parameters<typeof doctorHarness>[0] = {}) => {
    const h = doctorHarness({ stored, now: () => NOW, fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }), ...o });
    const { rows, code } = await runJson(h);
    return { h, rows, code, reach: row(rows, "reach") };
  };

  it("reports the version and the round trip, and sends no key and no login with it", async () => {
    const { h, reach } = await go();
    expect(reach.status).toBe("ok");
    expect(reach.summary).toBe("Galaxy 26.1.0 at https://dev.galaxy.example.org, answered in 7 ms");
    expect(h.fetched[0]).toBe("https://dev.galaxy.example.org/api/version");
    expect(h.headers[0]).not.toHaveProperty("x-api-key");
    expect(h.headers[0]).not.toHaveProperty("authorization");
    expect(h.headers[0]?.["user-agent"]).toMatch(/^gxy\//);
  });
  it("says so when a slow answer is still awaited, with the limit", async () => {
    const h = doctorHarness({ stored, timeouts: { requestMs: 1000, slowAfterMs: 15 }, fetch: async () => { await new Promise((r) => setTimeout(r, 80)); return versionResponse(); } });
    await h.run({ json: true });
    expect(h.cap.err).toContain("Checking https://dev.galaxy.example.org… (gives up after 1 s)");
  });
  it("stays quiet about waiting with --quiet", async () => {
    const h = doctorHarness({ stored, globals: { quiet: true }, timeouts: { slowAfterMs: 5 }, fetch: async () => { await new Promise((r) => setTimeout(r, 40)); return versionResponse(); } });
    await h.run({ json: true });
    expect(h.cap.err).not.toContain("Checking");
  });
  it("says a body that stalls stalled, rather than that the address is not a Galaxy API", async () => {
    const stalled = () => new Response(new ReadableStream({ start: () => {} }), { status: 200, headers: { "content-type": "application/json" } });
    const { reach, rows } = await go({ fetch: async () => stalled(), timeouts: { requestMs: 60 } });
    expect(reach).toMatchObject({ status: "fail", summary: "https://dev.galaxy.example.org began to answer (HTTP 200) but did not finish within 0.1 s" });
    expect(reach.summary).not.toContain("Galaxy API");
    expect(row(rows, "login").status).toBe("skip");
  });
  it("gives up on a Galaxy that never answers, inside its limit", async () => {
    const t0 = Date.now();
    const { reach, rows } = await go({ fetch: () => hang(), timeouts: { requestMs: 60 } });
    expect(Date.now() - t0).toBeLessThan(2000);
    expect(reach).toMatchObject({ status: "fail", summary: "no answer from https://dev.galaxy.example.org within 0.1 s" });
    expect(reach.fix).toBeTruthy();
    expect(row(rows, "clock").status).toBe("skip");
    expect(row(rows, "login").status).toBe("skip");
  });
  it("tells a certificate problem from a network one, and points at NODE_EXTRA_CA_CERTS", async () => {
    const { reach } = await go({ fetch: async () => { throw tlsError(); } });
    expect(reach.status).toBe("fail");
    expect(reach.summary).toContain("secure connection");
    expect(reach.summary).toContain("self-signed certificate");
    expect(reach.fix).toContain("NODE_EXTRA_CA_CERTS");
    expect(reach.fix).toContain("Never turn certificate checking off");
  });
  it("names NODE_USE_ENV_PROXY and HTTPS_PROXY when a proxy is set and Node would ignore it, never its value", async () => {
    const proxy = "http://corp-proxy.internal:3128";
    const { reach, h } = await go({ fetch: async () => { throw refused(); }, env: { HTTPS_PROXY: proxy } });
    expect(reach.fix).toContain("HTTPS_PROXY is set");
    expect(reach.fix).toContain("NODE_USE_ENV_PROXY=1");
    expect(h.all()).not.toContain("corp-proxy");
    const withFlag = await go({ fetch: async () => { throw refused(); }, env: { HTTPS_PROXY: proxy, NODE_USE_ENV_PROXY: "1" } });
    expect(withFlag.reach.fix).not.toContain("NODE_USE_ENV_PROXY");
  });
  it("shows where a redirect points, without its credentials or query", async () => {
    const { reach } = await go({ fetch: async () => new Response(null, { status: 302, headers: { location: "https://u:pw@new.example.org/galaxy/api/version?x=secret" } }) });
    expect(reach.status).toBe("fail");
    expect(reach.summary).toContain("redirects (HTTP 302)");
    expect(reach.fix).toBe("Use the address it points to: https://new.example.org/galaxy");
  });
  it.each([
    ["a login page", () => new Response("<html>log in</html>", { status: 200, headers: { "content-type": "text/html" } }), /does not look like a Galaxy API/],
    ["a 502", () => new Response("bad gateway", { status: 502 }), /answered HTTP 502/],
    ["a firewall's 403", () => new Response("<h1>403 Forbidden</h1>", { status: 403 }), /answered HTTP 403.*firewall or proxy.*blocked the request/],
    ["a version-less JSON", () => Response.json({ hello: 1, err_msg: "x" }), /does not look like a Galaxy API/],
  ])("fails for %s", async (_n, make, re) => {
    const { reach, rows } = await go({ fetch: async () => make() });
    expect(reach).toMatchObject({ status: "fail", summary: expect.stringMatching(re) });
    expect(reach).not.toHaveProperty("detail");
    expect(row(rows, "login").status).toBe("skip");
  });
  it.each([200, 403])("says the connection failed when it drops in the middle of an HTTP %i, not that the address is wrong", async (status) => {
    const body = () =>
      new ReadableStream({
        start: (c) => {
          c.enqueue(new TextEncoder().encode('{"version_'));
          c.error(new TypeError("terminated", { cause: new Error("other side closed") }));
        },
      });
    const { reach } = await go({ fetch: async () => new Response(body(), { status }) });
    expect(reach).toMatchObject({
      status: "fail",
      summary: "Could not reach https://dev.galaxy.example.org: other side closed.",
      fix: expect.stringContaining("network connection"),
    });
  });
  it("shows what a Galaxy that is down says, on one line and without escape codes", async () => {
    const { reach, rows } = await go({ fetch: async () => versionResponse({ status: 503, body: { err_msg: "Switched off\nuntil \u001b[1m07:00." } }) });
    expect(reach).toMatchObject({
      status: "fail",
      summary: "https://dev.galaxy.example.org answered HTTP 503",
      detail: "The server said: Switched off until [1m07:00.",
      fix: expect.stringContaining("may be down"),
    });
    expect(row(rows, "login").status).toBe("skip");
  });
  it("warns, plainly, that the commands would send the key unencrypted to a plain-http Galaxy on another machine", async () => {
    const h = doctorHarness({ now: () => NOW, env: { GALAXY_URL: "http://galaxy.example.org", GALAXY_API_KEY: "tok-aaaaaaaa" }, fetch: galaxyFetch() });
    const { rows, code } = await runJson(h);
    expect(row(rows, "reach")).toMatchObject({ status: "warn", fix: "Use an https:// address: gxy commands send your key to http://galaxy.example.org unencrypted." });
    expect(row(rows, "reach").summary).toContain("plain HTTP");
    expect(row(rows, "login")).toMatchObject({
      status: "warn",
      summary: "gxy commands will send the GALAXY_API_KEY unencrypted to http://galaxy.example.org (plain http to another machine); doctor did not try it",
      fix: expect.stringContaining("https://"),
    });
    // The key is only a warning: the exit code stays 0, as for any other warning.
    expect(code).toBe(0);
    // And doctor itself sends it nowhere.
    expect(h.headers.every((x) => !("x-api-key" in x))).toBe(true);
    expect(h.all()).not.toContain("tok-aaaaaaaa");
  });
  it("says it for a key from --api-key as well, using the bin name", async () => {
    const h = doctorHarness({ commandName: "galaxy-cli", now: () => NOW, globals: { url: "http://galaxy.example.org:8080", apiKey: "tok-aaaaaaaa" }, fetch: galaxyFetch() });
    const { rows, code } = await runJson(h);
    expect(row(rows, "login")).toMatchObject({ status: "warn", summary: expect.stringContaining("galaxy-cli commands will send the --api-key unencrypted to http://galaxy.example.org:8080") });
    expect(code).toBe(0);
  });
  it("only skips the login, with no warning about a key, when plain http has no key to send", async () => {
    const h = doctorHarness({ now: () => NOW, fetch: galaxyFetch() });
    const { rows } = await runJson(h, { host: "http://galaxy.example.org" });
    expect(row(rows, "reach")).toMatchObject({ status: "warn", fix: "Use an https:// address unless this Galaxy is on this machine." });
    expect(row(rows, "login").status).toBe("skip");
    expect(row(rows, "login").summary).toContain("no key to try");
  });
  it("only notes plain HTTP, with no warning, for a Galaxy on this machine", async () => {
    const h = doctorHarness({ now: () => NOW, env: { GALAXY_URL: "http://127.0.0.1:8080", GALAXY_API_KEY: "tok-aaaaaaaa" }, fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }) });
    const { rows } = await runJson(h);
    expect(row(rows, "reach").status).toBe("ok");
    expect(row(rows, "reach").summary).toContain("plain HTTP");
    expect(row(rows, "login").status).toBe("ok");
  });
});

describe("a check that throws", () => {
  // `now` is read right after the Galaxy answers, outside the check's own error handling, so it
  // makes `checkTarget` throw and the run fall back to one finding per Galaxy.
  const throwAfterFetch = (): { now: () => Date; fetched: () => void } => {
    let asked = false;
    return {
      now: () => {
        if (asked) throw new Error("clock exploded");
        return NOW;
      },
      fetched: () => {
        asked = true;
      },
    };
  };
  const fallbackIds = async (stored: ReturnType<typeof login>[], users: Record<string, string>): Promise<{ normal: string[]; fallback: string[] }> => {
    const inner = galaxyFetch({ users });
    const normal = await runJson(doctorHarness({ stored, fetch: inner, now: () => NOW }));
    const clock = throwAfterFetch();
    const broken = await runJson(
      doctorHarness({
        stored,
        now: clock.now,
        fetch: async (input, init) => {
          clock.fetched();
          return inner(input, init);
        },
      }),
    );
    const failed = broken.rows.filter((r) => r.status === "fail" && r.summary.startsWith("the check failed unexpectedly"));
    return { normal: normal.rows.map((r) => r.id).filter((id) => /^reach\b/.test(id)), fallback: failed.map((r) => r.id) };
  };

  it("is reported under the id the Galaxy's own reach check has, with one Galaxy", async () => {
    const { normal, fallback } = await fallbackIds([login({ token: "tok-aaaaaaaa" })], { "tok-aaaaaaaa": "ann" });
    expect(normal).toEqual(["reach"]);
    expect(fallback).toEqual(normal);
  });
  it("is reported under the id the Galaxy's own reach check has, with several", async () => {
    const { normal, fallback } = await fallbackIds(
      [login({ token: "tok-aaaaaaaa" }), login({ baseUrl: OTHER, token: "tok-bbbbbbbb" })],
      { "tok-aaaaaaaa": "ann", "tok-bbbbbbbb": "bob" },
    );
    expect(normal.sort()).toEqual(["reach:dev.galaxy.example.org", "reach:other.example.org"]);
    expect(fallback.sort()).toEqual(normal);
  });
});

describe("Clock", () => {
  const skewed = async (ms: number) => {
    const h = doctorHarness({ stored: [login({ token: "tok-aaaaaaaa" })], now: () => NOW, fetch: galaxyFetch({ date: new Date(NOW.getTime() + ms).toUTCString(), users: { "tok-aaaaaaaa": "ann" } }) });
    return row((await runJson(h)).rows, "clock");
  };
  it.each([[0], [59_000], [-59_000], [60_000], [-60_000]])("is fine at %i ms of skew", async (ms) => {
    expect((await skewed(ms)).status).toBe("ok");
  });
  it.each([
    [61_000, /1 min 1 s behind the Galaxy's/],
    [-61_000, /1 min 1 s ahead of the Galaxy's/],
    [3 * HOUR, /3 h behind/],
  ])("warns at %i ms of skew, with the way to fix it", async (ms, re) => {
    const r = await skewed(ms);
    expect(r.status).toBe("warn");
    expect(r.summary).toMatch(re);
    expect(r.fix).toContain("NTP");
  });
  it("skips, saying why, when the Galaxy sends no Date", async () => {
    const h = doctorHarness({ stored: [login({ token: "tok-aaaaaaaa" })], fetch: galaxyFetch({ date: null, users: { "tok-aaaaaaaa": "ann" } }) });
    expect(row((await runJson(h)).rows, "clock")).toMatchObject({ status: "skip", summary: expect.stringContaining("no usable Date header") });
  });
  it.each([["1"], ["0"], ["2026"], ["Sun Nov  6 08:49:37 1994"], ["Sunday, 06-Nov-94 08:49:37 GMT"], ["Sun, 06 Nov 1994 08:49:37"], ["Sun, 06 Nov 1994 08:49:37 GMT, extra"], [""]])(
    "skips a Date header of %j: only an RFC 9110 date is compared",
    async (date) => {
      const h = doctorHarness({ stored: [login({ token: "tok-aaaaaaaa" })], now: () => NOW, fetch: galaxyFetch({ date, users: { "tok-aaaaaaaa": "ann" } }) });
      const r = row((await runJson(h)).rows, "clock");
      expect(r.status).toBe("skip");
      expect(r.summary).not.toMatch(/ahead|behind/);
    },
  );
  it("skips an unparseable Date", async () => {
    const h = doctorHarness({ stored: [login({ token: "tok-aaaaaaaa" })], fetch: galaxyFetch({ date: "yesterday-ish", users: { "tok-aaaaaaaa": "ann" } }) });
    expect(row((await runJson(h)).rows, "clock").status).toBe("skip");
  });
});

describe("Login", () => {
  const go = async (o: Parameters<typeof doctorHarness>[0] = {}) => {
    const h = doctorHarness({ now: () => NOW, stored: [login({ token: "tok-aaaaaaaa" })], fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }), ...o });
    const { rows, code } = await runJson(h);
    return { h, code, r: row(rows, "login") };
  };
  it("passes with the username, and not the key", async () => {
    const { r, h } = await go();
    expect(r).toMatchObject({ status: "ok", summary: "logged in as ann with the stored login" });
    expect(h.all()).not.toContain("tok-aaaaaaaa");
  });
  it.each([
    ["a stored login", {}, `gxy auth login --host ${HOST}`],
    ["GALAXY_API_KEY", { stored: [], env: { GALAXY_URL: HOST, GALAXY_API_KEY: "bad-key-12345678" } }, "Manage API Key"],
    [".env", { stored: [], dotenv: { GALAXY_URL: HOST, GALAXY_API_KEY: "bad-key-12345678" } }, "GALAXY_API_KEY in .env"],
  ])("fails when Galaxy rejects %s, with the fix for that source", async (_n, o, fix) => {
    const { r } = await go({ fetch: galaxyFetch({ users: {} }), ...o });
    expect(r.status).toBe("fail");
    expect(r.summary).toContain("did not accept");
    expect(r.fix).toContain(fix);
  });
  it("blames an ignored proxy when the user lookup gets no answer, and not when Galaxy answers with a 5xx", async () => {
    const lookup = (answer: () => Response): typeof fetch => async (input) => (String(input instanceof Request ? input.url : input).endsWith("/api/version") ? versionResponse() : answer());
    const env = { HTTPS_PROXY: "http://proxy.example:3128" };
    const down = await go({ env, fetch: lookup(() => Response.json({ err_msg: "Switched off" }, { status: 503 })) });
    expect(down.r).toMatchObject({ status: "fail", summary: `${HOST} answered HTTP 503. The server said: Switched off`, fix: expect.stringMatching(/^Try again/) });
    const silent = await go({ env, fetch: lookup(() => { throw refused(); }) });
    expect(silent.r.fix).toContain("HTTPS_PROXY is set");
  });
  it("fails when the user lookup never answers, inside its limit", async () => {
    const answer = galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } });
    const { r } = await go({ timeouts: { requestMs: 60 }, fetch: (input, init) => (String(input instanceof Request ? input.url : input).endsWith("/api/users/current") ? hang() : answer(input, init)) });
    expect(r.status).toBe("fail");
    expect(r.summary).toMatch(/no answer|within/);
  });
  it("fails on a network error after the version answered", async () => {
    const answer = galaxyFetch();
    const { r } = await go({ fetch: (input, init) => (String(input instanceof Request ? input.url : input).endsWith("/api/users/current") ? Promise.reject(refused()) : answer(input, init)) });
    expect(r.status).toBe("fail");
  });
  it("is skipped when the Galaxy was not reached, and the key is not sent", async () => {
    const { r, h } = await go({ fetch: async () => { throw refused(); } });
    expect(r.status).toBe("skip");
    expect(h.headers.every((x) => !("x-api-key" in x))).toBe(true);
  });
  it("calls a Galaxy with an admin account out", async () => {
    const h = doctorHarness({ now: () => NOW, stored: [login({ token: "tok-aaaaaaaa" })], fetch: galaxyFetch() , whoami: async () => ({ username: "root", isAdmin: true }) });
    expect(row((await runJson(h)).rows, "login").summary).toContain("(an admin account)");
  });
});
