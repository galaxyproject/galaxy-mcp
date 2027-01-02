/**
 * End to end: the built binary against the fake Galaxy, for what only the real binary shows:
 * the wiring in `deps.ts` and `index.ts`, real processes, real pipes, real files. One journey
 * runs as `gxy`; the rest are cases that need the binary. The config dir is a temp dir, the
 * keyring is off (`GXY_NO_KEYRING`) and HOME is a temp dir too, so nothing here touches the
 * developer's real logins.
 *
 * Every other auth test calls a command function in process, with fakes injected. That cannot
 * show the exit status a shell receives, a real SIGINT, a real EPIPE on a pipe whose reader has
 * gone, that tsup puts `keyring-child.js` beside the entries, or `interactive` being decided from
 * real terminals. The fake Galaxy is a real HTTP server because this binary is a separate
 * process, and cannot see an in-process mock.
 *
 * The CLI is built here into a private cache directory, and galaxy-ops (which the binary
 * imports at run time) is built first, so a stale or missing build cannot be what is tested.
 */
import { afterAll, beforeAll, describe, expect, test as base, vi } from "vitest";
import { execa, type ResultPromise } from "execa";
import { spawnSync } from "node:child_process";
import { chmod, mkdtemp, mkdir, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { realpathSync } from "node:fs";
import { tmpdir, userInfo } from "node:os";
import { isAbsolute, join, relative, sep } from "node:path";
import { createServer, type Socket } from "node:net";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { screenOf } from "./harness";
import { startFakeGalaxy, type Approval, type FakeGalaxy } from "../support/fake-galaxy";
import { silentBus } from "../support/silent-bus";

const pkgDir = fileURLToPath(new URL("../..", import.meta.url));
// Built into a private directory inside the package (so `galaxy-ops` still resolves from
// node_modules), never into `dist`: `bin.smoke.int.test.ts` reads that.
const outDir = join(pkgDir, "node_modules", ".cache", "gxy-e2e");
// Each name is its own built entry file, as `bin` in package.json has it. The program names itself in
// its hints from the entry it was started through, and `gxy auth login --with-token` must not tell a
// `galaxy-cli` user to run `gxy`. They are started as `node <file>`, with no symlink: that is what
// the pnpm and Windows shims do, so a name that survives it survives every install.
const ENTRIES = { gxy: "gxy.js", "galaxy-cli": "index.js" } as const;
const NAMES = Object.keys(ENTRIES) as (keyof typeof ENTRIES)[];
type Name = (typeof NAMES)[number];

let work: string | undefined;
const bins = Object.fromEntries(NAMES.map((n) => [n, join(outDir, ENTRIES[n])])) as Record<
  Name,
  string
>;

beforeAll(async () => {
  // The binary imports galaxy-ops' build at run time, so build it too rather than trust a cached one.
  // `tsup` is run straight from each package's own `node_modules/.bin` (`preferLocal`): no package
  // manager is involved, so this needs nothing but the installed dependencies (Node 26 no longer
  // ships corepack).
  await execa("tsup", [], { cwd: join(pkgDir, "..", "galaxy-ops"), preferLocal: true });
  await execa("tsup", ["--out-dir", outDir], { cwd: pkgDir, preferLocal: true });
  // `outDir` is under node_modules, where Node does not look for a package.json, so a built file
  // with no import or export statement is read as CommonJS on Node 22.19: `keyring-child.js`, which
  // awaits at the top level, fails to parse. The package's own `dist` is next to a package.json
  // that says "module", so this says the same. It goes in after the build, which empties `outDir`.
  await writeFile(join(outDir, "package.json"), '{"type":"module"}\n');
  work = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-e2e-"));
}, 240_000);

afterAll(async () => {
  // `work` is unset when beforeAll failed: leave that failure as the one that is reported.
  if (work) await rm(work, { recursive: true, force: true });
  await rm(outDir, { recursive: true, force: true });
});

type Run = (
  args: string[],
  opts?: {
    env?: Record<string, string>;
    input?: string;
    /** Leave stdin an open pipe that never gets anything, as a terminal does while a person has not typed. */
    openStdin?: boolean;
    name?: Name;
    cwd?: string;
  },
) => ResultPromise<{ reject: false }>;
type Login = Awaited<ReturnType<Run>>;
/** What one run of the CLI printed, for the checks that no secret went to a screen. */
interface Seen {
  args: string[];
  stdout: string;
  stderr: string;
}

// Every test gets its own HOME (and so its own config dir, under it), its own fake Galaxy and a
// `run` that starts the binary with them. They are made when a test asks for them and removed when it ends.
// These are fixtures, not `let`s shared by the file, so the token sweep below sees only this
// test's files and requests, and one test's login cannot answer for another's.
const test = base.extend<{
  home: string;
  configDir: string;
  galaxyWith: (options?: Parameters<typeof startFakeGalaxy>[0]) => Promise<FakeGalaxy>;
  galaxy: FakeGalaxy;
  transcript: Seen[];
  cliEnv: (extra?: Record<string, string>) => Record<string, string>;
  run: Run;
  deviceLogin: (
    g: FakeGalaxy,
    approval?: Approval | "expire",
    opts?: { env?: Record<string, string>; cwd?: string },
  ) => Promise<Login>;
}>({
  home: async ({ onTestFinished }, use) => {
    const dir = await mkdtemp(join(work!, "home-"));
    onTestFinished(() => rm(dir, { recursive: true, force: true }));
    await use(dir);
  },
  configDir: async ({ home }, use) => use(join(home, "config")),
  galaxyWith: async ({ onTestFinished }, use) =>
    use(async (options) => {
      const g = await startFakeGalaxy(options);
      onTestFinished(() => g.close());
      return g;
    }),
  galaxy: async ({ galaxyWith }, use) => use(await galaxyWith()),
  transcript: async ({}, use) => use([]),
  // The whole environment the binary sees (`extendEnv: false` in `run`): nothing of the
  // developer's `GALAXY_*`, proxy or `BROWSER` settings reaches it.
  cliEnv: async ({ home, configDir }, use) =>
    use((extra = {}) => ({
      PATH: process.env.PATH ?? "",
      HOME: home,
      // Node's os.homedir() reads USERPROFILE on Windows, and without it the real profile.
      USERPROFILE: home,
      GXY_CONFIG_DIR: configDir,
      GXY_NO_KEYRING: "1",
      ...extra,
    })),
  run: async ({ home, cliEnv, transcript }, use) =>
    use((args, opts = {}) => {
      // Typed as text output: `input` and `stdin` below are both conditional, which widens execa's result.
      const child = execa(process.execPath, [bins[opts.name ?? "gxy"], ...args], {
        // The working directory is where `.env` is read from, so by default it is the empty HOME
        // and never the repository.
        cwd: opts.cwd ?? home,
        extendEnv: false,
        env: cliEnv(opts.env),
        input: opts.input,
        // With no input, stdin is /dev/null: a command that reads it sees end of input rather
        // than the developer's terminal.
        stdin: opts.input === undefined && !opts.openStdin ? "ignore" : undefined,
        reject: false,
        timeout: 60_000,
      }) as unknown as ResultPromise<{ reject: false }>;
      // Registered before any caller's `await`, so the transcript is complete when the caller resumes.
      void child.then((r) => transcript.push({ args, stdout: r.stdout, stderr: r.stderr }));
      return child;
    }),
  /**
   * Start a device login, approve its code on the fake while the CLI polls, and wait for it.
   * The child never outlives the call, whatever happens in between. The code to approve is the
   * one that is new on the fake, so a second login to the same Galaxy approves its own code and
   * not the first one's.
   */
  deviceLogin: async ({ run }, use) =>
    use(async (g, approval = {}, opts = {}) => {
      const before = new Set(g.pendingCodes());
      const child = run(["auth", "login", "--host", g.baseUrl], opts);
      try {
        let code: string | undefined;
        await vi.waitFor(
          () => {
            code = g.pendingCodes().find((c) => !before.has(c));
            if (!code) throw new Error("the CLI never asked for a device code");
          },
          { timeout: 15_000, interval: 20 },
        );
        if (approval === "expire") g.expire(code!);
        else g.approve(code!, { expiresIn: 3600, ...approval });
        const result = await child;
        // The device code is the secret the CLI polls with: it must never be shown to anyone.
        for (const deviceCode of g.deviceCodes()) {
          expect(result.stdout, "stdout").not.toContain(deviceCode);
          expect(result.stderr, "stderr").not.toContain(deviceCode);
        }
        return result;
      } finally {
        child.kill();
        await child;
      }
    }),
});

// The canary: a token no other value in the run resembles, so finding it anywhere is finding the secret.
const CANARY = "fake-canary-6d3f0a9b2e71";

/** `name` from this process's environment, matched case-blind, or nothing if it is unset. */
function envVar(name: string): Record<string, string> {
  const e = Object.entries(process.env).find(([k]) => k.toUpperCase() === name.toUpperCase());
  return e?.[1] === undefined ? {} : { [e[0]]: e[1] };
}

/**
 * The few variables a Windows program needs to start at all (SystemRoot above all), for a child
 * that gets no other environment; none, elsewhere. Read case-blind, as Windows spells them its own way.
 */
function windowsSystemEnv(): Record<string, string> {
  if (process.platform !== "win32") return {};
  const wanted = new Set(["SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"]);
  return Object.fromEntries(
    Object.entries(process.env).filter(
      (e): e is [string, string] => wanted.has(e[0].toUpperCase()) && e[1] !== undefined,
    ),
  );
}

/**
 * Every file under `root` (as a path relative to it, sorted) whose bytes contain `needle`. It
 * reads every file, not only the ones the CLI is known to write, so a stray log or backup that
 * holds the token is found too.
 */
async function filesHolding(root: string, needle: string): Promise<string[]> {
  const found: string[] = [];
  const walk = async (dir: string): Promise<void> => {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) await walk(path);
      else if (entry.isFile() && (await readFile(path)).includes(needle))
        found.push(relative(root, path).split(sep).join("/"));
    }
  };
  await walk(root);
  return found.sort();
}

/**
 * The token sweep: the token is only where it belongs, wherever it could have gone. The commands'
 * own tests see only what a command wrote to its streams, so a leak to a file or a URL is
 * invisible to them. The canary is the token, so one string search answers each place:
 * - on disk, in `files` (paths under `home`) and nowhere else under HOME, whatever the file is called;
 * - on the wire, in an `x-api-key` or `authorization` header, or in the body of a revocation: never
 *   in a URL (which proxies and logs keep), another header or another body, and never on the
 *   version probe;
 * - on screen, only for the commands whose job is to print it: `auth token`, `env` and `headers`,
 *   and only on stdout.
 */
async function expectTokenOnlyWhereAllowed(
  token: string,
  where: { home: string; files: string[]; galaxy: FakeGalaxy; transcript: Seen[] },
): Promise<void> {
  expect(await filesHolding(where.home, token), "files under HOME holding the token").toEqual(
    where.files,
  );
  // A token put in a query string would be percent-encoded, so both spellings are searched for.
  const forms = [token, encodeURIComponent(token)];
  for (const r of where.galaxy.requests) {
    const what = `${r.method} ${r.url}`;
    for (const form of forms) expect(r.url, what).not.toContain(form);
    // The version probe comes before the key is checked, so it carries no key at all.
    const probe = new URL(r.url, "http://x").pathname.endsWith("/api/version");
    for (const [name, value] of Object.entries(r.headers)) {
      // `x-api-key` is where galaxy-ops sends it, and `Authorization` the other header Galaxy
      // was asked to accept it in. Any other header carrying it is a leak.
      if (!probe && (name === "x-api-key" || name === "authorization")) continue;
      expect([value].flat().join("\n"), `${what}, header ${name}`).not.toContain(token);
    }
    // A revocation carries the token in its body (RFC 7009 §2.1); no other request has a reason to.
    if (!new URL(r.url, "http://x").pathname.endsWith("/oauth/revoke"))
      expect(r.body, `${what}, body`).not.toContain(token);
  }
  for (const seen of where.transcript) {
    const prints =
      seen.args[0] === "auth" && ["token", "env", "headers"].includes(seen.args[1] ?? "");
    if (!prints) expect(seen.stdout, `stdout of ${seen.args.join(" ")}`).not.toContain(token);
    expect(seen.stderr, `stderr of ${seen.args.join(" ")}`).not.toContain(token);
  }
}

describe("auth, end to end", () => {
  test("logs in, shows it, hands out the token, runs an operation, logs out", async ({
    galaxy,
    run,
    deviceLogin,
    configDir,
    home,
    transcript,
  }) => {
    const login = await deviceLogin(galaxy, { accessToken: CANARY });
    expect(login.exitCode, login.stderr).toBe(0);
    expect(login.stderr).toContain("Logged in to");
    const token = galaxy.issuedTokens()[0]!;
    expect(token).toBe(CANARY);
    expect(login.stdout + login.stderr).not.toContain(token);

    // The directory is private to the user, and so is the file that holds the token.
    // Windows reports every file as 0o666, so the modes cannot be checked there.
    const modes =
      process.platform === "win32"
        ? [0o700, 0o600]
        : [
            (await stat(configDir)).mode & 0o777,
            (await stat(join(configDir, "hosts.yml"))).mode & 0o777,
          ];
    expect(modes).toEqual([0o700, 0o600]);

    const status = await run(["auth", "status"]);
    expect(status.exitCode, status.stderr).toBe(0);
    expect(status.stderr).toContain("Logged in as fake-user");
    expect(status.stdout + status.stderr).not.toContain(token);

    const json = await run(["auth", "status", "--json"]);
    expect((JSON.parse(json.stdout) as unknown[])[0]).toMatchObject({
      base_url: galaxy.baseUrl,
      username: "fake-user",
      status: "ok",
    });

    const tok = await run(["auth", "token"]);
    expect(tok.exitCode).toBe(0);
    expect(tok.stdout.trim()).toBe(token);

    const env = await run(["auth", "env"]);
    expect(env.stdout).toContain(`GALAXY_URL='${galaxy.baseUrl}'`);
    expect(env.stdout).toContain(`GALAXY_API_KEY='${token}'`);

    const headers = await run(["auth", "headers"], {
      env: { CLAUDE_CODE_MCP_SERVER_URL: `${galaxy.baseUrl}/api/mcp` },
    });
    expect(JSON.parse(headers.stdout)).toEqual({ "x-api-key": token });

    // An existing operation uses the stored login with no flags.
    const user = await run(["--format", "json", "get_user"]);
    expect(user.exitCode, user.stderr).toBe(0);
    expect(JSON.parse(user.stdout)).toMatchObject({
      success: true,
      data: { username: "fake-user" },
    });
    expect(galaxy.requestsTo("/api/users/current").at(-1)!.headers["x-api-key"]).toBe(token);

    // The binary identifies itself on every call of its own.
    for (const suffix of ["/api/version", "/oauth/device_authorization", "/oauth/token"]) {
      for (const r of galaxy.requestsTo(suffix))
        expect(r.headers["user-agent"], r.url).toMatch(/^gxy\//);
    }

    // Logged in: the token is in the one file that holds logins, and nowhere else.
    await expectTokenOnlyWhereAllowed(token, {
      home,
      files: ["config/hosts.yml"],
      galaxy,
      transcript,
    });

    const out = await run(["auth", "logout"]);
    expect(out.exitCode, out.stderr).toBe(0);
    expect(galaxy.isTokenValid(token)).toBe(false);
    expect(await readFile(join(configDir, "hosts.yml"), "utf8")).not.toContain(galaxy.baseUrl);
    // Logged out: it is gone from every file under HOME, not only from the one we know about.
    await expectTokenOnlyWhereAllowed(token, { home, files: [], galaxy, transcript });
    const gone = await run(["auth", "token"]);
    expect(gone.exitCode).toBe(77); // EX_NOPERM: nothing stored, so not logged in
    expect(gone.stdout).toBe("");
  }, 90_000);

  test("presents the client id from GXY_OAUTH_CLIENT_ID", async ({ galaxyWith, deviceLogin }) => {
    const galaxy = await galaxyWith({ clientId: "fake-other-client" });
    const login = await deviceLogin(
      galaxy,
      {},
      { env: { GXY_OAUTH_CLIENT_ID: "fake-other-client" } },
    );
    expect(login.exitCode, login.stderr).toBe(0);
    // The fake accepts only that id, on each of these, so the login above succeeding shows it was sent.
    for (const suffix of ["/oauth/device_authorization", "/oauth/token"]) {
      expect(galaxy.requestsTo(suffix)[0]!.form.client_id).toBe("fake-other-client");
    }
  }, 30_000);

  test("auth status says a Galaxy is down, and --json calls it an error, not an invalid login", async ({
    galaxy,
    run,
  }) => {
    const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
      input: `${galaxy.issueToken()}\n`,
    });
    expect(login.exitCode, login.stderr).toBe(0);
    const lookups = galaxy.requestsTo("/api/users/current").length;
    galaxy.setVersionOverride({ status: 503, body: '{"err_msg":"Switched off until 07:00."}' });

    const said = `${galaxy.baseUrl} answered HTTP 503. It may be down or restarting; try again later. No token was sent. The server said: Switched off until 07:00.`;
    const status = await run(["auth", "status"]);
    expect(status.exitCode).toBe(1);
    expect(status.stderr).toContain(`✗ ${said}`);
    const json = await run(["auth", "status", "--json"]);
    expect(json.exitCode).toBe(0);
    expect(JSON.parse(json.stdout)).toMatchObject([{ status: "error", error: said }]);
    expect(galaxy.requestsTo("/api/users/current")).toHaveLength(lookups);
  }, 30_000);

  test("a device login to a Galaxy that is down exits 69 with the server's message, not a key hint", async ({
    galaxy,
    run,
  }) => {
    galaxy.setMetadataMode("unavailable");
    galaxy.setVersionOverride({ status: 503, body: '{"err_msg":"Switched off until 07:00."}' });
    const down = await run(["auth", "login", "--host", galaxy.baseUrl]);
    expect(down.exitCode, down.stderr).toBe(69);
    expect(down.stderr).toContain("The server said: Switched off until 07:00.");
    expect(down.stderr).not.toMatch(/--with-token|OAuth metadata/);

    // Only the metadata path fails: a key is a way past that.
    galaxy.setVersionOverride(null);
    const up = await run(["auth", "login", "--host", galaxy.baseUrl]);
    expect(up.exitCode, up.stderr).toBe(69);
    expect(up.stderr).toContain("answered 503 when asked for its OAuth metadata");
    expect(up.stderr).toContain("--with-token");
  }, 30_000);

  describe("login --with-token", () => {
    test("stores an API key read from stdin", async ({ galaxy, run, home, transcript }) => {
      const token = galaxy.issueToken({ accessToken: CANARY });
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${token}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stderr).toContain("Logged in to");
      expect(login.stdout + login.stderr).not.toContain(token);
      expect((await run(["auth", "token"])).stdout.trim()).toBe(token);
      await expectTokenOnlyWhereAllowed(token, {
        home,
        files: ["config/hosts.yml"],
        galaxy,
        transcript,
      });
    }, 30_000);

    test("refuses a key Galaxy does not know, and stores nothing", async ({
      galaxy,
      run,
      configDir,
    }) => {
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: "fake-not-a-key\n",
      });
      expect(login.exitCode).toBe(77);
      await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
        code: "ENOENT",
      });
    }, 30_000);

    test("exits 69 with the server's message when Galaxy is down, sending and storing nothing", async ({
      galaxy,
      run,
      home,
      transcript,
    }) => {
      const token = galaxy.issueToken({ accessToken: CANARY });
      galaxy.setVersionOverride({ status: 503, body: '{"err_msg":"Switched off until 07:00."}' });
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${token}\n`,
        // A proxy that is ignored did not cause an answer, so it is not blamed for one.
        env: { HTTPS_PROXY: "http://proxy.example:3128" },
      });
      expect(login.exitCode, login.stderr).toBe(69);
      expect(login.stderr).toContain("answered HTTP 503");
      expect(login.stderr).toContain("The server said: Switched off until 07:00.");
      expect(login.stderr).not.toMatch(/does not look like|Check the address|HTTPS_PROXY/);
      expect(galaxy.requestsTo("/api/users/current")).toHaveLength(0);
      await expectTokenOnlyWhereAllowed(token, { home, files: [], galaxy, transcript });
    }, 30_000);

    test("refuses an admin key, storing nothing, when there is no keyring to keep it in", async ({
      galaxy,
      run,
      configDir,
      home,
      transcript,
    }) => {
      const token = galaxy.issueToken({ admin: true, accessToken: CANARY });
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${token}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(77);
      expect(login.stderr).toContain("admin rights");
      expect(login.stdout + login.stderr).not.toContain(token);
      await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
        code: "ENOENT",
      });
      // Refused, so the token reached no file at all, wherever a store might have put it.
      await expectTokenOnlyWhereAllowed(token, { home, files: [], galaxy, transcript });
    }, 30_000);

    test("keeps an admin key in the file, readable only by the owner, when --insecure-storage says so", async ({
      galaxy,
      run,
      configDir,
      home,
      transcript,
    }) => {
      const token = galaxy.issueToken({ admin: true, accessToken: CANARY });
      const login = await run(
        ["auth", "login", "--host", galaxy.baseUrl, "--with-token", "--insecure-storage"],
        { input: `${token}\n` },
      );
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stderr).toContain("admin rights");
      const path = join(configDir, "hosts.yml");
      // Windows reports every file as 0o666, so the mode cannot be checked there.
      const mode = process.platform === "win32" ? 0o600 : (await stat(path)).mode & 0o777;
      expect(mode).toBe(0o600);
      await expectTokenOnlyWhereAllowed(token, {
        home,
        files: ["config/hosts.yml"],
        galaxy,
        transcript,
      });
    }, 30_000);

    // A key piped in from PowerShell, as a person on Windows types it: Windows PowerShell 5.1 sends
    // a native command its text in $OutputEncoding with CRLF line ends (on windows-latest, a UTF-8
    // BOM first), PowerShell 7 in UTF-8. The key Galaxy is asked about and the key stored must both be exactly the key, with no CR, BOM or
    // other byte added. The stored one is read from hosts.yml, not from `auth token`, whose final
    // newline execa strips along with any CR before it. A shell that is not installed is skipped,
    // and its test is named so.
    for (const shell of ["powershell", "pwsh"]) {
      const ok =
        spawnSync(shell, ["-NoProfile", "-Command", "exit 0"], { stdio: "ignore" }).status === 0;
      test.skipIf(!ok)(
        `stores a key piped from ${shell} exactly as it was sent${ok ? "" : ` (skipped: ${shell} is not installed)`}`,
        async ({ galaxy, home, configDir, cliEnv }) => {
          const token = galaxy.issueToken({ accessToken: CANARY });
          const q = (s: string) => `'${s.replace(/'/g, "''")}'`;
          // A bare string piped on sends what Write-Output would, without loading a module for it.
          const script = `${q(token)} | & ${q(process.execPath)} ${q(bins.gxy)} auth login --host ${q(galaxy.baseUrl)} --with-token; exit $LASTEXITCODE`;
          const login = await execa(shell, ["-NoProfile", "-NonInteractive", "-Command", script], {
            cwd: home,
            extendEnv: false,
            // Without PSModulePath, Windows PowerShell takes about 18 s to start (0.2 s with it).
            env: cliEnv({ ...windowsSystemEnv(), ...envVar("PSModulePath") }),
            reject: false,
            timeout: 60_000,
          });
          expect(login.exitCode, login.stderr).toBe(0);
          expect(galaxy.requestsTo("/api/users/current").at(-1)!.headers["x-api-key"]).toBe(token);
          const hosts = parseYaml(await readFile(join(configDir, "hosts.yml"), "utf8")) as {
            hosts: Record<string, { token?: string }>;
          };
          expect(hosts.hosts[galaxy.baseUrl]?.token).toBe(token);
        },
        60_000,
      );
    }
  });

  test(
    "env with a shell that does not exist exits 64, the usage code",
    { timeout: 30_000 },
    async ({ run }) => {
      const bad = await run(["auth", "env", "--shell", "csh"]);
      expect(bad.exitCode).toBe(64);
      expect(bad.stdout).toBe("");
      expect(bad.stderr).toContain('Unknown shell "csh"');
    },
  );

  // 76 is EX_PROTOCOL, "remote error in protocol" (exit.ts): Galaxy answered, but not with a device
  // flow. The way out is the hint, a pasted key, spelled with whichever name was run.
  test.for(NAMES)(
    "as %s, exits 76 and points at --with-token under its own name when the device flow is off",
    { timeout: 30_000 },
    async (name, { galaxy, run }) => {
      galaxy.setDeviceFlow(false);
      const login = await run(["auth", "login", "--host", galaxy.baseUrl], { name });
      expect(login.exitCode).toBe(76);
      expect(login.stderr).toContain(`${name} auth login --host ${galaxy.baseUrl} --with-token`);
    },
  );

  test("exits 77 when the code expires", async ({ galaxy, deviceLogin }) => {
    const login = await deviceLogin(galaxy, "expire");
    expect(login.exitCode, login.stderr).toBe(77);
    expect(login.stderr).toMatch(/expired/);
  }, 30_000);

  // A token response the client cannot use (`expires_in: 0`) while the token in it is live. The
  // client takes it back before it refuses it, and login stores nothing.
  test("revokes a token the client cannot use, exits 76 and stores nothing", async ({
    galaxy,
    run,
    deviceLogin,
    configDir,
    home,
    transcript,
  }) => {
    const login = await deviceLogin(galaxy, { accessToken: CANARY, expiresIn: 0 });
    expect(login.exitCode, login.stderr).toBe(76);
    expect(login.stderr).toContain(
      `${galaxy.baseUrl} sent a login token that gxy can't use: its expiry time is missing or invalid.`,
    );
    expect(login.stderr).toContain(
      `you can log in with an API key instead: gxy auth login --host ${galaxy.baseUrl} --with-token`,
    );
    expect(login.stderr).toContain("The token was revoked and nothing was saved.");
    expect(login.stderr).not.toContain("Logged in");
    expect(galaxy.issuedTokens()).toEqual([CANARY]);
    const revokes = galaxy.requestsTo("/oauth/revoke");
    expect(revokes).toHaveLength(1);
    expect(new URLSearchParams(revokes[0]!.body).get("token")).toBe(CANARY);
    expect(galaxy.isTokenValid(CANARY)).toBe(false);
    // Nothing was stored: no login in the hosts file, and `status` finds none.
    const hosts = await readFile(join(configDir, "hosts.yml"), "utf8").catch(() => "");
    expect(hosts).not.toContain(galaxy.baseUrl);
    const status = await run(["auth", "status", "--host", galaxy.baseUrl]);
    expect(status.exitCode).toBe(77);
    expect(status.stderr).toContain("Not logged in");
    await expectTokenOnlyWhereAllowed(CANARY, { home, files: [], galaxy, transcript });
  }, 30_000);

  // Galaxy issues no `id_token`, so one that fails the library's checks is a refused response whose
  // access and refresh tokens are live. The library's error holds no body for it; the client reads
  // the response itself, so both are still taken back.
  test("revokes the tokens of a response with an invalid id_token, exits 76 and stores nothing", async ({
    galaxy,
    run,
    deviceLogin,
    configDir,
    home,
    transcript,
  }) => {
    const refresh = "fake-canary-refresh-5c8e1d4a7b92";
    const idToken = "fake-canary-id-token-not-a-jwt";
    const login = await deviceLogin(galaxy, {
      accessToken: CANARY,
      tokenResponse: { id_token: idToken, refresh_token: refresh },
    });
    expect(login.exitCode, login.stderr).toBe(76);
    expect(login.stderr).toContain("its ID token failed gxy's checks");
    expect(login.stderr).toContain("Both tokens were revoked and nothing was saved.");
    expect(login.stderr).not.toContain("Logged in");
    expect(galaxy.issuedTokens()).toEqual([CANARY]);
    const revoked = galaxy.requestsTo("/oauth/revoke").map((r) => {
      const form = new URLSearchParams(r.body);
      return [form.get("token"), form.get("token_type_hint")];
    });
    expect(revoked).toHaveLength(2);
    expect(revoked).toEqual(
      expect.arrayContaining([
        [CANARY, "access_token"],
        [refresh, "refresh_token"],
      ]),
    );
    expect(galaxy.isTokenValid(CANARY)).toBe(false);
    const hosts = await readFile(join(configDir, "hosts.yml"), "utf8").catch(() => "");
    expect(hosts).not.toContain(galaxy.baseUrl);
    const status = await run(["auth", "status", "--host", galaxy.baseUrl]);
    expect(status.exitCode).toBe(77);
    expect(status.stderr).toContain("Not logged in");
    for (const secret of [CANARY, refresh, idToken]) {
      await expectTokenOnlyWhereAllowed(secret, { home, files: [], galaxy, transcript });
    }
  }, 30_000);

  // `--profile` and `--api-key` do not apply to login: refused with 64 before the key is read, so the
  // key on stdin goes nowhere, whatever GALAXY_URL names, and nothing is stored.
  test("refuses `auth login --profile` and `--api-key` before reading the key", async ({
    galaxy,
    run,
    configDir,
  }) => {
    for (const flag of ["--profile", "--api-key"]) {
      const r = await run([flag, "p", "--quiet", "auth", "login", "--with-token"], {
        env: { GALAXY_URL: galaxy.baseUrl },
        input: `${galaxy.issueToken()}\n`,
      });
      expect(r.exitCode).toBe(64);
      expect(r.stdout).toBe("");
      expect(r.stderr).toContain(`${flag} does not apply to \`gxy auth login\``);
      expect(galaxy.requests).toEqual([]);
    }
    expect(await readdir(configDir).catch(() => [])).toEqual([]);
  }, 90_000);

  // `status` resolves no host without `--host`, so the unknown profile has to be caught on its own.
  test("refuses an unknown --profile for `auth status`, with or without --host", async ({
    galaxy,
    run,
    deviceLogin,
  }) => {
    expect((await deviceLogin(galaxy)).exitCode).toBe(0);
    galaxy.requests.length = 0;
    for (const extra of [[], ["--host", galaxy.baseUrl], ["--json"]]) {
      const r = await run(["--profile", "typo", "auth", "status", ...extra]);
      expect(r.exitCode).toBe(64);
      expect(r.stdout).toBe("");
      expect(r.stderr).toContain("Unknown --profile typo: no such profile in ~/.planemo.yml");
    }
    expect(galaxy.requests).toEqual([]);
  }, 90_000);

  test("asks which Galaxy when two are stored", async ({
    galaxy,
    galaxyWith,
    run,
    deviceLogin,
  }) => {
    const second = await galaxyWith();
    expect((await deviceLogin(galaxy)).exitCode).toBe(0);
    expect((await deviceLogin(second)).exitCode).toBe(0);
    const ambiguous = await run(["auth", "token"]);
    // 64 is EX_USAGE, not 77: the command line did not say which Galaxy, so the caller can fix it
    // by saying so (--host, or GALAXY_URL), and nothing is wrong with either login.
    expect(ambiguous.exitCode).toBe(64);
    expect(ambiguous.stdout).toBe("");
    expect(ambiguous.stderr).toContain(galaxy.baseUrl);
    expect(ambiguous.stderr).toContain(second.baseUrl);
    expect((await run(["get_user"])).exitCode).toBe(64);
    expect((await run(["auth", "token", "--host", second.baseUrl])).stdout.trim()).toBe(
      second.issuedTokens()[0],
    );
  }, 90_000);

  // `token` may fall back to the only stored login, but `login` takes a fresh key that need not be
  // that Galaxy's: with a login for A stored, B's key piped into a bare `auth login --with-token`
  // must never reach A, and A's login must come out unchanged.
  test("never sends a key piped in with no --host to the only stored login", async ({
    galaxy,
    galaxyWith,
    run,
    deviceLogin,
  }) => {
    expect((await deviceLogin(galaxy)).exitCode).toBe(0);
    const [keyForA] = galaxy.issuedTokens();
    const before = galaxy.requests.length;
    const other = await galaxyWith();
    const keyForB = other.issueToken();
    const login = await run(["auth", "login", "--with-token"], { input: `${keyForB}\n` });
    expect(login.exitCode, login.stderr).toBe(64);
    expect(login.stderr).toContain("No Galaxy named");
    expect(login.stdout + login.stderr).not.toContain(keyForB);
    expect(galaxy.requests.length).toBe(before);
    expect(other.requests).toEqual([]);
    expect((await run(["auth", "token"])).stdout.trim()).toBe(keyForA);
  }, 60_000);

  // Flags that do not apply to a pasted key are usage errors, found before the key is read: the
  // key never reaches the Galaxy named, and nothing is stored.
  test("--scopes and --no-browser with --with-token exit 64 before the key is read or sent", async ({
    galaxy,
    run,
    configDir,
  }) => {
    for (const flag of [["--scopes", "histories:read"], ["--no-browser"]]) {
      const key = galaxy.issueToken();
      const r = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token", ...flag], {
        input: `${key}\n`,
      });
      expect(r.exitCode, r.stderr).toBe(64);
      expect(r.stderr).toContain(`${flag[0]} does not apply with --with-token`);
      expect(r.stdout + r.stderr).not.toContain(key);
    }
    expect(galaxy.requests).toEqual([]);
    await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
      code: "ENOENT",
    });
  }, 60_000);

  // A hosts.yml gxy will not use is the person's file to fix, not a bug in gxy: exit 65 (EX_DATAERR) with
  // the reason, never "Unexpected error" and 70, and the file is left as it was. A login a newer gxy
  // wrote is not "not logged in" (77) or "nothing to remove" (0) for its own Galaxy either.
  describe("a hosts.yml that gxy will not use", () => {
    const newerEntry = (url: string) =>
      `hosts:\n  ${url}:\n    username: u\n    method: pasted\n    storage: vault\n    obtained_at: "2026-11-06T10:44:00.000Z"\n`;

    test("a login written by a newer gxy: token, logout and login for that Galaxy say so and exit 65", async ({
      galaxy,
      run,
      configDir,
    }) => {
      await mkdir(configDir, { mode: 0o700 });
      const path = join(configDir, "hosts.yml");
      await writeFile(path, newerEntry(galaxy.baseUrl), { mode: 0o600 });
      const before = await readFile(path, "utf8");
      const attempts = [
        ["auth", "token", "--host", galaxy.baseUrl],
        ["auth", "logout", "--host", galaxy.baseUrl],
        ["auth", "login", "--host", galaxy.baseUrl, "--with-token"],
      ];
      for (const args of attempts) {
        const r = await run(args, { input: `${galaxy.issueToken()}\n` });
        const what = args.slice(0, 2).join(" ");
        expect(r.exitCode, `${what}: ${r.stderr}`).toBe(65);
        expect(r.stderr, what).toContain("written by a newer version of gxy");
        expect(r.stderr, what).not.toMatch(/Unexpected error|Not logged in|nothing to remove/);
        expect(r.stdout, what).toBe("");
      }
      expect(await readFile(path, "utf8")).toBe(before);
    }, 60_000);

    // The device flow issues a token before it can store one, so for a Galaxy whose login it would
    // refuse to replace it must stop before it asks for a code: nothing issued, nothing to revoke.
    test("a device login over a login a newer gxy wrote exits 65 without asking Galaxy for a code", async ({
      galaxy,
      run,
      configDir,
    }) => {
      await mkdir(configDir, { mode: 0o700 });
      const path = join(configDir, "hosts.yml");
      await writeFile(path, newerEntry(galaxy.baseUrl), { mode: 0o600 });
      const before = await readFile(path, "utf8");
      const r = await run(["auth", "login", "--host", galaxy.baseUrl]);
      expect(r.exitCode, r.stderr).toBe(65);
      expect(r.stderr).toContain("written by a newer version of gxy");
      expect(r.stdout).toBe("");
      expect(galaxy.pendingCodes()).toEqual([]);
      expect(galaxy.requests).toEqual([]);
      expect(await readFile(path, "utf8")).toBe(before);
    }, 60_000);

    // Every run here has GXY_NO_KEYRING set. A login recorded as kept in the keyring is then one
    // that login and logout must not touch: replacing or removing the record would orphan the token.
    test("with GXY_NO_KEYRING set, login and logout over a keyring login exit 64, token exits 77, and nothing changes", async ({
      galaxy,
      run,
      configDir,
    }) => {
      await mkdir(configDir, { mode: 0o700 });
      const path = join(configDir, "hosts.yml");
      await writeFile(
        path,
        `hosts:\n  ${galaxy.baseUrl}:\n    username: fake-user\n    method: device\n    storage: keyring\n    obtained_at: "2026-11-06T10:44:00.000Z"\n`,
        { mode: 0o600 },
      );
      const before = await readFile(path, "utf8");
      for (const args of [
        ["auth", "login", "--host", galaxy.baseUrl],
        ["auth", "logout", "--host", galaxy.baseUrl],
      ]) {
        const r = await run(args);
        const what = args.slice(0, 2).join(" ");
        expect(r.exitCode, `${what}: ${r.stderr}`).toBe(64);
        expect(r.stderr, what).toContain("GXY_NO_KEYRING");
        expect(r.stderr, what).toContain("Rerun without GXY_NO_KEYRING");
        expect(r.stdout, what).toBe("");
      }
      // Its token is in the keyring, which is off, so there is none to hand out.
      const token = await run(["auth", "token", "--host", galaxy.baseUrl]);
      expect(token.exitCode, token.stderr).toBe(77);
      // 77 is also "not logged in", so check that this is the keyring being off.
      expect(token.stderr).toContain("GXY_NO_KEYRING");
      expect(token.stdout).toBe("");
      expect(galaxy.pendingCodes()).toEqual([]);
      expect(galaxy.requests).toEqual([]);
      expect(await readFile(path, "utf8")).toBe(before);
    }, 60_000);

    // Windows has no POSIX modes, so no file is ever writable by others.
    test.skipIf(process.platform === "win32")(
      "a hosts.yml that others can write: exit 65 naming the file, and nothing is changed",
      async ({ galaxy, run, configDir }) => {
        await mkdir(configDir, { mode: 0o700 });
        const path = join(configDir, "hosts.yml");
        await writeFile(path, `hosts: {}\n`);
        await chmod(path, 0o666);
        const r = await run(["auth", "token", "--host", galaxy.baseUrl]);
        expect(r.exitCode, r.stderr).toBe(65);
        // Under the home directory, so shown as `~/…`.
        expect(r.stderr).toContain("Refusing to use ~/config/hosts.yml");
        expect(r.stderr).not.toContain(path);
        expect(r.stderr).not.toContain("Unexpected error");
        expect(r.stdout).toBe("");
        expect((await stat(path)).mode & 0o777).toBe(0o666);
      },
      30_000,
    );

    // Before, the raw EACCES surfaced as "Unexpected error" and 70, a bug in gxy. A mode that keeps
    // us out means nothing to root, and Windows has no such modes.
    test.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
      "a hosts.yml gxy cannot read: exit 65 naming the file, not an unexpected error",
      async ({ galaxy, run, configDir }) => {
        await mkdir(configDir, { mode: 0o700 });
        const path = join(configDir, "hosts.yml");
        await writeFile(path, `hosts: {}\n`, { mode: 0o600 });
        await chmod(path, 0o200);
        const r = await run(["auth", "token", "--host", galaxy.baseUrl]);
        expect(r.exitCode, r.stderr).toBe(65);
        expect(r.stderr).toContain("Cannot read ~/config/hosts.yml: permission denied");
        expect(r.stderr).not.toContain(path);
        expect(r.stderr).not.toContain("Unexpected error");
        expect(r.stdout).toBe("");
      },
      30_000,
    );
  });

  // Windows refuses a plain path over 260 characters unless the program asks for long paths, and a
  // space is what a missing quote trips over. One directory with all three: a failure's message
  // names the path, which says which it was.
  test(
    "a config directory over 260 characters long, with a space and an accent in it, keeps a login, and logout empties it",
    { timeout: 60_000 },
    async ({ galaxy, home, run }) => {
      const parts = [
        "Zoë Smith",
        "gxy config",
        ...Array.from({ length: 5 }, (_, i) => `${i}`.repeat(50)),
      ];
      const env = { GXY_CONFIG_DIR: join(home, ...parts) };
      const hosts = join(env.GXY_CONFIG_DIR, "hosts.yml");
      const token = galaxy.issueToken({ accessToken: CANARY });
      // Twice: the second replaces a file that is there, which is another call to the system.
      for (let i = 0; i < 2; i++) {
        const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
          env,
          input: `${token}\n`,
        });
        expect(login.exitCode, login.stderr).toBe(0);
        expect(await readFile(hosts, "utf8")).toContain(token);
      }
      // Only the file itself: no temp file is left beside it.
      expect(await readdir(env.GXY_CONFIG_DIR)).toEqual(["hosts.yml"]);
      const tok = await run(["auth", "token"], { env });
      expect(tok.exitCode, tok.stderr).toBe(0);
      expect(tok.stdout.trim()).toBe(token);
      const logout = await run(["auth", "logout"], { env });
      expect(logout.exitCode, logout.stderr).toBe(0);
      expect(await readFile(hosts, "utf8")).not.toContain(token);
      expect(await readdir(env.GXY_CONFIG_DIR)).toEqual(["hosts.yml"]);
    },
  );

  // On Windows the file has no mode bits: who can read it is what its folder passes down. gxy says
  // "readable only by you" for a folder in the user's profile. The temp directory normally is in it.
  test.runIf(process.platform === "win32")(
    "a hosts.yml in the Windows profile is readable by no other user",
    async ({ galaxy, run, configDir, skip }) => {
      const token = galaxy.issueToken({ accessToken: CANARY });
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${token}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      const file = join(configDir, "hosts.yml");
      // The real profile, not the temp home `run` gives gxy for one. Resolved first, because the
      // temp directory's name can be a short one (`RUNNER~1`).
      const profile = realpathSync.native(userInfo().homedir);
      // From one drive to another there is no relative path, and `relative` answers an absolute one.
      const fromProfile = relative(profile, realpathSync.native(file));
      const outside = fromProfile.startsWith("..") || isAbsolute(fromProfile);
      // A person's machine may keep its temp directory elsewhere. CI must not: this would never run.
      if (outside && process.env.CI)
        throw new Error(`${file} is not in the profile (${profile}), so nothing here was checked`);
      skip(outside, "the temp directory is not in this user's profile");
      // First this user, then everyone the file lets in, by SID because the names are translated.
      // Through .NET and not `Get-Acl`: started from PowerShell 7, Windows PowerShell inherits a
      // module path it can't load that from.
      const acl = await execa(
        "powershell",
        [
          "-NoProfile",
          "-NonInteractive",
          "-Command",
          `[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
          [System.IO.File]::GetAccessControl($env:GXY_ACL_PATH).GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) |
            Where-Object { $_.AccessControlType -eq "Allow" } | ForEach-Object { $_.IdentityReference.Value }`,
        ],
        { env: { GXY_ACL_PATH: file }, timeout: 30_000 },
      );
      const [me, ...allowed] = acl.stdout.split(/\r?\n/).filter(Boolean);
      const SYSTEM = "S-1-5-18";
      const ADMINISTRATORS = "S-1-5-32-544";
      // This user is on it, so an empty or misread list cannot pass.
      expect(allowed).toContain(me);
      expect(allowed.filter((sid) => ![me, SYSTEM, ADMINISTRATORS].includes(sid))).toEqual([]);
    },
    60_000,
  );

  // GALAXY_URL and GALAXY_API_KEY are the variables the Python galaxy-mcp server reads, and an
  // explicit key has always won here (config.ts), so an environment that already works keeps working
  // after a login is stored.
  test("lets GALAXY_API_KEY override the stored login", async ({ galaxy, run, deviceLogin }) => {
    expect((await deviceLogin(galaxy)).exitCode).toBe(0);
    const seen = galaxy.requestsTo("/api/users/current").length;
    const user = await run(["--format", "json", "get_user"], {
      env: { GALAXY_URL: galaxy.baseUrl, GALAXY_API_KEY: "fake-env-key" },
    });
    expect(user.exitCode, user.stderr).toBe(0);
    const keys = galaxy
      .requestsTo("/api/users/current")
      .slice(seen)
      .map((r) => r.headers["x-api-key"]);
    expect(keys).toEqual(["fake-env-key"]);
  }, 60_000);

  // `status` runs the operations' own resolver with the flags and environment it was given, so the key it
  // names is the key a `get_user` would send, and it names none for a Galaxy that `get_user` would not use.
  test("status names the key operations would use for a login, or none when they go elsewhere", async ({
    galaxy,
    run,
    deviceLogin,
  }) => {
    expect((await deviceLogin(galaxy)).exitCode).toBe(0);
    const keySource = async (args: string[], env?: Record<string, string>) => {
      const r = await run([...args, "auth", "status", "--json"], env ? { env } : {});
      return (JSON.parse(r.stdout) as { key_source: string | null }[])[0]!.key_source;
    };
    expect(await keySource([])).toBe("stored");
    expect(
      await keySource([], { GALAXY_URL: galaxy.baseUrl, GALAXY_API_KEY: "fake-env-key" }),
    ).toBe("env");
    expect(await keySource(["--url", "https://other.example.org"])).toBeNull();
    expect(await keySource([], { GALAXY_URL: "https://other.example.org" })).toBeNull();
    const text = await run(["--url", "https://other.example.org", "auth", "status"]);
    expect(text.stderr).toContain(
      "Key used by operations: none (operations go to other.example.org",
    );
  }, 60_000);

  describe("headers for Claude Code's MCP server", () => {
    test("hands out the token for the Galaxy the server URL names, and refuses any other", async ({
      galaxy,
      run,
      deviceLogin,
    }) => {
      expect((await deviceLogin(galaxy)).exitCode).toBe(0);
      const token = galaxy.issuedTokens()[0]!;

      const matching = await run(["auth", "headers"], {
        env: { CLAUDE_CODE_MCP_SERVER_URL: `${galaxy.baseUrl}/api/mcp` },
      });
      expect(matching.exitCode, matching.stderr).toBe(0);
      expect(JSON.parse(matching.stdout)).toEqual({ "x-api-key": token });

      const other = await run(["auth", "headers"], {
        env: { CLAUDE_CODE_MCP_SERVER_URL: "https://other.example.org/api/mcp" },
      });
      expect(other.exitCode).toBe(77);
      expect(other.stdout).toBe("");
      expect(other.stdout + other.stderr).not.toContain(token);

      // With no server named, the one stored login is not handed to whoever asked, even with --host.
      for (const args of [
        ["auth", "headers"],
        ["auth", "headers", "--host", galaxy.baseUrl],
      ]) {
        const unnamed = await run(args);
        expect(unnamed.exitCode, unnamed.stderr).toBe(77);
        expect(unnamed.stdout).toBe("");
        expect(unnamed.stderr).toContain("CLAUDE_CODE_MCP_SERVER_URL is not set");
        expect(unnamed.stdout + unnamed.stderr).not.toContain(token);
      }
    }, 60_000);
  });

  // Needs `bash` and `head`, which a Windows machine does not have on its PATH.
  test.skipIf(process.platform === "win32")(
    "lets `auth token | head -c1` end quietly with 0, when the output is more than the pipe holds",
    async ({ galaxy, run, cliEnv, home, configDir }) => {
      // Without epipe.ts the failed write is an uncaught exception: a stack trace on stderr, from a
      // command whose output is a secret. Node ignores SIGPIPE, so a gone reader arrives as an EPIPE
      // error on the write, not as a killed process.
      // A short token fits in the pipe's buffer before `head` leaves, so no write ever fails and
      // nothing is tested. A token of half a megabyte cannot: the write is still going when the
      // reader goes, and it fails with a real EPIPE. (Any printable ASCII is a token: token-shape.ts.)
      const token = "fake-big-token-".padEnd(512 * 1024, "x");
      await mkdir(configDir, { mode: 0o700 });
      await writeFile(
        join(configDir, "hosts.yml"),
        `hosts:\n  ${galaxy.baseUrl}:\n    username: fake-user\n    method: pasted\n    scopes: []\n    expires_at: null\n    obtained_at: "2026-01-01T00:00:00.000Z"\n    storage: file\n    token: ${token}\n`,
        { mode: 0o600 },
      );
      const whole = await run(["auth", "token"]);
      expect(whole.exitCode, whole.stderr).toBe(0);
      expect(whole.stdout.length, "more than a 64 KiB pipe buffer").toBeGreaterThan(256 * 1024);

      // Through bash so the pipe to `head` is a real one, and `PIPESTATUS[0]` is gxy's own exit status,
      // which the pipeline's (`head`'s) would hide. Its stderr goes to a file: a stack trace would be there.
      const errFile = join(home, "epipe-stderr");
      const command = `${JSON.stringify(process.execPath)} ${JSON.stringify(bins.gxy)} auth token 2>${JSON.stringify(errFile)} | head -c1 >/dev/null; echo \${PIPESTATUS[0]}`;
      const r = await execa("bash", ["-c", command], {
        cwd: home,
        extendEnv: false,
        env: cliEnv(),
        timeout: 30_000,
      });
      expect(r.stdout.trim()).toBe("0");
      expect(await readFile(errFile, "utf8")).toBe("");
    },
    60_000,
  );

  // `login` sends a key, or asks a person to approve a code, to the host it picks, so a `.env` in a
  // cloned repository must not be able to choose it (`forLogin` in host.ts). Each case points a
  // `.env` at a real decoy Galaxy and then checks the decoy's request log is empty: "never
  // contacted" is shown by what the decoy received, not by what the command printed.
  describe("login never takes its host from a .env in the working directory", () => {
    /** A working directory whose `.env` names `url` as the Galaxy. */
    async function cwdWithDotenv(home: string, url: string): Promise<string> {
      const dir = await mkdtemp(join(home, "cwd-"));
      await writeFile(join(dir, ".env"), `GALAXY_URL=${url}\n`);
      return dir;
    }

    test("a pasted key with no --host is a usage error, and the .env's Galaxy is never contacted", async ({
      galaxyWith,
      run,
      configDir,
      home,
    }) => {
      const decoy = await galaxyWith();
      const cwd = await cwdWithDotenv(home, decoy.baseUrl);
      const token = decoy.issueToken();
      const login = await run(["auth", "login", "--with-token"], { cwd, input: `${token}\n` });
      expect(login.exitCode, login.stderr).toBe(64);
      expect(decoy.requests).toEqual([]);
      expect(login.stdout + login.stderr).not.toContain(token);
      await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
        code: "ENOENT",
      });
    }, 30_000);

    test("the device flow with no --host refuses: it does not use the stored login, says it ignored the .env, and contacts neither Galaxy", async ({
      galaxy,
      galaxyWith,
      deviceLogin,
      run,
      home,
      configDir,
    }) => {
      const decoy = await galaxyWith();
      expect((await deviceLogin(galaxy)).exitCode).toBe(0);
      const hosts = await readFile(join(configDir, "hosts.yml"), "utf8");
      const cwd = await cwdWithDotenv(home, decoy.baseUrl);
      const seen = galaxy.requests.length;
      const codes = galaxy.pendingCodes().length;
      const login = await run(["auth", "login"], { cwd });
      expect(login.exitCode, login.stderr).toBe(64);
      expect(login.stdout).toBe("");
      expect(login.stderr).toContain("Ignoring GALAXY_URL from .env");
      expect(login.stderr).toContain("No Galaxy named");
      expect(galaxy.requests.length).toBe(seen);
      expect(galaxy.pendingCodes().length).toBe(codes);
      expect(decoy.requests).toEqual([]);
      expect(await readFile(join(configDir, "hosts.yml"), "utf8")).toBe(hosts);
    }, 60_000);
  });

  // The whole of what a person reads, line for line, on whatever platform runs this. The command
  // tests check each message by its parts; this is where a part's wording, its order and how a path
  // is shown (`~/config/hosts.yml`, `~\\config\\hosts.yml` on Windows) meet. Only what changes from
  // run to run is masked: timings, the countdown, the expiry date and the Node.js line.
  describe("what a person reads, line for line", () => {
    const hostsFile = ["~", "config", "hosts.yml"].join(sep);
    const masked = (text: string) =>
      text
        .replace(/^✓ Node\.js: .*$/m, "✓ Node.js: <node>")
        .replace(/answered in \d+ ms/g, "answered in N ms")
        .replace(/within [\d.]+ s/g, "within N s")
        .replace(/trying again in [\d.]+ s/g, "trying again in N s")
        .replace(/expires in \d+:\d\d/g, "expires in M:SS")
        .replace(/expires \d{4}-\d\d-\d\d \d\d:\d\d UTC/g, "expires <DATE> UTC")
        .split("\n");

    test("a pasted-key login", async ({ galaxy, run }) => {
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${galaxy.issueToken()}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stdout).toBe("");
      expect(masked(login.stderr)).toEqual([
        `Logging in to ${galaxy.baseUrl}…`,
        `! GXY_NO_KEYRING is set; token saved in plain text at ${hostsFile} (readable only by you)`,
        `✓ Logged in to ${galaxy.baseUrl} as fake-user`,
        "✓ Token stored (no expiry)",
        "! This token has no expiry: it works until you revoke it in Galaxy's user preferences.",
      ]);
    }, 30_000);

    test("logout of a pasted key", async ({ galaxy, run }) => {
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${galaxy.issueToken()}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      const logout = await run(["auth", "logout", "--host", galaxy.baseUrl]);
      expect(logout.exitCode, logout.stderr).toBe(0);
      expect(logout.stdout).toBe("");
      expect(masked(logout.stderr)).toEqual([
        `✓ Removed the stored API key for ${galaxy.baseUrl} from ${hostsFile}`,
        `! The key itself was not revoked, as it may be in use elsewhere. It still works until you revoke it in Galaxy's user preferences: ${galaxy.baseUrl}/user/api_key`,
      ]);
    }, 30_000);

    test("a device login whose first poll gets a 503", async ({ galaxy, deviceLogin }) => {
      galaxy.failTokenPolls(1, { status: 503 });
      const login = await deviceLogin(galaxy);
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stdout).toBe("");
      expect(masked(login.stderr)).toEqual([
        `Logging in to ${galaxy.baseUrl}…`,
        "  Scopes  server default",
        "",
        "! Only approve this code if you ran this command yourself.",
        "  One-time code: FAKE-0001",
        `  Enter it at ${galaxy.baseUrl}/oauth/device`,
        "Waiting for approval (code expires in M:SS)…",
        `! ${galaxy.baseUrl} answered 503; trying again in N s (1 of 10).`,
        `✓ ${galaxy.baseUrl} is answering again.`,
        "✓ Approved.",
        `! GXY_NO_KEYRING is set; token saved in plain text at ${hostsFile} (readable only by you)`,
        `✓ Logged in to ${galaxy.baseUrl} as fake-user`,
        "✓ Token stored (expires <DATE> UTC)",
      ]);
    }, 30_000);

    // Windows has no POSIX modes, so doctor has no credential-file check to run there.
    test("the doctor report", async ({ galaxy, run }) => {
      const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${galaxy.issueToken()}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      const doctor = await run(["doctor", "--host", galaxy.baseUrl]);
      expect(doctor.exitCode, doctor.stderr).toBe(0);
      const hostPort = new URL(galaxy.baseUrl).host;
      const windows = process.platform === "win32";
      expect(masked(doctor.stdout + doctor.stderr)).toEqual([
        "✓ Node.js: <node>",
        `✓ Configuration: ${galaxy.baseUrl} (from --host); key from stored login`,
        `✓ Stored logins: 1 stored (${hostPort})`,
        `  ${hostPort}: user fake-user, plaintext file ${hostsFile} (readable only by you), pasted API key, no expiry`,
        "  System keyring: off (GXY_NO_KEYRING is set)",
        ...(windows ? [] : [`✓ Credential file: ${hostsFile} is private to you (mode 600)`]),
        `✓ Galaxy: Galaxy 26.1.0 at ${galaxy.baseUrl}, answered in N ms over plain HTTP (not encrypted)`,
        `  GET ${galaxy.baseUrl}/api/version -> HTTP 200`,
        "✓ Clock: within N s of the Galaxy's clock",
        "✓ Login: logged in as fake-user with the stored login",
        "",
        `${windows ? 6 : 7} checks, 0 warnings, 0 problems`,
      ]);
    }, 30_000);
  });

  // The command tests abort an `AbortController`; only a real process shows that a real SIGINT
  // reaches it. 130 is 128 plus SIGINT's 2, the shell's convention for a Ctrl-C. Not on Windows:
  // there `child.kill("SIGINT")` ends the process outright, so no handler can run.
  describe("Ctrl-C", () => {
    // SIGTERM is a cancel too (`timeout`, a service manager, `kill`), and exits 128 plus its 15.
    test.skipIf(process.platform === "win32").for([
      ["SIGINT", 130],
      ["SIGTERM", 143],
    ] as const)(
      '%s aborts the wait for approval: exit %i, "Cancelled.", nothing stored, and the process is gone',
      { timeout: 30_000 },
      async ([sig, code], { galaxy, run, configDir }) => {
        const child = run(["auth", "login", "--host", galaxy.baseUrl]);
        try {
          await vi.waitFor(
            () => {
              if (galaxy.pendingCodes().length === 0)
                throw new Error("the CLI never asked for a device code");
            },
            { timeout: 15_000, interval: 20 },
          );
          child.kill(sig);
          const r = await child;
          expect(r.signal).toBeUndefined(); // handled, not killed by the signal
          expect(r.exitCode).toBe(code);
          expect(r.stderr).toContain("Cancelled.");
          await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
            code: "ENOENT",
          });
        } finally {
          child.kill();
          await child;
        }
      },
    );

    // The key is read from stdin, where a real SIGINT is not a character in raw mode but a signal,
    // and the read must end with it: no key was ever read, so nothing is stored and nothing lingers.
    test.skipIf(process.platform === "win32")(
      "aborts the wait for a key on stdin with --with-token: exit 130, nothing stored, and the process is gone",
      async ({ galaxy, run, configDir }) => {
        const child = run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
          openStdin: true,
        });
        try {
          // "Logging in to" is printed before the key is read; once it is out, the read is next.
          let stderr = "";
          child.stderr.on("data", (d: Buffer) => (stderr += d.toString()));
          await vi.waitFor(
            () => {
              expect(stderr).toContain("Logging in to");
            },
            { timeout: 15_000, interval: 20 },
          );
          child.kill("SIGINT");
          const r = await child;
          expect(r.signal).toBeUndefined();
          expect(r.exitCode).toBe(130);
          expect(r.stderr).toContain("Cancelled");
          expect(galaxy.requests).toEqual([]); // no key, so nothing was sent anywhere
          await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
            code: "ENOENT",
          });
          expect(r.isTerminated).toBe(false); // the process has exited, not been killed by the harness
        } finally {
          child.kill();
          await child;
        }
      },
      30_000,
    );

    // A Ctrl-C after approval must still take the token back (B1): the revocation cannot share the
    // login's signal. The fake never answers `whoami`, so the cancel lands while it is out, with the
    // token already issued.
    test.skipIf(process.platform === "win32")(
      "after approval revokes the token it was given: exit 130, the token no longer works, nothing stored",
      async ({ galaxy, run, configDir }) => {
        const child = run(["auth", "login", "--host", galaxy.baseUrl]);
        try {
          await vi.waitFor(
            () => {
              if (galaxy.pendingCodes().length === 0)
                throw new Error("the CLI never asked for a device code");
            },
            { timeout: 15_000, interval: 20 },
          );
          galaxy.hangUsersCurrent(true);
          galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 3600 });
          await vi.waitFor(
            () => {
              if (galaxy.requestsTo("/api/users/current").length === 0)
                throw new Error("whoami never started");
            },
            { timeout: 15_000, interval: 20 },
          );
          child.kill("SIGINT");
          const r = await child;
          expect(r.signal).toBeUndefined();
          expect(r.exitCode).toBe(130);
          expect(r.stderr).toContain("Cancelled; the token");
          const [token] = galaxy.issuedTokens();
          expect(token).toBeDefined();
          expect(galaxy.isTokenValid(token!), "the token Galaxy issued was revoked").toBe(false);
          await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
            code: "ENOENT",
          });
        } finally {
          child.kill();
          await child;
        }
      },
      30_000,
    );
  });

  // The probe of a Galaxy that accepts the connection and never answers is the one request whose
  // socket outlives the command: after Ctrl-C the login has long said "Cancelled.", but a request
  // left open holds the process until its own timeout (15 s).
  // `child.kill("SIGINT")` ends a Windows process outright, so its SIGINT handler never runs.
  test.skipIf(process.platform === "win32")(
    "Ctrl-C while a Galaxy never answers the probe: exit 130 at once, not after the timeout",
    async ({ run, configDir, onTestFinished }) => {
      const sockets = new Set<Socket>();
      const silent = createServer((c) => {
        sockets.add(c);
        c.on("data", () => {});
        c.on("error", () => {});
      });
      await new Promise<void>((res) => silent.listen(0, "127.0.0.1", res));
      onTestFinished(() => {
        for (const c of sockets) c.destroy();
        silent.close();
      });
      const { port } = silent.address() as { port: number };
      const child = run(["auth", "login", "--host", `http://127.0.0.1:${port}`, "--with-token"], {
        input: "fake-token-0123456789abcdef\n",
      });
      try {
        await vi.waitFor(
          () => {
            if (sockets.size === 0) throw new Error("the CLI never asked the Galaxy anything");
          },
          { timeout: 15_000, interval: 20 },
        );
        const sent = Date.now();
        child.kill("SIGINT");
        const r = await child;
        expect(r.exitCode, r.stderr).toBe(130);
        expect(r.stderr).toContain("Cancelled.");
        expect(Date.now() - sent, "the probe's request was left open").toBeLessThan(5_000);
        await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
          code: "ENOENT",
        });
      } finally {
        child.kill();
        await child;
      }
    },
    30_000,
  );

  // `interactive` is decided in deps.ts from the real streams: stdin and stderr both terminals. Only a
  // pseudo-terminal shows it: the in-process login tests fake a terminal with a flag, so nothing else
  // sees this wiring. util-linux `script` gives the binary one without a native addon (`node-pty`
  // would need building). Only util-linux's `script` is used, because the BSD one takes different arguments.
  // On a terminal the CLI offers to open the page (when it can: `$BROWSER` here), and Enter does it.
  const scriptProbe = spawnSync("script", ["--version"], { encoding: "utf8" });
  const hasScript =
    process.platform === "linux" &&
    scriptProbe.error === undefined &&
    /util-linux/.test(scriptProbe.stdout);
  describe.skipIf(!hasScript)("on a terminal (a pseudo-terminal from `script`)", () => {
    const OFFER = "Press Enter to open that page in your browser";

    /**
     * A `$BROWSER` that records its argument count and arguments, one per line, in a file. It is
     * written to a `.part` file and renamed, so a reader never sees half of it, and `opened()` is
     * `null` until the launcher has run.
     */
    async function browserStub(home: string) {
      const path = join(home, "stub-browser");
      const argvFile = join(home, "stub-browser.argv");
      await writeFile(
        path,
        `#!/bin/sh\nprintf '%s\\n' "$#" "$@" > "${argvFile}.part" && mv "${argvFile}.part" "${argvFile}"\n`,
      );
      await chmod(path, 0o755);
      return {
        path,
        argvFile,
        opened: () =>
          readFile(argvFile, "utf8").then(
            (t) => t.split("\n").slice(0, -1),
            () => null,
          ),
      };
    }

    /**
     * `script` runs `command` with a terminal for stdin, stdout and stderr, and exits with its status
     * (`-e`; `-q` drops its banner and the typescript file is /dev/null). All three streams are the
     * terminal, so what the CLI writes to stderr arrives on `script`'s stdout, and the tests read
     * the screen from that one stream. `stdin: "pipe"` is how a test types Enter.
     */
    function onTerminal(command: string, home: string, env: Record<string, string>) {
      return execa("script", ["-qec", command, "/dev/null"], {
        cwd: home,
        extendEnv: false,
        env,
        stdin: "pipe",
        reject: false,
        timeout: 60_000,
      });
    }
    const quoted = (...args: string[]) => args.map((a) => JSON.stringify(a)).join(" ");

    test("shows the code and offers the browser, and Enter opens the verification page as one argument", async ({
      galaxy,
      home,
      cliEnv,
    }) => {
      const stub = await browserStub(home);
      const child = onTerminal(
        quoted(process.execPath, bins.gxy, "auth", "login", "--host", galaxy.baseUrl),
        home,
        cliEnv({ BROWSER: stub.path }),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      try {
        await vi.waitFor(
          () => {
            expect(screen).toContain(OFFER);
          },
          { timeout: 15_000, interval: 20 },
        );
        const [code] = galaxy.pendingCodes();
        expect(screen).toContain(`One-time code: ${code}`);
        expect(await stub.opened(), "nothing opens before Enter").toBeNull();

        child.stdin.write("\n");
        await vi.waitFor(
          async () => {
            expect(await stub.opened()).not.toBeNull();
          },
          {
            timeout: 15_000,
            interval: 20,
          },
        );
        expect(await stub.opened()).toEqual(["1", `${galaxy.baseUrl}/oauth/device`]);

        galaxy.approve(code!, { expiresIn: 3600 });
        const r = await child;
        expect(r.exitCode, screen).toBe(0);
        expect(r.stdout).toContain("Logged in to");
        for (const deviceCode of galaxy.deviceCodes()) expect(r.stdout).not.toContain(deviceCode);
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // The terminal echoes the Enter as a newline under the countdown, which would leave a second
    // copy of it above the cursor. The countdown is the only line of its kind on screen.
    test("shows one countdown, not two, after Enter is typed", async ({ galaxy, home, cliEnv }) => {
      const stub = await browserStub(home);
      const child = onTerminal(
        quoted(process.execPath, bins.gxy, "auth", "login", "--host", galaxy.baseUrl),
        home,
        cliEnv({ BROWSER: stub.path }),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      const countdowns = () => screenOf(screen).filter((l) => l.includes("Waiting for approval"));
      try {
        await vi.waitFor(
          () => {
            expect(countdowns()).toHaveLength(1);
          },
          { timeout: 15_000, interval: 20 },
        );
        const before = screen.length;
        child.stdin.write("\n");
        await vi.waitFor(
          async () => {
            expect(await stub.opened()).not.toBeNull();
          },
          { timeout: 15_000, interval: 20 },
        );
        // The countdown has been drawn again since Enter (a tick, or the redraw that follows it).
        await vi.waitFor(
          () => {
            expect(screen.slice(before)).toContain("Waiting for approval");
          },
          { timeout: 15_000, interval: 20 },
        );
        expect(countdowns(), screen).toHaveLength(1);
        galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 3600 });
        expect((await child).exitCode, screen).toBe(0);
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // The offer needs both streams to be terminals: this is what tells `gxy auth login | tee` and
    // `gxy auth login 2>log` from a person at a keyboard, so neither may wait for Enter.
    test.for(["stdin is a pipe", "stderr goes to a file"] as const)(
      "offers nothing, and opens nothing, when %s",
      { timeout: 60_000 },
      async (why, { galaxy, home, cliEnv, deviceLogin }) => {
        const stub = await browserStub(home);
        const codeIsPending = () =>
          vi.waitFor(
            () => {
              expect(galaxy.pendingCodes()).not.toEqual([]);
            },
            { timeout: 15_000, interval: 20 },
          );
        let screen: string;
        let exitCode: number | undefined;
        let detail = "";
        if (why === "stdin is a pipe") {
          const r = await deviceLogin(galaxy, {}, { env: { BROWSER: stub.path } });
          exitCode = r.exitCode;
          detail = r.stderr;
          screen = r.stderr;
        } else {
          const errFile = join(home, "login-stderr");
          const command = `${quoted(process.execPath, bins.gxy, "auth", "login", "--host", galaxy.baseUrl)} 2>${JSON.stringify(errFile)}`;
          const child = onTerminal(command, home, cliEnv({ BROWSER: stub.path }));
          try {
            await codeIsPending();
            child.stdin.write("\n"); // were it offered, this would open the page
            galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 3600 });
            exitCode = (await child).exitCode;
          } finally {
            child.kill();
            await child;
          }
          screen = await readFile(errFile, "utf8");
          detail = screen;
        }
        expect(exitCode, detail).toBe(0);
        expect(screen).toContain("One-time code:");
        expect(screen).toContain("Logged in to");
        expect(screen).not.toContain(OFFER);
        expect(await stub.opened()).toBeNull();
      },
    );

    // With a terminal on stdin the key is typed, and the prompt for it goes to stderr. Read as a
    // pipe the typed key would be echoed on the screen and into scrollback, so with stderr
    // redirected it is refused at once, before a key is read: the leak the silent prompt exists to
    // prevent.
    test("--with-token refuses, and reads nothing, when stdin is a terminal and stderr is a file", async ({
      galaxy,
      home,
      cliEnv,
    }) => {
      const errFile = join(home, "login-stderr");
      const command = `${quoted(process.execPath, bins.gxy, "auth", "login", "--host", galaxy.baseUrl, "--with-token")} 2>${JSON.stringify(errFile)}`;
      const child = onTerminal(command, home, cliEnv());
      try {
        const r = await child;
        expect(r.exitCode, r.stdout).toBe(64);
        expect(await readFile(errFile, "utf8")).toContain("stdin is a terminal but stderr is not");
        expect(galaxy.requests).toEqual([]);
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // --no-browser is for a person who will open the page on another machine: the code is shown,
    // nothing offers to open it, and Enter (typed anyway) opens nothing.
    test("--no-browser shows the code and offers no browser, and Enter opens nothing", async ({
      galaxy,
      home,
      cliEnv,
    }) => {
      const stub = await browserStub(home);
      const child = onTerminal(
        quoted(
          process.execPath,
          bins.gxy,
          "auth",
          "login",
          "--host",
          galaxy.baseUrl,
          "--no-browser",
        ),
        home,
        cliEnv({ BROWSER: stub.path }),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      try {
        await vi.waitFor(
          () => {
            expect(screen).toContain("Waiting for approval");
          },
          { timeout: 15_000, interval: 20 },
        );
        const before = screen.length;
        child.stdin.write("\n");
        // Nothing reads the Enter. Wait for the next tick of the countdown, to give a browser time to
        // open if the Enter did start one.
        await vi.waitFor(
          () => {
            expect(screen.slice(before)).toContain("Waiting for approval");
          },
          { timeout: 15_000, interval: 20 },
        );
        galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 3600 });
        const r = await child;
        expect(r.exitCode, screen).toBe(0);
        expect(screen).toContain("One-time code:");
        expect(screen).not.toContain(OFFER);
        expect(await stub.opened()).toBeNull();
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // With no --host at a terminal the URL is asked for, and nothing is offered for it: a stored
    // login's Galaxy is not filled in or listed, so Enter cannot send anyone to it by accident.
    test("with no --host, asks for the Galaxy URL with nothing filled in, and an empty answer exits 64", async ({
      galaxy,
      run,
      home,
      cliEnv,
    }) => {
      const seed = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
        input: `${galaxy.issueToken()}\n`,
      });
      expect(seed.exitCode, seed.stderr).toBe(0);
      const seen = galaxy.requests.length;
      const child = onTerminal(quoted(process.execPath, bins.gxy, "auth", "login"), home, cliEnv());
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      try {
        await vi.waitFor(
          () => {
            expect(screen).toContain("Galaxy URL (for example");
          },
          { timeout: 15_000, interval: 20 },
        );
        child.stdin.write("\r");
        const r = await child;
        expect(r.exitCode, screen).toBe(64);
        expect(screen).toContain("No Galaxy URL given");
        expect(screen).not.toContain(new URL(galaxy.baseUrl).host);
        expect(screen).not.toContain("Logging in");
        expect(galaxy.requests.length).toBe(seen);
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // At the key prompt the terminal is raw, so Ctrl-C arrives as a character, not a signal: gxy
    // has to see it and stop, with what was typed so far neither sent nor stored.
    test("--with-token: Ctrl-C typed at the key prompt exits 130, and nothing is sent or stored", async ({
      galaxy,
      home,
      configDir,
      cliEnv,
    }) => {
      const child = onTerminal(
        quoted(
          process.execPath,
          bins.gxy,
          "auth",
          "login",
          "--host",
          galaxy.baseUrl,
          "--with-token",
        ),
        home,
        cliEnv(),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      try {
        await vi.waitFor(
          () => {
            expect(screen).toContain("Paste your Galaxy API key:");
          },
          { timeout: 15_000, interval: 20 },
        );
        // The part key and the Ctrl-C go in two writes. In one, a terminal left echoing would show
        // the part key and then drop it from the screen unread, as a Ctrl-C there flushes what is
        // waiting to be shown, so the check below could not fail. The pause only gives the echo
        // time to be read: a slow machine can make the check miss an echo, never fail on none.
        child.stdin.write("fake-part");
        await new Promise((r) => setTimeout(r, 300));
        child.stdin.write("\x03");
        const r = await child;
        expect(r.exitCode, screen).toBe(130);
        expect(screen).not.toContain("fake-part");
        expect(galaxy.requestsTo("/api/users/current")).toEqual([]);
        await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
          code: "ENOENT",
        });
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);

    // Typed at a terminal, Ctrl-C is a SIGINT to the whole foreground process group, so gxy and
    // its keyring helper both get it (the signal tests below send it to gxy alone). The key comes
    // from a here-document, as `gxy auth login --with-token < key` at a prompt: stdin is not the
    // terminal, so nothing turns the Ctrl-C into a character. stderr is, so the keyring gets the
    // 60 s a person needs to type its password, and only the Ctrl-C ends the wait. `exec` makes
    // gxy the process `script` waits for. The exit status alone proves little, as `script` reports
    // 130 for a child that SIGINT killed too: "Cancelled" is what says gxy handled it.
    test("--with-token: Ctrl-C typed while a piped key waits for the keyring exits 130 at once, and the key is stored nowhere", async ({
      galaxy,
      home,
      configDir,
      cliEnv,
      skip,
      onTestFinished,
    }) => {
      const bus = await silentBus(onTestFinished);
      if (!bus) skip(); // no unix sockets here
      const token = galaxy.issueToken({ accessToken: CANARY });
      const gxy = quoted(
        process.execPath,
        bins.gxy,
        "auth",
        "login",
        "--host",
        galaxy.baseUrl,
        "--with-token",
      );
      const child = onTerminal(
        `exec ${gxy} <<'KEY'\n${token}\nKEY\n`,
        home,
        cliEnv({ GXY_NO_KEYRING: "", DBUS_SESSION_BUS_ADDRESS: bus!.address }),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      let helpers: number[] = [];
      try {
        // Galaxy has been asked about the key, so the helper now running is the one keeping it.
        await vi.waitFor(
          async () => {
            expect(galaxy.requestsTo("/api/users/current")).not.toEqual([]);
            helpers = await keyringHelpersUnder(child.pid!);
            expect(helpers).not.toEqual([]);
          },
          { timeout: 15_000, interval: 20 },
        );
        // The notice a person sees while the keyring waits (after 1.5 s), which names the 60 s:
        // with stderr not taken for a terminal the wait would be 5 s and no notice is shown.
        await vi.waitFor(
          () => {
            expect(screen).toContain("Waiting for the system keyring");
            expect(screen).toContain("gives up after 60 s");
          },
          { timeout: 15_000, interval: 20 },
        );
        const sent = Date.now();
        child.stdin.write("\x03");
        const r = await child;
        expect(r.exitCode, screen).toBe(130);
        expect(Date.now() - sent, "the login waited for the keyring").toBeLessThan(5_000);
        expect(screen).toContain("Cancelled");
        expect(screen).not.toMatch(/plain ?text/i);
        expect(screen).not.toContain("Logged in");
        expect(screen).not.toContain(token);
        await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
          code: "ENOENT",
        });
        expect(await filesHolding(home, token), "files under HOME holding the key").toEqual([]);
        await vi.waitFor(
          async () => {
            for (const h of helpers) expect(await isRunning(h), `helper ${h}`).toBe(false);
          },
          { timeout: 2_000, interval: 20 },
        );
      } finally {
        for (const h of helpers) if (await isRunning(h)) process.kill(h, "SIGKILL");
        child.kill();
        await child;
      }
    }, 60_000);

    // A key typed at the prompt, with a slip corrected by Backspace: what is stored is the key, and
    // neither it nor the slip is ever shown.
    test("--with-token: a key typed at the prompt, with a backspace, is stored as meant and never shown", async ({
      galaxy,
      home,
      configDir,
      cliEnv,
    }) => {
      const token = galaxy.issueToken({ accessToken: CANARY });
      const child = onTerminal(
        quoted(
          process.execPath,
          bins.gxy,
          "auth",
          "login",
          "--host",
          galaxy.baseUrl,
          "--with-token",
        ),
        home,
        cliEnv(),
      );
      let screen = "";
      child.stdout.on("data", (d: Buffer) => (screen += d.toString()));
      try {
        await vi.waitFor(
          () => {
            expect(screen).toContain("Paste your Galaxy API key:");
          },
          { timeout: 15_000, interval: 20 },
        );
        const cut = token.length - 4;
        child.stdin.write(`${token.slice(0, cut)}X\x7f${token.slice(cut)}\r`);
        const r = await child;
        expect(r.exitCode, screen).toBe(0);
        expect(galaxy.requestsTo("/api/users/current").at(-1)!.headers["x-api-key"]).toBe(token);
        const hosts = parseYaml(await readFile(join(configDir, "hosts.yml"), "utf8")) as {
          hosts: Record<string, { token?: string }>;
        };
        expect(hosts.hosts[galaxy.baseUrl]?.token).toBe(token);
        expect(screen).not.toContain(token.slice(0, 8));
        expect(screen).not.toContain(`${token.slice(cut - 2, cut)}X`);
      } finally {
        child.kill();
        await child;
      }
    }, 60_000);
  });

  // The keyring helper is a second built file (`keyring-child.js`, a second tsup entry beside
  // `index.js`). Every other case turns the keyring off, so this is the one that would notice it
  // missing from the build. The fake bus accepts the connection and never answers it, which is what
  // blocks the native module for ever (keyring-node#156) and is why every keyring call runs in a
  // child that is killed at the timeout.
  describe.skipIf(process.platform !== "linux")(
    "the real keyring helper, against a session bus that never answers",
    () => {
      test("reports that the keyring did not answer, within the timeout plus a margin, and exits", async ({
        galaxy,
        run,
        configDir,
        skip,
        onTestFinished,
      }) => {
        const bus = await silentBus(onTestFinished);
        if (!bus) skip(); // no unix sockets here
        // A login whose token lives in the keyring: the record is in hosts.yml, the token is not.
        await mkdir(configDir, { mode: 0o700 });
        await writeFile(
          join(configDir, "hosts.yml"),
          `hosts:\n  ${galaxy.baseUrl}:\n    username: fake-user\n    method: device\n    scopes: []\n    expires_at: null\n    obtained_at: "2026-01-01T00:00:00.000Z"\n    storage: keyring\n`,
          { mode: 0o600 },
        );
        const t0 = Date.now();
        const r = await run(["auth", "token"], {
          env: { GXY_NO_KEYRING: "", DBUS_SESSION_BUS_ADDRESS: bus!.address },
        });
        expect(r.exitCode, r.stderr).toBe(77);
        // Usually the timeout ("did not answer"). On a loaded machine the helper has been seen to
        // end by itself just before it ("gave no usable answer"); both are the keyring being
        // unavailable, which is what this test is about.
        expect(r.stderr).toMatch(/did not answer|gave no usable answer/);
        expect(r.stdout).toBe("");
        expect(Date.now() - t0).toBeLessThan(5000 + 15_000); // the 5 s timeout, plus a loaded machine
      }, 40_000);

      // `timeout`, a CI cancel or an agent signals gxy alone, not its process group as Ctrl-C at a
      // terminal does, so the helper gets no signal of its own. Blocked on the bus, it would run
      // for ever if gxy didn't take it down on the way out.
      test.for(["SIGTERM", "SIGINT", "SIGHUP"] as const)(
        "%s to gxy alone, mid keyring call: the helper goes too, and gxy dies of that signal",
        { timeout: 20_000 },
        async (sig, { galaxy, run, configDir, skip, onTestFinished }) => {
          const bus = await silentBus(onTestFinished);
          if (!bus) skip(); // no unix sockets here
          await mkdir(configDir, { mode: 0o700 });
          await writeFile(
            join(configDir, "hosts.yml"),
            `hosts:\n  ${galaxy.baseUrl}:\n    username: fake-user\n    method: pasted\n    scopes: []\n    expires_at: null\n    obtained_at: "2026-01-01T00:00:00.000Z"\n    storage: keyring\n`,
            { mode: 0o600 },
          );
          const child = run(["auth", "token"], {
            env: { GXY_NO_KEYRING: "", DBUS_SESSION_BUS_ADDRESS: bus!.address },
          });
          const gxyPid = child.pid!;
          let helpers: number[] = [];
          try {
            // Well inside the 5 s the helper gets when stderr is not a terminal.
            await vi.waitFor(
              async () => {
                helpers = await childrenOf(gxyPid);
                expect(helpers).not.toEqual([]);
                expect(bus!.accepted(), "connections to the bus").toBeGreaterThan(0);
              },
              { timeout: 4_000, interval: 20 },
            );
            process.kill(gxyPid, sig);
            const r = await child;
            expect(r.signal, r.stderr).toBe(sig);
            await vi.waitFor(
              async () => {
                for (const h of helpers) expect(await isRunning(h), `helper ${h}`).toBe(false);
              },
              { timeout: 2_000, interval: 20 },
            );
          } finally {
            for (const h of helpers) if (await isRunning(h)) process.kill(h, "SIGKILL");
            child.kill("SIGKILL");
            await child;
          }
        },
      );

      // A login is the keyring call that writes. gxy kills the helper on its way out, and a helper
      // that dies without answering is also what a broken keyring looks like, which sends a key to
      // the plaintext file. A cancel must not do that: the key Galaxy has just accepted is stored
      // nowhere. Unlike `auth token` above, a login handles the signal, so it exits with 128 plus
      // the signal's number where the read dies of the signal.
      test.for([
        ["SIGINT", 130],
        ["SIGTERM", 143],
      ] as const)(
        "%s to gxy alone while a login waits for the keyring: exit %i, the helper goes too, and the key is stored nowhere",
        { timeout: 20_000 },
        async ([sig, code], { galaxy, run, home, configDir, transcript, skip, onTestFinished }) => {
          const bus = await silentBus(onTestFinished);
          if (!bus) skip(); // no unix sockets here
          const token = galaxy.issueToken({ accessToken: CANARY });
          const child = run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
            input: `${token}\n`,
            env: { GXY_NO_KEYRING: "", DBUS_SESSION_BUS_ADDRESS: bus!.address },
          });
          const gxyPid = child.pid!;
          let helpers: number[] = [];
          try {
            // Galaxy has been asked about the key, so the helper now running is the one keeping
            // it, and it has reached the bus, so it is blocked mid-write. Well inside the 5 s the
            // helper gets when stderr is not a terminal.
            await vi.waitFor(
              async () => {
                expect(galaxy.requestsTo("/api/users/current")).not.toEqual([]);
                helpers = await childrenOf(gxyPid);
                expect(helpers).not.toEqual([]);
                expect(bus!.accepted(), "connections to the bus").toBeGreaterThan(0);
              },
              { timeout: 4_000, interval: 20 },
            );
            const sent = Date.now();
            process.kill(gxyPid, sig);
            const r = await child;
            expect(r.signal, r.stderr).toBeUndefined(); // handled, not killed by the signal
            expect(r.exitCode, r.stderr).toBe(code);
            // At once: a helper left running would hold the login until its 5 s were up.
            expect(Date.now() - sent, "the login waited for the helper").toBeLessThan(3_000);
            expect(r.stderr).toContain("Cancelled");
            expect(r.stderr).not.toMatch(/plain ?text/i);
            expect(r.stderr).not.toContain("Logged in");
            await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject({
              code: "ENOENT",
            });
            await expectTokenOnlyWhereAllowed(token, { home, files: [], galaxy, transcript });
            await vi.waitFor(
              async () => {
                for (const h of helpers) expect(await isRunning(h), `helper ${h}`).toBe(false);
              },
              { timeout: 2_000, interval: 20 },
            );
          } finally {
            for (const h of helpers) if (await isRunning(h)) process.kill(h, "SIGKILL");
            child.kill("SIGKILL");
            await child;
          }
        },
      );
    },
  );
});

/** The pids whose parent is `pid`, from /proc (Linux). */
async function childrenOf(pid: number): Promise<number[]> {
  const found: number[] = [];
  for (const entry of await readdir("/proc")) {
    if (!/^\d+$/.test(entry)) continue;
    const stat = await readFile(`/proc/${entry}/stat`, "utf8").catch(() => "");
    // "pid (comm) state ppid ...": comm may hold spaces and parentheses, so read after the last ")".
    const ppid = Number(stat.slice(stat.lastIndexOf(")") + 2).split(" ")[1]);
    if (ppid === pid) found.push(Number(entry));
  }
  return found;
}

/** The keyring helpers (`keyring-child.js`) among the descendants of `pid`, from /proc (Linux). */
async function keyringHelpersUnder(pid: number): Promise<number[]> {
  const found: number[] = [];
  for (const child of await childrenOf(pid)) {
    const cmdline = await readFile(`/proc/${child}/cmdline`, "utf8").catch(() => "");
    if (cmdline.includes("keyring-child")) found.push(child);
    found.push(...(await keyringHelpersUnder(child)));
  }
  return found;
}

/** Whether `pid` is still running. A zombie (killed, not yet reaped by whoever adopted it) is not. */
async function isRunning(pid: number): Promise<boolean> {
  const stat = await readFile(`/proc/${pid}/stat`, "utf8").catch(() => "");
  return stat !== "" && stat.slice(stat.lastIndexOf(")") + 2, stat.lastIndexOf(")") + 3) !== "Z";
}
