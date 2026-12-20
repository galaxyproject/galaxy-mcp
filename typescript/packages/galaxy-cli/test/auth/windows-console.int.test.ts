/**
 * The built binary on a Windows console: a pseudo console (ConPTY), as Windows Terminal and VS
 * Code give it, driven through node-pty. On Linux the e2e tests get a terminal from util-linux
 * `script`; Windows has nothing like it, and there a terminal differs in what matters to gxy. Ctrl-C
 * is not a signal but a console control event, the key prompt's raw mode is a console mode, and
 * whether stderr is a terminal is the console's answer. Without these tests none of that is checked
 * on Windows, where the SIGINT tests are skipped.
 *
 * node-pty is a native module with no Linux build to download, so it is not a dependency: a
 * developer on Linux would need a compiler to install it. It is off unless `GXY_CONSOLE_PTY` names
 * an installed node-pty, which the `windows-console` CI job installs (`pnpm test:console`). The
 * config dir and HOME are temp dirs and the keyring is off, as in the e2e tests.
 */
import { afterAll, beforeAll, describe, expect, test as base, vi } from "vitest";
import { execa } from "execa";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { stripVTControlCharacters } from "node:util";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";

const PTY = process.env.GXY_CONSOLE_PTY;
const ON = PTY !== undefined && process.platform === "win32";

/** The part of node-pty this uses, so that it needs no types from a package that isn't installed. */
interface Pty {
  onData(listener: (data: string) => void): void;
  onExit(listener: (e: { exitCode: number }) => void): void;
  write(data: string): void;
  kill(): void;
}
interface NodePty {
  spawn(
    file: string,
    args: string[] | string,
    options: { name: string; cols: number; rows: number; cwd: string; env: Record<string, string> },
  ): Pty;
}

const pkgDir = fileURLToPath(new URL("../..", import.meta.url));
// Built into a private directory, as the e2e tests do and for the same reasons.
const outDir = join(pkgDir, "node_modules", ".cache", "gxy-windows-console");
const gxy = join(outDir, "gxy.js");

const PROMPT = "Paste your Galaxy API key:";
const WAITING = /Waiting for approval \(code expires in (\d+:\d\d)\)/g;

interface OnConsole {
  /** Everything the console has written so far, with the escape codes removed. */
  text(): string;
  type(keys: string): void;
  exited: Promise<number>;
}

const test = base.extend<{
  home: string;
  configDir: string;
  galaxy: FakeGalaxy;
  /** Start a command in a pseudo console of its own, 120 columns wide. */
  onConsole: (file: string, args: string[] | string) => OnConsole;
  /** `gxy` with `args`, in a pseudo console. */
  gxyOnConsole: (...args: string[]) => OnConsole;
}>({
  home: async ({ onTestFinished }, use) => {
    const dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-console-"));
    onTestFinished(() => rm(dir, { recursive: true, force: true }));
    await use(dir);
  },
  configDir: async ({ home }, use) => use(join(home, "config")),
  galaxy: async ({ onTestFinished }, use) => {
    const g = await startFakeGalaxy();
    onTestFinished(() => g.close());
    await use(g);
  },
  onConsole: async ({ home, configDir, onTestFinished }, use) => {
    const pty = createRequire(join(PTY ?? ".", "package.json"))(PTY ?? ".") as NodePty;
    // What safe-env.ts left of the environment, with this test's home and config dir. CI and
    // GXY_NO_PROGRESS are taken out, as a person's console has neither: with them gxy draws no
    // countdown.
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) if (v !== undefined) env[k] = v;
    for (const k of ["CI", "GXY_NO_PROGRESS"]) Reflect.deleteProperty(env, k);
    Object.assign(env, {
      HOME: home,
      USERPROFILE: home,
      GXY_CONFIG_DIR: configDir,
      GXY_NO_KEYRING: "1",
      NO_COLOR: "1",
    });
    await use((file, args) => {
      // The working directory is where `.env` is read from: the empty home, never the repository.
      const p = pty.spawn(file, args, {
        name: "xterm-256color",
        cols: 120,
        rows: 30,
        cwd: home,
        env,
      });
      let raw = "";
      p.onData((d) => (raw += d));
      const exited = new Promise<number>((resolve) => {
        p.onExit((e) => {
          resolve(e.exitCode);
        });
      });
      let done = false;
      void exited.then(() => (done = true));
      onTestFinished(() => {
        if (!done) p.kill();
      });
      return {
        text: () => stripVTControlCharacters(raw),
        type: (keys) => {
          p.write(keys);
        },
        exited,
      };
    });
  },
  gxyOnConsole: async ({ onConsole }, use) =>
    use((...args) => onConsole(process.execPath, [gxy, ...args])),
});

/** Wait for `what` to be on the console, and fail with what is there if it never comes. */
async function waitFor(c: OnConsole, what: string | RegExp, timeout = 15_000): Promise<void> {
  await vi.waitFor(
    () => {
      if (typeof what === "string") expect(c.text()).toContain(what);
      else expect(c.text()).toMatch(what);
    },
    { timeout, interval: 50 },
  );
}

/**
 * The exit code, or a failure that shows the console when the command is still running after
 * `timeout`. Without it a hang (a Ctrl-C that is not taken, say) ends as the test's own timeout,
 * with nothing to say what gxy was doing.
 */
async function exitOf(c: OnConsole, timeout = 20_000): Promise<number> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error(`Still running after ${timeout / 1000} s. The console shows:\n${c.text()}`));
    }, timeout);
  });
  try {
    return await Promise.race([c.exited, late]);
  } finally {
    clearTimeout(timer);
  }
}

const ENOENT = { code: "ENOENT" };

describe.skipIf(!ON)("on a Windows console (a pseudo console, through node-pty)", () => {
  beforeAll(async () => {
    // The binary imports galaxy-ops' build at run time, so build it too rather than trust a cached one.
    await execa("tsup", [], { cwd: join(pkgDir, "..", "galaxy-ops"), preferLocal: true });
    await execa("tsup", ["--out-dir", outDir], { cwd: pkgDir, preferLocal: true });
    // `outDir` is under node_modules, where Node does not look for a package.json: see e2e.int.test.ts.
    await writeFile(join(outDir, "package.json"), '{"type":"module"}\n');
  }, 240_000);

  afterAll(async () => {
    await rm(outDir, { recursive: true, force: true });
  });

  // At the key prompt the console is in raw mode, so Ctrl-C arrives as a character, not as a
  // control event, and gxy must still take it as a cancel. What is typed is a key the fake accepts,
  // so if Ctrl-C ended the line as Enter does, the key would be sent and stored.
  test("--with-token: Ctrl-C typed at the key prompt exits 130, and nothing is sent or stored", async ({
    galaxy,
    configDir,
    gxyOnConsole,
  }) => {
    const token = galaxy.issueToken({ accessToken: "fake-console-3f8a2b61d9e0" });
    const c = gxyOnConsole("auth", "login", "--host", galaxy.baseUrl, "--with-token");
    await waitFor(c, PROMPT);
    c.type(token);
    c.type("\x03");
    expect(await exitOf(c), c.text()).toBe(130);
    expect(c.text()).not.toContain(token.slice(0, 8));
    expect(galaxy.requestsTo("/api/users/current")).toEqual([]);
    await expect(readFile(join(configDir, "hosts.yml"), "utf8")).rejects.toMatchObject(ENOENT);
  }, 60_000);

  // A key typed at the prompt, with a slip corrected by Backspace: what is stored is the key, and
  // neither it nor the slip is ever shown.
  test("--with-token: a key typed at the prompt, with a backspace, is stored as meant and never shown", async ({
    galaxy,
    configDir,
    gxyOnConsole,
  }) => {
    const token = galaxy.issueToken({ accessToken: "fake-console-7c1e94d05b3a" });
    const c = gxyOnConsole("auth", "login", "--host", galaxy.baseUrl, "--with-token");
    await waitFor(c, PROMPT);
    const cut = token.length - 4;
    c.type(`${token.slice(0, cut)}X\x7f${token.slice(cut)}\r`);
    expect(await exitOf(c), c.text()).toBe(0);
    expect(galaxy.requestsTo("/api/users/current").at(-1)!.headers["x-api-key"]).toBe(token);
    const hosts = parseYaml(await readFile(join(configDir, "hosts.yml"), "utf8")) as {
      hosts: Record<string, { token?: string }>;
    };
    expect(hosts.hosts[galaxy.baseUrl]?.token).toBe(token);
    expect(c.text()).not.toContain(token.slice(0, 8));
    expect(c.text()).not.toContain(`${token.slice(cut - 2, cut)}X`);
  }, 60_000);

  // With stdin a console and stderr a file, a typed key would be echoed: gxy refuses before it reads
  // one. Windows decides "is a terminal" its own way, so this is not the Linux test again.
  test("--with-token refuses, and reads nothing, when stdin is the console and stderr is a file", async ({
    galaxy,
    home,
    onConsole,
  }) => {
    const errFile = join(home, "login-stderr");
    // cmd does the redirection. `/s` takes the outer quotes off the command and leaves the rest as is.
    const line = `"${process.execPath}" "${gxy}" auth login --host ${galaxy.baseUrl} --with-token 2>"${errFile}"`;
    const c = onConsole(process.env.ComSpec ?? "cmd.exe", `/d /s /c "${line}"`);
    expect(await exitOf(c), c.text()).toBe(64);
    expect(await readFile(errFile, "utf8")).toContain("stdin is a terminal but stderr is not");
    expect(galaxy.requests).toEqual([]);
  }, 60_000);

  // During the wait for approval the console is not raw, so Ctrl-C is a console control event,
  // which Node turns into SIGINT. The SIGINT test in e2e.int.test.ts is skipped on Windows, where a
  // process cannot be sent one: this is the only check that Ctrl-C cancels a login there. Nothing
  // is approved, so there is no token that could be stored.
  test('Ctrl-C during the wait for approval exits 130 and says "Cancelled."', async ({
    galaxy,
    gxyOnConsole,
  }) => {
    const c = gxyOnConsole("auth", "login", "--host", galaxy.baseUrl, "--no-browser");
    await waitFor(c, "Waiting for approval");
    c.type("\x03");
    expect(await exitOf(c), c.text()).toBe(130);
    expect(c.text()).toContain("Cancelled.");
  }, 60_000);

  // On a terminal the countdown is one line, redrawn each second. That needs gxy to see the console
  // as a terminal, and the console to take `\r` and erase-line as a terminal does. Three frames in
  // 15 s is what this asks for; it does not time them.
  test("the approval countdown is redrawn in place, not printed a line at a time", async ({
    galaxy,
    gxyOnConsole,
  }) => {
    const c = gxyOnConsole("auth", "login", "--host", galaxy.baseUrl, "--no-browser");
    const frames = () => [...new Set([...c.text().matchAll(WAITING)].map((m) => m[1]))];
    await vi.waitFor(
      () => {
        expect(frames().length).toBeGreaterThanOrEqual(3);
      },
      { timeout: 15_000, interval: 50 },
    );
    galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 3600 });
    expect(await exitOf(c), c.text()).toBe(0);
    // Each frame on its own line would put a line break between two of them. On the text, not the
    // raw output: an escape code inside a frame would hide it from the search, and the slice would
    // be empty. Taking the codes out leaves the line breaks.
    const text = c.text();
    const first = text.search(WAITING);
    const last = text.lastIndexOf("Waiting for approval");
    expect(first).toBeGreaterThanOrEqual(0);
    expect(last).toBeGreaterThan(first);
    expect(JSON.stringify(text.slice(first, last))).not.toContain("\\n");
  }, 60_000);
});
