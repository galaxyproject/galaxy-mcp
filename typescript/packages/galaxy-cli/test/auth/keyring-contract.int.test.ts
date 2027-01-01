/**
 * The keyring contract: the built binary against the operating system's real credential store
 * (Secret Service, Credential Manager, Keychain). Every other test fakes the keyring or turns it
 * off, so nothing else shows that a token gxy says it stored is in the store, under the name gxy
 * says, and gone after a logout.
 *
 * It is off unless `GXY_KEYRING_CONTRACT` is set, because it writes to whatever keyring the
 * session has: `pnpm test:keyring` in CI, where the keyring is the runner's own. `1` runs the
 * contract. `locked` (Linux) runs the one test that locks the login collection first, in a
 * session of its own: a locked collection can only be unlocked again through its prompt
 * (`gnome-keyring-daemon --unlock` works at start-up only), so that test must not share a
 * session with the others, and must never run in a person's own. `prompt` (Linux, with a display)
 * locks it too, and answers the real unlock dialog with xdotool: `GXY_KEYRING_CONTRACT_DESKTOP`
 * says whose dialog (`gnome` or `kde`) and `GXY_KEYRING_CONTRACT_PASSWORD` what unlocks it.
 *
 * `safe-env.ts` clears `DBUS_SESSION_BUS_ADDRESS` and `DISPLAY` and points HOME at a temp directory
 * in every test file. Here the session bus comes in as `GXY_KEYRING_CONTRACT_BUS`, the display as
 * `GXY_KEYRING_CONTRACT_DISPLAY` and the real home from `os.userInfo()`, which does not read the
 * environment. The config directory is still a temp directory: only the keyring is real. Every
 * test logs in to its own fake Galaxy, whose port makes the entry's name (`gxy:<url>`) its own,
 * and logs out of it again when it ends.
 */
import { afterAll, beforeAll, describe, expect, test as base } from "vitest";
import { execa } from "execa";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir, userInfo } from "node:os";
import { dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { stripVTControlCharacters } from "node:util";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";

const MODE = process.env.GXY_KEYRING_CONTRACT;
const BUS = process.env.GXY_KEYRING_CONTRACT_BUS;
const DISPLAY = process.env.GXY_KEYRING_CONTRACT_DISPLAY;
const DESKTOP = process.env.GXY_KEYRING_CONTRACT_DESKTOP;
const KDE = DESKTOP === "kde";
const PASSWORD = process.env.GXY_KEYRING_CONTRACT_PASSWORD ?? "";
const MODES = ["1", "locked", "prompt"];
// A typo would skip every test here, and the CI job would pass having run nothing.
if (MODE && !MODES.includes(MODE))
  throw new Error(`GXY_KEYRING_CONTRACT is "${MODE}": it must be one of ${MODES.join(", ")}`);
// And a mistyped desktop would look for GNOME's dialog on KDE.
if (MODE === "prompt" && DESKTOP !== "gnome" && DESKTOP !== "kde")
  throw new Error(`GXY_KEYRING_CONTRACT_DESKTOP is "${DESKTOP}": it must be gnome or kde`);
const ON = Boolean(MODE);
const LOGIN_COLLECTION = "/org/freedesktop/secrets/collection/login";
/** No keyring call may hang: the helper gets 5 s when stderr is not a terminal. The rest is a loaded machine. */
const NOT_A_HANG_MS = 5000 + 15_000;

const pkgDir = fileURLToPath(new URL("../..", import.meta.url));
// Built into a private directory, as the e2e tests do and for the same reasons, but not theirs:
// each file removes its own when it ends.
const outDir = join(pkgDir, "node_modules", ".cache", "gxy-keyring-contract");
const gxy = join(outDir, "gxy.js");

interface Ran {
  exitCode: number | undefined;
  stdout: string;
  stderr: string;
  ms: number;
}
type Tool = (cmd: string, args: string[]) => Promise<Ran>;
type Run = (
  args: string[],
  opts?: { input?: string; env?: Record<string, string> },
) => Promise<Ran>;

const test = base.extend<{
  configDir: string;
  env: Record<string, string>;
  /** A fake Galaxy of this test's own. A login to it is logged out of when the test ends. */
  galaxyWith: () => Promise<FakeGalaxy>;
  galaxy: FakeGalaxy;
  run: Run;
  tool: Tool;
}>({
  configDir: async ({ onTestFinished }, use) => {
    const dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-contract-"));
    onTestFinished(() => rm(dir, { recursive: true, force: true }));
    await use(join(dir, "config"));
  },
  // What safe-env.ts left of the environment (nothing of the developer's Galaxy or proxy
  // settings), with the keyring back on and the real home and session bus put back.
  env: async ({ configDir }, use) => {
    const home = userInfo().homedir;
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) if (v !== undefined) env[k] = v;
    Reflect.deleteProperty(env, "GXY_NO_KEYRING");
    Object.assign(env, { HOME: home, USERPROFILE: home, GXY_CONFIG_DIR: configDir });
    if (BUS) env.DBUS_SESSION_BUS_ADDRESS = BUS;
    if (DISPLAY) env.DISPLAY = DISPLAY;
    await use(env);
  },
  tool: async ({ env }, use) =>
    use(async (cmd, args) => {
      const t0 = Date.now();
      const r = await execa(cmd, args, {
        extendEnv: false,
        env,
        stdin: "ignore",
        reject: false,
        timeout: 30_000,
      });
      return { exitCode: r.exitCode, stdout: r.stdout, stderr: r.stderr, ms: Date.now() - t0 };
    }),
  run: async ({ env }, use) =>
    use(async (args, opts = {}) => {
      const t0 = Date.now();
      const r = await execa(process.execPath, [gxy, ...args], {
        // Where `.env` is read from: never the repository.
        cwd: tmpdir(),
        extendEnv: false,
        env: { ...env, ...opts.env },
        reject: false,
        timeout: 90_000,
        ...(opts.input === undefined ? { stdin: "ignore" as const } : { input: opts.input }),
      });
      return { exitCode: r.exitCode, stdout: r.stdout, stderr: r.stderr, ms: Date.now() - t0 };
    }),
  // The logout is registered before the server's close, and hooks run last in, first out: the
  // Galaxy is still up when the entry is taken out again. Best effort: a test that already
  // logged out, or locked the keyring, leaves nothing this can remove.
  galaxyWith: async ({ run, onTestFinished }, use) =>
    use(async () => {
      const g = await startFakeGalaxy();
      onTestFinished(() => g.close());
      onTestFinished(async () => {
        await run(["auth", "logout", "--host", g.baseUrl]);
      });
      return g;
    }),
  galaxy: async ({ galaxyWith }, use) => use(await galaxyWith()),
});

/**
 * C# for Windows PowerShell: print the `Persist` of the generic credential named in
 * `$env:GXY_CONTRACT_TARGET` (how long Windows keeps it), a colon and its secret, or exit 44 when
 * there is none. Windows has no tool that prints one (`cmdkey` lists names only). The secret is
 * UTF-16, which is how the keyring module stores it.
 */
const CRED_READ = `
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class GxyCred {
  [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
  struct CREDENTIAL {
    public uint Flags; public uint Type; public string TargetName; public string Comment;
    public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
    public uint CredentialBlobSize; public IntPtr CredentialBlob; public uint Persist;
    public uint AttributeCount; public IntPtr Attributes; public string TargetAlias; public string UserName;
  }
  [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
  static extern bool CredReadW(string target, uint type, uint flags, out IntPtr credential);
  [DllImport("advapi32.dll")]
  static extern void CredFree(IntPtr credential);
  public static string Read(string target) {
    IntPtr p;
    if (!CredReadW(target, 1, 0, out p)) return null;
    try {
      CREDENTIAL c = (CREDENTIAL)Marshal.PtrToStructure(p, typeof(CREDENTIAL));
      return c.Persist + ":" + Marshal.PtrToStringUni(c.CredentialBlob, (int)c.CredentialBlobSize / 2);
    } finally { CredFree(p); }
  }
}
'@
$found = [GxyCred]::Read($env:GXY_CONTRACT_TARGET)
if ($null -eq $found) { exit 44 }
[Console]::Out.Write($found)
`;

/** What Credential Manager holds for `user` at `url`, or `null` when there is no entry. */
async function windowsCredential(
  env: Record<string, string>,
  url: string,
  user: string,
): Promise<{ persist: number; secret: string } | null> {
  // The keyring module names a Windows credential `<user>.<service>`.
  const r = await execa(
    "powershell",
    [
      "-NoProfile",
      "-NonInteractive",
      "-EncodedCommand",
      Buffer.from(CRED_READ, "utf16le").toString("base64"),
    ],
    {
      extendEnv: false,
      env: { ...env, GXY_CONTRACT_TARGET: `${user}.gxy:${url}` },
      stdin: "ignore",
      reject: false,
      timeout: 60_000,
      stripFinalNewline: false,
    },
  );
  if (r.exitCode === 44) return null;
  expect(r.exitCode, r.stderr).toBe(0);
  const colon = r.stdout.indexOf(":");
  return { persist: Number(r.stdout.slice(0, colon)), secret: r.stdout.slice(colon + 1) };
}

/**
 * What the system's own tool finds for `user` at `url`: the secret, `null` when there is no
 * entry, or `true` on macOS, where the entry can be found but its secret cannot be read (the
 * entry is node's, and `security` asks the person for leave in a dialog before it prints another
 * program's secret). Not through gxy, so a gxy that wrote somewhere else, or answered from
 * anything but the store, is found out.
 */
async function stored(
  tool: Tool,
  env: Record<string, string>,
  url: string,
  user: string,
): Promise<string | true | null> {
  const service = `gxy:${url}`;
  if (process.platform === "linux") {
    const r = await tool("secret-tool", ["lookup", "service", service, "username", user]);
    return r.exitCode === 0 ? r.stdout : null;
  }
  if (process.platform === "darwin") {
    const r = await tool("security", ["find-generic-password", "-s", service, "-a", user]);
    return r.exitCode === 0 ? true : null;
  }
  return (await windowsCredential(env, url, user))?.secret ?? null;
}

/** `token` where the secret can be read, and "there is an entry" on macOS, where it cannot. */
const kept = (token: string): string | true => (process.platform === "darwin" ? true : token);

async function hostsFile(configDir: string): Promise<{
  text: string;
  hosts: Record<string, { storage?: string; token?: string }>;
}> {
  const text = await readFile(join(configDir, "hosts.yml"), "utf8");
  const parsed = parseYaml(text) as { hosts?: Record<string, { storage?: string }> } | null;
  return { text, hosts: parsed?.hosts ?? {} };
}

type Check = { id: string; status: string };
const check = (doctor: Ran, id: string) =>
  (JSON.parse(doctor.stdout) as Check[]).find((c) => c.id === id)?.status;

/** A D-Bus boolean reply. Null when it is neither: the question failed, which must not pass for an answer. */
const dbusBoolean = (r: { stdout: string }) =>
  /boolean true/.test(r.stdout) ? true : /boolean false/.test(r.stdout) ? false : null;
const collectionLocked = async (tool: Tool) =>
  dbusBoolean(
    await tool("dbus-send", [
      "--session",
      "--print-reply",
      "--dest=org.freedesktop.secrets",
      LOGIN_COLLECTION,
      "org.freedesktop.DBus.Properties.Get",
      "string:org.freedesktop.Secret.Collection",
      "string:Locked",
    ]),
  );
const lockCollection = (tool: Tool) =>
  tool("dbus-send", [
    "--session",
    "--print-reply",
    "--dest=org.freedesktop.secrets",
    "/org/freedesktop/secrets",
    "org.freedesktop.Secret.Service.Lock",
    `array:objpath:${LOGIN_COLLECTION}`,
  ]);
/** Log in to `g` while the keyring is open, and check the token went into it. */
const seedInKeyring = async (run: Run, configDir: string, g: FakeGalaxy) => {
  const seed = await run(["auth", "login", "--host", g.baseUrl, "--with-token"], {
    input: `${g.issueToken()}\n`,
  });
  expect(seed.exitCode, seed.stderr).toBe(0);
  expect((await hostsFile(configDir)).hosts[g.baseUrl]?.storage).toBe("keyring");
};

describe.skipIf(!ON)("gxy against the system's real keyring", () => {
  beforeAll(async () => {
    await execa("tsup", [], { cwd: join(pkgDir, "..", "galaxy-ops"), preferLocal: true });
    await execa("tsup", ["--out-dir", outDir], { cwd: pkgDir, preferLocal: true });
    // See e2e.int.test.ts: without it Node 22.19 reads `keyring-child.js` as CommonJS.
    await writeFile(join(outDir, "package.json"), '{"type":"module"}\n');
  }, 240_000);

  afterAll(async () => {
    await rm(outDir, { recursive: true, force: true });
  });

  describe.skipIf(MODE !== "1")("with the keyring there to be used", () => {
    test("login keeps the token in the keyring and nowhere else, token, status and doctor read it, and logout removes it", async ({
      galaxy,
      run,
      tool,
      env,
      configDir,
    }) => {
      const url = galaxy.baseUrl;
      const token = galaxy.issueToken({ accessToken: "fake-contract-1f0e9d8c7b6a" });
      const login = await run(["auth", "login", "--host", url, "--with-token"], {
        input: `${token}\n`,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stderr).toContain("Token stored in the system keyring");
      expect(login.stdout + login.stderr).not.toContain(token);
      const file = await hostsFile(configDir);
      expect(file.hosts[url]?.storage).toBe("keyring");
      expect(file.hosts[url]).not.toHaveProperty("token");
      for (const f of await readdir(configDir))
        expect(await readFile(join(configDir, f), "utf8"), f).not.toContain(token);
      expect(await stored(tool, env, url, "fake-user")).toBe(kept(token));

      const tok = await run(["auth", "token"]);
      expect(tok.exitCode, tok.stderr).toBe(0);
      expect(tok.stdout.trim()).toBe(token);
      const status = await run(["auth", "status"]);
      expect(status.exitCode, status.stderr).toBe(0);
      expect(status.stdout + status.stderr).toMatch(/Storage\s+system keyring/);
      const doctor = await run(["doctor", "--json", "--host", url]);
      expect(doctor.exitCode, doctor.stderr).toBe(0);
      expect(check(doctor, "logins")).toBe("ok");
      expect(check(doctor, "login")).toBe("ok");

      const logout = await run(["auth", "logout"]);
      expect(logout.exitCode, logout.stderr).toBe(0);
      expect(await stored(tool, env, url, "fake-user")).toBeNull();
      expect((await hostsFile(configDir)).hosts).toEqual({});
      expect((await run(["auth", "token"])).exitCode).not.toBe(0);
    }, 120_000);

    test("a second login as the same user replaces the token in the one entry", async ({
      galaxy,
      run,
      tool,
      env,
      configDir,
    }) => {
      const url = galaxy.baseUrl;
      const first = galaxy.issueToken({ accessToken: "fake-contract-a-000000000001" });
      const second = galaxy.issueToken({ accessToken: "fake-contract-b-000000000002" });
      for (const t of [first, second]) {
        const r = await run(["auth", "login", "--host", url, "--with-token"], { input: `${t}\n` });
        expect(r.exitCode, r.stderr).toBe(0);
        expect(r.stderr).not.toMatch(/may remain|may still be in the system keyring/);
      }
      expect((await run(["auth", "token"])).stdout.trim()).toBe(second);
      expect(await stored(tool, env, url, "fake-user")).toBe(kept(second));
      expect((await hostsFile(configDir)).hosts[url]).not.toHaveProperty("token");
    }, 120_000);

    test("a second login as another user moves the entry to that user, and logout removes it", async ({
      galaxy,
      run,
      tool,
      env,
    }) => {
      const url = galaxy.baseUrl;
      const first = galaxy.issueToken({ accessToken: "fake-contract-b-000000000003" });
      const other = galaxy.issueToken({
        accessToken: "fake-contract-c-000000000004",
        username: "fake-user2",
      });
      for (const t of [first, other]) {
        const r = await run(["auth", "login", "--host", url, "--with-token"], { input: `${t}\n` });
        expect(r.exitCode, r.stderr).toBe(0);
      }
      expect(await stored(tool, env, url, "fake-user")).toBeNull();
      expect(await stored(tool, env, url, "fake-user2")).toBe(kept(other));
      const logout = await run(["auth", "logout"]);
      expect(logout.exitCode, logout.stderr).toBe(0);
      expect(await stored(tool, env, url, "fake-user2")).toBeNull();
    }, 120_000);

    test.runIf(process.platform === "win32")(
      "the login is kept when the person signs out of Windows, not only for this session",
      async ({ galaxy, run, env }) => {
        const url = galaxy.baseUrl;
        const token = galaxy.issueToken({ accessToken: "fake-contract-p-000000000006" });
        const login = await run(["auth", "login", "--host", url, "--with-token"], {
          input: `${token}\n`,
        });
        expect(login.exitCode, login.stderr).toBe(0);
        // 1 is CRED_PERSIST_SESSION: gone at sign-out. 2 (LOCAL_MACHINE) and 3 (ENTERPRISE) stay.
        const entry = await windowsCredential(env, url, "fake-user");
        expect(entry?.secret).toBe(token);
        expect([2, 3]).toContain(entry?.persist);
      },
      120_000,
    );

    test("GXY_DEBUG traces the keyring on stderr, and the token is in none of it", async ({
      galaxy,
      run,
    }) => {
      const url = galaxy.baseUrl;
      const token = galaxy.issueToken({ accessToken: "fake-contract-d-000000000005" });
      const forms = [token, Buffer.from(token).toString("base64"), encodeURIComponent(token)];
      const debug = { GXY_DEBUG: "1" };
      const login = await run(["auth", "login", "--host", url, "--with-token"], {
        input: `${token}\n`,
        env: debug,
      });
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stderr).toMatch(/\[debug \+\d+ms\] keyring: set -> ok/);
      expect(login.stdout).not.toMatch(/\[debug \+\d+ms\]/);
      const status = await run(["auth", "status"], { env: debug });
      for (const f of forms) {
        expect(login.stdout + login.stderr).not.toContain(f);
        expect(status.stdout + status.stderr).not.toContain(f);
      }
      const tok = await run(["auth", "token"], { env: debug });
      expect(tok.stdout.trim()).toBe(token);
      expect(tok.stderr).toMatch(/\[debug \+\d+ms\] keyring: get -> entry found/);
      for (const f of forms) expect(tok.stderr).not.toContain(f);
    }, 120_000);

    // Credential Manager keeps at most 2560 bytes, and the token is stored as UTF-16.
    test.runIf(process.platform === "win32")(
      "a token too big for Credential Manager goes to the file, and the login says why",
      async ({ galaxy, run, tool, env, configDir }) => {
        const url = galaxy.baseUrl;
        const token = galaxy.issueToken({ accessToken: `fake-long-${"x".repeat(1500)}` });
        const login = await run(["auth", "login", "--host", url, "--with-token"], {
          input: `${token}\n`,
        });
        expect(login.exitCode, login.stderr).toBe(0);
        expect(login.stderr).toContain("saved in plain text");
        expect(login.stderr).toContain("longer than the platform limit");
        expect((await hostsFile(configDir)).hosts[url]?.storage).toBe("file");
        expect(await stored(tool, env, url, "fake-user")).toBeNull();
      },
      120_000,
    );
  });

  // With no display the keyring's unlock prompt is dismissed at once, so the keyring answers
  // "locked" where a desktop would leave a dialog up until the helper's timeout. Either way gxy
  // has a keyring it cannot use, and must say so, fall back or refuse as documented, and not
  // hang. One test, in order: the lock cannot be undone, and each step leaves what the next needs.
  describe.skipIf(MODE !== "locked" || process.platform !== "linux")(
    "with the login collection locked, and nobody to unlock it",
    () => {
      test("token, status and doctor report it, a login falls back to the file, a logout says what it left behind, and none hangs", async ({
        galaxyWith,
        run,
        tool,
        configDir,
      }) => {
        // Two logins in the keyring while it is still open: one to read and log in over, one to log out of.
        const [a, b] = [await galaxyWith(), await galaxyWith()];
        for (const g of [a, b]) await seedInKeyring(run, configDir, g);
        expect(await collectionLocked(tool)).toBe(false);
        await lockCollection(tool);
        expect(await collectionLocked(tool), "the collection is locked").toBe(true);

        const tok = await run(["auth", "token", "--host", a.baseUrl]);
        expect(tok.exitCode, tok.stderr).toBe(77);
        expect(tok.stdout).toBe("");
        expect(tok.stderr).toContain("is in the system keyring, which is not available");
        expect(tok.ms).toBeLessThan(NOT_A_HANG_MS);

        const status = await run(["auth", "status", "--host", a.baseUrl]);
        expect(status.exitCode, status.stderr).toBe(1);
        expect(status.stdout + status.stderr).toContain("token unavailable");
        expect(status.ms).toBeLessThan(NOT_A_HANG_MS);

        // Doctor reports the logins it cannot read as a warning, and does not wait on the keyring.
        const doctor = await run(["doctor", "--json", "--host", a.baseUrl]);
        expect(check(doctor, "logins")).toBe("warn");
        expect(doctor.ms).toBeLessThan(NOT_A_HANG_MS);

        // A login over a keyring login: the new token goes to the file, and the old entry is
        // one gxy could not remove, so it is named for the person to remove.
        const over = await run(["auth", "login", "--host", a.baseUrl, "--with-token"], {
          input: `${a.issueToken()}\n`,
        });
        expect(over.exitCode, over.stderr).toBe(0);
        expect(over.stderr).toContain("saved in plain text");
        expect(over.stderr).toContain("may still be in the system keyring");
        expect(over.stderr).toContain(`"gxy:${a.baseUrl}"`);
        expect(over.ms).toBeLessThan(NOT_A_HANG_MS);
        expect((await hostsFile(configDir)).hosts[a.baseUrl]?.storage).toBe("file");

        // A logout of a keyring login: the record goes, the entry may not have, and it exits 1.
        const logout = await run(["auth", "logout", "--host", b.baseUrl]);
        expect(logout.exitCode, logout.stderr).toBe(1);
        expect(logout.stderr).toContain("may remain");
        expect(logout.stderr).toContain(`"gxy:${b.baseUrl}"`);
        expect(logout.ms).toBeLessThan(NOT_A_HANG_MS);
        expect((await hostsFile(configDir)).hosts).not.toHaveProperty([b.baseUrl]);

        // A first login: nothing to replace, so only the fallback and its warning.
        const c = await galaxyWith();
        const fresh = await run(["auth", "login", "--host", c.baseUrl, "--with-token"], {
          input: `${c.issueToken()}\n`,
        });
        expect(fresh.exitCode, fresh.stderr).toBe(0);
        expect(fresh.stderr).toContain("saved in plain text");
        expect(fresh.stderr).not.toContain("may still be in the system keyring");
        expect(fresh.ms).toBeLessThan(NOT_A_HANG_MS);
        expect((await hostsFile(configDir)).hosts[c.baseUrl]?.storage).toBe("file");

        // Nothing gxy did opened it again.
        expect(await collectionLocked(tool)).toBe(true);
      }, 240_000);
    },
  );

  // With a display the unlock dialog really comes up, as on a desktop, and a person can type the
  // password into it, press Escape on it, or leave it. The dialog is GNOME's (gcr-prompter) or KDE's
  // (ksecretd), answered here with xdotool. gxy waits up to 60 s for it when stderr is a terminal and
  // 5 s when it is not, so the logins a person would type run under `script`. One test, in order,
  // as for the locked keyring above: the last step unlocks it again, for the logouts.
  describe.skipIf(MODE !== "prompt" || process.platform !== "linux")(
    "with the keyring locked, and its unlock dialog on a display",
    () => {
      const title = KDE ? "KDE Wallet" : "Unlock";
      const lock = (tool: Tool) =>
        KDE
          ? tool("dbus-send", [
              "--session",
              "--print-reply",
              "--dest=org.kde.ksecretd",
              "/ksecretd",
              "org.kde.KWallet.close",
              "string:kdewallet",
              "boolean:true",
            ])
          : lockCollection(tool);
      // KDE's collection reads Locked even while its wallet is open: the wallet is what counts there.
      const locked = async (tool: Tool) => {
        if (!KDE) return collectionLocked(tool);
        const open = dbusBoolean(
          await tool("dbus-send", [
            "--session",
            "--print-reply",
            "--dest=org.kde.ksecretd",
            "/ksecretd",
            "org.kde.KWallet.isOpen",
            "string:kdewallet",
          ]),
        );
        return open === null ? null : !open;
      };
      const dialogs = async (tool: Tool) =>
        (await tool("xdotool", ["search", "--onlyvisible", "--name", title])).stdout
          .split("\n")
          .filter(Boolean);
      const activate = async (tool: Tool, id: string) => {
        await sleep(500);
        return tool("xdotool", ["windowactivate", "--sync", id]);
      };
      const answer = async (tool: Tool, id: string, with_: "password" | "Escape") => {
        // Without the focus the keys would go to another window, and the test fail later on a timing.
        // `windowactivate` can exit 0 when the window manager has died, so ask the X server too. A
        // dialog takes the focus itself once activated, which can be a moment later. GTK gives it to a
        // hidden child window: `getwindowfocus` without `-f` answers the window that child is in.
        const focus = await activate(tool, id);
        expect(focus.exitCode, `the dialog did not get the focus: ${focus.stderr}`).toBe(0);
        await expect
          .poll(async () => (await tool("xdotool", ["getwindowfocus"])).stdout.trim(), {
            timeout: 3_000,
            message: "the window with the focus is the dialog",
          })
          .toBe(id);
        if (with_ === "password") {
          await tool("xdotool", ["type", "--delay", "40", PASSWORD]);
          await tool("xdotool", ["key", "Return"]);
        } else await tool("xdotool", ["key", "Escape"]);
      };
      /**
       * Escape on whatever dialog is still up, and wait until none is: a clean screen for the next
       * step, not a check on gxy. A dialog gxy gave up on can outlive it (on GNOME it does: killing
       * the helper does not take the prompt down), and this closes that one too.
       */
      const closeDialogs = async (tool: Tool) => {
        for (let i = 0; i < 25; i++) {
          const up = await dialogs(tool);
          if (up.length === 0) return true;
          // One that closed by itself since the search cannot be activated, and needs no Escape.
          if (i % 5 === 4)
            for (const id of up)
              if ((await activate(tool, id)).exitCode === 0)
                await tool("xdotool", ["key", "Escape"]);
          await sleep(200);
        }
        return false;
      };
      /**
       * Run `running` to its end, counting the dialogs that come up and handing each to `onShown`.
       * A dialog is a window not seen before: one asked for again is a new window, and can come up
       * within a poll of the last one closing, so a count of "no window, then a window" would miss
       * it (it did, with #301's fix taken out). Windows that turn up together count once.
       */
      const watch = async (
        tool: Tool,
        running: Promise<Ran>,
        onShown?: (n: number, id: string) => Promise<void>,
      ) => {
        // An object, not a `let`: the loop reads what the callback sets.
        const state = { done: false };
        const ended = running.finally(() => {
          state.done = true;
        });
        const seen = new Set<string>();
        let shown = 0;
        while (!state.done) {
          const fresh = (await dialogs(tool)).filter((id) => !seen.has(id));
          for (const id of fresh) seen.add(id);
          if (fresh.length > 0) {
            shown += 1;
            await onShown?.(shown, fresh[0]!);
          }
          await sleep(200);
        }
        // One more look: a dialog raised since the last one is still up (it outlives gxy), and counts.
        if ((await dialogs(tool)).some((id) => !seen.has(id))) shown += 1;
        return { ran: await ended, shown };
      };
      /** gxy with stderr on a terminal, as a person runs it, and the token from a file. */
      const atTerminal = async (
        env: Record<string, string>,
        args: string[],
        tokenFile: string,
      ): Promise<Ran> => {
        const q = (a: string) => `'${a.replaceAll("'", "'\\''")}'`;
        const t0 = Date.now();
        const r = await execa(
          "script",
          [
            "-qec",
            `${[process.execPath, gxy, ...args].map(q).join(" ")} < ${q(tokenFile)}`,
            "/dev/null",
          ],
          {
            cwd: tmpdir(),
            extendEnv: false,
            env,
            stdin: "ignore",
            reject: false,
            timeout: 90_000,
          },
        );
        const text = stripVTControlCharacters(r.stdout).replaceAll("\r", "");
        return { exitCode: r.exitCode, stdout: text, stderr: text, ms: Date.now() - t0 };
      };

      test("Escape asks once, doctor raises no dialog, one nobody answers is given up on, and the password typed into it lets the token in", async ({
        galaxyWith,
        run,
        tool,
        env,
        configDir,
      }) => {
        const tokenFile = join(dirname(configDir), "token");
        // Two logins in the keyring while it is open: one to log in over, one for doctor to look at.
        const [a, b] = [await galaxyWith(), await galaxyWith()];
        for (const g of [a, b]) await seedInKeyring(run, configDir, g);
        await lock(tool);
        expect(await locked(tool), "the keyring is locked").toBe(true);

        // A login over a keyring login, at a terminal, and Escape on the dialog. The person has said
        // no: it is not asked again (the old secret's read, the write and the old entry's delete
        // would each raise it), so the login goes to the file at once and names the old entry.
        await writeFile(tokenFile, `${a.issueToken()}\n`);
        const over = await watch(
          tool,
          atTerminal(env, ["auth", "login", "--host", a.baseUrl, "--with-token"], tokenFile),
          (_, id) => answer(tool, id, "Escape"),
        );
        expect(over.ran.exitCode, over.ran.stdout).toBe(0);
        expect(over.shown, "dialogs raised").toBe(1);
        expect(over.ran.ms).toBeLessThan(NOT_A_HANG_MS);
        expect(over.ran.stdout).toContain("unlock prompt was dismissed");
        expect(over.ran.stdout).toContain("saved in plain text");
        expect(over.ran.stdout).toContain("may still be in the system keyring");
        expect(over.ran.stdout).toContain(`"gxy:${a.baseUrl}"`);
        expect((await hostsFile(configDir)).hosts[a.baseUrl]?.storage).toBe("file");
        expect(await closeDialogs(tool), "every dialog closed").toBe(true);

        // Doctor looks before it reads: the logins check warns, and no dialog comes up.
        const doctor = await watch(tool, run(["doctor", "--json", "--host", b.baseUrl]));
        expect(check(doctor.ran, "logins")).toBe("warn");
        expect(doctor.shown, "dialogs raised").toBe(0);
        expect(doctor.ran.ms).toBeLessThan(10_000);

        // A first login with stderr not a terminal: the dialog comes up, nobody answers it, and
        // gxy gives up after 5 s, falls back to the file and says why, with no "Waiting" notice.
        const c = await galaxyWith();
        const left = await watch(
          tool,
          run(["auth", "login", "--host", c.baseUrl, "--with-token"], {
            input: `${c.issueToken()}\n`,
          }),
        );
        expect(left.ran.exitCode, left.ran.stderr).toBe(0);
        expect(left.shown, "dialogs raised").toBe(1);
        expect(left.ran.ms).toBeGreaterThanOrEqual(4_000);
        expect(left.ran.ms).toBeLessThan(NOT_A_HANG_MS);
        expect(left.ran.stderr).toMatch(/did not answer a \w+ within 5000 ms/);
        expect(left.ran.stderr).toContain("saved in plain text");
        expect(left.ran.stderr).not.toContain("Waiting for the system keyring");
        expect(await closeDialogs(tool), "every dialog closed").toBe(true);

        // A first login at a terminal, and the password typed into the dialog: the keyring is
        // unlocked and the token goes into it, as if it had been open all along.
        const d = await galaxyWith();
        const token = d.issueToken({ accessToken: "fake-contract-typed-0000000006" });
        await writeFile(tokenFile, `${token}\n`);
        const typed = await watch(
          tool,
          atTerminal(env, ["auth", "login", "--host", d.baseUrl, "--with-token"], tokenFile),
          (_, id) => answer(tool, id, "password"),
        );
        expect(typed.ran.exitCode, typed.ran.stdout).toBe(0);
        expect(typed.shown, "dialogs raised").toBe(1);
        expect(typed.ran.stdout).toContain("Token stored in the system keyring");
        expect(typed.ran.stdout).not.toContain("plain text");
        // ksecretd can answer a search made just after the wallet opened with nothing.
        await expect
          .poll(() => stored(tool, env, d.baseUrl, "fake-user"), { timeout: 5_000 })
          .toBe(token);
        expect(await locked(tool), "unlocked by the typed password").toBe(false);
        expect(await closeDialogs(tool), "every dialog closed").toBe(true);

        // The old entry the Escape left behind, now that the keyring is open again.
        await tool("secret-tool", [
          "clear",
          "service",
          `gxy:${a.baseUrl}`,
          "username",
          "fake-user",
        ]);
        expect(await stored(tool, env, a.baseUrl, "fake-user")).toBeNull();
      }, 300_000);
    },
  );
});
