/**
 * macOS asks before a program reads a Keychain entry that another program wrote, and an upgraded
 * node counts as another program. This presses Deny on that dialog, against the built binary and the
 * real login keychain.
 *
 * Off unless `GXY_KEYCHAIN_DENIED` is set, because it writes to the login keychain and presses
 * buttons on the screen: `pnpm test:keychain` in CI. On your own Mac it also needs your terminal to
 * be allowed under Privacy & Security, Accessibility. The upgraded node is a copy of this one, signed
 * again under another name. The logins run under `script`, because gxy gives a dialog 5 s when stderr
 * is not a terminal.
 */
import { afterAll, beforeAll, describe, expect, test as base } from "vitest";
import { execa } from "execa";
import { copyFile, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir, userInfo } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";

const ON = process.platform === "darwin" && process.env.GXY_KEYCHAIN_DENIED === "1";

const pkgDir = fileURLToPath(new URL("../..", import.meta.url));
const outDir = join(pkgDir, "node_modules", ".cache", "gxy-keychain-denied");
const gxy = join(outDir, "gxy.js");
const upgradedNode = join(outDir, "node-upgraded");

/**
 * Presses Deny if the Keychain's dialog is up and asks about a gxy test login, never another
 * program's, and waits for it to go so that it is not counted twice. Prints the dialog's text, or
 * nothing with no dialog.
 */
const PRESS_DENY = `
tell application "System Events"
  if not (exists process "SecurityAgent") then return ""
  tell process "SecurityAgent"
    if not (exists button "Deny" of window 1) then return ""
    set asked to value of static text 1 of window 1
    if asked does not contain "gxy:http://127.0.0.1" then return ""
    click button "Deny" of window 1
    repeat 20 times
      if not (exists button "Deny" of window 1) then exit repeat
      if value of static text 1 of window 1 is not asked then exit repeat
      delay 0.1
    end repeat
    return asked
  end tell
end tell`;

interface Ran {
  exitCode: number | undefined;
  output: string;
  /** What each dialog that came up asked, in order. */
  dialogs: string[];
}

const test = base.extend<{
  env: Record<string, string>;
  /** A login by the node that is not upgraded, so that the entry is that node's. */
  seeded: (accessToken: string) => Promise<FakeGalaxy>;
  /** gxy on the upgraded node, at a terminal, with Deny pressed on every dialog. */
  runDenied: (args: string[], input?: string) => Promise<Ran>;
}>({
  env: async ({ onTestFinished }, use) => {
    const dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-denied-"));
    onTestFinished(() => rm(dir, { recursive: true, force: true }));
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) if (v !== undefined) env[k] = v;
    Reflect.deleteProperty(env, "GXY_NO_KEYRING");
    // The Keychain is found through HOME, which safe-env.ts points at a temp directory.
    await use({ ...env, HOME: userInfo().homedir, GXY_CONFIG_DIR: join(dir, "config") });
  },
  seeded: async ({ env, onTestFinished }, use) =>
    use(async (accessToken) => {
      const galaxy = await startFakeGalaxy();
      onTestFinished(() => galaxy.close());
      const url = galaxy.baseUrl;
      onTestFinished(async () => {
        await execa("security", ["delete-generic-password", "-s", `gxy:${url}`], {
          env,
          reject: false,
          timeout: 30_000,
        });
      });
      const login = await execa(
        process.execPath,
        [gxy, "auth", "login", "--host", url, "--with-token"],
        {
          extendEnv: false,
          env,
          input: `${galaxy.issueToken({ accessToken })}\n`,
          timeout: 60_000,
        },
      );
      expect(login.stderr).toContain("Token stored in the system keyring");
      return galaxy;
    }),
  runDenied: async ({ env }, use) =>
    use(async (args, input) => {
      const command = 'printf "%s" "$GXY_TEST_INPUT" | "$0" "$@"';
      const child = execa(
        "script",
        ["-q", "/dev/null", "sh", "-c", command, upgradedNode, gxy, ...args],
        {
          extendEnv: false,
          env: { ...env, GXY_TEST_INPUT: input ?? "" },
          stdin: "ignore",
          reject: false,
          timeout: 90_000,
          all: true,
        },
      );
      const state = { done: false };
      void child.finally(() => (state.done = true));
      const dialogs: string[] = [];
      let problem = "";
      while (!state.done) {
        const press = await execa("osascript", ["-e", PRESS_DENY], {
          reject: false,
          timeout: 20_000,
        });
        // -1719 and -1728: the window went between two lines of the script. Anything else (such as
        // no leave to use Accessibility) would otherwise look like a dialog that never came up.
        if (press.exitCode === 0) {
          if (press.stdout.trim()) dialogs.push(press.stdout.trim());
        } else if (!/-1719|-1728/.test(press.stderr)) problem = press.stderr;
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
      const r = await child;
      expect(problem, "pressing Deny").toBe("");
      return { exitCode: r.exitCode, output: r.all, dialogs };
    }),
});

/** Whether the entry is there. `security` lists it without asking, and does not print the secret. */
async function entryExists(env: Record<string, string>, url: string): Promise<boolean> {
  const r = await execa("security", ["find-generic-password", "-s", `gxy:${url}`], {
    env,
    reject: false,
    timeout: 30_000,
  });
  return r.exitCode === 0;
}

describe.skipIf(!ON)("Deny on the Keychain's dialog, after node was upgraded", () => {
  beforeAll(async () => {
    await execa("tsup", [], { cwd: join(pkgDir, "..", "galaxy-ops"), preferLocal: true });
    await execa("tsup", ["--out-dir", outDir], { cwd: pkgDir, preferLocal: true });
    await writeFile(join(outDir, "package.json"), '{"type":"module"}\n');
    await copyFile(process.execPath, upgradedNode);
    await execa("codesign", ["-f", "-s", "-", "-i", "gxy-test-upgraded-node", upgradedNode]);
  }, 240_000);

  afterAll(async () => {
    await rm(outDir, { recursive: true, force: true });
  });

  test("a login over a Keychain login asks once, says macOS refused, and names the entry it left, and so does the next login", async ({
    env,
    seeded,
    runDenied,
  }) => {
    const galaxy = await seeded("fake-denied-old-000000000001");
    const url = galaxy.baseUrl;
    const token = galaxy.issueToken({ accessToken: "fake-denied-new-000000000002" });
    const r = await runDenied(["auth", "login", "--host", url, "--with-token"], token);
    expect(r.exitCode, r.output).toBe(0);
    expect(r.dialogs, r.output).toHaveLength(1);
    expect(r.dialogs[0]).toContain(`gxy:${url}`);
    expect(r.output).toContain("macOS did not give access to this login in the Keychain");
    expect(r.output).toContain("so a write was not tried");
    expect(r.output).not.toMatch(/No system keyring|already exists/);
    expect(r.output).toMatch(/The earlier token for .* may still be in the system keyring/);
    expect(r.output).toContain(`Remove the entry "gxy:${url}"`);
    expect(r.output).not.toContain(token);
    // Both halves are true: the new token is in the file, and the old one is still in the Keychain.
    expect(await readFile(join(env.GXY_CONFIG_DIR!, "hosts.yml"), "utf8")).toContain(token);
    expect(await entryExists(env, url)).toBe(true);

    // The login is in the file by now, so this time it is the write that raises the dialog.
    const again = await runDenied(["auth", "login", "--host", url, "--with-token"], token);
    expect(again.exitCode, again.output).toBe(0);
    expect(again.dialogs, again.output).toHaveLength(1);
    expect(again.output).toContain("macOS did not give access to this login in the Keychain");
    expect(again.output).not.toContain("No system keyring");
  }, 180_000);

  test("status asks once for each login", async ({ seeded, runDenied }) => {
    const urls = [
      (await seeded("fake-denied-one-000000000003")).baseUrl,
      (await seeded("fake-denied-two-000000000004")).baseUrl,
    ];
    const r = await runDenied(["auth", "status"]);
    expect(r.exitCode, r.output).toBe(1);
    expect(r.dialogs, r.output).toHaveLength(2);
    for (const url of urls) expect(r.dialogs.join("\n")).toContain(`gxy:${url}`);
  }, 180_000);
});
