/**
 * `gxy auth` against a real Galaxy: the opt-in live check, like `bin.smoke.int.test.ts`, and run
 * the same way (`pnpm build` first). Every other auth test talks to the fake Galaxy in
 * `test/support`, so this is the one that would notice the fake and a real Galaxy drifting apart:
 * what `/api/version` answers to the check made before a key is sent, what `/api/users/current`
 * answers to an API key, what `get_user` gets back with a stored login.
 *
 * It runs when GALAXY_URL and GALAXY_API_KEY (or GXY_LIVE_URL and GXY_LIVE_API_KEY) are set,
 * read through `inject("gxyLive")` as global-setup.ts explains. Point it at a test Galaxy and a
 * test user, never at your own account on a production one. It changes nothing on the Galaxy: a
 * pasted key is only forgotten at logout, not revoked, and the test checks that it still works
 * afterwards. Locally, nothing of yours is touched: the home and the config dir are a temp dir,
 * and the keyring is off (the keyring itself is the keyring contract test's job).
 */
import { describe, expect, inject, it } from "vitest";
import { execa } from "execa";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const bin = fileURLToPath(new URL("../../dist/gxy.js", import.meta.url));
const { url: BASE_URL, apiKey: KEY } = inject("gxyLive");
const run = BASE_URL && KEY ? describe : describe.skip;

interface CurrentUser {
  id: string;
  username: string;
}

/** The user the key belongs to, asked of Galaxy directly, not through gxy. */
async function currentUser(base: string, key: string): Promise<CurrentUser> {
  const r = await fetch(new URL("api/users/current", base.endsWith("/") ? base : `${base}/`), {
    headers: { "x-api-key": key },
  });
  expect(r.status, "GET /api/users/current with the key").toBe(200);
  return (await r.json()) as CurrentUser;
}

/** Every file under `root` whose bytes contain `needle`. */
async function filesHolding(root: string, needle: string): Promise<string[]> {
  const found: string[] = [];
  for (const entry of await readdir(root, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const path = join(entry.parentPath, entry.name);
    if ((await readFile(path, "utf8")).includes(needle)) found.push(path);
  }
  return found;
}

run("gxy auth against a real Galaxy", () => {
  it("logs in with an API key, shows and uses the login, logs out, and never prints the key", async () => {
    const base = BASE_URL!;
    const key = KEY!;
    const work = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-live-auth-"));
    try {
      // The whole environment gxy sees: no GALAXY_URL or GALAXY_API_KEY, which would override
      // the stored login, so every command below uses the login, or fails without it. The
      // working directory is the empty temp dir, so no `.env` is read.
      const env: Record<string, string> = {
        PATH: process.env.PATH ?? "",
        HOME: work,
        USERPROFILE: work,
        GXY_CONFIG_DIR: join(work, "config"),
        GXY_NO_KEYRING: "1",
        NO_COLOR: "1",
      };
      if (process.env.SystemRoot) env.SystemRoot = process.env.SystemRoot;
      // The key in any form a log or a header would carry it.
      const forms = [key, Buffer.from(key).toString("base64"), encodeURIComponent(key)];
      // What gxy printed, as an assertion may show it on failure. The checks at the end catch the
      // key in the output, but an earlier assertion that fails prints the output first, into a CI
      // log or a terminal, so every one of them gets it with the key taken out.
      const masked = (s: string) => forms.reduce((t, form) => t.replaceAll(form, "<the key>"), s);
      /** What every command printed, but `auth token`'s stdout, whose job is to print the key. */
      const printed: { what: string; text: string }[] = [];
      const gxy = async (args: string[], input?: string, keepStdout = true) => {
        const r = await execa(process.execPath, [bin, ...args], {
          cwd: work,
          extendEnv: false,
          env,
          reject: false,
          timeout: 60_000,
          ...(input === undefined ? { stdin: "ignore" as const } : { input }),
        });
        printed.push({ what: `${args.join(" ")} (stderr)`, text: r.stderr });
        if (keepStdout) printed.push({ what: `${args.join(" ")} (stdout)`, text: r.stdout });
        // `auth token`'s stdout is returned as it is, for the check that it is the key.
        const stdout = keepStdout ? masked(r.stdout) : r.stdout;
        return { exitCode: r.exitCode, stdout, stderr: masked(r.stderr) };
      };

      const me = await currentUser(base, key);

      // `--insecure-storage`, because the keyring is off and gxy keeps an admin's key only in the
      // keyring unless told the file will do, and a test Galaxy's key may well be an admin's.
      const login = await gxy(
        ["auth", "login", "--host", base, "--with-token", "--insecure-storage"],
        key,
      );
      expect(login.exitCode, login.stderr).toBe(0);
      expect(login.stderr).toContain(`as ${me.username}`);

      const status = await gxy(["auth", "status"]);
      expect(status.exitCode, status.stderr).toBe(0);
      expect(status.stdout + status.stderr).toContain(me.username);

      const token = await gxy(["auth", "token"], undefined, false);
      expect(token.exitCode, token.stderr).toBe(0);
      expect(token.stdout.trim() === key, "auth token prints the stored key").toBe(true);

      const user = await gxy(["get_user", "--format", "json"]);
      expect(user.exitCode, user.stderr).toBe(0);
      expect((JSON.parse(user.stdout) as { data: { id: string } }).data.id).toBe(me.id);

      const logout = await gxy(["auth", "logout", "--host", base]);
      expect(logout.exitCode, logout.stderr).toBe(0);
      const after = await gxy(["auth", "status"]);
      expect(after.exitCode, "auth status after logout").not.toBe(0);

      // Logout forgets a pasted key and does not revoke it: it may be in use elsewhere.
      expect((await currentUser(base, key)).id, "the key still works after logout").toBe(me.id);

      // The key, in any of its forms, in anything printed or left behind.
      for (const form of forms) {
        expect(
          printed.filter((p) => p.text.includes(form)).map((p) => p.what),
          "commands that printed the key",
        ).toEqual([]);
        expect(await filesHolding(work, form), "files holding the key after logout").toEqual([]);
      }
    } finally {
      await rm(work, { recursive: true, force: true });
    }
  }, 120_000);
});
