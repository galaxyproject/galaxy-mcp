/**
 * `doctor` only reads: it does not repair a `hosts.yml` that others can read (which `gxy auth` does
 * on its next read) or write anything. It reads the keyring with the short, non-interactive limit
 * (a locked keyring may still show its own unlock prompt, which doctor never answers).
 */
import { chmod, readFile, stat, readdir } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { FileStore } from "../../src/auth/file-store";
import { KeyringStore } from "../../src/auth/keyring-store";
import { CombinedStore } from "../../src/auth/store";
import { FakeKeyring, useTempDir } from "../auth/harness";
import { doctorHarness, fakeLogin } from "./harness";
import { galaxyFetch, HOST, row, runJson } from "./helpers";

const tmp = useTempDir("gxy-doctor-");
const posix = process.platform === "win32" ? it.skip : it;

async function seed(dir: string, mode: number) {
  const writer = new FileStore(dir);
  const { token, ...summary } = fakeLogin({ baseUrl: HOST, token: "tok-aaaaaaaa" });
  await writer.put({ ...summary, token, storage: "file" });
  await chmod(join(dir, "hosts.yml"), mode);
}

describe("a read-only look at hosts.yml", () => {
  posix("leaves a file others can read as it is, and says nothing was changed", async () => {
    const dir = join(tmp.path, "cfg");
    await seed(dir, 0o644);
    const before = await readFile(join(dir, "hosts.yml"), "utf8");
    const warnings: string[] = [];
    const reader = new FileStore(dir, undefined, (m) => warnings.push(m), process.getuid?.(), undefined, undefined, false);
    expect((await reader.list()).map((l) => l.baseUrl)).toEqual([HOST]);
    expect((await stat(join(dir, "hosts.yml"))).mode & 0o777).toBe(0o644);
    expect(await readFile(join(dir, "hosts.yml"), "utf8")).toBe(before);
    expect(warnings).toEqual([]);
    // What the flag is for: the ordinary store repairs it on the same read.
    await new FileStore(dir).list();
    expect((await stat(join(dir, "hosts.yml"))).mode & 0o777).toBe(0o600);
  });

  posix("is what doctor reports on, with the real store: warns, fixes nothing, writes nothing", async () => {
    const dir = join(tmp.path, "cfg");
    await seed(dir, 0o644);
    const files = async () => (await readdir(dir)).sort();
    const before = await files();
    const keyring = new FakeKeyring();
    const store = new CombinedStore(new FileStore(dir, undefined, () => {}, process.getuid?.(), undefined, undefined, false), new KeyringStore(keyring, 50, { interactive: false }));
    const h = doctorHarness({ fetch: galaxyFetch({ users: { "tok-aaaaaaaa": "ann" } }), now: () => new Date() });
    h.deps.store = store;
    h.deps.configDir = dir;
    h.deps.uid = process.getuid?.();
    h.deps.inspect = async (p) => {
      const { lstat } = await import("node:fs/promises");
      const st = await lstat(p).catch(() => null);
      return st && { isFile: st.isFile(), isDirectory: st.isDirectory(), isSymlink: st.isSymbolicLink(), mode: st.mode, uid: st.uid };
    };
    const { rows } = await runJson(h);
    expect(row(rows, "credential-file")).toMatchObject({ status: "warn", fix: expect.stringContaining("chmod 600") });
    expect(row(rows, "logins").status).toBe("ok");
    expect((await stat(join(dir, "hosts.yml"))).mode & 0o777).toBe(0o644);
    expect(await files()).toEqual(before);
    // A file-stored login needs nothing from the keyring.
    expect(keyring.calls).toEqual([]);
  });
});
