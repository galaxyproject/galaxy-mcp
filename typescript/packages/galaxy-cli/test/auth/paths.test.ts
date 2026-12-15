/** How a path is shown to a person: `~/…` under their home directory, and as it is anywhere else. */
import { chmod, mkdir, writeFile } from "node:fs/promises";
import { join, sep } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FileStore, type HostRecord } from "../../src/auth/file-store";
import { hostsFile, tildePath } from "../../src/auth/paths";
import { createCredentialStore } from "../../src/auth/store";
import { statusCommand } from "../../src/auth/commands/status";
import { logoutCommand } from "../../src/auth/commands/logout";
import { describeStorage } from "../../src/auth/commands/common";
import { HOST, fakeLogin, harness, useTempDir } from "./harness";

// A path as the code under test shows it: with the platform's separator, so `~/cfg` is `~\cfg` on Windows.
const native = (posixPath: string): string => posixPath.split("/").join(sep);
// Windows has no POSIX modes, so a directory or file cannot be made too open there.
const posixModes = process.platform !== "win32";

describe("tildePath", () => {
  it("shows a path under home as ~/…", () => {
    expect(tildePath("/home/tom/.config/gxy/hosts.yml", "/home/tom", "linux")).toBe(
      "~/.config/gxy/hosts.yml",
    );
  });

  it("shows the home directory itself as ~", () => {
    expect(tildePath("/home/tom", "/home/tom", "linux")).toBe("~");
    expect(tildePath("/home/tom/", "/home/tom", "linux")).toBe("~/");
  });

  it("leaves a path outside home as it is", () => {
    expect(tildePath("/etc/gxy/hosts.yml", "/home/tom", "linux")).toBe("/etc/gxy/hosts.yml");
    expect(tildePath("/home", "/home/tom", "linux")).toBe("/home");
  });

  it("does not take a lookalike for a path under home: whole components only", () => {
    expect(tildePath("/home/tomx/.config/gxy/hosts.yml", "/home/tom", "linux")).toBe(
      "/home/tomx/.config/gxy/hosts.yml",
    );
    expect(tildePath("/home/tom-backup/hosts.yml", "/home/tom", "linux")).toBe(
      "/home/tom-backup/hosts.yml",
    );
    expect(tildePath("/home/tomx", "/home/tom", "linux")).toBe("/home/tomx");
  });

  it("is case-sensitive on Linux and macOS", () => {
    expect(tildePath("/home/Tom/x", "/home/tom", "linux")).toBe("/home/Tom/x");
  });

  it("copes with a home that ends in a separator", () => {
    expect(tildePath("/home/tom/x", "/home/tom/", "linux")).toBe("~/x");
  });

  it("does not abbreviate anything when home is the root or empty", () => {
    expect(tildePath("/etc/x", "/", "linux")).toBe("/etc/x");
    expect(tildePath("/etc/x", "", "linux")).toBe("/etc/x");
  });

  it("works on Windows paths, ignoring case and keeping the backslashes", () => {
    expect(tildePath("C:\\Users\\Tom\\AppData\\gxy\\hosts.yml", "C:\\Users\\Tom", "win32")).toBe(
      "~\\AppData\\gxy\\hosts.yml",
    );
    expect(tildePath("c:\\users\\tom\\x", "C:\\Users\\Tom", "win32")).toBe("~\\x");
    expect(tildePath("C:\\Users\\Tomx\\x", "C:\\Users\\Tom", "win32")).toBe("C:\\Users\\Tomx\\x");
    expect(tildePath("D:\\tools\\gxy", "C:\\Users\\Tom", "win32")).toBe("D:\\tools\\gxy");
  });

  it("names the credential file inside the config directory", () => {
    expect(hostsFile(join("/home/tom/.config/gxy"))).toBe(
      join("/home/tom/.config/gxy", "hosts.yml"),
    );
    expect(hostsFile("/home/tom/.config/gxy", "linux")).toBe("/home/tom/.config/gxy/hosts.yml");
    expect(hostsFile("C:\\Users\\Tom\\.config\\gxy", "win32")).toBe(
      "C:\\Users\\Tom\\.config\\gxy\\hosts.yml",
    );
  });

  // doctor judges the machine it is told about, which in its tests is not the one they run on.
  it("names the file in a login's storage as the platform it is given would, on any machine", () => {
    expect(describeStorage("file", HOST, "/home/tom/.config/gxy", "/home/tom", "linux")).toBe(
      "plaintext file ~/.config/gxy/hosts.yml (readable only by you)",
    );
    expect(
      describeStorage("file", HOST, "C:\\Users\\Tom\\.config\\gxy", "C:\\Users\\Tom", "win32"),
    ).toBe("plaintext file ~\\.config\\gxy\\hosts.yml (readable only by you)");
  });
});

// What each message that names a file shows, from the real store on a real directory. The home
// directory is the temp one, so a path under it is `~/…` and one outside it is absolute.
describe("a path in a message", () => {
  const tmp = useTempDir("gxy-tilde-");
  const dirOf = () => join(tmp.path, "cfg");
  const rec = (): HostRecord => {
    const { token, ...rest } = fakeLogin();
    return { ...rest, storage: "file", token };
  };
  const store = (home: string, warn: (m: string) => void = () => {}) =>
    new FileStore(dirOf(), undefined, warn, undefined, home);

  it.skipIf(!posixModes)(
    "is ~/… in the permission fix, for the directory and the file",
    async () => {
      const warnings: string[] = [];
      const s = store(tmp.path, (m) => warnings.push(m));
      await s.put(rec());
      await chmod(s.path, 0o644);
      await chmod(s.dir, 0o755);
      await s.list();
      expect(warnings).toContain("~/cfg was accessible to others (755); changed it to 700.");
      expect(warnings).toContain(
        "~/cfg/hosts.yml was readable by others (644); changed it to 600.",
      );
    },
  );

  it.skipIf(!posixModes)("is absolute when the file is outside home", async () => {
    const warnings: string[] = [];
    const s = store(join(tmp.path, "elsewhere"), (m) => warnings.push(m));
    await s.put(rec());
    await chmod(s.dir, 0o755);
    await s.list();
    expect(warnings).toEqual([`${dirOf()} was accessible to others (755); changed it to 700.`]);
  });

  it("is ~/… when the file cannot be read, is not valid, or is refused", async () => {
    await mkdir(dirOf(), { mode: 0o700 });
    const path = join(dirOf(), "hosts.yml");
    await writeFile(path, "hosts: [not, a, mapping\n", { mode: 0o600 });
    const bad = await store(tmp.path)
      .list()
      .catch((e: unknown) => (e as Error).message);
    expect(bad).toMatch(/^~[\\/]cfg[\\/]hosts\.yml is not valid/);
    if (!posixModes) return; // the refusal below needs a mode that others can write
    await chmod(path, 0o666);
    const open = await store(tmp.path)
      .list()
      .catch((e: unknown) => (e as Error).message);
    expect(open).toMatch(/^Refusing to use ~\/cfg\/hosts\.yml: it is writable by others/);
    expect(open).not.toContain(tmp.path);
  });

  it("is ~/… when a login was written by a newer gxy", async () => {
    await mkdir(dirOf(), { mode: 0o700 });
    await writeFile(
      join(dirOf(), "hosts.yml"),
      `hosts:\n  ${HOST}:\n    version: 99\n    storage: somewhere\n`,
      { mode: 0o600 },
    );
    const e = await store(tmp.path)
      .get(HOST)
      .catch((x: unknown) => (x as Error).message);
    expect(e).toContain(`in ${native("~/cfg/hosts.yml")} was written by a newer version of gxy`);
  });

  it("is ~/… in the plain-text storage warning, and in the refusal that names the file", async () => {
    const env = { GXY_NO_KEYRING: "1", GXY_CONFIG_DIR: dirOf() };
    const s = createCredentialStore(env, tmp.path, () => {});
    const { token, ...login } = fakeLogin();
    const put = await s.put({ ...login, token });
    expect(put.warning).toBe(
      `GXY_NO_KEYRING is set; token saved in plain text at ${native("~/cfg/hosts.yml")} (readable only by you)`,
    );
    await expect(s.put({ ...login, token }, {}).then(() => s.delete(HOST))).resolves.toBe(true);
    const refused = await s
      .put({ ...login, token }, { requireKeyring: true })
      .catch((e: unknown) => (e as Error).message);
    expect(refused).toContain(`keep it in ${native("~/cfg/hosts.yml")} (`);
  });
});

describe("the default store's own lines", () => {
  const tmp = useTempDir("gxy-warn-");
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.skipIf(!posixModes)("start with ! and not 'warning:'", async () => {
    const written: string[] = [];
    vi.spyOn(process.stderr, "write").mockImplementation((s) => (written.push(String(s)), true));
    const env = { GXY_NO_KEYRING: "1", GXY_CONFIG_DIR: join(tmp.path, "cfg") };
    const s = createCredentialStore(env, tmp.path);
    const { token, ...login } = fakeLogin();
    await s.put({ ...login, token });
    await chmod(join(tmp.path, "cfg"), 0o755);
    await s.list();
    expect(written).toEqual(["! ~/cfg was accessible to others (755); changed it to 700.\n"]);
    expect(written.join("")).not.toMatch(/warning:/i);
  });
});

// Where each login lives, said by the commands that look at it or remove it. The home directory is
// the test run's (safe-env.ts), so the default `~/.config/gxy` is `~/.config/gxy`.
describe("where a login is kept", () => {
  const HOSTS = native("~/.config/gxy/hosts.yml");
  const SERVICE = `gxy:${HOST}`;

  it("status names the file for a plain-text login", async () => {
    const h = harness();
    h.store.seed(fakeLogin(), "file");
    await statusCommand({}, h.deps);
    expect(h.cap.err).toContain(`  Storage  plaintext file ${HOSTS} (readable only by you)\n`);
  });

  it("status names the keyring entry for a keyring login", async () => {
    const h = harness({ stored: [fakeLogin()] });
    await statusCommand({}, h.deps);
    expect(h.cap.err).toContain(`  Storage  system keyring (${SERVICE})\n`);
  });

  it("status shows a configured directory outside home as it is", async () => {
    const h = harness({ env: { GXY_CONFIG_DIR: "/srv/gxy" } });
    h.store.seed(fakeLogin(), "file");
    await statusCommand({}, h.deps);
    expect(h.cap.err).toContain(`  Storage  plaintext file ${join("/srv/gxy", "hosts.yml")} (`);
  });

  it("logout says it removed a plain-text login from the file", async () => {
    const h = harness();
    h.store.seed(fakeLogin({ method: "pasted", scopes: [], expiresAt: null }), "file");
    expect(await logoutCommand({}, h.deps)).toBe(0);
    expect(h.cap.err).toContain(`✓ Removed the stored API key for ${HOST} from ${HOSTS}\n`);
  });

  it("logout says it removed a keyring login from the keyring and the file, both", async () => {
    const h = harness({ stored: [fakeLogin()] });
    expect(await logoutCommand({}, h.deps)).toBe(0);
    expect(h.cap.err).toContain(
      `✓ Removed the stored login for ${HOST} from the system keyring (${SERVICE}) and ${HOSTS}\n`,
    );
  });

  it("logout does not claim a removal that did not happen", async () => {
    const h = harness({ stored: [fakeLogin()] });
    h.store.delete = async () => {
      throw new Error("the keyring would not confirm");
    };
    expect(await logoutCommand({}, h.deps)).toBe(1);
    expect(h.cap.err).toContain(`! Could not remove the stored login for ${HOST}.`);
    expect(h.cap.err).not.toContain("✓ Removed");
  });
});
