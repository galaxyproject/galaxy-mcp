/** Long lines on a terminal: where they break, and what never does. */
import { chmod, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { fail } from "../../src/auth/commands/common";
import { loginCommand } from "../../src/auth/commands/login";
import { logoutCommand } from "../../src/auth/commands/logout";
import { statusCommand } from "../../src/auth/commands/status";
import { createAuthDeps } from "../../src/auth/deps";
import { AuthError } from "../../src/auth/types";
import { wrapLines } from "../../src/auth/wrap";
import { Capture, fakeLogin, harness, HOST, useTempDir } from "./harness";

const tty = (columns: number) => ({ isTTY: true, columns });

describe("wrapLines", () => {
  it("breaks between words, and indents the rest by two columns", () => {
    expect(wrapLines("Not logged in to that Galaxy yet", tty(20))).toBe(
      "Not logged in to\n  that Galaxy yet",
    );
  });

  it("fills a line to the last column, and leaves one that fits alone", () => {
    expect(wrapLines("aaaaaaaaa bbbbbbbbbb", tty(20))).toBe("aaaaaaaaa bbbbbbbbbb");
    expect(wrapLines("aaaaaaaaa bbbbbbbbbb c", tty(20))).toBe("aaaaaaaaa bbbbbbbbbb\n  c");
    expect(wrapLines("aaaaaaaaaa bbbbbbbbbb", tty(20))).toBe("aaaaaaaaaa\n  bbbbbbbbbb");
  });

  it("puts the rest under the text after a mark, and keeps a line's own indentation", () => {
    expect(wrapLines("✗ The login was refused", tty(20))).toBe("✗ The login was\n  refused");
    expect(wrapLines("  ! This token never expires", tty(20))).toBe(
      "  ! This token never\n    expires",
    );
    expect(wrapLines("      then try it again", tty(20))).toBe("      then try it\n        again");
  });

  // The next login starts at the same two columns, so the rest of this one must not.
  it("puts the rest of a list's entry further in than the entry", () => {
    expect(wrapLines("  a.example: user ada, plaintext file\n  b.example: user bob", tty(30))).toBe(
      "  a.example: user ada,\n    plaintext file\n  b.example: user bob",
    );
  });

  it("wraps each line of a block on its own, and keeps the spaces inside a line", () => {
    expect(wrapLines("✗ no\n  Storage  a file of yours\n", tty(20))).toBe(
      "✗ no\n  Storage  a file of\n    yours\n",
    );
  });

  it("never breaks a word that is longer than the terminal", () => {
    const url = "https://galaxy.example.org/a/long/prefix";
    expect(wrapLines(`Go to ${url} now`, tty(20))).toBe(`Go to\n  ${url}\n  now`);
    expect(wrapLines(`Go ${url}`, tty(20))).toBe(`Go\n  ${url}`);
    expect(wrapLines(`${url} now`, tty(20))).toBe(`${url}\n  now`);
    expect(wrapLines(`! ${url} is down`, tty(20))).toBe(`! ${url}\n  is down`);
  });

  it.each([
    "gxy auth login --host https://galaxy.example.org --with-token",
    "galaxy-cli auth login --host <url>",
    "gxy auth login --host galaxy.lan",
    "gxy auth login --host galaxy.lan:8080 --with-token",
    "gxy auth login --with-token --host galaxy.lan",
    'printf %s "$KEY" | gxy auth login --host https://galaxy.example.org --with-token',
    "gxy doctor",
    "chmod 600 ~/.config/gxy/hosts.yml",
    "chmod 600 ~/'My Config/gxy/hosts.yml'  # after checking nobody else has changed it",
    String.raw`chmod 700 ~/'it'\''s here/gxy'`,
    "export GALAXY_URL=<url>",
    "unset GXY_NO_KEYRING",
  ])("never breaks a command: %s", (command) => {
    for (let columns = 20; columns <= 120; columns++) {
      for (const before of ["  Fix: ", "       ", "✗ Not logged in to that Galaxy. Run: "]) {
        const wrapped = wrapLines(before + command, tty(columns));
        expect(wrapped, `at ${columns} columns`).toContain(command);
      }
    }
  });

  it("counts the characters that take two columns as two", () => {
    expect(wrapLines("ユーザー ユーザー ab", tty(20))).toBe("ユーザー ユーザー ab");
    expect(wrapLines("ユーザー ユーザー abc", tty(20))).toBe("ユーザー ユーザー\n  abc");
  });

  it("leaves text alone where the width is unknown or tiny, and in a pipe", () => {
    const text = "✗ a line that is a good deal longer than that";
    expect(wrapLines(text, {})).toBe(text);
    expect(wrapLines(text, { columns: 20 })).toBe(text);
    expect(wrapLines(text, { isTTY: true })).toBe(text);
    expect(wrapLines(text, tty(0))).toBe(text);
    expect(wrapLines(text, tty(19))).toBe(text);
  });
});

describe("a command's output on a narrow terminal", () => {
  const tmp = useTempDir("gxy-wrap-");
  it("is wrapped, with the marks still coloured", async () => {
    const status = harness({ tty: true, stored: [fakeLogin({ expiresAt: null })] });
    status.cap.stderr.columns = 50;
    await statusCommand({}, status.deps);
    expect(status.cap.err).toContain(
      "  \x1b[33m!\x1b[39m This token has no expiry: it works until you\n    revoke it in Galaxy's user preferences.\n",
    );
  });

  it("is wrapped for a failure too", () => {
    const failed = harness({ tty: true, env: { NO_COLOR: "1" } });
    failed.cap.stderr.columns = 30;
    fail(failed.deps, new AuthError("denied", "The login was denied on the approval page."));
    expect(failed.cap.err).toBe("✗ The login was denied on the\n  approval page.\n");
  });

  it("is wrapped by login", async () => {
    const h = harness({ tty: true, columns: 40, env: { NO_COLOR: "1" } });
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(0);
    expect(h.cap.err).toContain("✓ Logged in to\n  https://dev.galaxy.example.org as\n  aioue\n");
  });

  it("is wrapped by login's warning about an admin account", async () => {
    const h = harness({ tty: true, columns: 40, env: { NO_COLOR: "1" } });
    h.knobs.whoami = { username: "root", email: "a@example.org", isAdmin: true };
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(0);
    expect(h.cap.err).toContain(
      "! This token carries full admin rights\n  on https://dev.galaxy.example.org.\n  Treat it like a password.\n",
    );
  });

  it("is wrapped by logout", async () => {
    const h = harness({
      tty: true,
      columns: 40,
      env: { NO_COLOR: "1" },
      stored: [fakeLogin({ method: "pasted" })],
    });
    expect(await logoutCommand({}, h.deps)).toBe(0);
    expect(h.cap.err).toContain(
      "! The key itself was not revoked, as it\n  may be in use elsewhere.",
    );
  });

  // Windows has no modes to repair, so the store has nothing to say there.
  it.skipIf(process.platform === "win32")("is wrapped where the store itself speaks", async () => {
    const file = join(tmp.path, "hosts.yml");
    await writeFile(file, "hosts: {}\n");
    await chmod(tmp.path, 0o700);
    await chmod(file, 0o644);
    const cap = new Capture();
    const { store } = createAuthDeps("gxy", undefined, {
      env: { GXY_CONFIG_DIR: tmp.path, GXY_NO_KEYRING: "1", NO_COLOR: "1" },
      stderr: Object.assign(cap.stderr, { isTTY: true, columns: 40 }),
    });
    await store.list();
    expect(cap.err).toMatch(/^! .*\n {2}\S/);
    expect(cap.err.replace(/\s+/g, " ")).toContain(
      "was readable by others (644); changed it to 600.",
    );
  });

  it("is not wrapped in a pipe", async () => {
    const status = harness({ stored: [fakeLogin({ expiresAt: null })] });
    status.cap.stderr.columns = 50;
    await statusCommand({}, status.deps);
    expect(status.cap.err).toContain("works until you revoke it in Galaxy's user preferences.\n");
  });
});
