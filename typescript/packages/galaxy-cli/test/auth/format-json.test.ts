/**
 * The global `--format json` on the auth commands: which print one JSON object on stdout, that the
 * human lines on stderr and the exit codes do not change, and that no secret reaches the JSON.
 */
import { describe, expect, it, vi } from "vitest";
import { buildProgram } from "../../src/program";
import { envCommand } from "../../src/auth/commands/env";
import { headersCommand } from "../../src/auth/commands/headers";
import { loginCommand } from "../../src/auth/commands/login";
import { logoutCommand } from "../../src/auth/commands/logout";
import { statusCommand } from "../../src/auth/commands/status";
import { tokenCommand } from "../../src/auth/commands/token";
import { AuthError } from "../../src/auth/types";
import {
  FAKE_TOKEN,
  HOST,
  asHelperFor,
  expectNoSecrets,
  fakeLogin,
  harness,
  type Harness,
} from "./harness";

/** Run `fn` on a fresh harness with the format `fmt` (none, when undefined). */
async function under<T>(
  fmt: string | undefined,
  make: () => Harness,
  fn: (h: Harness) => Promise<T>,
) {
  const h = make();
  h.deps.format = fmt;
  const code = await fn(h);
  return { h, code };
}
const parsed = (s: string): unknown => JSON.parse(s);

describe("status", () => {
  const mk = () => harness({ stored: [fakeLogin()] });
  const run = (h: Harness, json = false) => statusCommand({ json }, h.deps);

  it("--format json is --json: the same JSON and the same exit code, and none of the human lines", async () => {
    const flag = await under(undefined, mk, (h) => run(h, true));
    const fmt = await under("json", mk, (h) => run(h));
    const both = await under("json", mk, (h) => run(h, true));
    expect(fmt.code).toBe(flag.code);
    expect(fmt.h.cap.out).toBe(flag.h.cap.out);
    expect(both.h.cap.out).toBe(flag.h.cap.out);
    expect(parsed(fmt.h.cap.out)).toMatchObject([
      { base_url: HOST, username: "aioue", status: "ok" },
    ]);
    expect(fmt.h.cap.err).toBe("");
    expectNoSecrets(fmt.h.cap.out, [FAKE_TOKEN]);
  });

  it.each(["table", "text", undefined])(
    "--format %s keeps the human output on stderr and nothing on stdout",
    async (f) => {
      const plain = await under(undefined, mk, (h) => run(h));
      const r = await under(f, mk, (h) => run(h));
      expect(r.h.cap.out).toBe("");
      expect(r.h.cap.err).toBe(plain.h.cap.err);
      expect(r.code).toBe(0);
    },
  );

  it("with nothing stored, --format json prints an empty list and exits 0, as --json does", async () => {
    const flag = await under(
      undefined,
      () => harness(),
      (h) => run(h, true),
    );
    const fmt = await under(
      "json",
      () => harness(),
      (h) => run(h),
    );
    expect(fmt.code).toBe(flag.code);
    expect(parsed(fmt.h.cap.out)).toEqual([]);
  });
});

describe("token", () => {
  const mk = () => harness({ stored: [fakeLogin()] });

  it("--format json is --json: the token and its expiry", async () => {
    const flag = await under(undefined, mk, (h) =>
      tokenCommand({ json: true }, h.deps).then((c) => c),
    );
    const fmt = await under("json", mk, (h) => tokenCommand({}, h.deps));
    expect(fmt.code).toBe(0);
    expect(fmt.h.cap.out).toBe(flag.h.cap.out);
    expect(parsed(fmt.h.cap.out)).toMatchObject({
      base_url: HOST,
      token: FAKE_TOKEN,
      token_type: "x-api-key",
    });
    expect(fmt.h.cap.err).toBe("");
  });

  it.each(["table", "text"])("--format %s prints the bare token", async (f) => {
    const r = await under(f, mk, (h) => tokenCommand({}, h.deps));
    expect(r.h.cap.out).toBe(`${FAKE_TOKEN}\n`);
  });

  it("when not logged in, keeps the ✗ line on stderr, nothing on stdout, and 77", async () => {
    const plain = await under(
      undefined,
      () => harness(),
      (h) => tokenCommand({}, h.deps),
    );
    const fmt = await under(
      "json",
      () => harness(),
      (h) => tokenCommand({}, h.deps),
    );
    expect(fmt.code).toBe(77);
    expect(fmt.code).toBe(plain.code);
    expect(fmt.h.cap.out).toBe("");
    expect(fmt.h.cap.err).toBe(plain.h.cap.err);
    expect(fmt.h.cap.err).toMatch(/^✗ Not logged in/);
  });
});

describe("env and headers", () => {
  const mk = () => harness({ stored: [fakeLogin()] });

  it("env --format json prints the two variables as an object", async () => {
    const r = await under("json", mk, (h) => envCommand({ shell: "sh" }, h.deps));
    expect(r.code).toBe(0);
    expect(parsed(r.h.cap.out)).toEqual({ GALAXY_URL: HOST, GALAXY_API_KEY: FAKE_TOKEN });
  });

  it.each(["table", "text", undefined])("env --format %s is shell syntax", async (f) => {
    const r = await under(f, mk, (h) => envCommand({ shell: "sh" }, h.deps));
    expect(r.h.cap.out).toBe(
      `export GALAXY_URL='${HOST}'\nexport GALAXY_API_KEY='${FAKE_TOKEN}'\n`,
    );
  });

  it("env still refuses an unknown shell (64) under --format json, before it reads the login", async () => {
    const r = await under("json", mk, (h) => envCommand({ shell: "csh" }, h.deps));
    expect(r.code).toBe(64);
    expect(r.h.cap.out).toBe("");
  });

  it("headers is JSON whatever the format", async () => {
    const a = await under(
      undefined,
      () => asHelperFor(mk()),
      (h) => headersCommand({}, h.deps),
    );
    const b = await under(
      "json",
      () => asHelperFor(mk()),
      (h) => headersCommand({}, h.deps),
    );
    expect(b.h.cap.out).toBe(a.h.cap.out);
    expect(parsed(b.h.cap.out)).toEqual({ "x-api-key": FAKE_TOKEN });
  });
});

describe("logout", () => {
  const device = () => harness({ stored: [fakeLogin()] });

  it("prints one result object, with the human lines and the exit code unchanged", async () => {
    const plain = await under(undefined, device, (h) => logoutCommand({}, h.deps));
    const r = await under("json", device, (h) => logoutCommand({}, h.deps));
    expect(r.code).toBe(plain.code);
    expect(r.h.cap.err).toBe(plain.h.cap.err);
    expect(plain.h.cap.out).toBe("");
    expect(parsed(r.h.cap.out)).toEqual({
      base_url: HOST,
      revoked: true,
      removed: ["keyring", "file"],
      warnings: [],
    });
    expectNoSecrets(r.h.cap.out, [FAKE_TOKEN]);
  });

  it("says a file login was removed from the file only", async () => {
    const mk = () => {
      const h = harness();
      h.store.seed(fakeLogin(), "file");
      return h;
    };
    const r = await under("json", mk, (h) => logoutCommand({}, h.deps));
    expect(parsed(r.h.cap.out)).toMatchObject({ revoked: true, removed: ["file"] });
  });

  it("has revoked null for a pasted key, and keeps its warning", async () => {
    const mk = () =>
      harness({ stored: [fakeLogin({ method: "pasted", scopes: [], expiresAt: null })] });
    const r = await under("json", mk, (h) => logoutCommand({}, h.deps));
    const out = parsed(r.h.cap.out) as { revoked: unknown; warnings: string[] };
    expect(out.revoked).toBeNull();
    expect(out.warnings).toHaveLength(1);
    expect(out.warnings[0]).toMatch(/^The key itself was not revoked/);
  });

  it("has revoked false and the warning when revoking failed", async () => {
    const mk = () => {
      const h = harness({ stored: [fakeLogin()] });
      h.server.revokeError = new Error("boom");
      return h;
    };
    const r = await under("json", mk, (h) => logoutCommand({}, h.deps));
    const out = parsed(r.h.cap.out) as { revoked: unknown; warnings: string[] };
    expect(out.revoked).toBe(false);
    expect(out.warnings[0]).toMatch(/^Could not revoke the token on the server/);
    expect(r.code).toBe(0);
  });

  it("has revoked null for a device login that had already expired, with no warning", async () => {
    const mk = () => harness({ stored: [fakeLogin({ expiresAt: "2026-11-05T18:42:00.000Z" })] });
    const r = await under("json", mk, (h) => logoutCommand({}, h.deps));
    expect(r.code).toBe(0);
    expect(parsed(r.h.cap.out)).toEqual({
      base_url: HOST,
      revoked: null,
      removed: ["keyring", "file"],
      warnings: [],
    });
  });

  it("reports nothing removed when there was nothing, exit 0", async () => {
    const r = await under(
      "json",
      () => harness(),
      (h) => {
        h.store.list = async () => [];
        return logoutCommand({ host: HOST }, h.deps);
      },
    );
    expect(r.code).toBe(0);
    expect(parsed(r.h.cap.out)).toEqual({
      base_url: HOST,
      revoked: null,
      removed: [],
      warnings: [],
    });
  });

  it("when the store cannot delete, still exits 1, with nothing in removed", async () => {
    const mk = () => {
      const h = harness({ stored: [fakeLogin()] });
      h.store.delete = async () => {
        throw new AuthError("leftover", "the keyring would not confirm");
      };
      return h;
    };
    const plain = await under(undefined, mk, (h) => logoutCommand({}, h.deps));
    const r = await under("json", mk, (h) => logoutCommand({}, h.deps));
    expect(r.code).toBe(1);
    expect(r.h.cap.err).toBe(plain.h.cap.err);
    expect(parsed(r.h.cap.out)).toMatchObject({ removed: [] });
  });

  it("prints no JSON when it fails before it starts (not a usage of the store)", async () => {
    const r = await under("json", device, (h) => {
      h.deps.resolveHost = async () => {
        throw new AuthError("usage", "No Galaxy named.");
      };
      return logoutCommand({}, h.deps);
    });
    expect(r.code).toBe(64);
    expect(r.h.cap.out).toBe("");
    expect(r.h.cap.err).toBe("✗ No Galaxy named.\n");
  });
});

describe("login", () => {
  const HOST_ARG = HOST;

  it("device flow: one JSON object after the success, the prompts and waits still on stderr, no token", async () => {
    const plain = await under(
      undefined,
      () => harness(),
      (h) => loginCommand({ host: HOST_ARG }, h.deps),
    );
    const r = await under(
      "json",
      () => harness(),
      (h) => loginCommand({ host: HOST_ARG }, h.deps),
    );
    expect(r.code).toBe(0);
    expect(r.h.cap.err).toBe(plain.h.cap.err);
    expect(r.h.cap.err).toContain("One-time code: WDJB-MJHT");
    expect(r.h.cap.err).toContain("Waiting for approval");
    expect(plain.h.cap.out).toBe("");
    expect(parsed(r.h.cap.out)).toEqual({
      base_url: HOST,
      username: "aioue",
      is_admin: null,
      storage: "keyring",
      method: "device",
      scopes: ["histories:read"],
      expires_at: "2026-11-06T18:42:00.000Z",
    });
    expectNoSecrets(r.h.cap.out, [FAKE_TOKEN]);
  });

  it("--with-token: the same object with method pasted and no expiry", async () => {
    const r = await under(
      "json",
      () => harness({ stdinText: `${FAKE_TOKEN}\n` }),
      (h) => loginCommand({ host: HOST_ARG, withToken: true }, h.deps),
    );
    expect(parsed(r.h.cap.out)).toMatchObject({ method: "pasted", scopes: [], expires_at: null });
    expectNoSecrets(r.h.cap.out, [FAKE_TOKEN]);
  });

  it("reports where a token went when it fell back to the file", async () => {
    const mk = () => {
      const h = harness();
      h.store.nextStorage = "file";
      h.store.nextWarning = "No keyring.";
      return h;
    };
    const r = await under("json", mk, (h) => loginCommand({ host: HOST_ARG }, h.deps));
    expect(parsed(r.h.cap.out)).toMatchObject({ storage: "file" });
  });

  it.each(["table", "text"])("--format %s prints nothing on stdout", async (f) => {
    const r = await under(
      f,
      () => harness(),
      (h) => loginCommand({ host: HOST_ARG }, h.deps),
    );
    expect(r.h.cap.out).toBe("");
  });

  it("a failure keeps the ✗ line and the exit code, with nothing on stdout", async () => {
    const mk = () => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      h.knobs.whoami = new AuthError("not_logged_in", "no");
      return h;
    };
    const plain = await under(undefined, mk, (h) =>
      loginCommand({ host: HOST_ARG, withToken: true }, h.deps),
    );
    const r = await under("json", mk, (h) =>
      loginCommand({ host: HOST_ARG, withToken: true }, h.deps),
    );
    expect(r.code).toBe(77);
    expect(r.code).toBe(plain.code);
    expect(r.h.cap.out).toBe("");
    expect(r.h.cap.err).toBe(plain.h.cap.err);
    expect(r.h.cap.err).toMatch(/✗ .* did not accept the API key/);
  });

  it("a cancel is still Cancelled and 130, with nothing on stdout", async () => {
    const h = harness();
    h.deps.format = "json";
    const ac = new AbortController();
    ac.abort();
    expect(await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps)).toBe(130);
    expect(h.cap.out).toBe("");
  });
});

// Through the program, where the global option is read and a bad value is refused.
describe("the global --format through the program", () => {
  async function run(argv: string[], h = harness({ stored: [fakeLogin()] })) {
    process.exitCode = 0;
    const err = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      await buildProgram({ makeAuthDeps: () => h.deps, invokedAs: "gxy" }).parseAsync([
        "node",
        "gxy",
        ...argv,
      ]);
    } finally {
      err.mockRestore();
    }
    const code = process.exitCode;
    process.exitCode = 0;
    return { h, code };
  }

  it("reaches a command: token --format json prints the object", async () => {
    const r = await run(["--format", "json", "auth", "token"]);
    expect(r.code).toBe(0);
    expect(parsed(r.h.cap.out)).toMatchObject({ token: FAKE_TOKEN });
  });

  it("is read wherever it is given", async () => {
    const r = await run(["auth", "status", "--format", "json"]);
    expect(Array.isArray(parsed(r.h.cap.out))).toBe(true);
  });

  it.each(["login", "status", "token", "env", "headers", "logout"])(
    "an unknown value is refused for %s, exit 64, nothing run",
    async (cmd) => {
      const r = await run(["--format", "yaml", "auth", cmd]);
      expect(r.code).toBe(64);
      expect(r.h.cap.out).toBe("");
      expect(r.h.whoamiCalls).toEqual([]);
      expect(r.h.store.putCalls).toEqual([]);
    },
  );

  it("an unknown value names the choices", async () => {
    const writes: string[] = [];
    process.exitCode = 0;
    const spy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((s) => (writes.push(String(s)), true));
    const h = harness({ stored: [fakeLogin()] });
    await buildProgram({ makeAuthDeps: () => h.deps, invokedAs: "gxy" }).parseAsync([
      "node",
      "gxy",
      "--format",
      "yaml",
      "auth",
      "token",
    ]);
    spy.mockRestore();
    process.exitCode = 0;
    expect(writes.join("")).toContain('Unknown --format "yaml". Use one of: table, json, text.');
  });
});
