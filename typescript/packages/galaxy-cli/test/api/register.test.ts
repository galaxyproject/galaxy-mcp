import { afterEach, describe, expect, it, vi } from "vitest";
import { Command } from "commander";
import { buildProgram } from "../../src/program";
import { registerApi } from "../../src/api/register";
import { complete, DIRECTIVE_NO_FILE } from "../../src/completion/complete";
import { normalizeBaseUrl } from "../../src/auth/base-url";
import { createCredentialStore } from "../../src/auth/store";
import { useFakeGalaxies } from "../support/fake-galaxy";
import { apiHarness } from "./harness";

const start = useFakeGalaxies();

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  process.exitCode = 0;
});

/** The real program on argv, in process, with what it writes to stdout and stderr kept apart. */
async function run(argv: string[], invokedAs = "gxy") {
  const out: string[] = [];
  const err: string[] = [];
  vi.spyOn(process.stdout, "write").mockImplementation((s: string | Uint8Array) => {
    out.push(Buffer.from(s).toString());
    return true;
  });
  vi.spyOn(process.stderr, "write").mockImplementation((s: string | Uint8Array) => {
    err.push(Buffer.from(s).toString());
    return true;
  });
  vi.spyOn(console, "error").mockImplementation((s: unknown) => err.push(`${String(s)}\n`));
  process.exitCode = 0;
  try {
    await buildProgram({ invokedAs }).parseAsync(["node", invokedAs, ...argv]);
    return { stdout: out.join(""), stderr: err.join(""), exitCode: process.exitCode };
  } finally {
    vi.restoreAllMocks();
    process.exitCode = 0;
  }
}

function apiCommandOf(invokedAs = "gxy"): Command {
  const api = buildProgram({ invokedAs }).commands.find((c) => c.name() === "api");
  expect(api).toBeDefined();
  return api!;
}

function helpOf(cmd: Command): string {
  let text = "";
  cmd.configureOutput({ writeOut: (s) => void (text += s) });
  cmd.outputHelp();
  return text.replace(/\s+/g, " ");
}

describe("the api command", () => {
  it("is a top-level command taking a path, -f and -F, with -X hidden", () => {
    const api = apiCommandOf();
    expect(api.registeredArguments.map((a) => a.name())).toEqual(["path"]);
    expect(api.options.map((o) => [o.short, o.long, o.hidden])).toEqual([
      ["-X", "--method", true],
      ["-f", "--raw-field", false],
      ["-F", "--field", false],
    ]);
    expect(helpOf(api)).not.toContain("--method");
  });

  it("refuses -X POST from the command line, sending nothing", async () => {
    const galaxy = await start();
    vi.stubEnv("GALAXY_API_KEY", "fake-key-0123456789");
    const r = await run(["--url", galaxy.baseUrl, "api", "-X", "POST", "/api/histories"]);
    expect(r.exitCode).toBe(64);
    expect(r.stderr).toContain("api only reads for now, so -X POST is refused");
    expect(galaxy.requests).toEqual([]);
  });

  it("says in its help where the key goes, that it only reads, and its exit codes", () => {
    const help = helpOf(apiCommandOf());
    expect(help).toContain("the key goes only to that Galaxy's /api/");
    expect(help).toContain("redirects are not followed");
    expect(help).toContain("It only reads: every request is a GET.");
    expect(help).toContain("Galaxy's api_key routes are refused");
    expect(help).toContain(
      "77 for 401 or 403, 66 for 404, 69 for a 5xx, 408, 429 or no answer, 64 for any",
    );
    expect(help).toContain("Use -f for ids");
  });

  it("names itself in its help as it was invoked", () => {
    const help = helpOf(apiCommandOf("galaxy-cli"));
    expect(help).toContain("galaxy-cli api /api/histories -f limit=5");
    expect(help).toContain("`galaxy-cli auth login`");
    expect(help).not.toMatch(/\bgxy\b/);
  });

  it("builds its deps only when it runs, and not for --help", async () => {
    const h = apiHarness({ conn: 77 });
    const makeDeps = vi.fn(() => h.deps);
    const program = new Command().name("galaxy-cli").option("--format <fmt>", "", "table");
    registerApi(program, makeDeps);
    program.exitOverride().configureOutput({ writeOut: () => {}, writeErr: () => {} });
    for (const c of program.commands)
      c.exitOverride().configureOutput({ writeOut: () => {}, writeErr: () => {} });
    await expect(program.parseAsync(["node", "x", "api", "--help"])).rejects.toThrow();
    expect(makeDeps).not.toHaveBeenCalled();
    await program.parseAsync(["node", "x", "api", "/api/x"]);
    expect(makeDeps).toHaveBeenCalledWith("galaxy-cli");
    expect(process.exitCode).toBe(77);
  });

  it("hands -f and -F over in the order they were typed", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: "[]" });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    const program = new Command().name("gxy");
    registerApi(program, () => h.deps);
    await program.parseAsync([
      "node",
      "gxy",
      "api",
      "/api/histories",
      "-f",
      "q=name",
      "-F",
      "qv=1",
      "--raw-field",
      "q=deleted",
      "--field=qv=false",
    ]);
    expect(galaxy.requests[0]?.url).toBe("/api/histories?q=name&qv=1&q=deleted&qv=false");
  });
});

describe("gxy api, through the real wiring", () => {
  it("uses the stored login with no flags at all", async () => {
    const galaxy = await start();
    const token = galaxy.issueToken({ username: "ann" });
    galaxy.setRoute("GET", "/api/histories", (req) =>
      req.headers["x-api-key"] === token
        ? { body: '[{"id":"1"}]' }
        : { status: 401, body: '{"err_msg":"no"}' },
    );
    const store = createCredentialStore(process.env, undefined, () => {}, { notify: () => {} });
    const baseUrl = normalizeBaseUrl(galaxy.baseUrl);
    await store.put({
      baseUrl,
      username: "ann",
      token,
      method: "pasted",
      scopes: [],
      expiresAt: null,
      obtainedAt: new Date().toISOString(),
    });
    try {
      const r = await run(["api", "/api/histories"]);
      expect(r).toEqual({ stdout: '[{"id":"1"}]', stderr: "", exitCode: 0 });
      expect(galaxy.requests.map((q) => `${q.method} ${q.url}`)).toEqual(["GET /api/histories"]);
      expect(galaxy.requests[0]?.headers["user-agent"]).toMatch(
        /^gxy\/\d+\.\d+\.\d+ \(galaxy-cli\)$/,
      );
    } finally {
      await store.delete(baseUrl);
    }
  });

  it("refuses an expired stored login with exit 77, sending nothing", async () => {
    const galaxy = await start();
    const store = createCredentialStore(process.env, undefined, () => {}, { notify: () => {} });
    const baseUrl = normalizeBaseUrl(galaxy.baseUrl);
    await store.put({
      baseUrl,
      username: "ann",
      token: "fake-expired-token-0123456789",
      method: "device",
      scopes: [],
      expiresAt: "2026-01-01T00:00:00.000Z",
      obtainedAt: "2025-12-31T00:00:00.000Z",
    });
    try {
      const r = await run(["api", "/api/histories"]);
      expect(r.exitCode).toBe(77);
      expect(r.stdout).toBe("");
      expect(r.stderr).toMatch(/^Your login to .* expired .*; run gxy auth login --host /);
      expect(galaxy.requests).toEqual([]);
    } finally {
      await store.delete(baseUrl);
    }
  });

  it("chooses the Galaxy and key as an operation does: --url and GALAXY_API_KEY", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/version", { body: '{"version_major":"26.1"}' });
    vi.stubEnv("GALAXY_API_KEY", "fake-env-key-0123456789");
    const r = await run(["--url", galaxy.baseUrl, "api", "version"]);
    expect(r.exitCode).toBe(0);
    expect(r.stdout).toBe('{"version_major":"26.1"}');
    expect(galaxy.requests[0]?.headers["x-api-key"]).toBe("fake-env-key-0123456789");
  });

  it("stops with an operation's message and exit code when there are no credentials", async () => {
    const r = await run(["api", "/api/histories"]);
    expect(r.exitCode).toBe(64);
    expect(r.stdout).toBe("");
    expect(r.stderr).toMatch(/^No Galaxy credentials\. .* or run gxy auth login\.\n$/);
  });

  it("warns that --api-key is deprecated, without repeating the key", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/x", { body: "{}" });
    const r = await run([
      "--url",
      galaxy.baseUrl,
      "--api-key",
      "fake-flag-key-0123456789",
      "api",
      "/api/x",
    ]);
    expect(r.exitCode).toBe(0);
    expect(r.stderr).toContain("--api-key is deprecated");
    expect(r.stderr).not.toContain("fake-flag-key-0123456789");
    const quiet = await run([
      "--quiet",
      "--url",
      galaxy.baseUrl,
      "--api-key",
      "fake-flag-key-0123456789",
      "api",
      "/api/x",
    ]);
    expect(quiet.stderr).toBe("");
  });

  it("traces the request with GXY_DEBUG, the key masked and the query left out", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: "[]" });
    vi.stubEnv("GALAXY_API_KEY", "fake-env-key-0123456789");
    vi.stubEnv("GXY_DEBUG", "1");
    const r = await run(["--url", galaxy.baseUrl, "api", "/api/histories", "-f", "q=name"]);
    expect(r.exitCode).toBe(0);
    expect(r.stdout).toBe("[]");
    expect(r.stderr).toMatch(/\[debug \+\d+ms\] start: gxy \d/);
    expect(r.stderr).toContain(`http: GET ${galaxy.baseUrl}/api/histories?[query stripped] -> 200`);
    expect(r.stderr).not.toContain("fake-env-key-0123456789");
  });

  it("accepts --format json, which is what it prints anyway", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/x", { body: '{"a":1}' });
    vi.stubEnv("GALAXY_API_KEY", "fake-env-key-0123456789");
    const r = await run(["--url", galaxy.baseUrl, "--format", "json", "api", "/api/x"]);
    expect(r).toEqual({ stdout: '{"a":1}', stderr: "", exitCode: 0 });
  });

  it.each(["table", "text"])(
    "refuses --format %s with exit 64 and sends nothing",
    async (format) => {
      const galaxy = await start();
      vi.stubEnv("GALAXY_API_KEY", "fake-env-key-0123456789");
      const r = await run(["--url", galaxy.baseUrl, "--format", format, "api", "/api/x"]);
      expect(r.exitCode).toBe(64);
      expect(r.stderr).toBe(
        `--format ${format} does not apply to \`gxy api\`: it prints the body Galaxy sent (JSON as it is).\n`,
      );
      expect(galaxy.requests).toEqual([]);
    },
  );
});

describe("completion of gxy api", () => {
  const values = (...words: string[]) =>
    complete(buildProgram({ invokedAs: "gxy" }), words).candidates.map((c) => c.value);

  it("offers the command and its flags", () => {
    expect(values("ap")).toEqual(["api"]);
    const flags = values("api", "--");
    expect(flags).toEqual(expect.arrayContaining(["--raw-field", "--field"]));
    expect(flags).not.toContain("--method");
  });

  it("offers nothing for a field", () => {
    expect(complete(buildProgram({ invokedAs: "gxy" }), ["api", "-f", ""]).directive).toBe(
      DIRECTIVE_NO_FILE,
    );
  });
});
