/**
 * `gxy api` end to end: the program bundled from source (`buildBins`), run as its own process
 * against the fake Galaxy, for what only a real process shows: the exit status a shell receives,
 * bytes through a real pipe, a reader that goes away (EPIPE), a real SIGINT, and a login stored by
 * `auth login` and used by `api` with no flags. HOME and the config dir are a temp dir, the keyring
 * is off and the environment is only what `env` below gives, so nothing of the developer's reaches it.
 */
import { afterAll, beforeAll, describe, expect, test as base, vi } from "vitest";
import { execa, type ResultPromise } from "execa";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { buildBins } from "../support/gxy-bins";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";

/** Output kept as bytes (`encoding: "buffer"` gives a Uint8Array), as text. */
const text = (bytes: Uint8Array): string => Buffer.from(bytes).toString("utf8");

let root: string | undefined;
let dist = "";

beforeAll(async () => {
  root = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-api-e2e-"));
  await buildBins(root);
  dist = join(root, "dist");
}, 240_000);

afterAll(async () => {
  if (root) await rm(root, { recursive: true, force: true });
});

type Run = (
  args: string[],
  opts?: {
    input?: string;
    name?: "gxy" | "galaxy-cli";
    env?: Record<string, string>;
    /** Leave stdin an open pipe that never gets anything, as a terminal nobody types at. */
    openStdin?: boolean;
  },
) => ResultPromise<{ reject: false; encoding: "buffer"; stripFinalNewline: false }>;

const test = base.extend<{
  home: string;
  galaxy: FakeGalaxy;
  env: Record<string, string>;
  run: Run;
}>({
  home: async ({ onTestFinished }, use) => {
    const dir = await mkdtemp(join(root!, "home-"));
    onTestFinished(() => rm(dir, { recursive: true, force: true }));
    await use(dir);
  },
  galaxy: async ({ onTestFinished }, use) => {
    const g = await startFakeGalaxy();
    onTestFinished(() => g.close());
    await use(g);
  },
  env: async ({ home }, use) =>
    use({
      PATH: process.env.PATH ?? "",
      HOME: home,
      GXY_CONFIG_DIR: join(home, "config"),
      GXY_NO_KEYRING: "1",
    }),
  run: async ({ home, env }, use) =>
    use(
      (args, opts = {}) =>
        execa(process.execPath, [join(dist, `${opts.name ?? "gxy"}.js`), ...args], {
          // The working directory is where `.env` is read from: the empty HOME, never the repository.
          cwd: home,
          extendEnv: false,
          env: { ...env, ...opts.env },
          input: opts.input,
          stdin: opts.input === undefined && !opts.openStdin ? "ignore" : undefined,
          // Bytes, with nothing taken off the end, so a body is compared exactly as it came through
          // the pipe.
          encoding: "buffer",
          stripFinalNewline: false,
          reject: false,
          timeout: 60_000,
        }) as unknown as ResultPromise<{
          reject: false;
          encoding: "buffer";
          stripFinalNewline: false;
        }>,
    ),
});

describe("gxy api, end to end", () => {
  test("uses the login `auth login` stored, with no flags", async ({ galaxy, run }) => {
    const token = galaxy.issueToken({ username: "ann" });
    const login = await run(["auth", "login", "--host", galaxy.baseUrl, "--with-token"], {
      input: `${token}\n`,
    });
    expect(login.exitCode, text(login.stderr)).toBe(0);

    const r = await run(["api", "/api/users/current"]);
    expect(r.exitCode, text(r.stderr)).toBe(0);
    expect(text(r.stderr)).toBe("");
    expect(JSON.parse(text(r.stdout))).toMatchObject({ username: "ann" });
    const sent = galaxy.requestsTo("/api/users/current").at(-1);
    expect(sent?.headers["x-api-key"]).toBe(token);
    expect(sent?.headers["user-agent"]).toMatch(/^gxy\//);
  }, 60_000);

  test("passes a large binary body through the pipe byte for byte", async ({ galaxy, run }) => {
    const body = Buffer.alloc(3 * 1024 * 1024);
    for (let i = 0; i < body.length; i++) body[i] = (i * 31) % 256;
    galaxy.setRoute("GET", "/api/datasets/1/display", {
      body,
      headers: { "content-type": "application/octet-stream" },
    });
    const r = await run(["--url", galaxy.baseUrl, "api", "/api/datasets/1/display"], {
      env: { GALAXY_API_KEY: "fake-key-0123456789" },
    });
    expect(r.exitCode, text(r.stderr)).toBe(0);
    expect(Buffer.compare(r.stdout, body)).toBe(0);
  }, 60_000);

  test("sends a body piped to --input -", async ({ galaxy, run }) => {
    galaxy.setRoute("POST", "/api/histories", { body: '{"id":"1"}' });
    const r = await run(
      ["--url", galaxy.baseUrl, "api", "-X", "POST", "/api/histories", "--input", "-"],
      {
        input: '{"name":"from a pipe"}',
        env: { GALAXY_API_KEY: "fake-key-0123456789" },
      },
    );
    expect(r.exitCode, text(r.stderr)).toBe(0);
    expect(galaxy.requestsTo("/api/histories")[0]?.body).toBe('{"name":"from a pipe"}');
  }, 60_000);

  test.each([
    [404, 66],
    [403, 77],
    [500, 69],
  ])(
    "exits, as a shell sees it, for HTTP %i with %i",
    async (status, code) => {
      const galaxy = await startFakeGalaxy();
      try {
        galaxy.setRoute("GET", "/api/x", { status, body: '{"err_msg":"No."}' });
        const r = await execa(
          process.execPath,
          [join(dist, "gxy.js"), "--url", galaxy.baseUrl, "api", "/api/x"],
          {
            extendEnv: false,
            env: {
              PATH: process.env.PATH ?? "",
              GALAXY_API_KEY: "fake-key-0123456789",
              GXY_NO_KEYRING: "1",
              HOME: root!,
            },
            cwd: root!,
            stdin: "ignore",
            reject: false,
          },
        );
        expect(r.exitCode).toBe(code);
        expect(r.stdout).toBe('{"err_msg":"No."}');
        expect(r.stderr).toMatch(new RegExp(`^✗ Galaxy answered HTTP ${status} .*: No\\.$`));
      } finally {
        await galaxy.close();
      }
    },
    60_000,
  );

  test("names the program it was run as in a refusal", async ({ run }) => {
    const r = await run(["api", "/api/histories"], { name: "galaxy-cli" });
    expect(r.exitCode).toBe(64);
    expect(text(r.stderr)).toContain("run galaxy-cli auth login");
  }, 60_000);

  // Needs `bash` and `head`, which a Windows machine does not have on its PATH.
  test.skipIf(process.platform === "win32")(
    "ends quietly with 0 when the reader goes away (`gxy api ... | head -c1`)",
    async ({ galaxy, home, env }) => {
      // More than a pipe holds, so a write is still going when `head` leaves, and fails with EPIPE.
      galaxy.setRoute("GET", "/api/datasets/1/display", {
        body: "acgt\n".repeat(400_000),
        headers: { "content-type": "text/plain" },
      });
      // Through bash so the pipe is a real one, and `PIPESTATUS[0]` is gxy's own exit status; its
      // stderr goes to a file, where a stack trace would show.
      const errFile = join(home, "epipe-stderr");
      const command = `${JSON.stringify(process.execPath)} ${JSON.stringify(join(dist, "gxy.js"))} --url ${galaxy.baseUrl} api /api/datasets/1/display 2>${JSON.stringify(errFile)} | head -c1 >/dev/null; echo \${PIPESTATUS[0]}`;
      const r = await execa("bash", ["-c", command], {
        cwd: home,
        extendEnv: false,
        env: { ...env, GALAXY_API_KEY: "fake-key-0123456789" },
        timeout: 30_000,
      });
      expect(r.stdout.trim()).toBe("0");
      expect(await readFile(errFile, "utf8")).toBe("");
    },
    60_000,
  );

  // The first Ctrl-C must stop a read of stdin that is still waiting, not only the request. Found by
  // an independent review: it used to do nothing until stdin closed. Not on Windows, as below.
  test.skipIf(process.platform === "win32")(
    "stops on a real SIGINT while it waits for a body on stdin, sending nothing",
    async ({ galaxy, run }) => {
      const child = run(
        ["--url", galaxy.baseUrl, "api", "-X", "POST", "/api/histories", "--input", "-"],
        {
          openStdin: true,
          env: { GALAXY_API_KEY: "fake-key-0123456789" },
        },
      );
      try {
        // Nothing on the server side shows the read has started, so give the process time to get there.
        await new Promise((r) => setTimeout(r, 1500));
        child.kill("SIGINT");
        const r = await child;
        expect(r.signal).toBeUndefined(); // handled, not killed by the signal
        expect(r.exitCode).toBe(130);
        expect(text(r.stderr)).toBe("Cancelled.\n");
        expect(galaxy.requests).toEqual([]);
      } finally {
        child.kill();
        await child;
      }
    },
    60_000,
  );

  // Not on Windows: there `child.kill("SIGINT")` ends the process outright, so no handler can run.
  test.skipIf(process.platform === "win32")(
    'stops on a real SIGINT: exit 130 and "Cancelled."',
    async ({ galaxy, run }) => {
      galaxy.setRoute("GET", "/api/slow", { hang: true });
      const child = run(["--url", galaxy.baseUrl, "api", "/api/slow"], {
        env: { GALAXY_API_KEY: "fake-key-0123456789" },
      });
      try {
        await vi.waitFor(
          () => {
            expect(galaxy.requestsTo("/api/slow")).toHaveLength(1);
          },
          { timeout: 15_000, interval: 20 },
        );
        child.kill("SIGINT");
        const r = await child;
        expect(r.signal).toBeUndefined(); // handled, not killed by the signal
        expect(r.exitCode).toBe(130);
        expect(text(r.stderr)).toBe("Cancelled.\n");
      } finally {
        child.kill();
        await child;
      }
    },
    60_000,
  );
});
