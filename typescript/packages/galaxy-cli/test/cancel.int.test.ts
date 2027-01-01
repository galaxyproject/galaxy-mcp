/**
 * Ctrl-C during an operation, as a shell sees it: the program bundled from source (`buildBins`), run
 * as its own process against the fake Galaxy and sent a real SIGINT. HOME and the config dir are a
 * temp dir and the environment is only what is given here, so nothing of the developer's reaches it.
 */
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { execa } from "execa";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { buildBins } from "./support/gxy-bins";
import { startFakeGalaxy } from "./support/fake-galaxy";

const WROTE =
  "Cancelled. Galaxy still acts on any request it already has, so check what changed before you run this again.\n";

let root: string | undefined;

beforeAll(async () => {
  root = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-cancel-"));
  await buildBins(root);
}, 240_000);

afterAll(async () => {
  if (root) await rm(root, { recursive: true, force: true });
});

// Not on Windows: there `child.kill("SIGINT")` ends the process outright, so no handler can run.
describe.skipIf(process.platform === "win32")("Ctrl-C during an operation", () => {
  it.each([
    ["a read", ["get_user"], "GET", "/api/users/current", "Cancelled.\n"],
    ["a write", ["create_history", "x"], "POST", "/api/histories", WROTE],
    [
      "a download",
      ["download_dataset", "1e1d0c0b0a090807"],
      "GET",
      "/api/datasets/1e1d0c0b0a090807",
      "Cancelled. If the file was already being written, it is incomplete.\n",
    ],
  ] as const)(
    "ends %s that Galaxy has not answered, as the signal itself would",
    async (_what, args, method, path, said) => {
      const galaxy = await startFakeGalaxy();
      galaxy.setRoute(method, path, { hang: true });
      const child = execa(process.execPath, [join(root!, "dist", "gxy.js"), ...args], {
        cwd: root!,
        reject: false,
        stripFinalNewline: false,
        extendEnv: false,
        env: {
          HOME: root!,
          GXY_CONFIG_DIR: join(root!, "config"),
          GALAXY_URL: galaxy.baseUrl,
          GALAXY_API_KEY: "fake-key-0123456789",
        },
        timeout: 30_000,
      });
      try {
        await vi.waitFor(
          () => {
            expect(galaxy.requestsTo(path)).toHaveLength(1);
          },
          { timeout: 15_000, interval: 20 },
        );
        child.kill("SIGINT");
        const r = await child;
        // Ended by the signal, which a shell needs to see to stop a loop, and reports as 130.
        expect({ signal: r.signal, stdout: r.stdout, stderr: r.stderr }).toEqual({
          signal: "SIGINT",
          stdout: "",
          stderr: said,
        });
      } finally {
        child.kill("SIGKILL");
        await child;
        await galaxy.close();
      }
    },
    60_000,
  );
});
