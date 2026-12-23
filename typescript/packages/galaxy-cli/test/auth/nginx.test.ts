/**
 * The version probe against a real nginx, the proxy most Galaxies sit behind. The fake Galaxy says
 * what we think a proxy sends; this is what one does send, for a maintenance page and for a Galaxy
 * that is not running. Skipped where nginx is not installed, and named so; CI installs it.
 */
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { spawn, spawnSync, type ChildProcess } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer, type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createWhoami } from "../../src/auth/whoami";
import { answeredStatus } from "../../src/auth/network";
import type { BaseUrl } from "../../src/auth/types";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";
import { authErrorOf } from "./harness";

// With `-e`, which the tests need and nginx before 1.19.5 does not have.
const ok = spawnSync("nginx", ["-e", "stderr", "-v"], { stdio: "ignore" }).status === 0;

/** A port nothing listens on. */
async function freePort(): Promise<number> {
  const s = createServer().listen(0, "127.0.0.1");
  await once(s, "listening");
  const { port } = s.address() as AddressInfo;
  s.close();
  await once(s, "close");
  return port;
}

describe.skipIf(!ok)(`behind nginx${ok ? "" : " (skipped: nginx is not installed)"}`, () => {
  let dir: string | undefined;
  let nginx: ChildProcess | undefined;
  let galaxy: FakeGalaxy;
  let proxy: string;

  beforeAll(async () => {
    galaxy = await startFakeGalaxy();
    dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-nginx-"));
    const port = await freePort();
    proxy = `http://127.0.0.1:${port}`;
    const temp = ["client_body", "proxy", "fastcgi", "uwsgi", "scgi"]
      .map((name) => `${name}_temp_path ${name};`)
      .join(" ");
    await writeFile(
      join(dir, "nginx.conf"),
      `daemon off; master_process off; pid pid; error_log stderr;
events {}
http {
  access_log off; ${temp}
  server {
    listen 127.0.0.1:${port};
    location /up/ { proxy_pass ${galaxy.baseUrl}/; }
    location /stopped/ { proxy_pass http://127.0.0.1:${await freePort()}/; }
    location /maintenance/ {
      default_type application/json;
      return 503 '{"err_msg":"Switched off until 07:00."}';
    }
  }
}
`,
    );
    nginx = spawn("nginx", ["-e", "stderr", "-p", dir, "-c", "nginx.conf"], {
      stdio: "ignore",
    });
    await vi.waitFor(() => fetch(proxy), { timeout: 5000 });
  });

  afterAll(async () => {
    if (nginx && nginx.exitCode === null && nginx.signalCode === null) {
      nginx.kill();
      await once(nginx, "exit");
    }
    await galaxy.close();
    if (dir) await rm(dir, { recursive: true, force: true });
  });

  const whoami = (path: string, token: string) =>
    createWhoami()(`${proxy}/${path}` as BaseUrl, token);
  const down = (path: string, status: number) =>
    `${proxy}/${path} answered HTTP ${status}. It may be down or restarting; try again later. No token was sent.`;

  // The control: the failures below are the proxy's answers, not a proxy that never worked.
  it("logs in to a Galaxy that is up", async () => {
    expect((await whoami("up", galaxy.issueToken())).username).toBe("fake-user");
  });

  it("shows the message of a maintenance page", async () => {
    const e = await authErrorOf(whoami("maintenance", "fake-token-xyz"));
    expect(e.message).toBe(
      `${down("maintenance", 503)} The server said: Switched off until 07:00.`,
    );
    expect([e.kind, answeredStatus(e)]).toEqual(["network", 503]);
  });

  it("quotes nothing from nginx's own page when Galaxy is stopped", async () => {
    const e = await authErrorOf(whoami("stopped", "fake-token-xyz"));
    expect(e.message).toBe(down("stopped", 502));
    expect([e.kind, answeredStatus(e)]).toEqual(["network", 502]);
  });
});
