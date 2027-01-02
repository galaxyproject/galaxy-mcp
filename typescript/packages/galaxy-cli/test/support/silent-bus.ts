import { mkdtemp, rm } from "node:fs/promises";
import { createServer, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

export interface SilentBus {
  /** For `DBUS_SESSION_BUS_ADDRESS`. */
  address: string;
  /** How many connections it has accepted: more than none means a keyring call is blocked on it. */
  accepted: () => number;
}

/**
 * A session bus that accepts a connection, discards what arrives and never answers, which is what
 * blocks the native keyring module for ever (keyring-node#156). Nothing where there are no unix
 * sockets. It is closed and removed when the test ends.
 */
export async function silentBus(
  onTestFinished: (cleanup: () => Promise<void>) => void,
): Promise<SilentBus | undefined> {
  const dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), "gxy-bus-"));
  // Kept so the cleanup can destroy them: a closed server still waits for its open connections.
  const sockets = new Set<Socket>();
  const server = createServer((c) => {
    sockets.add(c);
    c.on("data", () => {});
    c.on("error", () => {});
  });
  onTestFinished(async () => {
    for (const c of sockets) c.destroy();
    server.close();
    await rm(dir, { recursive: true, force: true });
  });
  const sock = join(dir, "bus.sock");
  try {
    await new Promise<void>((res, rej) => {
      server.once("error", rej);
      server.listen(sock, res);
    });
  } catch {
    return undefined;
  }
  return { address: `unix:path=${sock}`, accepted: () => sockets.size };
}
