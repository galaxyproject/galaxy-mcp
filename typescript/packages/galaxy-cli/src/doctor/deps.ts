import { lstat } from "node:fs/promises";
import { arch, homedir, platform } from "node:os";
import { FileStore } from "../auth/file-store";
import { KeyringStore, nativeBackend, noKeyringBackend } from "../auth/keyring-store";
import { configDir } from "../auth/paths";
import { CombinedStore } from "../auth/store";
import { createWhoami } from "../auth/whoami";
import { loadSources } from "../config";
import type { DoctorDeps } from "./types";
import { lockGuarded, probeKeyringLocked } from "./keyring-lock";
import { isKeyringOff } from "./util";

const REQUEST_MS = 10_000;

/**
 * The real wiring of `doctor`, built once per run. The store is read-only: its `hosts.yml` is never
 * repaired on read (`repair: false`). Its keyring is read with `interactive: false`, which only gives
 * up after 5 s where `auth` would wait a minute for a password. That alone would not stop a locked
 * Secret Service from showing its own unlock dialog, so on Linux the lock is checked first
 * (`keyring-lock.ts`) and a locked keyring is not read. Where that cannot be checked, the read goes
 * ahead, and doctor never answers a dialog: it moves on when the 5 s are up.
 */
export function createDoctorDeps(
  commandName: string,
  globals: () => { url?: string; apiKey?: string; profile?: string; quiet?: boolean } = () => ({}),
): DoctorDeps {
  const env = process.env;
  const home = homedir();
  const dir = configDir(env, home);
  const storeWarnings: string[] = [];
  const file = new FileStore(dir, undefined, (m) => storeWarnings.push(m), process.getuid?.(), home, undefined, false);
  const keyring = new KeyringStore(isKeyringOff(env) ? noKeyringBackend : lockGuarded(nativeBackend(), () => probeKeyringLocked()), undefined, {
    interactive: false,
    notify: () => {},
  });
  return {
    commandName,
    env,
    io: { stdout: process.stdout, stderr: process.stderr },
    now: () => new Date(),
    monotonicMs: () => performance.now(),
    fetch: globalThis.fetch,
    store: new CombinedStore(file, keyring),
    storeWarnings,
    whoami: createWhoami(globalThis.fetch, REQUEST_MS),
    loadSources,
    globals,
    node: { version: process.version, platform: platform(), arch: arch() },
    home,
    configDir: dir,
    inspect: async (path) => {
      try {
        const st = await lstat(path);
        return { isFile: st.isFile(), isDirectory: st.isDirectory(), isSymlink: st.isSymbolicLink(), mode: st.mode, uid: st.uid };
      } catch {
        return null;
      }
    },
    uid: process.getuid?.(),
    timeouts: { storeMs: 5_000, keyringMs: 8_000, requestMs: REQUEST_MS, slowAfterMs: 2_000 },
  };
}
