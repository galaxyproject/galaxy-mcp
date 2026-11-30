import { lstat } from "node:fs/promises";
import { arch, homedir, platform } from "node:os";
import { FileStore } from "../auth/file-store";
import { KeyringStore, noKeyringBackend } from "../auth/keyring-store";
import { configDir } from "../auth/paths";
import { CombinedStore } from "../auth/store";
import { createWhoami } from "../auth/whoami";
import { loadSources } from "../config";
import type { DoctorDeps } from "./types";
import { isKeyringOff } from "./util";

const REQUEST_MS = 10_000;

/**
 * The real wiring of `doctor`, built once per run. The store is read-only: its `hosts.yml` is never
 * repaired on read (`repair: false`), and its keyring is never asked to prompt (`interactive: false`),
 * so a locked one fails in 5 s where `auth` would wait a minute for a password.
 */
export function createDoctorDeps(
  commandName: string,
  globals: () => { url?: string; apiKey?: string; profile?: string; quiet?: boolean } = () => ({}),
): DoctorDeps {
  const env = process.env;
  const home = homedir();
  const dir = configDir(env, home);
  const storeWarnings: string[] = [];
  const file = new FileStore(dir, undefined, (m) => storeWarnings.push(m), process.getuid?.(), false);
  const keyring = new KeyringStore(isKeyringOff(env) ? noKeyringBackend : undefined, undefined, {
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
