import type { Sources } from "../config";
import type { BaseUrl, CredentialStore, WhoAmI } from "../auth/types";

/** `skip`: the check could not run, for a reason an earlier check has already reported. */
export type DoctorStatus = "ok" | "warn" | "fail" | "skip";

/** One check's result. `title` is for the printed line; `id` is the stable name `--json` carries. */
export interface Finding {
  id: string;
  title: string;
  status: DoctorStatus;
  summary: string;
  detail?: string;
  fix?: string;
}

/** What `lstat` says about a path, as far as the permission check needs. */
export interface PathInfo {
  isFile: boolean;
  isDirectory: boolean;
  isSymlink: boolean;
  mode: number;
  uid: number;
}

/** Every outside thing `doctor` touches, so a test supplies each and nothing needs a network or a keyring. */
export interface DoctorDeps {
  /** `gxy` or `galaxy-cli`, for the commands in fixes. */
  commandName: string;
  env: Record<string, string | undefined>;
  io: { stdout: { write(s: string): void }; stderr: { write(s: string): void; isTTY?: boolean; columns?: number } };
  now(): Date;
  /** A monotonic clock in ms, for round-trip times. */
  monotonicMs(): number;
  fetch: typeof fetch;
  /**
   * Read only: it never repairs a loose `hosts.yml`, and a keyring read gives up after 5 s instead
   * of waiting for a password. On Linux a locked keyring is not read at all (`keyring-lock.ts`);
   * where the lock cannot be checked, the keyring may still show its own unlock prompt meanwhile.
   */
  store: CredentialStore;
  /** What the store said while it was read (an entry it skipped), kept for the report. */
  storeWarnings: string[];
  whoami(baseUrl: BaseUrl, token: string, signal?: AbortSignal): Promise<WhoAmI>;
  /** `.env`, `~/.planemo.yml` and the environment, as `loadSources` reads them. */
  loadSources(): Sources;
  /** The global `--url`, `--api-key`, `--profile` and `--quiet`. */
  globals(): { url?: string; apiKey?: string; profile?: string; quiet?: boolean };
  node: { version: string; platform: string; arch: string };
  /** The user's home, so paths under it print as `~/…`. */
  home: string;
  /** Where `hosts.yml` lives. */
  configDir: string;
  /** `lstat`, or null when there is nothing there. */
  inspect(path: string): Promise<PathInfo | null>;
  /** The user's id, where there is one (not on Windows): permission checks need it. */
  uid: number | undefined;
  timeouts: {
    /** Reading `hosts.yml`. */
    storeMs: number;
    /** One read from the system keyring (the store's own timer is 5 s and usually fires first). */
    keyringMs: number;
    /** One request to a Galaxy. */
    requestMs: number;
    /** A step slower than this prints its "Checking…" line. */
    slowAfterMs: number;
  };
}

export interface DoctorOptions {
  host?: string;
  json?: boolean;
  /** Aborted on Ctrl-C by the caller. */
  signal?: AbortSignal;
}
