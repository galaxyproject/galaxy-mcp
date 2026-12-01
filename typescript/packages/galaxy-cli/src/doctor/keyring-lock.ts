import { execFile } from "node:child_process";
import { KeyringUnavailableError, type KeyringBackend } from "../auth/keyring-store";

/**
 * The Secret Service says its keyring is locked. Reading a token from a locked one makes the
 * service raise its own unlock dialog (gnome-keyring, KWallet), which `doctor` can neither answer
 * nor dismiss, so `doctor` looks first and does not read.
 */
export class KeyringLockedError extends KeyringUnavailableError {
  constructor() {
    super("The system keyring is locked, so doctor did not read from it (that would open its unlock prompt).");
    this.name = "KeyringLockedError";
  }
}

/** True for a `KeyringLockedError`, bare or as the cause of the error a store wrapped it in. */
export function isKeyringLocked(e: unknown): boolean {
  return e instanceof KeyringLockedError || (e instanceof Error && e.cause instanceof KeyringLockedError);
}

/** What to run: `file` and `args` as `execFile` takes them, resolving with stdout or rejecting. */
export type RunTool = (file: string, args: string[], timeoutMs: number) => Promise<string>;

const runTool: RunTool = (file, args, timeoutMs) =>
  new Promise((resolve, reject) => {
    execFile(file, args, { timeout: timeoutMs, windowsHide: true, encoding: "utf8" }, (err, stdout) =>
      err ? reject(err) : resolve(stdout),
    );
  });

/**
 * Is the default Secret Service collection locked? Reads the collection's `Locked` property over
 * D-Bus with `busctl`, which asks the service nothing that needs the collection open, so it never
 * raises a prompt. Linux only; `null` when it cannot tell (not Linux, no `busctl`, no Secret
 * Service on the bus, an answer of another shape), and then the caller reads as it would anyway.
 */
export async function probeKeyringLocked(
  platform: string = process.platform,
  run: RunTool = runTool,
  timeoutMs = 2_000,
): Promise<boolean | null> {
  if (platform !== "linux") return null;
  try {
    const out = await run(
      "busctl",
      [
        "--user",
        `--timeout=${Math.max(1, Math.floor(timeoutMs / 1000))}`,
        "get-property",
        "org.freedesktop.secrets",
        "/org/freedesktop/secrets/aliases/default",
        "org.freedesktop.Secret.Collection",
        "Locked",
      ],
      timeoutMs + 500,
    );
    const m = /^b\s+(true|false)\s*$/.exec(out);
    return m ? m[1] === "true" : null;
  } catch {
    return null;
  }
}

/**
 * `inner` for reads, except that a keyring that `isLocked` says is locked is not read: the read
 * fails at once with a `KeyringLockedError`. The question is asked once per run, on the first read.
 * Writes and deletes pass through (`doctor` makes none).
 */
export function lockGuarded(inner: KeyringBackend, isLocked: () => Promise<boolean | null>): KeyringBackend {
  let asked: Promise<boolean | null> | undefined;
  return {
    selfTimed: inner.selfTimed,
    async get(service, account, opts) {
      asked ??= isLocked().catch(() => null);
      if ((await asked) === true) throw new KeyringLockedError();
      return inner.get(service, account, opts);
    },
    set: (service, account, secret, opts) => inner.set(service, account, secret, opts),
    delete: (service, account, opts) => inner.delete(service, account, opts),
  };
}
