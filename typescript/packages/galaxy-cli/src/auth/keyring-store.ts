import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { Debug } from "./debug";
import type { BaseUrl } from "./types";

/**
 * The OS keyring, behind a seam tests can fake. The real backend is `@napi-rs/keyring`
 * pinned to the Secret Service (gnome-keyring, KWallet, ...) and never the kernel keyutils
 * keyring.
 *
 * Why pinned: left to itself the binding tries Secret Service, then silently falls back to
 * keyutils on any error (keyring-node#142). Observed on Linux in a container with no D-Bus
 * session: the default `Entry` constructor throws `PermissionDenied` (the container blocks the
 * keyctl syscalls), while `{ linux: { store: "secret-service" } }` throws a D-Bus error and
 * `"keyutils"` the same `PermissionDenied`. On a host where keyutils does work, the binding's
 * own README says it is in-memory only; it lives in the kernel session/user keyring and is gone
 * at reboot (and, for a session keyring, when the login session ends). A store that appears to
 * work but loses tokens between shells is worse than the plaintext file fallback, so we refuse
 * it: when there is no Secret Service, the keyring is "unavailable" and `store.ts` uses the file.
 *
 * Availability is detected by use, not by a separate probe: `store.ts` writes the token and
 * reads it back, and falls back to the file if either fails. A probe would only say the keyring
 * worked a moment ago. Every call has a timeout, because a locked or wedged Secret Service can
 * wait forever on a prompt nobody sees.
 *
 * The native module runs in a child process per call (`keyring-child.ts`) that is SIGKILLed on
 * the timeout: its constructor can block forever on a dead D-Bus, which nothing in-process can
 * interrupt. So a broken bus costs at most one timeout per command (a store that has seen one
 * timeout fails the rest of its calls at once), and never keeps the CLI alive.
 */
export interface KeyringBackend {
  get(service: string, account: string, opts?: CallOptions): Promise<string | null>;
  set(service: string, account: string, secret: string, opts?: CallOptions): Promise<void>;
  /** Resolves false when there was nothing to delete. */
  delete(service: string, account: string, opts?: CallOptions): Promise<boolean>;
  /**
   * True when the backend enforces the timeout it is given by itself and kills what it started
   * (the native one). `KeyringStore` then does not race its own timer against it: that timer
   * would fire a moment before the child is killed, and a caller that exits on the rejection
   * would leave the child blocked on the bus. A backend without it (a fake) is raced.
   */
  readonly selfTimed?: boolean;
}

interface CallOptions {
  /** Give up after this long, instead of the backend's default. */
  timeoutMs?: number;
}

/**
 * How long one keyring call may take before it is given up on when nobody can answer a prompt
 * (a script, a pipe, an agent). A child starts and loads the module in about 20 ms, so this is
 * only ever spent on a keyring that is wedged or waiting on a prompt.
 */
const KEYRING_TIMEOUT_MS = 5000;

/**
 * The same, with a person at the terminal. A locked Secret Service (a GNOME login keyring after
 * an SSH session, KWallet's first-use wizard) asks for a password and blocks the call until it
 * is typed, and 5 s would kill the prompt and drop the login into the plaintext file. gh allows
 * 60 s. The cost is that a keyring that is really dead takes this long to be given up on, once
 * per command, which is why the person is told while they wait (`notify`).
 */
const KEYRING_INTERACTIVE_TIMEOUT_MS = 60_000;

/** How long a call may run before the person is told that it is waiting on the keyring. */
const NOTICE_AFTER_MS = 1500;

/** How much of a child's reply is kept: a real one is under a hundred bytes. */
const MAX_REPLY_BYTES = 64 * 1024;

/**
 * Any reason the keyring could not be used for a call: no Secret Service, a call that went
 * wrong, a timeout, a delete that did not take. `store.ts` treats all of them as "no usable
 * keyring" and falls back to the file (or, for an admin token, refuses), never as a crash.
 */
export class KeyringUnavailableError extends Error {
  /** The call ran out of time, as opposed to being refused: a keyring that stays silent is wedged. */
  readonly timedOut: boolean;
  /** The macOS Keychain would not let gxy use this entry (see `KEYCHAIN_FAILURE`). */
  readonly refused: boolean;
  constructor(
    message: string,
    options?: { cause?: unknown; timedOut?: boolean; refused?: boolean },
  ) {
    super(message, options);
    this.name = "KeyringUnavailableError";
    this.timedOut = options?.timedOut ?? false;
    this.refused = options?.refused ?? false;
  }
}

/**
 * A keyring that is never there, for `GXY_NO_KEYRING=1`: tokens go to the file, as on a headless
 * box. The test suite sets it so that no test can reach the real keyring of whoever runs it.
 */
export const noKeyringBackend: KeyringBackend = {
  get: () => Promise.reject(new KeyringUnavailableError("disabled by GXY_NO_KEYRING")),
  set: () => Promise.reject(new KeyringUnavailableError("disabled by GXY_NO_KEYRING")),
  delete: () => Promise.reject(new KeyringUnavailableError("disabled by GXY_NO_KEYRING")),
};

/**
 * `gxy:<baseUrl>`, with the username as the account: one entry per login, the layout gh uses
 * (`gh:<hostname>`). The whole normalised URL rather than the host, so two path prefixes on one
 * host are two entries, as they are two keys in `hosts.yml`.
 */
export function keyringService(baseUrl: BaseUrl): string {
  return `gxy:${baseUrl}`;
}

/**
 * The Secret Service session handshake sometimes fails on KDE (ksecretd), about once in 256
 * sessions: the Rust `dbus-secret-service` crate sends its Diffie-Hellman public key without
 * its leading zero bytes, and KWallet refuses a key that is not 128 bytes ("Client public key
 * size is invalid"), or the two sides derive different AES keys ("Crypto error: Unpad Error").
 * Upstream: https://github.com/open-source-cooperative/secret-service-rs/issues/127 (fixed in
 * secret-service-rs; `dbus-secret-service`, which @napi-rs/keyring uses, still pads nothing).
 * A new session is a new key pair, so one retry almost always works. The same goes for ksecretd
 * dropping the session mid-call ("Can't find session /org/freedesktop/secrets/session/N"): the
 * write may have created the item with an empty secret, and the retry replaces it (`set` creates
 * with replace=true), so no empty item is left.
 */
const TRANSIENT_SESSION_ERROR =
  /Client public key size is invalid|Crypto error: Unpad Error|Can't find session/i;

/**
 * The same mismatched session key, when the wrong key happens to leave valid padding (about once
 * in 256 mismatches): nothing refuses the secret, it is just garbage, and the binding reports that
 * it is not UTF-8 (a token always is). If the read's own session was the bad one, the retry in
 * `call` reads it right. If the write's was, the keyring now holds garbage and every read says
 * this; `store.ts` writes the token once more. Seen on KDE: a login fell back to the plain-text
 * file with "Password data is not valid UTF-8" while KWallet was working.
 */
const GARBLED_SECRET = /Password data is not valid UTF-8/i;

function causeText(e: KeyringUnavailableError): string {
  // A failed call arrives wrapped, with the native error as its cause. A failure to open the
  // entry, where KWallet refuses the handshake, comes back from the helper as "unavailable": the
  // native text is the message itself and there is no cause.
  return e.cause instanceof Error ? e.cause.message : e.message;
}

/** A read that got the secret back garbled (see `GARBLED_SECRET`), as opposed to refused or missing. */
export function isGarbledSecret(e: unknown): boolean {
  if (!(e instanceof KeyringUnavailableError) || e.timedOut) return false;
  return GARBLED_SECRET.test(causeText(e));
}

/**
 * `dbus-secret-service` gives every D-Bus call 2 s (`new_proxy`). A busy gnome-keyring can store
 * the item and answer after that, so the call fails with "Did not receive a reply" although the
 * secret is there. Seen on a loaded GNOME guest: the login fell back to the plain-text file while
 * the keyring held the token.
 */
const NO_REPLY = /Did not receive a reply/i;

function isNoReply(e: unknown): boolean {
  if (!(e instanceof KeyringUnavailableError) || e.timedOut) return false;
  return NO_REPLY.test(causeText(e));
}

/**
 * The person dismissed the keyring's unlock prompt (Escape or Cancel on GNOME's or KDE's dialog).
 * That is an answer, not a fault: every later call in the same command would raise the dialog
 * again, and one they leave alone holds the command for the whole interactive timeout. Seen on
 * both desktops: a login over a keyring login asked three times (its read, its write and the old
 * entry's delete), and an Escape on the first left the second waiting a minute.
 *
 * The text is `dbus-secret-service`'s for every prompt that ends dismissed, not only an unlock: a
 * dismissed prompt to create the keyring (GNOME, when there is none yet) reads the same. That crate
 * also returns it when its D-Bus connection fails while a prompt is up. Only the Secret Service says
 * it (for macOS see `KEYCHAIN_FAILURE`), and Windows' Credential Manager has no prompt.
 */
const DISMISSED = /unlock prompt was dismissed/i;

export function isDismissed(e: unknown): boolean {
  return e instanceof KeyringUnavailableError && !e.timedOut && DISMISSED.test(causeText(e));
}

/**
 * The macOS Keychain would not let gxy use an entry. Mostly the person pressed Deny on "wants to use
 * your confidential information", or Cancel on the unlock dialog: an entry trusts the node that
 * stored it, so another build of node, as after an upgrade, can raise that dialog. It too is an
 * answer, but for one entry only: the others have dialogs of their own.
 *
 * Matched by the native module's own words, because what follows them is macOS's text, which can be
 * translated and can mislead: Deny on a write reads "The specified item already exists in the
 * keychain". Which of the two it says for that has changed between its versions. Other failures
 * (no default keychain) read the same, so nothing here claims that the person refused: the message
 * gives macOS's reason, and `KEYCHAIN_ADVICE` says "if". Only on macOS: the Secret Service's errors
 * can start the same way.
 */
const KEYCHAIN_FAILURE = /^(?:Platform failure|Couldn't access platform storage): (.*?)\.?$/s;

/** What to do about it, for the messages that end in a login that cannot be used. */
export const KEYCHAIN_ADVICE = "If macOS asked for access, run this again and choose Always Allow";

/** Whether an error, or the keyring error it wraps, is the Keychain's refusal of an entry. */
export function isKeychainRefusal(e: unknown): boolean {
  if (e instanceof KeyringUnavailableError) return e.refused;
  return e instanceof Error && e.cause instanceof KeyringUnavailableError && e.cause.refused;
}

function isTransientSessionError(e: unknown): boolean {
  if (!(e instanceof KeyringUnavailableError) || e.timedOut) return false;
  return TRANSIENT_SESSION_ERROR.test(causeText(e)) || isGarbledSecret(e);
}

interface KeyringStoreOptions {
  /**
   * A person is at the terminal and may be asked to unlock the keyring, so calls get
   * `interactiveTimeoutMs` and the person is told when one is slow. Passed in by the caller,
   * which knows its terminal; this class never looks at one.
   */
  interactive?: boolean;
  interactiveTimeoutMs?: number;
  /** Where the "waiting for the keyring" notice goes (stderr); none means no notice. */
  notify?: (message: string) => void;
  noticeAfterMs?: number;
  /** The `GXY_DEBUG` trace: where a call timed out. (Each call's own line is `debugKeyring`'s, wrapped by `store.ts`.) */
  debug?: Debug;
  /** Whose keyring it is. A parameter so that tests need no Mac. */
  platform?: NodeJS.Platform;
}

/**
 * One store lives for one command. After a call has timed out the rest fail at once: a keyring
 * that did not answer is not going to answer the next call either, and each further wait is
 * another timeout on a login (a failed write, then its cleanup) or a logout (a delete and its
 * check). The same after the person dismissed an unlock prompt (see `DISMISSED`): they were asked
 * and said no. On macOS each entry has a dialog of its own, so a refusal (see `KEYCHAIN_FAILURE`) or a
 * dialog that nobody answered says nothing of the others: only reads and writes of that entry fail at
 * once. Its delete is still tried, as macOS answers that without a dialog.
 */
export class KeyringStore {
  private readonly backend: KeyringBackend;
  private readonly timeoutMs: number;
  private readonly opts: KeyringStoreOptions;
  private wedged = false;
  private dismissed = false;
  /** The entries macOS refused access to, and what it said, by service and account. */
  private readonly refused = new Map<string, string>();
  /** On macOS, the entries whose dialog nobody answered. */
  private readonly unanswered = new Set<string>();
  private noticed = false;

  // No parameter properties: the integration test runs this file as source under Node's type
  // stripping, which does not support them.
  constructor(
    backend?: KeyringBackend,
    timeoutMs: number = KEYRING_TIMEOUT_MS,
    opts: KeyringStoreOptions = {},
  ) {
    this.timeoutMs = timeoutMs;
    this.opts = opts;
    this.backend = backend ?? nativeBackend({ timeoutMs });
  }

  /** True for `GXY_NO_KEYRING`: the keyring is off by request, which is not the same as broken. */
  get disabled(): boolean {
    return this.backend === noKeyringBackend;
  }

  /** `limitMs` is for a read that nobody should be kept waiting for; it only ever shortens the wait. */
  get(baseUrl: BaseUrl, account: string, limitMs?: number): Promise<string | null> {
    const service = keyringService(baseUrl);
    return this.call(
      "read",
      service,
      account,
      (o) => this.backend.get(service, account, o),
      limitMs,
    );
  }

  /**
   * A write whose reply was lost (see `NO_REPLY`) is read back: if the keyring holds this secret,
   * the write worked. Anything else, the read failing included, reports the write's own error.
   */
  async set(
    baseUrl: BaseUrl,
    account: string,
    secret: string,
    opts: { evenIfRefused?: boolean } = {},
  ): Promise<void> {
    const service = keyringService(baseUrl);
    // Putting an old secret back is worth another dialog: the alternative is losing it.
    if (opts.evenIfRefused) this.refused.delete(JSON.stringify([service, account]));
    try {
      await this.call("write", service, account, (o) =>
        this.backend.set(service, account, secret, o),
      );
    } catch (e) {
      if (!isNoReply(e)) throw e;
      const stored = await this.call("check after write", service, account, (o) =>
        this.backend.get(service, account, o),
      ).catch(() => undefined);
      if (stored !== secret) throw e;
    }
  }

  /**
   * Delete, then read back and require nothing there. Some backends report success for a
   * delete that did not happen (a locked collection, a different item matched); the binding
   * itself once folded native errors into `false`, which reads as "nothing to delete"
   * (keyring-node#137). A token that quietly stays in the keyring after `logout` is the worst
   * outcome, so "deleted" has to be observed, not assumed.
   */
  async delete(baseUrl: BaseUrl, account: string): Promise<boolean> {
    const service = keyringService(baseUrl);
    const existed = await this.call("delete", service, account, (o) =>
      this.backend.delete(service, account, o),
    );
    // Gone, so there is no entry left to refuse the check of.
    if (existed) {
      this.refused.delete(JSON.stringify([service, account]));
      this.unanswered.delete(JSON.stringify([service, account]));
    }
    const remaining = await this.call("check after delete", service, account, (o) =>
      this.backend.get(service, account, o),
    );
    if (remaining !== null) {
      throw new KeyringUnavailableError(
        "The system keyring still holds the secret after a delete, so it may remain there.",
      );
    }
    return existed;
  }

  /**
   * Run a backend call with its timeout, so that no backend can hang a caller. The native
   * backend enforces the timeout itself and kills its child; any other (a fake) is raced here.
   * While a person waits, a notice says what for, but only once a call has been slow for a
   * moment: a keyring that answers in 20 ms has nothing to announce, and the notice on every
   * login would be noise.
   */
  private async call<T>(
    what: string,
    service: string,
    account: string,
    fn: (o: CallOptions) => Promise<T>,
    limitMs = Infinity,
  ): Promise<T> {
    const entry = JSON.stringify([service, account]);
    try {
      return await this.attempt(what, entry, fn, limitMs);
    } catch (e) {
      // One retry, and only for a handshake flake. Each native call is a new helper process and so
      // a new Secret Service session with a new key pair, so the retry is not the same dice roll.
      // A timeout is never retried (`wedged` stops it anyway); neither is a locked, cancelled or
      // missing-entry answer. If the retry also fails, its error is the one reported.
      if (isTransientSessionError(e)) return await this.attempt(what, entry, fn, limitMs);
      throw e;
    }
  }

  private async attempt<T>(
    what: string,
    entry: string,
    fn: (o: CallOptions) => Promise<T>,
    limitMs: number,
  ): Promise<T> {
    if (this.wedged || (what !== "delete" && this.unanswered.has(entry))) {
      this.opts.debug?.log("keyring", `${what} skipped: an earlier call timed out`);
      throw new KeyringUnavailableError(
        `The system keyring did not answer earlier, so a ${what} was not tried.`,
        { timedOut: true },
      );
    }
    if (this.dismissed) {
      this.opts.debug?.log("keyring", `${what} skipped: its unlock prompt was dismissed`);
      throw new KeyringUnavailableError(
        `The system keyring's unlock prompt was dismissed, so a ${what} was not tried.`,
      );
    }
    // Not a delete: macOS answers that without a dialog, and it can work when a read was refused.
    const refusal = what === "delete" ? undefined : this.refused.get(entry);
    if (refusal !== undefined) {
      this.opts.debug?.log("keyring", `${what} skipped: macOS refused access to this entry`);
      throw new KeyringUnavailableError(`${refusal}, so a ${what} was not tried.`, {
        refused: true,
      });
    }
    const mac = (this.opts.platform ?? process.platform) === "darwin";
    const timeoutMs = Math.min(
      limitMs,
      this.opts.interactive
        ? (this.opts.interactiveTimeoutMs ?? KEYRING_INTERACTIVE_TIMEOUT_MS)
        : this.timeoutMs,
    );
    let timer: NodeJS.Timeout | undefined;
    let noticeTimer: NodeJS.Timeout | undefined;
    if (this.opts.interactive && this.opts.notify && !this.noticed) {
      const notify = this.opts.notify;
      noticeTimer = setTimeout(() => {
        this.noticed = true;
        notify(
          `Waiting for the system keyring; unlock it if asked (gives up after ${Math.round(timeoutMs / 1000)} s)…`,
        );
      }, this.opts.noticeAfterMs ?? NOTICE_AFTER_MS);
    }
    try {
      const run = fn({ timeoutMs });
      if (this.backend.selfTimed) return await run;
      const timeout = new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          reject(
            new KeyringUnavailableError(
              `The system keyring did not answer a ${what} within ${timeoutMs} ms.`,
              { timedOut: true },
            ),
          );
        }, timeoutMs);
      });
      return await Promise.race([run, timeout]);
    } catch (e) {
      let err =
        e instanceof KeyringUnavailableError
          ? e
          : new KeyringUnavailableError(
              `The system keyring failed a ${what}: ${e instanceof Error ? e.message : String(e)}`,
              { cause: e },
            );
      // The Secret Service's own failures (a handshake flake, a lost reply) start the same way and
      // keep their retry and read-back, whatever the platform says.
      const refusal =
        mac && !err.timedOut && !isTransientSessionError(err) && !isNoReply(err)
          ? KEYCHAIN_FAILURE.exec(causeText(err))?.[1]
          : undefined;
      if (err.timedOut) {
        // A delete raises no dialog, so one that hangs on a Mac is the Keychain itself.
        if (mac && what !== "delete") this.unanswered.add(entry);
        else this.wedged = true;
        this.opts.debug?.log("keyring", `${what} timed out (limit ${timeoutMs} ms)`);
      } else if (isDismissed(err)) {
        this.dismissed = true;
        this.opts.debug?.log("keyring", `${what}: its unlock prompt was dismissed`);
      } else if (refusal !== undefined) {
        const message = `gxy could not use this login in the macOS Keychain (${refusal})`;
        this.refused.set(entry, message);
        err = new KeyringUnavailableError(`${message}.`, { cause: e, refused: true });
        this.opts.debug?.log("keyring", `${what}: macOS refused access to this entry`);
      }
      throw err;
    } finally {
      clearTimeout(timer);
      clearTimeout(noticeTimer);
    }
  }
}

interface NativeBackendOptions {
  /** Kill the child and give up after this long. */
  timeoutMs?: number;
  /** The child script; found next to this module by default. Tests point it at a stub. */
  script?: string;
  /** Environment for the child; a minimal one built from `process.env` by default. */
  env?: NodeJS.ProcessEnv;
}

/** The child lives beside this module: `dist/keyring-child.js` once built, `keyring-child.ts` from source. */
function childScript(): string {
  const here = import.meta.url;
  for (const name of ["keyring-child.js", "keyring-child.ts"]) {
    const p = fileURLToPath(new URL(name, here));
    if (existsSync(p)) return p;
  }
  return fileURLToPath(new URL("keyring-child.js", here));
}

/**
 * What the child needs to reach the session bus and the OS, and nothing else: no API keys or
 * tokens, so a `GALAXY_API_KEY` in the CLI's environment never reaches a process that has no
 * use for it.
 */
const CHILD_ENV_KEYS = [
  "HOME",
  "USER",
  "LOGNAME",
  "PATH",
  "TMPDIR",
  "LANG",
  "LC_ALL",
  "DBUS_SESSION_BUS_ADDRESS",
  "XDG_RUNTIME_DIR",
  "XDG_DATA_DIRS",
  "XDG_CURRENT_DESKTOP",
  "XDG_SESSION_ID",
  "DISPLAY",
  "WAYLAND_DISPLAY",
  // Windows locates the credential store through these.
  "USERPROFILE",
  "APPDATA",
  "LOCALAPPDATA",
  "SystemRoot",
  "SYSTEMROOT",
];

// eslint-disable-next-line no-restricted-properties -- the default parameter is the real environment; callers pass `deps.env`
export function childEnv(source: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const k of CHILD_ENV_KEYS) if (source[k] !== undefined) out[k] = source[k];
  return out;
}

type ChildReply =
  | { ok: true; value: string | boolean | null }
  | { ok: false; kind: "unavailable" | "failed"; message: string };

/**
 * A reply that is complete and has the shape this operation can produce, else undefined. Only the
 * helper writes these, but the delete re-check relies on them, so a reply of the wrong shape is
 * "no usable answer", never read as "nothing there": `get` answers a string or null, `set`
 * `true`, `delete` a boolean, and a refusal names a known kind and carries a message.
 */
function parseReply(op: "get" | "set" | "delete", text: string): ChildReply | undefined {
  let r: unknown;
  try {
    r = JSON.parse(text);
  } catch {
    return undefined;
  }
  if (typeof r !== "object" || r === null) return undefined;
  const o = r as Record<string, unknown>;
  if (o.ok === true) {
    const v = o.value;
    if (op === "get" && (typeof v === "string" || v === null)) return { ok: true, value: v };
    if (op === "set" && (v === true || v === undefined)) return { ok: true, value: true };
    if (op === "delete" && typeof v === "boolean") return { ok: true, value: v };
    return undefined;
  }
  if (o.ok === false) {
    const kind = o.kind;
    if ((kind === "unavailable" || kind === "failed") && typeof o.message === "string") {
      return { ok: false, kind, message: o.message };
    }
  }
  return undefined;
}

/**
 * Helpers still running. A helper blocked on a dead bus never exits by itself, and only this
 * process's timeout kills it, so a gxy that is ended another way must take it down first:
 * `timeout`, a CI cancel or an agent sends SIGTERM (or SIGINT, SIGHUP) to gxy alone, not to its
 * process group as Ctrl-C at a terminal does. SIGKILL can't be caught, so a `kill -9` of gxy can
 * still leave one behind.
 */
const liveHelpers = new Set<ChildProcess>();
const REAPED_SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;

const killLiveHelpers = (): void => {
  for (const c of liveHelpers) c.kill("SIGKILL");
  liveHelpers.clear();
};

// Runs first (prepended), and steps aside before the other listeners run, so the signal then does
// what it would have done without it: a command's own Ctrl-C handler cancels, signal-exit (which a
// dependency loads, and which ends the process only when its listeners are the only ones) ends it,
// and with no listener left the signal is raised again to end the process.
const onReapedSignal = (sig: NodeJS.Signals): void => {
  killLiveHelpers();
  unhookHelpers();
  if (process.listenerCount(sig) === 0) process.kill(process.pid, sig);
};

function hookHelpers(): void {
  process.on("exit", killLiveHelpers);
  for (const sig of REAPED_SIGNALS) process.prependListener(sig, onReapedSignal);
}

function unhookHelpers(): void {
  process.removeListener("exit", killLiveHelpers);
  for (const sig of REAPED_SIGNALS) process.removeListener(sig, onReapedSignal);
}

function trackHelper(child: ChildProcess): void {
  if (liveHelpers.size === 0) hookHelpers();
  liveHelpers.add(child);
  const untrack = () => {
    if (liveHelpers.delete(child) && liveHelpers.size === 0) unhookHelpers();
  };
  child.once("close", untrack);
  child.once("error", untrack);
}

/**
 * The real backend: one child process per call, running the native keyring module. Only reached
 * when a record says `keyring` or login probes it, so file-stored logins never spawn it.
 * Starting the child and loading the module costs about 20 ms a call; a call that outlives the
 * timeout is SIGKILLed.
 *
 * A call is settled as soon as a complete reply has arrived, and the child is killed then: a
 * helper that has answered but cannot exit (a native thread still blocked on the bus) must not
 * turn a good answer into a timeout, which for a `set` would also make a stored token look like
 * a failed write.
 */
export function nativeBackend(opts: NativeBackendOptions = {}): KeyringBackend {
  const defaultTimeoutMs = opts.timeoutMs ?? KEYRING_TIMEOUT_MS;
  const call = (
    op: "get" | "set" | "delete",
    service: string,
    account: string,
    secret: string | undefined,
    timeoutMs: number,
  ) =>
    new Promise<ChildReply>((resolve, reject) => {
      // Not shell, not argv: argv is readable by every user in `ps` and `/proc`, so the secret
      // goes down stdin only.
      const child = spawn(process.execPath, [opts.script ?? childScript()], {
        env: opts.env ?? childEnv(),
        stdio: ["pipe", "pipe", "ignore"],
        windowsHide: true,
      });
      trackHelper(child);
      let out = "";
      // Settle once: the kill on timeout also makes `close` fire, and must not turn that
      // timeout into "no usable answer".
      let settled = false;
      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        fn();
      };
      const noAnswer = () => {
        reject(new KeyringUnavailableError(`The keyring helper gave no usable answer to a ${op}.`));
      };
      const timer = setTimeout(() => {
        child.kill("SIGKILL");
        finish(() => {
          reject(
            new KeyringUnavailableError(
              `The system keyring did not answer a ${op} within ${timeoutMs} ms.`,
              { timedOut: true },
            ),
          );
        });
      }, timeoutMs);
      child.stdout.setEncoding("utf8");
      child.stdout.on("data", (d: string) => {
        if (settled) return;
        out += d;
        if (out.length > MAX_REPLY_BYTES) {
          child.kill("SIGKILL");
          finish(noAnswer);
          return;
        }
        const reply = parseReply(op, out);
        if (reply) {
          child.kill("SIGKILL");
          finish(() => {
            resolve(reply);
          });
        }
      });
      child.on("error", (e) => {
        finish(() => {
          reject(
            new KeyringUnavailableError(`The keyring helper could not start: ${e.message}`, {
              cause: e,
            }),
          );
        });
      });
      // Garbage, silence and a crash all end up here, and all mean "unavailable".
      child.on("close", () => {
        finish(() => {
          const reply = parseReply(op, out);
          if (reply) resolve(reply);
          else noAnswer();
        });
      });
      // The child may die before reading; its exit is reported by close, so ignore EPIPE here.
      child.stdin.on("error", () => {});
      child.stdin.end(
        JSON.stringify({ op, service, account, ...(secret === undefined ? {} : { secret }) }),
      );
    });
  const value = async (
    op: "get" | "set" | "delete",
    service: string,
    account: string,
    secret: string | undefined,
    o: CallOptions | undefined,
  ) => {
    const r = await call(op, service, account, secret, o?.timeoutMs ?? defaultTimeoutMs);
    if (r.ok) return r.value;
    if (r.kind === "unavailable") throw new KeyringUnavailableError(r.message);
    throw new Error(r.message);
  };
  return {
    selfTimed: true,
    async get(service, account, o) {
      const v = await value("get", service, account, undefined, o);
      return typeof v === "string" ? v : null;
    },
    async set(service, account, secret, o) {
      await value("set", service, account, secret, o);
    },
    async delete(service, account, o) {
      return (await value("delete", service, account, undefined, o)) === true;
    },
  };
}
