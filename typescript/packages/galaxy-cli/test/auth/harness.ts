/**
 * The fakes for running an `auth` command in process. A command is a function over `AuthDeps`, so
 * a test hands it in-memory stand-ins for the store, the server, the clock and the terminal, steers
 * each one, and reads back what the command did to it. What only a real process, pipe or socket can
 * show belongs in `e2e.int.test.ts` and `test/support/fake-galaxy.ts`, not here.
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { inspect } from "node:util";
import { afterEach, beforeEach, expect } from "vitest";
import { normalizeBaseUrl } from "../../src/auth/base-url";
import { FileStore } from "../../src/auth/file-store";
import { resolveHost } from "../../src/auth/host";
import { KeyringStore, type KeyringBackend } from "../../src/auth/keyring-store";
import { CombinedStore } from "../../src/auth/store";
import {
  AuthError,
  type AuthDeps,
  type AuthServer,
  type BaseUrl,
  type CredentialStore,
  type LoginSummary,
  type PendingDeviceLogin,
  type PollEvent,
  type PutResult,
  type RequestHooks,
  type StorageKind,
  type StoredLogin,
  type TokenGrant,
  type WhoAmI,
} from "../../src/auth/types";

/** The clock every harness runs on, so "expires in 7h" does not depend on when the suite runs. */
export const DAY = "2026-11-06T10:44:00.000Z";
export const HOST: BaseUrl = normalizeBaseUrl("https://dev.galaxy.example.org");
export const OTHER: BaseUrl = normalizeBaseUrl("https://other.example.org");
/** Obviously fake. */
export const FAKE_TOKEN = "fake-token-0123456789abcdef";

/** A stored device login for `HOST` that expires about eight hours after `DAY`; `over` replaces any field. */
export function fakeLogin(over: Partial<StoredLogin> = {}): StoredLogin {
  return {
    baseUrl: HOST,
    username: "aioue",
    token: FAKE_TOKEN,
    method: "device",
    scopes: ["histories:read", "tools:run"],
    expiresAt: "2026-11-06T18:42:00.000Z",
    obtainedAt: DAY,
    ...over,
  };
}

/** What `FakeStore` says when it refuses an admin token for lack of a keyring (the real wording is store.ts's). */
export const REFUSED_WITHOUT_KEYRING = "keyring unavailable, nothing stored";

/**
 * A credential store in memory. It answers from `logins` and records every `put` with the options
 * it was given, because what login asks of the store (`requireKeyring` for an admin's token,
 * `insecureStorage` when the person said so) is behaviour in its own right. What the real store
 * answers to those options is tested in store.test.ts, not copied here. Like the real one, `list`
 * leaves the token out.
 */
export class FakeStore implements CredentialStore {
  logins = new Map<string, StoredLogin & { storage: StorageKind }>();
  putCalls: {
    login: StoredLogin;
    opts?: { insecureStorage?: boolean; requireKeyring?: boolean; signal?: AbortSignal };
  }[] = [];
  nextStorage: StorageKind = "keyring";
  nextWarning: string | undefined;
  nextLeftover: string | undefined;
  /** Set to make `put` hand back the login it replaced without its token. */
  replacedUnreadable = false;
  /**
   * False makes a `requireKeyring` put refuse, as the real store does with no keyring. The
   * wording of that refusal belongs to store.ts and is tested there, not here.
   */
  keyringAvailable = true;
  /** Set to make `put` throw this instead (a failed write). */
  putError: Error | undefined;
  /** Set to make `preflight` throw this: what `put` would refuse for before any token exists. */
  preflightError: Error | undefined;
  preflightCalls: string[] = [];

  seed(login: StoredLogin, storage: StorageKind = "keyring"): this {
    this.logins.set(login.baseUrl, { ...login, storage });
    return this;
  }
  async get(baseUrl: BaseUrl) {
    return this.logins.get(baseUrl) ?? null;
  }
  async put(
    login: StoredLogin,
    opts?: { insecureStorage?: boolean; requireKeyring?: boolean; signal?: AbortSignal },
  ): Promise<PutResult> {
    this.putCalls.push({ login, opts });
    if (this.putError) throw this.putError;
    if (opts?.requireKeyring && !opts.insecureStorage && !this.keyringAvailable) {
      throw new AuthError("denied", REFUSED_WITHOUT_KEYRING);
    }
    const storage: StorageKind = opts?.insecureStorage ? "file" : this.nextStorage;
    const prior = this.logins.get(login.baseUrl);
    this.logins.set(login.baseUrl, { ...login, storage });
    // `nextWarning` is the keyring fallback's (it says where the token went); `nextLeftover` is
    // the warning about an earlier token that could not be removed (it says nothing of where).
    const warnings = [this.nextWarning, this.nextLeftover].filter((w): w is string => !!w);
    return {
      storage,
      ...(warnings.length ? { warning: warnings.join(". ") } : {}),
      ...(this.nextWarning ? { fellBack: true as const } : {}),
      // Without its token when `replacedUnreadable`, as the real store does for a keyring that is down.
      ...(prior?.method === "device"
        ? { replaced: { ...prior, token: this.replacedUnreadable ? undefined : prior.token } }
        : {}),
    };
  }
  async preflight(baseUrl: BaseUrl): Promise<void> {
    this.preflightCalls.push(baseUrl);
    if (this.preflightError) throw this.preflightError;
  }
  async delete(baseUrl: BaseUrl) {
    return this.logins.delete(baseUrl);
  }
  async list(): Promise<LoginSummary[]> {
    return [...this.logins.values()]
      .sort((a, b) => a.baseUrl.localeCompare(b.baseUrl))
      .map(({ token: _t, ...rest }) => rest);
  }
}

/**
 * An in-memory keyring, so no test reaches the real one. `mode` is how it misbehaves:
 * `throw` and `hang` for a backend that is down or wedged, `lossy` for one that accepts a write
 * and serves nothing, `wrong` for one that serves something other than what was written, and
 * `undeletable` for one that reports a delete that did not happen. `dismiss` and `deny` are a person
 * saying no, to the Secret Service's unlock dialog and to macOS's dialog for an entry that another
 * node wrote.
 */
export class FakeKeyring implements KeyringBackend {
  data = new Map<string, string>();
  /** Every call made to it, in order, as "get", "set" or "delete": a test can show it was never asked. */
  calls: ("get" | "set" | "delete")[] = [];
  mode: "ok" | "throw" | "hang" | "lossy" | "wrong" | "undeletable" | "dismiss" | "deny" = "ok";
  private gate(op: "get" | "set" | "delete", service: string, account: string) {
    // What the macOS Keychain answers to each call, seen on macOS 26. Only an entry that is there
    // has a dialog.
    if (this.mode === "deny" && this.data.has(`${service}|${account}`))
      return Promise.reject(
        new Error(
          {
            get: "Platform failure: User canceled the operation.",
            set: "Platform failure: The specified item already exists in the keychain.",
            delete:
              "Couldn't access platform storage: Invalid attempt to change the owner of this item.",
          }[op],
        ),
      );
    if (this.mode === "throw") return Promise.reject(new Error("no secret service"));
    // What the Secret Service answers when the person presses Escape on its unlock dialog.
    if (this.mode === "dismiss")
      return Promise.reject(
        new Error("Couldn't access platform storage: Secret Service: unlock prompt was dismissed"),
      );
    if (this.mode === "hang") return new Promise<never>(() => {});
    return undefined;
  }
  async get(service: string, account: string) {
    this.calls.push("get");
    await this.gate("get", service, account);
    const v = this.data.get(`${service}|${account}`) ?? null;
    return this.mode === "wrong" && v !== null ? "something-else" : v;
  }
  async set(service: string, account: string, secret: string) {
    this.calls.push("set");
    await this.gate("set", service, account);
    if (this.mode !== "lossy") this.data.set(`${service}|${account}`, secret);
  }
  async delete(service: string, account: string) {
    this.calls.push("delete");
    await this.gate("delete", service, account);
    if (this.mode === "undeletable") return true;
    return this.data.delete(`${service}|${account}`);
  }
}

/** A temp directory per test, removed afterwards. Call it at the top of a file or a `describe`. */
export function useTempDir(prefix = "gxy-test-"): { readonly path: string } {
  let dir = "";
  beforeEach(async () => {
    // Under the run's root (`global-setup.ts` removes it at the end), so a killed worker leaves nothing.
    dir = await mkdtemp(join(process.env.GXY_TEST_ROOT ?? tmpdir(), prefix));
  });
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });
  return {
    get path() {
      return dir;
    },
  };
}

/**
 * The real `CombinedStore` over a real `hosts.yml` under `root` and the given fake keyring. The
 * keyring timeout is 50 ms rather than the real 5 s, so a `hang` keyring is noticed at once.
 */
export function realStore(
  root: string,
  keyring: FakeKeyring,
  keyringTimeoutMs = 50,
): { store: CombinedStore; file: FileStore } {
  const file = new FileStore(join(root, "cfg"));
  return { file, store: new CombinedStore(file, new KeyringStore(keyring, keyringTimeoutMs)) };
}

/**
 * A device login waiting for approval. `outcome` is what `waitForApproval` ends with: a grant, an
 * `AuthError` it throws, or `"hang"`, which stays pending until the caller's signal aborts, as the
 * real wait does on Ctrl-C. The user code is the example RFC 8628 §3.2 gives.
 */
export class FakePending implements PendingDeviceLogin {
  userCode = "WDJB-MJHT";
  verificationUri = "https://dev.galaxy.example.org/login/device";
  expiresAt: Date;
  outcome: TokenGrant | AuthError | "hang" = {
    accessToken: FAKE_TOKEN,
    expiresIn: 28_680,
    scopes: ["histories:read"],
  };
  constructor(now: Date) {
    this.expiresAt = new Date(now.getTime() + (14 * 60 + 52) * 1000);
  }
  async waitForApproval(
    signal?: AbortSignal,
    // Unused here, but tests that replace this method need it in the signature.
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    _onEvent?: (event: PollEvent) => void,
  ): Promise<TokenGrant> {
    if (this.outcome === "hang") {
      return new Promise((_, reject) => {
        signal?.addEventListener(
          "abort",
          () => {
            reject(new Error("aborted"));
          },
          { once: true },
        );
        if (signal?.aborted) reject(new Error("aborted"));
      });
    }
    if (this.outcome instanceof AuthError) throw this.outcome;
    return this.outcome;
  }
}

/**
 * An `AuthServer` that records instead of speaking OAuth. `startedWith` holds the scopes each
 * device login asked for (`undefined` when it sent none, which is not the same as `[]`), and
 * `revoked` the tokens it was asked to revoke, so a test can show a token was taken back or was
 * left alone. `revokeError` makes a revoke fail. The real protocol is tested against the fake
 * Galaxy in oauth.test.ts.
 */
export class FakeServer implements AuthServer {
  issuer: string;
  supportsDeviceFlow = true;
  supportsRevocation = true;
  startedWith: (string[] | undefined)[] = [];
  revoked: string[] = [];
  revokeError: Error | undefined;
  pending: FakePending;
  constructor(baseUrl: string, now: Date) {
    this.issuer = baseUrl;
    this.pending = new FakePending(now);
  }
  async startDeviceLogin(scopes?: string[]) {
    this.startedWith.push(scopes);
    return this.pending;
  }
  async revoke(token: string, signal?: AbortSignal) {
    // As the real one does: a revocation handed a signal that has already aborted never goes out.
    if (signal?.aborted) throw new Error("revocation aborted before it was sent");
    if (this.revokeError) throw this.revokeError;
    this.revoked.push(token);
  }
}

/**
 * What a command wrote, kept as two strings. Commands write through `deps.io` and never to
 * `console`, so nothing needs spying on and each run's output is its own. stdout and stderr stay
 * apart because that split is the contract: stdout is what a script consumes (a token, `env`
 * exports, headers, `--json`) and stderr is everything a person reads, so most tests assert that
 * one of them is empty.
 */
export class Capture {
  out = "";
  err = "";
  stdout = { write: (s: string) => void (this.out += s) };
  /** `isTTY` is set (by `harness({ tty: true })`) for a run on a terminal, where a status line is redrawn. */
  stderr: { write(s: string): void; isTTY?: boolean; columns?: number } = {
    write: (s: string) => void (this.err += s),
  };
}

/**
 * What a terminal would show for `raw` after the bytes are written: `\r` returns to the start of
 * the line, `ESC [ 2 K` erases it, `\n` ends it. Enough to see that a redrawn status line is gone
 * (or still there) without caring how many times it was drawn on the way. Returns the lines, the
 * last being the one the cursor is on (empty when the output ends with a newline). `ESC [ 1 A`
 * (up one line) is understood too, and after it the cursor is not on the last line.
 */
export function screenOf(raw: string): string[] {
  const lines: string[] = [""];
  let row = 0;
  let col = 0;
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i]!;
    if (c === "\n") {
      row++;
      if (row === lines.length) lines.push("");
      col = 0;
    } else if (c === "\r") {
      col = 0;
    } else if (c === "\x1b" && raw.startsWith("[2K", i + 1)) {
      lines[row] = "";
      i += 3;
    } else if (c === "\x1b" && raw.startsWith("[1A", i + 1)) {
      row = Math.max(0, row - 1);
      i += 3;
    } else {
      const line = lines[row]!;
      lines[row] = line.slice(0, col) + c + line.slice(col + 1);
      col++;
    }
  }
  return lines;
}

export interface Harness {
  deps: AuthDeps;
  store: FakeStore;
  server: FakeServer;
  cap: Capture;
  stdin: PassThrough;
  /** The URLs the command asked the browser opener to open. */
  opened: string[];
  /** Each live check, with the token it was made with, so a test can show one was skipped. */
  whoamiCalls: { baseUrl: string; token: string }[];
  /** The `RequestHooks` each discovery and each live check was given, so a test can call them as a slow request would. */
  hooksSeen: { discover: (RequestHooks | undefined)[]; whoami: (RequestHooks | undefined)[] };
  /**
   * What a test flips after building: the live check's answer (or its `AuthError`), whether a
   * browser can open, discovery failing, and the version probe failing.
   */
  knobs: {
    whoami: WhoAmI | AuthError;
    browserAvailable: boolean;
    discoverError?: AuthError;
    probeError?: AuthError;
  };
}

/**
 * A fresh set of in-memory fakes behind `AuthDeps`. `stdinText` is written and ended at once;
 * without it stdin stays open and empty, which is how a command that is waiting on input gets
 * tested, and cancelled. The clock is fixed at `DAY`.
 */
export function harness(
  opts: {
    interactive?: boolean;
    /** stderr is a terminal (it has `isTTY`), so waits are redrawn in place. Not the same as `interactive`. */
    tty?: boolean;
    /** How wide that terminal is; by default wide enough that few lines wrap. */
    columns?: number;
    env?: Record<string, string>;
    stdinText?: string;
    stored?: StoredLogin[];
    hostFromEnv?: string;
    ignoredLoginHost?: { source: "dotenv"; url: string };
  } = {},
): Harness {
  const store = new FakeStore();
  for (const l of opts.stored ?? []) store.seed(l);
  const now = () => new Date(DAY);
  const cap = new Capture();
  if (opts.tty) {
    cap.stderr.isTTY = true;
    cap.stderr.columns = opts.columns ?? 120;
  }
  const stdin = new PassThrough();
  if (opts.stdinText !== undefined) {
    stdin.end(opts.stdinText);
  }
  const server = new FakeServer(HOST, now());
  const opened: string[] = [];
  const whoamiCalls: { baseUrl: string; token: string }[] = [];
  const hooksSeen: Harness["hooksSeen"] = { discover: [], whoami: [] };
  const knobs: Harness["knobs"] = {
    whoami: { username: "aioue", email: "a@example.org" },
    browserAvailable: true,
  };
  const env: Record<string, string | undefined> = {
    ...(opts.hostFromEnv ? { GALAXY_URL: opts.hostFromEnv } : {}),
    ...opts.env,
  };
  const deps: AuthDeps = {
    store,
    async discover(_baseUrl, _signal, hooks) {
      hooksSeen.discover.push(hooks);
      if (knobs.discoverError) throw knobs.discoverError;
      return server;
    },
    async probe() {
      if (knobs.probeError) throw knobs.probeError;
    },
    async whoami(baseUrl, token, _signal, hooks) {
      whoamiCalls.push({ baseUrl, token });
      hooksSeen.whoami.push(hooks);
      if (knobs.whoami instanceof AuthError) throw knobs.whoami;
      return knobs.whoami;
    },
    // The real rule, over the fake store, so a host is picked here as operations pick it (host.ts).
    // `.env` and profiles are not in play: `ignoredLoginHost` is a canned answer, and the real
    // read of a working directory's `.env` is shown by e2e.int.test.ts.
    resolveHost: (explicit, purpose) =>
      resolveHost({
        explicit,
        env,
        dotenv: {},
        store,
        forLogin: purpose === "login",
      }),
    ignoredLoginHost: () => opts.ignoredLoginHost,
    async openBrowser(url) {
      opened.push(url);
      return true;
    },
    canOpenBrowser: () => knobs.browserAvailable,
    // `GALAXY_API_KEY` outranks a stored login; flags, profiles and `.env` are not in play here.
    keySourceFor: (_baseUrl, login) =>
      env.GALAXY_API_KEY
        ? { id: "env", label: "GALAXY_API_KEY" }
        : login === undefined
          ? { id: null, label: "none (the stored token cannot be read)" }
          : { id: "stored", label: "stored login" },
    now,
    env,
    io: { stdin, stdout: cap.stdout, stderr: cap.stderr, interactive: opts.interactive ?? false },
    commandName: "gxy",
  };
  return { deps, store, server, cap, stdin, opened, whoamiCalls, hooksSeen, knobs };
}

/**
 * Make `get` fail for the given hosts while the record is still listed. `throw` is how the real
 * store reports a keyring that is down or has lost the secret. `null` is the other answer the
 * `CredentialStore` interface allows, and the commands must cope with that one too.
 */
export function makeTokenUnreadable(
  h: Harness,
  hosts: string[],
  how: "throw" | "null" = "throw",
): void {
  const get = h.store.get.bind(h.store);
  h.store.get = async (b) => {
    if (!hosts.includes(b)) return get(b);
    if (how === "null") return null;
    throw new AuthError(
      "not_logged_in",
      "The token for it is in the system keyring, which is not available: no secret service",
    );
  };
}

/**
 * Every way an error gets printed, none of which may show a secret: `util.inspect` (what
 * `console.error(err)` and a crash report use) with every hidden property and the whole cause
 * chain, `JSON.stringify`, `String` and the stack.
 */
export function expectNoSecrets(err: unknown, secrets: string[]): void {
  const views = [
    inspect(err, { depth: Infinity, showHidden: true }),
    JSON.stringify(err),
    String(err),
    err instanceof Error ? (err.stack ?? "") : "",
  ];
  for (const view of views) for (const secret of secrets) expect(view).not.toContain(secret);
}

/** The `AuthError` a promise rejects with (the test fails if it resolves or rejects with anything else). */
export async function authErrorOf(p: Promise<unknown>): Promise<AuthError> {
  const e = await p.then(
    () => undefined,
    (x: unknown) => x,
  );
  if (!(e instanceof AuthError))
    throw new Error(
      `expected an AuthError, got ${e === undefined ? "a resolved promise" : e instanceof Error ? e.message : JSON.stringify(e)}`,
    );
  return e;
}

/**
 * `auth headers` refuses unless Claude Code names the MCP server it is for, so the cases that run
 * it alongside `token` and `env` name `HOST`'s, as Claude Code would for that Galaxy.
 */
export function asHelperFor(h: Harness): Harness {
  h.deps.env.CLAUDE_CODE_MCP_SERVER_URL ??= `${HOST}/api/mcp`;
  return h;
}
