/**
 * The seams between the parts of `auth`: where a login is kept, how one is obtained
 * from Galaxy, and what the commands are given to do their work.
 *
 * Every command takes an `AuthDeps` rather than reaching for the filesystem, the
 * network, the clock or the terminal itself, so each one can be tested with fakes and
 * the real implementations are wired together in one place (`deps.ts`).
 */
import type { Debug } from "./debug";

/** The OAuth client id this CLI presents. Galaxy registers it as a public client (no secret). */
export const CLIENT_ID = "galaxy-cli";

/**
 * A Galaxy's base URL in the form logins are keyed by: scheme, host, port and path
 * prefix, without a trailing slash or query (`https://usegalaxy.org`,
 * `https://example.org/galaxy`). Produced by `normalizeBaseUrl`; never compared raw.
 *
 * The brand is there so the compiler refuses a plain string where a key is wanted: a URL that
 * skipped normalisation (`https://X/api/`) would otherwise become a second login for the same
 * Galaxy, or miss the one that exists.
 */
export type BaseUrl = string & { readonly __brand: "BaseUrl" };

/**
 * Where a token is kept. `file` is the plaintext fallback, readable only by the owner: gh falls
 * back to its `hosts.yml` the same way, and like gh's `--insecure-storage` it can also be chosen.
 */
export type StorageKind = "keyring" | "file";

/** How a token was obtained, which decides whether `logout` can revoke it on the server. */
type LoginMethod = "device" | "pasted";

/** One login to one Galaxy, as stored. */
export interface StoredLogin {
  baseUrl: BaseUrl;
  /** Galaxy username from `/api/users/current`, at login time. */
  username: string;
  email?: string;
  token: string;
  method: LoginMethod;
  /** Scopes the server granted (empty for a pasted API key, which carries the user's full power). */
  scopes: string[];
  /** ISO 8601, or null when the server gave no expiry (always null for a pasted API key). */
  expiresAt: string | null;
  /** ISO 8601. */
  obtainedAt: string;
}

/** A stored login without its secret, safe to print or list. */
export type LoginSummary = Omit<StoredLogin, "token"> & { storage: StorageKind };

export interface PutResult {
  storage: StorageKind;
  /**
   * Set when the keyring could not be used and the token went to the file instead, or when an
   * earlier token could not be removed from the keyring and may remain there.
   */
  warning?: string;
  /**
   * Set when the keyring could not be used and the token went to the file instead, so `warning`
   * has already said where the new token is. A warning without it is about something else (an
   * earlier token left in the keyring) and says nothing of where the new one went.
   */
  fellBack?: true;
  /**
   * The device login this one replaced. No record points at its token any more, so the caller is the
   * last that can revoke it. `token` is missing when it could not be read.
   */
  replaced?: LoginSummary & { token?: string };
}

export interface PutOptions {
  insecureStorage?: boolean;
  requireKeyring?: boolean;
  signal?: AbortSignal;
  /** Told what a cancelled `put` could not put right, as its error is only the cancel. */
  onLeftover?: (note: string) => void;
}

export interface CredentialStore {
  /**
   * The login for this Galaxy, or null if there is no record of one. A record whose token
   * cannot be fetched (the keyring is down, or has lost the secret) rejects instead of
   * returning null: that is a login we cannot use, not "no login", and callers must not read
   * it as a clean slate.
   */
  get(baseUrl: BaseUrl): Promise<(StoredLogin & { storage: StorageKind }) | null>;
  /**
   * Store or replace the login for `login.baseUrl`. `insecureStorage` skips the keyring.
   * `requireKeyring` forbids the plaintext fallback: with no working keyring, nothing is
   * stored and the call rejects with `AuthError("denied")`. It is set for admin tokens, which
   * carry full, unscoped admin power (see `WhoAmI`), so a plaintext copy has to be asked for by
   * name with `insecureStorage` and never arrives by fallback.
   */
  put(login: StoredLogin, opts?: PutOptions): Promise<PutResult>;
  /**
   * Reject now with what `put` would reject with for this Galaxy for a reason that exists before
   * any token does: a `hosts.yml` that cannot be read or used, a login a newer gxy wrote, or a
   * keyring login that GXY_NO_KEYRING stops being replaced. Changes nothing and reads no token. A
   * flow that mints a token (the device flow) asks first, so it does not issue one that it
   * already knows cannot be kept.
   */
  preflight(baseUrl: BaseUrl): Promise<void>;
  /** Remove the login for this Galaxy from every place it is kept. Returns false if there was none. */
  delete(baseUrl: BaseUrl): Promise<boolean>;
  /** Every stored login, without tokens, sorted by base URL. */
  list(): Promise<LoginSummary[]>;
}

/** What the server returned when the user approved. */
export interface TokenGrant {
  accessToken: string;
  /** Seconds, as sent; absent when the server gave no expiry. */
  expiresIn?: number;
  /** Granted scopes (the token response's `scope`, split on spaces); may be fewer than requested. */
  scopes: string[];
}

/**
 * Something that happened during the wait for approval, which a person should be told. The wait
 * reports it and never prints: what to say, and where, is the command's.
 *
 * `retry` is one failed poll that will be tried again after `delayMs`; `attempt` of `max` failures
 * in a row are allowed before the wait gives up. `recovered` is the first answer after one or more
 * of those. `slow_down` is the server asking for fewer polls; `intervalMs` is the new interval.
 */
export type PollEvent =
  | {
      kind: "retry";
      /** What went wrong, which decides the wording: an HTTP status, no answer in `limitMs`, or no connection. */
      why:
        | { type: "status"; status: number }
        | { type: "timeout"; limitMs: number }
        | { type: "network"; detail: string };
      delayMs: number;
      attempt: number;
      max: number;
    }
  | { kind: "recovered" }
  | { kind: "slow_down"; intervalMs: number };

/**
 * Hooks for the requests an `AuthServer` or `whoami` makes. `onSlowRequest` is called once for each
 * request that has not answered after a few seconds, with the time the request gets in all (the
 * limit after which it fails), so the person is told gxy is still waiting and for how long.
 */
export interface RequestHooks {
  onSlowRequest?: (limitMs: number) => void;
}

/** A device login in progress: what to show the user, and the wait for their approval. */
export interface PendingDeviceLogin {
  userCode: string;
  verificationUri: string;
  /** When the code stops working. */
  expiresAt: Date;
  /**
   * Poll the token endpoint until the user approves, denies or the code expires,
   * honouring `interval` and `slow_down`. Rejects with an `AuthError`. `onEvent` hears what a
   * person should be told along the way (`PollEvent`).
   */
  waitForApproval(signal?: AbortSignal, onEvent?: (event: PollEvent) => void): Promise<TokenGrant>;
}

/** A Galaxy that issues tokens through the device flow (found by RFC 8414 discovery). */
export interface AuthServer {
  readonly issuer: string;
  /** False when the metadata lists no device endpoint (the instance has the device flow off). */
  readonly supportsDeviceFlow: boolean;
  /** False when the metadata lists no revocation endpoint. */
  readonly supportsRevocation: boolean;
  /** `signal` cancels the code request only; `waitForApproval` takes its own. */
  startDeviceLogin(scopes?: string[], signal?: AbortSignal): Promise<PendingDeviceLogin>;
  /**
   * RFC 7009. Resolves when the server accepted the request. `signal` is the caller's own limit on
   * this call (see `withDeadline`): the signal that cancelled a login must not be passed here, or
   * the token it minted could not be taken back.
   */
  revoke(token: string, signal?: AbortSignal): Promise<void>;
}

/**
 * Why an auth command failed. `exitCodeForAuthError` (`exit.ts`) turns each into a sysexits.h
 * code: `usage` and `ambiguous_host` are 64 (EX_USAGE: the command line is wrong or does not
 * say enough), `store` is 65 (EX_DATAERR: the credential file cannot be used as it is), `network`
 * is 69 (EX_UNAVAILABLE), `unsupported`, `protocol` and `insecure` are 76 (EX_PROTOCOL: the address,
 * or what its server supplied, is not something this can use; plain http is 76 too, though the
 * person typed it, see `exitCodeForAuthError`), `not_logged_in`, `denied` and `expired` are 77
 * (EX_NOPERM: there is no permission to do this), and `leftover` is 1 (the command ran, but not
 * everything was removed).
 */
export type AuthErrorKind =
  /**
   * The Galaxy publishes no OAuth metadata, has the device flow switched off, or has no
   * revocation endpoint.
   */
  | "unsupported"
  /**
   * What `CombinedStore.delete` throws when the login record is gone but the keyring would not
   * confirm the secret is: it may remain there. `logout` reports it and exits 1.
   */
  | "leftover"
  /**
   * Two unrelated sources share this kind, and both are exit 77 on purpose: `put` refused to keep
   * an admin token in the plaintext file (`requireKeyring`), or the person said no on the approval
   * page. Callers must not use it to tell them apart.
   */
  | "denied"
  /** The user code expired before anyone approved it. */
  | "expired"
  /** No stored login for this Galaxy, or it has expired, or Galaxy rejected the token. */
  | "not_logged_in"
  /** Several stored logins and no way to tell which Galaxy was meant. */
  | "ambiguous_host"
  /** Plain http to a host other than loopback, or an issuer, endpoint or approval page that is not this Galaxy's. */
  | "insecure"
  /**
   * `hosts.yml` cannot be used as it is, and nothing was changed: it is corrupt, a symlink,
   * another user's, writable by others, one the file system will not let us read or write, or the
   * login asked for was written by a newer gxy. The
   * message says which, and what to do about it.
   */
  | "store"
  /** The server answered, but not as the RFCs say it should. */
  | "protocol"
  /** The server could not be reached. */
  | "network"
  /** A flag or argument the user can fix. */
  | "usage";

export class AuthError extends Error {
  constructor(
    readonly kind: AuthErrorKind,
    message: string,
    options?: { cause?: unknown },
  ) {
    super(message, options);
    this.name = "AuthError";
  }
}

/** A place a login is kept: the system keyring (the token) and `hosts.yml` (the record). */
export type StoreLocation = "keyring" | "file";

/**
 * Says on `e` what `CombinedStore.delete` had already removed when it threw, so `logout` can
 * report that without reading the message. Returns `e`, to be thrown.
 */
export function withRemoved<E>(e: E, removed: readonly StoreLocation[]): E {
  if (e instanceof Error) Object.assign(e, { removed });
  return e;
}

/** What `withRemoved` recorded on `e`; empty when it recorded nothing (nothing was removed). */
export function removedBy(e: unknown): readonly StoreLocation[] {
  const r = e instanceof Error ? (e as { removed?: unknown }).removed : undefined;
  return Array.isArray(r) ? (r as StoreLocation[]) : [];
}

/**
 * What `waitForApproval` throws when the server issued a token this client refused (a response it
 * cannot use). The tokens were revoked, or the message says to revoke them by hand (a response
 * with no access token has none to take back), so a caller
 * that is cancelled still has to show it: the person is told something they must act on. The kind
 * is always `protocol`. It never carries the token, and never a cause.
 */
export class RefusedTokenError extends AuthError {
  constructor(message: string) {
    super("protocol", message);
    this.name = "RefusedTokenError";
  }
}

/** The user Galaxy says a token belongs to. */
export interface WhoAmI {
  username: string;
  email?: string;
  /** Galaxy's `is_admin`. An admin's token carries full, unscoped admin power until scopes exist. */
  isAdmin?: boolean;
}

interface AuthIo {
  stdin: NodeJS.ReadableStream;
  /** Machine-readable output only: a token, a JSON object. */
  stdout: { write(s: string): void };
  /**
   * Everything meant for a person. `isTTY` is set on a terminal, where a status line can be redrawn
   * and long lines are wrapped to `columns`.
   */
  stderr: { write(s: string): void; isTTY?: boolean; columns?: number };
  /** stdin and stderr are both terminals, so it is safe to prompt. */
  interactive: boolean;
}

/** Where an operation takes its key from: `--api-key`, `--profile`, `GALAXY_API_KEY`, a stored login, `.env`. */
export type KeySourceId = "flag" | "profile" | "env" | "stored" | "dotenv";

export interface AuthDeps {
  store: CredentialStore;
  /**
   * RFC 8414 discovery against the Galaxy at `baseUrl`. Rejects with an `AuthError`. `signal`
   * cancels discovery only: each later call on the server takes its own. `hooks` hear the slow
   * requests of discovery and of every later call on the server it returns.
   */
  discover(baseUrl: BaseUrl, signal?: AbortSignal, hooks?: RequestHooks): Promise<AuthServer>;
  /**
   * Check, with no credentials, that `baseUrl` answers as a Galaxy (`GET /api/version`). Rejects with
   * an `AuthError` that says why it does not; for a 5xx, with the server's own message.
   */
  probe(baseUrl: BaseUrl, signal?: AbortSignal, hooks?: RequestHooks): Promise<void>;
  /**
   * Ask Galaxy whose token this is (`GET /api/users/current` through galaxy-ops' `get_user`).
   * Rejects with `AuthError("not_logged_in")` when Galaxy refuses the token or answers with
   * the anonymous user (no username), which is what it does for a session without a valid key.
   */
  whoami(
    baseUrl: BaseUrl,
    token: string,
    signal?: AbortSignal,
    hooks?: RequestHooks,
  ): Promise<WhoAmI>;
  /**
   * Which Galaxy a command means: `--host`/`--url`, the `--profile` URL, `GALAXY_URL` (env, then
   * `.env`), then the only stored login (see `pickHost`). With `purpose: "login"` only the
   * flag and `GALAXY_URL` in the environment count: never `.env` or a profile, so a repository
   * cannot choose where a key goes, and never a stored login, so a new key cannot go to the
   * Galaxy of an old one. Rejects with `AuthError("ambiguous_host")` listing the stored hosts when
   * several are stored and none was named, and `AuthError("usage")` when none is stored (for
   * login, whenever nothing names a Galaxy).
   */
  resolveHost(explicit?: string, purpose?: "login"): Promise<BaseUrl>;
  /**
   * Throws `AuthError("usage")` when `--profile` names a profile that is not in `~/.planemo.yml`.
   * For a command that can run without resolving a host (`status` lists every login), so it
   * does not report on a profile that does not exist. Absent means there is no profile to check.
   */
  checkProfile?(): void;
  /**
   * The Galaxy named by `.env` (`GALAXY_URL`), which `login` ignores by design; lets it say so
   * when that differs from the host it uses. Absent means none.
   */
  ignoredLoginHost?(): { source: "dotenv"; url: string } | undefined;
  /**
   * Which source an operation run now would take its key from for this Galaxy (`config.ts`'s
   * order, with the flags and environment of this run), with the text to show for it. `id` is
   * null when the operation would go to another Galaxy or would not run, and the label says so.
   * `stored` is every stored login's base URL.
   */
  keySourceFor(
    baseUrl: BaseUrl,
    login: StoredLogin | undefined,
    stored: readonly BaseUrl[],
  ): { id: KeySourceId | null; label: string };
  /** Open a URL in the user's browser. Resolves false when there is no browser to open. */
  openBrowser(url: string): Promise<boolean>;
  /** Whether `openBrowser` has any chance (a display exists). */
  canOpenBrowser(): boolean;
  now: () => Date;
  env: Record<string, string | undefined>;
  /** The `GXY_DEBUG` trace (debug.ts). Absent means off, as in the tests' fakes. */
  debug?: Debug;
  io: AuthIo;
  /**
   * The global `--format` (table, json or text), read when the command runs. `json` makes the
   * commands that have a result print it as one JSON object on stdout; everything for a person
   * stays on stderr, as it is without it.
   */
  format?: string;
  /** The name the user typed (`gxy` or `galaxy-cli`), for messages like "run gxy auth login". */
  commandName: string;
}
