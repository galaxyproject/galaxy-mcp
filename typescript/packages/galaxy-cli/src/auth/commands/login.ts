import { homedir } from "node:os";
import { createInterface } from "node:readline";
import { normalizeBaseUrl } from "../base-url";
import { InputCancelled, isRawCapable, readPiped, readSecret } from "../stdin";
import {
  AuthError,
  type AuthDeps,
  type AuthServer,
  type BaseUrl,
  type PutResult,
  type PollEvent,
  RefusedTokenError,
  type RequestHooks,
  type StoredLogin,
  type TokenGrant,
  type WhoAmI,
} from "../types";
import { fail, hostOf, revokeAt, sanitize, wantsJson } from "./common";
import { untilAborted, withDeadline } from "../abort";
import { checkExpiry, formatExpiry } from "../expiry";
import { show } from "../file-store";
import { answeredStatus, markAnswered, wasAnswered } from "../network";
import { configDir, fileAccessPhrase } from "../paths";
import { NoLoginHostError } from "../host";
import { colourEnabled, paintMarks } from "../marks";
import {
  approvalWait,
  canRedraw,
  createStatusLine,
  nextStamp,
  type StatusLine,
} from "../status-line";
import { trustedVerificationUri } from "../verification-uri";
import { wrapLines } from "../wrap";

export interface LoginOptions {
  host?: string;
  scopes?: string[];
  /** `--no-browser` sets this false. */
  browser?: boolean;
  withToken?: boolean;
  insecureStorage?: boolean;
  /** Aborted on Ctrl-C by the caller (commands don't touch process signals). */
  signal?: AbortSignal;
  /** The global `--quiet`: drops this command's own warnings, for a wrapper that fails on stderr output. */
  quiet?: boolean;
}

/** Same Galaxy, however the URL was written; an unparsable one never matches. */
function sameGalaxy(a: string, b: string): boolean {
  try {
    return normalizeBaseUrl(a) === b;
  } catch {
    return false;
  }
}

/**
 * An ignored URL as it is safe to print: scheme, host and path only, so no `user:password@`, query
 * or fragment, and no control characters, since `.env` and a profile come from a directory or
 * file the person may not have written. Text that is not a URL is shown cleaned and cut short.
 */
function safeUrl(raw: string): string {
  try {
    const u = new URL(raw);
    return show(`${u.protocol}//${hostOf(raw)}`);
  } catch {
    return show(raw);
  }
}

/** 128 + SIGINT, which is what a shell reports for a process that Ctrl-C ended. */
const EX_INTERRUPTED = 130;

/**
 * Lines from stdin, one at a time; readline buffers what arrives between reads. `arrivedAt()` is the
 * `nextStamp()` taken when the line `next` last returned was read from stdin, which can be long
 * before it was asked for.
 */
function lineReader(stdin: NodeJS.ReadableStream) {
  const rl = createInterface({ input: stdin, terminal: false });
  const lines = rl[Symbol.asyncIterator]();
  // One stamp per line, in the order the iterator hands the lines out.
  const stamps: number[] = [];
  let last = 0;
  rl.on("line", () => stamps.push(nextStamp()));
  return {
    async next(): Promise<string | null> {
      const r = await lines.next();
      if (r.done) return null;
      last = stamps.shift() ?? nextStamp();
      return r.value;
    },
    arrivedAt: () => last,
    close: () => {
      rl.close();
    },
  };
}

/** Printed before the token is stored, so it shows even when storing is refused. */
function adminWarning(baseUrl: string, who: WhoAmI): string | undefined {
  return who.isAdmin
    ? `! This token carries full admin rights on ${baseUrl}. Treat it like a password.`
    : undefined;
}

/** Warnings a person should see after a fresh login is stored (the admin one came earlier). */
function tokenWarnings(expiresAt: string | null): string[] {
  return expiresAt === null
    ? ["! This token has no expiry: it works until you revoke it in Galaxy's user preferences."]
    : [];
}

/**
 * One wording and hint for every way a Galaxy can lack device login: 76 (EX_PROTOCOL), the code
 * for a server that does not speak what we need, and `--with-token` as the way in meanwhile.
 *
 * It is what a person on Galaxy 26.1 sees today, which publishes no OAuth metadata, and will
 * keep seeing until the device flow ships (galaxyproject/galaxy#23645).
 */
function noDeviceLogin(deps: AuthDeps, baseUrl: string, why: string): AuthError {
  return new AuthError(
    "unsupported",
    `${baseUrl} does not offer device login yet (${why}). Paste an API key instead: ${deps.commandName} auth login --host ${baseUrl} --with-token`,
  );
}

/**
 * The line that says where the token went. When the fallback warning has already said (the keyring
 * could not be used and the token is in a file), it only confirms the token and its expiry.
 */
function storedMessage(
  storage: "keyring" | "file",
  expiresAt: string | null,
  dir: string,
  warned: boolean,
): string {
  const expiry = `(${expiresAt ? `expires ${formatExpiry(expiresAt)}` : "no expiry"})`;
  if (warned) return `✓ Token stored ${expiry}`;
  const where = storage === "keyring" ? "the system keyring" : `a file ${fileAccessPhrase(dir)}`;
  return `✓ Token stored in ${where} ${expiry}`;
}

/** The seconds a wait is told to the person in: whole, and never less than one. */
const seconds = (ms: number): number => Math.max(1, Math.ceil(ms / 1000));

/** What a person is told about one thing that happened during the wait for approval. */
function describePollEvent(event: PollEvent, baseUrl: string): string {
  switch (event.kind) {
    case "slow_down":
      return `Galaxy asked gxy to poll less often; now checking every ${seconds(event.intervalMs)} s.`;
    case "recovered":
      return `✓ ${baseUrl} is answering again.`;
    case "retry": {
      const again = `trying again in ${seconds(event.delayMs)} s (${event.attempt} of ${event.max}).`;
      switch (event.why.type) {
        case "status":
          return `! ${baseUrl} answered ${event.why.status}; ${again}`;
        case "timeout":
          return `! ${baseUrl} did not answer within ${seconds(event.why.limitMs)} s; ${again}`;
        case "network":
          return `! Could not reach ${baseUrl} (${sanitize(event.why.detail)}); ${again}`;
      }
    }
  }
}

/**
 * Take back a token the server issued but that cannot be kept, and say what happened either
 * way: the person may have to revoke it by hand. Returns whether it already said "Cancelled", so
 * the caller does not say it twice.
 *
 * `cancelled` is a Ctrl-C that landed after the token was issued. The revocation is its own
 * bounded call (`withDeadline`), not the login's signal, which is already aborted at that point:
 * sharing it would fail the revoke before it started and leave the token valid.
 */
async function revokeAfterFailure(
  server: AuthServer,
  token: string,
  baseUrl: string,
  err: (s: string) => void,
  cancelled: boolean,
): Promise<boolean> {
  if (!server.supportsRevocation) {
    err(
      cancelled
        ? `! Cancelled, but ${baseUrl} had already issued a token, and it cannot be revoked from here. Revoke it in Galaxy's user preferences.`
        : `! ${baseUrl} issued a token that could not be kept, and it cannot be revoked from here. Revoke it in Galaxy's user preferences.`,
    );
    return cancelled;
  }
  try {
    await withDeadline((signal) => server.revoke(token, signal));
    err(
      cancelled
        ? `Cancelled; the token ${baseUrl} had issued was revoked.`
        : `! The token ${baseUrl} issued could not be kept, so it was revoked.`,
    );
  } catch {
    err(
      cancelled
        ? `! Cancelled, but ${baseUrl} had issued a token and revoking it failed. Revoke it in Galaxy's user preferences.`
        : `! ${baseUrl} issued a token that could not be kept, and revoking it failed. Revoke it in Galaxy's user preferences.`,
    );
  }
  return cancelled;
}

/** What the two ways of logging in share: the host, and what they print and where. */
interface LoginContext {
  deps: AuthDeps;
  opts: LoginOptions;
  signal: AbortSignal;
  baseUrl: BaseUrl;
  /** Prints a line to stderr, round a live status line if there is one. */
  err: (s: string) => void;
  /** Where a slow request is reported. */
  hooks: RequestHooks;
  session: LoginSession;
  status: StatusLine;
}

/** State the front and the device flow hand to each other, and the cancel handling reads. */
interface LoginSession {
  reader?: ReturnType<typeof lineReader>;
  /** Set when the revocation after a cancel has already printed "Cancelled". */
  cancelled: boolean;
  /** True while the "Galaxy URL" prompt is on screen without its newline. */
  promptOpen: boolean;
}

/**
 * Keep a verified login, for both ways of logging in, so the rules for what may be stored where
 * cannot differ between them.
 *
 * Last check before the write. The write itself can be interrupted too (a keyring unlock prompt
 * can last a minute), so the signal goes to `put`, which cancels rather than falling back to the
 * plaintext file. An admin token is unscoped, so it is kept in the keyring or not at all: with no
 * keyring, login refuses unless `--insecure-storage` says a plaintext file is acceptable.
 */
async function storeLogin(
  { deps, signal, baseUrl, err }: LoginContext,
  opts: LoginOptions,
  who: WhoAmI,
  login: StoredLogin,
): Promise<PutResult> {
  signal.throwIfAborted();
  const adminWarn = adminWarning(baseUrl, who);
  if (adminWarn)
    deps.io.stderr.write(
      `${paintMarks(wrapLines(adminWarn, deps.io.stderr), colourEnabled(deps.io.stderr, deps.env))}\n`,
    );
  return deps.store.put(login, {
    insecureStorage: opts.insecureStorage,
    ...(who.isAdmin ? { requireKeyring: true } : {}),
    signal,
    onLeftover: (note) => {
      err(`! ${note}.`);
    },
  });
}

/** What a person is told once the login is kept. */
function reportLogin(
  err: (s: string) => void,
  baseUrl: string,
  who: WhoAmI,
  put: PutResult,
  expiresAt: string | null,
  dir: string,
): void {
  if (put.warning) err(`! ${put.warning}`);
  err(`✓ Logged in to ${baseUrl} as ${sanitize(who.username)}`);
  // Only the keyring fallback's warning says where the new token went; the warning about an earlier
  // token that could not be removed does not, so the line still has to.
  err(storedMessage(put.storage, expiresAt, dir, put.fellBack === true));
  for (const w of tokenWarnings(expiresAt)) err(w);
}

/**
 * Logging in again replaces the record of the earlier login, and after that `logout` cannot find its
 * token: take it back here, as `logout` would have (a device login's only, and not one that has
 * expired). Done once the new login is kept, so a login that fails leaves the earlier one working. It
 * never fails the login: what could not be revoked is said, and so is how long it stays valid. Returns
 * the exit code: 130 for a Ctrl-C during the wait, as for `logout`, though the new login is kept.
 */
async function revokeReplaced(
  ctx: LoginContext,
  put: PutResult,
  token: string,
  server?: AuthServer,
): Promise<number> {
  const { deps, signal, baseUrl, err } = ctx;
  const old = put.replaced;
  if (!old || old.token === token) return 0;
  const expiry = checkExpiry(old.expiresAt, deps.now());
  if (expiry.state === "expired" && expiry.at.getTime() <= deps.now().getTime()) return 0;
  let problem: string | null;
  // "may": a server that was asked and did not say so can have revoked it all the same.
  let stays = "stays";
  if (old.token === undefined) problem = "it could not be read";
  else {
    try {
      const revoking = revokeAt(deps, baseUrl, old.token, { server, cancel: signal });
      problem = await untilAborted(revoking, signal);
    } catch (e) {
      stays = "may stay";
      problem = signal.aborted
        ? "interrupted"
        : sanitize(e instanceof Error ? e.message : String(e)).replace(/\.+$/, "");
    }
  }
  if (problem === null) {
    err("✓ Revoked the token of your earlier login");
    return 0;
  }
  const until = old.expiresAt
    ? `until it expires (${formatExpiry(old.expiresAt)})`
    : "until it is revoked in Galaxy";
  err(
    `! Could not revoke the token of your earlier login (${problem}). It ${stays} valid ${until}.`,
  );
  return signal.aborted ? EX_INTERRUPTED : 0;
}

/**
 * With `--format json`, the result of a login as one object on stdout, in the field names `status
 * --json` uses. Never the token. Everything for the person (the code, the waits, the lines above)
 * is still on stderr: the format changes what a script can read, not what a person is told.
 */
function printLoginJson(
  deps: AuthDeps,
  baseUrl: string,
  who: WhoAmI,
  put: PutResult,
  login: StoredLogin,
): void {
  if (!wantsJson(deps)) return;
  deps.io.stdout.write(
    `${JSON.stringify({
      base_url: baseUrl,
      username: sanitize(who.username),
      is_admin: who.isAdmin ?? null,
      storage: put.storage,
      method: login.method,
      scopes: login.scopes.map((s) => sanitize(s)),
      expires_at: login.expiresAt,
    })}\n`,
  );
}

/** A key pasted on stdin, or typed at a terminal (without echo, so it stays off the screen and out of scrollback). */
async function loginWithToken(ctx: LoginContext): Promise<number> {
  const { deps, opts, signal, baseUrl, err, hooks } = ctx;
  const pipeIn = `printf %s "$KEY" | ${deps.commandName} auth login --host ${baseUrl} --with-token`;
  let typed: string;
  // Whether to prompt follows stdin alone: a terminal on stdin is read in cooked mode, which
  // echoes the key and waits for Ctrl-D, whatever stderr is. The prompt goes to stderr, so when
  // that is redirected (`2>log`, `| tee`) there is nowhere to show it, and the key is refused
  // rather than asked for blind.
  const terminal = isRawCapable(deps.io.stdin) ? deps.io.stdin : undefined;
  const atTerminal = terminal !== undefined;
  if (terminal && !deps.io.interactive)
    throw new AuthError(
      "usage",
      `stdin is a terminal but stderr is not, so there is nowhere to show the key prompt. Pipe the key in: ${pipeIn}`,
    );
  if (terminal) {
    deps.io.stderr.write("Paste your Galaxy API key: ");
    typed = await readSecret(terminal, signal);
    deps.io.stderr.write("\n");
  } else {
    typed = await readPiped(deps.io.stdin, signal);
  }
  const raw = typed.trim();
  if (!raw)
    throw new AuthError(
      "usage",
      atTerminal
        ? `No API key entered. Paste it at the prompt, or pipe it in: ${pipeIn}`
        : `No API key on stdin. Pipe it in: ${pipeIn}`,
    );
  if (/[\r\n]/.test(raw))
    throw new AuthError("usage", "Expected a single-line API key on stdin, got several lines.");
  let who: WhoAmI;
  try {
    who = await untilAborted(deps.whoami(baseUrl, raw, signal, hooks), signal);
  } catch (e) {
    // Whoami cannot tell a pasted key from a login token, so the words that fit a key are ours.
    if (e instanceof AuthError && e.kind === "not_logged_in")
      throw new AuthError(
        "not_logged_in",
        `${baseUrl} did not accept the API key: it may be invalid, replaced by a newer key, expired, or belong to a deactivated account. Get a current key in Galaxy under User → Preferences → Manage API Key.`,
        { cause: e },
      );
    throw e;
  }
  const login: StoredLogin = {
    baseUrl,
    username: who.username,
    ...(who.email ? { email: who.email } : {}),
    token: raw,
    method: "pasted",
    scopes: [],
    expiresAt: null,
    obtainedAt: deps.now().toISOString(),
  };
  const put = await storeLogin(ctx, opts, who, login);
  reportLogin(err, baseUrl, who, put, null, configDir(deps.env, homedir()));
  const code = await revokeReplaced(ctx, put, raw);
  printLoginJson(deps, baseUrl, who, put, login);
  return code;
}

/**
 * After a 5xx for the metadata: throw if all of Galaxy is down and not only that path. A pasted key
 * would not work either, so the person is told that, with what the server says about it, and not to
 * paste one. Anything else the check finds leaves the metadata failure to be reported.
 */
async function refuseIfDown({ deps, signal, baseUrl, hooks }: LoginContext): Promise<void> {
  try {
    await untilAborted(deps.probe(baseUrl, signal, hooks), signal);
  } catch (e) {
    if (signal.aborted || (e instanceof AuthError && (answeredStatus(e) ?? 0) >= 500)) throw e;
  }
}

/** The device flow (RFC 8628). */
async function loginWithDeviceFlow(ctx: LoginContext): Promise<number> {
  const { deps, opts, signal, baseUrl, err, session, status, hooks } = ctx;
  const keyHint = `${deps.commandName} auth login --host ${baseUrl} --with-token`;
  // This flow issues a token before it can store one, so what would stop it being stored is
  // found first: a login a newer gxy wrote for this Galaxy, a `hosts.yml` that cannot be read, a
  // keyring login that GXY_NO_KEYRING stops being replaced. Otherwise a token would be issued and
  // revoked straight away, and left valid if the revocation failed.
  await untilAborted(deps.store.preflight(baseUrl), signal);
  let server: AuthServer;
  try {
    server = await untilAborted(deps.discover(baseUrl, signal, hooks), signal);
  } catch (e) {
    // Discovery says "unsupported" only when there is no usable metadata (404, not JSON), which
    // is what Galaxy 26.1 gives; `noDeviceLogin` points at `--with-token`.
    if (e instanceof AuthError && e.kind === "unsupported")
      throw noDeviceLogin(deps, baseUrl, "it publishes no OAuth metadata");
    // A Galaxy whose proxy answers 5xx for the metadata path (usegalaxy.eu) is unreachable and
    // stays 69, but a person who cannot get past it can still paste a key, as for `unsupported`.
    // Only when the server answered with a 5xx: after a DNS failure or a refused connection
    // `--with-token` would fail the same way, and a 429 is rate limiting, not a missing feature.
    // `markAnswered` carries over, so no proxy hint is added.
    if (
      e instanceof AuthError &&
      e.kind === "network" &&
      wasAnswered(e) &&
      (answeredStatus(e) ?? 0) >= 500
    ) {
      await refuseIfDown(ctx);
      throw markAnswered(
        new AuthError(
          "network",
          `${e.message}\nIf it doesn't offer device login yet, paste an API key instead: ${keyHint}`,
          { cause: e },
        ),
        answeredStatus(e),
      );
    }
    throw e;
  }
  if (!server.supportsDeviceFlow)
    throw noDeviceLogin(deps, baseUrl, "it may be switched off by its admins");
  const scopes = opts.scopes ?? [];
  // A cancel during discovery must not create a code on the server.
  signal.throwIfAborted();
  const pending = await untilAborted(
    server.startDeviceLogin(scopes.length ? scopes : undefined, signal),
    signal,
  );

  // `startDeviceLogin` checks this too; this is defence in depth, for any other `AuthServer`.
  // The normalised URL is what is printed and opened: the raw string can hold a tab or newline
  // that parsing drops.
  const verificationUri = trustedVerificationUri(pending.verificationUri, baseUrl);
  if (verificationUri === undefined) {
    throw new AuthError(
      "protocol",
      `${baseUrl} asked for the code to be entered at ${sanitize(pending.verificationUri)}, which is not an https page on it. ` +
        `That could send you to another site, so the login was stopped. Paste an API key instead: ${keyHint}`,
    );
  }

  err(`  Scopes  ${scopes.length ? sanitize(scopes.join(" ")) : "server default"}`);
  err("");
  // RFC 8628 §5.4 (remote phishing): a person can be talked into approving a code they never
  // started, so the terminal that did start one says to approve only that. Only the user code is
  // printed; the device code never leaves `waitForApproval`.
  err("! Only approve this code if you ran this command yourself.");
  err(`  One-time code: ${sanitize(pending.userCode)}`);
  err(`  Enter it at ${sanitize(verificationUri)}`);

  // As `gh auth login` does: offer on a terminal and wait for Enter, and print the URL and nothing
  // more when not interactive, so a script or an agent never has a browser opened for it.
  // An object read through a function, so the type checker does not narrow the flag as constant:
  // the async reader below sees it change after `waitForApproval` settles.
  const offer = { open: true };
  const offerOver = (): boolean => !offer.open || signal.aborted;
  const canOpen = opts.browser !== false && deps.io.interactive && deps.canOpenBrowser();
  if (canOpen) {
    err("Press Enter to open that page in your browser…");
    session.reader ??= lineReader(deps.io.stdin);
    // Polling starts at once: approving on another device must not wait for Enter.
    const reader = session.reader;
    void (async () => {
      // A failed read of stdin or a browser that would not start only ends the offer, as it does
      // for `gh auth login`: the code is on screen and polling goes on. Left uncaught, it would
      // be an unhandled rejection that ends the process after approval, before the revoke.
      let line: string | null;
      try {
        line = await reader.next();
      } catch {
        if (offer.open) err("! Could not read from the terminal. Open the page yourself.");
        return;
      }
      // The offer ends once approval settles: the code is spent, and Enter pressed while whoami
      // or the keyring runs (a keyring unlock prompt can last a minute) must not open its page.
      if (line === null || offerOver()) return;
      // On a terminal the Enter was echoed under the countdown, which now shows twice (unless it
      // was typed before the countdown began).
      status.lineEchoed(reader.arrivedAt());
      let opened = false;
      try {
        opened = await deps.openBrowser(verificationUri);
      } catch {
        // Reported below, as for a browser that says it did not open.
      }
      // Nothing is printed once the offer is over: this can finish after the login has.
      if (!opened && !offerOver()) err("! Could not open a browser. Open the page yourself.");
    })();
  }
  const countdown = approvalWait(status, pending.expiresAt, deps.now);
  let grant: TokenGrant;
  try {
    grant = await pending.waitForApproval(signal, (event) => {
      err(describePollEvent(event, baseUrl));
    });
    countdown.stop();
    offer.open = false;
  } catch (e) {
    // First, so the line it draws is gone before anything is printed in its place.
    countdown.stop();
    offer.open = false;
    // A cancel is otherwise only "Cancelled." (the caller's catch). But a `RefusedTokenError` from
    // the wait while the signal is aborted means the server issued a token that was refused, and
    // what became of it (revoked, or still valid and to be revoked by hand) is something the
    // person must see even though they cancelled. Any other `AuthError` is not worth printing.
    if (e instanceof RefusedTokenError) {
      // Only the command knows what to type instead, so the way round is added here.
      const refused = new RefusedTokenError(
        `${e.message} This is a problem on the server's side; you can log in with an API key instead: ${keyHint}`,
      );
      if (signal.aborted) err(sanitize(refused.message, { keepNewlines: true }));
      throw refused;
    }
    throw e;
  } finally {
    countdown.stop();
  }
  // The token is here. Checking it and keeping it can take a while (a keyring waiting to be
  // unlocked), and the person should know the approval worked.
  err("✓ Approved.");

  // The server has issued a token. If it cannot be checked or kept, nothing local points at
  // it, so it would stay valid (an admin's too) until it expires: take it back.
  let who: WhoAmI;
  let put: PutResult;
  let stored: StoredLogin;
  let expiresAt: string | null;
  try {
    who = await untilAborted(deps.whoami(baseUrl, grant.accessToken, signal, hooks), signal);
    const now = deps.now();
    expiresAt =
      grant.expiresIn !== undefined
        ? new Date(now.getTime() + grant.expiresIn * 1000).toISOString()
        : null;
    stored = {
      baseUrl,
      username: who.username,
      ...(who.email ? { email: who.email } : {}),
      token: grant.accessToken,
      method: "device",
      scopes: grant.scopes,
      expiresAt,
      obtainedAt: now.toISOString(),
    };
    put = await storeLogin(ctx, opts, who, stored);
  } catch (e) {
    session.cancelled = await revokeAfterFailure(
      server,
      grant.accessToken,
      baseUrl,
      err,
      signal.aborted,
    );
    // The login token that Galaxy itself just issued, and then did not accept: as for a refused
    // token, it is the server's fault, and a pasted key is the way round it.
    if (e instanceof AuthError && e.kind === "not_logged_in")
      throw new AuthError(
        "not_logged_in",
        `${baseUrl} did not accept the login token it just issued. This is a problem on the server's side; you can log in with an API key instead: ${keyHint}`,
        { cause: e },
      );
    throw e;
  }
  reportLogin(err, baseUrl, who, put, expiresAt, configDir(deps.env, homedir()));
  const code = await revokeReplaced(ctx, put, grant.accessToken, server);
  printLoginJson(deps, baseUrl, who, put, stored);
  return code;
}

/**
 * A flag that does not apply is a usage error, not a quiet no-op (as for `--profile`, register.ts):
 * a pasted key has no scopes and no approval page, so `--scopes` or `--no-browser` with
 * `--with-token` means the command is not the one the person thinks it is. Checked before anything
 * is asked, read or sent.
 */
function refuseInapplicableFlags(opts: LoginOptions, deps: AuthDeps): void {
  if (opts.withToken) {
    const flags = [
      ...(opts.scopes !== undefined ? ["--scopes"] : []),
      ...(opts.browser === false ? ["--no-browser"] : []),
    ];
    if (flags.length)
      throw new AuthError(
        "usage",
        `${flags.join(" and ")} ${flags.length > 1 ? "do" : "does"} not apply with --with-token: a pasted key has no scopes and no approval page. Drop ${flags.length > 1 ? "them" : "it"}, or drop --with-token for the device flow (${deps.commandName} auth login --host <url>).`,
      );
  }
  if (opts.scopes !== undefined && opts.scopes.length === 0)
    throw new AuthError(
      "usage",
      "--scopes needs at least one scope, such as --scopes histories:read. Leave it out to ask for the server's default.",
    );
}

/**
 * Log in by the device flow (RFC 8628), or with `--with-token` store a key from stdin.
 *
 * The Galaxy comes only from `--host` (or `--url`) or `GALAXY_URL` in the environment: never
 * `.env` or a profile, and never the one stored login, since the token this makes is a new one
 * and goes only where the person named. The person is told where the login is going before a key
 * is read or a code asked for. When nothing names a Galaxy and a person is at the terminal, the
 * device flow asks for the URL, with no suggestion from the store, `.env` or a profile; anywhere
 * else, and for `--with-token`, whose stdin is for the key, that is a usage error. `gh auth login
 * --with-token` reads stdin the same way, and the key is never an argument: it would sit in shell
 * history and `ps`.
 *
 * Either way the token goes through `whoami` before it is stored, so a key that Galaxy does not
 * accept is never kept, and `whoami` runs the `/api/version` probe, so a token is only sent to
 * something that answers as a Galaxy.
 */
export async function loginCommand(opts: LoginOptions, deps: AuthDeps): Promise<number> {
  // Every line goes through the status line, so one printed while the approval countdown is live
  // is put round it, not on top of it.
  const status = createStatusLine(deps.io.stderr, canRedraw(deps.io.stderr, deps.env));
  const colour = colourEnabled(deps.io.stderr, deps.env);
  const err = (s: string) => {
    status.print(paintMarks(wrapLines(s, deps.io.stderr), colour));
  };
  // One signal for the whole command: every step below either takes it or is raced against it.
  const signal = opts.signal ?? new AbortController().signal;
  const session: LoginSession = { cancelled: false, promptOpen: false };
  try {
    refuseInapplicableFlags(opts, deps);
    // 1. Which Galaxy. Login never takes its host from `.env` (see pickHost); say so when it
    // disagrees, or when it is the only Galaxy named and login has to ask or refuse for want of one.
    const ignored = opts.host ? undefined : deps.ignoredLoginHost?.();
    let saidIgnored = false;
    const sayIgnored = () => {
      if (ignored && !saidIgnored) {
        saidIgnored = true;
        err(
          `! Ignoring GALAXY_URL from .env (${safeUrl(ignored.url)}): login only uses --host, --url or GALAXY_URL from the environment.`,
        );
      }
    };
    let baseUrl: BaseUrl;
    try {
      baseUrl = await untilAborted(deps.resolveHost(opts.host, "login"), signal);
    } catch (e) {
      if (!(e instanceof NoLoginHostError)) throw e;
      sayIgnored();
      // Asked only when nothing at all names a Galaxy and a person is there to answer
      // (`interactive`: stdin and stderr are both terminals, so the question is seen and the
      // answer was typed, not piped). With
      // `--with-token` stdin is for the key, so it cannot also be asked for a URL. Nothing is
      // suggested: not the stored login, `.env` or a profile, since the answer is where a
      // fresh token goes.
      if (opts.withToken || !deps.io.interactive) throw e;
      session.reader = lineReader(deps.io.stdin);
      deps.io.stderr.write("Galaxy URL (for example https://usegalaxy.org): ");
      session.promptOpen = true;
      const answer = await untilAborted(session.reader.next(), signal);
      session.promptOpen = false;
      if (!answer?.trim()) throw new AuthError("usage", "No Galaxy URL given. Pass --host <url>.");
      baseUrl = normalizeBaseUrl(answer);
    }
    if (ignored && !sameGalaxy(ignored.url, baseUrl)) sayIgnored();
    // Before a key is read or a code is requested: the person sees where it is going.
    err(`Logging in to ${baseUrl}…`);

    // Operations take `GALAXY_API_KEY` before any stored login (config.ts), so the login made here
    // would go unused. gh refuses to log in while `GH_TOKEN` is set; this warns and carries on.
    if (deps.env.GALAXY_API_KEY && !opts.quiet) {
      err(
        "! GALAXY_API_KEY is set and will take precedence over the login stored now. Unset it to use the stored login.",
      );
    }
    const hooks: RequestHooks = {
      onSlowRequest: (limitMs) => {
        err(
          `Still waiting for ${baseUrl} to answer (gives up after ${Math.round(limitMs / 1000)} s)…`,
        );
      },
    };
    const ctx: LoginContext = { deps, opts, signal, baseUrl, err, session, status, hooks };
    return opts.withToken ? await loginWithToken(ctx) : await loginWithDeviceFlow(ctx);
  } catch (e) {
    // A Ctrl-C at the key prompt arrives as a character in raw mode, not as SIGINT, hence
    // `InputCancelled`; either way it is 130 and not a failure message.
    if (signal.aborted || e instanceof InputCancelled) {
      // The prompt has no newline, so "Cancelled." would join its line.
      if (session.promptOpen) deps.io.stderr.write("\n");
      if (!session.cancelled) err("Cancelled.");
      return EX_INTERRUPTED;
    }
    return fail(deps, e);
  } finally {
    session.reader?.close();
  }
}
