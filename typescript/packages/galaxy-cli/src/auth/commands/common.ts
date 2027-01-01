import { exitCodeForAuthError, EX_SOFTWARE } from "../../exit";
import { withDeadline } from "../abort";
import { colourEnabled, paintMarks } from "../marks";
import { describeExpiry, isExpired } from "../expiry";
import { NoHostError } from "../host";
import { wasAnswered } from "../network";
import { keyringService } from "../keyring-store";
import { fileAccessPhrase, hostsFile, tildePath } from "../paths";
import { sanitize } from "../sanitize";
import {
  AuthError,
  type AuthDeps,
  type AuthServer,
  type BaseUrl,
  type StoredLogin,
  type StorageKind,
} from "../types";
import { wrapLines } from "../wrap";

export { sanitize };

/** What `--format` may be, as the operations list it. */
export const FORMATS = ["table", "json", "text"] as const;

/** Whether a command should print its result as JSON: its own `--json`, or the global `--format json`. */
export function wantsJson(deps: AuthDeps, flag?: boolean): boolean {
  return flag === true || deps.format === "json";
}

const PROXY_VARS = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"] as const;

/**
 * Node's `fetch` only honours a proxy variable when `NODE_USE_ENV_PROXY=1` was set before the
 * process started, so with one set and the flag off a failure to reach the server is probably the
 * proxy being ignored (not one where the server answered: `markAnswered`). Names the variable, never its value: a proxy URL can carry credentials.
 */
export function proxyHint(env: AuthDeps["env"]): string | undefined {
  if (env.NODE_USE_ENV_PROXY === "1") return undefined;
  const name = PROXY_VARS.find((v) => env[v]);
  return (
    name &&
    `${name} is set, but Node ignores it unless NODE_USE_ENV_PROXY=1 is also set (Node 22.21+ or 24+).`
  );
}

/**
 * The message that ends a failed command, marked `✗` on its first line, with the lines after it
 * (a hint on what to do instead) indented to line up under the text. The mark is added here, once,
 * and not in each message, so `AuthError.message` stays plain. `first` is false for a block that
 * carries on a message already printed, which is indented throughout.
 */
function failureBlock(text: string, first = true): string {
  const lines = text.split("\n").map((line, i) => (i === 0 && first ? `✗ ${line}` : `  ${line}`));
  return `${lines.join("\n")}\n`;
}

/**
 * Print a failure for a person and map it to an exit code. Never includes a token: messages
 * are ours. They can still quote the server (a whoami failure), so
 * terminal control characters are stripped on the way out, or a Galaxy could rewrite the
 * terminal through an error text.
 *
 * An `AuthError` maps by its kind (`exitCodeForAuthError`). Anything else is not something the
 * person typed or a server did, so it is 70 (EX_SOFTWARE).
 */
export function fail(deps: AuthDeps, e: unknown): number {
  deps.debug?.error(e);
  const colour = colourEnabled(deps.io.stderr, deps.env);
  const write = (block: string) => {
    deps.io.stderr.write(paintMarks(wrapLines(block, deps.io.stderr), colour));
  };
  if (e instanceof AuthError) {
    write(failureBlock(sanitize(e.message, { keepNewlines: true })));
    const hint = e.kind === "network" && !wasAnswered(e) ? proxyHint(deps.env) : undefined;
    if (hint) write(failureBlock(sanitize(hint), false));
    return exitCodeForAuthError(e.kind);
  }
  write(
    failureBlock(
      `Unexpected error: ${sanitize(e instanceof Error ? e.message : String(e), { keepNewlines: true })}`,
    ),
  );
  return EX_SOFTWARE;
}

/** The host and path prefix, as shown: two Galaxies on one host are two logins, so the prefix stays. */
export function hostOf(baseUrl: string): string {
  try {
    return new URL(baseUrl).host + new URL(baseUrl).pathname.replace(/\/+$/, "");
  } catch {
    return baseUrl;
  }
}

/** "7h 58m", "2d 3h", "12m", "under a minute". */
export function formatTimeLeft(ms: number): string {
  const mins = Math.floor(ms / 60_000);
  if (mins < 1) return "under a minute";
  const d = Math.floor(mins / 1440);
  const h = Math.floor((mins % 1440) / 60);
  const m = mins % 60;
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

/** "14:52" */
export function formatCountdown(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/**
 * Keep the last four characters so a person can tell tokens apart; hide the rest. A token of
 * twelve or fewer is hidden whole, so the four shown are never a large share of one.
 */
export function maskToken(token: string): string {
  return token.length > 12 ? `${"*".repeat(8)}${token.slice(-4)}` : "*".repeat(8);
}

/**
 * Where a login is kept, for `status` and `doctor`: the file by its path (`~/…` under the home
 * directory), or the keyring by the entry's service name (`gxy:<url>`), so a person can find it.
 * `platform` is the machine's, unless a caller (doctor) holds its own to be judged by.
 */
export function describeStorage(
  kind: StorageKind,
  baseUrl: BaseUrl,
  dir: string,
  home: string,
  platform: NodeJS.Platform = process.platform,
): string {
  return kind === "keyring"
    ? `system keyring (${keyringService(baseUrl)})`
    : `plaintext file ${tildePath(hostsFile(dir, platform), home, platform)} (${fileAccessPhrase(dir, platform, home)})`;
}

/**
 * Ask a Galaxy to revoke a device login's token (RFC 7009), discovery included, in the time
 * `withDeadline` allows. Resolves to null once it is revoked, or to why it cannot be there; rejects when
 * asking failed. The store keeps no endpoints, so the server is discovered unless the caller has it.
 * `cancel` ends the requests too, which would otherwise keep the process alive after a Ctrl-C.
 */
export function revokeAt(
  deps: AuthDeps,
  baseUrl: BaseUrl,
  token: string,
  { server: known, cancel }: { server?: AuthServer; cancel?: AbortSignal } = {},
): Promise<string | null> {
  return withDeadline(async (deadline) => {
    const signal = cancel ? AbortSignal.any([deadline, cancel]) : deadline;
    const server = known ?? (await deps.discover(baseUrl, signal));
    if (!server.supportsRevocation) return `${baseUrl} does not offer token revocation`;
    await server.revoke(token, signal);
    return null;
  });
}

/**
 * The stored, unexpired login for the host a command means, or an AuthError that says
 * how to log in. No network: `token`, `env` and `headers` are called by helpers (a Claude Code
 * `headersHelper` gets ten seconds), so they answer from the store and leave checking to `status`.
 */
export async function requireLogin(deps: AuthDeps, explicitHost?: string): Promise<StoredLogin> {
  let baseUrl: BaseUrl;
  try {
    baseUrl = await deps.resolveHost(explicitHost);
  } catch (e) {
    // Nothing stored and nothing named is "not logged in" here (77), not a usage error: the
    // caller is a helper that needs a token, and the fix is to log in.
    if (e instanceof NoHostError)
      throw new AuthError(
        "not_logged_in",
        `Not logged in. Run: ${deps.commandName} auth login --host <url>`,
        { cause: e },
      );
    throw e;
  }
  return requireLoginAt(deps, baseUrl);
}

/** `requireLogin` for a Galaxy the caller has already settled on. */
export async function requireLoginAt(deps: AuthDeps, baseUrl: BaseUrl): Promise<StoredLogin> {
  const login = await deps.store.get(baseUrl);
  const hint = `${deps.commandName} auth login --host ${baseUrl}`;
  if (!login) throw new AuthError("not_logged_in", `Not logged in to ${baseUrl}. Run: ${hint}`);
  if (login.expiresAt !== null && isExpired(login.expiresAt, deps.now())) {
    throw new AuthError(
      "not_logged_in",
      `Your login to ${baseUrl} ${describeExpiry(login.expiresAt, deps.now())}. Run: ${hint}`,
    );
  }
  return login;
}
