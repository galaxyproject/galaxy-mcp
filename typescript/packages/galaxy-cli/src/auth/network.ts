import { sanitize } from "./sanitize";
import type { AuthError } from "./types";

const TLS_CODES =
  /^(?:CERT_|ERR_TLS_|UNABLE_TO_(?:GET_ISSUER_CERT|VERIFY_LEAF|GET_CRL)|SELF_SIGNED_CERT|DEPTH_ZERO_SELF_SIGNED|HOSTNAME_MISMATCH|ERR_SSL_)/;

/** Errors with a cause that is known and is not a certificate one: the message is not searched. */
const PLAIN_NETWORK_CODES = /^(?:ENOTFOUND|EAI_|ECONN|ETIMEDOUT|EHOST|ENET|EPIPE)/;

function codeOf(err: unknown): string | undefined {
  const code = (err as { code?: unknown } | null)?.code;
  return typeof code === "string" ? code : undefined;
}

/** Walk `cause` links: fetch hides the real error (ECONNREFUSED, a certificate failure) one or two levels down. */
export function rootCause(err: Error): Error {
  let e: Error = err;
  for (let i = 0; i < 5 && e.cause instanceof Error; i++) e = e.cause;
  return e;
}

/** Whether a failed request died on certificate or TLS trouble: retrying cannot fix that. */
export function isTlsError(err: Error): boolean {
  const cause = rootCause(err);
  const code = codeOf(cause);
  if (code !== undefined && TLS_CODES.test(code)) return true;
  // A DNS or connection error carries the host name in its message (`getaddrinfo ENOTFOUND
  // ssl-galaxy.example.org`), so the words below could match a name and not a certificate.
  if (code !== undefined && PLAIN_NETWORK_CODES.test(code)) return false;
  return /certificate|self.signed|TLS|SSL/i.test(cause.message);
}

/**
 * The message for a request that never got an answer, naming the fixes that exist.
 *
 * A certificate failure usually means a private CA (set `NODE_EXTRA_CA_CERTS` to its PEM
 * file; Node reads it once, at startup), and only that message says so: a refused connection or a
 * lookup that failed has nothing to do with certificates. The proxy advice is not here: it depends on the
 * environment, so `fail` in commands/common.ts adds it. The advice never includes turning
 * certificate checking off: a login that skipped verification would hand its token to whoever
 * answered.
 *
 * `limitMs` is the time the request was given. With it, running out of that time is said in the words
 * the device flow uses, and not in the runtime's ("The operation was aborted due to timeout").
 */
export function describeNetworkError(err: Error, target: string, limitMs?: number): string {
  const cause = rootCause(err);
  if (limitMs !== undefined && cause.name === "TimeoutError")
    return `${target} did not answer within ${limitMs / 1000} s. Check the connection and try again.`;
  const detail = sanitize(cause.message || err.message);
  if (isTlsError(err)) {
    return (
      `Could not make a secure connection to ${target}: ${detail}. ` +
      "If it uses a certificate from a private CA, set NODE_EXTRA_CA_CERTS to the CA's PEM file and try again."
    );
  }
  return `Could not reach ${target}: ${detail}.`;
}

/** Long enough for a maintenance notice, short enough not to push our own words off the screen. */
const SERVER_MESSAGE_MAX = 500;

/**
 * What a failed answer says for itself, as `The server said: …`: the `err_msg` of Galaxy's error
 * body, which a proxy's maintenance page can send too. `body` is the parsed JSON; anything else (an
 * HTML page, no `err_msg`, one that is not a string or has nothing to print) is undefined.
 *
 * The server may not be a Galaxy at all, so its text is put on one line, cleaned and capped. Callers
 * put it last in their message, or on a line of its own, so that where it ends is never in doubt.
 */
export function serverSaid(body: unknown): string | undefined {
  const message = (body as { err_msg?: unknown } | null | undefined)?.err_msg;
  if (typeof message !== "string") return undefined;
  // Cut roughly first, so a message of megabytes is not cleaned whole.
  const start = message.slice(0, 4 * SERVER_MESSAGE_MAX);
  const text = sanitize(start.replace(/\s+/g, " ")).trim();
  if (!text) return undefined;
  if (text.length <= SERVER_MESSAGE_MAX) return `The server said: ${text}`;
  // Without the first half of a character that the cut split.
  const shown = text.slice(0, SERVER_MESSAGE_MAX).replace(/[\ud800-\udbff]$/, "");
  return `The server said: ${shown}...`;
}

/**
 * Whether a parsed 403 body is missing what Galaxy puts in every error of its API: an `err_msg` or an
 * `err_code`. Then something in front of Galaxy answered (a firewall, a proxy), and not about the token.
 */
export function isBlocked(status: number, body: unknown): boolean {
  if (status !== 403) return false;
  const b = body as { err_msg?: unknown; err_code?: unknown } | null | undefined;
  return typeof b?.err_msg !== "string" && typeof b?.err_code !== "number";
}

/** What a blocked request (`isBlocked`) is called, before the advice that fits what was asked. */
export const blockedBy = (target: string): string =>
  `${target} answered HTTP 403, but not with one of Galaxy's own errors, so a firewall or proxy in front of it probably blocked the request.`;

const answered = new WeakMap<AuthError, number | undefined>();

/**
 * Mark a `network` error as one the server answered (a 5xx, a 429) rather than a failed attempt
 * to reach it. Exit 69 and the retry advice fit both, but the proxy hint does not fit a reply:
 * a proxy that was ignored would have meant no answer at all. `status` is the HTTP status, kept so
 * a caller can tell a server that is down (5xx) from one that is rate limiting (429).
 */
export function markAnswered(e: AuthError, status?: number): AuthError {
  answered.set(e, status);
  return e;
}

/** Whether `markAnswered` was called on `e`. */
export function wasAnswered(e: AuthError): boolean {
  return answered.has(e);
}

/** The HTTP status `markAnswered` was given for `e`, if it was given one. */
export function answeredStatus(e: AuthError): number | undefined {
  return answered.get(e);
}
