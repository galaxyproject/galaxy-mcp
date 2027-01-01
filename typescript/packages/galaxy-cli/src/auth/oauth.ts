import * as client from "openid-client";
import type { ReadableStreamDefaultReader } from "node:stream/web";
import { isLoopback } from "./base-url";
import { describeUrl, noDebug, pollOutcome, type Debug } from "./debug";
import { describeNetworkError, isTlsError, markAnswered, rootCause } from "./network";
import { sanitize } from "./sanitize";
import { withSlowNotice } from "./slow-request";
import { isPlainToken } from "./token-shape";
import {
  AuthError,
  CLIENT_ID,
  type AuthServer,
  type BaseUrl,
  type PendingDeviceLogin,
  type PollEvent,
  RefusedTokenError,
  type TokenGrant,
} from "./types";
import { abortReason } from "./abort";
import { withUserAgent } from "./user-agent";
import { trustedVerificationUri } from "./verification-uri";

export interface DiscoverOptions {
  /** OAuth client id to present. Default `CLIENT_ID`; callers feed `GXY_OAUTH_CLIENT_ID` here. */
  clientId?: string;
  /** Replaces `fetch` for every request (tests, proxies). */
  fetch?: typeof fetch;
  /**
   * Cancels discovery. Not the later calls: `startDeviceLogin`, `waitForApproval` and `revoke`
   * each take their own, because the signal that cancels a login must not reach the revocation of
   * a token that login minted a moment before (it would be aborted before it started).
   */
  signal?: AbortSignal;
  /**
   * The least time between two polls, whatever interval the server asks for. Default 1000: a
   * server that asks for `interval: 0.001` would otherwise be polled a thousand times a second.
   * Tests with a fast fake Galaxy lower it.
   */
  minIntervalMs?: number;
  /**
   * How long one request may take before it counts as unanswered. Default 30000, which is what
   * openid-client uses when it is not told otherwise; set here so it is ours to change. Mainly for
   * tests, which use a few hundred milliseconds to see a request time out for real. A value that
   * is not a positive finite number means the default, and see `requestTimeoutOf` for the rest.
   */
  requestTimeoutMs?: number;
  /** The `GXY_DEBUG` trace; none means off. Takes the device code and tokens as they are known, to mask them. */
  debug?: Debug;
  /**
   * Told, once per request, when a request has gone `slowRequestAfterMs` without an answer, with
   * the limit it gets in all (`requestTimeoutMs`). Covers discovery and every call on the server
   * it returns except revocations, which have a shorter limit of their own.
   */
  onSlowRequest?: (limitMs: number) => void;
  /** How long a request is unanswered before `onSlowRequest` hears of it. Default 5000; for tests. */
  slowRequestAfterMs?: number;
}

/**
 * Bounds on numbers the server chooses. `setTimeout` fires after 1 ms for anything above 2^31 ms,
 * so a huge `expires_in`, `interval` or `Retry-After` would end a wait at once or make the poll a
 * hot loop; and device codes live minutes, not hours.
 */
const MAX_EXPIRES_IN_S = 3600;
const MAX_INTERVAL_S = 60;
const MAX_RETRY_AFTER_S = 60;
/**
 * The longest token lifetime taken from a token response: 10 years. Anything longer is cut to this,
 * which keeps `now + expires_in` a valid Date (a huge number would make `toISOString` throw).
 */
const MAX_TOKEN_LIFETIME_S = 10 * 365 * 24 * 3600;
const DEFAULT_MIN_INTERVAL_MS = 1000;
const DEFAULT_REQUEST_TIMEOUT_MS = 30_000;
/** The longest request limit we pass on: 2^31 - 1 ms, well inside what `AbortSignal.timeout` takes. */
const MAX_REQUEST_TIMEOUT_MS = 2 ** 31 - 1;
/**
 * How long revoking a token we refused to use may take. Its own limit, not the caller's signal:
 * the signal that cancelled the login must not cancel the revoke, and a server that never
 * answers must not hold up the error that tells the person the token exists.
 */
const REFUSED_TOKEN_REVOKE_MS = 5000;
/**
 * How long reading a token response we are about to refuse may take, and the most of it we read.
 * The body has normally arrived by then (the library read it to refuse it), so this only bounds a
 * server that stalls or streams without end: a read that does not finish is a response with
 * nothing to revoke, not a reason to hold up the error.
 */
const REFUSED_BODY_READ_MS = 2000;
const REFUSED_BODY_MAX_BYTES = 1 << 20;
/**
 * How many polls in a row may fail in a way that looks transient before the wait gives up. A real
 * blip is over in a few polls; a bug that throws the same `TypeError` every time is not, and
 * would otherwise be retried until the code expired and then be reported as "expired". Any answer
 * from the server (`authorization_pending`, `slow_down`) resets the count.
 */
const MAX_CONSECUTIVE_TRANSIENT_FAILURES = 10;

/** The `grant_type` of RFC 8628 §3.4, sent by `genericGrantRequest` because the polling loop is ours. */
const DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code";

/** The endpoints that carry a token or a device code, and so must be on the issuer's own origin. */
const ENDPOINTS_ON_ISSUER_ORIGIN = [
  "device_authorization_endpoint",
  "token_endpoint",
  "revocation_endpoint",
] as const;

/**
 * `fetch` with two guards of our own. Plain http goes only to a loopback address, however
 * the library was configured (its `allowInsecureRequests` is all-or-nothing), because over
 * plain http to anything else the device code and then the token would cross the network in
 * the clear. And the caller's signal cancels every request, so a Ctrl-C ends a request that
 * is in flight rather than only the wait between two.
 *
 * The plain-http check here is defence in depth: `discover` already refuses non-loopback http
 * and endpoints on another origin before any request is made, so nothing it publishes can reach
 * this branch. It stays so that a future caller of this function cannot send a token in the clear.
 */
function guardedFetch(base: typeof fetch, signal: AbortSignal | undefined): typeof fetch {
  return (input, init) => {
    const target = new URL(
      typeof input === "string" ? input : input instanceof URL ? input.href : input.url,
    );
    if (target.protocol === "http:" && !isLoopback(target.hostname)) {
      return Promise.reject(
        new AuthError(
          "insecure",
          `Refusing plain http to ${target.host}: a token would cross the network unencrypted.`,
        ),
      );
    }
    const combined =
      signal && init?.signal
        ? AbortSignal.any([signal, init.signal])
        : (signal ?? init?.signal ?? undefined);
    return base(input, { ...init, signal: combined });
  };
}

/**
 * Where one wait keeps the token endpoint's latest 2xx response, as a clone nobody has read.
 *
 * Why it exists: when the server answers 2xx with a token and openid-client then refuses the
 * response (an unknown `token_type`, a bad `expires_in`, an `id_token` that fails its checks), the
 * token is live on the server and must be revoked (RFC 7009). Looking for it in the library's
 * error would depend on where the library keeps the body, which differs by failure and by version
 * (an `id_token` that fails oauth4webapi's claim checks carries no body at all). The fetch layer
 * is ours, so the response is taken there instead, whatever the library goes on to do with it.
 * The clone is never read unless a poll fails, so it cannot delay or stall the poll, and it is
 * never attached to an error, so the tokens in it cannot leave through one.
 */
interface TokenCapture {
  response?: Response;
}

/** Cancel and forget the captured response, so no tee'd stream outlives its poll. */
function releaseCapture(capture: TokenCapture): void {
  const held = capture.response;
  capture.response = undefined;
  held?.body?.cancel().catch(() => undefined);
}

/**
 * `base`, keeping a clone of each 2xx answer to a POST to the token endpoint in `capture`.
 *
 * A 4xx is read whole here. That is how a server says "still waiting" (RFC 8628 §3.5), and when its
 * body stops part-way the library drops the reason and calls the answer malformed, which would end
 * the login. Read here, it fails as a request that got no answer does, and the poll is retried.
 */
function capturingTokenResponses(
  base: typeof fetch,
  tokenEndpoint: string,
  capture: TokenCapture,
): typeof fetch {
  const endpoint = new URL(tokenEndpoint).href;
  return async (input, init) => {
    const response = await base(input, init);
    const target = new URL(
      typeof input === "string" ? input : input instanceof URL ? input.href : input.url,
    );
    target.hash = "";
    const method = init?.method ?? (input instanceof Request ? input.method : "GET");
    if (response.ok && method.toUpperCase() === "POST" && target.href === endpoint) {
      releaseCapture(capture);
      try {
        capture.response = response.clone();
      } catch {
        /* a body that cannot be cloned cannot be read later either: nothing to revoke from */
      }
    }
    if (response.status >= 400 && response.status < 500) {
      const { status, statusText, headers } = response;
      return new Response(await response.arrayBuffer(), { status, statusText, headers });
    }
    return response;
  };
}

/**
 * The tokens in a captured token response, read with a short bound. RFC 6749 §5.1 says a token
 * response is JSON, so one that is not (or does not finish arriving) has no token we can find,
 * and nothing is revoked. Never throws, and never returns or logs the body itself.
 */
async function issuedTokensIn(capture: TokenCapture): Promise<IssuedTokens | undefined> {
  const body = capture.response?.body;
  if (!body) return undefined;
  // `Response.body` is typed `ReadableStream<any>`, but a fetch body is a stream of bytes.
  const reader = body.getReader() as ReadableStreamDefaultReader<Uint8Array>;
  let timedOut = false;
  // A function, so the type checker does not narrow the flag the timer sets as constant.
  const expired = (): boolean => timedOut;
  const timer = setTimeout(() => {
    timedOut = true;
    reader.cancel().catch(() => undefined);
  }, REFUSED_BODY_READ_MS);
  try {
    const chunks: Uint8Array[] = [];
    let size = 0;
    for (;;) {
      const chunk = await reader.read();
      if (expired()) return undefined;
      if (chunk.done) break;
      const value = chunk.value;
      size += value.byteLength;
      if (size > REFUSED_BODY_MAX_BYTES) return undefined;
      chunks.push(value);
    }
    return tokensOfBody(JSON.parse(await new Blob(chunks).text()));
  } catch {
    return undefined;
  } finally {
    clearTimeout(timer);
    reader.cancel().catch(() => undefined);
  }
}

/** A 5xx or a 429: the server is there but cannot serve this now. */
const retryableStatus = (r: Response | undefined): boolean =>
  r !== undefined && (r.status >= 500 || r.status === 429);

/** The HTTP response behind a failed request, when there was one. */
function responseOf(err: unknown): Response | undefined {
  if (err instanceof client.ResponseBodyError) return err.response;
  if (err instanceof client.ClientError && err.cause instanceof Response) return err.cause;
  return undefined;
}

/**
 * The per-request limit to use, in whole milliseconds, from `DiscoverOptions.requestTimeoutMs`.
 *
 * openid-client takes seconds and turns them back into milliseconds for `AbortSignal.timeout`,
 * which throws "delay is out of range" for anything that is not an integer: `1001 / 1000 * 1000` is
 * `1000.9999999999999`, and 0.4, NaN and negatives fail the same way, while 0 would abort
 * discovery at once and give every later request no limit at all. So:
 *
 * - not finite, or zero or less: the 30 s default;
 * - otherwise whole milliseconds, at most 2^31 - 1, rounded up (never shorter than asked) to the
 *   first value whose round trip through seconds is exact. It is within a few ms of the request
 *   and always found, since every multiple of 1000 round-trips.
 */
function requestTimeoutOf(requested: number | undefined): number {
  if (requested === undefined || !Number.isFinite(requested) || requested <= 0) {
    return DEFAULT_REQUEST_TIMEOUT_MS;
  }
  let ms = Math.min(Math.ceil(requested), MAX_REQUEST_TIMEOUT_MS);
  while (!Number.isInteger((ms / 1000) * 1000)) ms += 1;
  return ms;
}

/**
 * Whether a library error is the per-request time limit running out. That is `OAUTH_TIMEOUT` when
 * the limit hit while waiting for the response head, but when it hits while the body is being read
 * (a server that sends headers and then stalls) `response.json()` rejects with the `TimeoutError`
 * and oauth4webapi wraps it as `OAUTH_PARSE_ERROR`, so the `TimeoutError` is looked for further
 * down the cause chain. Our own aborts (the caller's signal, the code's deadline) are an
 * `AbortError` and are dealt with before this is asked.
 */
function isRequestTimeout(err: unknown): boolean {
  if (!(err instanceof client.ClientError)) return false;
  if (err.code === "OAUTH_TIMEOUT") return true;
  let e: unknown = err.cause;
  for (let i = 0; i < 5 && e instanceof Error; i++) {
    if (e instanceof DOMException && e.name === "TimeoutError") return true;
    e = e.cause;
  }
  return false;
}

/**
 * Whether the connection dropped part-way through the body of an answer. openid-client gives that the
 * same code as a body that is not JSON; only the cause tells them apart.
 */
function isCutOff(err: unknown): boolean {
  return (
    err instanceof client.ClientError &&
    err.code === "OAUTH_PARSE_ERROR" &&
    err.cause instanceof Error &&
    !(rootCause(err) instanceof SyntaxError)
  );
}

/**
 * An error's message, safe to print and to keep. V8's `JSON.parse` errors quote the first bytes of
 * the input (`Unexpected token 'd', "device_cod"... is not valid JSON`), and when a response body
 * that is not JSON starts with a device code or a token, so would the message. Those are replaced
 * by a fixed text; every other message we meet here is a fixed string of the library's or ours.
 */
function messageOf(err: Error): string {
  if (err instanceof SyntaxError || /is not valid JSON/.test(err.message)) {
    return "the response body is not valid JSON";
  }
  return sanitize(err.message);
}

/**
 * The cause to attach to an `AuthError`: a copy of `err`'s `Error` chain with only what helps
 * diagnose it (class name, `code`, sanitised message, and the causes below it), and nothing else.
 *
 * openid-client's errors carry the server's answer: a `ResponseBodyError` has `.response` and the
 * error body, and an `OperationProcessingError` for a token response it rejects has the whole
 * body, access token included, as its `cause`. Anything that prints an error (`util.inspect`, a
 * logger, a crash report) would print them. RFC 6749 §10.3 says access tokens must be kept
 * confidential, and the device code is as good as one once the person approves, so none of that
 * is kept: not a `Response`, not a body, not `.response` or any other property. The AWS CLI drops
 * unmodelled error fields for the same reason ("can contain data that shouldn't be displayed"),
 * and gh never puts a response body into an error. The causes that are `Error`s stay because
 * `describeNetworkError` and `isTlsError` look through them for a TLS or socket `code`.
 */
function causeOf(err: unknown, depth = 0): { cause?: Error } {
  if (!(err instanceof Error) || depth >= 5) return {};
  const copy = new Error(messageOf(err), causeOf(err.cause, depth + 1));
  copy.name = sanitize(err.name);
  const { code } = err as { code?: unknown };
  if (typeof code === "string") Object.assign(copy, { code: sanitize(code) });
  return { cause: copy };
}

/**
 * Transient failures worth another poll: no answer or half of one, a timeout, a 5xx or a 429. Never TLS
 * trouble, which would only fail the same way until the code ran out.
 *
 * Returns the least the server wants us to wait in milliseconds (`Retry-After`, or 0), or
 * `undefined` when the failure is not one to retry.
 */
function transientDelayMs(err: unknown): number | undefined {
  // RFC 9110 §10.2.3: seconds, or an HTTP date; either way capped (see MAX_RETRY_AFTER_S).
  const retryAfter = (response: Response | undefined): number => {
    const h = response?.headers.get("retry-after")?.trim();
    if (!h) return 0;
    const n = Number(h);
    const seconds = Number.isFinite(n) ? n : (Date.parse(h) - Date.now()) / 1000;
    return Number.isFinite(seconds) && seconds > 0
      ? Math.min(seconds, MAX_RETRY_AFTER_S) * 1000
      : 0;
  };
  if (err instanceof client.ResponseBodyError)
    return retryableStatus(err.response) ? retryAfter(err.response) : undefined;
  if (err instanceof client.ClientError) {
    // openid-client's own per-request timeout, whether the head or the body was awaited (see
    // `isRequestTimeout`); the library wraps it, so it never arrives as a bare `TimeoutError`. RFC
    // 8628 §3.5: after a connection timeout the client MUST reduce its polling frequency, and
    // doubling the interval is RECOMMENDED; the backoff below already does that.
    if (isRequestTimeout(err) || isCutOff(err)) return 0;
    const response = err.cause instanceof Response ? err.cause : undefined;
    return retryableStatus(response) ? retryAfter(response) : undefined;
  }
  if (err instanceof TypeError) {
    // A coded TypeError is the library refusing our own arguments or configuration, which a
    // retry cannot fix; the plain "fetch failed" is the network.
    const code = (err as { code?: unknown }).code;
    if (typeof code === "string" && /^(?:ERR_|OAUTH_)/.test(code)) return undefined;
    return isTlsError(err) ? undefined : 0;
  }
  return undefined;
}

/** Sleep that ends early, rejecting, when the signal aborts, so Ctrl-C never waits out an interval. */
function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(abortReason(signal));
      return;
    }
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
    };
    const onAbort = () => {
      done();
      reject(abortReason(signal));
    };
    const timer = setTimeout(() => {
      done();
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * RFC 8414 discovery against the Galaxy at `baseUrl` (its issuer), returning the device flow
 * and revocation as an `AuthServer`.
 *
 * The client is public: it holds no secret and says so (`None()`), so there is nothing to leak
 * to a server that asks. Plain http is allowed only to a loopback host, for a Galaxy on this
 * machine; `normalizeBaseUrl` already refuses it elsewhere, and this checks again because a
 * token is what is at stake. A Galaxy under a path prefix is found by RFC 8414's path
 * insertion, which the library does, and the metadata's `issuer` must equal `baseUrl` or the
 * metadata is refused as being about another server.
 *
 * No released Galaxy serves the device flow yet (the server side is galaxyproject/galaxy#23645):
 * Galaxy 26.1 answers the well-known URL with an HTML 404 page, which comes out of here as
 * `unsupported`, which a caller can turn into a hint to use `--with-token`.
 *
 * Every failure is an `AuthError`; see `types.ts` for what each kind means.
 */
export async function discover(
  baseUrl: BaseUrl,
  options: DiscoverOptions = {},
): Promise<AuthServer> {
  const url = new URL(baseUrl);
  const loopback = isLoopback(url.hostname);
  if (url.protocol === "http:" && !loopback) {
    throw new AuthError(
      "insecure",
      `Refusing plain http to ${url.host}: a token would cross the network unencrypted.`,
    );
  }
  const clientId = options.clientId || CLIENT_ID;

  const requestTimeoutMs = requestTimeoutOf(options.requestTimeoutMs);
  const rawFetch = options.fetch ?? withUserAgent();
  const baseFetch = withSlowNotice(rawFetch, {
    limitMs: requestTimeoutMs,
    afterMs: options.slowRequestAfterMs,
    onSlow: options.onSlowRequest,
  });
  let config: client.Configuration;
  try {
    config = await client.discovery(url, clientId, undefined, client.None(), {
      algorithm: "oauth2",
      // openid-client counts in seconds. Set on every request we make, so the limit is ours and
      // a poll that gets no answer is a failure we can retry (see `transientDelayMs`).
      timeout: requestTimeoutMs / 1000,
      [client.customFetch]: guardedFetch(baseFetch, options.signal),
      // The library applies this to every request; `guardedFetch` narrows it to loopback URLs.
      // eslint-disable-next-line @typescript-eslint/no-deprecated -- deprecated only to make a security-sensitive option stand out, and here it is gated on loopback
      ...(loopback ? { execute: [client.allowInsecureRequests] } : {}),
    });
  } catch (err) {
    if (options.signal?.aborted) throw options.signal.reason ?? err;
    throw mapError(err, "discovery", baseUrl, requestTimeoutMs);
  }

  const meta = config.serverMetadata();
  // Logout sends the token to `revocation_endpoint` and polling sends the device code to
  // `token_endpoint`: none may point anywhere but the Galaxy that was asked, or the metadata
  // could send the device code and the token to another host.
  for (const name of ENDPOINTS_ON_ISSUER_ORIGIN) {
    const value = meta[name];
    if (typeof value !== "string") continue;
    let origin: string | undefined;
    try {
      origin = new URL(value).origin;
    } catch {
      /* falls through to the refusal */
    }
    if (origin !== url.origin) {
      throw new AuthError(
        "insecure",
        `${baseUrl} publishes its ${name} on another origin (${sanitize(origin ?? "not a URL")}), so no token or code was sent.`,
      );
    }
  }
  const supportsDeviceFlow = typeof meta.device_authorization_endpoint === "string";
  // A device endpoint with nowhere to poll would leave a code on the server and fail the first
  // poll, an interval later: refuse it here, before anything is sent.
  if (supportsDeviceFlow && typeof meta.token_endpoint !== "string") {
    throw new AuthError(
      "protocol",
      `${baseUrl} offers device login but publishes no token_endpoint to collect the token from.`,
    );
  }
  const supportsRevocation = typeof meta.revocation_endpoint === "string";
  const minIntervalMs = options.minIntervalMs ?? DEFAULT_MIN_INTERVAL_MS;
  const debug = options.debug ?? noDebug;
  debug.log(
    "oauth",
    `discovered issuer ${describeUrl(meta.issuer)}; device endpoint ${meta.device_authorization_endpoint ? describeUrl(meta.device_authorization_endpoint) : "none"}, token endpoint ${meta.token_endpoint ? describeUrl(meta.token_endpoint) : "none"}, revocation endpoint ${meta.revocation_endpoint ? describeUrl(meta.revocation_endpoint) : "none"}`,
  );

  /**
   * A configuration whose requests are cancelled by `signal`. One per call, because
   * openid-client's functions take no signal: the only way into a request is the `fetch` the
   * configuration holds, and sharing one would let a Ctrl-C meant for the wait reach a revocation.
   */
  const scoped = (
    signal: AbortSignal | undefined,
    capture?: TokenCapture,
    notice = true,
  ): client.Configuration => {
    const c = new client.Configuration(meta, clientId, undefined, client.None());
    const guarded = guardedFetch(notice ? baseFetch : rawFetch, signal);
    c[client.customFetch] =
      capture && typeof meta.token_endpoint === "string"
        ? capturingTokenResponses(guarded, meta.token_endpoint, capture)
        : guarded;
    c.timeout = requestTimeoutMs / 1000;
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- as above: gated on loopback, and `guardedFetch` narrows it
    if (loopback) client.allowInsecureRequests(c);
    return c;
  };

  const revokeToken = async (
    token: string,
    hint: "access_token" | "refresh_token",
    signal: AbortSignal | undefined,
  ): Promise<void> => {
    if (!supportsRevocation) {
      throw new AuthError("unsupported", `${baseUrl} does not publish a revocation endpoint.`);
    }
    try {
      // RFC 7009 §2.1: the hint saves the server working out which kind of token this is. A
      // token that is already dead still gets a 200 (§2.2), so a late logout is not an error.
      // No slow-request notice: a revocation has a limit of its own, shorter than the notice's.
      await client.tokenRevocation(scoped(signal, undefined, false), token, {
        token_type_hint: hint,
      });
    } catch (err) {
      if (signal?.aborted) throw signal.reason ?? err;
      throw mapError(err, "revoke", baseUrl, requestTimeoutMs);
    }
  };
  const revoke: AuthServer["revoke"] = (token, signal) =>
    revokeToken(token, "access_token", signal);

  /**
   * Tokens the server issued and this client will not use: revoke them (RFC 7009), then say so.
   * The person never sees them, so unless they are revoked they stay valid in their Galaxy account.
   * The refresh token is revoked too: RFC 7009 §2 says servers MUST support revoking one, and it
   * could mint a new access token.
   *
   * The revokes have a deadline of their own, shared, and take no signal from the caller: if a
   * Ctrl-C ended the login, the tokens must still be taken back (see `AuthServer.revoke`). The
   * error carries no cause and never a token: `reason` is one of a fixed set (`Refusal`), never the
   * response body, so it is not scrubbed for the tokens.
   */
  const refuseTokens = async (
    issued: IssuedTokens,
    reason: Refusal,
  ): Promise<RefusedTokenError> => {
    debug.register(issued.accessToken, issued.refreshToken);
    debug.log("oauth", `refusing the issued token: ${REFUSAL_TEXT[reason]}`);
    const several = issued.refreshToken !== undefined;
    const byHand = `revoke ${several ? "them" : "it"} in Galaxy's user preferences`;
    let outcome: string;
    if (!supportsRevocation) {
      outcome = `${baseUrl} publishes no revocation endpoint, so ${byHand}. Nothing was saved.`;
    } else {
      const control = new AbortController();
      const timer = setTimeout(() => {
        control.abort();
      }, REFUSED_TOKEN_REVOKE_MS);
      const targets: [name: string, token: string, hint: "access_token" | "refresh_token"][] = [
        ["access token", issued.accessToken, "access_token"],
      ];
      if (issued.refreshToken !== undefined) {
        targets.push(["refresh token", issued.refreshToken, "refresh_token"]);
      }
      const settled = await Promise.allSettled(
        targets.map(([, token, hint]) => revokeToken(token, hint, control.signal)),
      );
      clearTimeout(timer);
      const failed = targets
        .filter((_, i) => settled[i]?.status === "rejected")
        .map(([name]) => name);
      outcome =
        failed.length === 0
          ? several
            ? "Both tokens were revoked and nothing was saved."
            : "The token was revoked and nothing was saved."
          : several
            ? `Revoking the ${failed.join(" and the ")} failed, so ${byHand}. Nothing was saved.`
            : `Revoking it failed, so ${byHand}. Nothing was saved.`;
    }
    return new RefusedTokenError(
      `${baseUrl} sent ${several ? "login tokens" : "a login token"} that gxy can't use: ${REFUSAL_TEXT[reason]}. ${outcome}`,
    );
  };

  return {
    issuer: meta.issuer,
    supportsDeviceFlow,
    supportsRevocation,

    async startDeviceLogin(scopes, startSignal) {
      if (!supportsDeviceFlow) {
        throw new AuthError("unsupported", `${baseUrl} does not offer the device login flow.`);
      }
      // A cancel before this must not leave a code waiting on the server.
      startSignal?.throwIfAborted();
      const requested = scopes ?? [];
      let response: Awaited<ReturnType<typeof client.initiateDeviceAuthorization>>;
      try {
        response = await client.initiateDeviceAuthorization(
          scoped(startSignal),
          requested.length ? { scope: requested.join(" ") } : {},
        );
      } catch (err) {
        if (startSignal?.aborted) throw startSignal.reason ?? err;
        throw mapError(err, "device", baseUrl, requestTimeoutMs);
      }
      debug.register(response.device_code);
      debug.log(
        "oauth",
        `device code issued, expires in ${response.expires_in} s, server interval ${response.interval ?? "not given"} s`,
      );
      // The page must be where the person can safely be sent, whoever receives this. The code
      // already exists on the server, so this ends the login rather than hiding the page.
      const verificationUri = trustedVerificationUri(response.verification_uri, baseUrl);
      if (verificationUri === undefined) {
        throw new AuthError(
          "insecure",
          `${baseUrl} asked for the code to be entered at ${sanitize(response.verification_uri)}, which is not an https page on its own host, so the login was stopped.`,
        );
      }
      const expiresAt = new Date(
        Date.now() + Math.min(Math.max(response.expires_in, 1), MAX_EXPIRES_IN_S) * 1000,
      );

      // Only the user code and `verification_uri` leave this function. The device code stays in
      // this closure, so nothing downstream can print it: it is the secret half of the pair
      // (RFC 8628 §3.2), and whoever holds it collects the token once the person approves.
      // `verification_uri_complete` is ignored even when sent: the code is shown and typed, not
      // carried in a link, so an approval means the person saw it where the command ran (§5.4 is
      // the remote-phishing risk this narrows).
      const pending: PendingDeviceLogin = {
        userCode: response.user_code,
        verificationUri,
        expiresAt,
        async waitForApproval(signal, onEvent) {
          // What the person should be told is reported, never printed here. A listener that
          // throws must not end the wait it is only watching.
          const emit = (event: PollEvent) => {
            try {
              onEvent?.(event);
            } catch {
              /* a notice that fails is not worth failing the wait for */
            }
          };
          // openid-client's default deadline is expires_in, but giving it a signal replaces
          // that, so the deadline is ours: either the caller aborts or the code expires.
          // A plain timer, cleared below, rather than `AbortSignal.timeout`: tests can fake it.
          const deadlineControl = new AbortController();
          const deadlineTimer = setTimeout(
            () => {
              deadlineControl.abort();
            },
            Math.max(0, expiresAt.getTime() - Date.now()),
          );
          const deadline = deadlineControl.signal;
          const combined = signal ? AbortSignal.any([signal, deadline]) : deadline;
          // Each poll is made with `combined`, so a Ctrl-C or the code's expiry ends a request in
          // flight rather than only the wait between two. `guardedFetch` adds it to the library's
          // own per-request timeout (`requestTimeoutMs`) and does not replace it: a poll that gets
          // no answer in that time fails as `OAUTH_TIMEOUT`, which is retried.
          const capture: TokenCapture = {};
          const poll = scoped(combined, capture);
          // RFC 8628 §3.5: poll every `interval` seconds (default 5), and 5 more for this and every
          // later poll after a `slow_down`. The loop is ours, not openid-client's, because its
          // waits ignore the signal for up to 5 s and its timers keep the process alive after a
          // Ctrl-C.
          let intervalMs = Math.max(
            minIntervalMs,
            Math.min(response.interval ?? 5, MAX_INTERVAL_S) * 1000,
          );
          let failures = 0;
          let lastFailure = "";
          let delayMs = intervalMs;
          debug.log("oauth", `polling every ${intervalMs} ms (floor ${minIntervalMs} ms)`);
          const expired = (cause: unknown) =>
            new AuthError(
              "expired",
              "The login code expired before it was approved." +
                // An outage that outlasts the code looks the same as nobody approving it, so say
                // what the polls got.
                (failures > 0
                  ? ` The last ${failures} poll${failures === 1 ? "" : "s"} to ${baseUrl} failed (${lastFailure}).`
                  : ""),
              causeOf(cause),
            );
          /**
           * The wait ends because the server kept failing. A 5xx or a 429 is the server telling us
           * it is not ready, so it is named, as at discovery; anything else (no answer, a timeout)
           * is mapped like any other network failure.
           */
          const giveUp = (err: unknown): AuthError => {
            const answer = responseOf(err);
            return answer && retryableStatus(answer)
              ? unavailable(answer.status, `to ${failures} polls in a row`, baseUrl, err)
              : mapError(err, "poll", baseUrl, requestTimeoutMs);
          };
          try {
            for (;;) {
              try {
                await sleep(delayMs, combined);
              } catch (e) {
                if (signal?.aborted) throw signal.reason ?? e;
                throw expired(e);
              }
              let tokens: client.TokenEndpointResponse;
              try {
                tokens = await client.genericGrantRequest(poll, DEVICE_GRANT, {
                  device_code: response.device_code,
                });
              } catch (err) {
                debug.log("oauth", `poll: ${pollOutcome(err)}`);
                // A 2xx the library refused (an unknown `token_type`, an `id_token` that fails its
                // checks) can still hold a token the server has issued, whatever the library's
                // error holds. It is read from the response captured at the fetch (`TokenCapture`)
                // and comes before the cancel and deadline checks: the token exists whatever the
                // person did next. A timed-out read has no complete body to find a token in.
                const issued = isRequestTimeout(err) ? undefined : await issuedTokensIn(capture);
                if (issued !== undefined) throw await refuseTokens(issued, refusalOf(err));
                if (signal?.aborted) throw signal.reason ?? err;
                if (deadline.aborted) throw expired(err);
                if (
                  err instanceof client.ResponseBodyError &&
                  (err.error === "authorization_pending" || err.error === "slow_down")
                ) {
                  if (failures > 0) emit({ kind: "recovered" });
                  if (err.error === "slow_down") {
                    intervalMs += 5000;
                    emit({ kind: "slow_down", intervalMs });
                  }
                  failures = 0;
                  delayMs = intervalMs;
                  debug.log("oauth", `next poll in ${delayMs} ms`);
                  continue;
                }
                // Anything else ends the wait. RFC 8628 §3.5 says `access_denied` and `expired_token`
                // do, and an error we do not recognise is not one to keep asking the server about.
                const transient = transientDelayMs(err);
                if (transient === undefined) {
                  throw mapError(err, "poll", baseUrl, requestTimeoutMs);
                }
                failures += 1;
                lastFailure = briefReason(err);
                if (failures >= MAX_CONSECUTIVE_TRANSIENT_FAILURES) throw giveUp(err);
                // Modest exponential backoff, and never sooner than the server asked.
                delayMs = Math.max(
                  intervalMs,
                  transient,
                  Math.min(60_000, intervalMs * 2 ** failures),
                );
                debug.log(
                  "oauth",
                  `transient failure ${failures} of ${MAX_CONSECUTIVE_TRANSIENT_FAILURES}; server asked for at least ${transient} ms, next poll in ${delayMs} ms`,
                );
                emit({
                  kind: "retry",
                  why: whyFailed(err, requestTimeoutMs),
                  delayMs,
                  attempt: failures,
                  max: MAX_CONSECUTIVE_TRANSIENT_FAILURES,
                });
                continue;
              } finally {
                // On every path, success included, so no tee'd stream is held between polls.
                releaseCapture(capture);
              }
              debug.register(tokens.access_token, tokens.refresh_token, tokens.id_token);
              debug.log(
                "oauth",
                `poll: token issued, expires_in ${typeof tokens.expires_in === "number" ? tokens.expires_in : "not given"}, refresh token ${tokens.refresh_token ? "present" : "absent"}`,
              );
              // Past here a token came back. If it cannot be used, it is revoked, not dropped: it
              // is a live credential the person never saw. `toGrant` is the one place that decides
              // whether a token is usable, so any check added there goes through this too.
              if (failures > 0) emit({ kind: "recovered" });
              try {
                return toGrant(tokens, requested);
              } catch (err) {
                const reason = err instanceof Unusable ? err.reason : "unreadable";
                const issued = tokensOfBody(tokens);
                // No token in it to take back (a response with no access token): the person is
                // still told that the server's answer was no use.
                if (issued === undefined)
                  throw new RefusedTokenError(
                    `${baseUrl} sent a login token that gxy can't use: ${REFUSAL_TEXT[reason]}. Nothing was saved.`,
                  );
                throw await refuseTokens(issued, reason);
              }
            }
          } finally {
            clearTimeout(deadlineTimer);
          }
        },
      };
      return pending;
    },

    revoke,
  };
}

/** What a failed poll got, in a few words for the message that says why a code ran out. */
function briefReason(err: unknown): string {
  const response =
    err instanceof client.ResponseBodyError
      ? err.response
      : err instanceof client.ClientError && err.cause instanceof Response
        ? err.cause
        : undefined;
  if (response) return `HTTP ${response.status}`;
  // A body that stalled would otherwise be reported as the parse failure it caused.
  if (isRequestTimeout(err)) return "no answer in time";
  if (err instanceof Error) return messageOf(err.cause instanceof Error ? err.cause : err);
  return "unknown error";
}

/** The tokens in a token response we are not going to use, which the server has issued all the same. */
interface IssuedTokens {
  accessToken: string;
  /** RFC 6749 §5.1: the response may carry one too. */
  refreshToken?: string;
}

/** The tokens of a token response body: the access token (if any) and a non-empty refresh token. */
function tokensOfBody(body: unknown): IssuedTokens | undefined {
  const { access_token: access, refresh_token: refresh } = (body ?? {}) as {
    access_token?: unknown;
    refresh_token?: unknown;
  };
  if (typeof access !== "string" || !access) return undefined;
  return {
    accessToken: access,
    ...(typeof refresh === "string" && refresh && refresh !== access
      ? { refreshToken: refresh }
      : {}),
  };
}

/** Why a token response is no use to this client, in the few ways it can be. */
type Refusal = "no_token" | "bad_token" | "expiry" | "token_type" | "id_token" | "unreadable";

/** What each `Refusal` says to a person, after "gxy can't use:". */
const REFUSAL_TEXT: Record<Refusal, string> = {
  no_token: "the response had no access token",
  bad_token: "the access token has spaces or characters gxy cannot store",
  expiry: "its expiry time is missing or invalid",
  token_type: "its token type is not one gxy supports",
  id_token: "its ID token failed gxy's checks",
  unreadable: "the response was not in a form gxy can read",
};

/** `toGrant` refusing a response, with the reason. Never carries the token. */
class Unusable extends AuthError {
  constructor(readonly reason: Refusal) {
    super("protocol", REFUSAL_TEXT[reason]);
    this.name = "Unusable";
  }
}

/**
 * Why openid-client rejected a token response, from its own messages. They are fixed strings that
 * name the property at fault (`"response" body "expires_in" property must be a number`) and never
 * hold the body, so reading them cannot reveal a token, and only the `Refusal` they map to is kept.
 */
function refusalOf(err: unknown): Refusal {
  const text: string[] = [];
  for (let e: unknown = err, i = 0; e instanceof Error && i < 5; e = e.cause, i++)
    text.push(e.message);
  const all = text.join(" ");
  if (/token_type/.test(all)) return "token_type";
  if (/expires_in/.test(all)) return "expiry";
  if (/id_token|ID Token|JWT/.test(all)) return "id_token";
  if (/access_token/.test(all)) return "no_token";
  return "unreadable";
}

/** The part of a failed poll that the person is told, kept apart from how it is worded. */
function whyFailed(
  err: unknown,
  requestTimeoutMs: number,
): Extract<PollEvent, { kind: "retry" }>["why"] {
  const response = responseOf(err);
  if (response && retryableStatus(response)) return { type: "status", status: response.status };
  if (isRequestTimeout(err)) return { type: "timeout", limitMs: requestTimeoutMs };
  return {
    type: "network",
    detail: err instanceof Error ? messageOf(rootCause(err)) : "unknown error",
  };
}

function toGrant(tokens: client.TokenEndpointResponse, requested: string[]): TokenGrant {
  if (typeof tokens.access_token !== "string" || !tokens.access_token) {
    throw new Unusable("no_token");
  }
  if (!isPlainToken(tokens.access_token)) {
    // Never echo it: it is a secret, and it is not a token we can use.
    throw new Unusable("bad_token");
  }
  // RFC 6749 §5.1: `scope` is omitted when it equals what was requested.
  const scopes =
    typeof tokens.scope === "string" ? tokens.scope.split(/\s+/).filter(Boolean) : [...requested];
  // Absent is a token with no expiry; present must be a positive finite number of seconds, since
  // zero or less would store a login that has already expired and a huge one would break the date.
  const rawExpiresIn: unknown = tokens.expires_in;
  let expiresIn: number | undefined;
  if (rawExpiresIn !== undefined && rawExpiresIn !== null) {
    if (typeof rawExpiresIn !== "number" || !Number.isFinite(rawExpiresIn) || rawExpiresIn <= 0) {
      throw new Unusable("expiry");
    }
    expiresIn = Math.min(rawExpiresIn, MAX_TOKEN_LIFETIME_S);
  }
  // A `refresh_token`, if the server sends one, is not kept. Galaxy's token endpoint issues none
  // (galaxyproject/galaxy#24830), so a device login lasts until `expires_in`, then needs `gxy auth
  // login` again. It is not revoked either: RFC 7009 §2.1 lets a server invalidate the access tokens
  // of the same grant when their refresh token is revoked, which would end the login just made. If
  // Galaxy starts issuing them, this is where to keep one (stored like the access token), refresh
  // shortly before expiry and on a 401, and offer an opt-in like gh's `gxy auth login --expiring`.
  // A refused token is still revoked along with its refresh token (`refuseTokens`).
  return {
    accessToken: tokens.access_token,
    ...(expiresIn !== undefined ? { expiresIn } : {}),
    scopes,
  };
}

type Phase = "discovery" | "device" | "poll" | "revoke";

/** What was being asked, for the sentence that names a 5xx. */
const ASKING: Record<Phase, string> = {
  discovery: "when asked for its OAuth metadata",
  device: "when asked for a login code",
  poll: "when polled for the login",
  revoke: "when asked to revoke the token",
};

/**
 * The server answered 5xx or 429: it is there but not ready. That is the network failing, not a
 * server that breaks the protocol, so it is exit 69 and worth retrying, and it is marked as
 * answered so the CLI does not suggest a proxy that was ignored. A 5xx may be a restart. A 429 is
 * the server asking us to slow down, so it says that, in the words `whoami` uses for it.
 */
function unavailable(status: number, what: string, baseUrl: string, err: unknown): AuthError {
  const message =
    status === 429
      ? `${baseUrl} is rate-limiting requests (HTTP 429). Wait a minute and try again.`
      : `${baseUrl} answered ${status} ${what}. It may be restarting; try again in a moment.`;
  return markAnswered(new AuthError("network", message, causeOf(err)), status);
}

/**
 * What a bad answer to the well-known URL means. Only "there is no such document" is
 * `unsupported`, which a caller can turn into the hint to paste a key: a 404 (what Galaxy 26.1 sends)
 * or a 200 that is not JSON (a web page standing in for it). A proxy that is briefly down
 * (5xx, 429) is not a Galaxy without the feature, so it is a network failure to retry; a redirect
 * is somewhere else's answer and never followed with anything attached, so it is a protocol
 * matter and names where it pointed.
 */
function mapDiscoveryResponse(err: client.ClientError, baseUrl: string, detail: string): AuthError {
  const response = responseOf(err);
  if (
    err.code === "OAUTH_RESPONSE_IS_NOT_JSON" ||
    response?.status === 404 ||
    response?.status === 410
  ) {
    return new AuthError(
      "unsupported",
      `${baseUrl} publishes no OAuth metadata (${detail}).`,
      causeOf(err),
    );
  }
  if (!response) {
    return new AuthError("protocol", `${baseUrl} answered unexpectedly (${detail}).`, causeOf(err));
  }
  const { status } = response;
  if (retryableStatus(response)) return unavailable(status, ASKING.discovery, baseUrl, err);
  if (status >= 300 && status < 400) {
    const location = response.headers.get("location");
    let where = "somewhere else";
    try {
      if (location) where = new URL(location, baseUrl).host;
    } catch {
      /* keeps "somewhere else" */
    }
    return new AuthError(
      "protocol",
      `${baseUrl} redirected (${status}) its OAuth metadata to ${sanitize(where)} instead of serving it. Check the Galaxy URL (http versus https, or a missing path prefix).`,
      causeOf(err),
    );
  }
  // Marked, so that `login` can tell a 403 for everything (a firewall) from one for this path.
  return markAnswered(
    new AuthError(
      "protocol",
      `${baseUrl} answered ${status} when asked for its OAuth metadata.`,
      causeOf(err),
    ),
    status,
  );
}

/**
 * Turn whatever openid-client threw into an `AuthError` of the right kind. The cause it keeps is
 * the scrubbed one from `causeOf`, never the error itself (see there).
 */
function mapError(
  err: unknown,
  phase: Phase,
  baseUrl: string,
  requestTimeoutMs: number,
): AuthError {
  if (err instanceof AuthError) return err;
  // Server text reaches these messages (error texts, response excerpts), and they get printed.
  const detail = err instanceof Error ? messageOf(err) : sanitize(String(err));
  const cause = causeOf(err);

  if (err instanceof client.ResponseBodyError) {
    // oauth4webapi reads an OAuth error body only for a 4xx, so the one retryable status that
    // arrives here is 429. A 503 with an OAuth error body is `OAUTH_RESPONSE_IS_NOT_CONFORM` with
    // the `Response` as its cause, and is handled below. Either way it is the server being
    // unavailable, not a refusal.
    if (retryableStatus(err.response)) {
      return unavailable(err.response.status, ASKING[phase], baseUrl, err);
    }
    switch (err.error) {
      case "access_denied":
        return new AuthError("denied", "The login was denied on the approval page.", cause);
      case "expired_token":
        return new AuthError("expired", "The login code expired before it was approved.", cause);
      default:
        return new AuthError(
          "protocol",
          `${baseUrl} refused the request: ${sanitize(err.error)}${err.error_description ? ` (${sanitize(err.error_description)})` : ""}.`,
          cause,
        );
    }
  }

  if (err instanceof client.ClientError) {
    // openid-client's own per-request limit (`requestTimeoutMs`): no complete answer, in any phase.
    if (isRequestTimeout(err)) {
      return new AuthError(
        "network",
        `${baseUrl} did not answer within ${requestTimeoutMs / 1000} s. Check the connection and try again.`,
        cause,
      );
    }
    if (isCutOff(err)) {
      return new AuthError("network", describeNetworkError(err, baseUrl), cause);
    }
    switch (err.code) {
      case "OAUTH_JSON_ATTRIBUTE_COMPARISON_FAILED":
        return new AuthError(
          "insecure",
          `${baseUrl} publishes OAuth metadata for a different issuer, so it cannot be trusted.`,
          cause,
        );
      case "OAUTH_HTTP_REQUEST_FORBIDDEN":
      case "OAUTH_REQUEST_PROTOCOL_FORBIDDEN":
        return new AuthError("insecure", `Refusing plain http to ${baseUrl}.`, cause);
      case "OAUTH_RESPONSE_IS_NOT_CONFORM":
      case "OAUTH_RESPONSE_IS_NOT_JSON": {
        if (phase === "discovery") return mapDiscoveryResponse(err, baseUrl, detail);
        const answer = responseOf(err);
        if (answer && retryableStatus(answer))
          return unavailable(answer.status, ASKING[phase], baseUrl, err);
        return new AuthError("protocol", `${baseUrl} answered unexpectedly (${detail}).`, cause);
      }
      case undefined: // a ClientError without a code is the same as one with a code not listed
      default:
        return new AuthError(
          "protocol",
          `${baseUrl} sent a response that does not follow the OAuth specs (${detail}).`,
          cause,
        );
    }
  }

  // fetch failures (refused, DNS, reset, timeout) surface as TypeError or a timeout DOMException.
  if (
    err instanceof TypeError ||
    (err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError"))
  ) {
    return new AuthError("network", describeNetworkError(err, baseUrl), cause);
  }
  return new AuthError("protocol", `Unexpected failure talking to ${baseUrl}: ${detail}.`, cause);
}
