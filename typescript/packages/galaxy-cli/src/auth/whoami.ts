import { createGalaxyContext, getUser } from "@galaxyproject/galaxy-ops";
import { untilAborted } from "./abort";
import { Scrubber } from "./debug";
import { blockedBy, describeNetworkError, isBlocked, markAnswered, serverSaid } from "./network";
import { sanitize } from "./sanitize";
import { withSlowNotice } from "./slow-request";
import { isPlainToken } from "./token-shape";
import { AuthError, type BaseUrl, type RequestHooks, type WhoAmI } from "./types";
import { USER_AGENT } from "./user-agent";

type FetchImpl = typeof fetch;

/** For each request `whoami` makes: a Galaxy or proxy that accepts the connection and stalls must not hang a script. */
export const REQUEST_TIMEOUT_MS = 15_000;

/**
 * Check, with no credentials at all, that `baseUrl` is a Galaxy's API before any token is
 * sent there. A Galaxy behind a `remote_user` proxy answers an HTML login page, and a wrong
 * URL often redirects (http to https, a missing path prefix): sending a key along would hand
 * it to whatever answers. Redirects are never followed; the `Location` is offered as a fix.
 *
 * `/api/version` is the question because Galaxy answers it to anyone, with JSON that carries
 * `version_major`. A 200 alone proves nothing: a login page is a 200 too. A 5xx says nothing about
 * the address: the Galaxy, or the proxy in front of it, is down, so that is a `network` error. So is
 * a 403 that Galaxy did not write (`isBlocked`): a firewall that limits requests answers that way.
 */
export async function probeGalaxy(
  baseUrl: BaseUrl,
  fetchImpl: FetchImpl = globalThis.fetch,
  signal?: AbortSignal,
  timeoutMs: number = REQUEST_TIMEOUT_MS,
): Promise<void> {
  const url = `${baseUrl}/api/version`;
  let res: Response;
  try {
    res = await fetchImpl(url, {
      redirect: "manual",
      headers: { accept: "application/json", "user-agent": USER_AGENT },
      signal: signal
        ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)])
        : AbortSignal.timeout(timeoutMs),
    });
  } catch (e) {
    if (signal?.aborted) throw signal.reason ?? e;
    throw new AuthError(
      "network",
      describeNetworkError(e instanceof Error ? e : new Error(String(e)), baseUrl, timeoutMs),
      { cause: e },
    );
  }
  if (res.status >= 300 && res.status < 400) {
    const where = res.headers.get("location");
    throw new AuthError(
      "protocol",
      `${baseUrl} redirects (HTTP ${res.status}) instead of answering, so no token was sent.` +
        (where ? ` Did you mean the address it points to: ${stripToApiBase(where, baseUrl)}?` : ""),
    );
  }
  let body: { version_major?: unknown } | null | undefined;
  try {
    body = (await res.json()) as typeof body;
  } catch (e) {
    if (signal?.aborted) throw signal.reason ?? e;
    // `SyntaxError` is a whole body that is not JSON. Anything else is a body that never finished
    // arriving (a reset, or the timeout), which says nothing about the address. Nor can it be said who
    // sent a 403 without it.
    if ((res.ok || res.status === 403) && !(e instanceof SyntaxError)) {
      throw new AuthError(
        "network",
        describeNetworkError(e instanceof Error ? e : new Error(String(e)), baseUrl, timeoutMs),
        { cause: e },
      );
    }
    body = undefined;
  }
  if (res.status >= 500) {
    const said = serverSaid(body);
    throw markAnswered(
      new AuthError(
        "network",
        `${baseUrl} answered HTTP ${res.status}. It may be down or restarting; try again later. No token was sent.` +
          (said ? ` ${said}` : ""),
      ),
      res.status,
    );
  }
  if (isBlocked(res.status, body)) {
    throw markAnswered(
      new AuthError(
        "network",
        `${blockedBy(baseUrl)} Wait a few minutes and try again. If it keeps happening, check the address, or ask the people who run that Galaxy. No token was sent.`,
      ),
      res.status,
    );
  }
  // Both halves count: an error page can be JSON, and a login page can be a 200.
  if (!res.ok || typeof body?.version_major !== "string") {
    throw new AuthError(
      "protocol",
      `${baseUrl} does not look like a Galaxy API (GET /api/version gave HTTP ${res.status} without a Galaxy version). ` +
        "Check the address, including any path prefix. No token was sent.",
    );
  }
}

/** A redirect target as a base URL suggestion: resolved against the request, `/api/version` removed. */
function stripToApiBase(location: string, baseUrl: string): string {
  try {
    const u = new URL(location, `${baseUrl}/api/version`);
    return `${u.origin}${u.pathname.replace(/\/api\/version\/?$/, "").replace(/\/+$/, "")}`;
  } catch {
    return "(unreadable)";
  }
}

/** One probe per Galaxy, shared by every `whoami` call that needs it; see `createWhoami`. */
interface SharedProbe {
  controller: AbortController;
  /** Calls still waiting on it. */
  waiters: number;
  settled: boolean;
  done: Promise<void>;
}

const NOT_LOGGED_IN =
  "Galaxy did not accept the token: it may be invalid, replaced by a newer API key, expired, or belong to a deactivated account.";

/**
 * Ask Galaxy whose token this is, through galaxy-ops' `get_user` (`GET /api/users/current`,
 * which never follows a redirect). Galaxy 26.1 answers a key it does not know with 200 and an
 * anonymous record that has no `username`, so a 200 is the shape of the answer rather than
 * the answer: success means a real user, JSON with an `id` and a `username` or `email`.
 * The version probe runs first, once per Galaxy, so a token never reaches a non-Galaxy.
 *
 * The token goes out as `x-api-key`, as it does for every operation (galaxy-ops builds the
 * request), so what this accepts is what `gxy <operation>` will be able to use.
 */
export function createWhoami(
  fetchImpl: FetchImpl = globalThis.fetch,
  timeoutMs: number = REQUEST_TIMEOUT_MS,
  slowAfterMs?: number,
) {
  const probed = new Map<string, SharedProbe>();
  return async function whoami(
    baseUrl: BaseUrl,
    token: string,
    signal?: AbortSignal,
    hooks?: RequestHooks,
  ): Promise<WhoAmI> {
    // The probe and the user lookup are two requests, each told about if it is slow, and each
    // limited to `timeoutMs`.
    const fetchNoticed = withSlowNotice(fetchImpl, {
      limitMs: timeoutMs,
      afterMs: slowAfterMs,
      onSlow: hooks?.onSlowRequest,
    });
    let probe = probed.get(baseUrl);
    if (!probe) {
      // The probe is shared, so one caller's cancel must not poison it for the next: it has its
      // own controller, and a caller that is cancelled just stops waiting. When the last waiter
      // has gone it is aborted, though, or a Galaxy that never answers would keep the process
      // alive after Ctrl-C until the probe's own timeout.
      const shared: SharedProbe = {
        controller: new AbortController(),
        waiters: 0,
        settled: false,
        done: Promise.resolve(),
      };
      shared.done = probeGalaxy(baseUrl, fetchNoticed, shared.controller.signal, timeoutMs);
      probed.set(baseUrl, shared);
      shared.done.then(
        () => {
          shared.settled = true;
        },
        () => {
          shared.settled = true;
          if (probed.get(baseUrl) === shared) probed.delete(baseUrl);
        },
      );
      probe = shared;
    }
    const waiting = probe;
    waiting.waiters++;
    try {
      await untilAborted(waiting.done, signal);
    } finally {
      waiting.waiters--;
      if (waiting.waiters === 0 && !waiting.settled) {
        waiting.controller.abort();
        if (probed.get(baseUrl) === waiting) probed.delete(baseUrl);
      }
    }
    signal?.throwIfAborted();

    // As `fetch` trims a header's value: a key read from a file often ends in a line break, and
    // operations work with one.
    const sent = token.replace(/^[\t\n\r ]+|[\t\n\r ]+$/g, "");
    // No header can carry it, and the error for trying quotes it in full. `login` refuses such a key,
    // but one from GALAXY_API_KEY or a hand-edited `hosts.yml` gets this far.
    if (!isPlainToken(sent)) throw new AuthError("not_logged_in", NOT_LOGGED_IN);

    const ctx = createGalaxyContext({
      baseUrl,
      apiKey: sent,
      fetchImpl: (input, init) => {
        // galaxy-ops knows nothing of our signal, timeout or User-Agent, so all three go on here.
        const timeout = AbortSignal.timeout(timeoutMs);
        const req = new Request(input, {
          ...init,
          signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
        });
        req.headers.set("user-agent", USER_AGENT);
        return fetchNoticed(req);
      },
    });
    let user: Awaited<ReturnType<typeof getUser>>;
    try {
      user = await getUser({}, ctx);
    } catch (e) {
      if (signal?.aborted) throw signal.reason ?? e;
      throw mapFailure(e, baseUrl, sent, timeoutMs);
    }
    const u = user as { id?: unknown; username?: unknown; email?: unknown; is_admin?: unknown };
    const name =
      typeof u.username === "string" && u.username
        ? u.username
        : typeof u.email === "string"
          ? u.email
          : "";
    if (typeof u.id !== "string" || !u.id || !name)
      throw new AuthError("not_logged_in", NOT_LOGGED_IN);
    return {
      username: name,
      ...(typeof u.email === "string" && u.email ? { email: u.email } : {}),
      isAdmin: u.is_admin === true,
    };
  };
}

/** A reply's body as JSON, or undefined when it is not. */
function parsed(bodyText: string | undefined): unknown {
  try {
    return JSON.parse(bodyText ?? "");
  } catch {
    return undefined;
  }
}

/**
 * `serverSaid` for the reply to the user lookup, unless it repeats the token that was sent. Checked
 * once decoded and cleaned, which can put a token back together, and before spaces and the cap can
 * break one up.
 */
function replySaid(bodyText: string | undefined, token: string): string | undefined {
  const body = parsed(bodyText) as { err_msg?: unknown } | null | undefined;
  if (body === undefined) return undefined;
  const scrubber = new Scrubber();
  scrubber.add(token);
  // Far past what `serverSaid` shows, so a token that starts there is seen whole.
  const text = sanitize(String(body?.err_msg).slice(0, 10_000)).replace(/\s+/g, "");
  return scrubber.mask(text) === text ? serverSaid(body) : undefined;
}

function mapFailure(e: unknown, baseUrl: string, token: string, timeoutMs: number): AuthError {
  const err = e as {
    kind?: string;
    status?: number;
    http?: { status: number | null; bodyText?: string };
  };
  const status = err.status ?? err.http?.status;
  // galaxy-ops gives a `kind` to a request that failed and to an HTTP error, but reads a reply's body
  // outside both, so a body that is cut off or stalls comes through as it was thrown. The token was
  // not refused. A `SyntaxError` is a whole body that is not JSON, which is not a user record.
  const bodyLost = err.kind === undefined && !(e instanceof SyntaxError);
  if (((err.kind === "connection" || bodyLost) && status === undefined) || status === null) {
    // Names NODE_EXTRA_CA_CERTS / NODE_USE_ENV_PROXY, as the OAuth calls do.
    return new AuthError("network", describeNetworkError(e as Error, baseUrl, timeoutMs), {
      cause: e,
    });
  }
  if (typeof status === "number") {
    // The server answered, so these are `network` (retry later) without being a transport failure:
    // `markAnswered` keeps the proxy hint off them.
    if (status >= 500) {
      const said = replySaid(err.http?.bodyText, token);
      return markAnswered(
        new AuthError("network", `${baseUrl} answered HTTP ${status}.${said ? ` ${said}` : ""}`, {
          cause: e,
        }),
        status,
      );
    }
    // Not a refusal of the token: say what it is, or the person re-creates a good key for nothing.
    if (status === 429)
      return markAnswered(
        new AuthError(
          "network",
          `${baseUrl} is rate-limiting requests (HTTP 429). Wait a minute and try again.`,
          { cause: e },
        ),
        status,
      );
    // A firewall's rate limit, say. Galaxy answers a bad key with 401, or a 403 in its own JSON. But a
    // proxy can also put its page over Galaxy's refusal, so the token is not called good either.
    if (isBlocked(status, parsed(err.http?.bodyText)))
      return markAnswered(
        new AuthError(
          "network",
          `${blockedBy(baseUrl)} The token may still be fine, so keep it. Wait a few minutes and try again. If it keeps happening, ask the people who run that Galaxy: a proxy can also hide Galaxy's own refusal of a token.`,
          { cause: e },
        ),
        status,
      );
    // galaxy-ops refuses to follow a redirect with a key on the request, so the key went nowhere
    // else. Not a refusal of the token either: the address is wrong, as the probe says of a redirect.
    if (status >= 300 && status < 400)
      return new AuthError(
        "protocol",
        `${baseUrl} redirects (HTTP ${status}) the user lookup instead of answering, so the token was not sent on. Check the address, including any path prefix.`,
        { cause: e },
      );
    if (status === 404) {
      return new AuthError(
        "protocol",
        `${baseUrl} answered HTTP 404 for the user lookup, so this URL does not look like a Galaxy API. Check the address, including any path prefix.`,
        { cause: e },
      );
    }
  }
  // Galaxy's own refusals, HTML or non-JSON bodies, anything else that is not a user record.
  return new AuthError("not_logged_in", NOT_LOGGED_IN, { cause: e });
}
