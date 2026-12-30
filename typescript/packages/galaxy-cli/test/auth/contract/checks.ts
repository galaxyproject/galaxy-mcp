/**
 * What `gxy auth`'s device login needs from a Galaxy, as checks over HTTP. Each check throws a
 * `ContractViolation` that says what the server did and which RFC, or which rule of gxy's, it
 * breaks, and returns normally when the server meets the contract. They use plain `fetch` and
 * nothing from `src/`, so they judge a server, not our client.
 *
 * An answer that settles nothing (a 503 while asking who a token belongs to) is a plain `Error`,
 * never a pass.
 *
 * Three things are checked, each one a place a server can fail an RFC client that the rest of our
 * tests (which run against a fake that behaves) cannot show:
 *
 * 1. The metadata is where RFC 8414 §3 says (`fetchMetadata`).
 * 2. The metadata advertises `revocation_endpoint`, and RFC 7009 revocation of a token works
 *    (`checkRevocationAdvertised`, `checkRevocationWorks`).
 * 3. `token_type` is honest: the scheme it names is one the token is accepted in
 *    (`checkTokenTypeHonest`).
 *
 * As in gxy, no request that carries a token or a device code leaves the Galaxy's own origin,
 * follows a redirect, or goes over plain http to another machine.
 *
 * `device-flow-server.contract.test.ts` runs them against the fake Galaxy, or against a real one.
 */

/** A server that does not meet the contract. The message starts with the rule it breaks. */
export class ContractViolation extends Error {
  override name = "ContractViolation";
}

export interface Metadata {
  issuer: string;
  device_authorization_endpoint?: string;
  token_endpoint?: string;
  revocation_endpoint?: string;
  [key: string]: unknown;
}

/** A token response, as far as the checks read it. */
export interface Grant {
  access_token: string;
  token_type?: string;
}

const WELL_KNOWN = "/.well-known/oauth-authorization-server";
const CLIENT_ID = "galaxy-cli";
const DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code";

/** How long one request may take: a server that never answers must not hold the suite. */
const REQUEST_TIMEOUT_MS = 30_000;

/** Every request here goes through this: it follows no redirect, and it ends. */
const request = (url: string, init: RequestInit = {}) =>
  fetch(url, { ...init, redirect: "manual", signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });

const post = (url: string, fields: Record<string, string>) =>
  request(url, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams(fields).toString(),
  });

/** gxy's rule for any URL it sends a token or a person to: https, or http to this machine. */
const isSecure = (u: URL) =>
  u.protocol === "https:" ||
  (u.protocol === "http:" && /^(?:localhost|\[::1\]|127(?:\.\d{1,3}){3})$/.test(u.hostname));

/**
 * Where RFC 8414 §3.1 says the metadata of `baseUrl` lives: `/.well-known/oauth-authorization-server`
 * with the issuer's path appended, so a Galaxy at `https://host/galaxy` has it at
 * `https://host/.well-known/oauth-authorization-server/galaxy`.
 */
export function metadataUrl(baseUrl: string): string {
  const u = new URL(baseUrl);
  return `${u.origin}${WELL_KNOWN}${u.pathname.replace(/\/+$/, "")}`;
}

/**
 * Contract 1. The metadata is served at the RFC 8414 location for the issuer, including the
 * path-inserted form for a Galaxy under a prefix, and its `issuer` is the Galaxy's own URL.
 */
export async function fetchMetadata(baseUrl: string): Promise<Metadata> {
  if (!isSecure(new URL(baseUrl)))
    throw new ContractViolation(
      `gxy's own rule: ${baseUrl} is plain http, so the token could be read on the way. gxy refuses it.`,
    );
  const url = metadataUrl(baseUrl);
  const hint = new URL(baseUrl).pathname.replace(/\/+$/, "")
    ? ` The issuer has a path, so RFC 8414 §3.1 inserts it after the well-known string; serving the document only inside the prefix (${baseUrl.replace(/\/+$/, "")}${WELL_KNOWN}) leaves every RFC 8414 client unable to find it.`
    : "";
  let res: Response;
  try {
    res = await request(url, { headers: { accept: "application/json" } });
  } catch (e) {
    throw new ContractViolation(
      `RFC 8414 §3.1: could not reach the metadata at ${url}: ${e instanceof Error ? e.message : String(e)}`,
    );
  }
  if (res.status !== 200)
    throw new ContractViolation(
      `RFC 8414 §3.1: expected the authorization server metadata at ${url}, got HTTP ${res.status}.${hint}`,
    );
  let metadata: Metadata;
  try {
    metadata = (await res.json()) as Metadata;
  } catch {
    throw new ContractViolation(`RFC 8414 §3.2: ${url} answered 200, but not with JSON.`);
  }
  if (typeof metadata.issuer !== "string")
    throw new ContractViolation(`RFC 8414 §2: the metadata at ${url} has no "issuer".`);
  // §3.3: the issuer in the document must be the one the document was fetched for. Compared as gxy
  // compares them, as URLs: "https://host/" is "https://host", but "/galaxy/" is not "/galaxy".
  const expected = new URL(baseUrl.replace(/\/+$/, "")).href;
  if (!URL.canParse(metadata.issuer) || new URL(metadata.issuer).href !== expected)
    throw new ContractViolation(
      `RFC 8414 §3.3: the metadata at ${url} says issuer "${metadata.issuer}", not "${baseUrl.replace(/\/+$/, "")}".`,
    );
  for (const [field, rfc] of [
    ["device_authorization_endpoint", "RFC 8628 §4"],
    ["token_endpoint", "RFC 8414 §2"],
  ] as const)
    if (typeof metadata[field] !== "string")
      throw new ContractViolation(
        `${rfc}: the metadata at ${url} has no "${field}", so a client cannot run a device login.`,
      );
  const grants = metadata.grant_types_supported;
  if (Array.isArray(grants) && !grants.includes(DEVICE_GRANT))
    throw new ContractViolation(
      `RFC 8414 §2: the metadata at ${url} lists its grant types without "${DEVICE_GRANT}", though it has a device_authorization_endpoint.`,
    );
  for (const field of [
    "device_authorization_endpoint",
    "token_endpoint",
    "revocation_endpoint",
  ] as const) {
    const value = metadata[field];
    if (typeof value !== "string") continue;
    if (!URL.canParse(value) || new URL(value).origin !== new URL(baseUrl).origin)
      throw new ContractViolation(
        `gxy's own rule: "${field}" is ${value}, which is not on ${new URL(baseUrl).origin}. gxy refuses it, so that no token or code can reach another host.`,
      );
  }
  return metadata;
}

/**
 * Contract 2a. The metadata advertises where a token is revoked. RFC 8414 §2 makes the field
 * optional, so a server without it breaks no RFC: gxy needs it, for `gxy auth logout`.
 */
export function checkRevocationAdvertised(metadata: Metadata): void {
  if (typeof metadata.revocation_endpoint !== "string")
    throw new ContractViolation(
      `gxy needs RFC 7009 revocation: the metadata has no "revocation_endpoint", so a client cannot take a token back. \`gxy auth logout\` can then only forget the token locally, which stays valid on the server.`,
    );
}

/** Galaxy's `err_code` for a request it takes for nobody's (`USER_NO_API_KEY`). */
const NOBODY = 403001;

/**
 * The user a key identifies, or `null` when Galaxy takes it for nobody: an anonymous 200, a 401, or a
 * 403 that says so. Any other answer does not say whose the key is, so it throws. Neither a 503 nor
 * a 403 for a missing scope (RFC 6750 §3.1) may read as "revoked".
 */
export async function whoami(
  baseUrl: string,
  headers: Record<string, string>,
): Promise<string | null> {
  const res = await request(`${baseUrl.replace(/\/+$/, "")}/api/users/current`, { headers });
  if (res.status === 401) return null;
  const body = (await res.json().catch(() => null)) as {
    username?: unknown;
    email?: unknown;
    err_code?: unknown;
  } | null;
  if (res.status === 403) {
    if (body?.err_code === NOBODY) return null;
    throw new Error(
      `Galaxy refuses /api/users/current to this token (HTTP 403, err_code ${String(body?.err_code)}), which gxy reads after a login. The token may lack the scope for it: set GXY_CONTRACT_SCOPE.`,
    );
  }
  if (res.status !== 200 || body === null)
    throw new Error(
      `Galaxy answered HTTP ${res.status}${res.status === 200 ? " without JSON" : ""} when asked whose token this is, which settles nothing. Run the suite again.`,
    );
  // As gxy reads it: a user has a username or, failing that, an email. The anonymous record has neither.
  for (const name of [body.username, body.email]) if (typeof name === "string" && name) return name;
  return null;
}

/** The user of a token `gxy` can use: Galaxy takes it in `x-api-key`, the only header the client sends. */
async function requireUsableAsApiKey(baseUrl: string, token: string): Promise<string> {
  const user = await whoami(baseUrl, { "x-api-key": token });
  if (user === null)
    // Not a verdict on the server: the suite was given a token Galaxy does not know.
    throw new Error(
      `Galaxy does not know the token as x-api-key, so nothing can be checked with it.`,
    );
  return user;
}

/**
 * Contract 2b. RFC 7009 revocation of an issued token succeeds (200, §2.2), the token is rejected
 * afterwards however it is sent, and revoking it again is a 200 too, which a repeated
 * `gxy auth logout` relies on. This kills the token it is given.
 */
export async function checkRevocationWorks(
  baseUrl: string,
  metadata: Metadata,
  grant: Grant,
): Promise<void> {
  checkRevocationAdvertised(metadata);
  await requireUsableAsApiKey(baseUrl, grant.access_token);
  const asBearer = { authorization: `Bearer ${grant.access_token}` };
  const workedAsBearer = (await whoami(baseUrl, asBearer)) !== null;
  const revoke = () =>
    post(metadata.revocation_endpoint!, {
      token: grant.access_token,
      token_type_hint: "access_token",
      client_id: CLIENT_ID,
    });
  const first = await revoke();
  if (first.status !== 200)
    throw new ContractViolation(
      `RFC 7009 §2.2: revoking a valid token at ${metadata.revocation_endpoint} answered HTTP ${first.status}, not 200.`,
    );
  if ((await whoami(baseUrl, { "x-api-key": grant.access_token })) !== null)
    throw new ContractViolation(
      `RFC 7009 §2.2: the token still identifies a user after the revocation endpoint accepted it.`,
    );
  if (workedAsBearer && (await whoami(baseUrl, asBearer)) !== null)
    throw new ContractViolation(
      `RFC 7009 §2.2: the revoked token is rejected as x-api-key, but still identifies a user as Bearer.`,
    );
  const second = await revoke();
  if (second.status !== 200)
    throw new ContractViolation(
      `RFC 7009 §2.2: revoking a token that is already revoked answered HTTP ${second.status}, not 200.`,
    );
}

/**
 * Contract 3. `token_type` is present (RFC 6749 §5.1) and names a scheme the token works in. For
 * `Bearer`, that is `Authorization: Bearer <token>` (RFC 6750 §2.1), and it has to identify the same
 * user as `x-api-key` does. No other type is registered that would fit a Galaxy token, so any other
 * is reported too.
 */
export async function checkTokenTypeHonest(baseUrl: string, grant: Grant): Promise<void> {
  const owner = await requireUsableAsApiKey(baseUrl, grant.access_token);
  if (typeof grant.token_type !== "string")
    throw new ContractViolation(
      `RFC 6749 §5.1: the token response has no "token_type", which it must have.`,
    );
  if (grant.token_type.toLowerCase() !== "bearer")
    throw new ContractViolation(
      `RFC 6749 §7.1: the token response says token_type "${grant.token_type}", a scheme this suite cannot present. Only Bearer is defined for Galaxy.`,
    );
  const user = await whoami(baseUrl, {
    authorization: `Bearer ${grant.access_token}`,
  });
  if (user === null)
    throw new ContractViolation(
      `RFC 6750 §2.1: the token response says token_type "${grant.token_type}", but Galaxy does not accept the token as "Authorization: Bearer <token>" (it does as x-api-key). A client that sends what token_type says is refused.`,
    );
  if (user !== owner)
    throw new ContractViolation(
      `RFC 6750 §2.1: the token identifies "${user}" as Bearer but "${owner}" as x-api-key.`,
    );
}

/** The JSON object a response carries, or a violation of `rfc` that says it carries none. */
async function jsonObject(res: Response, rfc: string): Promise<Record<string, unknown>> {
  const body: unknown = await res.json().catch(() => null);
  if (typeof body !== "object" || body === null)
    throw new ContractViolation(`${rfc}: HTTP ${res.status} at ${res.url} without a JSON object.`);
  return body as Record<string, unknown>;
}

/**
 * Run the RFC 8628 device flow with plain `fetch` and return the token response. `onUserCode`
 * is told the user code and where to enter it, and has to get it approved (a person in a browser,
 * or the fake's `approve`). A login that is denied or runs out is a plain `Error`: it is the
 * person's doing, not the server's.
 */
export async function obtainGrant(
  metadata: Metadata,
  onUserCode: (d: { user_code: string; verification_uri: string }) => void | Promise<void>,
  {
    timeoutMs = 15 * 60_000,
    scope,
    minIntervalMs = 1000,
  }: { timeoutMs?: number; scope?: string; minIntervalMs?: number } = {},
): Promise<Grant> {
  const started = await post(metadata.device_authorization_endpoint!, {
    client_id: CLIENT_ID,
    ...(scope ? { scope } : {}),
  });
  if (started.status !== 200)
    throw new ContractViolation(
      `RFC 8628 §3.2: the device authorization request answered HTTP ${started.status}, not 200.`,
    );
  const d = await jsonObject(started, "RFC 8628 §3.2");
  for (const [field, type] of [
    ["device_code", "string"],
    ["user_code", "string"],
    ["verification_uri", "string"],
    ["expires_in", "number"],
  ] as const)
    if (typeof d[field] !== type)
      throw new ContractViolation(
        `RFC 8628 §3.2: the device authorization response has no "${field}" that is a ${type}.`,
      );
  const page = URL.canParse(d.verification_uri as string)
    ? new URL(d.verification_uri as string)
    : null;
  if (!page || page.origin !== new URL(metadata.issuer).origin || !isSecure(page))
    throw new ContractViolation(
      `gxy's own rule: the code is to be entered at ${JSON.stringify(d.verification_uri)}, which is not an https page on ${new URL(metadata.issuer).origin}. gxy stops the login.`,
    );
  const deadline = Date.now() + Math.min(timeoutMs, (d.expires_in as number) * 1000);
  await onUserCode({ user_code: d.user_code as string, verification_uri: page.href });
  // gxy's bounds: whatever the server asks for, no faster than once a second (the fake's tests
  // lower that) and no slower than once a minute. This may be somebody's real server.
  const askedS = typeof d.interval === "number" && d.interval >= 0 ? d.interval : 5;
  let intervalMs = Math.max(minIntervalMs, Math.min(askedS, 60) * 1000);
  let waitMs = intervalMs;
  let failures = 0;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, waitMs));
    waitMs = intervalMs;
    const res = await post(metadata.token_endpoint!, {
      client_id: CLIENT_ID,
      grant_type: DEVICE_GRANT,
      device_code: d.device_code as string,
    });
    // A proxy's 502 or a rate limit's 429 is not an answer about the login: poll again, as gxy
    // does, and like gxy give up after ten of them in a row.
    if (res.status >= 500 || res.status === 429) {
      if (++failures >= 10)
        throw new Error(
          `The token endpoint answered HTTP ${res.status} to ${failures} polls in a row, so nothing was checked.`,
        );
      const retryAfterS = Number(res.headers.get("retry-after") ?? 0);
      if (retryAfterS > 0) waitMs = Math.max(waitMs, Math.min(retryAfterS, 60) * 1000);
      continue;
    }
    failures = 0;
    const body = await jsonObject(res, "RFC 8628 §3.5");
    if (res.status === 200) {
      if (typeof body.access_token !== "string")
        throw new ContractViolation(`RFC 6749 §5.1: the token response has no "access_token".`);
      return body as unknown as Grant;
    }
    if (body.error === "authorization_pending") continue;
    if (body.error === "slow_down") {
      intervalMs += 5000;
      waitMs = intervalMs;
      continue;
    }
    if (body.error === "access_denied" || body.error === "expired_token")
      throw new Error(`The device login ended with "${body.error}", so nothing was checked.`);
    throw new ContractViolation(
      `RFC 8628 §3.5: the token request answered HTTP ${res.status} ${JSON.stringify(body.error)} instead of a token.`,
    );
  }
  throw new Error("The device login was not approved in time, so nothing was checked.");
}
