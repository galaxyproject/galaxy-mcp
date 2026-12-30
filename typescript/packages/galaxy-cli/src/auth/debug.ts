import { sanitize } from "./sanitize";
import {
  AuthError,
  type AuthDeps,
  type CredentialStore,
  type LoginSummary,
  type PutResult,
  type StoredLogin,
} from "./types";
import type { KeyringBackend } from "./keyring-store";

/**
 * `GXY_DEBUG`: a trace of what `gxy auth` does, safe to paste into an issue.
 *
 * It is modelled on gh's `GH_DEBUG`, with one difference that matters: gh's and the AWS CLI's
 * debug output includes token responses. This one never does, by construction and then again by
 * a scrub:
 *
 * - **By construction.** Nothing here reads a request or a response body, and none of the
 *   functions that format a line takes a header value, a form value or a token. A request is
 *   described by its method, its URL without the query, its status, how long it took and the
 *   response's `content-type` and `content-length`; a POST by the names of its form fields. An
 *   error is described by its class names, `code`s and `AuthError.kind`, never its message.
 * - **By a scrub.** Every line goes through `Scrubber` before it is written. It masks each secret
 *   the command has met (registered the moment it is known: the device code, every token a
 *   response issued, the key that was pasted, whatever a keyring held), in the forms it can take
 *   in a log (raw, URL-encoded, JSON-escaped, base64 at any alignment), then anything shaped like
 *   a Galaxy API key, a JWT or a `Bearer` credential. So a mistake in a later line that does name
 *   a secret still cannot print it.
 *
 * Lines go to stderr, one each, as `[debug +123ms] topic: message`, so a script that captures
 * stdout (`gxy auth token`) never sees them. With the variable unset, `0` or `false`, `createDebug`
 * returns `noDebug` and every wrapper here returns what it was given, so nothing changes.
 */

const MASK = "[masked]";

/** Secrets shorter than this are not masked: they would mangle ordinary words, and real ones are longer. */
const MIN_SECRET_LENGTH = 6;
/** For a secret at least this long, its first and last `FRAGMENT_LENGTH` characters are masked too. */
const FRAGMENT_SECRET_LENGTH = 16;
const FRAGMENT_LENGTH = 8;
/** The shortest base64 slice worth masking. */
const MIN_ENCODED_LENGTH = 8;

/** Forms a secret can take in a log line: raw, URL- and form-encoded, JSON-escaped and base64. */
function variantsOf(secret: string): string[] {
  const out = new Set<string>([
    secret,
    encodeURIComponent(secret),
    encodeURI(secret),
    new URLSearchParams({ a: secret }).toString().slice(2),
    JSON.stringify(secret).slice(1, -1),
  ]);
  // Base64 depends on where the secret starts within its 3-byte group, so each of the three
  // alignments is masked, keeping only the characters that come wholly from the secret's bytes.
  const bytes = Buffer.from(secret, "utf8");
  for (let pad = 0; pad < 3; pad++) {
    const encoded = Buffer.concat([Buffer.alloc(pad), bytes])
      .toString("base64")
      .replace(/=+$/, "");
    const slice = encoded.slice(
      Math.ceil((8 * pad) / 6),
      Math.floor((8 * (pad + bytes.length)) / 6),
    );
    if (slice.length >= MIN_ENCODED_LENGTH) {
      out.add(slice);
      out.add(slice.replace(/\+/g, "-").replace(/\//g, "_"));
    }
  }
  if (secret.length >= FRAGMENT_SECRET_LENGTH) {
    out.add(secret.slice(0, FRAGMENT_LENGTH));
    out.add(secret.slice(-FRAGMENT_LENGTH));
  }
  return [...out].filter((v) => v.length >= MIN_SECRET_LENGTH);
}

/**
 * Shapes that are secrets whether or not this command met them: a Galaxy API key (32 or more hex
 * digits, with or without something next to them), a JWT, and a `Bearer` or `Basic` credential.
 */
const SHAPES: [pattern: RegExp, replacement: string][] = [
  [/\b(Bearer)\s+[^\s"',;]+/gi, `$1 ${MASK}`],
  [/\bBasic\s+[\w+/-]{8,}={0,2}(?![\w+/=-])/g, `Basic ${MASK}`],
  [/eyJ[\w-]+\.[\w-]+\.[\w-]*/g, MASK],
  [/[0-9a-f]{32,}/gi, MASK],
];

/** Masks the secrets a command has met, and the shapes of secrets it has not. */
export class Scrubber {
  private readonly needles = new Set<string>();
  /** Longest first, so a whole secret is masked before any fragment of it. */
  private ordered: string[] = [];
  private dirty = false;

  /** Mask this secret, in every form it can take, from now on. Short or empty values are ignored. */
  add(secret: string | null | undefined): void {
    if (typeof secret !== "string" || secret.length < MIN_SECRET_LENGTH) return;
    for (const v of variantsOf(secret)) this.needles.add(v);
    this.dirty = true;
  }

  mask(text: string): string {
    if (this.dirty) {
      this.ordered = [...this.needles].sort((a, b) => b.length - a.length);
      this.dirty = false;
    }
    let out = text;
    for (const needle of this.ordered) out = out.split(needle).join(MASK);
    for (const [pattern, replacement] of SHAPES) out = out.replace(pattern, replacement);
    return out;
  }
}

/** What the rest of `auth` calls. */
export interface Debug {
  /** Whether `GXY_DEBUG` is on. Wrappers return what they were given when it is not. */
  readonly enabled: boolean;
  /** `GXY_DEBUG=api`: also the names (never the values) of each response's headers. */
  readonly api: boolean;
  /** One line, `[debug +Nms] topic: message`, scrubbed and cleaned of control characters. */
  log(topic: string, message: string): void;
  /** A secret to mask from now on. Call it as soon as one is known. */
  register(...secrets: (string | null | undefined)[]): void;
  /** Start timing something; the returned function logs `topic: what -> outcome (N ms)`. */
  begin(topic: string, what: string): (outcome: string) => void;
  /** An error's kind, code and cause chain (class names and codes only, never a message). */
  error(e: unknown): void;
}

export const noDebug: Debug = {
  enabled: false,
  api: false,
  log: () => {},
  register: () => {},
  begin: () => () => {},
  error: () => {},
};

/** `GXY_DEBUG` is on when it is set to anything but "", "0" or "false". */
export function debugSetting(value: string | undefined): "off" | "on" | "api" {
  if (!value) return "off";
  const v = value.trim().toLowerCase();
  if (v === "" || v === "0" || v === "false") return "off";
  return v === "api" ? "api" : "on";
}

/**
 * The debug log for one command. `stderr` is where lines go (`deps.io.stderr`); `clock` is
 * milliseconds and only differences are used. Disabled, it is `noDebug`.
 */
export function createDebug(
  env: Record<string, string | undefined>,
  stderr: { write(s: string): void },
  clock: () => number = () => performance.now(),
): Debug {
  const setting = debugSetting(env.GXY_DEBUG);
  if (setting === "off") return noDebug;
  const started = clock();
  const scrubber = new Scrubber();
  const log: Debug["log"] = (topic, message) => {
    const ms = Math.round(clock() - started);
    const line = scrubber.mask(sanitize(`${topic}: ${message}`));
    try {
      stderr.write(`[debug +${ms}ms] ${line}\n`);
    } catch {
      /* a closed stderr must not break the command it describes */
    }
  };
  return {
    enabled: true,
    api: setting === "api",
    log,
    register: (...secrets) => {
      for (const s of secrets) scrubber.add(s);
    },
    begin: (topic, what) => {
      const t = clock();
      return (outcome) => {
        log(topic, `${what} -> ${outcome} (${Math.round(clock() - t)} ms)`);
      };
    },
    error: (e) => {
      log("error", describeError(e));
    },
  };
}

/** Class names, `code`s and (for an `AuthError`) its kind down the cause chain: `AuthError kind=network <- TypeError <- Error code=ECONNREFUSED`. */
export function describeError(e: unknown): string {
  const parts: string[] = [];
  let cur: unknown = e;
  for (let i = 0; i < 6 && cur !== undefined; i++) {
    if (!(cur instanceof Error)) {
      parts.push(typeof cur);
      break;
    }
    const { code } = cur as { code?: unknown };
    parts.push(
      [
        sanitize(cur.name).slice(0, 60),
        cur instanceof AuthError ? `kind=${cur.kind}` : undefined,
        typeof code === "string" ? `code=${sanitize(code).slice(0, 60)}` : undefined,
        (cur as { timedOut?: unknown }).timedOut === true ? "timedOut" : undefined,
      ]
        .filter((p) => p !== undefined)
        .join(" "),
    );
    cur = cur.cause;
  }
  return parts.join(" <- ");
}

/**
 * What a failed poll got, as a few words: the OAuth error code when the server sent one
 * (`authorization_pending`, `slow_down`, `access_denied`), the HTTP status when it did not, else
 * the error's class and code. The code is the server's text, so it is shown only if it is shaped
 * like one.
 */
export function pollOutcome(err: unknown): string {
  const e = err as { error?: unknown; response?: { status?: unknown }; cause?: unknown } | null;
  const status = e?.response?.status ?? (e?.cause as { status?: unknown } | undefined)?.status;
  const http = typeof status === "number" ? `HTTP ${status}` : undefined;
  if (typeof e?.error === "string") {
    const code = /^[\w.-]{1,64}$/.test(e.error) ? e.error : "(unrecognised)";
    return `error=${code}${http ? ` (${http})` : ""}`;
  }
  return http ?? describeError(err);
}

/** A URL as it may be shown: no user, password, query or fragment. A query is marked, not shown. */
export function describeUrl(input: string | URL | Request): string {
  const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  try {
    const u = new URL(raw);
    return `${u.origin}${u.pathname}${u.search ? "?[query stripped]" : ""}`;
  } catch {
    return "(unparseable URL)";
  }
}

/** The names of headers and form fields whose values are credentials. */
const SECRET_FIELD = /token|secret|code|key|pass|assertion|verifier|credential/i;
const SECRET_HEADERS = ["authorization", "proxy-authorization", "x-api-key", "cookie"];

/** Register the credentials a request carries, so that a line that quotes one masks it. */
function registerRequestSecrets(debug: Debug, headers: Headers, form: URLSearchParams | undefined) {
  for (const name of SECRET_HEADERS) {
    const value = headers.get(name);
    if (!value) continue;
    debug.register(value);
    // `Bearer abc` and a cookie string carry the secret in parts as well.
    for (const part of value.split(/[\s;,]+/)) {
      if (/^(?:Bearer|Basic)$/i.test(part)) continue;
      debug.register(part, part.split("=").slice(1).join("="));
    }
  }
  if (!form) return;
  for (const [name, value] of form) if (SECRET_FIELD.test(name)) debug.register(value);
}

/** The form a request sends, when it is a form (`URLSearchParams`, or text that says it is one). */
function formOf(body: unknown, headers: Headers): URLSearchParams | undefined {
  if (body instanceof URLSearchParams) return body;
  if (
    typeof body === "string" &&
    /x-www-form-urlencoded/i.test(headers.get("content-type") ?? "")
  ) {
    return new URLSearchParams(body);
  }
  return undefined;
}

/**
 * `inner` with one line when each request starts and one when it ends: method, URL without its
 * query, the field names of a form, then the status, time, `content-type` and `content-length`.
 * The body is never read (so a body that stalls is not waited for here), and no value of any
 * header or field is printed. It works for `fetch(url, init)` and `fetch(request)` both.
 */
export function debugFetch(inner: typeof fetch, debug: Debug): typeof fetch {
  if (!debug.enabled) return inner;
  return async (input, init) => {
    const request = input instanceof Request ? input : undefined;
    const method = (init?.method ?? request?.method ?? "GET").toUpperCase();
    const url = describeUrl(input);
    const headers = new Headers(init?.headers ?? request?.headers);
    const form = formOf(init?.body, headers);
    registerRequestSecrets(debug, headers, form);
    const names = form ? [...new Set(form.keys())].join(", ") : undefined;
    const length = form ? `, ${Buffer.byteLength(form.toString())} body bytes` : "";
    debug.log("http", `${method} ${url}${names ? ` (form fields: ${names}${length})` : ""}`);
    const end = debug.begin("http", `${method} ${url}`);
    let res: Response;
    try {
      res = await inner(input, init);
    } catch (e) {
      end(`failed: ${describeError(e)}`);
      throw e;
    }
    const facts = [
      `${res.status}`,
      `content-type=${sanitize(res.headers.get("content-type") ?? "none").slice(0, 100)}`,
      `content-length=${/^\d{1,12}$/.test(res.headers.get("content-length") ?? "") ? res.headers.get("content-length") : "unknown"}`,
    ];
    // Where a redirect points and when to retry are what explain the next request, and neither is a secret.
    const location = res.headers.get("location");
    if (location) {
      try {
        facts.push(`location=${describeUrl(new URL(location, res.url || url))}`);
      } catch {
        facts.push("location=(unparseable)");
      }
    }
    const retryAfter = res.headers.get("retry-after");
    if (retryAfter) facts.push(`retry-after=${sanitize(retryAfter).slice(0, 40)}`);
    if (debug.api) {
      facts.push(`header names: ${[...res.headers.keys()].sort().join(", ")}`);
    }
    end(facts.join(", "));
    return res;
  };
}

/** `store` with a line for each call: which login, which backend the answer came from, how long, and the failure's class and code. */
export function debugStore(inner: CredentialStore, debug: Debug): CredentialStore {
  if (!debug.enabled) return inner;
  const timed = async <T>(
    what: string,
    run: () => Promise<T>,
    outcome: (r: T) => string,
  ): Promise<T> => {
    const end = debug.begin("store", what);
    try {
      const r = await run();
      end(outcome(r));
      return r;
    } catch (e) {
      end(`failed: ${describeError(e)}`);
      throw e;
    }
  };
  return {
    get: (baseUrl) =>
      timed(
        `get ${baseUrl}`,
        async () => {
          const login = await inner.get(baseUrl);
          debug.register(login?.token);
          return login;
        },
        (l) => (l ? `login kept in the ${l.storage === "file" ? "file" : "keyring"}` : "no login"),
      ),
    put: (login: StoredLogin, opts) => {
      debug.register(login.token);
      const why = [
        opts?.insecureStorage ? "insecureStorage" : undefined,
        opts?.requireKeyring ? "requireKeyring" : undefined,
      ].filter((w) => w !== undefined);
      return timed(
        `put ${login.baseUrl} (${login.method} login${why.length ? `, ${why.join(", ")}` : ""})`,
        () => inner.put(login, opts),
        (r: PutResult) => `stored in the ${r.storage}${r.warning ? "; with a warning" : ""}`,
      );
    },
    preflight: (baseUrl) =>
      timed(
        `preflight ${baseUrl}`,
        () => inner.preflight(baseUrl),
        () => "ok",
      ),
    delete: (baseUrl) =>
      timed(
        `delete ${baseUrl}`,
        () => inner.delete(baseUrl),
        (r) => (r ? "removed" : "none stored"),
      ),
    list: () =>
      timed(
        "list",
        () => inner.list(),
        (r: LoginSummary[]) => `${r.length} login${r.length === 1 ? "" : "s"}`,
      ),
    skipped: () =>
      timed(
        "skipped",
        () => inner.skipped(),
        (r) => `${r.length} from a newer gxy`,
      ),
  };
}

/** `backend` with the secrets it handles registered, and a line for each call: name, time, outcome. */
export function debugKeyring(inner: KeyringBackend, debug: Debug): KeyringBackend {
  if (!debug.enabled) return inner;
  const timed = async <T>(op: string, run: () => Promise<T>, outcome: (r: T) => string) => {
    const end = debug.begin("keyring", op);
    try {
      const r = await run();
      end(outcome(r));
      return r;
    } catch (e) {
      end(`failed: ${describeError(e)}`);
      throw e;
    }
  };
  return {
    ...(inner.selfTimed === undefined ? {} : { selfTimed: inner.selfTimed }),
    get: (service, account, o) =>
      timed(
        "get",
        async () => {
          const secret = await inner.get(service, account, o);
          debug.register(secret);
          return secret;
        },
        (s) => (s === null ? "no entry" : "entry found"),
      ),
    set: (service, account, secret, o) => {
      debug.register(secret);
      return timed(
        "set",
        () => inner.set(service, account, secret, o),
        () => "ok",
      );
    },
    delete: (service, account, o) =>
      timed(
        "delete",
        () => inner.delete(service, account, o),
        (r) => (r ? "deleted" : "no entry"),
      ),
  };
}

/** `whoami` with the token registered before it is sent anywhere, and a line for the answer. */
export function debugWhoami(inner: AuthDeps["whoami"], debug: Debug): AuthDeps["whoami"] {
  if (!debug.enabled) return inner;
  return async (baseUrl, token, ...rest) => {
    debug.register(token);
    const end = debug.begin("whoami", baseUrl);
    try {
      const who = await inner(baseUrl, token, ...rest);
      end(`accepted${who.isAdmin ? " (admin)" : ""}`);
      return who;
    } catch (e) {
      end(`failed: ${describeError(e)}`);
      throw e;
    }
  };
}

/** Which of the settings that change what `gxy` does are set (names only: values can be paths, or carry credentials). */
const SETTINGS = [
  "GXY_NO_KEYRING",
  "GXY_CONFIG_DIR",
  "XDG_CONFIG_HOME",
  "GXY_OAUTH_CLIENT_ID",
  "GALAXY_URL",
  "GALAXY_API_KEY",
  "NODE_USE_ENV_PROXY",
  "NODE_EXTRA_CA_CERTS",
  "HTTPS_PROXY",
  "https_proxy",
  "HTTP_PROXY",
  "http_proxy",
  "ALL_PROXY",
] as const;

/** The first line of a trace: the version, the platform and which settings are set. */
export function describeEnvironment(
  env: Record<string, string | undefined>,
  version: string,
  program = "gxy",
): string {
  const set = SETTINGS.filter((name) => env[name]);
  return `${program} ${version}, node ${process.version}, ${process.platform}/${process.arch}; set: ${set.length ? set.join(", ") : "none of the settings that matter"}`;
}
