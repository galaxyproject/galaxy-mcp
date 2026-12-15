import { EX_NOINPUT, EX_USAGE } from "../exit";
import { sanitize } from "../auth/sanitize";

/**
 * What `gxy api` will send, decided before anything is sent: the method, the URL under the
 * Galaxy's `/api/`, and the body. Pure apart from reading the files and stdin it is told to, which
 * come in as functions so a test can supply them.
 */

/**
 * The methods Galaxy's API uses. Anything else is refused, so `-X DELTE` never goes out as typed.
 *
 * Not HEAD: Galaxy 26.1 answers it with 404 on every route, `/api/version` included (FastAPI adds
 * no HEAD route for a GET one), so `-X HEAD` could only ever report "not found".
 */
export const METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"] as const;
export type Method = (typeof METHODS)[number];

/** The method whose fields go in the query string, and which may not carry a body. */
const NO_BODY: readonly Method[] = ["GET"];

/**
 * A problem with what was typed (exit 64), or with a file it names (66, `EX_NOINPUT`, as sysexits
 * has it for an input file that cannot be read). Nothing has been sent when one is thrown.
 */
export class ApiArgError extends Error {
  constructor(
    message: string,
    readonly exitCode: number = EX_USAGE,
  ) {
    super(message);
    this.name = "ApiArgError";
  }
}

/**
 * One `-f` or `-F` as typed, and where it came on the command line. Commander collects the two
 * flags into two lists; `seq` puts them back in the order they were typed, which a query string
 * keeps (Galaxy's `q`/`qv` filters pair up by position).
 */
export interface FieldArg {
  text: string;
  typed: boolean;
  seq: number;
}

let nextSeq = 0;

/** Commander's collector for `-f` (`typed` false) or `-F` (true): every use adds to the list. */
export function collectField(typed: boolean) {
  return (text: string, previous: FieldArg[] = []): FieldArg[] => [
    ...previous,
    { text, typed, seq: nextSeq++ },
  ];
}

/** A field split at its first `=`, its value still as typed. */
interface Field {
  name: string;
  value: string;
  typed: boolean;
}

/** Everything `parseApiArgs` checked, ready to be built against a Galaxy. */
export interface ApiArgs {
  method: Method;
  target: string;
  fields: Field[];
  /** `--input`: a path, or `-` for stdin. */
  input?: string;
}

const flagOf = (f: { typed: boolean }) => (f.typed ? "-F" : "-f");

/**
 * Check what was typed, without reading or sending anything: the method is one Galaxy uses, each
 * field is `key=value`, a body is not given to a method that cannot have one, and stdin is read at
 * most once.
 *
 * GET is the default whatever else is given. `gh api` switches to POST when a field is added; here
 * a request changes Galaxy only when `-X` says so, so a field meant for the query string cannot
 * turn a read into a write.
 */
export function parseApiArgs(opts: {
  target: string;
  method?: string;
  fields?: FieldArg[];
  input?: string;
}): ApiArgs {
  const typed = opts.method ?? "GET";
  const method = METHODS.find((m) => m === typed.toUpperCase());
  if (typed.toUpperCase() === "HEAD") {
    throw new ApiArgError(
      "Galaxy's API does not answer HEAD: it gives 404 for every route. Use GET.",
    );
  }
  if (!method) {
    throw new ApiArgError(
      `Unknown method "${sanitize(typed)}". Use one of: ${METHODS.join(", ")}.`,
    );
  }
  if (opts.target.trim() === "") {
    throw new ApiArgError("Give the API path to call, such as /api/histories.");
  }
  const fields = [...(opts.fields ?? [])]
    .sort((a, b) => a.seq - b.seq)
    .map((f): Field => {
      const at = f.text.indexOf("=");
      if (at < 1) {
        throw new ApiArgError(`${flagOf(f)} takes key=value, not "${sanitize(f.text)}".`);
      }
      return { name: f.text.slice(0, at), value: f.text.slice(at + 1), typed: f.typed };
    });
  if (opts.input !== undefined && NO_BODY.includes(method)) {
    throw new ApiArgError(
      `--input sends a request body, which ${method} cannot have. Pass -X with POST, PUT, PATCH or DELETE.`,
    );
  }
  const fromStdin =
    fields.filter((f) => f.typed && f.value === "@-").length + (opts.input === "-" ? 1 : 0);
  if (fromStdin > 1) {
    throw new ApiArgError("Only one value can be read from stdin (--input - or -F key=@-).");
  }
  return {
    method,
    target: opts.target,
    fields,
    ...(opts.input === undefined ? {} : { input: opts.input }),
  };
}

/** Whether `target` is a whole URL (it has a scheme) rather than a path. */
const hasScheme = (target: string) => /^[a-z][a-z\d+.-]*:/i.test(target);

/**
 * The URL `target` names under `baseUrl`'s API, or an `ApiArgError`.
 *
 * A path is under the Galaxy's `/api/`, with or without the leading slash and with or without the
 * `api/`: `histories`, `/api/histories` and `api/histories` are all `<base>/api/histories`. A
 * whole URL is taken as it is, so one copied from a browser works, but only if it is under that
 * same `/api/`.
 *
 * The check is made on the URL as resolved, so `..` (or `%2e%2e`) cannot climb out of `/api/`, and
 * a URL for another Galaxy cannot choose where the key goes: the Galaxy is chosen as for an
 * operation (`--url`, `GALAXY_URL`, a stored login...), and the key goes there or nowhere.
 */
export function apiUrl(baseUrl: string, target: string): URL {
  let base: URL | undefined;
  try {
    base = new URL(baseUrl);
  } catch {
    base = undefined;
  }
  // `127.0.0.1:8080` does not parse, and `user:pass@host` parses with `user:` as its scheme.
  if (base?.protocol !== "http:" && base?.protocol !== "https:") {
    // Not quoted: a bare `user:pass@host` would otherwise be printed back.
    throw new ApiArgError(
      "The Galaxy address is not a URL: it needs http:// or https:// in front. Check --url, GALAXY_URL, the --profile's galaxy_url or the .env.",
    );
  }
  const prefix = base.pathname.replace(/\/+$/, "");
  const root = `${base.origin}${prefix}/api`;
  let url: URL;
  if (hasScheme(target)) {
    try {
      url = new URL(target);
    } catch {
      throw new ApiArgError(
        `"${sanitize(target)}" is not a URL. Give a path such as /api/histories.`,
      );
    }
  } else {
    let path = target.replace(/^\/+/, "");
    if (!/^api(?:$|[/?#])/.test(path)) path = `api/${path}`;
    url = new URL(`${base.origin}${prefix}/${path}`);
  }
  if (url.username || url.password) {
    throw new ApiArgError(
      "The URL has a user name or password in it. Give a path such as /api/histories.",
    );
  }
  url.hash = "";
  const underApi = (path: string) => path === `${prefix}/api` || path.startsWith(`${prefix}/api/`);
  // A proxy in front of Galaxy may decode an encoded slash (`%2F`, or `%5C` for a backslash) and
  // only then resolve `..`, so `..%2F..%2Fother` would reach another application on the same host,
  // key and all. The path must stay under /api/ read that way too. An encoded slash is not refused
  // outright: Galaxy's tool ids hold slashes, and `/api/tools/<id>` takes them encoded.
  // Read only once the origin is the Galaxy's, and with that origin put in front rather than given
  // as a base, so a path that decodes to `//host/...` is still a path and not a host.
  const decoded = () => new URL(`${base.origin}${url.pathname.replace(/%2f|%5c/gi, "/")}`).pathname;
  const inside = url.origin === base.origin && underApi(url.pathname) && underApi(decoded());
  if (!inside) {
    throw new ApiArgError(
      hasScheme(target)
        ? `${describePath(url)} is not under ${root}/, the API of the Galaxy in use, so nothing was sent. Give a path such as /api/histories, and --url to use another Galaxy.`
        : `${sanitize(target)} leads outside ${root}/, so nothing was sent.`,
    );
  }
  return url;
}

/** A URL as it may be shown in a message: no user, password, query or fragment. */
function describePath(url: URL): string {
  return sanitize(`${url.origin}${url.pathname}`);
}

/** The request `gxy api` sends. */
export interface ApiRequest {
  method: Method;
  url: URL;
  body?: Uint8Array | string;
  contentType?: string;
}

/**
 * How a request reads what it is told to: a file, or all of stdin. Both stop when `signal` aborts
 * (Ctrl-C), rejecting: a body typed at a terminal, or a pipe that never closes, must not outlast it.
 */
export interface Readers {
  readFile(path: string, signal?: AbortSignal): Promise<Uint8Array>;
  readStdin(signal?: AbortSignal): Promise<Uint8Array>;
}

/**
 * Read `path` (`-` is stdin), or say which file could not be read and why (66). A read that `signal`
 * stopped is not a file problem: its own error is passed on, for the caller to call it a cancel.
 */
async function read(
  path: string,
  readers: Readers,
  what: string,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  try {
    return path === "-" ? await readers.readStdin(signal) : await readers.readFile(path, signal);
  } catch (e) {
    if (signal?.aborted) throw e;
    const code = (e as { code?: unknown }).code;
    const reason = typeof code === "string" ? code : e instanceof Error ? e.message : String(e);
    throw new ApiArgError(
      `Cannot read ${path === "-" ? "stdin" : sanitize(path)} for ${what}: ${sanitize(reason)}.`,
      EX_NOINPUT,
    );
  }
}

/**
 * A field's value. `-f` sends the text as it is. `-F` sends JSON: `5`, `true`, `null`,
 * `["a","b"]` or `{"a":1}` arrive as a number, a boolean, null, a list or an object, and anything
 * that is not JSON as the text; `@file` reads the value from a file first (`@-` from stdin).
 */
async function valueOf(f: Field, readers: Readers, signal?: AbortSignal): Promise<unknown> {
  if (!f.typed) return f.value;
  const text = f.value.startsWith("@")
    ? new TextDecoder().decode(await read(f.value.slice(1), readers, `-F ${f.name}`, signal))
    : f.value;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

/** A value as one query parameter: text as it is, anything else as its JSON. */
const asQueryValue = (v: unknown): string => (typeof v === "string" ? v : JSON.stringify(v));

/**
 * The request `args` describe, against the Galaxy at `baseUrl`. Fields go in the query string for
 * GET, and when `--input` supplies the body; otherwise they are the members of a JSON object body,
 * where a name given twice is refused (in a query it is kept, in order). A write that needs a query
 * parameter as well as fields gives it in the path (`/api/histories/<id>?view=summary`), which is
 * kept as it is.
 */
export async function buildApiRequest(
  args: ApiArgs,
  baseUrl: string,
  readers: Readers,
  signal?: AbortSignal,
): Promise<ApiRequest> {
  const url = apiUrl(baseUrl, args.target);
  const values: [Field, unknown][] = [];
  for (const f of args.fields) values.push([f, await valueOf(f, readers, signal)]);

  const inQuery = NO_BODY.includes(args.method) || args.input !== undefined;
  if (inQuery) {
    for (const [f, v] of values) url.searchParams.append(f.name, asQueryValue(v));
  }
  if (args.input !== undefined) {
    const body = await read(args.input, readers, "--input", signal);
    return { method: args.method, url, body, contentType: "application/json" };
  }
  if (inQuery || values.length === 0) return { method: args.method, url };

  // No prototype, so a field called `__proto__` is a member like any other rather than a prototype
  // to set (which JSON.stringify would then leave out).
  const object = Object.create(null) as Record<string, unknown>;
  for (const [f, v] of values) {
    if (Object.hasOwn(object, f.name)) {
      throw new ApiArgError(
        `${sanitize(f.name)} was given twice. A JSON body has one value per name: for a list, pass -F '${sanitize(f.name)}=["a","b"]'.`,
      );
    }
    object[f.name] = v;
  }
  return {
    method: args.method,
    url,
    body: JSON.stringify(object),
    contentType: "application/json",
  };
}
