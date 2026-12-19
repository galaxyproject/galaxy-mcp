import { EX_NOINPUT, EX_USAGE } from "../exit";
import { sanitize } from "../auth/sanitize";

/**
 * What `gxy api` will send, decided before anything is sent: a GET for a URL under the Galaxy's
 * `/api/`, with the fields in its query string. Pure apart from reading the files and stdin it is
 * told to, which come in as functions so a test can supply them.
 *
 * GET only, for now: a raw write is a request whose effect gxy knows nothing about, made with the
 * user's key, so it waits for a design that keeps it off the easy path for an agent. Until then a
 * change goes through an operation, which says what it changes.
 */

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
  target: string;
  fields: Field[];
}

const flagOf = (f: { typed: boolean }) => (f.typed ? "-F" : "-f");

/**
 * Check what was typed, without reading or sending anything: the method, if given, is GET, each
 * field is `key=value`, and stdin is read at most once.
 *
 * `-X` is there only to say why anything but GET is refused, for someone (or an agent) used to
 * `gh api`: "unknown option" would not say what to do instead.
 */
export function parseApiArgs(opts: {
  target: string;
  method?: string;
  fields?: FieldArg[];
}): ApiArgs {
  if (opts.method !== undefined && opts.method.toUpperCase() !== "GET") {
    throw new ApiArgError(
      `api only reads for now, so -X ${sanitize(opts.method)} is refused and nothing was sent. To change something in Galaxy, use the operation that does it (--help lists them).`,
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
  if (fields.filter((f) => f.typed && f.value === "@-").length > 1) {
    throw new ApiArgError("Only one value can be read from stdin (-F key=@-).");
  }
  return { target: opts.target, fields };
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
  if (url.origin !== base.origin || !underApi(url.pathname)) {
    throw new ApiArgError(
      hasScheme(target)
        ? `${describePath(url)} is not under ${root}/, the API of the Galaxy in use, so nothing was sent. Give a path such as /api/histories, and --url to use another Galaxy.`
        : `${sanitize(target)} leads outside ${root}/, so nothing was sent.`,
    );
  }
  if (touchesApiKey(url.pathname)) {
    throw new ApiArgError(
      "api does not call Galaxy's api_key routes, which print, replace or delete your API key, so nothing was sent. Manage keys in Galaxy's user preferences.",
    );
  }
  if (hidesDotDot(url.pathname)) {
    throw new ApiArgError(
      `${hasScheme(target) ? describePath(url) : sanitize(target)} has an encoded ".." in it. A proxy could read that as a path that leads outside ${root}/, so nothing was sent.`,
    );
  }
  return url;
}

/**
 * `pathname` percent-decoded until nothing changes. Galaxy decodes a path once, and each proxy in
 * front of it may decode it again, so `%2F` and `%252F` can both end up as a slash.
 */
function fullyDecoded(pathname: string): string {
  let path = pathname;
  for (let i = 0; i < 8; i++) {
    const next = path.replace(/%([0-9a-f]{2})/gi, (_, hex: string) =>
      String.fromCharCode(parseInt(hex, 16)),
    );
    if (next === path) break;
    path = next;
  }
  return path;
}

/**
 * Whether `pathname`, from a parsed URL, has a `..` that shows only once it is decoded. The URL
 * parser has already resolved every plain `..`, but not one beside an encoded slash: a proxy that
 * decodes `/api/..%2F..%2Fother` and then resolves it would send the key to another application on
 * the same host.
 *
 * Any such `..` is refused, even one that seems to stay under `/api/`, because where it leads
 * depends on how many times the path is decoded. An encoded slash alone is fine: Galaxy's tool ids
 * hold slashes, and `/api/tools/<id>` takes them encoded.
 */
export function hidesDotDot(pathname: string): boolean {
  return fullyDecoded(pathname).split(/[\\/]/).includes("..");
}

/**
 * Whether `pathname` reaches one of Galaxy's `/api/users/<id>/api_key` routes, which print the
 * user's key (into an agent's transcript), replace it or delete it. They are refused for every
 * spelling: the path is fully decoded (so `api%5Fkey` and `api%255Fkey` count), then read as a URL
 * is, so a backslash is a slash and `..` is resolved. Any segment named `api_key`, in any case, counts.
 * Galaxy 26.1 has no other route with such a segment.
 */
export function touchesApiKey(pathname: string): boolean {
  const path = fullyDecoded(pathname);
  let resolved: string;
  try {
    // Put after an origin rather than given a base, so a path that decodes to `//host/...` stays a path.
    resolved = new URL(`http://x${path}`).pathname;
  } catch {
    resolved = path;
  }
  return [path, resolved].some((p) => p.split("/").some((seg) => seg.toLowerCase() === "api_key"));
}

/** A URL as it may be shown in a message: no user, password, query or fragment. */
function describePath(url: URL): string {
  return sanitize(`${url.origin}${url.pathname}`);
}

/** The request `gxy api` sends: always a GET. */
export interface ApiRequest {
  url: URL;
}

/**
 * How a request reads what it is told to: a file, or all of stdin. Both stop when `signal` aborts
 * (Ctrl-C), rejecting: a value typed at a terminal, or a pipe that never closes, must not outlast it.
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
 * A field's value. `-f` sends the text as it is. `-F` reads it as JSON (`5`, `true`, `null`,
 * `["a","b"]`, `{"a":1}`), sent in the query as compact JSON, and anything that is not JSON as the
 * text; `@file` reads the value from a file first (`@-` from stdin).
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
 * The request `args` describe, against the Galaxy at `baseUrl`: the fields go in the query string,
 * in the order typed and with repeats kept (Galaxy's `q`/`qv` filters pair up by position), after
 * any query given in the path.
 */
export async function buildApiRequest(
  args: ApiArgs,
  baseUrl: string,
  readers: Readers,
  signal?: AbortSignal,
): Promise<ApiRequest> {
  const url = apiUrl(baseUrl, args.target);
  for (const f of args.fields) {
    url.searchParams.append(f.name, asQueryValue(await valueOf(f, readers, signal)));
  }
  return { url };
}
