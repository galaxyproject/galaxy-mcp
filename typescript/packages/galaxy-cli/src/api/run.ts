import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import {
  classifyHttp,
  isRedirectStatus,
  redirectRefusal,
  redirectTarget,
} from "@galaxyproject/galaxy-ops";
import type { Connection } from "../config";
import { exitCodeFor, EX_UNAVAILABLE } from "../exit";
import type { Debug } from "../auth/debug";
import { colourEnabled, paintMarks } from "../auth/marks";
import { describeNetworkError } from "../auth/network";
import { sanitize } from "../auth/sanitize";
import { proxyHint } from "../auth/commands/common";
import { ApiArgError, buildApiRequest, parseApiArgs, type FieldArg, type Readers } from "./request";

/** 128 + SIGINT, as for `auth` and `doctor`. */
export const EX_INTERRUPTED = 130;

/** The longest piece of Galaxy's `err_msg` quoted on stderr: the whole body is on stdout. */
const MAX_ERR_MSG = 300;

export interface ApiOptions {
  method?: string;
  rawField?: FieldArg[];
  field?: FieldArg[];
  input?: string;
  /** Aborted on Ctrl-C by the caller. */
  signal?: AbortSignal;
}

/** Every outside thing `api` touches, so a test supplies each. */
export interface ApiDeps extends Readers {
  /** `gxy` or `galaxy-cli`, for the commands in messages. */
  commandName: string;
  env: Record<string, string | undefined>;
  io: {
    /** Where the body goes. A real stream: a large body is piped through without being held. */
    stdout: NodeJS.WritableStream & { isTTY?: boolean };
    stderr: { write(s: string): void; isTTY?: boolean };
  };
  /**
   * The Galaxy and key, as an operation would choose them, or the exit code when there are none
   * (`connect.ts`; it has said why on stderr).
   */
  connect(): Promise<Connection | number>;
  fetch: typeof fetch;
  debug: Debug;
}

/**
 * `gxy api <path>`: one request to the Galaxy API, with the Galaxy and key an operation would use,
 * and the body Galaxy sent on stdout.
 *
 * - **Where the key goes.** To the Galaxy's own `/api/` and nowhere else: the URL is checked
 *   before anything is sent (`apiUrl`), and redirects are never followed, as for every operation.
 *   A redirect is reported with where it pointed and the exit code an operation gets for one.
 * - **stdout.** The body exactly as Galaxy sent it, for a pipe or a file, streamed so a large
 *   download is not held in memory. On a terminal, JSON is indented and anything else has its
 *   control characters removed (newlines and tabs stay): Galaxy's content is not ours, and an
 *   escape sequence in it could rewrite the terminal.
 * - **stderr.** Only our own lines: a failure (`✗`, with Galaxy's `err_msg`), and the notes an
 *   operation prints about where its key came from.
 * - **Exit codes.** 0 for a 2xx. Otherwise the code an operation exits with for the same answer:
 *   77 for 401 and 403, 66 for 404, 69 for any other status or no answer, 64 for a redirect or
 *   anything wrong with what was typed, 66 for a file that cannot be read, 130 for Ctrl-C.
 */
export async function apiCommand(target: string, opts: ApiOptions, deps: ApiDeps): Promise<number> {
  const say = sayer(deps);
  const refuse = (e: unknown): number => {
    if (e instanceof ApiArgError) {
      say(`✗ ${e.message}`);
      return e.exitCode;
    }
    throw e;
  };

  let args;
  try {
    args = parseApiArgs({
      target,
      ...(opts.method === undefined ? {} : { method: opts.method }),
      fields: [...(opts.rawField ?? []), ...(opts.field ?? [])],
      ...(opts.input === undefined ? {} : { input: opts.input }),
    });
  } catch (e) {
    return refuse(e);
  }

  const conn = await deps.connect();
  if (typeof conn === "number") return conn;
  deps.debug.register(conn.apiKey);

  let request;
  try {
    request = await buildApiRequest(args, conn.baseUrl, deps, opts.signal);
  } catch (e) {
    // Ctrl-C while a body was being read (a terminal, or a pipe that has not closed): nothing sent.
    if (opts.signal?.aborted) return cancelled(say);
    return refuse(e);
  }
  const what = `${request.method} ${sanitize(request.url.pathname)}`;

  const headers: Record<string, string> = { "x-api-key": conn.apiKey };
  if (request.contentType) headers["content-type"] = request.contentType;
  let res: Response;
  try {
    res = await deps.fetch(request.url, {
      method: request.method,
      headers,
      ...(request.body === undefined ? {} : { body: request.body }),
      // Never followed: a hop would carry the key to wherever `Location` points.
      redirect: "manual",
      ...(opts.signal ? { signal: opts.signal } : {}),
    });
  } catch (e) {
    if (opts.signal?.aborted) return cancelled(say);
    deps.debug.error(e);
    say(`✗ ${describeNetworkError(e instanceof Error ? e : new Error(String(e)), conn.baseUrl)}`);
    const hint = proxyHint(deps.env);
    if (hint) say(`  ${hint}`);
    return EX_UNAVAILABLE;
  }

  // A browser hands back an opaque redirect, with status 0 and nothing to quote; Node never does.
  if (res.type === "opaqueredirect" || isRedirectStatus(res.status)) {
    const location = res.headers.get("location");
    const to = location === null ? undefined : redirectTarget(location, request.url.href);
    await res.body?.cancel();
    say(
      `✗ ${sanitize(redirectRefusal(res.type === "opaqueredirect" ? null : res.status, to))}. The key was not sent on.`,
    );
    return exitCodeFor("validation");
  }

  // The kind, and so the exit code, depends on the status alone (`classifyHttp`), as for an operation.
  const code = res.ok ? 0 : exitCodeFor(classifyHttp(res.status, undefined).kind);
  try {
    if (res.ok) {
      await writeBody(res, deps, opts.signal);
      return code;
    }
    // An error body is Galaxy's JSON (or a proxy's page): small, and wanted whole, both for stdout
    // and for the `err_msg` the stderr line quotes.
    const bytes = new Uint8Array(await res.arrayBuffer());
    const reason = res.statusText ? ` (${sanitize(res.statusText)})` : "";
    const errMsg = galaxyErrMsg(parseJson(bytes));
    const line = `✗ Galaxy answered HTTP ${res.status}${reason} to ${what}${errMsg ? `: ${errMsg}` : "."}`;
    try {
      await writeBytes(bytes, res.headers.get("content-type"), deps, opts.signal);
    } finally {
      // Said even when stdout's reader has gone: stderr is still there, and it says why the exit
      // code is not 0.
      say(line);
    }
    return code;
  } catch (e) {
    // The reader of stdout went away (`gxy api ... | head`): what it read was what it wanted, and
    // the exit code still says how the request went.
    if ((e as { code?: unknown }).code === "EPIPE") return code;
    if (opts.signal?.aborted) return cancelled(say);
    // The body stopped part way: the connection dropped, or Galaxy gave up.
    deps.debug.error(e);
    say(
      `✗ The answer to ${what} stopped part way: ${sanitize(e instanceof Error ? e.message : String(e))}.`,
    );
    return EX_UNAVAILABLE;
  }
}

/** Lines for a person, on stderr, with the `✓ ! ✗` marks coloured as `auth` colours them. */
function sayer(deps: ApiDeps): (line: string) => void {
  const colour = colourEnabled(deps.io.stderr, deps.env);
  return (line) => {
    deps.io.stderr.write(`${paintMarks(line, colour)}\n`);
  };
}

function cancelled(say: (line: string) => void): number {
  say("Cancelled.");
  return EX_INTERRUPTED;
}

/** Whether a `content-type` says JSON: `application/json`, or a `+json` type such as `problem+json`. */
const isJsonType = (type: string | null): boolean =>
  /^application\/(?:[\w.-]+\+)?json\b/i.test(type ?? "");

/**
 * A successful body to stdout. To a pipe or a file it is streamed through as it arrives, byte for
 * byte; to a terminal it is read whole and shown with `forTerminal`. Nothing is added: no
 * newline, no envelope. stdout is never ended, as it belongs to the process.
 */
async function writeBody(res: Response, deps: ApiDeps, signal?: AbortSignal): Promise<void> {
  if (!res.body) return;
  if (deps.io.stdout.isTTY) {
    await writeBytes(
      new Uint8Array(await res.arrayBuffer()),
      res.headers.get("content-type"),
      deps,
      signal,
    );
    return;
  }
  await pipeline(Readable.from(res.body), deps.io.stdout, {
    end: false,
    ...(signal ? { signal } : {}),
  });
}

/** A body already read, to stdout, by the same rule as `writeBody`. */
async function writeBytes(
  bytes: Uint8Array,
  type: string | null,
  deps: ApiDeps,
  signal?: AbortSignal,
): Promise<void> {
  if (bytes.length === 0) return;
  const out = deps.io.stdout;
  await pipeline(Readable.from([out.isTTY ? forTerminal(bytes, type) : bytes]), out, {
    end: false,
    ...(signal ? { signal } : {}),
  });
}

/**
 * A body as a person should see it on a terminal: JSON indented, anything else as text, and either
 * way with no character a terminal would act on but newline and tab, ending with a newline so the
 * prompt starts on its own line. JSON escapes the C0 controls itself, but not C1 or bidi
 * characters, so the indented text is cleaned too.
 */
export function forTerminal(bytes: Uint8Array, type: string | null): string {
  const text = new TextDecoder().decode(bytes);
  if (isJsonType(type)) {
    const parsed = parseJson(bytes);
    if (parsed !== undefined)
      return `${sanitize(JSON.stringify(parsed, null, 2), { keepNewlines: true })}\n`;
  }
  const shown = sanitize(text, { keepNewlines: true, keepTabs: true });
  return shown.endsWith("\n") ? shown : `${shown}\n`;
}

function parseJson(bytes: Uint8Array): unknown {
  try {
    return JSON.parse(new TextDecoder().decode(bytes)) as unknown;
  } catch {
    return undefined;
  }
}

/**
 * Galaxy's `err_msg`, made safe to print and cut short, when the body has one. A validation error
 * puts one line in it per problem, and Galaxy 26.1 repeats them, so the lines are joined with `; `
 * and each is said once: `sanitize` alone would run them together.
 */
function galaxyErrMsg(body: unknown): string | undefined {
  if (!body || typeof body !== "object") return undefined;
  const msg = (body as { err_msg?: unknown }).err_msg;
  if (typeof msg !== "string") return undefined;
  const lines = msg.split(/\r?\n|\r/).map((line) => sanitize(line).trim());
  const clean = [...new Set(lines.filter(Boolean))].join("; ");
  if (clean === "") return undefined;
  return clean.length > MAX_ERR_MSG ? `${clean.slice(0, MAX_ERR_MSG - 3)}...` : clean;
}
