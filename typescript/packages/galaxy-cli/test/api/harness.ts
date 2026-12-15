/**
 * The fakes for running `api` in process. Everything it touches is injected: the connection (as
 * `connect.ts` would choose it), the network (a `fetch` that is recorded, so a test shows what was
 * sent and that nothing else was), the files and stdin it may read, and its two streams.
 *
 * stdout is a real `Writable`, not a string, because the command pipes a body into it: a test of
 * streaming, of a reader that goes away (EPIPE) or of exact bytes needs the real thing.
 */
import { Writable } from "node:stream";
import type { Connection } from "../../src/config";
import { createDebug } from "../../src/auth/debug";
import { apiCommand, type ApiDeps, type ApiOptions } from "../../src/api/run";
import { collectField, type FieldArg } from "../../src/api/request";

export const KEY = "fake-api-key-5c1d9e0b7a24";

/** A stdout that keeps every byte it is given. `failWith` makes every write fail with that code. */
export class Sink extends Writable {
  readonly chunks: Buffer[] = [];
  isTTY?: boolean;
  constructor(opts: { tty?: boolean; failWith?: string } = {}) {
    super({
      write: (chunk: Buffer, _enc, done) => {
        if (opts.failWith) {
          done(Object.assign(new Error(`write ${opts.failWith}`), { code: opts.failWith }));
          return;
        }
        this.chunks.push(Buffer.from(chunk));
        done();
      },
    });
    if (opts.tty) this.isTTY = true;
  }
  get bytes(): Buffer {
    return Buffer.concat(this.chunks);
  }
  get text(): string {
    return this.bytes.toString("utf8");
  }
}

/** One request `fetch` was asked to make, as it was handed over. */
export interface Sent {
  url: string;
  method: string;
  headers: Record<string, string>;
  redirect: RequestInit["redirect"];
}

export interface HarnessOptions {
  /** The Galaxy `connect` hands back; or a number, for `connect` refusing with that exit code. */
  baseUrl?: string;
  conn?: number;
  key?: string;
  tty?: boolean;
  /** Make every write to stdout fail with this code (`EPIPE`). */
  stdoutFails?: string;
  env?: Record<string, string | undefined>;
  files?: Record<string, string | Uint8Array>;
  stdin?: string | Uint8Array;
  /** A stdin that never ends (a terminal nobody types at), until the signal aborts the read. */
  stdinOpen?: boolean;
  fetch?: typeof fetch;
}

export interface ApiHarness {
  deps: ApiDeps;
  out: Sink;
  err: { text: string };
  /** Each request handed to `fetch`, in order. */
  sent: Sent[];
  /** How many times `connect` was called. */
  connects: number;
  /** How many times stdin was read. */
  stdinReads: number;
  run(target: string, opts?: RunOptions): Promise<number>;
}

/** What a test types: `-f` and `-F` as lists of `key=value`, in the order they are given here. */
export interface RunOptions extends Omit<ApiOptions, "rawField" | "field"> {
  fields?: ["-f" | "-F", string][];
}

/** The `-f` and `-F` lists commander would build for these, in the order given. */
export function fieldArgs(fields: ["-f" | "-F", string][]): {
  rawField: FieldArg[];
  field: FieldArg[];
} {
  const raw = collectField(false);
  const typed = collectField(true);
  let rawField: FieldArg[] = [];
  let field: FieldArg[] = [];
  for (const [flag, text] of fields) {
    if (flag === "-f") rawField = raw(text, rawField);
    else field = typed(text, field);
  }
  return { rawField, field };
}

export function apiHarness(opts: HarnessOptions = {}): ApiHarness {
  const key = opts.key ?? KEY;
  const env = opts.env ?? {};
  const out = new Sink({
    ...(opts.tty ? { tty: true } : {}),
    ...(opts.stdoutFails ? { failWith: opts.stdoutFails } : {}),
  });
  const err = { text: "" };
  const stderr = { write: (s: string) => void (err.text += s) };
  const sent: Sent[] = [];
  const inner = opts.fetch ?? globalThis.fetch;
  const h: ApiHarness = {
    out,
    err,
    sent,
    connects: 0,
    stdinReads: 0,
    deps: {
      commandName: "gxy",
      env,
      io: { stdout: out, stderr },
      connect: async () => {
        h.connects++;
        if (opts.conn !== undefined) return opts.conn;
        const conn: Connection = {
          baseUrl: opts.baseUrl ?? "https://galaxy.example.org",
          apiKey: key,
          keySource: "stored",
        };
        return conn;
      },
      fetch: (input, init) => {
        sent.push({
          url: input instanceof Request ? input.url : String(input),
          method: init?.method ?? "GET",
          headers: Object.fromEntries(new Headers(init?.headers).entries()),
          redirect: init?.redirect,
        });
        return inner(input, init);
      },
      readFile: async (path) => {
        const f = opts.files?.[path];
        if (f === undefined)
          throw Object.assign(new Error(`ENOENT: no such file, open '${path}'`), {
            code: "ENOENT",
          });
        return typeof f === "string" ? Buffer.from(f) : f;
      },
      readStdin: async (signal) => {
        h.stdinReads++;
        if (opts.stdinOpen) {
          // As the real one does: nothing arrives, and the signal ends the wait.
          return new Promise<Uint8Array>((_resolve, reject) => {
            signal?.addEventListener("abort", () => {
              reject(new DOMException("The operation was aborted", "AbortError"));
            });
          });
        }
        const s = opts.stdin ?? "";
        return typeof s === "string" ? Buffer.from(s) : s;
      },
      debug: createDebug(env, stderr),
    },
    run: (target, runOpts = {}) => {
      const { fields, ...rest } = runOpts;
      return apiCommand(target, { ...rest, ...fieldArgs(fields ?? []) }, h.deps);
    },
  };
  return h;
}
