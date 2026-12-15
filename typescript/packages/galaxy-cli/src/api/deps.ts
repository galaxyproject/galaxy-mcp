import { readFile } from "node:fs/promises";
import { addAbortSignal, type Readable } from "node:stream";
import { version } from "../../package.json";
import { connectForRun, warnApiKeyFlag, type RunGlobals } from "../connect";
import { createDebug, debugFetch, describeEnvironment } from "../auth/debug";
import { withUserAgent } from "../auth/user-agent";
import type { ApiDeps } from "./run";

/**
 * All of stdin, for `--input -` or `-F key=@-`. On a terminal it says how to finish first: a body
 * typed by hand ends at end of input, which a person may not think of.
 *
 * Ctrl-C (`signal`) ends the read with an `AbortError` and destroys stdin. `api` handles SIGINT
 * itself, so without this the first Ctrl-C would do nothing until stdin closed, and an open stdin
 * would also keep the process alive after the command had finished.
 */
export async function readAll(
  stdin: Readable & { isTTY?: boolean },
  stderr: { write(s: string): void },
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (signal) addAbortSignal(signal, stdin);
  if (stdin.isTTY) {
    stderr.write(
      `Reading the request body from the terminal. End it with Ctrl-D (Ctrl-Z then Enter on Windows).\n`,
    );
  }
  const chunks: Buffer[] = [];
  for await (const chunk of stdin as AsyncIterable<Buffer | string>) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return Buffer.concat(chunks);
}

/**
 * The real wiring of `api`, built once per run (so `--help` never touches any of it). The Galaxy
 * and key come from `connect.ts`, as an operation's do; requests carry gxy's User-Agent and, with
 * `GXY_DEBUG` set, are traced as `auth`'s are, with the key registered for masking before it is
 * sent.
 */
export function createApiDeps(commandName: string, globals: () => RunGlobals): ApiDeps {
  const env = process.env;
  const { stdin, stdout, stderr } = process;
  const debug = createDebug(env, stderr);
  debug.log("start", describeEnvironment(env, version, commandName));
  const say = (line: string) => {
    stderr.write(`${line}\n`);
  };
  return {
    commandName,
    env,
    io: { stdout, stderr },
    connect: async () => {
      const g = globals();
      warnApiKeyFlag(g, commandName, say);
      return connectForRun(g, commandName, say);
    },
    fetch: debugFetch(withUserAgent(), debug),
    readFile: (path, signal) => readFile(path, signal ? { signal } : {}),
    readStdin: (signal) => readAll(stdin, stderr, signal),
    debug,
  };
}
