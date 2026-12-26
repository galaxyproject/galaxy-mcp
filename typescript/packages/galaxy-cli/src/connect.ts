import {
  CredentialScopeError,
  loadSourcesAsync,
  resolveConnection,
  type Connection,
  type GlobalFlags,
} from "./config";
import { exitCodeForAuthError, EX_NOPERM, EX_USAGE } from "./exit";
import { AuthError } from "./auth/types";

/** The global flags a command that talks to Galaxy reads: the connection's, and `--quiet`. */
export interface RunGlobals extends GlobalFlags {
  quiet?: boolean;
}

/**
 * Warn that `--api-key` is deprecated. It still works, so a script that passes it keeps running;
 * the warning is a line on stderr, so `--format json` output stays parseable, and `--quiet`
 * silences it for a wrapper that fails on any stderr. It never repeats the key.
 */
export function warnApiKeyFlag(
  g: RunGlobals,
  commandName: string,
  say: (line: string) => void,
): void {
  if (g.apiKey && !g.quiet) {
    say(
      `Warning: --api-key is deprecated: the key is visible in shell history and process listings. Use \`${commandName} auth login\` or set GALAXY_API_KEY instead.`,
    );
  }
}

/**
 * The Galaxy and key a command run now would use, by `config.ts`'s one order, or the exit code for
 * why there are none. Every line goes to `say`: the refusal, and otherwise what is worth knowing
 * about the choice (a store that could not be read, a `.env` that was used).
 *
 * Operations and `api` both come through here, so the two cannot pick a different Galaxy or key,
 * or report the same refusal with a different exit code.
 */
export async function connectForRun(
  g: RunGlobals,
  commandName: string,
  say: (line: string) => void,
  load: (flags: GlobalFlags) => ReturnType<typeof loadSourcesAsync> = loadSourcesAsync,
): Promise<Connection | number> {
  const flags = { url: g.url, apiKey: g.apiKey, profile: g.profile };
  try {
    const conn = resolveConnection(flags, await load(flags), commandName);
    // A key was found but something is off (an unreadable store, with a `.env` key used
    // instead): worth a line, not a failure.
    if (conn.warning) say(`Warning: ${conn.warning}`);
    if (conn.note && !g.quiet) say(conn.note);
    return conn;
  } catch (e) {
    say((e as Error).message);
    // A key refused for the Galaxy a `.env` chose, or an expired login, is 77; an ambiguous host
    // 64, as for `auth`; anything else is a usage problem.
    return e instanceof CredentialScopeError
      ? EX_NOPERM
      : e instanceof AuthError
        ? exitCodeForAuthError(e.kind)
        : EX_USAGE;
  }
}
