import { describeKeyReport, keySourceFor, loadSources, requireProfile } from "../config";
import { version } from "../../package.json";
import { openBrowser, canOpenBrowser } from "./browser";
import { createDebug, debugFetch, debugStore, debugWhoami, describeEnvironment } from "./debug";
import { pickHost, resolveHost } from "./host";
import { colourEnabled, paintMarks } from "./marks";
import { discover, type DiscoverOptions } from "./oauth";
import { sanitize } from "./sanitize";
import { withSlowNotice } from "./slow-request";
import { createCredentialStore } from "./store";
import { AuthError, type AuthDeps } from "./types";
import { withUserAgent } from "./user-agent";
import { createWhoami, probeGalaxy, REQUEST_TIMEOUT_MS } from "./whoami";
import { wrapLines } from "./wrap";

/** `isTTY` is typed `boolean` but is `undefined` at runtime when the stream is a pipe or a file. */
const isTty = (stream: { isTTY?: boolean }): boolean => stream.isTTY === true;

/**
 * What the wiring reads from the process, so a test can run the real wiring over its own streams
 * and environment (the default is the process's). `oauth` carries the two limits of `discover`
 * that tests lower; production never sets it.
 */
export interface AuthRuntime {
  env?: Record<string, string | undefined>;
  stdin?: NodeJS.ReadStream;
  stdout?: { write(s: string): void; isTTY?: boolean };
  stderr?: { write(s: string): void; isTTY?: boolean; columns?: number };
  oauth?: Pick<DiscoverOptions, "minIntervalMs" | "requestTimeoutMs">;
}

/** The real wiring of `auth`, built once per invocation (so `--help` never touches any of it). */
export function createAuthDeps(
  commandName: string,
  globals: () => { url?: string; apiKey?: string; profile?: string; format?: string } = () => ({}),
  runtime: AuthRuntime = {},
): AuthDeps {
  const env = runtime.env ?? process.env;
  const stdin = runtime.stdin ?? process.stdin;
  const stdout = runtime.stdout ?? process.stdout;
  const stderr = runtime.stderr ?? process.stderr;
  const interactive = isTty(stdin) && isTty(stderr);
  const debug = createDebug(env, stderr);
  debug.log("start", describeEnvironment(env, version, commandName));
  // The keyring's unlock prompt is a dialog (or a pinentry) that a person can answer whatever stdin
  // is, so what decides whether to wait for one is whether they can see the "waiting" notice:
  // stderr. `gxy auth login --with-token` with a piped key still gets the long wait.
  // The store's own lines (a permission it repaired, a keyring it is waiting on) go to stderr
  // too, so they are marked and coloured as every other line is.
  const colour = colourEnabled(stderr, env);
  const say = (m: string) => stderr.write(`${paintMarks(wrapLines(m, stderr), colour)}\n`);
  const store = debugStore(
    createCredentialStore(env, undefined, (m) => say(`! ${m}`), {
      interactive: isTty(stderr),
      notify: say,
      debug,
    }),
    debug,
  );
  const now = () => new Date();
  const fetchWithUa = debugFetch(withUserAgent(), debug);
  return {
    store,
    // `GXY_OAUTH_CLIENT_ID` replaces the public client id `galaxy-cli`, for testing `login`
    // against other servers. The signal cancels discovery only: the calls on the server it returns
    // take their own (a Ctrl-C must not reach the revocation of a token it came too late to stop).
    discover: (baseUrl, signal, hooks) =>
      discover(baseUrl, {
        clientId: env.GXY_OAUTH_CLIENT_ID || undefined,
        fetch: fetchWithUa,
        signal,
        onSlowRequest: hooks?.onSlowRequest,
        debug,
        ...runtime.oauth,
      }),
    probe: (baseUrl, signal, hooks) =>
      probeGalaxy(
        baseUrl,
        withSlowNotice(debugFetch(globalThis.fetch, debug), {
          limitMs: REQUEST_TIMEOUT_MS,
          onSlow: hooks?.onSlowRequest,
        }),
        signal,
      ),
    whoami: debugWhoami(createWhoami(debugFetch(globalThis.fetch, debug)), debug),
    // The rule operations use (config.ts), so the two cannot pick different Galaxies. The global
    // `--url` counts as the flag and `--profile` supplies its planemo URL; login ignores `.env`
    // (see pickHost) and refuses `--profile` before it gets here (register.ts).
    resolveHost: async (explicit, purpose) => {
      const g = globals();
      const src = loadSources();
      requireProfile(g, src);
      const flag = explicit ?? g.url;
      const profileUrl = g.profile ? src.profiles[g.profile]?.galaxy_url : undefined;
      // A profile that names no Galaxy must not end at the only stored login: that prints the token,
      // or removes the login, of a Galaxy the person did not name.
      if (g.profile && !(flag || profileUrl || env.GALAXY_URL || src.dotenv.GALAXY_URL)) {
        throw new AuthError(
          "usage",
          `--profile ${sanitize(g.profile)} has no galaxy_url in ~/.planemo.yml, and no Galaxy is named. Add galaxy_url to the profile, or pass --host.`,
        );
      }
      return resolveHost({
        explicit: flag,
        env,
        dotenv: src.dotenv,
        profileUrl,
        forLogin: purpose === "login",
        store,
      });
    },
    hostFromDotenv: (explicit) => {
      const g = globals();
      const src = loadSources();
      if (!src.dotenv.GALAXY_URL) return undefined;
      const { source } = pickHost({
        flag: explicit ?? g.url,
        env,
        dotenv: src.dotenv,
        profileUrl: g.profile ? src.profiles[g.profile]?.galaxy_url : undefined,
        storedBaseUrls: [],
      });
      return source === "dotenv" ? (src.dotenvPath ?? ".env") : undefined;
    },
    // The same refusal `resolveHost` makes, for `status`, which lists logins without resolving a host.
    checkProfile: () => {
      requireProfile(globals(), loadSources());
    },
    // What an operation would use for this Galaxy, by the one order in config.ts. The global
    // `--url`, `--api-key` and `--profile` count: they are what `gxy <operation>` would be given.
    keySourceFor: (baseUrl, login, stored) => {
      const g = globals();
      const flags = { url: g.url, apiKey: g.apiKey, profile: g.profile };
      const src = { ...loadSources(), storedBaseUrls: [...stored], now: now() };
      const report = keySourceFor(baseUrl, flags, src, login);
      return { id: report.id, label: describeKeyReport(report, flags) };
    },
    ignoredLoginHost: () => {
      const src = loadSources();
      const dotenv = src.dotenv.GALAXY_URL;
      return dotenv ? { source: "dotenv", url: dotenv } : undefined;
    },
    openBrowser: (url) => openBrowser(url, env),
    canOpenBrowser: () => canOpenBrowser(env),
    now,
    env,
    debug,
    io: {
      stdin,
      stdout,
      stderr,
      // stdin and stderr, not stdout: every prompt goes to stderr and is answered on stdin, and
      // stdout is left free to be piped (`eval "$(gxy auth env)"`) without switching prompts off.
      // The key prompt of `login --with-token` looks at stdin alone, and refuses when stdin is a
      // terminal and this is false (stderr redirected), so the key never falls through to an echoing read (login.ts).
      interactive,
    },
    format: globals().format,
    commandName,
  };
}
