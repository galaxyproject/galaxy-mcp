/**
 * The fakes for running `doctor` in process. Everything it touches is injected: the store, the
 * network (a `fetch` that is recorded, so a test shows what was asked and that nothing else was), the
 * clock, the files `.env` and `~/.planemo.yml` would supply, and the permission look at `hosts.yml`.
 */
import { createWhoami } from "../../src/auth/whoami";
import type { StoredLogin } from "../../src/auth/types";
import type { Sources } from "../../src/config";
import { doctorCommand } from "../../src/doctor/run";
import type { DoctorDeps, DoctorOptions, PathInfo } from "../../src/doctor/types";
import { Capture, FakeStore, fakeLogin as authFakeLogin } from "../auth/harness";

export const HOME = "/home/test";
export const CONFIG_DIR = `${HOME}/.config/gxy`;

export interface DoctorHarness {
  deps: DoctorDeps;
  store: FakeStore;
  cap: Capture;
  /** Every URL `fetch` was called with, in order. */
  fetched: string[];
  /** Every header set it was called with. */
  headers: Record<string, string>[];
  run(opts?: DoctorOptions): Promise<number>;
  /** stdout and stderr together, for "nowhere in the output". */
  all(): string;
}

export interface HarnessOptions {
  stored?: { login: StoredLogin; storage?: "keyring" | "file" }[];
  env?: Record<string, string | undefined>;
  dotenv?: Record<string, string | undefined>;
  profiles?: Sources["profiles"];
  globals?: { url?: string; apiKey?: string; profile?: string; quiet?: boolean };
  fetch?: typeof fetch;
  whoami?: DoctorDeps["whoami"];
  now?: () => Date;
  node?: { version: string; platform: string; arch: string };
  inspect?: Record<string, PathInfo | null>;
  uid?: number | undefined;
  timeouts?: Partial<DoctorDeps["timeouts"]>;
  commandName?: string;
  storeWarnings?: string[];
  /** stderr is a terminal, so the marks are coloured. */
  tty?: boolean;
}

/** A `Response` for `/api/version`, with the `Date` header a test chooses. */
export function versionResponse(init: { date?: string | null; status?: number; body?: unknown } = {}): Response {
  const headers = new Headers({ "content-type": "application/json" });
  if (init.date !== null) headers.set("date", init.date ?? new Date().toUTCString());
  return new Response(JSON.stringify(init.body ?? { version_major: "26.1", version_minor: "0" }), {
    status: init.status ?? 200,
    headers,
  });
}

export function doctorHarness(opts: HarnessOptions = {}): DoctorHarness {
  const store = new FakeStore();
  for (const s of opts.stored ?? []) store.seed(s.login, s.storage ?? "keyring");
  const cap = new Capture();
  if (opts.tty) cap.stderr.isTTY = true;
  const fetched: string[] = [];
  const headers: Record<string, string>[] = [];
  const inner = opts.fetch ?? globalThis.fetch;
  const recorded: typeof fetch = (input, init) => {
    const req = input instanceof Request ? input : undefined;
    fetched.push(req ? req.url : String(input));
    headers.push(Object.fromEntries(new Headers(req?.headers ?? init?.headers).entries()));
    return inner(input, init);
  };
  const timeouts = { storeMs: 300, keyringMs: 300, requestMs: 300, slowAfterMs: 20, ...opts.timeouts };
  const env = opts.env ?? {};
  const files = opts.inspect ?? {};
  const deps: DoctorDeps = {
    commandName: opts.commandName ?? "gxy",
    env,
    io: { stdout: cap.stdout, stderr: cap.stderr },
    now: opts.now ?? (() => new Date()),
    monotonicMs: (() => {
      let t = 0;
      return () => (t += 7);
    })(),
    fetch: recorded,
    store,
    storeWarnings: opts.storeWarnings ?? [],
    whoami: opts.whoami ?? createWhoami(recorded, timeouts.requestMs),
    loadSources: () => ({ env, dotenv: opts.dotenv ?? {}, profiles: opts.profiles ?? {}, dotenvPath: `${HOME}/project/.env` }),
    globals: () => opts.globals ?? {},
    node: opts.node ?? { version: "v22.20.0", platform: "linux", arch: "x64" },
    home: HOME,
    configDir: CONFIG_DIR,
    inspect: async (p) => files[p] ?? null,
    uid: opts.uid === undefined && "uid" in opts ? undefined : (opts.uid ?? 1000),
    timeouts,
  };
  return {
    deps,
    store,
    cap,
    fetched,
    headers,
    run: (o = {}) => doctorCommand(o, deps),
    all: () => cap.out + cap.err,
  };
}

/**
 * A stored pasted-key login for `HOST`, with no expiry: what doctor's checks are written against.
 * The auth harness's own default is a device login that has already expired.
 */
export function fakeLogin(over: Partial<StoredLogin> = {}): StoredLogin {
  return authFakeLogin({ method: "pasted", scopes: [], expiresAt: null, ...over });
}
