import { normalizeBaseUrl } from "../auth/base-url";
import { colourEnabled, paintMarks } from "../auth/marks";
import { sanitize } from "../auth/sanitize";
import { AuthError } from "../auth/types";
import { wrapLines } from "../auth/wrap";
import { EX_USAGE } from "../exit";
import { checkConfig, checkLogins, checkNode, checkPermissions, checkTarget, idFor, type Ctx } from "./checks";
import { readOnceStore } from "./store";
import type { DoctorDeps, DoctorOptions, Finding } from "./types";
import { scrub, secs, tilde } from "./util";

/** 128 + SIGINT, as for `auth status`. */
const EX_INTERRUPTED = 130;

const MARK = { ok: "✓", warn: "!", fail: "✗", skip: "-" } as const;

/** One finding as lines: the check and what was found, its detail indented, then `Fix:` for a warning or a failure. */
export function formatFinding(f: Finding): string {
  const lines = [`${MARK[f.status]} ${f.title}: ${f.summary}`];
  if (f.detail) for (const d of f.detail.split("\n")) lines.push(`  ${d}`);
  if (f.fix && (f.status === "warn" || f.status === "fail")) {
    const [first, ...rest] = f.fix.split("\n");
    lines.push(`  Fix: ${first}`, ...rest.map((r) => `       ${r}`));
  }
  return lines.join("\n");
}

const plural = (n: number, word: string): string => `${n} ${word}${n === 1 ? "" : "s"}`;

export function formatSummary(findings: Finding[]): string {
  const warnings = findings.filter((f) => f.status === "warn").length;
  const problems = findings.filter((f) => f.status === "fail").length;
  return `${plural(findings.length, "check")}, ${plural(warnings, "warning")}, ${plural(problems, "problem")}`;
}

/**
 * Diagnose the setup: each check runs on its own and is bounded in time, so one that fails or hangs
 * does not stop the rest. Read-only: nothing is written, repaired, asked or logged in. Lines go to
 * stderr and `--json` goes to stdout. Exit 0 when nothing failed (warnings are allowed), 1 when
 * anything did, 64 for a `--host` that is not an address, 130 for Ctrl-C.
 *
 * Nothing it prints may carry a key: every key it handles is remembered, and the finished text is
 * scrubbed of each (and its base64 and other encodings) as well as being built without them.
 */
export async function doctorCommand(opts: DoctorOptions, deps: DoctorDeps): Promise<number> {
  const colour = colourEnabled(deps.io.stderr, deps.env);
  const err = (s: string) => {
    deps.io.stderr.write(`${paintMarks(wrapLines(s, deps.io.stderr), colour)}\n`);
  };
  const g = deps.globals();
  const flags = { url: g.url, apiKey: g.apiKey, profile: g.profile };
  if (opts.host !== undefined) {
    try {
      normalizeBaseUrl(opts.host);
    } catch (e) {
      // Plain http to another machine is a finding, not a usage error: the point is to say so.
      if (!(e instanceof AuthError) || e.kind !== "insecure") {
        err(`--host: ${sanitize(e instanceof Error ? e.message : String(e))}`);
        return EX_USAGE;
      }
    }
    flags.url = opts.host;
  }

  const secrets = new Set<string>();
  const ctx: Ctx = {
    deps,
    secrets,
    store: readOnceStore(deps.store, deps.timeouts, opts.signal),
    ...(opts.signal ? { signal: opts.signal } : {}),
  };
  const clean = (f: Finding): Finding => {
    const fix = (s: string) => scrub(tilde(s, deps.home), secrets);
    return {
      ...f,
      title: fix(f.title),
      summary: fix(f.summary),
      ...(f.detail ? { detail: fix(f.detail) } : {}),
      ...(f.fix ? { fix: fix(f.fix) } : {}),
    };
  };
  const all: Finding[] = [];
  const emit = (...fs: Finding[]) => {
    for (const f of fs) {
      const c = clean(f);
      all.push(c);
      if (!opts.json) err(formatFinding(c));
    }
  };
  const cancelled = (): boolean => {
    if (!opts.signal?.aborted) return false;
    err("Cancelled.");
    return true;
  };
  /** A check that throws is a finding, not the end of the run. */
  const safely = async <T>(id: string, title: string, fn: () => Promise<T>): Promise<T | Finding> => {
    try {
      return await fn();
    } catch (e) {
      return { id, title, status: "fail", summary: `the check failed unexpectedly: ${sanitize(e instanceof Error ? e.message : String(e))}`, fix: "This is a bug in gxy doctor: please report it with the output of --json." } satisfies Finding;
    }
  };
  /** Said when a step is still running after a moment, so nobody waits in silence. */
  const announce = async <T>(what: string, ms: number, work: Promise<T>): Promise<T> => {
    const timer = setTimeout(() => {
      if (!g.quiet) err(`Checking ${what}… (gives up after ${secs(ms)} s)`);
    }, deps.timeouts.slowAfterMs);
    try {
      return await work;
    } finally {
      clearTimeout(timer);
    }
  };
  const isFinding = (x: unknown): x is Finding => typeof x === "object" && x !== null && "status" in x && "title" in x;

  emit(checkNode(deps));

  // Logins first, because the precedence warning needs to know which Galaxies have one; printed after Configuration.
  // The file's permissions first: how Stored logins describes a file login depends on them.
  const perms = await safely("credential-file", "Credential file", () => checkPermissions(ctx));
  const logins = await safely("logins", "Stored logins", () => checkLogins(ctx, announce, perms));
  if (cancelled()) return EX_INTERRUPTED;
  const summaries = isFinding(logins) ? [] : logins.summaries;
  const config = await safely("config", "Configuration", () => checkConfig(ctx, flags, summaries, { viaHost: opts.host !== undefined, announce }));
  if (cancelled()) return EX_INTERRUPTED;

  if (isFinding(config)) emit(config);
  else emit(...config.findings);
  emit(isFinding(logins) ? logins : logins.finding);
  if (perms) emit(perms);

  const targets = isFinding(config) ? [] : config.targets;
  if (targets.length === 0) {
    const why = "no Galaxy to check (see Configuration)";
    emit(
      { id: "reach", title: "Galaxy", status: "skip", summary: why },
      { id: "clock", title: "Clock", status: "skip", summary: why },
      { id: "login", title: "Login", status: "skip", summary: why },
    );
  } else {
    const multi = targets.length > 1;
    const per = await announce(
      targets.map((t) => t.display).join(", "),
      deps.timeouts.requestMs,
      Promise.all(targets.map((t) => safely(idFor("reach", t, multi), `Galaxy (${t.display})`, () => checkTarget(ctx, t, multi)))),
    );
    if (cancelled()) return EX_INTERRUPTED;
    for (const r of per) emit(...(Array.isArray(r) ? r : [r]));
  }

  if (opts.json) {
    const out = all.map(({ title: _t, ...f }) => f);
    deps.io.stdout.write(`${scrub(JSON.stringify(out, null, 2), secrets)}\n`);
  } else {
    err(`\n${formatSummary(all)}`);
  }
  return all.some((f) => f.status === "fail") ? 1 : 0;
}
