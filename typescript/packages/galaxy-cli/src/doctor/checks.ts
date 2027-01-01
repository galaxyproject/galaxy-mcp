import { engines } from "../../package.json";
import { normalizeBaseUrl } from "../auth/base-url";
import { proxyHint, describeStorage, formatTimeLeft, hostOf } from "../auth/commands/common";
import { checkExpiry, describeExpiry, formatExpiry, isExpired } from "../auth/expiry";
import { isKeychainRefusal, KeyringUnavailableError } from "../auth/keyring-store";
import { blockedBy, isBlocked, isTlsError, describeNetworkError, serverSaid, wasAnswered } from "../auth/network";
import { sanitize } from "../auth/sanitize";
import { AuthError, type BaseUrl, type CredentialStore, type LoginSummary } from "../auth/types";
import { USER_AGENT } from "../auth/user-agent";
import {
  chooseKey,
  describeKeySource,
  loadSourcesAsync,
  resolveConnection,
  type Connection,
  type GlobalFlags,
  type KeyChoice,
} from "../config";
import type { HostSource } from "../auth/host";
import { isKeyringLocked } from "./keyring-lock";
import type { DoctorDeps, Finding } from "./types";
import { DeadlineError, displayUrl, formatSpan, isKeyringOff, parseHttpDate, secs, shellPath, tilde, withDeadline } from "./util";

/** What one run carries between its checks. `secrets` collects every key it handles, for the scrub. */
export interface Ctx {
  deps: DoctorDeps;
  /** `deps.store` read once: see `readOnceStore`. Every check reads logins through this. */
  store: CredentialStore;
  signal?: AbortSignal;
  secrets: Set<string>;
}

/** A Galaxy to reach, and how to get a key for it, if there is one. */
export interface Target {
  /** For printing: no credentials, query or fragment. */
  display: string;
  /** What requests go to. */
  fetchUrl: string;
  /** Set when the URL is one a key may be sent to (https, or this machine). */
  baseUrl?: BaseUrl;
  /** The key an operation would use for it, with where it came from. */
  key?: { token: string; label: string };
  /** No resolved key: read this Galaxy's stored login instead. */
  readStored?: boolean;
}

const msg = (e: unknown): string => sanitize(e instanceof Error ? e.message : String(e), { keepNewlines: false });
const note = (secrets: Set<string>, ...values: (string | undefined)[]): void => {
  for (const v of values) if (v) secrets.add(v);
};

// ---------------------------------------------------------------------------------------------
// 1. Node

/** Parse ">=22.19" into [22, 19]; anything else is not a requirement we can compare. */
function required(): [number, number] | undefined {
  const m = /^>=\s*(\d+)\.(\d+)/.exec(engines.node);
  return m ? [Number(m[1]), Number(m[2])] : undefined;
}

export function checkNode(deps: DoctorDeps): Finding {
  const { version, platform, arch } = deps.node;
  const where = `${platform} ${arch}`;
  const need = required();
  const m = /^v?(\d+)\.(\d+)/.exec(version);
  const title = "Node.js";
  if (!need || !m) {
    return { id: "node", title, status: "ok", summary: `${version} on ${where}` };
  }
  const have: [number, number] = [Number(m[1]), Number(m[2])];
  if (have[0] < need[0] || (have[0] === need[0] && have[1] < need[1])) {
    return {
      id: "node",
      title,
      status: "fail",
      summary: `${version} on ${where} is too old (needs ${engines.node})`,
      fix: `Install Node.js ${need[0]}.${need[1]} or newer (https://nodejs.org/) and run ${deps.commandName} with it.`,
    };
  }
  return { id: "node", title, status: "ok", summary: `${version} on ${where} (needs ${engines.node})` };
}

// ---------------------------------------------------------------------------------------------
// 3. Stored logins (and the permissions of the file that holds them)

/** Looks at `hosts.yml` and its directory without touching either. Not run where there is no uid (Windows). */
export async function checkPermissions(ctx: Ctx): Promise<Finding | undefined> {
  const { deps } = ctx;
  if (deps.uid === undefined) return undefined;
  const file = `${deps.configDir}/hosts.yml`;
  const [dir, info] = await Promise.all([deps.inspect(deps.configDir), deps.inspect(file)]);
  if (!info) return undefined;
  const shown = tilde(file, deps.home);
  const title = "Credential file";
  const fileArg = shellPath(file, deps.home);
  const dirArg = shellPath(deps.configDir, deps.home);
  const problems: { text: string; fix: string; fail: boolean }[] = [];
  const mode = info.mode & 0o777;
  if (info.isSymlink || !info.isFile) {
    problems.push({ text: `${shown} is not a plain file`, fix: `Replace it with a regular file you own, or point GXY_CONFIG_DIR somewhere else.`, fail: true });
  } else if (info.uid !== deps.uid) {
    problems.push({ text: `${shown} belongs to another user`, fix: "Use a config directory of your own: set GXY_CONFIG_DIR.", fail: true });
  } else if (mode & 0o022) {
    // A comment is still a runnable line: the shell ignores everything after the `#`.
    problems.push({ text: `${shown} is writable by others (mode ${mode.toString(8)})`, fix: `chmod 600 ${fileArg}  # after checking nobody else has changed it`, fail: true });
  } else if (mode & 0o077) {
    problems.push({ text: `${shown} is readable by others (mode ${mode.toString(8)})`, fix: `chmod 600 ${fileArg}`, fail: false });
  }
  if (dir && dir.isDirectory && dir.uid === deps.uid && (dir.mode & 0o077) !== 0) {
    problems.push({
      text: `${tilde(deps.configDir, deps.home)} is open to others (mode ${(dir.mode & 0o777).toString(8)})`,
      fix: `chmod 700 ${dirArg}`,
      fail: false,
    });
  }
  if (problems.length === 0) {
    return { id: "credential-file", title, status: "ok", summary: `${shown} is private to you (mode ${mode.toString(8)})` };
  }
  return {
    id: "credential-file",
    title,
    status: problems.some((p) => p.fail) ? "fail" : "warn",
    summary: problems.map((p) => p.text).join("; "),
    // Doctor repairs nothing, so the next `gxy` command that reads the file will tighten a loose mode.
    // One fix to a line, each runnable on its own: joined with a space, two `chmod`s paste as one
    // command that sets the directory's mode to 600 as well.
    fix: problems.map((p) => p.fix).join("\n"),
  };
}

type KeyringRead = { state: "ok" } | { state: "off" } | { state: "locked" } | { state: "timeout" } | { state: "error"; why: string; refused?: boolean };

export type Announce = <T>(what: string, ms: number, work: Promise<T>) => Promise<T>;

export async function checkLogins(
  ctx: Ctx,
  announce: Announce,
  /** The Credential file finding, when there is one: a login in a file that is not private is not "readable only by you". */
  credentialFile?: Finding,
): Promise<{ finding: Finding; summaries: LoginSummary[] }> {
  const { deps } = ctx;
  const cmd = deps.commandName;
  const title = "Stored logins";
  let summaries: LoginSummary[];
  try {
    summaries = await announce("the stored logins", deps.timeouts.storeMs, ctx.store.list());
  } catch (e) {
    return {
      summaries: [],
      finding: {
        id: "logins",
        title,
        status: "fail",
        summary: e instanceof DeadlineError ? `reading hosts.yml timed out (${e.message})` : tilde(msg(e), deps.home),
        fix: `Fix the file named above (doctor changes nothing), or point GXY_CONFIG_DIR at another directory; then run ${cmd} auth login --host <url> again.`,
      },
    };
  }
  const off = isKeyringOff(deps.env);
  const now = deps.now();

  // Only a login whose token is in the keyring needs the keyring, and only to see that it can be read.
  const reads = new Map<string, KeyringRead>();
  const keyringLogins = summaries.filter((s) => s.storage === "keyring");
  if (keyringLogins.length > 0) {
    if (off) {
      for (const s of keyringLogins) reads.set(s.baseUrl, { state: "off" });
    } else {
      await announce("the system keyring", deps.timeouts.keyringMs, (async () => {
        for (const s of keyringLogins) {
          try {
            const got = await ctx.store.get(s.baseUrl);
            note(ctx.secrets, got?.token);
            reads.set(s.baseUrl, got ? { state: "ok" } : { state: "error", why: "the token is not in the store" });
          } catch (e) {
            if (ctx.signal?.aborted) return;
            const cause = e instanceof Error ? e.cause : undefined;
            if (isKeyringLocked(e)) {
              reads.set(s.baseUrl, { state: "locked" });
              continue;
            }
            const timedOut = e instanceof DeadlineError || (cause instanceof KeyringUnavailableError && cause.timedOut);
            // A refusal's own words, without the store's "run this again": doctor's fix says what to run.
            const refused = isKeychainRefusal(e);
            reads.set(s.baseUrl, timedOut ? { state: "timeout" } : { state: "error", why: msg(refused ? cause : e), refused });
          }
        }
      })());
    }
  }

  const lines: string[] = [];
  const warnings: string[] = [];
  const fixes: string[] = [];
  for (const s of summaries) {
    const host = sanitize(hostOf(s.baseUrl));
    const expiry = checkExpiry(s.expiresAt, now);
    let when: string;
    if (expiry.state === "none") when = "no expiry";
    else if (expiry.state === "valid") when = `expires in ${formatTimeLeft(expiry.at.getTime() - now.getTime())} (${formatExpiry(expiry.at.toISOString())})`;
    else when = `login ${describeExpiry(s.expiresAt ?? "", now)}`;
    const method = s.method === "pasted" ? "pasted API key" : sanitize(String(s.method));
    const where =
      s.storage === "file" && credentialFile && credentialFile.status !== "ok"
        ? "plaintext file (not private to you: see Credential file)"
        : describeStorage(s.storage, s.baseUrl, deps.configDir, deps.home, deps.node.platform as NodeJS.Platform);
    lines.push(`${host}: user ${sanitize(s.username)}, ${where}, ${method}, ${when}`);
    const relogin = `${cmd} auth login --host ${s.baseUrl}`;
    const allow = `run ${cmd} auth status --host ${s.baseUrl} in a terminal and choose Always Allow`;
    if (expiry.state === "unreadable") {
      warnings.push(`the login to ${host} has an unreadable expiry time, so it cannot be used`);
      fixes.push(relogin);
    } else if (expiry.state === "expired") {
      // Inside the margin the login is not over yet, but operations already refuse it.
      warnings.push(
        expiry.at.getTime() > now.getTime()
          ? `the login to ${host} is about to expire (under a minute left), and is already refused as expired`
          : `the login to ${host} has expired`,
      );
      fixes.push(relogin);
    } else if (expiry.state === "valid" && expiry.at.getTime() - now.getTime() < 24 * 3_600_000) {
      warnings.push(`the login to ${host} expires in ${formatTimeLeft(expiry.at.getTime() - now.getTime())}`);
      fixes.push(relogin);
    }
    const read = reads.get(s.baseUrl);
    if (read?.state === "off") {
      warnings.push(`the token for ${host} is in the keyring, which GXY_NO_KEYRING switches off`);
      fixes.push(`unset GXY_NO_KEYRING, or log in again with ${relogin} --insecure-storage`);
    } else if (read?.state === "locked") {
      warnings.push(`the system keyring is locked, so the token for ${host} was not read (reading it would open the unlock prompt)`);
      fixes.push(`unlock the keyring and run ${cmd} doctor again; or set GXY_NO_KEYRING=1 and log in again with ${relogin} --insecure-storage`);
    } else if (read?.state === "timeout") {
      warnings.push(`the system keyring did not answer for ${host} (timed out; it may be locked and waiting for a prompt)`);
      // doctor gives a dialog 5 s, which is not enough to type a password into the one macOS raises.
      const mac = deps.node.platform === "darwin" ? `; if macOS is asking for access, ${allow}` : "";
      fixes.push(`unlock the keyring and retry${mac}; or set GXY_NO_KEYRING=1 and log in again with ${relogin} --insecure-storage`);
    } else if (read?.state === "error") {
      warnings.push(`the token for ${host} cannot be read from the system keyring (${tilde(read.why, deps.home)})`);
      fixes.push(`${read.refused ? `if macOS asked for access, ${allow}; or unlock the Keychain and retry` : "unlock or start the keyring and retry"}; or log in again with ${relogin} --insecure-storage`);
    }
  }
  if (deps.storeWarnings.length) {
    for (const w of deps.storeWarnings) warnings.push(tilde(sanitize(w), deps.home));
    fixes.push(`update ${cmd}, or leave those entries: doctor does not change them`);
  }
  if (off) lines.push("System keyring: off (GXY_NO_KEYRING is set)");

  const count = summaries.length === 0 ? "none stored" : `${summaries.length} stored`;
  const status = warnings.length ? "warn" : "ok";
  const summary = warnings.length
    ? `${count}; ${warnings.join("; ")}`
    : summaries.length === 0
      ? count
      : `${count} (${summaries.map((s) => sanitize(hostOf(s.baseUrl))).join(", ")})`;
  return {
    summaries,
    finding: {
      id: "logins",
      title,
      status,
      summary,
      ...(lines.length ? { detail: lines.join("\n") } : {}),
      ...(fixes.length ? { fix: [...new Set(fixes)].join("; ") } : {}),
    },
  };
}

// ---------------------------------------------------------------------------------------------
// 2. Configuration

const HOST_SOURCE: Record<HostSource, (flags: GlobalFlags, viaHost: boolean) => string> = {
  flag: (_f, viaHost) => (viaHost ? "--host" : "--url"),
  profile: (f) => `--profile ${f.profile ?? ""}`.trim(),
  env: () => "GALAXY_URL",
  dotenv: () => ".env",
  stored: () => "the only stored login",
};

/** The fix for each way `chooseKey` can refuse; the refusal's own words are the finding. */
function refusalFix(choice: KeyChoice, cmd: string): string {
  if (choice.ok) return "";
  switch (choice.reason) {
    case "no_credentials": {
      const host = choice.named ? displayUrl(choice.named) : "<url>";
      return `${cmd} auth login --host ${host}  (or set GALAXY_URL and GALAXY_API_KEY)`;
    }
    case "host":
      return choice.error instanceof AuthError && choice.error.kind === "ambiguous_host"
        ? `Say which Galaxy: pass --url <url> or export GALAXY_URL=<url>.`
        : "Check the Galaxy address you gave.";
    case "profile_no_url":
      return "Add galaxy_url to the profile in ~/.planemo.yml, or pass --url.";
    case "dotenv_host":
      return "Set GALAXY_URL in the environment, or pass --url, to send that key to this Galaxy.";
    case "login_expired":
      return `${cmd} auth login --host ${choice.baseUrl}`;
    case "stored_unreadable": {
      const host = choice.named ? displayUrl(choice.named) : (choice.picked ? displayUrl(choice.picked.url) : "<url>");
      return `Unlock the keyring (on a Mac, allow access if it asks), or log in again: ${cmd} auth login --host ${host}`;
    }
  }
}

export interface ConfigResult {
  findings: Finding[];
  targets: Target[];
}

/**
 * Which Galaxy and which key an operation run now would use, by `config.ts`'s own rule
 * (`chooseKey` and `resolveConnection`), and the Galaxies to check from there: that one, or with
 * none resolved, the one a refusal names, or every stored login.
 */
export async function checkConfig(
  ctx: Ctx,
  flags: GlobalFlags,
  summaries: LoginSummary[],
  extra: {
    /** `flags.url` is doctor's own `--host`, so say that and not `--url`. */
    viaHost?: boolean;
    /** Says what a slow read is waiting for. */
    announce?: Announce;
  } = {},
): Promise<ConfigResult> {
  const { deps } = ctx;
  const cmd = deps.commandName;
  const title = "Configuration";
  const findings: Finding[] = [];
  const base = deps.loadSources();
  for (const p of Object.values(base.profiles)) note(ctx.secrets, p.galaxy_user_key, p.galaxy_admin_key);
  note(ctx.secrets, flags.apiKey, base.env.GALAXY_API_KEY, base.dotenv.GALAXY_API_KEY);

  let src;
  try {
    const limit = deps.timeouts.storeMs + deps.timeouts.keyringMs;
    const loading = withDeadline(loadSourcesAsync(flags, { store: ctx.store, now: deps.now(), base }), limit, ctx.signal);
    src = await (extra.announce ? extra.announce("the stored login for this Galaxy", limit, loading) : loading);
  } catch (e) {
    findings.push({
      id: "config",
      title,
      status: "fail",
      summary: e instanceof AuthError && e.kind === "usage" ? tilde(msg(e), deps.home) : `could not load the configuration: ${tilde(msg(e), deps.home)}`,
      fix: e instanceof AuthError && e.kind === "usage" ? "Name a profile that is in ~/.planemo.yml, or drop --profile." : "Check the files named above.",
    });
    return { findings, targets: [] };
  }
  note(ctx.secrets, src.storedLogin?.token);

  let conn: Connection | undefined;
  let refusal: unknown;
  try {
    conn = resolveConnection(flags, src, cmd);
  } catch (e) {
    refusal = e;
  }
  let choice: KeyChoice | undefined;
  try {
    choice = chooseKey(flags, src);
  } catch {
    choice = undefined;
  }
  const dotenvShown = tilde(src.dotenvPath ?? ".env", deps.home);

  if (conn) {
    note(ctx.secrets, conn.apiKey);
    const hostFrom = choice?.picked ? HOST_SOURCE[choice.picked.source](flags, extra.viaHost === true) : "the stored login";
    findings.push({
      id: "config",
      title,
      status: "ok",
      summary: `${displayUrl(conn.baseUrl)} (from ${hostFrom}); key from ${describeKeySource(conn.keySource, flags)}`,
      ...(conn.note ? { detail: tilde(sanitize(conn.note, { keepNewlines: true }), deps.home) } : {}),
    });
  } else {
    findings.push({
      id: "config",
      title,
      status: "fail",
      summary: tilde(msg(refusal), deps.home),
      ...(choice && !choice.ok ? { fix: refusalFix(choice, cmd) } : { fix: "Fix the setting named above, then run it again." }),
    });
  }

  // A key outside the stored login is used for a Galaxy that has one: the login is not what runs.
  if (conn && conn.keySource !== "stored" && conn.keySource !== "dotenv") {
    let used: string | undefined;
    try {
      used = normalizeBaseUrl(conn.baseUrl);
    } catch {
      used = undefined;
    }
    if (used && summaries.some((s) => s.baseUrl === used)) {
      const what = describeKeySource(conn.keySource, flags);
      findings.push({
        id: "config.shadowed-login",
        title: "Key precedence",
        status: "warn",
        summary: `${what}${conn.keySource === "env" ? " (exported in your environment)" : ""} is used instead of your stored login for ${sanitize(hostOf(used))}`,
        fix:
          conn.keySource === "env"
            ? "Unset GALAXY_API_KEY to use the stored login, or leave it set if you meant to use that key instead."
            : conn.keySource === "flag"
              ? "Drop --api-key to use the stored login."
              : "Drop --profile to use the stored login.",
      });
    }
  }
  if (conn && (conn.keySource === "dotenv" || choice?.picked?.source === "dotenv")) {
    findings.push({
      id: "config.dotenv",
      title: ".env file",
      status: "warn",
      summary: `${dotenvShown} in this directory chooses ${[conn.keySource === "dotenv" ? "the key" : "", choice?.picked?.source === "dotenv" ? "the Galaxy" : ""].filter(Boolean).join(" and ")}`,
      detail: "A .env comes with the directory you are in, often a clone of someone else's repository.",
      fix: "Check that the file is yours. To stop using it, remove GALAXY_URL and GALAXY_API_KEY from it or run from another directory.",
    });
  }
  if (flags.apiKey) {
    findings.push({
      id: "config.api-key-flag",
      title: "--api-key",
      status: "warn",
      summary: "the deprecated --api-key flag is in use: the key is visible in shell history and process listings",
      fix: `${cmd} auth login --host <url>, or export GALAXY_API_KEY, and drop the flag.`,
    });
  }
  if (conn?.warning) {
    findings.push({
      id: "config.store-problem",
      title: "Credential store",
      status: "warn",
      summary: tilde(sanitize(conn.warning), deps.home),
      fix: `Check the file or keyring named above, then run ${cmd} doctor again.`,
    });
  }

  return { findings, targets: pickTargets(flags, conn, choice, summaries) };
}

function targetOf(rawUrl: string): Target {
  const display = displayUrl(rawUrl);
  let baseUrl: BaseUrl | undefined;
  try {
    // Throws for plain http to anywhere but this machine: a key is not sent there.
    baseUrl = normalizeBaseUrl(rawUrl);
  } catch {
    baseUrl = undefined;
  }
  return { display, fetchUrl: baseUrl ?? display, ...(baseUrl ? { baseUrl } : {}) };
}

function pickTargets(
  flags: GlobalFlags,
  conn: Connection | undefined,
  choice: KeyChoice | undefined,
  summaries: LoginSummary[],
): Target[] {
  if (conn) {
    const t = targetOf(conn.baseUrl);
    return [{ ...t, key: { token: conn.apiKey, label: describeKeySource(conn.keySource, flags) } }];
  }
  // Nothing resolved: reach the Galaxy that was named, if one was; else each stored login.
  if (choice?.picked) return [targetOf(choice.picked.url)];
  return summaries.map((s) => ({ ...targetOf(s.baseUrl), readStored: true }));
}

// ---------------------------------------------------------------------------------------------
// 4-6. One Galaxy: reach, clock, login

/** The id a per-Galaxy check has: the bare name for one Galaxy, `name:host` for several. */
export const idFor = (base: string, t: Target, multi: boolean): string => (multi ? `${base}:${t.display.replace(/^https?:\/\//, "")}` : base);
const titleFor = (base: string, t: Target, multi: boolean): string => (multi ? `${base} (${t.display.replace(/^https?:\/\//, "")})` : base);

interface Reach {
  finding: Finding;
  reached: boolean;
  serverDate?: Date;
  localAtReply?: Date;
}

async function reach(ctx: Ctx, t: Target, multi: boolean): Promise<Reach> {
  const { deps } = ctx;
  const id = idFor("reach", t, multi);
  const title = titleFor("Galaxy", t, multi);
  const fail = (summary: string, fix: string, detail?: string): Reach => ({
    reached: false,
    finding: { id, title, status: "fail", summary, fix, ...(detail ? { detail } : {}) },
  });
  const url = `${t.fetchUrl}/api/version`;
  const t0 = deps.monotonicMs();
  let res: Response;
  try {
    const timer = AbortSignal.timeout(deps.timeouts.requestMs);
    const signal = ctx.signal ? AbortSignal.any([ctx.signal, timer]) : timer;
    res = await withDeadline(
      deps.fetch(url, { redirect: "manual", headers: { accept: "application/json", "user-agent": USER_AGENT }, signal }),
      deps.timeouts.requestMs,
      ctx.signal,
    );
  } catch (e) {
    const err = e instanceof Error ? e : new Error(String(e));
    const proxy = proxyHint(deps.env);
    if (e instanceof DeadlineError || err.name === "TimeoutError") {
      return fail(
        `no answer from ${t.display} within ${secs(deps.timeouts.requestMs)} s`,
        proxy ?? "Check the address, your network connection and any VPN or firewall, then try again.",
      );
    }
    const tls = isTlsError(err);
    return fail(
      sanitize(describeNetworkError(err, t.display)),
      proxy ??
        (tls
          ? "Set NODE_EXTRA_CA_CERTS to the CA's PEM file (Node reads it at startup). Never turn certificate checking off."
          : "Check the address, your network connection and any VPN or firewall, then try again."),
    );
  }
  const rtt = Math.max(0, Math.round(deps.monotonicMs() - t0));
  const localAtReply = deps.now();
  if (res.status >= 300 && res.status < 400) {
    const where = res.headers.get("location");
    let target = "";
    try {
      target = where ? displayUrl(new URL(where, url).href).replace(/\/api\/version\/?$/, "") : "";
    } catch {
      target = "";
    }
    return fail(
      `${t.display} redirects (HTTP ${res.status}) instead of answering`,
      target ? `Use the address it points to: ${target}` : "Check the address, including any path prefix.",
    );
  }
  let body: { version_major?: unknown; version_minor?: unknown } | undefined;
  try {
    body = (await withDeadline(res.json(), deps.timeouts.requestMs, ctx.signal)) as typeof body;
  } catch (e) {
    // A body that stalls is not a body that is wrong: say so, rather than "not a Galaxy API".
    if (e instanceof DeadlineError || (e instanceof Error && e.name === "TimeoutError")) {
      return fail(
        `${t.display} began to answer (HTTP ${res.status}) but did not finish within ${secs(deps.timeouts.requestMs)} s`,
        proxyHint(deps.env) ?? "Check your network connection and any VPN, proxy or firewall, or try again.",
      );
    }
    // Nor is one that the connection dropped part-way through. (A `SyntaxError` is a whole body.)
    if ((res.ok || res.status === 403) && e instanceof Error && !(e instanceof SyntaxError)) {
      return fail(
        sanitize(describeNetworkError(e, t.display)),
        proxyHint(deps.env) ?? "Check your network connection and any VPN, proxy or firewall, or try again.",
      );
    }
    body = undefined;
  }
  const major = body?.version_major;
  if (!res.ok || typeof major !== "string") {
    if (res.status >= 500) {
      return fail(`${t.display} answered HTTP ${res.status}`, "The Galaxy may be down or restarting. Try again in a few minutes.", serverSaid(body));
    }
    if (isBlocked(res.status, body)) {
      return fail(blockedBy(t.display), "Wait a few minutes and try again. If it keeps happening, check the address, or ask the people who run that Galaxy.");
    }
    return fail(
      `${t.display} does not look like a Galaxy API (GET /api/version gave HTTP ${res.status} without a Galaxy version)`,
      "Check the address, including any path prefix.",
    );
  }
  const minor = body?.version_minor;
  const version = sanitize(`${major}${typeof minor === "string" || typeof minor === "number" ? `.${minor}` : ""}`);
  const plain = t.fetchUrl.startsWith("http:");
  const loopback = plain && t.baseUrl !== undefined;
  const serverDate = parseHttpDate(res.headers.get("date"));
  return {
    reached: true,
    ...(serverDate ? { serverDate } : {}),
    localAtReply,
    finding: {
      id,
      title,
      status: plain && !loopback ? "warn" : "ok",
      summary: `Galaxy ${version} at ${t.display}, answered in ${rtt} ms${plain ? " over plain HTTP (not encrypted)" : ""}`,
      detail: `GET ${t.display}/api/version -> HTTP ${res.status}`,
      ...(plain && !loopback
        ? {
            fix: t.key
              ? `Use an https:// address: ${deps.commandName} commands send your key to ${t.display} unencrypted.`
              : "Use an https:// address unless this Galaxy is on this machine.",
          }
        : {}),
    },
  };
}

const SKEW_LIMIT_MS = 60_000;

function clock(t: Target, multi: boolean, r: Reach): Finding {
  const id = idFor("clock", t, multi);
  const title = titleFor("Clock", t, multi);
  if (!r.reached) return { id, title, status: "skip", summary: "no answer from the Galaxy to compare with (see above)" };
  if (!r.serverDate || !r.localAtReply) {
    return { id, title, status: "skip", summary: "the Galaxy sent no usable Date header, so the clock was not compared" };
  }
  const skew = r.localAtReply.getTime() - r.serverDate.getTime();
  if (Math.abs(skew) > SKEW_LIMIT_MS) {
    return {
      id,
      title,
      status: "warn",
      summary: `your clock is ${formatSpan(skew)} ${skew > 0 ? "ahead of" : "behind"} the Galaxy's`,
      fix: "Turn on automatic time sync (NTP) in your system settings. Token expiry and TLS both depend on the clock.",
    };
  }
  return { id, title, status: "ok", summary: `within ${Math.max(1, Math.round(Math.abs(skew) / 1000))} s of the Galaxy's clock` };
}

async function login(ctx: Ctx, t: Target, multi: boolean, r: Reach): Promise<Finding> {
  const { deps } = ctx;
  const cmd = deps.commandName;
  const id = idFor("login", t, multi);
  const title = titleFor("Login", t, multi);
  const skip = (summary: string): Finding => ({ id, title, status: "skip", summary });
  if (!r.reached) return skip("the Galaxy was not reached (see above)");
  if (!t.baseUrl) {
    if (!t.key) return skip("no key to try: see Configuration");
    // Doctor sends no key there, but the commands it stands in for would: that is the finding.
    return {
      id,
      title,
      status: "warn",
      summary: `${cmd} commands will send the ${sanitize(t.key.label)} unencrypted to ${t.display} (plain http to another machine); doctor did not try it`,
      fix: "Use an https:// address for this Galaxy. If the key has already gone out this way, treat it as exposed and make a new one in Galaxy: User > Preferences > Manage API Key.",
    };
  }

  let token = t.key?.token;
  let label = t.key?.label;
  if (!token && t.readStored) {
    try {
      const stored = await ctx.store.get(t.baseUrl);
      if (!stored) return skip("no stored login for this Galaxy");
      if (isExpired(stored.expiresAt, deps.now())) return skip("the stored login has expired (see Stored logins)");
      note(ctx.secrets, stored.token);
      token = stored.token;
      label = "stored login";
    } catch (e) {
      if (ctx.signal?.aborted) return skip("cancelled");
      return skip(`the stored token cannot be read (${tilde(msg(e), deps.home)})`);
    }
  }
  if (!token) return skip("no key to try: see Configuration");
  note(ctx.secrets, token);
  try {
    const who = await withDeadline(deps.whoami(t.baseUrl, token, ctx.signal), deps.timeouts.requestMs + 1000, ctx.signal);
    return { id, title, status: "ok", summary: `logged in as ${sanitize(who.username)} with the ${label ?? "key"}${who.isAdmin ? " (an admin account)" : ""}` };
  } catch (e) {
    if (ctx.signal?.aborted) return skip("cancelled");
    if (e instanceof DeadlineError) {
      return { id, title, status: "fail", summary: `no answer to the user lookup within ${secs(deps.timeouts.requestMs)} s`, fix: "Try again; if it keeps happening, check the Galaxy and your network." };
    }
    if (e instanceof AuthError && e.kind === "not_logged_in") {
      const fixFor: Record<string, string> = {
        "stored login": `${cmd} auth login --host ${t.baseUrl}`,
        GALAXY_API_KEY: "Check GALAXY_API_KEY, or unset it to use a stored login. Make a new key in Galaxy: User > Preferences > Manage API Key.",
        ".env": "Check GALAXY_API_KEY in .env, or make a new key in Galaxy: User > Preferences > Manage API Key.",
        "--api-key": `${cmd} auth login --host ${t.baseUrl}, and drop --api-key.`,
      };
      return {
        id,
        title,
        status: "fail",
        summary: `Galaxy did not accept the ${label ?? "key"}`,
        detail: sanitize(e.message),
        fix: fixFor[label ?? ""] ?? (label?.startsWith("--profile") ? "Check the key in that profile in ~/.planemo.yml." : `${cmd} auth login --host ${t.baseUrl}`),
      };
    }
    const proxy = e instanceof AuthError && e.kind === "network" && !wasAnswered(e) ? proxyHint(deps.env) : undefined;
    return {
      id,
      title,
      status: "fail",
      summary: sanitize(e instanceof Error ? e.message : String(e)),
      fix: proxy ?? (e instanceof AuthError && e.kind === "protocol" ? "Check the address, including any path prefix." : "Try again; if it keeps happening, check the Galaxy and your network."),
    };
  }
}

export async function checkTarget(ctx: Ctx, t: Target, multi: boolean): Promise<Finding[]> {
  const r = await reach(ctx, t, multi);
  const c = clock(t, multi, r);
  const l = await login(ctx, t, multi, r);
  return [r.finding, c, l];
}
