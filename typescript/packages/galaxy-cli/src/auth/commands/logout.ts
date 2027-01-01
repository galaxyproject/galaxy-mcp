import { homedir } from "node:os";
import { withDeadline } from "../abort";
import { checkExpiry, formatExpiry } from "../expiry";
import { colourEnabled, paintMarks } from "../marks";
import { KeyringUnavailableError, keyringService } from "../keyring-store";
import { configDir, hostsFile, tildePath } from "../paths";
import { NoHostError } from "../host";
import { AuthError, removedBy, type AuthDeps, type BaseUrl, type StoredLogin } from "../types";
import { wrapLines } from "../wrap";
import { fail, sanitize, wantsJson } from "./common";

export interface LogoutOptions {
  host?: string;
  /** Aborted on Ctrl-C (or SIGTERM, SIGHUP) by the caller: stop waiting for the revocation. */
  signal?: AbortSignal;
}

/** 128 + SIGINT; the caller turns it into the code of the signal that actually came. */
const EX_INTERRUPTED = 130;

/** `p`'s result, or "interrupted" as soon as `signal` aborts (`p` is left to end on its own). */
function raceAbort(p: Promise<string | null>, signal: AbortSignal): Promise<string | null> {
  p.catch(() => undefined);
  if (signal.aborted) return Promise.resolve("interrupted");
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      resolve("interrupted");
    };
    signal.addEventListener("abort", onAbort, { once: true });
    p.then(resolve, reject).finally(() => {
      signal.removeEventListener("abort", onAbort);
    });
  });
}

/**
 * Revoke on the server first (device logins only), then delete locally whatever happens.
 *
 * The order is because revoking needs the token, and a failed revocation must not leave the
 * login stored: a person who ran `logout` wants it gone from here, and is told when the server
 * still honours the token and until when. A pasted key is only forgotten, not revoked: it may be
 * in use elsewhere (a script, another machine), so the output says it still works until it is
 * revoked, and where to do that.
 *
 * Revoking is bounded (`withDeadline`, discovery included): logout is what a person runs when
 * the server is down or the network is wrong, and a hang there would delay the local removal they
 * asked for until the network gave up on its own, minutes later. A token that has already expired
 * is not revoked, since there is nothing left to take back.
 *
 * An interrupt stops the wait for the revocation and nothing else: the local login is still
 * deleted, the token is reported as unrevoked, and the command ends with 130.
 */
export async function logoutCommand(opts: LogoutOptions, deps: AuthDeps): Promise<number> {
  const colour = colourEnabled(deps.io.stderr, deps.env);
  // The notices a person is told (`! …`), kept for the JSON result as well.
  const warnings: string[] = [];
  const err = (s: string) => {
    if (s.startsWith("! ")) warnings.push(s.slice(2));
    deps.io.stderr.write(`${paintMarks(wrapLines(s, deps.io.stderr), colour)}\n`);
  };
  /** With `--format json`, the one result object on stdout; the lines above stay on stderr. */
  const result = (baseUrl: string | null, revoked: boolean | null, removed: string[]) => {
    if (!wantsJson(deps)) return;
    deps.io.stdout.write(
      `${JSON.stringify({ base_url: baseUrl, revoked, removed, warnings: warnings.map((w) => sanitize(w)) })}\n`,
    );
  };
  try {
    let baseUrl: BaseUrl;
    try {
      baseUrl = await deps.resolveHost(opts.host);
    } catch (e) {
      if (!(e instanceof NoHostError)) throw e;
      // Nothing named and nothing stored: already logged out, as with `--host`. A login this
      // version cannot read is not nothing, though, so `get` ends it with its error.
      const [skipped] = await deps.store.skipped();
      if (skipped !== undefined) await deps.store.get(skipped);
      err("Not logged in to any Galaxy; nothing to remove.");
      result(null, null, []);
      return 0;
    }
    const host = baseUrl;
    // The record (no secret) decides whether there is anything to remove. Reading the token is
    // only needed to revoke it, and must not stand between the person and removing the record:
    // the keyring may be down or the secret gone, which is when cleaning up matters most.
    const summary = (await deps.store.list()).find((s) => s.baseUrl === baseUrl);
    if (!summary) {
      // The list leaves out a login this version cannot read (one a newer gxy wrote), and that is
      // not "nothing to remove": `get` says so, and it ends here with its error rather than a 0.
      await deps.store.get(baseUrl);
      err(`Not logged in to ${host}; nothing to remove.`);
      result(baseUrl, null, []);
      return 0;
    }
    let login: StoredLogin | null = null;
    let unreadable: string | null = null;
    try {
      login = await deps.store.get(baseUrl);
      if (!login) unreadable = "the token is not in the store";
    } catch (e) {
      // Only what the Keychain said: the store's advice is to run this again, and by then the record
      // is gone, so a second logout would find nothing to remove.
      const refused =
        e instanceof Error && e.cause instanceof KeyringUnavailableError && e.cause.refused;
      const why = refused ? e.cause : e;
      unreadable = sanitize(why instanceof Error ? why.message : String(why)).replace(/\.$/, "");
    }

    const expiry = summary.expiresAt ? checkExpiry(summary.expiresAt, deps.now()) : undefined;
    const alreadyExpired =
      expiry?.state === "expired" && expiry.at.getTime() <= deps.now().getTime();

    let revoked = false;
    const interrupted = () => opts.signal?.aborted === true;
    let revokeProblem: string | null = null;
    if (summary.method === "device" && alreadyExpired) {
      // Nothing to take back, so nothing to try and nothing to warn about.
    } else if (!login) {
      revokeProblem = `the stored token could not be read: ${unreadable ?? "no reason given"}`;
    } else if (login.method === "device") {
      // Only a device login has a revocation call to make (RFC 7009). Discovery runs again here
      // because the store keeps no endpoints, only the login.
      try {
        const work = withDeadline(async (signal) => {
          const server = await deps.discover(baseUrl, signal);
          if (!server.supportsRevocation) return `${host} does not offer token revocation`;
          await server.revoke(login.token, signal);
          return null;
        });
        const problem = opts.signal ? await raceAbort(work, opts.signal) : await work;
        revokeProblem = problem;
        revoked = problem === null;
      } catch (e) {
        revokeProblem = sanitize(e instanceof Error ? e.message : String(e));
      }
    }

    // Local removal is attempted whatever the server said, and its own failure is reported
    // too: a secret that may remain in the keyring is something the person must know.
    let deleteProblem: string | null = null;
    let removed = false;
    // What the store says it had removed when it threw; nothing, if it says nothing.
    let removedBeforeFailing: string[] = [];
    try {
      removed = await deps.store.delete(baseUrl);
    } catch (e) {
      // Refused before anything was removed (the keyring is switched off): a usage error, not a
      // half-done logout.
      if (e instanceof AuthError && e.kind === "usage") throw e;
      removedBeforeFailing = [...removedBy(e)];
      deleteProblem = sanitize(e instanceof Error ? e.message : String(e), { keepNewlines: true });
    }
    // Another logout can remove the entry between the list and here; then there is nothing left
    // to report as removed.
    if (!removed && !deleteProblem) {
      err(`Not logged in to ${host}; nothing to remove.`);
      result(baseUrl, null, []);
      return 0;
    }

    // Where it was removed from: the file always (every login has its record there), and for a
    // login whose token was in the keyring, the keyring entry too.
    const file = tildePath(hostsFile(configDir(deps.env, homedir())), homedir());
    const removedFrom =
      summary.storage === "keyring"
        ? `the system keyring (${keyringService(baseUrl)}) and ${file}`
        : file;
    // The removal line says what happened to the stored login: a tick only when it is gone.
    const removal = (what: string) =>
      deleteProblem
        ? `! Could not remove the stored ${what} for ${host}.`
        : `✓ Removed the stored ${what} for ${host} from ${removedFrom}`;
    if (summary.method === "pasted") {
      err(removal("API key"));
      err(
        `! The key itself was not revoked, as it may be in use elsewhere. It still works until you revoke it in Galaxy's user preferences: ${baseUrl}/user/api_key`,
      );
    } else if (revoked) {
      err(`✓ Revoked the token on ${host}`);
      err(removal("login"));
    } else {
      err(removal("login"));
      if (!alreadyExpired) {
        const until = summary.expiresAt
          ? `until it expires (${formatExpiry(summary.expiresAt)})`
          : "until it is revoked in Galaxy";
        err(
          `! Could not revoke the token on the server (${revokeProblem ?? "no reason given"}). It stays valid ${until}.`,
        );
      }
    }
    // `revoked` is true when the server revoked it, false when it had to be and was not (or could
    // not be), and null where there was nothing to revoke: a pasted key is never revoked, and an
    // expired device token has nothing left to take back.
    const revokedResult = summary.method === "pasted" || alreadyExpired ? null : revoked;
    if (deleteProblem) {
      // The secret may still be in the keyring, so this is a failure (1) even though the record
      // is gone.
      err(`! ${deleteProblem}`);
      result(baseUrl, revokedResult, removedBeforeFailing);
      return 1;
    }
    result(baseUrl, revokedResult, summary.storage === "keyring" ? ["keyring", "file"] : ["file"]);
    return interrupted() ? EX_INTERRUPTED : 0;
  } catch (e) {
    return fail(deps, e);
  }
}
