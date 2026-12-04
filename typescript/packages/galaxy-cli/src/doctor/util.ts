import { untilAborted } from "../auth/abort";
import { sanitize } from "../auth/sanitize";

/** A step ran out of time. */
export class DeadlineError extends Error {
  readonly ms: number;
  constructor(ms: number) {
    super(`no answer within ${secs(ms)} s`);
    this.name = "DeadlineError";
    this.ms = ms;
  }
}

/**
 * Settle with `work`, or reject after `ms`, or when `signal` aborts. What `work` is doing is left
 * alone, so a fake that never answers cannot hold the run: every step is bounded here as well as by
 * whatever timer the thing itself has.
 */
export function withDeadline<T>(work: Promise<T>, ms: number, signal?: AbortSignal): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new DeadlineError(ms));
    }, ms);
  });
  const raced = Promise.race([work, limit]).finally(() => {
    clearTimeout(timer);
  });
  return signal ? untilAborted(raced, signal) : raced;
}

/** Seconds for a time limit: "10", "0.3". */
export const secs = (ms: number): string => String(Math.round(ms / 100) / 10);

/**
 * A URL as it is shown: scheme, host and path prefix, with no credentials, query or fragment. The
 * input may be a `.env` value or a typed flag and can hold a password, so nothing else is echoed.
 */
export function displayUrl(raw: string): string {
  const text = raw.trim();
  try {
    const u = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(text) ? text : `https://${text}`);
    return sanitize(`${u.protocol}//${u.host}${u.pathname.replace(/\/+$/, "")}`);
  } catch {
    return "(unreadable URL)";
  }
}

/**
 * Paths under `home` print as `~/…`, so a pasted report does not carry a user name. Only `home`
 * itself, or `home` followed by a path separator, is rewritten: home `/home/al` leaves `/home/alice`
 * alone, and so does a `/home/al` that is the tail of another path (`/srv/home/al`).
 */
export function tilde(text: string, home: string): string {
  const root = home.replace(/[\\/]+$/, "");
  if (root.length < 2) return text;
  const escaped = root.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  // Not preceded by a name character (so not the tail of another path), nor followed by more of a name.
  return text.replace(new RegExp(`(?<![\\w.@%+~-])${escaped}(?![\\w@%+~-]|\\.\\w)`, "g"), "~");
}

const IMF_FIXDATE = /^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{4} \d{2}:\d{2}:\d{2} GMT$/;

/**
 * A `Date` response header as a time, or undefined when it is not one. Only the form RFC 9110 (7231)
 * requires a server to send is taken (`Sun, 06 Nov 1994 08:49:37 GMT`): `Date.parse` alone reads
 * `1` as the year 2001, which would show as a skew of years.
 */
export function parseHttpDate(header: string | null): Date | undefined {
  if (!header || !IMF_FIXDATE.test(header)) return undefined;
  const t = Date.parse(header);
  return Number.isNaN(t) ? undefined : new Date(t);
}

/**
 * A path as it can be pasted into a POSIX shell: under `home` it starts `~/` (so a report carries no
 * user name and the shell still expands it), and any part with a character the shell would split
 * or expand is single-quoted. Plain paths stay as they are, so the usual case reads as `~/.config/gxy`.
 */
export function shellPath(path: string, home: string): string {
  const quote = (x: string): string => (/^[A-Za-z0-9_@%+=:,./-]+$/.test(x) ? x : `'${x.replace(/'/g, "'\\''")}'`);
  const root = home.replace(/\/+$/, "");
  if (root.length >= 2 && path === root) return "~";
  if (root.length >= 2 && path.startsWith(`${root}/`)) return `~/${quote(path.slice(root.length + 1))}`;
  return quote(path);
}

/** The same rule as `createCredentialStore`: set to anything but "", "0" or "false". */
export function isKeyringOff(env: Record<string, string | undefined>): boolean {
  const v = env.GXY_NO_KEYRING;
  return Boolean(v) && v !== "0" && v?.toLowerCase() !== "false";
}

/** "2 min 5 s", "41 s", "3 h 2 min". */
export function formatSpan(ms: number): string {
  const s = Math.round(Math.abs(ms) / 1000);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return s % 60 ? `${m} min ${s % 60} s` : `${m} min`;
  const h = Math.floor(m / 60);
  return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
}

/**
 * Shortest a secret may be and still be scrubbed wherever it turns up: anything shorter would shred
 * ordinary words. A shorter one is scrubbed only as a whole word (see `MIN_SHORT_SECRET`).
 */
const MIN_SECRET = 8;

/**
 * Shortest secret scrubbed at all. A key of 3 to 7 characters (a local test Galaxy's `GALAXY_API_KEY=dev`)
 * is removed where it stands as a whole word or in one of its plain encodings, which cannot shred
 * the report; one or two characters would take out words such as "a" or "ok", and Galaxy does not
 * issue keys that short.
 */
const MIN_SHORT_SECRET = 3;

/**
 * Every form a secret could turn up in: as it is, base64 (at each of the three offsets it can have
 * inside a longer base64 string, such as a Basic header), base64url, percent-encoded and hex.
 */
export function secretForms(secret: string): string[] {
  if (secret.length < MIN_SECRET) return [];
  const forms = new Set<string>([secret, encodeURIComponent(secret), Buffer.from(secret).toString("hex")]);
  const lead = [0, 2, 3];
  for (let pad = 0; pad < 3; pad++) {
    const buf = Buffer.from("x".repeat(pad) + secret);
    const whole = buf.length % 3 === 0;
    for (const variant of ["base64", "base64url"] as const) {
      let b = buf.toString(variant).replace(/=+$/, "");
      if (!whole) b = b.slice(0, -1);
      b = b.slice(lead[pad] ?? 0);
      if (b.length >= MIN_SECRET) forms.add(b);
    }
  }
  return [...forms].filter((f) => f.length >= MIN_SECRET);
}

/** A secret of 3 to 7 characters in the forms that are safe to remove: itself, hex, base64 and percent-encoded. */
function shortForms(secret: string): string[] {
  const forms = new Set<string>([secret, encodeURIComponent(secret), Buffer.from(secret).toString("hex")]);
  for (const variant of ["base64", "base64url"] as const) forms.add(Buffer.from(secret).toString(variant).replace(/=+$/, ""));
  return [...forms].filter((f) => f.length >= MIN_SHORT_SECRET);
}

const escapeRe = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A last line of defence: the report is built so no secret is in it, and this removes one that got in anyway. */
export function scrub(text: string, secrets: Iterable<string>): string {
  let out = text;
  for (const secret of secrets) {
    if (secret.length < MIN_SHORT_SECRET) continue;
    if (secret.length < MIN_SECRET) {
      // Only as a whole word, so `dev` goes from `key dev failed` and not from `development`.
      for (const form of shortForms(secret)) out = out.replace(new RegExp(`(?<![A-Za-z0-9_-])${escapeRe(form)}(?![A-Za-z0-9_-])`, "g"), "[removed]");
      continue;
    }
    for (const form of secretForms(secret)) out = out.split(form).join("[removed]");
  }
  return out;
}
