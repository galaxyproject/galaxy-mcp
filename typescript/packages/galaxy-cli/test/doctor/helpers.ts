import { normalizeBaseUrl } from "../../src/auth/base-url";
import type { DoctorHarness } from "./harness";
import { versionResponse } from "./harness";

export const HOST = normalizeBaseUrl("https://dev.galaxy.example.org");
export const OTHER = normalizeBaseUrl("https://other.example.org");
/** The instant every test that needs a fixed clock uses. */
export const NOW = new Date("2026-11-30T12:00:00.000Z");
export const at = (ms: number): string => new Date(NOW.getTime() + ms).toISOString();

export interface Row {
  id: string;
  status: "ok" | "warn" | "fail" | "skip";
  summary: string;
  detail?: string;
  fix?: string;
}

/** Run with `--json` and parse what reached stdout: assertions by check id. */
export async function runJson(h: DoctorHarness, opts: { host?: string } = {}): Promise<{ rows: Row[]; code: number }> {
  const code = await h.run({ ...opts, json: true });
  return { rows: JSON.parse(h.cap.out) as Row[], code };
}
export const row = (rows: Row[], id: string): Row => {
  const r = rows.find((x) => x.id === id);
  if (!r) throw new Error(`no check "${id}" in: ${rows.map((x) => x.id).join(", ")}`);
  return r;
};

/**
 * A `fetch` that answers like a Galaxy at `https://dev.galaxy.example.org`: `/api/version` (with the
 * `Date` it is given) and `/api/users/current` for the tokens in `users`. Anything else is a 404.
 */
export function galaxyFetch(opts: { date?: string | null; users?: Record<string, string> } = {}): typeof fetch {
  return async (input) => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.pathname.endsWith("/api/version")) return versionResponse({ date: opts.date === undefined ? NOW.toUTCString() : opts.date });
    if (url.pathname.endsWith("/api/users/current")) {
      const key = input instanceof Request ? input.headers.get("x-api-key") : null;
      const user = key ? opts.users?.[key] : undefined;
      return Response.json(user ? { id: `id-${user}`, username: user, email: `${user}@example.org`, is_admin: false } : { total_disk_usage: 0 });
    }
    return new Response("{}", { status: 404 });
  };
}

export const tlsError = (): Error =>
  new TypeError("fetch failed", { cause: Object.assign(new Error("self-signed certificate"), { code: "DEPTH_ZERO_SELF_SIGNED_CERT" }) });
export const refused = (): Error =>
  new TypeError("fetch failed", { cause: Object.assign(new Error("connect ECONNREFUSED 10.0.0.1:443"), { code: "ECONNREFUSED" }) });
/** A promise that never settles: a Galaxy, keyring or proxy that accepts and stalls. */
export const hang = <T>(): Promise<T> => new Promise<T>(() => {});
