/**
 * Galaxy's resumable-upload route, and the check that a Location names an upload on it. Apart
 * from tus-upload.ts, which needs Node, so that code that runs anywhere can use it.
 */

export const UPLOAD_ROUTE = "/api/upload/resumable_upload";

/** An upload's id: Galaxy's fetch takes only `[\w-]+` (lib/galaxy/tools/parameters/basic.py). */
export const UPLOAD_ID = /^[A-Za-z0-9_-]+$/;

/**
 * A Galaxy's origin and the path its uploads live under, with a trailing slash, from its configured
 * URL without any query or fragment. contract/upload-route.json lists the cases.
 */
export function uploadRouteOf(baseUrl: string): { origin: string; prefix: string } {
  const upload = new URL(`${baseUrl.split(/[?#]/, 1)[0]!.replace(/\/+$/, "")}${UPLOAD_ROUTE}/`);
  return { origin: upload.origin, prefix: upload.pathname };
}

/**
 * The upload's path and query, if `location` names an upload under `prefix`; else undefined.
 *
 * Decided on the raw string, before any URL parser has had the chance to collapse a `..` or
 * a `%2e%2e` into a path that looks fine. Strict on purpose: Galaxy's upload ids are one plain
 * segment, so anything that needs dots, slashes, escapes or backslashes to spell is refused.
 * The fragment is dropped (it is never sent anyway); the query is kept, since it belongs to
 * the upload and goes to the configured origin with everything else.
 */
export function uploadPathIn(location: string, prefix: string): string | undefined {
  const noFragment = location.split("#")[0]!;
  const authority = /^(?:[A-Za-z][A-Za-z0-9+.-]*:)?\/\/[^/?#\\]*/.exec(noFragment);
  const rest = authority ? noFragment.slice(authority[0].length) : noFragment;
  const q = rest.indexOf("?");
  const path = q === -1 ? rest : rest.slice(0, q);
  const query = q === -1 ? "" : rest.slice(q);
  if (!path.startsWith(prefix)) return undefined;
  if (!UPLOAD_ID.test(path.slice(prefix.length))) return undefined;
  return path + query;
}
