/** A Galaxy's address, as it is safe to show: get_galaxy_connections and the page tools. */

/**
 * The only addresses shown: a plain http(s) URL in printable ASCII, whose host is an ASCII name,
 * a dotted IPv4 address or a bracketed IPv6 one, and whose path has no percent-encoding, no ";"
 * and no "@". Anything else is shown as null; an "@" or a "/" in a password could otherwise move
 * part of it into the host or the path. The Python server reads an address with the same pattern
 * and the same steps, without a URL parser, so the two always agree.
 */
const SHOWABLE =
  /^([Hh][Tt][Tt][Pp][Ss]?):\/\/(?:[^/?#\\[\]]*@)?(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9._-]+)(?::([0-9]{0,5}))?(\/[A-Za-z0-9._~!$&'()*+,=:/-]*)?(?:[?#][^@\\]*)?$/;
const PRINTABLE = /^[\x21-\x7e]*$/;
const HEX_GROUP = /^[0-9a-f]{1,4}$/;
const NUMERIC_LABEL = /^(?:[0-9]+|0x[0-9a-f]*)$/;
const DOTTED_QUAD = /^(?:0|[1-9][0-9]{0,2})(?:\.(?:0|[1-9][0-9]{0,2})){3}$/;
const DEFAULT_PORTS: Record<string, number> = { http: 80, https: 443 };

function isIpv6(text: string): boolean {
  const halves = text.split("::");
  const groups = halves.filter(Boolean).flatMap((half) => half.split(":"));
  if (halves.length > 2 || !groups.every((group) => HEX_GROUP.test(group))) return false;
  return halves.length === 2 ? groups.length < 8 : groups.length === 8;
}

function plainHost(given: string): string | null {
  const host = given.toLowerCase();
  if (host.startsWith("[")) return isIpv6(host.slice(1, -1)) ? host : null;
  // A host ending in a number is an IPv4 address, which has several spellings; only the usual
  // one is shown, so that what is shown is the address a client reaches.
  const last = host.replace(/\.$/, "").split(".").pop() ?? "";
  if (NUMERIC_LABEL.test(last) && !(DOTTED_QUAD.test(host) && host.split(".").every((n) => Number(n) <= 255))) {
    return null;
  }
  return host;
}

/**
 * A Galaxy's address as get_galaxy_connections shows it, or null.
 *
 * Only a plain http or https address is shown, and without anything that could carry a secret:
 * no user, password, query or fragment. The scheme and host are lowercased, the default port
 * goes, dot segments are resolved and the path ends in a slash.
 * contract/server-selection.json lists the cases.
 */
export function shownUrl(url: string | undefined): string | null {
  const match = url && PRINTABLE.test(url) ? SHOWABLE.exec(url) : null;
  if (!match) return null;
  const [, givenScheme = "", givenHost = "", port, givenPath] = match;
  const scheme = givenScheme.toLowerCase();
  let host = plainHost(givenHost);
  if (host === null || (port && Number(port) > 65535)) return null;
  if (port && Number(port) !== DEFAULT_PORTS[scheme]) host = `${host}:${Number(port)}`;
  // Dot segments resolve as RFC 3986 resolves them: one at the end leaves a slash behind.
  const given = (givenPath ?? "").split("/").slice(1);
  const segments: string[] = [];
  given.forEach((segment, index) => {
    if (segment === "." || segment === "..") {
      if (segment === "..") segments.pop();
      if (index === given.length - 1) segments.push("");
    } else {
      segments.push(segment);
    }
  });
  const path = `/${segments.join("/")}`;
  return `${scheme}://${host}${path.endsWith("/") ? path : `${path}/`}`;
}
