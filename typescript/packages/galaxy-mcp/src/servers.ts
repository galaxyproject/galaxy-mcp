/**
 * Several Galaxies behind one server.
 *
 * A server normally holds one Galaxy, and nothing here is in play. Given several, each under a
 * name, every tool takes an optional `server` and a call is sent to the Galaxy it names. The
 * rule for a call that names none is `contract/server-selection.json`, whose cases these tests
 * replay: a read may fall back to a default, and anything that changes Galaxy never does,
 * because a history created on the wrong Galaxy is not undone by noticing.
 */
import { z, type ZodRawShape } from "zod";
import type { GalaxyContext } from "@galaxyproject/galaxy-ops";
import { TOOL_TAGS } from "./visibility.js";

export const SERVER_PARAMETER = "server";

/** A connection is named by its Galaxy's host or by a shorter alias, never by a URL. */
const NAME = /^[a-z0-9][a-z0-9._:-]{0,63}$/;

export const isUsableName = (name: string): boolean => NAME.test(name);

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

export interface ServerSelection {
  /** Connection names, in the order they are listed to a model. */
  names: string[];
  /** The connection a read uses when it names none. */
  defaultName?: string;
  /** Names listed but not connected now. */
  notConnected?: ReadonlyMap<string, unknown>;
}

export type Picked = { server: string } | { error: string };

/** What a tool does with Galaxy: reads it, changes it, or never reaches it. */
export type GalaxyUse = "read" | "write" | "none";

/**
 * Tools that never reach Galaxy: they read the IWC manifest, look up biocontainers or list the
 * connections this server holds.
 */
const OFF_GALAXY = new Set([
  "get_galaxy_connections",
  "get_iwc_workflows",
  "get_iwc_workflow_details",
  "search_iwc_workflows",
  "recommend_iwc_workflows",
  "recommend_biocontainer",
]);

/**
 * What a tool does with Galaxy: `read`, `write` (tagged so) or `none`. That is what the selection
 * rule asks, and contract/server-selection.json lists it for every tool; the tests hold this to it.
 */
export function galaxyUse(tool: string): GalaxyUse {
  if (OFF_GALAXY.has(tool)) return "none";
  return TOOL_TAGS[tool]?.[1] === "write" ? "write" : "read";
}

/**
 * With some names not connected, the sentence that says which are and which are not, so an
 * agent sees which it can use without another call; null when every name is connected.
 */
function connectedAndNot({ names, notConnected }: ServerSelection): string | null {
  if (!notConnected?.size) return null;
  const connected = names.filter((name) => !notConnected.has(name)).join(", ") || "none";
  return `Connected: ${connected}. Not connected now: ${names.filter((name) => notConnected.has(name)).join(", ")}.`;
}

/** How a call that picks a Galaxy that is not connected is refused, before its hint. */
const NOT_CONNECTED = "Not connected to Galaxy.";

const chooseFor = (tool: string): string => `Pass server to choose one for ${tool}.`;

/**
 * Which connection one call uses, or the sentence that refuses it. A name that is not connected
 * is picked like any other; the caller refuses the call.
 */
export function pickServer(
  selection: ServerSelection,
  call: { tool: string; readOnly: boolean; server?: string },
): Picked {
  const { names, defaultName } = selection;
  const listed = names.join(", ");
  const split = connectedAndNot(selection);
  if (call.server !== undefined) {
    if (names.includes(call.server)) return { server: call.server };
    return { error: `Unknown server "${call.server}". ${split ?? `Connected: ${listed}.`}` };
  }
  if (names.length === 1) return { server: names[0]! };
  if (call.readOnly && defaultName !== undefined) return { server: defaultName };
  // With none connected there is nothing to choose.
  if (split && names.every((name) => selection.notConnected?.has(name))) return { error: `${NOT_CONNECTED} ${split}` };
  const choose = chooseFor(call.tool);
  return { error: split ? `${split} ${choose}` : `Several Galaxies are connected (${listed}). ${choose}` };
}

/** The `server` parameter every tool takes when there is a choice to make. */
export function serverShape(selection: ServerSelection): ZodRawShape {
  const { names, defaultName } = selection;
  const split = connectedAndNot(selection);
  const which = split ? `Which Galaxy to use. ${split}` : `Which connected Galaxy to use: ${names.join(", ")}.`;
  // A default that is not connected answers no read, so it is not offered as one.
  const description = defaultName === undefined || selection.notConnected?.has(defaultName)
    ? `${which} ${split ? "With several, name one." : "With several connected, name one."}`
    : `${which} Reads use ${defaultName} when this is omitted; anything that changes Galaxy must name one.`;
  return { [SERVER_PARAMETER]: z.string().optional().describe(description) };
}

/**
 * A Galaxy the embedder knows but cannot use now, such as one whose sign-in has lapsed. It is
 * listed, not connected, and a call that picks it is refused before anything is sent.
 */
export interface NotConnectedGalaxy {
  /** Its address, shown as the connected ones' are. */
  url: string;
  /** One full sentence telling the agent what the user can do, added to the refusal and the list. */
  hint?: string;
}

/**
 * The sentence that refuses a call whose Galaxy is not connected, or null when it is. A read that
 * named none and fell to the default is also told which that is and which it can name; one that
 * named its Galaxy is not pointed at another.
 */
export function notConnectedRefusal(galaxies: Galaxies, picked: string, call: { tool: string; server?: string }): string | null {
  const lost = galaxies.notConnected.get(picked);
  if (!lost) return null;
  const fell = call.server === undefined && galaxies.names.length > 1 ? `The default is ${picked}.` : "";
  const others = call.server === undefined && galaxies.contexts.size > 0 ? `${connectedAndNot(galaxies)} ${chooseFor(call.tool)}` : "";
  return [NOT_CONNECTED, fell, lost.hint, others].filter(Boolean).join(" ");
}

export interface Galaxies extends ServerSelection {
  /** The connected Galaxies. Every other name is in notConnected. */
  contexts: ReadonlyMap<string, GalaxyContext>;
  notConnected: ReadonlyMap<string, NotConnectedGalaxy>;
  /** Whether tools take `server` and results say which Galaxy answered. */
  named: boolean;
}

function isContext(value: GalaxyContext | Record<string, GalaxyContext>): value is GalaxyContext {
  // A context carries the Galaxy client; a table of them, under whatever names, does not.
  return typeof (value as { client?: { GET?: unknown } }).client?.GET === "function";
}

/**
 * One Galaxy or several by name, as the server uses them. One unnamed Galaxy is the server as
 * it has always been. Several add `server`; `always` adds it for one named Galaxy too, for a
 * host whose users each bring a different number of them and should see one tool list.
 * Galaxies that are not connected come after the connected ones and count as names: a call
 * meant for one, even through the default, is refused rather than sent to another. They may be
 * all there is.
 */
export function readGalaxies(
  given: GalaxyContext | Record<string, GalaxyContext>,
  {
    defaultServer,
    serverParameter = "auto",
    notConnected = {},
  }: { defaultServer?: string; serverParameter?: "auto" | "always"; notConnected?: Record<string, NotConnectedGalaxy> } = {},
): Galaxies {
  const lost = Object.keys(notConnected);
  if (isContext(given)) {
    if (lost.length) throw new Error("notConnected needs the connected Galaxies by name too");
    return { names: ["default"], contexts: new Map([["default", given]]), notConnected: new Map(), named: false };
  }
  const connected = Object.keys(given);
  // None connected is a user whose every sign-in lapsed: the server lists them and refuses.
  if (!connected.length && !lost.length) throw new Error("buildServer needs at least one Galaxy");
  const clash = lost.find((name) => connected.includes(name));
  if (clash !== undefined) throw new Error(`"${clash}" is both connected and in notConnected`);
  const names = [...connected, ...lost];
  for (const name of names) {
    if (!isUsableName(name)) {
      throw new Error(`"${name}" is not a usable server name: use the Galaxy's host or a short lowercase alias`);
    }
  }
  if (defaultServer !== undefined && !names.includes(defaultServer)) {
    throw new Error(`defaultServer "${defaultServer}" is not one of: ${names.join(", ")}`);
  }
  return {
    names,
    contexts: new Map(Object.entries(given)),
    notConnected: new Map(Object.entries(notConnected)),
    // A Galaxy that is not connected is still one to name, if only to be told why it cannot be used.
    named: names.length > 1 || lost.length > 0 || serverParameter === "always",
    ...(defaultServer !== undefined && { defaultName: defaultServer }),
  };
}
