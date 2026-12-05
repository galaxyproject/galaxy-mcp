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

export const SERVER_PARAMETER = "server";

/** A connection is named by its Galaxy's host or by a shorter alias, never by a URL. */
const NAME = /^[a-z0-9][a-z0-9._:-]{0,63}$/;

export const isUsableName = (name: string): boolean => NAME.test(name);

/**
 * A Galaxy's address as get_galaxy_connections shows it, or null.
 *
 * Only an http or https address with a host is shown, and without anything that could carry a
 * secret: no user, password, query or fragment. The URL parser drops the default port and
 * resolves dot segments, and the path ends in a slash, so the same Galaxy reads the same from
 * the Python server. contract/server-selection.json lists the cases.
 */
export function shownUrl(url: string | undefined): string | null {
  if (!url) return null;
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname) return null;
  const path = parsed.pathname.endsWith("/") ? parsed.pathname : `${parsed.pathname}/`;
  return `${parsed.protocol}//${parsed.host}${path}`;
}

export interface ServerSelection {
  /** Connection names, in the order they are listed to a model. */
  names: string[];
  /** The connection a read uses when it names none. */
  defaultName?: string;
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
 * Tools whose only change is on this machine. download_dataset can overwrite a local file, so it
 * is not read-only to a client, but it only reads Galaxy.
 */
const LOCAL_WRITES = new Set(["download_dataset"]);

/**
 * What a tool does with Galaxy, which is what the selection rule asks: a write is a change to
 * Galaxy, not anything a client's read-only hint covers. contract/server-selection.json lists
 * every tool, and the tests hold this to it.
 */
export function galaxyUse(tool: string, readOnly: boolean): GalaxyUse {
  if (OFF_GALAXY.has(tool)) return "none";
  return readOnly || LOCAL_WRITES.has(tool) ? "read" : "write";
}

/** Which connection one call uses, or the sentence that refuses it. */
export function pickServer(
  { names, defaultName }: ServerSelection,
  call: { tool: string; readOnly: boolean; server?: string },
): Picked {
  const listed = names.join(", ");
  if (call.server !== undefined) {
    return names.includes(call.server)
      ? { server: call.server }
      : { error: `Unknown server "${call.server}". Connected: ${listed}.` };
  }
  if (names.length === 1) return { server: names[0]! };
  if (call.readOnly && defaultName !== undefined) return { server: defaultName };
  return { error: `Several Galaxies are connected (${listed}). Pass server to choose one for ${call.tool}.` };
}

/** The `server` parameter every tool takes when there is a choice to make. */
export function serverShape({ names, defaultName }: ServerSelection): ZodRawShape {
  const listed = names.join(", ");
  const description = defaultName === undefined
    ? `Which connected Galaxy to use: ${listed}. With several connected, name one.`
    : `Which connected Galaxy to use: ${listed}. Reads use ${defaultName} when this is omitted; anything that changes Galaxy must name one.`;
  return { [SERVER_PARAMETER]: z.string().optional().describe(description) };
}

export interface Galaxies extends ServerSelection {
  contexts: ReadonlyMap<string, GalaxyContext>;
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
 */
export function readGalaxies(
  given: GalaxyContext | Record<string, GalaxyContext>,
  { defaultServer, serverParameter = "auto" }: { defaultServer?: string; serverParameter?: "auto" | "always" } = {},
): Galaxies {
  if (isContext(given)) return { names: ["default"], contexts: new Map([["default", given]]), named: false };
  const names = Object.keys(given);
  if (!names.length) throw new Error("buildServer needs at least one Galaxy");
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
    named: names.length > 1 || serverParameter === "always",
    ...(defaultServer !== undefined && { defaultName: defaultServer }),
  };
}
