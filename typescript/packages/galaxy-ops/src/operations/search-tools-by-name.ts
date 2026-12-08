import { z } from "zod";
import type { GalaxyContext } from "../context";
import { legacyGet } from "../legacy";
import { isPySpace, isPyWordChar, pyContains, pyLower, pySplitWhitespace, pyStrip } from "../python-str";
import { paginate, shrinkPaged, validatePagination, wirePagination, type Paged } from "./pagination";
import { register, runOperation } from "./registry";
import type { AnyOperation, InputOf, Operation } from "./types";

/** Hand-typed: Galaxy's tool list endpoint is not in the OpenAPI bindings. */
export interface ToolListItem {
  id: string;
  name?: string;
  description?: string;
  [k: string]: unknown;
}

const DEFAULT_LIMIT = 25;
// Python's ceiling for this tool; a window one surface refuses the other refuses.
const MAX_LIMIT = 100;

const input = {
  query: z.string().describe("a tool name or ID, or a few words describing the task"),
  limit: z.number()
    .int()
    .default(DEFAULT_LIMIT)
    .describe(`Matches to return per page (default ${DEFAULT_LIMIT}, max ${MAX_LIMIT})`),
  offset: z.number()
    .int()
    .default(0)
    .describe("Skip the first N matches. Pass pagination.nextOffset for the next page."),
};
type In = { query: string; limit?: number; offset?: number };

async function run(i: In, ctx: GalaxyContext): Promise<Paged<ToolListItem>> {
  const limit = i.limit ?? DEFAULT_LIMIT;
  const offset = i.offset ?? 0;
  validatePagination(limit, offset, { maxLimit: MAX_LIMIT });
  const listed = await legacyGet<ToolListItem[]>(ctx, "/api/tools", {
    params: { query: { in_panel: false } },
  });
  // A 200 carrying something other than a list is Galaxy breaking its contract.
  const tools = Array.isArray(listed) ? listed : [];
  const matches = rankTools(
    i.query,
    tools,
    await galaxyToolSearch(ctx, i.query),
    await hiddenToolById(ctx, i.query, tools),
  );
  return paginate(matches, { limit, offset, noun: "tools" });
}

/** The fields a tool listing row carries; a hidden tool found by its ID is cut down to them. */
const TOOL_ROW_KEYS = [
  "model_class", "id", "name", "version", "description", "labels", "edam_operations",
  "edam_topics", "hidden", "versions", "panel_section_id", "panel_section_name",
] as const;

/** A tool ID without its version: a Tool Shed GUID loses its last segment. */
export function toolFamily(toolId: string): string {
  return toolId.includes("/repos/") ? toolId.slice(0, toolId.lastIndexOf("/")) : toolId;
}

/** The tool's own ID: the segment of a Tool Shed GUID before the version. */
function shortToolId(toolId: string): string {
  const parts = toolId.split("/");
  return toolId.includes("/repos/") && parts.length > 2 ? (parts[parts.length - 2] ?? toolId) : toolId;
}

const text = (value: unknown): string => (typeof value === "string" ? value : "");

/**
 * The tools a search returns, one row per tool, in the order of Galaxy's own search. server.py's
 * `_rank_tools`, step for step; its docstring is the specification. In short: the tools whose ID
 * is the query come first (a full versioned ID names that version, a short or unversioned one the
 * newest), then Galaxy's answer, each tool once as its newest listed version; when Galaxy
 * answers nothing listed, the listing's substring and every-word matches take its place.
 */
export function rankTools(
  query: string,
  allTools: ToolListItem[],
  galaxyIds: string[],
  extraRows: ToolListItem[] = [],
): ToolListItem[] {
  const queryLower = pyStrip(pyLower(query));
  const newest = new Map<string, ToolListItem>();
  for (const tool of allTools) {
    const toolId = text(tool.id);
    if (!toolId) continue;
    const family = toolFamily(toolId);
    const versions = Array.isArray(tool.versions) ? tool.versions : [];
    if (!newest.has(family) || (versions.length > 0 && tool.version === versions[versions.length - 1])) {
      newest.set(family, tool);
    }
  }

  const ranked = new Map<string, ToolListItem>();
  const add = (family: string, row: ToolListItem) => {
    if (!ranked.has(family)) ranked.set(family, row);
  };
  for (const row of extraRows) add(toolFamily(text(row.id)), row);
  if (queryLower) {
    for (const tool of allTools) {
      const toolId = text(tool.id);
      if (toolId && pyLower(toolId) === queryLower) add(toolFamily(toolId), tool);
    }
    for (const [family, tool] of newest) {
      if (queryLower === pyLower(shortToolId(text(tool.id))) || queryLower === pyLower(family)) {
        add(family, tool);
      }
    }
  }

  let found = galaxyIds.map(toolFamily).filter((family) => newest.has(family));
  if (found.length === 0) {
    const listed = allTools.filter(
      (tool) =>
        pyContains(pyLower(text(tool.name)), queryLower) ||
        pyContains(pyLower(text(tool.id)), queryLower) ||
        pyContains(pyLower(text(tool.description)), queryLower),
    );
    listed.push(...wordMatches(queryLower, allTools, listed));
    found = listed.map((tool) => toolFamily(text(tool.id)));
  }
  for (const family of found) {
    const row = newest.get(family);
    if (row) add(family, row);
  }
  return [...ranked.values()];
}

/**
 * The tool IDs Galaxy's own search index returns for a query, best first. GET /api/tools?q=
 * searches names, descriptions, help text and EDAM terms. A server whose search fails answers
 * nothing here, and the search falls back on the listing alone; an empty query is not sent.
 */
export async function galaxyToolSearch(ctx: GalaxyContext, query: string): Promise<string[]> {
  if (!pyStrip(query)) return [];
  try {
    const found = await legacyGet<unknown>(ctx, "/api/tools", { params: { query: { q: query } } });
    return Array.isArray(found) ? found.filter((item): item is string => typeof item === "string") : [];
  } catch {
    return [];
  }
}

/**
 * The tool a query names by its exact ID when the listing does not show it. Galaxy's listing
 * leaves hidden tools out, so a query that looks like an ID -- one word with a digit, underscore,
 * dot, slash or dash -- and matches no listed tool's ID is looked up directly, as typed and then
 * lowercased. server.py's `_hidden_tool_by_id`.
 */
async function hiddenToolById(
  ctx: GalaxyContext,
  query: string,
  allTools: ToolListItem[],
): Promise<ToolListItem[]> {
  const stripped = pyStrip(query);
  if (!stripped || [...stripped].some((c) => isPySpace(c.codePointAt(0) ?? 0))) return [];
  if (!/[0-9_./-]/.test(stripped)) return [];
  const lowered = pyLower(stripped);
  for (const tool of allTools) {
    const toolId = pyLower(text(tool.id));
    if (lowered === toolId || lowered === shortToolId(toolId) || lowered === toolFamily(toolId)) return [];
  }
  for (const candidate of new Set([stripped, lowered])) {
    let detail: unknown;
    try {
      detail = await legacyGet<unknown>(ctx, "/api/tools/{tool_id}", {
        params: { path: { tool_id: candidate } },
      });
    } catch {
      continue;
    }
    if (detail && typeof detail === "object" && !Array.isArray(detail) && (detail as ToolListItem).id) {
      const row: Record<string, unknown> = {};
      for (const key of TOOL_ROW_KEYS) {
        if (key in (detail as object)) row[key] = (detail as Record<string, unknown>)[key];
      }
      return [row as ToolListItem];
    }
  }
  return [];
}

/**
 * The tools whose name, id and description hold every word of the query between them, beyond
 * those already found. A phrase need not be a substring of any one field: "count occurrences"
 * finds Count, described as "occurrences of each record". Punctuation around a word is ignored. A
 * one-word query is left to the substring match, and a one-character word, which nearly every tool
 * holds, makes the query find no more.
 */
function wordMatches(needle: string, tools: ToolListItem[], found: ToolListItem[]): ToolListItem[] {
  const words = pySplitWhitespace(needle).map(trimWord).filter(Boolean);
  if (words.length < 2 || words.some((word) => [...word].length < 2)) return [];
  const seen = new Set(found.map((t) => t.id));
  return tools.filter((t) => {
    if (seen.has(t.id)) return false;
    const fields = [t.name, t.id, t.description].map((field) => pyLower(field ?? ""));
    return words.every((word) => fields.some((field) => pyContains(field, word)));
  });
}

/** The other server's `re.sub(r"^\W+|\W+$", "", word)`: what is no word character, off both ends. */
function trimWord(word: string): string {
  const points = Array.from(word, (c) => c.codePointAt(0) ?? 0);
  let start = 0;
  let end = points.length;
  while (start < end && !isPyWordChar(points[start] ?? 0)) start++;
  while (end > start && !isPyWordChar(points[end - 1] ?? 0)) end--;
  return String.fromCodePoint(...points.slice(start, end));
}

export const searchToolsByNameOp: Operation<typeof input, Paged<ToolListItem>> = {
  name: "search_tools_by_name",
  domain: "tools",
  summary:
    "Search Galaxy tools by name, ID or a phrase describing the task through Galaxy's own search index, one row per tool, a page at a time.",
  input,
  run,
  budget: {
    rows: (out) => out.items.length,
    shrink: (out, keep) => shrinkPaged(out, keep, "tools"),
  },
  project: (out, i) => ({
    data: out.items,
    // The other server's sentence, word for word: the budget is measured on the
    // whole envelope, message included, so a different sentence cuts the page at
    // a different row. See the note on `message` in registry.ts.
    message: `Found ${out.pagination.total} tools matching '${i.query}', returning ${out.items.length}`,
    count: out.items.length,
    pagination: wirePagination(out.pagination),
  }),
  // server.py, search_tools_by_name: format_error over a bioblend GET of the toolbox.
  failure: { shape: "bioblend-get", action: "Search tools", context: (i) => ({ query: i.query }) },
};

register(searchToolsByNameOp as AnyOperation);

// A library caller may leave the paged arguments out; run() applies the same
// defaults the schema declares for the parsed surface path.
export const searchToolsByName = (i: In, ctx: GalaxyContext) =>
  runOperation(searchToolsByNameOp, i as InputOf<typeof input>, ctx);
