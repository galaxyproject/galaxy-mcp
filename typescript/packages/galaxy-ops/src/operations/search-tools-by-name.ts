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

/**
 * Words too common in tool names and descriptions, or in how a search is phrased, to say which
 * tool is wanted. They neither score nor count toward the words a tool must hold. server.py's
 * `_SEARCH_STOPWORDS`, word for word.
 */
const SEARCH_STOPWORDS = new Set([
  "a", "an", "and", "any", "by", "data", "dataset", "datasets", "file", "files", "for", "from",
  "galaxy", "in", "into", "of", "on", "or", "table", "tabular", "the", "to", "tool", "use",
  "using", "with",
]);

/** The fields a tool listing row carries; a hidden tool found by its ID is cut down to them. */
const TOOL_ROW_KEYS = [
  "model_class", "id", "name", "version", "description", "labels", "edam_operations",
  "edam_topics", "hidden", "versions", "panel_section_id", "panel_section_name",
] as const;

/**
 * The other server's `re.findall(r"[^\W_]+", text.lower())`, two characters or more, stopwords
 * dropped: runs of word characters other than the underscore, so the ID "bedtools_sortbed" reads
 * as "bedtools sortbed". Code points, not code units, as `isPyWordChar` is.
 */
export function searchWords(text: string): string[] {
  const words: string[] = [];
  let current: number[] = [];
  const flush = () => {
    if (current.length > 1) {
      const word = String.fromCodePoint(...current);
      if (!SEARCH_STOPWORDS.has(word)) words.push(word);
    }
    current = [];
  };
  for (const char of pyLower(text)) {
    const code = char.codePointAt(0) ?? 0;
    if (code !== 0x5f && isPyWordChar(code)) current.push(code);
    else flush();
  }
  flush();
  return words;
}

/** A tool ID without its version: a Tool Shed GUID loses its last segment. */
export function toolFamily(toolId: string): string {
  return toolId.includes("/repos/") ? toolId.slice(0, toolId.lastIndexOf("/")) : toolId;
}

/** The tool's own ID: the segment of a Tool Shed GUID before the version. */
function shortToolId(toolId: string): string {
  const parts = toolId.split("/");
  return toolId.includes("/repos/") && parts.length > 2 ? (parts[parts.length - 2] ?? toolId) : toolId;
}

const codePoints = (value: string): number => [...value].length;

/** What one query word scores in one field: `exact` if the field holds it, `prefix` if one starts
 * the other (both at least four characters long), else 0. */
function wordScore(queryWord: string, words: string[], exact: number, prefix: number): number {
  if (words.includes(queryWord)) return exact;
  if (codePoints(queryWord) < 4) return 0;
  for (const word of words) {
    if (word.startsWith(queryWord) || (codePoints(word) >= 4 && queryWord.startsWith(word))) {
      return prefix;
    }
  }
  return 0;
}

const text = (value: unknown): string => (typeof value === "string" ? value : "");

/**
 * Order the tools a search should return, one row per tool. server.py's `_rank_tools`, step for
 * step; its docstring is the specification. In short: the listing has a row per installed
 * version and the row kept is the newest; candidates are the substring and every-word matches,
 * what Galaxy's search returned, the tools holding the query's words (all of one or two, all but
 * one of more) and any hidden tool found by ID; the tool whose ID is the query comes first, then
 * the one named the query, then tools whose name or ID contains it, then the rest, each group by
 * score, Galaxy's order, then the listing's.
 */
export function rankTools(
  query: string,
  allTools: ToolListItem[],
  galaxyIds: string[],
  extraRows: ToolListItem[] = [],
): ToolListItem[] {
  const queryLower = pyStrip(pyLower(query));
  const families = new Map<string, ToolListItem>();
  const firstSeen = new Map<string, number>();
  [...allTools, ...extraRows].forEach((tool, position) => {
    const toolId = text(tool.id);
    if (!toolId) return;
    const family = toolFamily(toolId);
    if (!firstSeen.has(family)) firstSeen.set(family, position);
    const versions = Array.isArray(tool.versions) ? tool.versions : [];
    if (!families.has(family) || (versions.length > 0 && tool.version === versions[versions.length - 1])) {
      families.set(family, tool);
    }
  });

  const matched = new Set<string>();
  for (const tool of allTools) {
    if (
      pyContains(pyLower(text(tool.name)), queryLower) ||
      pyContains(pyLower(text(tool.id)), queryLower) ||
      pyContains(pyLower(text(tool.description)), queryLower)
    ) {
      matched.add(toolFamily(text(tool.id)));
    }
  }
  for (const tool of wordMatches(queryLower, allTools, [])) matched.add(toolFamily(text(tool.id)));
  const galaxyPosition = new Map<string, number>();
  galaxyIds.forEach((galaxyId, position) => {
    const family = toolFamily(galaxyId);
    if (!galaxyPosition.has(family)) galaxyPosition.set(family, position);
  });
  for (const family of galaxyPosition.keys()) if (families.has(family)) matched.add(family);
  for (const row of extraRows) matched.add(toolFamily(text(row.id)));

  const queryWords = [...new Set(searchWords(query))];
  const need = queryWords.length <= 2 ? queryWords.length : queryWords.length - 1;
  const scores = new Map<string, number>();
  for (const [family, tool] of families) {
    const toolId = text(tool.id);
    const nameWords = searchWords(`${text(tool.name)} ${shortToolId(toolId)}`);
    const descriptionWords = searchWords(text(tool.description));
    const sectionWords = searchWords(text(tool.panel_section_name));
    let score = 0;
    let held = 0;
    for (const word of queryWords) {
      const best = Math.max(
        wordScore(word, nameWords, 18, 12),
        wordScore(word, descriptionWords, 6, 4),
        wordScore(word, sectionWords, 3, 2),
      );
      score += best;
      if (best > 0) held += 1;
    }
    scores.set(family, score);
    if (queryWords.length > 0 && held >= need) matched.add(family);
  }

  const group = (family: string): number => {
    const tool = families.get(family)!;
    const toolId = pyLower(text(tool.id));
    const name = pyLower(text(tool.name));
    const shortId = shortToolId(toolId);
    if (queryLower === toolId || queryLower === shortId || queryLower === pyLower(family)) return 0;
    if (queryLower === name) return 1;
    if (queryLower && (pyContains(name, queryLower) || pyContains(shortId, queryLower))) return 2;
    return 3;
  };
  const order = (family: string): number[] => {
    const position = galaxyPosition.get(family);
    const bonus = position === undefined ? 0 : Math.floor(60 / (5 + position));
    return [
      group(family),
      -((scores.get(family) ?? 0) + bonus),
      position ?? galaxyIds.length,
      firstSeen.get(family) ?? 0,
    ];
  };
  const keys = new Map([...matched].map((family) => [family, order(family)]));
  return [...matched]
    .sort((a, b) => {
      const ka = keys.get(a)!;
      const kb = keys.get(b)!;
      for (let k = 0; k < ka.length; k += 1) {
        if (ka[k] !== kb[k]) return (ka[k] ?? 0) - (kb[k] ?? 0);
      }
      return 0;
    })
    .map((family) => families.get(family)!);
}

/**
 * The tool IDs Galaxy's own search index returns for a query, best first. GET /api/tools?q=
 * searches names, descriptions, help text and EDAM terms. A server whose search fails answers
 * nothing here, and the search falls back on the listing alone.
 */
async function galaxyToolSearch(ctx: GalaxyContext, query: string): Promise<string[]> {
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
    "Search Galaxy tools by name, ID or a phrase describing the task, best match first, one row per tool, a page at a time.",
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
