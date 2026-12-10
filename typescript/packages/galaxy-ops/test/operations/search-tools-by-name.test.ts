import { describe, it, expect } from "vitest";
import { searchToolsByNameOp, searchToolsByName } from "../../src/operations/search-tools-by-name";
import { mockClient } from "../util/mock-client";
import { paginate } from "../../src/operations/pagination";
import { toolIndex } from "../util/tool-fixture";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

const TOOLS = [
  { id: "fastqc_tool", name: "FastQC", description: "Quality control" },
  { id: "trimmomatic", name: "Trimmomatic", description: "Trimming reads" },
  // id-only match fixture: name/description intentionally contain no part of the id
  { id: "toolxyz_internal_id", name: "Read Processor", description: "Processes sequencing reads" },
  { id: "cat1", name: "Concatenate", description: "Join files together" },
];

describe("search_tools_by_name", () => {
  it("reads the listing with in_panel=false, asks Galaxy's search, and filters by name", async () => {
    const asked: unknown[] = [];
    const client = mockClient({
      GET: (path, init) => {
        expect(path).toBe("/api/tools");
        asked.push(init.params.query);
        return init.params.query.q === undefined
          ? { data: TOOLS, response: { status: 200 } }
          : { data: ["fastqc_tool"], response: { status: 200 } };
      },
    });
    const { items: out } = await searchToolsByName({ query: "fastqc" }, ctxWith(client));
    expect(out).toHaveLength(1);
    expect(out[0].id).toBe("fastqc_tool");
    expect(asked).toEqual([{ in_panel: false }, { q: "fastqc" }]);
  });

  it("returns Galaxy's answer in its order, one row per tool, the newest version", async () => {
    const guid = "toolshed.g2.bx.psu.edu/repos/bgruening/text_processing/tp_head_tool";
    const listing = [
      { id: `${guid}/1.1.0`, name: "Select first", description: "", version: "1.1.0", versions: ["1.1.0", "9.3"] },
      { id: `${guid}/9.3`, name: "Select first", description: "", version: "9.3", versions: ["1.1.0", "9.3"] },
      { id: "cat1", name: "Concatenate", description: "" },
    ];
    const client = mockClient({
      GET: (_path, init) =>
        init.params.query.q === undefined
          ? { data: listing, response: { status: 200 } }
          : { data: ["cat1", `${guid}/1.1.0`, `${guid}/9.3`], response: { status: 200 } },
    });
    const { items } = await searchToolsByName({ query: "print the top of a file" }, ctxWith(client));
    expect(items.map((t) => t.id)).toEqual(["cat1", `${guid}/9.3`]);
    // A full versioned ID names that version, and comes first.
    const { items: exact } = await searchToolsByName({ query: `${guid}/1.1.0` }, ctxWith(client));
    expect(exact.map((t) => t.id)).toEqual([`${guid}/1.1.0`, "cat1"]);
  });

  it("names the newest version for an unversioned ID that several installed versions share", async () => {
    const listing = [
      { id: "Grep1", name: "Select", description: "", version: "1.0.1", versions: ["1.0.1", "1.0.4"] },
      { id: "Grep1", name: "Select", description: "", version: "1.0.4", versions: ["1.0.1", "1.0.4"] },
      { id: "cat1", name: "Concatenate", description: "" },
    ];
    const client = mockClient({
      GET: (_path, init) =>
        init.params.query.q === undefined
          ? { data: listing, response: { status: 200 } }
          : { data: ["cat1", "Grep1"], response: { status: 200 } },
    });
    const { items } = await searchToolsByName({ query: "grep1" }, ctxWith(client));
    expect(items.map((t) => [t.id, t.version])).toEqual([
      ["Grep1", "1.0.4"],
      ["cat1", undefined],
    ]);
  });

  it("puts a built-in ID first even when a Tool Shed tool with that short ID is listed before it", async () => {
    const shed = "toolshed.g2.bx.psu.edu/repos/devteam/grouping/Grouping1/2.1.4";
    const listing = [
      { id: shed, name: "Group", description: "", version: "2.1.4", versions: ["2.1.4"] },
      { id: "Grouping1", name: "Group", description: "" },
    ];
    const client = mockClient({
      GET: (_path, init) =>
        init.params.query.q === undefined
          ? { data: listing, response: { status: 200 } }
          : { data: ["cat1"], response: { status: 200 } },
    });
    const { items } = await searchToolsByName({ query: "Grouping1" }, ctxWith(client));
    expect(items.map((t) => t.id)).toEqual(["Grouping1", shed]);
  });

  it("finds nothing for a blank query, and does not ask Galaxy", async () => {
    const asked: unknown[] = [];
    const client = mockClient({
      GET: (_path, init) => {
        asked.push(init.params.query);
        return { data: TOOLS, response: { status: 200 } };
      },
    });
    for (const query of ["", "   "]) {
      const { items } = await searchToolsByName({ query }, ctxWith(client));
      expect(items).toEqual([]);
    }
    expect(asked.every((q: any) => q.q === undefined)).toBe(true);
  });

  it("puts the tool whose ID is the query first, and looks up no hidden tool", async () => {
    const listing = [
      { id: "tp_sort_header_tool", name: "Sort", description: "like sort1" },
      { id: "cat1", name: "Concatenate", description: "" },
    ];
    const asked: string[] = [];
    const client = mockClient({
      GET: (path, init) => {
        asked.push(path);
        return init.params.query.q === undefined
          ? { data: listing, response: { status: 200 } }
          : { data: ["tp_sort_header_tool", "cat1"], response: { status: 200 } };
      },
    });
    const { items } = await searchToolsByName({ query: "CAT1" }, ctxWith(client));
    expect(items.map((t) => t.id)).toEqual(["cat1", "tp_sort_header_tool"]);
    await searchToolsByName({ query: "sort1" }, ctxWith(client));
    expect(asked.every((path) => path === "/api/tools")).toBe(true);
  });

  // Galaxy answers [] when it has no search index, or has not built it yet after a restart.
  it("falls back on the listing when Galaxy's search finds nothing", async () => {
    const client = mockClient({
      GET: (_path, init) =>
        init.params.query.q === undefined
          ? { data: TOOLS, response: { status: 200 } }
          : { data: [], response: { status: 200 } },
    });
    const { items } = await searchToolsByName({ query: "concatenate" }, ctxWith(client));
    expect(items.map((t) => t.id)).toEqual(["cat1"]);
  });

  it("falls back on the listing when Galaxy's search fails", async () => {
    const client = mockClient({
      GET: (_path, init) =>
        init.params.query.q === undefined
          ? { data: TOOLS, response: { status: 200 } }
          : { data: undefined, error: { err_msg: "broken" }, response: { status: 500 } },
    });
    const { items } = await searchToolsByName({ query: "concatenate" }, ctxWith(client));
    expect(items.map((t) => t.id)).toEqual(["cat1"]);
  });

  it("finds the tools holding the words of the query", async () => {
    const tools = [
      { id: "Count1", name: "Count", description: "occurrences of each record" },
      { id: "htseq_count", name: "htseq-count", description: "Count aligned reads" },
      { id: "sort1", name: "Sort", description: "data in ascending or descending order" },
    ];
    const client = mockClient({ GET: () => ({ data: tools, response: { status: 200 } }) });
    const ids = async (query: string) =>
      (await searchToolsByName({ query }, ctxWith(client))).items.map((t) => t.id);
    expect(await ids("Count occurrences")).toEqual(["Count1"]);
    expect(await ids("count reads")).toEqual(["htseq_count"]);
    expect(await ids("count bases")).toEqual([]);
    // A single character is in nearly every tool, so a query with one finds no more.
    expect(await ids("c o u n t")).toEqual([]);
    expect(await ids("R count")).toEqual([]);
    // Punctuation around a word is no part of it, and punctuation alone is no word.
    expect(await ids("Sort - data in ascending or descending order")).toEqual(["sort1"]);
    expect(await ids("(Count) occurrences,")).toEqual(["Count1"]);
    expect(await ids("- -")).toEqual([]);
    expect(await ids("(count)")).toEqual([]);
  });

  it("matches against id when name/description do not match", async () => {
    const client = mockClient({
      GET: () => ({ data: TOOLS, response: { status: 200 } }),
    });
    // "toolxyz_internal_id" contains "toolxyz" -- the name ("Read Processor") and
    // description ("Processes sequencing reads") have no substring match, so this
    // exercises the id-only branch exclusively
    const { items: out } = await searchToolsByName({ query: "toolxyz" }, ctxWith(client));
    expect(out).toHaveLength(1);
    expect(out[0].id).toBe("toolxyz_internal_id");
  });

  it("matches against description (case-insensitive)", async () => {
    const client = mockClient({
      GET: () => ({ data: TOOLS, response: { status: 200 } }),
    });
    const { items: out } = await searchToolsByName({ query: "join files" }, ctxWith(client));
    expect(out).toHaveLength(1);
    expect(out[0].id).toBe("cat1");
  });

  /**
   * Case folding is Unicode data too, and the two runtimes read different editions of it.
   * The other server was asked directly:
   *
   *   >>> "\u0264".lower() in "RAMS HORN \ua7cb".lower()   -> False
   *
   * because it has no case mapping for the capital rams horn at all, while `toLowerCase`
   * here folds it onto the small one and reports a match nobody else makes.
   */
  it("case-folds a needle the way the other server does, not the way this runtime does", async () => {
    const client = mockClient({
      GET: () => ({
        data: [{ id: "rams_horn", name: "Rams Horn \ua7cb", description: "" }],
        response: { status: 200 },
      }),
    });
    const { items: out } = await searchToolsByName({ query: "\u0264" }, ctxWith(client));
    expect(out).toHaveLength(0);
  });

  /**
   * And the other half of case folding, which a table of mappings does not cover: whether a
   * sigma is at the end of a word. The other server was asked directly:
   *
   *   >>> "\u1c8a\u03a3".lower()          -> '\u1c8a\u03c3'
   *   >>> "\u03c3" in "\u1c8a\u03a3".lower() -> True
   *
   * U+1C8A lowercases to itself on both runtimes, so it is not a mapping difference at all --
   * it is a cased letter here and unassigned there, and this runtime therefore reads the sigma
   * after it as final. A needle of a plain sigma then finds the tool on that server and not on
   * this one. Also pinned end to end as the golden envelope
   * `search_tools_by_name/sigma_after_a_letter_assigned_after_unicode_15`.
   */
  it("finds a sigma the other server does not make final", async () => {
    const client = mockClient({
      GET: () => ({
        data: [{ id: "t", name: "\u1c8a\u03a3", description: "" }],
        response: { status: 200 },
      }),
    });
    const { items: out } = await searchToolsByName({ query: "\u03c3" }, ctxWith(client));
    expect(out).toHaveLength(1);
    expect(out[0]!.id).toBe("t");
  });

  it("returns empty array when no match", async () => {
    const client = mockClient({
      GET: () => ({ data: TOOLS, response: { status: 200 } }),
    });
    const { items: out } = await searchToolsByName({ query: "zzznomatch" }, ctxWith(client));
    expect(out).toHaveLength(0);
  });

  it("throws on 500 error", async () => {
    const client = mockClient({
      GET: () => ({ error: { err_msg: "server error" }, response: { status: 500 } }),
    });
    await expect(searchToolsByName({ query: "anything" }, ctxWith(client))).rejects.toThrow();
  });

  it("project returns message with count and query", () => {
    const paged = paginate([{ id: "t1", name: "Tool" }], { limit: 25, offset: 0, noun: "tools" });
    const msg = searchToolsByNameOp.project!(paged, { query: "tool" } as never);
    expect(msg.message).toBe("Found 1 tools matching 'tool', returning 1");
  });
});

describe("search_tools_by_name paging", () => {
  const serving = (n: number) => mockClient({ GET: () => ({ data: toolIndex(n), response: { status: 200 } }) });

  it("returns the default page of 25 and points at the next", async () => {
    const out = await searchToolsByName({ query: "bwa" }, ctxWith(serving(200)));
    expect(out.items).toHaveLength(25);
    expect(out.pagination).toMatchObject({ total: 200, returned: 25, hasNext: true, nextOffset: 25 });
  });

  it("honours an explicit page", async () => {
    const out = await searchToolsByName({ query: "bwa", limit: 10, offset: 195 }, ctxWith(serving(200)));
    expect(out.items).toHaveLength(5);
    expect(out.pagination).toMatchObject({ hasNext: false, hasPrevious: true });
  });

  it("rejects a limit over the ceiling the Python tool sets, without calling Galaxy", async () => {
    const client = mockClient({ GET: () => { throw new Error("should not reach Galaxy"); } });
    await expect(searchToolsByName({ query: "bwa", limit: 101 }, ctxWith(client))).rejects.toThrow(/at most 100/);
  });

  it("reports a query that matches nothing as an empty last page", async () => {
    const out = await searchToolsByName({ query: "zzz-no-match-zzz" }, ctxWith(serving(200)));
    expect(out.items).toEqual([]);
    expect(out.pagination).toMatchObject({ total: 0, hasNext: false });
  });

});
