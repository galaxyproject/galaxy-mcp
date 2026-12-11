import { describe, it, expect } from "vitest";
import { searchToolsByKeywordsOp, searchToolsByKeywords } from "../../src/operations/search-tools-by-keywords";
import { mockClient } from "../util/mock-client";
import { paginate } from "../../src/operations/pagination";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

const LISTING = [
  { id: "csv_tool", name: "CSV Parser", description: "Parse CSV files", versions: ["1.1"] },
  { id: "tabular_tool", name: "Tabular Processor", description: "Process tabular data", versions: ["2.0"] },
  { id: "csv2tab", name: "Convert", description: "csv to tabular", versions: ["1.0"] },
  { id: "fasta_tool", name: "FASTA Reader", description: "Read FASTA", versions: ["1.0"] },
];

/** The listing, and Galaxy's search answering `answers[q]` (or failing when `answers` is null). */
const galaxy = (answers: Record<string, string[]> | null, asked: string[] = []) =>
  mockClient({
    GET: (path, init) => {
      expect(path).toBe("/api/tools");
      const q = init.params.query.q;
      if (q === undefined) return { data: LISTING, response: { status: 200 } };
      asked.push(q);
      return answers === null
        ? { data: undefined, error: { err_msg: "broken" }, response: { status: 500 } }
        : { data: answers[q] ?? [], response: { status: 200 } };
    },
  });

describe("search_tools_by_keywords", () => {
  it("asks Galaxy's search once per keyword and fetches no tool details", async () => {
    const asked: string[] = [];
    const { items } = await searchToolsByKeywords(
      { keywords: ["csv", "fasta"] },
      ctxWith(galaxy({ csv: ["csv_tool"], fasta: ["fasta_tool"] }, asked)),
    );
    expect(items.map((t) => t.id)).toEqual(["csv_tool", "fasta_tool"]);
    expect(asked).toEqual(["csv", "fasta"]);
  });

  it("returns each tool once, those holding more of the keywords first", async () => {
    const { items } = await searchToolsByKeywords(
      { keywords: ["csv", "tabular"] },
      ctxWith(galaxy({ csv: ["csv_tool", "csv2tab"], tabular: ["tabular_tool", "csv2tab"] })),
    );
    expect(items.map((t) => t.id)).toEqual(["csv2tab", "csv_tool", "tabular_tool"]);
    expect(items[0]).toEqual({ id: "csv2tab", name: "Convert", description: "csv to tabular", versions: ["1.0"] });
  });

  it("falls back on the listing when Galaxy's search fails", async () => {
    const { items } = await searchToolsByKeywords({ keywords: ["fasta"] }, ctxWith(galaxy(null)));
    expect(items.map((t) => t.id)).toEqual(["fasta_tool"]);
  });

  // Galaxy answers [] when its search index has not been built yet.
  it("matches a keyword Galaxy's search finds nothing for in the listing", async () => {
    const { items } = await searchToolsByKeywords(
      { keywords: ["csv", "fasta"] },
      ctxWith(galaxy({ csv: ["csv_tool"], fasta: [] })),
    );
    expect(items.map((t) => t.id)).toEqual(["csv_tool", "fasta_tool"]);
  });

  it("skips blank keywords", async () => {
    const asked: string[] = [];
    const { items } = await searchToolsByKeywords(
      { keywords: ["csv", "  "] },
      ctxWith(galaxy({ csv: ["csv_tool"] }, asked)),
    );
    expect(items.map((t) => t.id)).toEqual(["csv_tool"]);
    expect(asked).toEqual(["csv"]);
  });

  it("project returns message with match count", () => {
    const paged = paginate([{ id: "t1" }, { id: "t2" }], { limit: 50, offset: 0, noun: "tools" });
    const msg = searchToolsByKeywordsOp.project!(paged, { keywords: ["fastqc"] } as never);
    expect(msg.message).toBe("Found 2 tools matching keywords: fastqc, returning 2");
  });
});

describe("search_tools_by_keywords paging", () => {
  // Galaxy's search answers nothing usable, so every tool matches through the listing.
  const byName = (n: number) =>
    mockClient({
      GET: () => ({
        data: Array.from({ length: n }, (_, k) => ({
          id: `toolshed.g2.bx.psu.edu/repos/iuc/bwa_mem_${k}/bwa_mem_${k}/0.7.17+galaxy1`,
          name: `Map with BWA-MEM variant ${k}`,
          description: "map medium and long reads (> 100 bp) against a reference genome",
          versions: ["0.7.17+galaxy0", "0.7.17+galaxy1"],
          version: "0.7.17+galaxy1",
        })),
        response: { status: 200 },
      }),
    });

  it("returns the default page of 50 and points at the next", async () => {
    const out = await searchToolsByKeywords({ keywords: ["bwa"] }, ctxWith(byName(400)));
    expect(out.items).toHaveLength(50);
    expect(out.pagination).toMatchObject({ total: 400, returned: 50, hasNext: true, nextOffset: 50 });
  });

  it("honours an explicit page", async () => {
    const out = await searchToolsByKeywords({ keywords: ["bwa"], limit: 10, offset: 395 }, ctxWith(byName(400)));
    expect(out.items).toHaveLength(5);
    expect(out.pagination).toMatchObject({ hasNext: false, hasPrevious: true });
  });

  it("rejects a limit over the ceiling the Python tool sets, without calling Galaxy", async () => {
    const client = mockClient({ GET: () => { throw new Error("should not reach Galaxy"); } });
    await expect(searchToolsByKeywords({ keywords: ["bwa"], limit: 201 }, ctxWith(client))).rejects.toThrow(
      /at most 200/,
    );
  });

  it("reports a keyword that matches nothing as an empty last page", async () => {
    const out = await searchToolsByKeywords({ keywords: ["zzz-no-match-zzz"] }, ctxWith(byName(400)));
    expect(out.items).toEqual([]);
    expect(out.pagination).toMatchObject({ total: 0, hasNext: false });
  });
});
