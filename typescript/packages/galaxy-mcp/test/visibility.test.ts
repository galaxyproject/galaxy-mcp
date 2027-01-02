import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import type { Tool } from "@modelcontextprotocol/sdk/types.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { buildServer, checkToolFilter, toolNames, type ServerOptions } from "../src/server";
import { hiddenTools, TOOL_TAGS, toolFilterFromEnv } from "../src/visibility";
import { cardPage } from "../src/apps/card-page";
import { DATASETS_CARD_URI, HISTORY_CARD_URI, historyCard } from "../src/apps/cards";
import { loadManifest } from "./parity/surfaces";

/** The Python server's tools and their tags, from the contract it generates. */
const python = loadManifest().tools;

const CARD_TOOLS = ["show_histories", "show_history", "show_datasets", "read_dataset_bytes", "read_pdf_library"];

describe("tool tags", () => {
  it("tag every tool this server can serve, and nothing else", () => {
    expect(Object.keys(TOOL_TAGS).sort()).toEqual([...toolNames(), ...CARD_TOOLS].sort());
  });

  it("are the Python server's tags for every tool both servers have", () => {
    const shared = python.filter(({ name }) => name in TOOL_TAGS);
    expect(shared.length).toBeGreaterThan(40);
    for (const { name, tags } of shared) {
      expect([...TOOL_TAGS[name]!].sort(), name).toEqual([...tags].sort());
    }
  });

  it("give each card tool the tags of the read it shows", () => {
    expect(TOOL_TAGS.show_histories).toEqual(TOOL_TAGS.get_histories);
    expect(TOOL_TAGS.show_history).toEqual(TOOL_TAGS.get_history_contents);
    expect(TOOL_TAGS.show_datasets).toEqual(["datasets", "read", "core"]);
  });
});

async function listed(options: ServerOptions): Promise<{ client: Client; names: string[]; tools: Tool[] }> {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(createGalaxyContext({ baseUrl: "http://galaxy.invalid", apiKey: "k" }), options).connect(serverSide);
  const client = new Client({ name: "visibility-test", version: "0" });
  await client.connect(clientSide);
  const { tools } = await client.listTools();
  return { client, names: tools.map((tool) => tool.name).sort(), tools };
}

const tagged = (wanted: (tags: readonly string[]) => boolean) =>
  Object.entries(TOOL_TAGS)
    .filter(([name, tags]) => !CARD_TOOLS.includes(name) && wanted(tags))
    .map(([name]) => name)
    .sort();

describe("tag filters", () => {
  it("keep only the tools carrying an included tag", async () => {
    const { names } = await listed({ includeTags: ["core", "iwc"] });
    expect(names).toEqual(tagged((tags) => tags.includes("core") || tags.includes("iwc")));
  });

  it("then drop the tools carrying an excluded tag", async () => {
    const { names } = await listed({ includeTags: ["core"], excludeTags: ["write"] });
    expect(names).toEqual(tagged((tags) => tags.includes("core") && !tags.includes("write")));
    expect(names).toContain("get_histories");
    expect(names).not.toContain("run_tool");
  });

  it("leave a hidden tool uncallable by name", async () => {
    const { client } = await listed({ excludeTags: ["write"] });
    const answer = await client.callTool({ name: "create_history", arguments: { history_name: "x" } });
    expect(answer.isError).toBe(true);
    expect(JSON.stringify(answer.content)).toContain("Tool create_history not found");
  });

  it("answer an empty list when they leave no tool", async () => {
    const { names } = await listed({ includeTags: ["user"], excludeTools: ["get_user"] });
    expect(names).toEqual([]);
  });

  it("hide a card tool with its read", async () => {
    const { names } = await listed({ apps: true, excludeTags: ["histories"] });
    expect(names).not.toContain("show_history");
    expect(names).not.toContain("get_history_contents");
    expect(names).toContain("show_datasets");
  });

  it("are read from the environment as comma-separated lists, as the Python server reads them", () => {
    expect(toolFilterFromEnv({ GALAXY_MCP_INCLUDE_TAGS: " core, iwc ,", GALAXY_MCP_EXCLUDE_TAGS: "" })).toEqual({
      includeTags: ["core", "iwc"],
      excludeTags: undefined,
      excludeTools: undefined,
    });
    expect(hiddenTools({}).size).toBe(0);
  });
});

describe("hiding tools by name", () => {
  it("hides exactly the named tools, after the tag filters", async () => {
    const { names } = await listed({ excludeTags: ["pages"], excludeTools: ["list_history_ids", "get_tool_panel"] });
    expect(names).toEqual(
      tagged((tags) => !tags.includes("pages")).filter((name) => !["list_history_ids", "get_tool_panel"].includes(name)),
    );
  });

  it("refuses a name no tool has, so a misspelling is not silently ignored", () => {
    expect(() => checkToolFilter({ excludeTools: ["list_history_id", "get_user"] })).toThrow(
      "GALAXY_MCP_EXCLUDE_TOOLS names no such tool: list_history_id",
    );
    expect(() => buildServer(createGalaxyContext({ baseUrl: "http://galaxy.invalid", apiKey: "k" }), { excludeTools: ["nope"] })).toThrow(
      "nope",
    );
  });

  it("hides any tool when the cards are off", () => {
    expect(checkToolFilter({ excludeTools: ["get_history_contents"] })).toEqual(new Set(["get_history_contents"]));
  });

  it("refuses, with the cards on, to hide a tool a shown card calls", () => {
    expect(() => checkToolFilter({ apps: true, excludeTools: ["get_history_contents"] })).toThrow(
      "show_history calls get_history_contents, which is hidden",
    );
  });

  it("allows it, with the cards on, when the card is hidden too", async () => {
    const { names } = await listed({ apps: true, excludeTools: ["get_history_contents", "show_history"] });
    expect(names).not.toContain("show_history");
    expect(names).toContain("show_histories");
  });

  it("lets a card's rows open to their detail alone when get_dataset_details is hidden", async () => {
    const { client, names } = await listed({ apps: true, excludeTools: ["get_dataset_details"] });
    expect(names).toEqual(expect.arrayContaining(["show_history", "show_datasets"]));
    expect(names).not.toContain("get_dataset_details");
    expect(() => checkToolFilter({ apps: true, excludeTools: ["get_dataset_details"] })).not.toThrow();
    for (const uri of [HISTORY_CARD_URI, DATASETS_CARD_URI]) {
      const { contents } = await client.readResource({ uri });
      expect((contents[0] as { text: string }).text).toContain('const CONTENT_TOOL = null;');
    }
    expect(cardPage(historyCard)).toContain('const CONTENT_TOOL = "get_dataset_details";');
  });

  it("shows no figures when the read behind them is hidden, and serves it only with a card that uses it", async () => {
    const { client } = await listed({ apps: true, excludeTools: ["read_dataset_bytes"] });
    const { contents } = await client.readResource({ uri: DATASETS_CARD_URI });
    expect((contents[0] as { text: string }).text).toContain("const FIGURE_TOOL = null;");
    // PDF.js is of no use without the PDF.
    expect((await listed({ apps: true, excludeTools: ["read_dataset_bytes"] })).names).not.toContain("read_pdf_library");
    expect((await listed({ apps: false })).names).not.toContain("read_dataset_bytes");
    expect((await listed({ apps: true, excludeTools: ["show_history", "show_datasets"] })).names).not.toContain("read_dataset_bytes");
  });

  it("shows images but no PDFs when only PDF.js is hidden", async () => {
    const { client, names } = await listed({ apps: true, excludeTools: ["read_pdf_library"] });
    const { contents } = await client.readResource({ uri: DATASETS_CARD_URI });
    const page = (contents[0] as { text: string }).text;
    expect(page).toContain('const FIGURE_TOOL = "read_dataset_bytes";');
    expect(page).toContain("const PDF_TOOL = null;");
    expect(names).toContain("read_dataset_bytes");
  });

  it("keeps a hidden card's read to the model", async () => {
    const { tools } = await listed({ apps: true, excludeTools: ["show_history"] });
    const visibility = (name: string) => (tools.find((tool) => tool.name === name)?._meta?.["ui"] as { visibility?: string[] } | undefined)?.visibility;
    expect(visibility("get_history_contents")).toEqual(["model"]);
    expect(visibility("get_histories")).toBeUndefined();
  });

  it("is read from the environment", () => {
    expect(toolFilterFromEnv({ GALAXY_MCP_EXCLUDE_TOOLS: "list_history_ids, get_tool_panel" }).excludeTools).toEqual([
      "list_history_ids",
      "get_tool_panel",
    ]);
  });
});
