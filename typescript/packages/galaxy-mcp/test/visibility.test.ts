import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { toolNames } from "../src/server";
import { TOOL_TAGS } from "../src/visibility";

/** The Python server's tools and their tags, from the contract it generates. */
const python: { name: string; tags: string[] }[] = JSON.parse(
  readFileSync(new URL("../../../../contract/mcp-surface.json", import.meta.url), "utf8"),
).tools;

const CARD_TOOLS = ["show_histories", "show_history", "show_datasets"];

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
