import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage, galaxyLabel } from "../src/apps/card-page";
import { DATASETS_CARD_URI, HISTORIES_CARD_URI, HISTORY_CARD_URI, datasetsCard, historiesCard, historyCard } from "../src/apps/cards";
import { buildServer, toolNames } from "../src/server";
import { runCard, toolResult } from "./card-host";

const histories = [
  { id: "h1", name: "RNA-seq", count: 4, update_time: "2026-10-21T12:00:00.000000" },
  { id: "h2", name: "ChIP-seq", count: 9, update_time: "2026-10-20T12:00:00.000000" },
];
const contents = [
  { id: "d1", hid: 1, name: "reads.fastq", history_content_type: "dataset", extension: "fastqsanger", state: "ok" },
  { id: "c1", hid: 2, name: "samples", history_content_type: "dataset_collection", collection_type: "list", element_count: 3 },
];
const detailed = [
  { id: "d1", hid: 1, name: "reads.fastq", history_content_type: "dataset", extension: "fastqsanger", state: "ok", accessible: true, file_size: 2048 },
  { id: "d2", hid: 5, name: "counts.tsv", history_content_type: "dataset", extension: "tabular", state: "ok", accessible: true, file_size: 4096 },
];
const reads = "@r1\nACGT\n+\nIIII\n@r2\nTTGA\n+\nIIII\n";
// A Galaxy that only knows its history list, one history's contents and one dataset's text.
const ctx = createGalaxyContext({
  baseUrl: "http://galaxy.invalid",
  apiKey: "k",
  fetchImpl: async (request) => {
    const url = new URL(request instanceof Request ? request.url : String(request));
    if (url.pathname === "/api/histories") return Response.json(histories);
    if (url.pathname === "/api/histories/h1/contents" && url.searchParams.get("q") === "type_id-in") {
      // Only the asked-for items of this history, in Galaxy's own order.
      const asked = url.searchParams.get("qv")!.split(",");
      return Response.json(detailed.filter((item) => asked.includes(`dataset-${item.id}`)));
    }
    // h9 lists its contents like h1 but will not give its own record, and so not its name.
    if (/^\/api\/histories\/h[19]\/contents$/.test(url.pathname)) return Response.json({ contents, stats: { total_matches: contents.length } });
    if (url.pathname === "/api/histories/h1") return Response.json({ id: "h1", name: "RNA-seq run" });
    if (url.pathname === "/api/datasets/d1") return Response.json({ ...contents[0], file_size: 2048 });
    if (url.pathname === "/api/datasets/d1/get_content_as_text") return Response.json({ item_data: reads, truncated: false });
    return new Response("not found", { status: 404 });
  },
});

async function connect(apps: boolean): Promise<Client> {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(ctx, { apps }).connect(serverSide);
  const client = new Client({ name: "apps-test", version: "0" });
  await client.connect(clientSide);
  return client;
}

describe("MCP Apps cards", () => {
  it("are off by default, so the tools are the operations and nothing else", async () => {
    const client = await connect(false);
    const { tools } = await client.listTools();
    expect(tools.map((t) => t.name).sort()).toEqual(toolNames().sort());
    expect(tools.some((t) => t._meta)).toBe(false);
    expect(client.getServerCapabilities()?.resources).toBeUndefined();
  });

  it("add a show_* tool beside each read, pointing at its card, and change nothing else", async () => {
    const off = (await (await connect(false)).listTools()).tools;
    const { tools } = await (await connect(true)).listTools();
    expect(tools.map((t) => t.name).sort()).toEqual([...toolNames(), "show_datasets", "show_histories", "show_history"].sort());
    // The one difference: tools the cards do not call are kept to the model (see the next test).
    const withoutVisibility = tools.filter((t) => !t.name.startsWith("show_")).map(({ _meta, ...rest }) => {
      const { visibility: _v, ...ui } = ((_meta?.ui ?? {}) as Record<string, unknown>);
      return Object.keys(ui).length ? { ...rest, _meta: { ...(_meta as object), ui } } : rest;
    });
    expect(withoutVisibility).toEqual(off);
    for (const [show, read, uri] of [
      ["show_histories", "get_histories", HISTORIES_CARD_URI],
      ["show_history", "get_history_contents", HISTORY_CARD_URI],
    ] as const) {
      const shown = tools.find((t) => t.name === show)!;
      const plain = tools.find((t) => t.name === read)!;
      expect(shown._meta).toEqual({ ui: { resourceUri: uri, visibility: ["model"] } });
      expect(shown.inputSchema).toEqual(plain.inputSchema);
      expect(shown.annotations).toEqual(plain.annotations);
      expect(shown.description).toContain(`use ${read}, which shows nothing`);
      expect(shown.description).toContain(plain.description!);
    }
  });

  it("let a card's frame call only the reads it pages through and opens rows with, keeping every other tool to the model", async () => {
    const { tools } = await (await connect(true)).listTools();
    const visibility = (name: string) => (tools.find((t) => t.name === name)!._meta?.ui as { visibility?: string[] } | undefined)?.visibility;
    const callable = ["get_dataset_details", "get_histories", "get_history_contents", "show_datasets"];
    for (const name of callable) expect(visibility(name), name).toBeUndefined();
    // Those four are what the cards' own definitions name, which is where the server reads them from.
    const named = [historiesCard, historyCard, datasetsCard].flatMap((card) => [card.pageTool, card.openTool, card.content?.tool]).filter(Boolean);
    expect([...new Set(named)].sort()).toEqual(callable);
    for (const tool of tools.filter((t) => !callable.includes(t.name))) {
      expect(visibility(tool.name), tool.name).toEqual(["model"]);
    }
    expect(visibility("run_tool")).toEqual(["model"]);
    expect(tools.find((t) => t.name === "show_history")!._meta).toEqual({ ui: { resourceUri: HISTORY_CARD_URI, visibility: ["model"] } });
    // With the cards off nothing is advertised differently.
    expect((await (await connect(false)).listTools()).tools.some((t) => t._meta)).toBe(false);
  });

  it("serve each card as an MCP App", async () => {
    const client = await connect(true);
    for (const card of [historiesCard, historyCard, datasetsCard]) {
      const { contents: served } = await client.readResource({ uri: card.uri });
      // Each page names the Galaxy this server is over.
      expect(served).toEqual([expect.objectContaining({ uri: card.uri, mimeType: "text/html;profile=mcp-app", text: cardPage(card, "galaxy.invalid") })]);
    }
  });

  it("name a Galaxy by its host and the path it is served under", () => {
    expect(galaxyLabel("https://usegalaxy.org/")).toBe("usegalaxy.org");
    expect(galaxyLabel("https://example.org:8443/galaxy/")).toBe("example.org:8443/galaxy");
    expect(galaxyLabel("not a url")).toBeUndefined();
    expect(galaxyLabel(undefined)).toBeUndefined();
  });

  it("answer each show_* call as its read, show_history with the history's name beside it", async () => {
    const client = await connect(true);
    const envelope = async (name: string, args: Record<string, unknown>) => {
      const result = await client.callTool({ name, arguments: args });
      expect(result.isError).toBeFalsy();
      return JSON.parse((result.content as { text: string }[])[0]!.text);
    };
    expect(await envelope("show_histories", { limit: 1, offset: 0 })).toEqual(await envelope("get_histories", { limit: 1, offset: 0 }));
    const read = await envelope("get_history_contents", { history_id: "h1", limit: 5 });
    expect(await envelope("show_history", { history_id: "h1", limit: 5 })).toEqual({ ...read, data: { ...read.data, history_name: "RNA-seq run" } });
    // A history that will not give its name is still shown.
    expect(await envelope("show_history", { history_id: "h9", limit: 5 })).toEqual(await envelope("get_history_contents", { history_id: "h9", limit: 5 }));
  });

  it("each carry a script that parses", () => {
    for (const card of [historiesCard, historyCard, datasetsCard]) {
      const script = cardPage(card).match(/<script>([\s\S]*)<\/script>/)![1]!;
      expect(() => new Function(script)).not.toThrow();
    }
  });
});

describe("show_datasets", () => {
  it("shows the chosen datasets in the order chosen, and says which did not come back", async () => {
    const client = await connect(true);
    const tool = (await client.listTools()).tools.find((t) => t.name === "show_datasets")!;
    expect(tool._meta).toEqual({ ui: { resourceUri: DATASETS_CARD_URI } });
    expect(tool.annotations).toEqual({ readOnlyHint: true, destructiveHint: false });

    const shown = await client.callTool({
      name: "show_datasets",
      arguments: { history_id: "h1", dataset_ids: ["d2", "gone", "d1"], caption: "Inputs for the next step" },
    });
    const answer = JSON.parse((shown.content as { text: string }[])[0]!.text);
    expect(answer).toMatchObject({ success: true, message: "Showing 2 of 3 selected datasets", count: 3 });
    expect(answer.data.caption).toBe("Inputs for the next step");
    expect(answer.data.selected.map((s: { id: string; status: string }) => [s.id, s.status])).toEqual([
      ["d2", "available"],
      ["gone", "unavailable"],
      ["d1", "available"],
    ]);
  });

  it("refuses an empty or oversized selection, and reports Galaxy's errors", async () => {
    const client = await connect(true);
    for (const dataset_ids of [[], Array.from({ length: 21 }, (_, i) => `d${i}`)]) {
      const refused = await client.callTool({ name: "show_datasets", arguments: { history_id: "h1", dataset_ids } });
      expect(refused.isError).toBe(true);
    }
    const missing = await client.callTool({ name: "show_datasets", arguments: { history_id: "nope", dataset_ids: ["d1"] } });
    expect(missing.isError).toBe(true);
    expect(JSON.stringify(missing.content)).toContain("Failed to show datasets");
  });
});

describe("the datasets card", () => {
  it("heads the selection with what came back, labels the caption as the assistant's, and fetches nothing more", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    const selected = [
      { id: "d2", status: "available", dataset: detailed[1] },
      { id: "gone", status: "unavailable" },
      { id: "d9", status: "inaccessible", dataset: { id: "d9", hid: 9, name: "private.bam" } },
    ];
    await card.open({ history_id: "h1" }, { history_id: "h1", selected, available: 1, caption: "Inputs for the next step" }, null);
    expect(card.scope()).toBe("Chosen by the assistant \u00b7 2 unavailable \u00b7 Showing 3 of 3");
    expect(card.root.text).toContain("Assistant noteInputs for the next step");
    expect(card.rows()).toEqual(["counts.tsv", "gone", "private.bam"]);
    // Galaxy's number for the datasets it returned a record of; the one it did not has none.
    expect(card.numbers()).toEqual(["5:", "9:"]);
    expect(card.root.text).toContain("Not available in this history");
    expect(card.root.text).toContain("You do not have access to this dataset");
    expect(card.button("Show more")).toBeUndefined();
  });
});

describe("the history card", () => {
  it("names its scope from the arguments it was opened with", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1", visible: false, order: "create_time-dsc" }, { history_id: "h1", contents }, { total_items: 2, has_next: false, next_offset: null });
    expect(card.scope()).toBe("Including hidden items · Sorted by creation time, newest first · Showing 2 of 2");
  });

  it("names every order get_history_contents takes, except the default order by number", async () => {
    const client = await connect(true);
    const tool = (await client.listTools()).tools.find((t) => t.name === "get_history_contents")!;
    const orders = (tool.inputSchema.properties as Record<string, { enum?: string[] }>).order!.enum!;
    const captions: Record<string, string> = {
      "hid-asc": "",
      "hid-dsc": "",
      "create_time-asc": "Sorted by creation time, oldest first",
      "create_time-dsc": "Sorted by creation time, newest first",
      "update_time-asc": "Sorted by update time, oldest first",
      "update_time-dsc": "Sorted by update time, newest first",
      "name-asc": "Sorted by name",
      "name-dsc": "Sorted by name, Z to A",
      "extension-asc": "Sorted by format",
      "extension-dsc": "Sorted by format, Z to A",
      "size-asc": "Sorted by size, smallest first",
      "size-dsc": "Sorted by size, largest first",
    };
    // A new order added to the tool fails here until the card says what it means.
    expect(Object.keys(captions).sort()).toEqual([...orders].sort());
    for (const order of orders) {
      const card = runCard(cardPage(historyCard));
      await card.initialize();
      await card.open({ history_id: "h1", order }, { history_id: "h1", contents }, { total_items: 2, has_next: false, next_offset: null });
      expect(card.scope()).toBe([captions[order], "Showing 2 of 2"].filter(Boolean).join(" · "));
    }
  });

  it("opens datasets, and names a collection's type without opening it", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, { total_items: 2, has_next: false, next_offset: null });
    expect(card.scope()).toBe("Showing 2 of 2");
    expect(card.rows()).toEqual(["reads.fastq", "samples"]);
    expect(card.numbers()).toEqual(["1:", "2:"]);
    expect(card.root.all((n) => n.className === "kind").map((n) => n.text)).toEqual(["FASTQ", "SET"]);
    expect(card.root.text).toContain("list, 3 elements");
    const openable = card.root.all((n) => n.tag === "button" && n.className === "row");
    expect(openable).toHaveLength(1);
    await openable[0]!.listeners.click!();
    expect(card.root.text).toContain("fastqsanger");
  });

  it("reads what show_history actually returns", async () => {
    const client = await connect(true);
    const args = { history_id: "h1", limit: 5 };
    const shown = await client.callTool({ name: "show_history", arguments: args });
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: args } });
    await card.deliver({ method: "ui/notifications/tool-result", params: shown });
    expect(card.rows()).toEqual(["reads.fastq", "samples"]);
    expect(card.numbers()).toEqual(["1:", "2:"]);
    expect(card.scope()).toBe("Showing 2 of 2");
    // Titled with the history's name; a result without one leaves the card's own title.
    expect(card.title()).toBe("RNA-seq run");
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    expect(card.title()).toBe("Galaxy history");
  });

  it("pages within the same history and filters", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1", deleted: true, visible: false, order: "name-asc", limit: 2 }, { history_id: "h1", contents }, { total_items: 9, has_next: true, next_offset: 2 });
    void card.click("Show more");
    expect(card.sent.at(-1)!.params).toEqual({
      name: "get_history_contents",
      arguments: { history_id: "h1", deleted: true, visible: false, order: "name-asc", limit: 20, offset: 2 },
    });
  });
});

describe("a card over several Galaxies", () => {
  it("names the Galaxy its result came from and keeps paging there", async () => {
    const card = runCard(cardPage(historyCard, { us: "usegalaxy.org", eu: "usegalaxy.eu" }));
    await card.initialize();
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1" } } });
    const answer = { success: true, data: { history_id: "h1", contents }, pagination: { total_items: 9, has_next: true, next_offset: 2 }, server: "eu" };
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
    expect(card.origin()).toBe("usegalaxy.eu");
    void card.click("Show more");
    expect(card.sent.at(-1)!.params).toEqual({ name: "get_history_contents", arguments: { history_id: "h1", server: "eu", limit: 20, offset: 2 } });
  });
});

describe("the histories card", () => {
  it("shows each history's size and keeps a name filter across pages", async () => {
    const card = runCard(cardPage(historiesCard));
    await card.initialize();
    await card.open({ name: "RNA-seq", limit: 1 }, [histories[0]], { total_items: 3, has_next: true, next_offset: 1 });
    expect(card.scope()).toBe("Named “RNA-seq” · Showing 1 of 3");
    expect(card.root.text).toContain("4 items");
    const unnamed = runCard(cardPage(historiesCard));
    await unnamed.initialize();
    await unnamed.open({ name: "" }, [], { total_items: 0, has_next: false, next_offset: null });
    expect(unnamed.scope()).toBe("Named \u201c\u201d · Showing 0 of 0");
    void card.click("Show more");
    expect(card.sent.at(-1)!.params.arguments).toEqual({ name: "RNA-seq", limit: 20, offset: 1 });
  });
});

describe("an opened dataset", () => {
  const openRow = async (card: ReturnType<typeof runCard>, index: number) => {
    await card.root.all((n) => n.tag === "button" && n.className === "row")[index]!.listeners.click!();
  };
  const preview = (lines: string | null, extra: Record<string, unknown> = {}) => ({
    dataset_id: "d1",
    dataset: { ...detailed[0], metadata_column_names: [] },
    preview: { lines, preview_lines: lines === null ? undefined : lines.split("\n").length, truncated: false, content_truncated_by_galaxy: false, ...extra },
  });
  const pre = (card: ReturnType<typeof runCard>) => card.root.all((n) => n.tag === "pre")[0];

  it("reads its content with get_dataset_details and shows Galaxy's text as text", async () => {
    const client = await connect(true);
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    await openRow(card, 0);
    const call = card.sent.at(-1)!;
    expect(call.params).toEqual({ name: "get_dataset_details", arguments: { dataset_id: "d1", include_preview: true, preview_lines: 20 } });
    expect(card.root.text).toContain("Loading content\u2026");
    await card.deliver({ id: call.id, result: await client.callTool(call.params) });
    expect(card.root.text).not.toContain("Loading");
    // One text child: what Galaxy sent, never parsed.
    expect(pre(card)!.children).toEqual([reads]);
    expect(card.root.text).toContain("fastqsanger"); // the detail stays above it
  });

  it("says when it shows only the start", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: detailed[0] }, { id: "d2", status: "available", dataset: detailed[1] }], available: 2 }, null);
    await openRow(card, 0);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview("a\nb", { truncated: true, preview_lines: 2 })) });
    expect(card.root.text).toContain("The first 2 lines; the assistant can read more.");
    await card.click("Back");
    await openRow(card, 0);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview("a\nb", { content_truncated_by_galaxy: true })) });
    expect(card.root.text).toContain("The start of the dataset; the assistant can read more.");
  });

  it("drops a reply for a row the user has left", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: detailed[0] }, { id: "d2", status: "available", dataset: detailed[1] }], available: 2 }, null);
    await openRow(card, 0);
    const first = card.sent.at(-1)!;
    await card.click("Back");
    await openRow(card, 1);
    const second = card.sent.at(-1)!;
    expect(second.params.arguments.dataset_id).toBe("d2");
    await card.deliver({ id: first.id, result: toolResult(preview("from d1")) });
    expect(pre(card)).toBeUndefined();
    expect(card.root.text).toContain("Loading content");
    await card.deliver({ id: second.id, result: toolResult(preview("from d2")) });
    expect(pre(card)!.text).toBe("from d2");
    // Nor does a late reply land on the list.
    await card.click("Back");
    await openRow(card, 0);
    const late = card.sent.at(-1)!;
    await card.click("Back");
    await card.deliver({ id: late.id, result: toolResult(preview("late")) });
    expect(card.rows()).toEqual(["reads.fastq", "counts.tsv"]);
    expect(pre(card)).toBeUndefined();
  });

  it("says why there is no content, and retries a read that failed", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    await openRow(card, 0);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview(null, { error: "No text preview: Galaxy previews text datatypes only" })) });
    expect(card.root.text).toContain("No text preview: Galaxy previews text datatypes only");
    await card.click("Back");
    await openRow(card, 0);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview("")) });
    expect(card.root.text).toContain("The dataset is empty.");
    await card.click("Back");
    await openRow(card, 0);
    const failed = card.sent.at(-1)!;
    await card.deliver({ id: failed.id, error: { message: "Galaxy is down" } });
    expect(card.root.text).toContain("Galaxy is down");
    expect(card.root.text).toContain("fastqsanger"); // the detail is kept
    const retrying = card.click("Retry");
    expect(card.sent.at(-1)!.params).toEqual(failed.params);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview("ACGT")) });
    await retrying;
    expect(pre(card)!.text).toBe("ACGT");
  });

  it("reads nothing for a dataset that is not ok, or where the host relays no calls", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1" }, { history_id: "h1", contents: [{ ...contents[0], state: "running" }] }, null);
    const before = card.sent.length;
    await openRow(card, 0);
    expect(card.sent).toHaveLength(before);
    expect(card.root.text).toContain("running");

    const quiet = runCard(cardPage(historyCard));
    await quiet.deliver({ id: quiet.sent[0]!.id, result: { hostCapabilities: {} } });
    await quiet.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    const sent = quiet.sent.length;
    await openRow(quiet, 0);
    expect(quiet.sent).toHaveLength(sent);
    expect(quiet.root.text).toContain("fastqsanger");
  });

  it("reads from the Galaxy the card's result came from", async () => {
    const card = runCard(cardPage(historyCard, { us: "usegalaxy.org", eu: "usegalaxy.eu" }));
    await card.initialize();
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1" } } });
    const answer = { success: true, data: { history_id: "h1", contents }, pagination: null, server: "eu" };
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
    await openRow(card, 0);
    expect(card.sent.at(-1)!.params.arguments).toEqual({ dataset_id: "d1", include_preview: true, preview_lines: 20, server: "eu" });
  });
});
