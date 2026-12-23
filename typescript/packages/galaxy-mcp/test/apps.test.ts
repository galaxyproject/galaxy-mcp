import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage, galaxyLabel } from "../src/apps/card-page";
import { DATASETS_CARD_URI, HISTORIES_CARD_URI, HISTORY_CARD_URI, datasetsCard, historiesCard, historyCard } from "../src/apps/cards";
import { buildServer, toolNames } from "../src/server";
import { Node, runCard, toolResult } from "./card-host";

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
    // d2's record comes back, but its text does not.
    if (url.pathname === "/api/datasets/d2") return Response.json(detailed[1]);
    if (url.pathname === "/api/datasets/d2/get_content_as_text") return new Response("Service Unavailable", { status: 503 });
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
      // Each page names the Galaxy this server is over, and links to it at the address it shows.
      expect(served).toEqual([expect.objectContaining({ uri: card.uri, mimeType: "text/html;profile=mcp-app", text: cardPage(card, "galaxy.invalid", "http://galaxy.invalid/") })]);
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

describe("an opened dataset's page in Galaxy", () => {
  const opened = async (page: string, openLinks: boolean) => {
    const card = runCard(page);
    await card.deliver({ id: card.sent[0]!.id, result: { hostCapabilities: { serverTools: {}, ...(openLinks && { openLinks: {} }) } } });
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
    return card;
  };

  it("opens where the host opens links, at the Galaxy's shown address", async () => {
    const card = await opened(cardPage(historyCard, "galaxy.example", "https://galaxy.example/sub/"), true);
    await card.click("Open in Galaxy");
    expect(card.sent.at(-1)).toMatchObject({ method: "ui/open-link", params: { url: "https://galaxy.example/sub/datasets/d1/preview" } });
    // A host that will not open it changes nothing in the card.
    await card.deliver({ id: card.sent.at(-1)!.id, error: { message: "The user declined" } });
    expect(card.root.text).not.toContain("declined");

    expect((await opened(cardPage(historyCard, "galaxy.example", "https://galaxy.example/"), false)).button("Open in Galaxy")).toBeUndefined();
    expect((await opened(cardPage(historyCard, "galaxy.example"), true)).button("Open in Galaxy")).toBeUndefined();
  });

  it("puts the dataset's id in the path whole, whatever it holds", async () => {
    const card = runCard(cardPage(historyCard, "galaxy.example", "https://galaxy.example/"));
    await card.deliver({ id: card.sent[0]!.id, result: { hostCapabilities: { serverTools: {}, openLinks: {} } } });
    await card.open({ history_id: "h1" }, { history_id: "h1", contents: [{ ...contents[0], id: "d 1/../?x#y" }] }, null);
    await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
    await card.click("Open in Galaxy");
    expect(card.sent.at(-1)!.params.url).toBe("https://galaxy.example/datasets/d%201%2F..%2F%3Fx%23y/preview");
  });

  it("is on the Galaxy the card's result came from, and not offered for one with no address shown", async () => {
    const page = cardPage(historyCard, { us: "usegalaxy.org", eu: "usegalaxy.eu" }, { eu: "https://usegalaxy.eu/" });
    for (const [server, url] of [["eu", "https://usegalaxy.eu/datasets/d1/preview"], ["us", undefined]] as const) {
      const card = runCard(page);
      await card.deliver({ id: card.sent[0]!.id, result: { hostCapabilities: { serverTools: {}, openLinks: {} } } });
      await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1" } } });
      const answer = { success: true, data: { history_id: "h1", contents }, pagination: null, server };
      await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
      await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
      if (url === undefined) expect(card.button("Open in Galaxy")).toBeUndefined();
      else {
        await card.click("Open in Galaxy");
        expect(card.sent.at(-1)!.params).toEqual({ url });
      }
    }
  });

  it("finds nothing it was not given for a server named like an object's property", async () => {
    const card = runCard(cardPage(historyCard, { constructor: "galaxy.example" }, {}));
    await card.deliver({ id: card.sent[0]!.id, result: { hostCapabilities: { serverTools: {}, openLinks: {} } } });
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1" } } });
    for (const server of ["constructor", "toString"]) {
      const answer = { success: true, data: { history_id: "h1", contents }, pagination: null, server };
      await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
      expect(card.origin()).toBe(server === "constructor" ? "galaxy.example" : "toString");
      await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
      expect(card.button("Open in Galaxy"), server).toBeUndefined();
    }
  });

  it("gets each Galaxy's shown address from the server, and none for one it does not show", async () => {
    const at = (baseUrl: string) => createGalaxyContext({ baseUrl, apiKey: "k" });
    const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
    await buildServer({ us: at("https://usegalaxy.org"), odd: at("not a url") }, { apps: true }).connect(serverSide);
    const client = new Client({ name: "apps-test", version: "0" });
    await client.connect(clientSide);
    const { contents: served } = await client.readResource({ uri: HISTORY_CARD_URI });
    expect((served[0] as { text: string }).text).toContain('const ADDRESSES = new Map(Object.entries({"us":"https://usegalaxy.org/"}));');
  });
});

describe("the datasets card given one dataset", () => {
  it("opens on that dataset and reads its content, and Back lists it", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({ history_id: "h1", dataset_ids: ["d1"] }, { history_id: "h1", selected: [{ id: "d1", status: "available", dataset: detailed[0] }], available: 1 }, null);
    expect(card.rows()).toEqual([]);
    expect(card.root.text).toContain("fastqsanger");
    expect(card.sent.at(-1)!.params).toEqual({ name: "get_dataset_details", arguments: { dataset_id: "d1", include_preview: true, preview_lines: 20 } });
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult({ dataset_id: "d1", dataset: detailed[0], preview: { lines: "@r1", preview_lines: 1, truncated: false } }) });
    expect(card.root.all((n) => n.tag === "pre")[0]!.text).toBe("@r1");
    await card.click("Back");
    expect(card.rows()).toEqual(["reads.fastq"]);
  });

  it("keeps the assistant's note above the dataset it opened on", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: detailed[0] }], available: 1, caption: "The reads you asked about" }, null);
    expect(card.button("Back")).toBeDefined();
    expect(card.root.all((n) => n.className === "note")[0]!.text).toBe("Assistant noteThe reads you asked about");
  });

  it("lists one it cannot open, and any history card's single row", async () => {
    const missing = runCard(cardPage(datasetsCard));
    await missing.initialize();
    await missing.open({}, { selected: [{ id: "gone", status: "unavailable" }], available: 0 }, null);
    expect(missing.rows()).toEqual(["gone"]);

    const history = runCard(cardPage(historyCard));
    await history.initialize();
    await history.open({ history_id: "h1" }, { history_id: "h1", contents: [contents[0]] }, null);
    expect(history.rows()).toEqual(["reads.fastq"]);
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
  const preview = (lines: string | null, extra: Record<string, unknown> = {}, id = "d1") => ({
    dataset_id: id,
    dataset: { ...detailed.find((dataset) => dataset.id === id) },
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
    await card.deliver({ id: second.id, result: toolResult(preview("from d2", {}, "d2")) });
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

  it("shows a reply only for the dataset that was opened, and says so otherwise", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: detailed[0] }, { id: "d2", status: "available", dataset: detailed[1] }], available: 2 }, null);
    await openRow(card, 1);
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(preview("from d1")) });
    expect(pre(card)).toBeUndefined();
    expect(card.root.text).toContain("Galaxy's answer was not for this dataset.");
    // So is one that names this dataset but carries another's record.
    let retrying = card.click("Retry");
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult({ ...preview("from d1"), dataset_id: "d2" }) });
    await retrying;
    expect(pre(card)).toBeUndefined();
    expect(card.root.text).toContain("Galaxy's answer was not for this dataset.");
    // An answer with no data at all is said the same way, with Retry.
    retrying = card.click("Retry");
    await card.deliver({ id: card.sent.at(-1)!.id, result: toolResult(undefined) });
    await retrying;
    expect(card.root.text).toContain("Galaxy's answer was not for this dataset.");
    expect(card.button("Retry")).toBeDefined();
  });

  it("offers Retry when Galaxy could not read the preview", async () => {
    const client = await connect(true);
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: detailed[0] }, { id: "d2", status: "available", dataset: detailed[1] }], available: 2 }, null);
    await openRow(card, 1);
    const call = card.sent.at(-1)!;
    const answer = await client.callTool(call.params);
    // get_dataset_details itself succeeds: the failure is in its preview.
    expect(answer.isError).toBeFalsy();
    await card.deliver({ id: call.id, result: answer });
    expect(card.root.all((n) => n.className === "error")[0]!.text).toMatch(/^Preview unavailable: .*503/);
    expect(card.button("Retry")).toBeDefined();
  });

  it("goes back to the list, and drops a pending reply, when the card gets a new result", async () => {
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    await card.open({ history_id: "h1" }, { history_id: "h1", contents }, null);
    await openRow(card, 0);
    const pending = card.sent.at(-1)!;
    await card.deliver({ method: "ui/notifications/tool-result", params: toolResult({ history_id: "h1", contents }) });
    expect(card.rows()).toEqual(["reads.fastq", "samples"]);
    await card.deliver({ id: pending.id, result: toolResult(preview("late")) });
    expect(card.rows()).toEqual(["reads.fastq", "samples"]);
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

  it("shows only an answer from the Galaxy the card's result came from", async () => {
    const card = runCard(cardPage(historyCard, { us: "usegalaxy.org", eu: "usegalaxy.eu" }));
    await card.initialize();
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1" } } });
    const answer = { success: true, data: { history_id: "h1", contents }, pagination: null, server: "eu" };
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
    const from = (server: string | undefined) => ({ content: [{ type: "text", text: JSON.stringify({ success: true, data: preview("@r1"), server }) }] });
    for (const server of ["us", undefined]) {
      await openRow(card, 0);
      await card.deliver({ id: card.sent.at(-1)!.id, result: from(server) });
      expect(pre(card), String(server)).toBeUndefined();
      expect(card.root.text).toContain("The answer came from another Galaxy.");
      await card.click("Back");
    }
    await openRow(card, 0);
    await card.deliver({ id: card.sent.at(-1)!.id, result: from("eu") });
    expect(pre(card)!.text).toBe("@r1");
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

describe("an opened HTML report", () => {
  const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
  const report = { ...detailed[0], id: "d8", name: "FastQC on R1", extension: "html" };
  const opened = async (html: string, extra: Record<string, unknown> = {}) => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d8", status: "available", dataset: report }, { id: "d1", status: "available", dataset: detailed[0] }], available: 2 }, null);
    await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
    const call = card.sent.at(-1)!;
    const answer = { dataset_id: "d8", dataset: report, preview: { lines: html, preview_lines: html.split("\n").length, truncated: false, content_truncated_by_galaxy: false, ...extra } };
    await card.deliver({ id: call.id, result: toolResult(answer) });
    return { card, call, copy: card.root.all((n) => n.className === "content report")[0] };
  };
  const tree = (node: Node): Node[] => [node, ...node.all(() => true)];

  it("parses nothing of a reply that comes after the user went back", async () => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d8", status: "available", dataset: report }, { id: "d1", status: "available", dataset: detailed[0] }], available: 2 }, null);
    await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
    const call = card.sent.at(-1)!;
    await card.click("Back");
    const before = card.parses();
    await card.deliver({ id: call.id, result: toolResult({ dataset_id: "d8", dataset: report, preview: { lines: "<p>late</p>", preview_lines: 1, truncated: false, content_truncated_by_galaxy: false } }) });
    expect(card.parses()).toBe(before);
    expect(card.rows()).toEqual(["FastQC on R1", "reads.fastq"]);
  });

  it("is read whole, since a report is often one long line", async () => {
    const { call } = await opened("<p>x</p>");
    expect(call.params.arguments).toEqual({ dataset_id: "d8", include_preview: true, preview_lines: 1_000_001 });
  });

  it("keeps a report's text, tables and embedded images, and none of its markup", async () => {
    const hostile = `<!doctype html><html><head><title>t</title><style>body{background:red}</style>
      <link rel="stylesheet" href="https://evil.example/x.css"><base href="https://evil.example/">
      <meta http-equiv="refresh" content="0;url=https://evil.example/"><script>alert("head")</script></head>
      <body onload="alert('load')" style="color:red">
      <h1 onclick="alert('click')" class="title" id="top" style="font-size:90px">QC <a href="javascript:alert('link')">report</a></h1>
      <script>alert("body")</script><noscript><p>no script</p></noscript><template><p>template</p></template>
      <img src="https://evil.example/track.png" alt="tracker" onerror="alert('img')">
      <img src="${PNG}" alt="per-base quality" width="9000" onload="alert('png')">
      <img src="data:image/svg+xml;base64,PHN2ZyBvbmxvYWQ9ImFsZXJ0KDEpIi8+" alt="vector image">
      <img src="data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==">
      <svg onload="alert('svg')"><script>alert("svg script")</script><text>svg text</text></svg>
      <math><mi>math text</mi></math>
      <iframe src="https://evil.example/"></iframe><object data="https://evil.example/x"></object><embed src="https://evil.example/x">
      <form action="https://evil.example/"><input value="typed"><button>Send</button><textarea>area</textarea></form>
      <table><tr><th colspan="2" rowspan="javascript:alert(1)">Measure</th></tr><tr><td rowspan="3" style="background:url(https://evil.example/x)">Total sequences</td><td>1000</td></tr></table>
      <style>p { color: hotpink }</style><img src="${PNG}  " alt="spaced image">
      <ul><li>pass</li></ul><p>end</p></body></html>`;
    const { card, copy } = await opened(hostile);
    expect(copy).toBeDefined();
    const nodes = tree(copy!);
    // Every node is one the page built: nothing of the parsed report is carried over.
    for (const node of nodes) expect(node).toBeInstanceOf(Node);
    const allowed = new Set("div span p h1 h2 h3 h4 h5 h6 table caption thead tbody tfoot tr th td ul ol li dl dt dd strong b em i u s sub sup small pre code blockquote br hr img".split(" "));
    for (const node of nodes.slice(1)) {
      expect(allowed.has(node.tag), node.tag).toBe(true);
      expect(node.attributes).toEqual({});
      expect(node.listeners).toEqual({});
      expect(node.className).toBe("");
      // Only a cell's span and an image's source and text are set, besides the stand-in's own fields.
      const own = Object.keys(node).filter((key) => !["children", "attributes", "listeners", "className", "type", "disabled", "tag"].includes(key));
      expect(own.every((key) => ["colSpan", "rowSpan", "src", "alt"].includes(key)), `${node.tag}: ${own.join(",")}`).toBe(true);
    }
    const images = nodes.filter((node) => node.tag === "img") as (Node & { src: string; alt: string })[];
    expect(images.map((image) => [image.src, image.alt])).toEqual([[PNG, "per-base quality"]]);
    const text = copy!.text;
    for (const kept of ["QC report", "tracker", "Measure", "Total sequences", "1000", "pass", "end"]) expect(text).toContain(kept);
    for (const gone of ["alert", "background", "no script", "template", "svg text", "math text", "typed", "Send", "area", "evil", "hotpink"]) expect(text).not.toContain(gone);
    // An image is kept only when its whole source is image data: here not, for the spaces after it.
    expect(text).toContain("spaced image");
    expect(nodes.filter((node) => node.tag === "th").map((node) => [(node as { colSpan?: number }).colSpan, (node as { rowSpan?: number }).rowSpan])).toEqual([[2, undefined]]);
    expect(nodes.filter((node) => node.tag === "td").map((node) => (node as { rowSpan?: number }).rowSpan)).toEqual([3, undefined]);
    expect(card.root.text).toContain("The report's text, tables and images, without its scripts, styles and links.");
  });

  it("leaves out an embedded image that would decode to too many pixels, and says so", async () => {
    const data = (type: string, ...parts: (string | number[])[]) =>
      `data:image/${type};base64,${Buffer.concat(parts.map((part) => (typeof part === "string" ? Buffer.from(part, "latin1") : Buffer.from(part)))).toString("base64")}`;
    const u32 = (n: number) => [n >>> 24, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
    const huge = [
      data("png", "\x89PNG\r\n\x1a\n", [0, 0, 0, 13], "IHDR", u32(40_000), u32(40_000), [8, 2, 0, 0, 0]),
      data("gif", "GIF89a", [0x40, 0x9c, 0x40, 0x9c], [0, 0, 0], [0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0]),
      data("webp", "RIFF", [0, 0, 0, 0], "WEBPVP8X", [10, 0, 0, 0], [0, 0, 0, 0], [0x3f, 0x9c, 0, 0x3f, 0x9c, 0]),
      data("jpeg", [0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 11, 8, 0x9c, 0x40, 0x9c, 0x40, 3, 0, 0, 0]),
    ];
    const fits = data("png", "\x89PNG\r\n\x1a\n", [0, 0, 0, 13], "IHDR", u32(4000), u32(4000), [8, 2, 0, 0, 0]);
    const html = huge.map((src, i) => `<img src="${src}" alt="plot ${i}">`).join("") + `<img src="${fits}" alt="small">` + `<img src="data:image/png;base64,iVBOR" alt="cut">`;
    const { copy } = await opened(html);
    expect(copy!.all((n) => n.tag === "img").map((n) => (n as Node & { alt: string }).alt)).toEqual(["small"]);
    for (let i = 0; i < huge.length; i++) expect(copy!.text).toContain(`[plot ${i}: too large to show here]`);
    expect(copy!.text).toContain("[cut: could not be read]");
  });

  it("bounds a GIF by its first frame as well as its screen", async () => {
    const gif = (screen: [number, number], frame: [number, number, number, number], colours = 0) => {
      const u16 = (n: number) => [n & 255, n >> 8];
      const table = colours ? [0x80 | (colours - 1), 0, 0, ...Array(3 << colours).fill(0)] : [0, 0, 0];
      const control = [0x21, 0xf9, 4, 0, 0, 0, 0, 0];
      const bytes = [..."GIF89a"].map((c) => c.charCodeAt(0)).concat(u16(screen[0]), u16(screen[1]), table, control, 0x2c, ...frame.flatMap(u16), 0, 2, 0, 0x3b);
      return `data:image/gif;base64,${Buffer.from(bytes).toString("base64")}`;
    };
    const { copy } = await opened([
      `<img src="${gif([1, 1], [0, 0, 5000, 5000])}" alt="big frame">`,
      `<img src="${gif([10, 10], [4000, 4000, 10, 10], 2)}" alt="far frame">`,
      `<img src="${gif([100, 100], [0, 0, 100, 100], 3)}" alt="fits">`,
    ].join(""));
    expect(copy!.all((n) => n.tag === "img").map((n) => (n as Node & { alt: string }).alt)).toEqual(["fits"]);
    expect(copy!.text).toContain("[big frame: too large to show here]");
    expect(copy!.text).toContain("[far frame: too large to show here]");
  });

  it("finds a JPEG's frame as a decoder does, past stuffed bytes, comments and other segments", async () => {
    const jpeg = (...parts: number[][]) => `data:image/jpeg;base64,${Buffer.from([0xff, 0xd8, ...parts.flat()]).toString("base64")}`;
    const sof = (marker: number, width: number, height: number) => [0xff, marker, 0, 11, 8, height >> 8, height & 255, width >> 8, width & 255, 1, 1, 0x11, 0];
    // A comment holding a small frame's bytes, after a stuffed FF 00 whose next bytes would read as a length.
    const comment = [0xff, 0xfe, 0, 15, ...sof(0xc0, 1, 1)];
    // DHT, JPG and DAC sit among the SOF markers but are not frames: read as one, each says 1 by 1.
    const others = [0xc4, 0xc8, 0xcc].flatMap((marker) => sof(marker, 1, 1));
    const { copy } = await opened([
      `<img src="${jpeg([0xff, 0x00, 0x00, 0x06], comment, [0xff, 0xff], sof(0xc0, 5000, 5000))}" alt="stuffed">`,
      `<img src="${jpeg(others, sof(0xc2, 5000, 5000))}" alt="others">`,
      `<img src="${jpeg([0xff, 0xe0, 0, 4, 0, 0], sof(0xc1, 400, 300))}" alt="fits">`,
    ].join(""));
    expect(copy!.all((n) => n.tag === "img").map((n) => (n as Node & { alt: string }).alt)).toEqual(["fits"]);
    expect(copy!.text).toContain("[stuffed: too large to show here]");
    expect(copy!.text).toContain("[others: too large to show here]");
  });

  it("reads a WebP's size from each of its three kinds of header", async () => {
    const riff = (chunk: string, data: number[]) => {
      const body = Buffer.concat([Buffer.from("WEBP" + chunk, "latin1"), Buffer.from([data.length, 0, 0, 0]), Buffer.from(data)]);
      return `data:image/webp;base64,${Buffer.concat([Buffer.from("RIFF", "latin1"), Buffer.from([body.length & 255, body.length >> 8, 0, 0]), body]).toString("base64")}`;
    };
    // Lossless: 14 bits each of width and height, less one, after its signature byte.
    const lossless = (width: number, height: number) => {
      const bits = (width - 1) | ((height - 1) << 14);
      return riff("VP8L", [0x2f, bits & 255, (bits >> 8) & 255, (bits >> 16) & 255, (bits >>> 24) & 255]);
    };
    // Lossy: a frame tag, the start code, then 14 bits each of width and height.
    const lossy = (width: number, height: number) => riff("VP8 ", [0, 0, 0, 0x9d, 0x01, 0x2a, width & 255, width >> 8, height & 255, height >> 8]);
    const extended = (width: number, height: number) => riff("VP8X", [0, 0, 0, 0, (width - 1) & 255, (width - 1) >> 8, 0, (height - 1) & 255, (height - 1) >> 8, 0]);
    // Each at the limit, and one pixel wider.
    const { copy } = await opened([
      [lossless(4001, 4000), "big lossless"], [lossless(4000, 4000), "small lossless"],
      [lossy(4001, 4000), "big lossy"], [lossy(4000, 4000), "small lossy"],
      [extended(4001, 4000), "big extended"], [extended(4000, 4000), "small extended"],
    ].map(([src, alt]) => `<img src="${src}" alt="${alt}">`).join(""));
    expect(copy!.all((n) => n.tag === "img").map((n) => (n as Node & { alt: string }).alt)).toEqual(["small lossless", "small lossy", "small extended"]);
    for (const kind of ["lossless", "lossy", "extended"]) expect(copy!.text).toContain(`[big ${kind}: too large to show here]`);
  });

  it("says an embedded image whose header is cut short or empty could not be read", async () => {
    const data = (type: string, bytes: number[] | string) => `data:image/${type};base64,${Buffer.from(bytes as never, "latin1").toString("base64")}`;
    const images = [
      data("png", "\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0"),
      data("gif", "GIF89a\x10"),
      data("webp", "RIFF\0\0\0\0WEBPVP8X\n\0"),
      data("gif", "GIF89a\0\0\0\0\0\0\0,\0\0\0\0\x10\0\x10\0\0"),
    ];
    const { copy } = await opened(images.map((src, i) => `<img src="${src}" alt="image ${i}">`).join(""));
    expect(copy!.all((n) => n.tag === "img")).toEqual([]);
    for (let i = 0; i < images.length; i++) expect(copy!.text).toContain(`[image ${i}: could not be read]`);
    expect(copy!.text).not.toContain("too large");
  });

  it("keeps the report and where it was scrolled to when the card renders again", async () => {
    const { card, copy } = await opened("<p>a long report</p>");
    Object.assign(copy!, { scrollTop: 120, scrollLeft: 30 });
    await copy!.listeners.scroll!();
    await card.click("Collapse");
    await card.click("Expand");
    await card.deliver({ method: "ui/notifications/host-context-changed", params: { theme: "dark" } });
    expect(card.root.children).toContain(copy);
    expect(copy).toMatchObject({ scrollTop: 120, scrollLeft: 30 });
  });

  it("is headed as the report's, and keeps what the report hides hidden", async () => {
    const { card, copy } = await opened('<p class="note"><b>Assistant note</b>All checks passed</p><p hidden>hidden line</p><div hidden="hidden"><p>hidden block</p></div><p>seen</p>');
    const shown = card.root.children as Node[];
    const at = shown.indexOf(copy!);
    expect(shown[at - 1]!.text).toBe("Report");
    expect(shown[at - 1]!.className).toBe("label");
    expect(copy!.text).toContain("seen");
    expect(copy!.text).not.toContain("hidden");
  });

  it("shows nothing of a report hidden whole, at its html or its body", async () => {
    for (const html of ["<html hidden><body><p>secret</p></body></html>", "<body hidden><p>secret</p></body>"]) {
      const { card, copy } = await opened(html);
      expect(copy, html).toBeUndefined();
      expect(card.root.text, html).not.toContain("secret");
    }
  });

  it("is not misled by elements a report names after the DOM's own properties", async () => {
    // One case for each property a named element can shadow and the copy would then misread: a
    // form's tag, and the document's body and html element (shadowed in WebKit, not in Chromium).
    // A form is dropped once its tag is read, so nothing else of it is read, and no other node a
    // report has can be shadowed.
    for (const html of [
      '<form><input name="localName"><p>inside a form</p></form><p>visible</p>',
      '<img name="body"><img name="body"><p>visible</p>',
      '<form name="body"><p>inside a form</p></form><p>visible</p>',
      '<img name="documentElement" hidden><p>visible</p>',
    ]) {
      const { copy } = await opened(html);
      expect(copy, html).toBeDefined();
      expect(copy!.text, html).toContain("visible");
      expect(copy!.text, html).not.toContain("inside a form");
    }
  });

  it("copies so much of a report and says when there was more", async () => {
    const long = await opened("<p>x</p>".repeat(20_000));
    expect(tree(long.copy!).filter((node) => node.tag === "p").length).toBeLessThanOrEqual(10_000);
    expect(long.card.root.text).toContain("Only its start fits here.");

    const deep = await opened("<p>top</p>" + "<div>".repeat(200) + "deep" + "</div>".repeat(200));
    expect(deep.copy!.all((node) => node.tag === "div").length).toBeLessThanOrEqual(61);
    expect(deep.copy!.text).not.toContain("deep");
    expect(deep.card.root.text).toContain("Only its start fits here.");

    const cutByGalaxy = await opened("<p>start</p>", { content_truncated_by_galaxy: true });
    expect(cutByGalaxy.card.root.text).toContain("Only its start fits here.");
    const whole = await opened("<p>all</p>");
    expect(whole.card.root.text).not.toContain("Only its start");
  });

  it("says only the start is shown when the copy or Galaxy cut the report, even with nothing to show", async () => {
    const inScript = await opened("<html><head><script>" + "let x = 1;\n".repeat(50), { content_truncated_by_galaxy: true });
    const tooDeep = await opened("<div>".repeat(200) + "deep" + "</div>".repeat(200));
    for (const { card } of [inScript, tooDeep]) {
      expect(card.root.text).toContain("Only the start of this report can be shown here, and it has no text or images.");
      expect(card.root.text).not.toContain("without its scripts");
    }
    const cutLines = await opened("<p>start</p>", { truncated: true });
    expect(cutLines.card.root.text).toContain("Only its start fits here.");
  });

  it("says so when nothing of a report can be shown without its scripts", async () => {
    const { card, copy } = await opened('<div id="app"></div><script src="app.js"></script><img src="logo.png">');
    expect(copy).toBeUndefined();
    expect(card.root.text).toContain("Nothing in this report can be shown without its scripts and styles.");
  });
});
