import { describe, expect, it, vi } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage, galaxyLabel } from "../src/apps/card-page";
import { DATASETS_CARD_URI, HISTORIES_CARD_URI, HISTORY_CARD_URI, datasetsCard, historiesCard, historyCard } from "../src/apps/cards";
import { buildServer, toolNames } from "../src/server";
import type { ToolFilter } from "../src/visibility";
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
// A Galaxy that only knows its history list and one history's contents.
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
    if (url.pathname === "/api/histories/h1") return Response.json({ id: "h1", name: "RNA-seq run", user_id: "u1" });
    if (url.pathname === "/api/users/current") return Response.json({ id: "u1" });
    return new Response("not found", { status: 404 });
  },
});

async function connect(apps: boolean, filter: ToolFilter = {}): Promise<Client> {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(ctx, { apps, ...filter }).connect(serverSide);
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
    for (const [show, read, uri, visibility] of [
      ["show_histories", "get_histories", HISTORIES_CARD_URI, { visibility: ["model"] }],
      // The history card calls it again to reopen.
      ["show_history", "get_history_contents", HISTORY_CARD_URI, {}],
    ] as const) {
      const shown = tools.find((t) => t.name === show)!;
      const plain = tools.find((t) => t.name === read)!;
      expect(shown._meta).toEqual({ ui: { resourceUri: uri, ...visibility } });
      expect(shown.inputSchema).toEqual(plain.inputSchema);
      expect(shown.annotations).toEqual(plain.annotations);
      expect(shown.description).toContain(`use ${read}, which shows nothing`);
      expect(shown.description).toContain(plain.description!);
    }
  });

  it("let a card's frame call only its reads and the upload, keeping every other tool to the model", async () => {
    const { tools } = await (await connect(true)).listTools();
    const visibility = (name: string) => (tools.find((t) => t.name === name)!._meta?.ui as { visibility?: string[] } | undefined)?.visibility;
    const callable = ["get_histories", "get_history_contents", "show_history", "show_datasets", "start_file_upload", "finish_file_upload"];
    for (const name of callable) expect(visibility(name), name).toBeUndefined();
    for (const tool of tools.filter((t) => !callable.includes(t.name))) {
      expect(visibility(tool.name), tool.name).toEqual(["model"]);
    }
    expect(visibility("run_tool")).toEqual(["model"]);
    // With the cards off nothing is advertised differently.
    expect((await (await connect(false)).listTools()).tools.some((t) => t._meta)).toBe(false);
  });

  it("serve each card as an MCP App", async () => {
    const client = await connect(true);
    for (const card of [historiesCard, historyCard, datasetsCard]) {
      const { contents: served } = await client.readResource({ uri: card.uri });
      // Each page names the Galaxy this server is over, and only the history card may reach it.
      const text = cardPage(card, "galaxy.invalid", card === historyCard ? { "": "http://galaxy.invalid/api/upload/resumable_upload/" } : {});
      const ui = { prefersBorder: false, ...(card === historyCard && { csp: { connectDomains: ["http://galaxy.invalid"] } }) };
      expect(served).toEqual([{ uri: card.uri, mimeType: "text/html;profile=mcp-app", text, _meta: { ui } }]);
    }
  });

  it("leave out the upload where the server hides its tools", async () => {
    const client = await connect(true, { excludeTools: ["finish_file_upload"] });
    const { contents: served } = await client.readResource({ uri: historyCard.uri });
    expect(served[0]).toMatchObject({ text: cardPage(historyCard, "galaxy.invalid"), _meta: { ui: { prefersBorder: false } } });
  });

  it.each(["usegalaxy.org", "localhost:8080"])("are served without the upload for %s, which is not a web address", async (baseUrl) => {
    const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
    await buildServer(createGalaxyContext({ baseUrl, apiKey: "k" }), { apps: true }).connect(serverSide);
    const client = new Client({ name: "apps-test", version: "0" });
    await client.connect(clientSide);
    const { contents: served } = await client.readResource({ uri: historyCard.uri });
    expect(served[0]!._meta).toEqual({ ui: { prefersBorder: false } });
    expect(served[0]).toMatchObject({ text: cardPage(historyCard, galaxyLabel(baseUrl)) });
  });

  it("name a Galaxy by its host and the path it is served under", () => {
    expect(galaxyLabel("https://usegalaxy.org/")).toBe("usegalaxy.org");
    expect(galaxyLabel("https://example.org:8443/galaxy/")).toBe("example.org:8443/galaxy");
    expect(galaxyLabel("not a url")).toBeUndefined();
    expect(galaxyLabel(undefined)).toBeUndefined();
  });

  it("answer each show_* call as its read, show_history with the history's name and whether it takes uploads", async () => {
    const client = await connect(true);
    const envelope = async (name: string, args: Record<string, unknown>) => {
      const result = await client.callTool({ name, arguments: args });
      expect(result.isError).toBeFalsy();
      return JSON.parse((result.content as { text: string }[])[0]!.text);
    };
    expect(await envelope("show_histories", { limit: 1, offset: 0 })).toEqual(await envelope("get_histories", { limit: 1, offset: 0 }));
    const read = await envelope("get_history_contents", { history_id: "h1", limit: 5 });
    expect(await envelope("show_history", { history_id: "h1", limit: 5 })).toEqual({ ...read, data: { ...read.data, history_name: "RNA-seq run", history_uploadable: true } });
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

describe("the history card's Upload file button", () => {
  const ROUTE = "https://usegalaxy.eu/api/upload/resumable_upload/";
  const shown = { history_id: "h1", history_name: "RNA-seq run", history_uploadable: true, contents };
  const file = new File(["0123456789"], "counts.tsv");
  const reply = (status: number, headers: Record<string, string> = { "Tus-Resumable": "1.0.0" }) => new Response(null, { status, headers });

  const lost = new TypeError("Failed to fetch");
  /** Galaxy's answer when asked how much of the upload it has. */
  const at = (offset: number) => reply(200, { "Tus-Resumable": "1.0.0", "Upload-Offset": String(offset) });

  /** The card on a history of usegalaxy.eu, which answers the card's requests in turn. */
  async function open(data: object, ...replies: (Response | Error | Promise<Response>)[]) {
    const seen: { method: string; url: string; offset: string | undefined; body: unknown }[] = [];
    const card = runCard(cardPage(historyCard, { eu: "usegalaxy.eu" }, { eu: ROUTE }), async (url, init) => {
      const offset = (init.headers as Record<string, string>)["Upload-Offset"];
      seen.push({ method: init.method!, url, offset, body: init.body && (await (init.body as Blob).text()) });
      const next = replies[seen.length - 1]!;
      if (next instanceof Error) throw next;
      return next;
    });
    await card.initialize();
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: { history_id: "h1", limit: 5 } } });
    const text = JSON.stringify({ success: true, data, server: "eu" });
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text }] } });
    return { card, seen, call: () => card.sent.at(-1)!.params };
  }

  it("sends the file to Galaxy in chunks, adds it to the history and reopens the card", async () => {
    const { card, seen, call } = await open(shown, reply(404), reply(204), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    expect(call()).toEqual({ name: "start_file_upload", arguments: { server: "eu", file_name: "counts.tsv", size: 10 } });
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    expect(seen).toEqual([
      { method: "HEAD", url: `${ROUTE}none`, offset: undefined, body: undefined },
      { method: "PATCH", url: `${ROUTE}u1`, offset: "0", body: "012345" },
      { method: "PATCH", url: `${ROUTE}u1`, offset: "6", body: "6789" },
    ]);
    expect(call()).toEqual({ name: "finish_file_upload", arguments: { server: "eu", history_id: "h1", session_id: "u1", file_name: "counts.tsv" } });
    await card.answer(toolResult({ outputs: [{ id: "d9", hid: 3 }] }));
    expect(card.root.text).toContain("Added 3: counts.tsv to RNA-seq run.");
    expect(call()).toEqual({ name: "show_history", arguments: { history_id: "h1", limit: 5, server: "eu" } });
  });

  it.each([
    ["a lost connection", lost],
    ["a 5xx", reply(502)],
    ["an offset Galaxy is not at", reply(409)],
  ])("goes on from the bytes Galaxy has after %s", async (_, failed) => {
    const { card, seen, call } = await open(shown, reply(404), reply(204), failed, at(8), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    await vi.waitFor(() => expect(call().name).toBe("finish_file_upload"));
    expect(seen.slice(2)).toEqual([
      { method: "PATCH", url: `${ROUTE}u1`, offset: "6", body: "6789" },
      { method: "HEAD", url: `${ROUTE}u1`, offset: undefined, body: undefined },
      { method: "PATCH", url: `${ROUTE}u1`, offset: "8", body: "89" },
    ]);
  });

  // An upload service can keep a part and still answer with an error, as Galaxy's own does when it
  // refuses what follows the last one.
  it("adds a file whose last part Galaxy stored but answered 403", async () => {
    const { card, seen, call } = await open(shown, reply(404), reply(204), reply(403), at(10));
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    await vi.waitFor(() => expect(call().name).toBe("finish_file_upload"));
    expect(seen.map((request) => request.method)).toEqual(["HEAD", "PATCH", "PATCH", "HEAD"]);
  });

  it("keeps on through any number of lost connections while more of the file arrives", async () => {
    const { card, call } = await open(shown, reply(404), ...[1, 2, 3, 4, 5, 6, 7, 8].flatMap((offset) => [lost, at(offset)]), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    await vi.waitFor(() => expect(call().name).toBe("finish_file_upload"));
  });

  it("stops an upload the user cancels, and offers no cancel once Galaxy has the file", async () => {
    const { card, seen, call } = await open(shown, reply(404), reply(204), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    // Even before the host answers, as while it asks the user.
    await card.click("Cancel upload");
    expect(card.root.text).toContain("counts.tsv was not uploaded. Cancelled.");
    expect(card.button("Upload file")!.disabled).toBe(false);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    expect(seen).toHaveLength(1);
    expect(card.button("Cancel upload")).toBeUndefined();
    expect(call().name).toBe("start_file_upload");

    const whole = await open(shown, reply(404), reply(204));
    await whole.card.click("Upload file");
    await whole.card.pick(file);
    await whole.card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    expect(whole.call().name).toBe("finish_file_upload");
    expect(whole.card.button("Cancel upload")).toBeUndefined();
    expect(whole.card.root.text).toContain("Adding counts.tsv to RNA-seq run\u2026");
  });

  it("ends the request on its way when the user cancels", async () => {
    let signal: AbortSignal | undefined;
    const card = runCard(cardPage(historyCard, { eu: "usegalaxy.eu" }, { eu: ROUTE }), (url, init) => {
      if (url.endsWith("none")) return Promise.resolve(reply(404));
      signal = init.signal!;
      return new Promise((_, reject) => signal!.addEventListener("abort", () => reject(signal!.reason)));
    });
    await card.initialize();
    const text = JSON.stringify({ success: true, data: shown, server: "eu" });
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text }] } });
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    expect(signal!.aborted).toBe(false);
    await card.click("Cancel upload");
    expect(card.root.text).toContain("counts.tsv was not uploaded. Cancelled.");
  });

  it.each([
    ["an answer", [reply(204, { "Tus-Resumable": "1.0.0", "Upload-Offset": "12" })]],
    ["asking", [lost, at(16)]],
  ])("does not add a file %s shows was stored twice in part", async (_, replies) => {
    const { card, call } = await open(shown, reply(404), ...replies);
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    await vi.waitFor(() => expect(card.root.text).toContain("counts.tsv was not uploaded. Galaxy stored a part of the file twice."));
    expect(call().name).toBe("start_file_upload");
  });

  it("changes only the note's text as the file goes, and leaves the rest of the card in place", async () => {
    let next!: (answer: Response) => void;
    const { card } = await open(shown, reply(404), reply(204), new Promise<Response>((resolve) => (next = resolve)));
    await card.click("Upload file");
    await card.pick(file);
    const [note] = card.root.all((n) => n.attributes["aria-live"] === "polite");
    const cancel = card.button("Cancel upload");
    expect(note!.text).toBe("Uploading counts.tsv\u2026");
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 6 }));
    expect(note!.text).toBe("Uploading counts.tsv: 60%");
    expect(card.button("Cancel upload")).toBe(cancel);
    next(reply(204));
  });

  it("sends the file to the history it was picked for, though the card has moved on", async () => {
    const { card, call } = await open(shown, reply(404), reply(204));
    await card.click("Upload file");
    await card.open({ history_id: "h2" }, { history_id: "h2", contents: [] }, null);
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    expect(call().arguments).toMatchObject({ server: "eu", history_id: "h1" });
  });

  it.each([
    ["Galaxy refused the file (HTTP 413).", ["PATCH", "HEAD"], [reply(413), at(0)]],
    ["Galaxy refused the file (HTTP 404).", ["PATCH", "HEAD"], [lost, reply(404)]],
    ["Galaxy refused the file (HTTP 503).", ["PATCH", ...Array(5).fill("HEAD")], [lost, lost, lost, lost, lost, reply(503)]],
    ["Galaxy did not say how much of the file it has.", ["PATCH", "HEAD"], [lost, reply(200, { "Tus-Resumable": "1.0.0" })]],
    ["The connection to Galaxy was lost.", [...Array(5).fill(["PATCH", "HEAD"]).flat(), "PATCH"], [...Array(5).fill([lost, at(0)]).flat(), lost]],
  ])("says when the file did not arrive: %s", async (said, methods, replies) => {
    const { card, call, seen } = await open(shown, reply(404), ...replies);
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await vi.waitFor(() => expect(card.root.text).toContain(`counts.tsv was not uploaded. ${said}`));
    expect(seen.slice(1).map((request) => request.method)).toEqual(methods);
    expect(call().name).toBe("start_file_upload");
    expect(card.button("Upload file")!.disabled).toBe(false);
  });

  it("says to look in the history first when only adding the file failed", async () => {
    const { card } = await open(shown, reply(404), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await card.answer({ isError: true, content: [{ type: "text", text: "Timed out." }] });
    expect(card.root.text).toContain("Galaxy may still add counts.tsv. Look in the history before you upload it again. Timed out.");
  });

  it("shows the error and Retry when the reopen after an upload fails with a dataset open", async () => {
    const { card } = await open(shown, reply(404), reply(204));
    await card.root.all((n) => n.tag === "button" && n.className === "row")[0]!.listeners.click!();
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await card.answer(toolResult({ outputs: [{ id: "d9", hid: 3 }] }));
    await card.deliver({ id: card.sent.at(-1)!.id, error: { code: -32001, message: "Request timed out" } });
    expect(card.root.text).toContain("Request timed out");
    expect(card.button("Retry")).toBeDefined();
  });

  it("drops a page that arrives after an upload reopened the history", async () => {
    const { card } = await open(shown, reply(404), reply(204));
    const paged = { success: true, data: shown, pagination: { total_items: 9, has_next: true, next_offset: 2 }, server: "eu" };
    await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(paged) }] } });
    void card.click("Show more");
    const pageRequest = card.sent.at(-1)!.id;
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await card.answer(toolResult({ outputs: [{ id: "d9", hid: 3 }] }));
    const added = { id: "d9", hid: 3, name: "counts.tsv", history_content_type: "dataset", extension: "tabular", state: "queued" };
    await card.answer(toolResult({ ...shown, contents: [...contents, added] }));
    const stale = { id: "d7", hid: 7, name: "stale.txt", history_content_type: "dataset" };
    await card.deliver({ id: pageRequest, result: toolResult({ history_id: "h1", contents: [stale] }) });
    expect(card.rows()).toEqual(["reads.fastq", "samples", "counts.tsv"]);
  });

  it("shows more rows while a file is on its way", async () => {
    const rows = Array.from({ length: 8 }, (_, i) => ({ id: `d${i}`, hid: i, name: `file ${i}`, history_content_type: "dataset" }));
    const { card } = await open({ ...shown, contents: rows }, reply(404));
    await card.click("Upload file");
    await card.pick(file);
    expect(card.button("Upload file")!.disabled).toBe(true);
    expect(card.button("Show more")!.disabled).toBe(false);
    await card.click("Show more");
    expect(card.rows()).toHaveLength(8);
  });

  it.each([
    ["answer", { result: toolResult(shown) }],
    ["failure", { error: { code: -32001, message: "Request timed out" } }],
  ])("keeps a newer result when the %s of a reopen after an upload comes late", async (_, late) => {
    const { card, call } = await open(shown, reply(404), reply(204));
    await card.click("Upload file");
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await card.answer(toolResult({ outputs: [{ id: "d9", hid: 3 }] }));
    const reopen = card.sent.at(-1)!;
    expect(reopen.params.name).toBe("show_history");
    const other = { history_id: "h2", contents: [{ id: "d5", hid: 1, name: "peaks.bed", history_content_type: "dataset" }] };
    await card.open({ history_id: "h2" }, other, { total_items: 9, has_next: true, next_offset: 1 });
    void card.click("Show more");
    expect(call().arguments).toMatchObject({ history_id: "h2", offset: 1 });
    await card.deliver({ id: reopen.id, ...late });
    expect(card.rows()).toEqual(["peaks.bed"]);
    // The page asked for since is still on its way.
    expect(card.button("Loading\u2026")!.disabled).toBe(true);
  });

  it("shows the reopen after an upload, not an earlier Retry that answers first", async () => {
    const { card } = await open(shown, reply(404), reply(204));
    await card.click("Upload file");
    await card.deliver({ method: "ui/notifications/tool-result", params: { isError: true, content: [{ type: "text", text: "Timed out." }] } });
    void card.click("Retry");
    const retry = card.sent.at(-1)!.id;
    await card.pick(file);
    await card.answer(toolResult({ upload_url: `${ROUTE}u1`, session_id: "u1", chunk_bytes: 100 }));
    await card.answer(toolResult({ outputs: [{ id: "d9", hid: 3 }] }));
    const reopen = card.sent.at(-1)!.id;
    await card.deliver({ id: retry, result: toolResult(shown) });
    const added = { id: "d9", hid: 3, name: "counts.tsv", history_content_type: "dataset" };
    await card.deliver({ id: reopen, result: toolResult({ ...shown, contents: [...contents, added] }) });
    expect(card.rows()).toEqual(["reads.fastq", "samples", "counts.tsv"]);
  });

  it("can page a new result that arrives while a page of the old one is on its way", async () => {
    const { card } = await open(shown, reply(404));
    const paged = { success: true, data: shown, pagination: { total_items: 9, has_next: true, next_offset: 2 }, server: "eu" };
    const deliver = () => card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(paged) }] } });
    await deliver();
    void card.click("Show more");
    await deliver();
    expect(card.button("Show more")!.disabled).toBe(false);
  });

  it("is there only for a history that takes uploads, on a Galaxy this frame can reach", async () => {
    expect((await open(shown, reply(404))).card.button("Upload file")).toBeDefined();
    expect((await open({ ...shown, history_uploadable: false })).card.button("Upload file")).toBeUndefined();
    expect((await open(shown, reply(404, {}))).card.button("Upload file")).toBeUndefined();
    expect((await open(shown, new TypeError("Failed to fetch"))).card.button("Upload file")).toBeUndefined();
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
