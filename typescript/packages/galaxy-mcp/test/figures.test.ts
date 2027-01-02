import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage } from "../src/apps/card-page";
import { datasetsCard, historyCard } from "../src/apps/cards";
import { buildServer } from "../src/server";
import { runCard } from "./card-host";

const file = Buffer.from(Uint8Array.from({ length: 250_000 }, (_, n) => (n * 7) % 256));
const at = (baseUrl: string) => createGalaxyContext({
  baseUrl,
  apiKey: "k",
  fetchImpl: async (request) => {
    const start = Number(/^bytes=(\d+)-$/.exec((request as Request).headers.get("range")!)![1]);
    if (!(request as Request).url.includes("/api/datasets/d1/")) return Response.json({ err_msg: "Not found" }, { status: 404 });
    return new Response(file.subarray(start), { status: 206, headers: { "content-range": `bytes ${start}-${file.length - 1}/${file.length}` } });
  },
});

async function connect(contexts: Parameters<typeof buildServer>[0]) {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(contexts, { apps: true }).connect(serverSide);
  const client = new Client({ name: "figures-test", version: "0" });
  await client.connect(clientSide);
  return client;
}

/** A file put back together from the pieces a tool answers with. */
async function whole(client: Client, name: string, args: Record<string, unknown>) {
  const parts: Buffer[] = [];
  for (let offset = 0, total = 1; offset < total;) {
    const result = await client.callTool({ name, arguments: { ...args, offset } });
    // Past this Claude may set a result aside rather than hand it to the card.
    expect(JSON.stringify(result).length).toBeLessThan(150_000);
    // What a model would read never holds the bytes.
    expect(JSON.stringify(result.content).length).toBeLessThan(200);
    const answer = result.structuredContent as { bytes: string; total: number; server?: string };
    expect(answer.server).toBe(args.server);
    parts.push(Buffer.from(answer.bytes, "base64"));
    offset += parts.at(-1)!.length;
    total = answer.total;
  }
  return Buffer.concat(parts);
}

describe("the read behind a card's figures", () => {
  it("hands over a dataset's file in pieces, from the Galaxy named", async () => {
    expect((await whole(await connect(at("http://galaxy.invalid")), "read_dataset_bytes", { dataset_id: "d1", extension: "png" })).equals(file)).toBe(true);
    const several = await connect({ us: at("http://us.invalid"), eu: at("http://eu.invalid") });
    expect((await whole(several, "read_dataset_bytes", { dataset_id: "d1", extension: "png", server: "eu" })).equals(file)).toBe(true);
  });

  it("refuses a file whose size Galaxy does not say", async () => {
    const unsized = createGalaxyContext({ baseUrl: "http://galaxy.invalid", apiKey: "k", fetchImpl: async () => new Response("abc", { status: 200 }) });
    const refused = await (await connect(unsized)).callTool({ name: "read_dataset_bytes", arguments: { dataset_id: "d1", extension: "png" } });
    expect(refused.isError).toBe(true);
    expect(JSON.stringify(refused.content)).toContain("did not say how large");
  });

  it("says why a file could not be read", async () => {
    const refused = await (await connect(at("http://galaxy.invalid"))).callTool({ name: "read_dataset_bytes", arguments: { dataset_id: "gone", extension: "png" } });
    expect(refused.isError).toBe(true);
    expect(JSON.stringify(refused.content)).toContain("Not found");
  });
});

describe("a figure in an opened row", () => {
  const open = async (dataset: Record<string, unknown>, server?: string) => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: { id: "d1", hid: 1, name: "plot", state: "ok", file_size: 9, ...dataset } }], available: 1 }, null, server);
    return card;
  };
  const calls = (card: ReturnType<typeof runCard>) => card.sent.filter((m) => m.method === "tools/call");
  const piece = (from: number, to: number) => ({ content: [], structuredContent: { bytes: file.subarray(from, to).toString("base64"), offset: from, total: 9 } });

  it("is read in pieces and shown as an image, above the detail", async () => {
    const card = await open({ extension: "png" });
    expect(calls(card).map((m) => m.params)).toEqual([{ name: "read_dataset_bytes", arguments: { dataset_id: "d1", extension: "png", offset: 0 } }]);
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 4) });
    // The rest at once, and out of order.
    expect(calls(card).slice(1).map((m) => m.params.arguments.offset)).toEqual([4, 8]);
    await card.deliver({ id: calls(card)[2]!.id, result: piece(8, 9) });
    expect(card.root.text).toContain("Loading\u2026 56%");
    await card.deliver({ id: calls(card)[1]!.id, result: piece(4, 8) });
    const image = card.root.all((n) => n.tag === "img")[0] as unknown as { src: string; alt: string };
    expect(image.src).toBe("data:image/png;base64," + file.subarray(0, 9).toString("base64"));
    expect(image.alt).toBe("plot");
    const order = card.root.all((n) => n.tag === "img" || n.tag === "dl").map((n) => n.tag);
    expect(order).toEqual(["img", "dl"]);
  });

  it("is not read when it is too large, empty, not ready, purged, not the user's to see, or of a format browsers do not show", async () => {
    const large = await open({ extension: "png", file_size: 50 * 1024 * 1024 });
    expect(large.root.text).toContain("This file is 50.0 MB, too large to show here.");
    const empty = await open({ extension: "png", file_size: 0 });
    expect(empty.root.text).toContain("The dataset is empty.");
    const others = [{ state: "running" }, { purged: true }, { accessible: false }, { extension: "tiff" }];
    for (const card of [large, empty, ...(await Promise.all(others.map((other) => open({ extension: "png", ...other }))))]) {
      expect(calls(card).filter((m) => m.params.name === "read_dataset_bytes")).toEqual([]);
      expect(card.button("Retry")).toBeUndefined();
    }
  });

  it("asks for no more once a piece has failed, or once the file turns out to be too large", async () => {
    const card = await open({ extension: "png" });
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 1) });
    expect(calls(card)).toHaveLength(5);
    await card.deliver({ id: calls(card)[1]!.id, result: { isError: true, content: [{ type: "text", text: "Galaxy is down" }] } });
    await card.deliver({ id: calls(card)[2]!.id, result: piece(2, 3) });
    expect(calls(card)).toHaveLength(5);
    expect(card.root.text).toContain("Galaxy is down");

    const large = await open({ extension: "png", file_size: undefined });
    await large.deliver({ id: calls(large)[0]!.id, result: { content: [], structuredContent: { bytes: "AAAA", offset: 0, total: 50 * 1024 * 1024 } } });
    expect(calls(large)).toHaveLength(1);
    expect(large.root.text).toContain("too large to show here");
  });

  it("opens in a history card too, in every format browsers show", async () => {
    const formats = { png: "png", jpg: "jpeg", jpeg: "jpeg", gif: "gif", webp: "webp", bmp: "bmp", svg: "svg+xml" };
    const card = runCard(cardPage(historyCard));
    await card.initialize();
    const contents = Object.keys(formats).map((extension, n) => ({ id: extension, hid: n + 1, name: extension, history_content_type: "dataset", extension, state: "ok", accessible: true }));
    for (const [n, [extension, type]] of Object.entries(formats).entries()) {
      await card.open({ history_id: "h1" }, { history_id: "h1", contents: [contents[n]] }, null);
      await card.root.all((node) => node.tag === "button" && node.text.includes(extension))[0]!.listeners.click!();
      const call = calls(card).at(-1)!;
      expect(call.params).toEqual({ name: "read_dataset_bytes", arguments: { dataset_id: extension, extension, offset: 0 } });
      await card.deliver({ id: call.id, result: piece(0, 9) });
      expect(card.root.all((node) => node.tag === "img").at(-1)!.src).toMatch(`data:image/${type};base64,`);
    }
  });

  it("is read from the Galaxy the card came from, and from no other", async () => {
    const card = await open({ extension: "png" }, "eu");
    expect(calls(card)[0]!.params.arguments).toEqual({ dataset_id: "d1", extension: "png", offset: 0, server: "eu" });
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 9) });
    expect(card.root.text).toContain("The answer came from another Galaxy.");
  });

  it("keeps the card's buttons while its pieces arrive, so a click on one is not lost", async () => {
    const card = await open({ extension: "png" });
    const back = card.button("Back");
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 3) });
    await card.deliver({ id: calls(card)[1]!.id, result: piece(3, 6) });
    expect(card.root.text).toContain("Loading\u2026 67%");
    expect(card.button("Back")).toBe(back);
  });

  it("is not shown with a part missing, and offers no retry for a file that is no image", async () => {
    const short = await open({ extension: "png" });
    await short.deliver({ id: calls(short)[0]!.id, result: piece(0, 4) });
    await short.deliver({ id: calls(short)[1]!.id, result: piece(4, 6) });
    expect(short.root.text).toContain("Part of the file is missing.");
    expect(short.button("Retry")).toBeDefined();

    const broken = await open({ extension: "png" });
    const bytes = Buffer.from("broken image");
    await broken.deliver({ id: calls(broken)[0]!.id, result: { content: [], structuredContent: { bytes: bytes.toString("base64"), offset: 0, total: bytes.length } } });
    expect(broken.root.text).toContain("This image could not be shown.");
    expect(broken.button("Retry")).toBeUndefined();
  });

  it("zooms in and out", async () => {
    const card = await open({ extension: "png" });
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 9) });
    const box = () => card.root.all((node) => node.className.startsWith("figure"))[0]!.className;
    await card.click("Zoom in");
    expect(box()).toBe("figure zoomed");
    await card.click("Zoom out");
    expect(box()).toBe("figure");
  });

  it("reaches the card whole through the server's own tool", async () => {
    const client = await connect({ us: at("http://us.invalid"), eu: at("http://eu.invalid") });
    const card = await open({ extension: "png", file_size: file.length }, "eu");
    for (let answered = 0; answered < calls(card).length; answered++) {
      const { id, params } = calls(card)[answered]!;
      await card.deliver({ id, result: await client.callTool(params) });
    }
    expect(calls(card).length).toBeGreaterThan(2);
    expect(card.root.all((node) => node.tag === "img")[0]!.src).toBe("data:image/png;base64," + file.toString("base64"));
  });

  it("waits when a host allows no more calls for now, and goes on one call at a time", async () => {
    const card = await open({ extension: "png" });
    const waits: { ms: number; go: () => void }[] = [];
    card.page.setTimeout = (go: () => void, ms: number) => {
      if (ms !== 30_000) waits.push({ ms, go });
      return 0;
    };
    const refusal = { error: { code: -32603, message: "Error calling tool 'read_dataset_bytes': HTTP 429" } };
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 1) });
    // Four pieces were asked for at once. Two arrive, two are refused, one of those twice.
    await card.deliver({ id: calls(card)[1]!.id, ...refusal });
    await card.deliver({ id: calls(card)[2]!.id, ...refusal });
    expect(card.root.text).toContain("Too many requests at once. Going on shortly\u2026");
    expect(card.button("Retry")).toBeUndefined();
    await card.deliver({ id: calls(card)[3]!.id, result: piece(3, 4) });
    await card.deliver({ id: calls(card)[4]!.id, result: piece(4, 5) });
    expect(calls(card)).toHaveLength(5);
    waits[0]!.go();
    await card.deliver({});
    expect(calls(card).at(-1)!.params.arguments.offset).toBe(1);
    await card.deliver({ id: calls(card).at(-1)!.id, ...refusal });
    expect(waits[2]!.ms).toBeGreaterThanOrEqual(2 * 2000);
    waits[1]!.go();
    waits[2]!.go();
    await card.deliver({});
    for (let answered = 6; answered < calls(card).length; answered++) {
      const { id, params } = calls(card)[answered]!;
      await card.deliver({ id, result: piece(params.arguments.offset, params.arguments.offset + 1) });
    }
    expect(card.root.all((n) => n.tag === "img")[0]!.src).toBe("data:image/png;base64," + file.subarray(0, 9).toString("base64"));

    // Back ends the wait too, and a refusal that lasts is said in the end.
    const left = await open({ extension: "png" });
    left.page.setTimeout = card.page.setTimeout;
    await left.deliver({ id: calls(left)[0]!.id, ...refusal });
    await left.click("Back");
    waits.at(-1)!.go();
    await left.deliver({});
    expect(calls(left)).toHaveLength(1);
    const lasting = await open({ extension: "png" });
    lasting.page.setTimeout = card.page.setTimeout;
    for (let tries = 0; tries < 6; tries++) {
      await lasting.deliver({ id: calls(lasting).at(-1)!.id, ...refusal });
      waits.at(-1)!.go();
      await lasting.deliver({});
    }
    expect(calls(lasting)).toHaveLength(6);
    expect(lasting.root.text).toContain("HTTP 429");
    expect(lasting.button("Retry")).toBeDefined();
  });

  it("does not go on with a waiting piece once another has failed", async () => {
    const card = await open({ extension: "png" });
    const waits: (() => void)[] = [];
    card.page.setTimeout = (go: () => void, ms: number) => {
      if (ms !== 30_000) waits.push(go);
      return 0;
    };
    await card.deliver({ id: calls(card)[0]!.id, result: piece(0, 1) });
    await card.deliver({ id: calls(card)[1]!.id, error: { code: -32603, message: "HTTP 429" } });
    await card.deliver({ id: calls(card)[2]!.id, result: { isError: true, content: [{ type: "text", text: "Galaxy is down" }] } });
    waits[0]!();
    await card.deliver({});
    expect(calls(card)).toHaveLength(5);
    expect(card.root.text).toContain("Galaxy is down");
  });

  it("says what went wrong and offers a retry, and stops reading once the user goes back", async () => {
    const card = await open({ extension: "png" });
    await card.deliver({ id: calls(card)[0]!.id, result: { isError: true, content: [{ type: "text", text: "Galaxy is down" }] } });
    expect(card.root.text).toContain("Galaxy is down");
    void card.click("Retry");
    await card.click("Back");
    await card.deliver({ id: calls(card)[1]!.id, result: piece(0, 4) });
    expect(calls(card)).toHaveLength(2);
    expect(card.rows()).toEqual(["plot"]);
  });
});
