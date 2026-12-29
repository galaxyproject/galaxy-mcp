import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage } from "../src/apps/card-page";
import { datasetsCard } from "../src/apps/cards";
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

  it("says why a file could not be read", async () => {
    const refused = await (await connect(at("http://galaxy.invalid"))).callTool({ name: "read_dataset_bytes", arguments: { dataset_id: "gone", extension: "png" } });
    expect(refused.isError).toBe(true);
    expect(JSON.stringify(refused.content)).toContain("Not found");
  });
});

describe("a figure in an opened row", () => {
  const open = async (dataset: Record<string, unknown>) => {
    const card = runCard(cardPage(datasetsCard));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: { id: "d1", hid: 1, name: "plot", state: "ok", file_size: 9, ...dataset } }], available: 1 }, null);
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
  });

  it("is not read when it is too large, not ready, purged, or of a format browsers do not show", async () => {
    const large = await open({ extension: "png", file_size: 50 * 1024 * 1024 });
    expect(large.root.text).toContain("This figure is 50.0 MB, too large to show here.");
    for (const card of [large, await open({ extension: "png", state: "running" }), await open({ extension: "tiff" })]) {
      expect(calls(card).filter((m) => m.params.name === "read_dataset_bytes")).toEqual([]);
    }
    expect(calls(await open({ extension: "png", purged: true })).filter((m) => m.params.name === "read_dataset_bytes")).toEqual([]);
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
