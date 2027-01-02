import { mkdtempSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { gunzipSync } from "node:zlib";
import { describe, expect, it, vi } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { cardPage } from "../src/apps/card-page";
import { datasetsCard, historyCard } from "../src/apps/cards";
import { buildServer } from "../src/server";
import { runCard, type Node } from "./card-host";
import { pdf } from "./preview/sample";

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

describe("the reads behind a card's figures", () => {
  it("hand over a dataset's file in pieces, from the Galaxy named", async () => {
    expect((await whole(await connect(at("http://galaxy.invalid")), "read_dataset_bytes", { dataset_id: "d1", extension: "png" })).equals(file)).toBe(true);
    const several = await connect({ us: at("http://us.invalid"), eu: at("http://eu.invalid") });
    expect((await whole(several, "read_dataset_bytes", { dataset_id: "d1", extension: "png", server: "eu" })).equals(file)).toBe(true);
  });

  it("refuse a file whose size Galaxy does not say", async () => {
    const unsized = createGalaxyContext({ baseUrl: "http://galaxy.invalid", apiKey: "k", fetchImpl: async () => new Response("abc", { status: 200 }) });
    const refused = await (await connect(unsized)).callTool({ name: "read_dataset_bytes", arguments: { dataset_id: "d1", extension: "png" } });
    expect(refused.isError).toBe(true);
    expect(JSON.stringify(refused.content)).toContain("did not say how large");
  });

  it("say why a file could not be read", async () => {
    const refused = await (await connect(at("http://galaxy.invalid"))).callTool({ name: "read_dataset_bytes", arguments: { dataset_id: "gone", extension: "png" } });
    expect(refused.isError).toBe(true);
    expect(JSON.stringify(refused.content)).toContain("Not found");
  });

  it("hand over PDF.js, its worker and the symbol fonts", async () => {
    const { scripts, fonts } = JSON.parse(gunzipSync(await whole(await connect(at("http://galaxy.invalid")), "read_pdf_library", {})).toString());
    expect(scripts[0]).toContain("globalThis.pdfjsLib=");
    expect(scripts[1]).toContain("globalThis.pdfjsWorker=");
    expect(Object.keys(fonts)).toEqual(["FoxitSymbol.pfb", "FoxitDingbats.pfb"]);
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

  /**
   * A PDF opened with the PDF.js this package carries: `head` runs a module script as a browser
   * would, and a canvas is a real one. The card asks for both files, the library first or second.
   */
  async function openPdf(pdf: string, change = (library: typeof globalThis & Record<string, any>, _card: ReturnType<typeof runCard>) => library.pdfjsLib) {
    const card = await open({ extension: "pdf", file_size: pdf.length });
    const { createCanvas, DOMMatrix, Path2D } = createRequire(createRequire(import.meta.url).resolve("pdfjs-dist/package.json"))("@napi-rs/canvas");
    const world = globalThis as typeof globalThis & Record<string, any>;
    // A browser has these. In Node, PDF.js looks for a canvas package of its own, which it finds, or
    // finds in another install, depending on how the tests are started.
    Object.assign(world, { DOMMatrix, Path2D });
    // One realm for the page and PDF.js, as in a browser.
    card.page.Uint8Array = Uint8Array;
    const create = (card.page.document as { createElement: (tag: string) => Node }).createElement;
    (card.page.document as { createElement: unknown }).createElement = (tag: string) => {
      const node = create(tag);
      return tag === "canvas" ? Object.assign(createCanvas(1, 1), { tag, children: [], text: "", all: () => [], append() {}, setAttribute() {} }) : node;
    };
    card.head.append = (script) => {
      const { type, text } = script as Node;
      if (type !== "module") return;
      const file = join(mkdtempSync(join(tmpdir(), "pdfjs-")), "script.mjs");
      writeFileSync(file, text);
      void import(/* @vite-ignore */ pathToFileURL(file).href).then(() => {
        card.page.pdfjsWorker = world.pdfjsWorker;
        card.page.pdfjsLib = world.pdfjsLib && change(world, card);
      });
    };
    const library = await connect(at("http://galaxy.invalid"));
    for (let answered = 0; answered < calls(card).length; answered++) {
      const { id, params } = calls(card)[answered]!;
      const { offset } = params.arguments;
      const answer = params.name === "read_pdf_library"
        ? await library.callTool(params)
        : { content: [], structuredContent: { bytes: Buffer.from(pdf).subarray(offset).toString("base64"), offset, total: pdf.length } };
      await card.deliver({ id, result: answer });
    }
    await vi.waitFor(() => expect(card.root.text).not.toContain("Loading"), 10_000);
    return card;
  }
  /** How many of the drawn page's pixels are not white. */
  const ink = (card: Awaited<ReturnType<typeof open>>) => {
    const canvas = card.root.all((n) => n.tag === "canvas")[0] as unknown as { width: number; height: number; getContext(kind: "2d"): { getImageData(...box: number[]): { data: Uint8ClampedArray } } };
    const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
    let count = 0;
    for (let at = 0; at < data.length; at += 4) if (data[at + 3]! > 0 && data[at]! < 200) count++;
    return count;
  };
  const bars = "1 0 0 rg 0 0 1 rg 50 50 100 100 re f";

  it("is drawn from a PDF by the PDF.js this package carries, a page at a time", async () => {
    let closed = 0;
    const card = await openPdf(pdf([bars, "", bars]), ({ pdfjsLib }) => ({
      getDocument: (from: unknown) => {
        const task = pdfjsLib.getDocument(from);
        const destroy = task.destroy.bind(task);
        return Object.assign(task, { destroy: () => (closed++, destroy()) });
      },
    }));
    // The library is this server's, whatever Galaxy the PDF is on.
    expect(calls(card).filter((m) => m.params.name === "read_pdf_library").every((m) => !("server" in m.params.arguments))).toBe(true);
    expect(card.root.text).toContain("Page 1 of 3");
    expect(ink(card)).toBeGreaterThan(10_000);
    expect(card.button("Previous")!.disabled).toBe(true);
    await card.click("Next");
    await vi.waitFor(() => expect(card.root.text).toContain("Page 2 of 3"));
    expect(ink(card)).toBe(0);
    await card.click("Next");
    await vi.waitFor(() => expect(card.root.text).toContain("Page 3 of 3"));
    expect(card.button("Next")!.disabled).toBe(true);
    expect(card.root.text).not.toContain("could not be drawn");
    await card.click("Back");
    expect(closed).toBe(1);
  }, 20_000);

  it("lets go of a PDF whose row was left while it was opening", async () => {
    let closed = 0;
    let left: Promise<void> | undefined;
    const card = await openPdf(pdf([bars]), ({ pdfjsLib }, opening) => ({
      getDocument: (from: unknown) => {
        const task = pdfjsLib.getDocument(from);
        const destroy = task.destroy.bind(task);
        void task.promise.then(() => { left = opening.click("Back"); });
        return Object.assign(task, { destroy: () => (closed++, destroy()) });
      },
    }));
    await left;
    await vi.waitFor(() => expect(closed).toBe(1));
    expect(card.rows()).toEqual(["plot"]);
  }, 20_000);

  it("says when parts of a PDF cannot be drawn, or a page cannot, and still turns to the others", async () => {
    // An image compressed as faxes are, for which PDF.js needs a decoder that is not carried.
    const fax = await openPdf(pdf(["q 200 0 0 200 50 50 cm BI /W 8 /H 8 /BPC 1 /CS /G /F /CCF /DP << /K -1 /Columns 8 >> ID \x00\x10\x01 EI Q"]));
    expect(fax.root.text).toContain("Parts of this PDF could not be drawn here.");

    const broken = await openPdf(pdf([bars, bars, bars]).replace("/Kids [4 0 R 6 0 R", "/Kids [4 0 R 5 0 R"));
    await broken.click("Next");
    await vi.waitFor(() => expect(broken.root.text).toContain("This page could not be drawn."));
    expect(broken.root.all((n) => n.tag === "canvas")).toEqual([]);
    await broken.click("Previous");
    await vi.waitFor(() => expect(broken.root.text).toContain("Page 1 of"));
    expect(broken.root.text).not.toContain("could not be drawn");
    expect(ink(broken)).toBeGreaterThan(10_000);
  }, 20_000);

  it("says why a PDF cannot be opened, with no retry that could not help", async () => {
    const card = await openPdf("not a PDF");
    expect(card.root.text).toContain("This PDF could not be opened: Invalid PDF structure.");
    expect(card.button("Retry")).toBeUndefined();
  }, 20_000);

  it("takes PDF.js again after it failed to arrive", async () => {
    const card = await open({ extension: "pdf" });
    const [figure, library] = calls(card);
    await card.deliver({ id: library!.id, result: { isError: true, content: [{ type: "text", text: "This server was installed without PDF.js" }] } });
    await card.deliver({ id: figure!.id, result: piece(0, 1) });
    expect(calls(card)).toHaveLength(2);
    expect(card.root.text).toContain("This server was installed without PDF.js");
    void card.click("Retry");
    expect(calls(card).slice(2).map((m) => m.params.name)).toEqual(["read_dataset_bytes", "read_pdf_library"]);
  });

  it("says that PDF.js waits, when a host allows no more calls for now", async () => {
    const card = await open({ extension: "pdf" });
    card.page.setTimeout = () => 0;
    const [figure, library] = calls(card);
    await card.deliver({ id: figure!.id, result: piece(0, 9) });
    expect(card.root.text).toContain("Loading content\u2026");
    await card.deliver({ id: library!.id, error: { code: -32603, message: "HTTP 429" } });
    expect(card.root.text).toContain("Too many requests at once. Going on shortly\u2026");
  });

  it("is no PDF where PDF.js is hidden: the row shows what it would without figures", async () => {
    const card = runCard(cardPage({ ...datasetsCard, figure: { tool: "read_dataset_bytes" } }));
    await card.initialize();
    await card.open({}, { selected: [{ id: "d1", status: "available", dataset: { id: "d1", name: "plot", state: "ok", extension: "pdf" } }], available: 1 }, null);
    expect(calls(card).map((m) => m.params.name)).toEqual(["get_dataset_details"]);
  });
});
