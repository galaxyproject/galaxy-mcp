import { describe, expect, it } from "vitest";
import { createGalaxyContext, readDatasetBytes } from "../src/index";

const file = Uint8Array.from({ length: 1000 }, (_, n) => n % 251);

/** A Galaxy with one 1000-byte file. As Galaxy 26.0 does, it refuses a range that ends past the file. */
function galaxy({ ranges = true, status }: { ranges?: boolean; status?: number } = {}) {
  const asked: { url: string; range: string | null }[] = [];
  const sent = { bytes: 0 };
  const ctx = createGalaxyContext({
    baseUrl: "http://galaxy.invalid",
    apiKey: "k",
    fetchImpl: async (request) => {
      const { url, headers } = request as Request;
      const range = headers.get("range");
      asked.push({ url, range });
      if (status) return Response.json({ err_msg: "No access" }, { status });
      const [, from, to] = /^bytes=(\d+)-(\d*)$/.exec(range ?? "")!;
      const start = Number(from);
      if (ranges && (start >= file.length || (to && Number(to) >= file.length))) return new Response(null, { status: 416 });
      const body = ranges ? file.subarray(start) : file;
      let at = 0;
      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (at >= body.length) return controller.close();
          const chunk = body.slice(at, at + 64);
          at += 64;
          sent.bytes += chunk.length;
          controller.enqueue(chunk);
        },
      }, { highWaterMark: 0 });
      return ranges
        ? new Response(stream, { status: 206, headers: { "content-range": `bytes ${start}-999/1000` } })
        : new Response(stream, { headers: { "content-length": "1000" } });
    },
  });
  return { ctx, asked, sent };
}

const read = (offset: number, length: number, options?: Parameters<typeof galaxy>[0]) => {
  const g = galaxy(options);
  return { ...g, answer: readDatasetBytes({ datasetId: "d/1", extension: "pdf", offset, length }, g.ctx) };
};

describe("readDatasetBytes", () => {
  it("reads the piece asked for and downloads no more than it", async () => {
    const { answer, asked, sent } = read(300, 100);
    expect(await answer).toEqual({ bytes: file.slice(300, 400), offset: 300, total: 1000 });
    expect(asked).toEqual([{ url: "http://galaxy.invalid/api/datasets/d%2F1/display?to_ext=pdf", range: "bytes=300-" }]);
    expect(sent.bytes).toBeLessThan(200);
  });

  it("gives a shorter last piece", async () => {
    expect((await read(950, 100).answer).bytes).toEqual(file.slice(950));
  });

  it("finds the piece in the whole file from a server that ignores ranges", async () => {
    expect(await read(300, 100, { ranges: false }).answer).toEqual({ bytes: file.slice(300, 400), offset: 300, total: 1000 });
  });

  it("reports Galaxy's refusal", async () => {
    await expect(read(0, 100, { status: 403 }).answer).rejects.toThrow("No access");
  });
});
