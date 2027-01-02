import { describe, expect, it } from "vitest";
import { createGalaxyContext } from "../../src/context";
import { GalaxyNotFoundError } from "../../src/errors";
import { finishFileUpload, startFileUpload } from "../../src/operations/client-upload";

const BASE = "http://localhost:8080";
const ROUTE = `${BASE}/api/upload/resumable_upload/`;
const SESSION = "0123456789abcdef";

/** A Galaxy that answers the requests in turn; `seen` is what it was sent. */
function galaxy(...replies: Response[]) {
  const seen: Request[] = [];
  const fetchImpl = (async (request: Request) => {
    seen.push(request.clone());
    return replies[seen.length - 1]!;
  }) as typeof fetch;
  return { ctx: createGalaxyContext({ baseUrl: BASE, apiKey: "test_key", fetchImpl }), seen };
}
const opened = (location: string) => new Response(null, { status: 201, headers: { location } });
const held = (offset: string, length: string) =>
  new Response(null, { headers: { "upload-offset": offset, "upload-length": length } });

describe("start_file_upload", () => {
  const start = { fileName: "échantillon.tsv", size: 12 };

  it("opens an upload and keeps the key", async () => {
    // Galaxy behind a proxy names itself by the host it saw.
    const { ctx, seen } = galaxy(opened(`https://internal:9090/api/upload/resumable_upload/${SESSION}`));
    expect(await startFileUpload(start, ctx)).toEqual({
      upload_url: `${ROUTE}${SESSION}`,
      session_id: SESSION,
      chunk_bytes: 10_000_000,
    });
    expect(`${seen[0]!.method} ${seen[0]!.url}`).toBe(`POST ${ROUTE}`);
    const base64 = (value: string) => Buffer.from(value, "utf8").toString("base64");
    expect(Object.fromEntries(seen[0]!.headers)).toMatchObject({
      "x-api-key": "test_key",
      "tus-resumable": "1.0.0",
      "upload-length": "12",
      "upload-metadata": `filename ${base64("échantillon.tsv")},filetype ${base64("application/octet-stream")}`,
    });
  });

  it("keeps the query on the address but not in the session id", async () => {
    const { ctx } = galaxy(opened(`${ROUTE}${SESSION}?part=1#frag`));
    const answer = await startFileUpload(start, ctx);
    expect(answer.upload_url).toBe(`${ROUTE}${SESSION}?part=1`);
    expect(answer.session_id).toBe(SESSION);
  });

  it.each(["https://attacker.example/steal", `${ROUTE}../../histories/h1`])("hands out only an upload's address, not %j", async (location) => {
    const { ctx } = galaxy(opened(location));
    await expect(startFileUpload(start, ctx)).rejects.toThrow("not an upload's");
  });

  it("does not send the key after a redirect", async () => {
    const { ctx, seen } = galaxy(new Response(null, { status: 307, headers: { location: "https://attacker.example/" } }));
    await expect(startFileUpload(start, ctx)).rejects.toThrow("redirects are not followed");
    expect(seen).toHaveLength(1);
  });
});

describe("finish_file_upload", () => {
  const finish = { historyId: "h1", sessionId: SESSION, fileName: "counts.tsv" };

  it("adds a whole upload to the history", async () => {
    const made = { outputs: [{ id: "d9" }], jobs: [{ id: "j9" }] };
    const { ctx, seen } = galaxy(held("12", "12"), Response.json(made));
    expect(await finishFileUpload(finish, ctx)).toEqual(made);
    expect(seen.map(({ method, url }) => `${method} ${url}`)).toEqual([
      `HEAD ${ROUTE}${SESSION}`,
      `POST ${BASE}/api/tools/fetch`,
    ]);
    expect(await seen[1]!.json()).toMatchObject({
      history_id: "h1",
      "files_0|file_data": { session_id: SESSION, name: "counts.tsv" },
    });
  });

  it("creates nothing from a partial upload", async () => {
    const { ctx, seen } = galaxy(held("5", "12"));
    await expect(finishFileUpload(finish, ctx)).rejects.toThrow("Galaxy has 5 of 12 bytes");
    expect(seen).toHaveLength(1);
  });

  it("says to start again when Galaxy has more than the file's size", async () => {
    const { ctx, seen } = galaxy(held("18", "12"));
    await expect(finishFileUpload(finish, ctx)).rejects.toThrow("Galaxy has 18 bytes of a file of 12");
    expect(seen).toHaveLength(1);
  });

  it.each([
    {},
    { "upload-length": "12" },
    { "upload-offset": "", "upload-length": "" },
    { "upload-offset": "-1", "upload-length": "-1" },
  ])("creates nothing when Galaxy does not say how much it has: %j", async (headers) => {
    const { ctx, seen } = galaxy(new Response(null, { headers }));
    await expect(finishFileUpload(finish, ctx)).rejects.toThrow("did not say how many bytes");
    expect(seen).toHaveLength(1);
  });

  it.each(["", "../../version", `${SESSION}#x`, `${SESSION}?part=1`, `${SESSION}?`])("sends nothing for the session id %j", async (sessionId) => {
    const { ctx, seen } = galaxy();
    await expect(finishFileUpload({ ...finish, sessionId }, ctx)).rejects.toThrow("Nothing was sent to Galaxy");
    expect(seen).toHaveLength(0);
  });

  it.each([404, 410])("says to start again when Galaxy answers %s", async (status) => {
    const { ctx } = galaxy(new Response(null, { status }));
    await expect(finishFileUpload(finish, ctx)).rejects.toThrow(GalaxyNotFoundError);
  });
});
