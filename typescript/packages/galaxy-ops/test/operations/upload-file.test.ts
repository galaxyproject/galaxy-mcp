import { describe, it, expect, vi, beforeEach } from "vitest";
import { uploadFile, uploadFileOp } from "../../src/operations/upload-file";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";
import { transportFailure } from "../../src/errors";

// Mock tus so no real network runs in unit tests.
vi.mock("../../src/tus-upload", () => ({
  tusUploadFile: vi.fn().mockResolvedValue("fake-session-id"),
}));

// existsSync is also mocked so tests don't require real files on disk.
vi.mock("node:fs", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:fs")>();
  return { ...actual, existsSync: vi.fn().mockReturnValue(true) };
});

const ctxWith = (client: any): GalaxyContext => ({
  client,
  poll: DEFAULT_POLL,
  baseUrl: "https://galaxy.example",
  apiKey: "test-key",
});

describe("upload_file", () => {
  let capturedBody: unknown;

  beforeEach(async () => {
    capturedBody = undefined;
    const { tusUploadFile } = await import("../../src/tus-upload");
    vi.mocked(tusUploadFile).mockClear();
  });

  it("(a) posts correct Fetch API body shape", async () => {
    const client = mockClient({
      POST: (_path, init) => {
        capturedBody = (init as any)?.body;
        return { data: { outputs: [{ id: "ds1" }], jobs: [{ id: "j1" }] }, response: { status: 200 } };
      },
    });
    const out = await uploadFile({ path: "/tmp/reads.fastq.gz", historyId: "h1" }, ctxWith(client));
    expect(out.outputs).toHaveLength(1);
    expect(out.jobs).toHaveLength(1);

    const body = capturedBody as Record<string, unknown>;
    expect(body["history_id"]).toBe("h1");
    expect((body["files_0|file_data"] as any).session_id).toBe("fake-session-id");
    expect((body["files_0|file_data"] as any).name).toBe("reads.fastq.gz");

    const targets = body["targets"] as any[];
    expect(targets[0].destination.type).toBe("hdas");
    expect(targets[0].elements[0].name).toBe("reads.fastq.gz");
    expect(targets[0].elements[0].src).toBe("files");
    expect(body["auto_decompress"]).toBe(false);
  });

  it("(b) without a history_id, uploads to the most recently used history, picked before any bytes go", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    const order: string[] = [];
    vi.mocked(tusUploadFile).mockImplementationOnce(async () => {
      order.push("tus");
      return "fake-session-id";
    });
    const client = mockClient({
      GET: (path) => {
        order.push(path);
        return { data: { id: "h7", name: "Latest" }, response: { status: 200 } };
      },
      POST: (_path, init) => {
        capturedBody = (init as any)?.body;
        return { data: { outputs: [], jobs: [] }, response: { status: 200 } };
      },
    });
    await uploadFile({ path: "/tmp/data.tsv" }, ctxWith(client));
    expect(order).toEqual(["/api/histories/most_recently_used", "tus"]);
    expect((capturedBody as Record<string, unknown>)["history_id"]).toBe("h7");
  });

  it("(b2) without a history_id or any history, sends nothing", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    // Galaxy answers 404 when the account has no history.
    const client = mockClient({
      GET: () => ({
        error: { err_msg: "No accessible history found.", err_code: 404001 },
        response: { status: 404 },
      }),
      POST: () => ({ data: {}, response: { status: 200 } }),
    });
    await expect(uploadFile({ path: "/tmp/data.tsv" }, ctxWith(client))).rejects.toThrow(
      "This account has no history to upload into.",
    );
    expect(vi.mocked(tusUploadFile)).not.toHaveBeenCalled();
  });

  it("(b3) without a history_id, refuses an archived most recent history before sending", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    const client = mockClient({
      GET: () => ({ data: { id: "h7", name: "Old run", archived: true }, response: { status: 200 } }),
      POST: () => ({ data: {}, response: { status: 200 } }),
    });
    await expect(uploadFile({ path: "/tmp/data.tsv" }, ctxWith(client))).rejects.toThrow(
      "'Old run', is archived",
    );
    expect(vi.mocked(tusUploadFile)).not.toHaveBeenCalled();
  });

  it("(b4) without a history_id, words other lookup failures as the Python server does and sends nothing", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    const client = mockClient({
      GET: () => ({ error: { err_msg: "Denied" }, response: { status: 401 } }),
      POST: () => ({ data: {}, response: { status: 200 } }),
    });
    await expect(uploadFile({ path: "/tmp/data.tsv" }, ctxWith(client))).rejects.toThrow(
      `Failed to upload file: GET: error 401: b'{"err_msg":"Denied"}', 0 attempts left: {"err_msg":"Denied"} ` +
        "(Authentication failed - check your API key)",
    );
    expect(vi.mocked(tusUploadFile)).not.toHaveBeenCalled();
  });

  it("(b5) without a history_id, words a lookup that got no reply the same way", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    const client = mockClient({
      GET: () => {
        throw transportFailure(
          { method: "GET", url: "https://galaxy.example/api/histories/most_recently_used" },
          new TypeError("fetch failed"),
        );
      },
    });
    await expect(uploadFile({ path: "/tmp/data.tsv" }, ctxWith(client))).rejects.toThrow(
      /^Failed to upload file: fetch failed, 0 attempts left: $/,
    );
    expect(vi.mocked(tusUploadFile)).not.toHaveBeenCalled();
  });

  it("(c) throws file-not-found without calling tus or POST", async () => {
    const { existsSync } = await import("node:fs");
    vi.mocked(existsSync).mockReturnValueOnce(false);

    const { tusUploadFile } = await import("../../src/tus-upload");
    const tusMock = vi.mocked(tusUploadFile);

    const client = mockClient({
      POST: () => ({ data: {}, response: { status: 200 } }),
    });
    await expect(uploadFile({ path: "/nonexistent/file.txt" }, ctxWith(client))).rejects.toThrow(
      /file not found/,
    );
    expect(tusMock).not.toHaveBeenCalled();
  });

  it("(e) throws GalaxyConnectionError when apiKey is missing without calling tus", async () => {
    const { tusUploadFile } = await import("../../src/tus-upload");
    const tusMock = vi.mocked(tusUploadFile);

    const client = mockClient({
      POST: () => ({ data: {}, response: { status: 200 } }),
    });
    const ctxNoKey: GalaxyContext = { client, poll: DEFAULT_POLL, baseUrl: "https://galaxy.example" };
    await expect(uploadFile({ path: "/tmp/reads.fastq.gz" }, ctxNoKey)).rejects.toThrow(
      /baseUrl and apiKey are required for file upload/,
    );
    expect(tusMock).not.toHaveBeenCalled();
  });

  it("(d) project() includes basename and job count", () => {
    const out = { outputs: [{}], jobs: [{}], extra: "x" };
    const meta = uploadFileOp.project!(out, { path: "/some/dir/myfile.bam" });
    expect(meta.message).toContain("myfile.bam");
    expect(meta.message).toContain("1 job(s)");
  });
});
