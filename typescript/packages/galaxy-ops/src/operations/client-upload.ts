import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyConnectionError, GalaxyNotFoundError, GalaxyValidationError, httpError } from "../errors";
import { UPLOAD_ID, uploadPathIn, uploadRouteOf } from "../upload-route";
import { addUpload, type UploadResult } from "./add-upload";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

/** tus_upload.py, UPLOAD_CHUNK_SIZE. */
const CHUNK_BYTES = 10_000_000;

export interface StartedUpload {
  upload_url: string;
  session_id: string;
  chunk_bytes: number;
}

type Send = (
  path: string,
  init: { baseUrl: string; parseAs: "text"; headers: Record<string, string> },
) => Promise<{ error?: unknown; response: Response }>;

/**
 * The headers Galaxy's upload route answers with; `gone` words a 404 or a 410. The typed client
 * does not know the route, but it adds the key and refuses a redirect as for any other.
 */
async function uploadRequest(
  ctx: GalaxyContext,
  method: "POST" | "HEAD",
  path: string,
  headers: Record<string, string>,
  gone?: string,
): Promise<Headers> {
  const send = ctx.client[method] as unknown as Send;
  const { error, response } = await send(path, {
    baseUrl: uploadRouteOf(ctx.baseUrl!).origin,
    parseAs: "text",
    headers: { "Tus-Resumable": "1.0.0", ...headers },
  });
  if (gone && (response.status === 404 || response.status === 410)) throw new GalaxyNotFoundError(gone);
  if (!response.ok) throw httpError(response, error);
  return response.headers;
}

/** Base64 of the value's UTF-8 bytes, as tus metadata carries it. */
const metadata = (value: string) => btoa(String.fromCharCode(...new TextEncoder().encode(value)));

const startInput = {
  fileName: z.string().describe("The file's name without a folder, such as reads.fastq.gz"),
  size: z.number().int().describe("The file's exact size in bytes"),
};
type StartIn = { fileName: string; size: number };

export const startFileUploadOp: Operation<typeof startInput, StartedUpload> = {
  name: "start_file_upload",
  domain: "datasets",
  readOnly: false,
  summary:
    "Open an upload on Galaxy for a file this server cannot read, such as one attached to the " +
    "conversation. You send the bytes to Galaxy yourself, then call finish_file_upload. Only call this " +
    "if you can run code that reaches the Galaxy server. Otherwise ask the user to upload the file in " +
    "Galaxy's web page. Send the file to upload_url with tus 1.0.0: PATCH requests in order, each at most " +
    "chunk_bytes long, with the headers Tus-Resumable: 1.0.0, Content-Type: " +
    "application/offset+octet-stream and Upload-Offset: the number of bytes already sent. Follow no " +
    "redirect. The address needs no API key, so do not share it. Each answer's Upload-Offset is what Galaxy " +
    "has now; if it is not what you have sent, start again. If a PATCH fails or gets no answer, do not send it again: Galaxy may have stored it, even when it answers 403. Send HEAD to upload_url with " +
    "Tus-Resumable: 1.0.0 and go on from the Upload-Offset it answers with, or finish once that is the file's size.",
  input: startInput,
  run: async ({ fileName, size }, ctx) => {
    const { origin, prefix } = uploadRouteOf(ctx.baseUrl!);
    const answer = await uploadRequest(ctx, "POST", prefix, {
      "Upload-Length": String(size),
      "Upload-Metadata": `filename ${metadata(fileName)},filetype ${metadata("application/octet-stream")}`,
    });
    // Galaxy names the upload by the host it saw, which behind a proxy is not the configured one.
    // Only the path is kept, and only if it is an upload's: the file is sent wherever this says.
    const path = uploadPathIn(answer.get("location") ?? "", prefix);
    if (path === undefined) {
      throw new GalaxyConnectionError("Galaxy answered with an address that is not an upload's. Try again.");
    }
    return { upload_url: `${origin}${path}`, session_id: path.slice(prefix.length).split("?")[0]!, chunk_bytes: CHUNK_BYTES };
  },
  project: (_out, i) => ({
    message: `Opened an upload for ${i.fileName}. Send its ${i.size} bytes to upload_url, then call finish_file_upload.`,
  }),
  failure: { shape: "raise-for-status", action: "Start file upload" },
};

const finishInput = {
  historyId: z.string().describe("Encoded id of the history to add the file to"),
  sessionId: z.string().describe("The session_id start_file_upload answered with"),
  fileName: z.string().describe("Name for the new dataset, without a folder, such as reads.fastq.gz"),
};
type FinishIn = { historyId: string; sessionId: string; fileName: string };

const isFetch = (facts: { url: string }) => facts.url.includes("/api/tools/fetch");

export const finishFileUploadOp: Operation<typeof finishInput, UploadResult> = {
  name: "finish_file_upload",
  domain: "datasets",
  readOnly: false,
  summary:
    "Add a file sent with start_file_upload to a history. Call it once all bytes are sent. If bytes are missing " +
    "it creates nothing and says how many Galaxy has; send the rest from there and call it again.",
  input: finishInput,
  run: async ({ historyId, sessionId, fileName }, ctx) => {
    // The id goes into the HEAD's path with the API key and into the fetch: only an upload's.
    if (!UPLOAD_ID.test(sessionId)) {
      throw new GalaxyValidationError(
        "session_id must be the one start_file_upload answered with. Nothing was sent to Galaxy.",
      );
    }
    // Galaxy would make a dataset of a partial upload without a word.
    const answer = await uploadRequest(
      ctx,
      "HEAD",
      `${uploadRouteOf(ctx.baseUrl!).prefix}${sessionId}`,
      {},
      "Galaxy does not have this upload: it expired, or its file was already added. Check the history before " +
        "you start again with start_file_upload.",
    );
    const [received, size] = [answer.get("upload-offset"), answer.get("upload-length")];
    if (![received, size].every((value) => /^[0-9]+$/.test(value ?? ""))) {
      throw new GalaxyConnectionError(
        "Galaxy did not say how many bytes of the upload it has, so nothing was added. Try finish_file_upload again.",
      );
    }
    if (Number(received) > Number(size)) {
      throw new GalaxyValidationError(
        `The upload cannot be used: Galaxy has ${received} bytes of a file of ${size}, so a part was sent twice ` +
          "or the size was wrong. Start again with start_file_upload.",
      );
    }
    if (received !== size) {
      throw new GalaxyValidationError(
        `The upload is incomplete: Galaxy has ${received} of ${size} bytes. Send the rest from there, then ` +
          "call finish_file_upload again.",
      );
    }
    return addUpload(ctx, sessionId, fileName, historyId);
  },
  project: (_out, i) => ({ message: `Galaxy is adding ${i.fileName} to the history.` }),
  failure: { shape: (facts) => (isFetch(facts) ? "bioblend-write" : "raise-for-status"), action: "Finish file upload" },
};

register(startFileUploadOp as AnyOperation);
register(finishFileUploadOp as AnyOperation);

export const startFileUpload = (i: StartIn, ctx: GalaxyContext) => runOperation(startFileUploadOp, i, ctx);
export const finishFileUpload = (i: FinishIn, ctx: GalaxyContext) => runOperation(finishFileUploadOp, i, ctx);
