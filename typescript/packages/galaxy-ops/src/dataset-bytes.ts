/**
 * Read a range of a dataset's own bytes, so a caller can take a large file in small pieces.
 *
 * Not an operation: nothing registers it as a tool, so the shared surface and its parity with
 * the Python server are unchanged. It is the read behind the figures in galaxy-mcp's cards.
 *
 * Galaxy's display route answers byte ranges. A server or proxy in front of it may ignore the
 * header and send the whole file, so the reply is read as a stream: what comes before the range
 * is skipped and the rest is never downloaded.
 */
import type { GalaxyContext } from "./context";
import { GalaxyValidationError, httpError } from "./errors";

export interface DatasetBytesArgs {
  datasetId: string;
  /** The datatype Galaxy gives the dataset, so that it sends the file unconverted. */
  extension: string;
  offset: number;
  length: number;
}

export interface DatasetBytes {
  bytes: Uint8Array;
  offset: number;
  /** The whole file's size, where Galaxy said it. */
  total: number | null;
}

type StreamGet = (path: string, init: unknown) => Promise<{ data?: ReadableStream<Uint8Array>; error?: unknown; response: Response }>;

export async function readDatasetBytes({ datasetId, extension, offset, length }: DatasetBytesArgs, ctx: GalaxyContext): Promise<DatasetBytes> {
  if (!Number.isInteger(offset) || offset < 0) throw new GalaxyValidationError("offset must be a whole number from 0");
  if (!Number.isInteger(length) || length < 1) throw new GalaxyValidationError("length must be a whole number from 1");
  const { data, error, response } = await (ctx.client.GET as unknown as StreamGet)("/api/datasets/{dataset_id}/display", {
    params: { path: { dataset_id: datasetId }, query: { to_ext: extension } },
    // Open-ended, because Galaxy (26.0) refuses a range that ends past the file. A compressed
    // reply could not be cut at the byte asked for.
    headers: { Range: `bytes=${offset}-`, "Accept-Encoding": "identity" },
    parseAs: "stream",
  });
  if (!response.ok || error || !data) throw httpError(response, error);

  const partial = response.status === 206;
  const size = partial ? response.headers.get("content-range")?.split("/")[1] : response.headers.get("content-length");
  let skip = partial ? 0 : offset;
  const bytes = new Uint8Array(length);
  let filled = 0;
  const reader = data.getReader();
  try {
    while (filled < length) {
      const { done, value } = await reader.read();
      if (done) break;
      const wanted = value.subarray(Math.min(skip, value.length)).subarray(0, length - filled);
      skip = Math.max(0, skip - value.length);
      bytes.set(wanted, filled);
      filled += wanted.length;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
  return { bytes: bytes.subarray(0, filled), offset, total: size && /^\d+$/.test(size) ? Number(size) : null };
}
