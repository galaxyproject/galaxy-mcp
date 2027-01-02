import { z } from "zod";
import type { GetJson } from "../bindings";
import type { GalaxyContext } from "../context";
import { httpError, GalaxyValidationError } from "../errors";
import { pyGet, pyStr } from "../python-values";
import { register, runOperation } from "./registry";
import type { AnyOperation, InputOf, Operation } from "./types";

export type DatasetDetail = GetJson<"/api/datasets/{dataset_id}">;

/**
 * Galaxy's own text peek, sliced to `preview_lines`.
 *
 * Three shapes, exactly as Python's tool returns them: the text case carries every key;
 * a datatype Galaxy has no text preview for carries `lines: null`, `error` and Galaxy's
 * flag; and a peek that could not be taken at all -- the fetch failed, what came back was
 * not the JSON object the route promises, or it could not be sliced into lines -- carries
 * only `lines: null` and `error`.
 */
export interface DatasetPreview {
  /** The sliced text, or null when there is none to show. */
  lines: string | null;
  /** How many lines that came to. */
  preview_lines?: number;
  /**
   * Our slice, by lines or at PREVIEW_BYTES, dropped some of the text Galaxy sent. Once
   * PREVIEW_BYTES is the limit, asking for more lines returns no more.
   */
  truncated?: boolean;
  /** The last line is itself incomplete. Given only when it is. */
  last_line_cut?: true;
  /**
   * Galaxy's own `truncated` flag, verbatim. Galaxy sets it from the stored byte size while
   * reading up to 1,000,000 decoded characters, and those two disagree in both directions:
   * compressed text can be clipped with the flag false, and uncompressed multibyte text can
   * come back whole with the flag true. Read it as what Galaxy said, not as a statement
   * about how much of the dataset this is.
   */
  content_truncated_by_galaxy?: boolean;
  /** Why there are no lines. */
  error?: string;
}

/**
 * The dataset record wrapped, with the preview alongside it when one was asked for and taken.
 *
 * Python answers with `{dataset, dataset_id}` and puts `preview` beside them, rather than
 * spreading Galaxy's record at the top level: `data.state` is then a field of the wrapper
 * and not of the dataset, and a Galaxy that grew a `preview` or a `dataset_id` field of its
 * own could not collide with either. `dataset_id` is the ARGUMENT, so it is there even for
 * a record that carries no id.
 *
 * Galaxy's OpenAPI types this route's 200 body as `unknown`, so `DatasetDetail` carries no
 * fields to intersect with and the record is carried as a plain object instead.
 */
export interface DatasetDetailsResult {
  dataset: Record<string, unknown>;
  dataset_id: string;
  preview?: DatasetPreview;
}

const DEFAULT_PREVIEW_LINES = 10;

/**
 * The most text a preview holds, in UTF-8 bytes. Lines have no maximum length: one-line JSON or
 * FASTA is one line of up to a megabyte. Leaves the record beside it room in the output budget.
 * Python's PREVIEW_BYTES, so change both.
 */
const PREVIEW_BYTES = 30_000;

/**
 * The text a preview holds of `text`: all of it, or its first PREVIEW_BYTES. Cut on a line end
 * where that keeps at least half, so a table's last row is whole, and inside a longer line where
 * it does not, never inside a character.
 */
function previewStart(text: string): string {
  const data = new TextEncoder().encode(text);
  if (data.length <= PREVIEW_BYTES) return text;
  let end = data.lastIndexOf(0x0a, PREVIEW_BYTES);
  if (end < PREVIEW_BYTES / 2) {
    end = PREVIEW_BYTES;
    while ((data[end]! & 0xc0) === 0x80) end--;
  }
  return new TextDecoder("utf-8", { ignoreBOM: true }).decode(data.subarray(0, end));
}

const input = {
  datasetId: z.string().describe("Encoded dataset id"),
  includePreview: z
    .boolean()
    .default(true)
    .describe(
      "Whether to include a preview of the dataset content showing first N lines " +
        "(default: true, only works for datasets in 'ok' state)",
    ),
  previewLines: z
    .number()
    .int()
    .default(DEFAULT_PREVIEW_LINES)
    .describe(`Number of lines to include in the content preview (default: ${DEFAULT_PREVIEW_LINES})`),
};
type In = { datasetId: string; includePreview?: boolean; previewLines?: number };

/**
 * A JSON object, which is what Python's `body.get(...)` needs -- not a list, a string, a
 * number or null.
 */
function isJsonObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** What Galaxy sent instead, named for the preview error. */
function bodyKind(v: unknown): string {
  if (v === undefined) return "no body";
  if (v === null) return "null";
  if (Array.isArray(v)) return "an array";
  return `a ${typeof v}`;
}

/**
 * Galaxy's bounded text route, not the dataset.
 *
 * `get_content_as_text` reads at most about a megabyte from the start of the file
 * (`hda_manager.text_data`, MAX_PEEK_SIZE), so a ten-line preview of a 5 GB dataset costs
 * a megabyte rather than 5 GB. Python wraps the fetch, the parse AND the line slice in one
 * try/except and reports the failure in the preview rather than failing the call, and so
 * does this: nothing the peek can do costs the caller the metadata it came for.
 */
async function previewFor(
  ctx: GalaxyContext,
  datasetId: string,
  previewLines: number,
): Promise<DatasetPreview> {
  try {
    const { data, error, response } = await ctx.client.GET(
      "/api/datasets/{dataset_id}/get_content_as_text",
      { params: { path: { dataset_id: datasetId } } },
    );
    const httpOk = response.status >= 200 && response.status < 300;
    if (error || !httpOk) throw httpError(response, error);
    // Python reads the reply with `body.get("item_data")`, so a 200 whose JSON is not an
    // object -- a list, a string, a number, null -- raises AttributeError there and comes back
    // as the preview error. Reading fields off one of those here instead would find them all
    // undefined and report a malformed reply as a datatype Galaxy cannot preview.
    if (!isJsonObject(data)) {
      throw new Error(`Galaxy sent ${bodyKind(data)} where the preview needs a JSON object`);
    }

    const cutByGalaxy = Boolean(data.truncated);
    // Read as unknown although the bindings type it `string | null`, because a 200 the
    // schema says cannot happen must not be the one thing that takes the whole call down.
    const itemData: unknown = data.item_data;
    if (itemData == null) {
      // text_data returns nothing for a datatype that is not text, and for a file that is
      // not where Galaxy expects it.
      return {
        lines: null,
        error: "No text preview: Galaxy previews text datatypes only",
        content_truncated_by_galaxy: cutByGalaxy,
      };
    }
    if (typeof itemData !== "string") {
      // Python reaches `content_str.split` and raises AttributeError here, which its own
      // except turns into the preview error below. Same answer, said out loud.
      throw new Error(`Galaxy sent item_data as ${typeof itemData}, not text`);
    }
    if (!Number.isInteger(previewLines)) {
      // Python slices with preview_lines as it stands, so a fractional or NaN one raises
      // TypeError from the slice and lands in the same except. Checked in the same place --
      // after the null case, which Python answers without ever slicing -- so both surfaces
      // report it the same way. A negative one is not an error on either side: it slices
      // from the end in Python and in JS alike.
      throw new Error(`preview_lines must be a whole number of lines, not ${previewLines}`);
    }

    // No total_lines: it only ever meant something while the whole file was downloaded, and
    // counting the lines of a peek reads as a count of the dataset.
    const all = itemData.split("\n");
    // A last line's own newline leaves an empty string after the split, which is not a line.
    const total = all.at(-1) === "" ? all.length - 1 : all.length;
    const asked = all.slice(0, previewLines).join("\n");
    const lines = previewStart(asked);
    // Leaving out only the final newline cuts nothing.
    const cut = lines !== asked && `${lines}\n` !== asked;
    return {
      lines,
      preview_lines: cut ? lines.split("\n").length : Math.min(previewLines, total),
      truncated: cut || total > previewLines,
      content_truncated_by_galaxy: cutByGalaxy,
      ...(cut && asked[lines.length] !== "\n" && { last_line_cut: true as const }),
    };
  } catch (e) {
    return { lines: null, error: `Preview unavailable: ${e instanceof Error ? e.message : String(e)}` };
  }
}

/**
 * What to say when the dataset could not be read: possibly that it is not a dataset.
 *
 * server.py, get_dataset_details: before reporting the failure it asks the collections API
 * about the same id, and answers with the collection it found instead -- because handing a
 * collection id to this tool is the common mistake, and "not found" sends the caller looking
 * for a dataset that was never the thing they had. The probe is best-effort on both sides: a
 * probe that fails leaves the original failure to speak.
 */
async function notADataset(
  ctx: GalaxyContext,
  datasetId: string,
  failure: Error,
): Promise<Error> {
  try {
    const { data, error } = await ctx.client.GET("/api/dataset_collections/{hdca_id}", {
      params: { path: { hdca_id: datasetId }, query: { instance_type: "history" } },
    });
    if (error || !data) return failure;
    const name = pyStr(pyGet(data as Record<string, unknown>, "name", "Unknown"));
    return new GalaxyValidationError(
      `The ID '${datasetId}' is a dataset collection, not a dataset. ` +
        `Collection name: '${name}'. ` +
        "Use get_collection_details(collection_id) to inspect dataset " +
        "collections and their members.",
    );
  } catch {
    return failure;
  }
}

async function run(i: In, ctx: GalaxyContext): Promise<DatasetDetailsResult> {
  const { data, error, response } = await ctx.client.GET("/api/datasets/{dataset_id}", {
    params: { path: { dataset_id: i.datasetId } },
  });
  if (error || !data) throw await notADataset(ctx, i.datasetId, httpError(response, error));
  const dataset = data as DatasetDetail;

  const includePreview = i.includePreview ?? true;
  const previewLines = i.previewLines ?? DEFAULT_PREVIEW_LINES;
  const payload = dataset as Record<string, unknown>;
  const wrapped: DatasetDetailsResult = { dataset: payload, dataset_id: i.datasetId };
  if (!includePreview || payload.state !== "ok") return wrapped;

  return { ...wrapped, preview: await previewFor(ctx, i.datasetId, previewLines) };
}

export const getDatasetDetailsOp: Operation<typeof input, DatasetDetailsResult> = {
  name: "get_dataset_details",
  domain: "datasets",
  summary:
    "Show a dataset's metadata by id under `dataset` (state, extension, name), beside the "+
    "`dataset_id` asked for, with an optional content preview. " +
    "The preview is Galaxy's own text peek -- up to about 1 MB of text read from the start of the " +
    "dataset, never the dataset itself -- sliced to previewLines lines, or to " +
    "30,000 bytes when those are longer, and only for a dataset in the 'ok' state. " +
    "preview.lines is null for a datatype Galaxy has no text preview for; " +
    "preview.truncated means that slice cut the text Galaxy sent (once 30,000 bytes are the " +
    "limit, asking for more lines returns no more); preview.last_line_cut is given, and true, only when " +
    "the last line is itself incomplete; and " +
    "preview.content_truncated_by_galaxy is Galaxy's own flag, set from the stored byte size " +
    "while the read counts decoded characters -- read it as what Galaxy said, not as a " +
    "statement about how much of the dataset this is.",
  input,
  run,
  project: (d) => ({
    // server.py, get_dataset_details: the dataset's own name through dict.get, so a
    // record with no name is named by the id that was asked for. The state is in
    // `data` and this line does not repeat it.
    message: `Retrieved details for dataset '${pyStr(pyGet(d.dataset as unknown as Record<string, unknown>, "name", d.dataset_id))}'`,
  }),
  // server.py, get_dataset_details: a 404 says what to check, and the collection the id
  // turned out to name is refused at the throw site, because that answer needs a request.
  failure: {
    shape: "bioblend-get",
    action: "Get dataset details",
    context: (i) => ({ dataset_id: i.datasetId }),
    sentence: (_text, status, i) =>
      status === 404
        ? `Dataset ID '${i.datasetId}' not found. ` +
          "Make sure the dataset exists and you have permission to view it."
        : undefined,
  },
};

register(getDatasetDetailsOp as AnyOperation);

export const getDatasetDetails = (i: In, ctx: GalaxyContext) =>
  runOperation(getDatasetDetailsOp, i as InputOf<typeof input>, ctx);
