/**
 * upload_file -- tus resumable upload + Fetch API finalize.
 *
 * Local-fs op: works in stdio/CLI deployments; diverges for hosted MCP where
 * the server process can't access the caller's filesystem. Document at
 * integration boundary.
 *
 * Note: a real end-to-end tus round-trip is a gated live integration (deferred).
 * The unit test mocks tusUploadFile so no network runs in CI.
 */

import { existsSync } from "node:fs";
import { basename } from "node:path";
import { z } from "zod";
import type { GalaxyContext } from "../context";
import { DetailedError } from "tus-js-client";
import {
  GalaxyAuthError,
  GalaxyConnectionError,
  GalaxyError,
  GalaxyValidationError,
  httpError,
  redirectRefusal,
} from "../errors";
import { legacyPost } from "../legacy";
import { PY_STATUS_HINTS, pyLibraryText } from "../python-failure";
import { tusUploadFile } from "../tus-upload";
import { register, runOperation } from "./registry";
import type { AnyOperation, Operation } from "./types";

export interface UploadFileResult {
  outputs?: unknown[];
  jobs?: unknown[];
  [k: string]: unknown;
}

const input = {
  path: z.string().describe("Local file path to upload"),
  historyId: z.string().optional().describe("Target history id; omit to use the most recently used history"),
};

type In = { path: string; historyId?: string };

/**
 * The history an upload goes to: the one named, or else the user's most recently used, as the
 * Python server picks. Asked before any bytes are sent, since Galaxy's fetch API needs one.
 * Galaxy answers 404 when the account has none, and can return an archived one, which takes no
 * new datasets.
 */
async function uploadHistory(ctx: GalaxyContext, historyId?: string): Promise<string> {
  if (historyId !== undefined) return historyId;
  let reply;
  try {
    reply = await ctx.client.GET("/api/histories/most_recently_used", {});
  } catch (err) {
    // A request that never got a reply, or a refused redirect.
    throw lookupFailure(err);
  }
  const { data, error, response } = reply;
  const none = response.status === 404;
  if (!none && (error || response.status < 200 || response.status >= 300)) {
    throw lookupFailure(httpError(response, error));
  }
  const recent = none ? undefined : (data as { id?: unknown; name?: unknown; archived?: unknown } | null | undefined);
  if (typeof recent?.id !== "string") {
    throw new GalaxyValidationError(
      "Failed to upload file: This account has no history to upload into. Create one with create_history, " +
        "or pass history_id. Nothing was uploaded.",
    );
  }
  if (recent.archived === true) {
    throw new GalaxyValidationError(
      `Failed to upload file: The most recently used history, '${String(recent.name)}', is archived and takes ` +
        "no new datasets. Pass history_id, or create one with create_history. Nothing was uploaded.",
    );
  }
  return recent.id;
}

/**
 * A failed history lookup, worded as the Python server words it: bioblend's GET text inside
 * its upload wrapper, with the hint that wrapper adds for a 401 or 403.
 */
function lookupFailure(err: unknown): unknown {
  const facts = err instanceof GalaxyError ? err.http : undefined;
  if (!facts) return err;
  const text =
    facts.redirectedTo !== undefined
      ? redirectRefusal(facts.status, facts.redirectedTo || undefined)
      : pyLibraryText("bioblend-get", facts);
  const hint = facts.status === 401 || facts.status === 403 ? ` (${PY_STATUS_HINTS.get(facts.status)})` : "";
  (err as GalaxyError).message = `Failed to upload file: ${text}${hint}`;
  return err;
}

async function run(i: In, ctx: GalaxyContext): Promise<UploadFileResult> {
  if (!existsSync(i.path)) {
    throw new GalaxyConnectionError(`file not found: ${i.path}`, 400);
  }

  if (!ctx.baseUrl || !ctx.apiKey) {
    throw new GalaxyConnectionError("baseUrl and apiKey are required for file upload", 400);
  }

  const file = basename(i.path);
  const historyId = await uploadHistory(ctx, i.historyId);
  const baseUrl = ctx.baseUrl;
  const apiKey = ctx.apiKey;

  let sessionId: string;
  try {
    sessionId = await tusUploadFile({ baseUrl, apiKey, path: i.path, signal: ctx.signal });
  } catch (err) {
    // tus's own errors are not ours, so they used to escape the envelope as bugs. Worded the
    // way the Python server wraps any upload failure; a cancellation stays a cancellation.
    if ((err as Error)?.name === "AbortError") throw err;
    const said = `Failed to upload file: ${err instanceof Error ? err.message : String(err)}`;
    // Our own refusals keep their kind (a redirect is `validation`); a rejected key is `auth`.
    if (err instanceof GalaxyError) {
      err.message = said;
      throw err;
    }
    const status = err instanceof DetailedError ? err.originalResponse?.getStatus() : undefined;
    if (status === 401 || status === 403) throw new GalaxyAuthError(said);
    throw new GalaxyConnectionError(said, status, err);
  }

  const payload: Record<string, unknown> = {
    targets: [
      {
        destination: { type: "hdas" },
        elements: [
          {
            src: "files",
            ext: "auto",
            dbkey: "?",
            to_posix_lines: true,
            space_to_tab: false,
            name: file,
          },
        ],
      },
    ],
    "files_0|file_data": { session_id: sessionId, name: file },
    auto_decompress: false,
    history_id: historyId,
  };

  return legacyPost<UploadFileResult>(ctx, "/api/tools/fetch", { body: payload });
}

export const uploadFileOp: Operation<typeof input, UploadFileResult> = {
  name: "upload_file",
  domain: "datasets",
  readOnly: false,
  summary:
    "Upload a local file to a Galaxy history via the tus resumable-upload protocol, then finalize via the Fetch API. Returns immediately with job info (no wait).",
  input,
  run,
  project: (out, i) => ({
    message: `Uploaded ${basename(i.path)} (${out.jobs?.length ?? 0} job(s))`,
  }),
};

register(uploadFileOp as AnyOperation);

export const uploadFile = (i: In, ctx: GalaxyContext) => runOperation(uploadFileOp, i, ctx);
