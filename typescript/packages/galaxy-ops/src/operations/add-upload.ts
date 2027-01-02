import type { GalaxyContext } from "../context";
import { legacyPost } from "../legacy";

export interface UploadResult {
  outputs?: unknown[];
  jobs?: unknown[];
  [k: string]: unknown;
}

/** Make a dataset of a finished upload, with the request bioblend's post_to_fetch sends. */
export function addUpload(
  ctx: GalaxyContext,
  sessionId: string,
  name: string,
  historyId: string,
): Promise<UploadResult> {
  const element = { src: "files", ext: "auto", dbkey: "?", to_posix_lines: true, space_to_tab: false, name };
  return legacyPost<UploadResult>(ctx, "/api/tools/fetch", {
    body: {
      targets: [{ destination: { type: "hdas" }, elements: [element] }],
      "files_0|file_data": { session_id: sessionId, name },
      auto_decompress: false,
      history_id: historyId,
    },
  });
}
