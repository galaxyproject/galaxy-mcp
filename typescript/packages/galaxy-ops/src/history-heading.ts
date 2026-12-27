/**
 * A history's name, and whether the user can upload into it.
 *
 * Not an operation: nothing registers it as a tool, so the shared surface and its parity with
 * the Python server are unchanged. It is what galaxy-mcp's optional `show_history` card needs
 * beside the contents read. `get_history_details` has the name too, but it also lists the whole
 * history to count it.
 */
import type { GalaxyContext } from "./context";
import { httpError } from "./errors";

export interface HistoryHeading {
  name?: string;
  /** The user's own history, and not deleted, purged or archived. */
  uploadable: boolean;
}

export async function getHistoryHeading(historyId: string, ctx: GalaxyContext): Promise<HistoryHeading> {
  const [history, user] = await Promise.all([
    ctx.client.GET("/api/histories/{history_id}", { params: { path: { history_id: historyId } } }),
    // Without it the history still has its name.
    ctx.client.GET("/api/users/{user_id}", { params: { path: { user_id: "current" } } }).catch(() => undefined),
  ]);
  if (history.error || !history.data) throw httpError(history.response, history.error);
  const { name, user_id, deleted, purged, archived } = history.data as Record<string, unknown>;
  const me = (user?.data as { id?: string } | undefined)?.id;
  return {
    ...(typeof name === "string" && name !== "" && { name }),
    uploadable: me !== undefined && user_id === me && !deleted && !purged && !archived,
  };
}
