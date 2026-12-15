/**
 * A history's name, by its id.
 *
 * Not an operation: nothing registers it as a tool, so the shared surface and its parity with
 * the Python server are unchanged. It is what galaxy-mcp's optional `show_history` card is
 * titled with, which the contents read does not carry. `get_history_details` has the name too,
 * but it also lists the whole history to count it.
 */
import type { GalaxyContext } from "./context";
import { httpError } from "./errors";

export async function getHistoryName(historyId: string, ctx: GalaxyContext): Promise<string | undefined> {
  const { data, error, response } = await ctx.client.GET("/api/histories/{history_id}", {
    params: { path: { history_id: historyId } },
  });
  if (error || !data) throw httpError(response, error);
  const name = (data as { name?: unknown }).name;
  return typeof name === "string" && name !== "" ? name : undefined;
}
