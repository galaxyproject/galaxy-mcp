import { describe, expect, it } from "vitest";
import { allOperations, getHistoryName, GalaxyError } from "../src/index";
import type { GalaxyContext } from "../src/context";
import { mockClient } from "./util/mock-client";

/** A Galaxy that answers one history read with `history`, recording what it was asked. */
function galaxy(history: unknown, status = 200) {
  const calls: { path: string; params: unknown }[] = [];
  const ctx = {
    client: mockClient({
      GET: (path, init) => {
        calls.push({ path, params: init?.params });
        if (status !== 200) return { error: { err_msg: "History not found", err_code: status * 1000 + 1 }, response: { status } };
        return { data: history, response: { status: 200 } };
      },
    }),
  } as unknown as GalaxyContext;
  return { ctx, calls };
}

describe("getHistoryName", () => {
  it("reads the history once and returns its name", async () => {
    const { ctx, calls } = galaxy({ id: "h1", name: "RNA-seq run" });
    expect(await getHistoryName("h1", ctx)).toBe("RNA-seq run");
    expect(calls).toEqual([{ path: "/api/histories/{history_id}", params: { path: { history_id: "h1" } } }]);
  });

  it("has no name for a history that has none, and fails as Galaxy does", async () => {
    expect(await getHistoryName("h1", galaxy({ id: "h1", name: "" }).ctx)).toBeUndefined();
    expect(await getHistoryName("h1", galaxy({ id: "h1" }).ctx)).toBeUndefined();
    await expect(getHistoryName("nope", galaxy(null, 404).ctx)).rejects.toBeInstanceOf(GalaxyError);
  });

  it("is not an operation, so it is not a tool", () => {
    expect(allOperations.map((op) => op.name)).not.toContain("get_history_name");
  });
});
