import { describe, expect, it } from "vitest";
import { allOperations, getHistoryHeading, GalaxyError } from "../src/index";
import type { GalaxyContext } from "../src/context";
import { mockClient } from "./util/mock-client";

const own = { id: "h1", name: "RNA-seq run", user_id: "u1", deleted: false, purged: false, archived: false };

/** A Galaxy that answers with this history, to user u1. */
function galaxy(history: unknown): GalaxyContext {
  const answer = (data: unknown) =>
    data ? { data, response: { status: 200 } } : { error: { err_msg: "Not found" }, response: { status: 404 } };
  return { client: mockClient({ GET: (path) => answer(path.startsWith("/api/users") ? { id: "u1" } : history) }) } as unknown as GalaxyContext;
}

describe("getHistoryHeading", () => {
  it("names the user's own history, which takes uploads", async () => {
    expect(await getHistoryHeading("h1", galaxy(own))).toEqual({ name: "RNA-seq run", uploadable: true });
  });

  it.each([{ user_id: "u2" }, { deleted: true }, { purged: true }, { archived: true }])("takes no uploads with %j", async (change) => {
    expect((await getHistoryHeading("h1", galaxy({ ...own, ...change }))).uploadable).toBe(false);
  });

  it("still names the history when the user cannot be read, and takes no uploads", async () => {
    const client = mockClient({
      GET: (path) => {
        if (path.startsWith("/api/users")) throw new TypeError("fetch failed");
        return { data: own, response: { status: 200 } };
      },
    });
    expect(await getHistoryHeading("h1", { client } as unknown as GalaxyContext)).toEqual({ name: "RNA-seq run", uploadable: false });
  });

  it("has no name for a history without one, and fails as Galaxy does", async () => {
    expect(await getHistoryHeading("h1", galaxy({ ...own, name: "" }))).toEqual({ uploadable: true });
    await expect(getHistoryHeading("nope", galaxy(null))).rejects.toBeInstanceOf(GalaxyError);
  });

  it("is not an operation, so it is not a tool", () => {
    expect(allOperations.map((op) => op.name)).not.toContain("get_history_heading");
  });
});
