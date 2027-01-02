import { describe, it, expect } from "vitest";
import { getPageOp, getPage } from "../../src/operations/get-page";
import { runWithEnvelope } from "../../src/operations/registry";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

const page = {
  id: "page1",
  title: "Notebook 1",
  content: "<rendered html>",
  content_editor: "raw markdown",
};

describe("get_page", () => {
  it("returns the editable markdown and drops the rendered form", async () => {
    const client = mockClient({
      GET: (path, init) => {
        expect(path).toBe("/api/pages/{id}");
        expect(init.params.path.id).toBe("page1");
        return { data: { ...page }, response: { status: 200 } };
      },
    });
    const out = await getPage({ pageId: "page1" }, ctxWith(client));
    expect(out.content_editor).toBe("raw markdown");
    expect("content" in out).toBe(false);
  });

  it.each([
    ["https://galaxy.example/sub/", "h1", "https://galaxy.example/sub/histories/h1/pages/p1?displayOnly=true"],
    ["https://galaxy.example", null, "https://galaxy.example/published/page?id=p1"],
    ["https://galaxy.example//", null, "https://galaxy.example/published/page?id=p1"],
    // Never the login or the query an address may carry.
    ["https://me:secret@galaxy.example//?api_key=k", null, "https://galaxy.example/published/page?id=p1"],
    ["https://galaxy.example/a%20b", "h1", null],
  ])("links to the page in the Galaxy at %s, of history %s", async (baseUrl, history_id, url) => {
    const client = mockClient({ GET: () => ({ data: { id: "p1", history_id }, response: { status: 200 } }) });
    expect((await getPage({ pageId: "p1" }, { ...ctxWith(client), baseUrl })).url).toBe(url);
  });

  it("hashes code points, not UTF-16 code units", async () => {
    // Galaxy's client walks code units and would say 65861004 here; the other server says this.
    const emoji = { id: "page3", content_editor: "# \u{1F9EC} genes" };
    const client = mockClient({ GET: () => ({ data: emoji, response: { status: 200 } }) });
    expect((await getPage({ pageId: "page3" }, ctxWith(client))).content_hash).toBe("52098886");
  });

  it("keeps the rendered form when it is asked for", async () => {
    const client = mockClient({ GET: () => ({ data: { ...page }, response: { status: 200 } }) });
    const out = await getPage({ pageId: "page1", includeRendered: true }, ctxWith(client));
    expect(out.content).toBe("<rendered html>");
    expect(out.content_editor).toBe("raw markdown");
  });

  it("drops content on an html page too, although that is the only body it has", async () => {
    // The other server's drop is unconditional and so is this one. An HTML page's body is
    // in `content` because Galaxy fills content_editor on the markdown path only -- and it
    // is the expanded form either way, which a caller must not edit and send back. Asking
    // for it is what includeRendered is for.
    const html = {
      id: "page2",
      title: "Old report",
      content_format: "html",
      content: "<h1>Results</h1>",
      content_editor: "",
    };
    const client = mockClient({ GET: () => ({ data: html, response: { status: 200 } }) });
    const out = await getPage({ pageId: "page2" }, ctxWith(client));
    expect(out.content).toBeUndefined();
    expect("content" in out).toBe(false);

    const asked = mockClient({ GET: () => ({ data: html, response: { status: 200 } }) });
    const withRender = await getPage({ pageId: "page2", includeRendered: true }, ctxWith(asked));
    expect(withRender.content).toBe("<h1>Results</h1>");
  });

  it("envelopes a missing page as not_found", async () => {
    const client = mockClient({ GET: () => ({ error: { err_msg: "gone" }, response: { status: 404 } }) });
    const r = await runWithEnvelope(getPageOp as any, { pageId: "nope" }, ctxWith(client));
    expect(r.success).toBe(false);
    expect(r.errorKind).toBe("not_found");
  });
});
