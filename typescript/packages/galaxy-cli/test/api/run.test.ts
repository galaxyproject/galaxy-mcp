import { createServer } from "node:net";
import { describe, expect, it, vi } from "vitest";
import { forTerminal } from "../../src/api/run";
import { useFakeGalaxies } from "../support/fake-galaxy";
import { apiHarness, KEY } from "./harness";

const start = useFakeGalaxies();

const HISTORIES = JSON.stringify([{ id: "f2db41e1fa331b3e", name: "RNA-seq" }]);

/** A port with nothing listening on it: bound, then closed. */
async function closedPort(): Promise<number> {
  const server = createServer();
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as { port: number };
  await new Promise<void>((resolve) => {
    server.close(() => {
      resolve();
    });
  });
  return port;
}

describe("gxy api: a request that works", () => {
  it("prints the body exactly as Galaxy sent it, and nothing on stderr", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: HISTORIES });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/histories")).toBe(0);
    expect(h.out.text).toBe(HISTORIES);
    expect(h.err.text).toBe("");
  });

  it("sends the key as x-api-key, with gxy's User-Agent, and never in the URL", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: "[]" });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    await h.run("histories", { fields: [["-f", "limit=5"]] });
    const [req] = galaxy.requestsTo("/api/histories");
    expect(req?.headers["x-api-key"]).toBe(KEY);
    expect(req?.url).toBe("/api/histories?limit=5");
    expect(req?.url).not.toContain(KEY);
    expect(h.sent[0]?.redirect).toBe("manual");
  });

  it("asks nothing but the request itself: no version probe, no user lookup", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: "[]" });
    await apiHarness({ baseUrl: galaxy.baseUrl }).run("/api/histories");
    expect(galaxy.requests.map((r) => `${r.method} ${r.url}`)).toEqual(["GET /api/histories"]);
  });

  it("works under a path prefix", async () => {
    const galaxy = await start({ pathPrefix: "/galaxy" });
    galaxy.setRoute("GET", "/api/histories", { body: "[]" });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/histories")).toBe(0);
    expect(galaxy.requests[0]?.url).toBe("/galaxy/api/histories");
  });

  it("sends the fields of a write as a JSON body, with the method -X gave", async () => {
    const galaxy = await start();
    galaxy.setRoute("POST", "/api/histories", (req) => ({ body: req.body }));
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    const code = await h.run("/api/histories", {
      method: "post",
      fields: [
        ["-f", "name=RNA-seq run"],
        ["-F", "importable=true"],
      ],
    });
    expect(code).toBe(0);
    const [req] = galaxy.requestsTo("/api/histories");
    expect(req?.method).toBe("POST");
    expect(req?.headers["content-type"]).toBe("application/json");
    expect(JSON.parse(req?.body ?? "")).toEqual({ name: "RNA-seq run", importable: true });
    expect(JSON.parse(h.out.text)).toEqual({ name: "RNA-seq run", importable: true });
  });

  it("sends a --input body byte for byte", async () => {
    const galaxy = await start();
    galaxy.setRoute("PUT", "/api/histories/1", { body: "{}" });
    const body = '{ "name": "renamed",\n  "annotation": "é ✓" }';
    const h = apiHarness({ baseUrl: galaxy.baseUrl, files: { "changes.json": body } });
    expect(await h.run("/api/histories/1", { method: "PUT", input: "changes.json" })).toBe(0);
    expect(galaxy.requestsTo("/api/histories/1")[0]?.body).toBe(body);
  });

  it("passes a body that is not text through untouched", async () => {
    const galaxy = await start();
    const bytes = Uint8Array.from([0, 1, 2, 0xff, 0xfe, 0x1b, 0x5b, 0x32, 0x4a, 0x80, 10]);
    galaxy.setRoute("GET", "/api/datasets/1/display", {
      body: bytes,
      headers: { "content-type": "application/octet-stream" },
    });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/datasets/1/display")).toBe(0);
    expect(new Uint8Array(h.out.bytes)).toEqual(bytes);
  });

  it("streams a large body through to stdout", async () => {
    const galaxy = await start();
    const big = Buffer.alloc(8 * 1024 * 1024, "acgt\n");
    galaxy.setRoute("GET", "/api/datasets/1/display", {
      body: big,
      headers: { "content-type": "text/plain" },
    });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/datasets/1/display")).toBe(0);
    // In pieces as it arrived, not one buffer of the whole body.
    expect(h.out.chunks.length).toBeGreaterThan(1);
    expect(h.out.bytes.equals(big)).toBe(true);
  });

  it("prints nothing for an empty body, and adds nothing", async () => {
    const galaxy = await start();
    galaxy.setRoute("DELETE", "/api/x/1", { status: 204, body: "" });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/x/1", { method: "DELETE" })).toBe(0);
    expect(h.out.bytes.length).toBe(0);
    expect(h.err.text).toBe("");
  });

  it("still says why on stderr when stdout's reader has gone before an error body", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/x", { status: 404, body: '{"err_msg":"No such thing"}' });
    const h = apiHarness({ baseUrl: galaxy.baseUrl, stdoutFails: "EPIPE" });
    expect(await h.run("/api/x")).toBe(66);
    expect(h.err.text).toBe(
      "✗ Galaxy answered HTTP 404 (Not Found) to GET /api/x: No such thing\n",
    );
  });

  it("exits 0 quietly when the reader of stdout goes away (EPIPE)", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: HISTORIES });
    const h = apiHarness({ baseUrl: galaxy.baseUrl, stdoutFails: "EPIPE" });
    expect(await h.run("/api/histories")).toBe(0);
    expect(h.err.text).toBe("");
  });
});

describe("gxy api on a terminal", () => {
  it("indents JSON, and ends it with a newline", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/histories", { body: HISTORIES });
    const h = apiHarness({ baseUrl: galaxy.baseUrl, tty: true });
    expect(await h.run("/api/histories")).toBe(0);
    expect(h.out.text).toBe(`${JSON.stringify(JSON.parse(HISTORIES), null, 2)}\n`);
  });

  it("removes what a terminal would act on from text, keeping newlines and tabs", () => {
    const tsv = "chr1\t100\t\u001b]0;pwned\u0007name\r\nchr2\t200\u009b2J‮end";
    expect(forTerminal(Buffer.from(tsv), "text/plain")).toBe(
      "chr1\t100\t]0;pwnedname\nchr2\t2002Jend\n",
    );
  });

  it("removes C1 and bidi characters from JSON, which JSON itself leaves in", () => {
    const body = JSON.stringify({ name: "a\u009b2Jb‮c", esc: "\u001b[2J" });
    const shown = forTerminal(Buffer.from(body), "application/json; charset=utf-8");
    // eslint-disable-next-line no-control-regex -- the assertion is that no such character is left
    expect(shown).not.toMatch(/[\u0080-\u009f‮\u001b]/);
    // The escape survives as JSON's own escape, which a terminal does not act on.
    expect(JSON.parse(shown)).toEqual({ name: "a2Jbc", esc: "\u001b[2J" });
  });

  it("indents a +json type too, and shows JSON that does not parse as text", () => {
    expect(forTerminal(Buffer.from('{"a":1}'), "application/problem+json")).toBe(
      '{\n  "a": 1\n}\n',
    );
    expect(forTerminal(Buffer.from("{not json"), "application/json")).toBe("{not json\n");
  });

  it("leaves a body that is not JSON alone when it says JSON is not what it is", () => {
    expect(forTerminal(Buffer.from('{"a":1}'), "text/plain")).toBe('{"a":1}\n');
  });
});

describe("gxy api: Galaxy says no", () => {
  const cases: [status: number, code: number][] = [
    [400, 69],
    [401, 77],
    [403, 77],
    [404, 66],
    [409, 69],
    [422, 69],
    [429, 69],
    [500, 69],
    [502, 69],
  ];
  it.each(cases)("exits for HTTP %i as an operation does (%i)", async (status, code) => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/x", {
      status,
      body: JSON.stringify({ err_msg: "No.", err_code: status * 1000 }),
    });
    expect(await apiHarness({ baseUrl: galaxy.baseUrl }).run("/api/x")).toBe(code);
  });

  it("prints Galaxy's error body on stdout and one line on stderr", async () => {
    const galaxy = await start();
    const body = JSON.stringify({ err_msg: "History not found", err_code: 404001 });
    galaxy.setRoute("GET", "/api/histories/nope", { status: 404, body });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/histories/nope", { fields: [["-f", "keys=id"]] })).toBe(66);
    expect(h.out.text).toBe(body);
    expect(h.err.text).toBe(
      "✗ Galaxy answered HTTP 404 (Not Found) to GET /api/histories/nope: History not found\n",
    );
  });

  it("ends with a full stop when there is no err_msg to quote", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/x", {
      status: 502,
      body: "<html>Bad Gateway</html>",
      headers: { "content-type": "text/html" },
    });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/x")).toBe(69);
    expect(h.out.text).toBe("<html>Bad Gateway</html>");
    expect(h.err.text).toBe("✗ Galaxy answered HTTP 502 (Bad Gateway) to GET /api/x.\n");
  });

  it("strips control characters from err_msg and cuts a long one short", async () => {
    const galaxy = await start();
    const long = `\u001b[2J${"x".repeat(1000)}`;
    galaxy.setRoute("GET", "/api/x", { status: 400, body: JSON.stringify({ err_msg: long }) });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    await h.run("/api/x");
    const line = h.err.text.trimEnd();
    expect(line).not.toContain("\u001b");
    expect(line.endsWith("x...")).toBe(true);
    expect(line.length).toBeLessThan(400);
  });

  // What Galaxy 26.1 sent for `gxy api /api/histories -f limit=abc`: one line per problem, and
  // the line twice. Run together, the stderr line would read "...'limit')Input should be...".
  it("joins a validation error's lines with '; ', each said once", async () => {
    const galaxy = await start();
    const line =
      "Input should be a valid integer, unable to parse string as an integer in ('query', 'limit')";
    galaxy.setRoute("GET", "/api/histories", {
      status: 400,
      body: JSON.stringify({ err_msg: `${line}\n${line}\nsecond\r\n`, err_code: 400008 }),
    });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/histories", { fields: [["-f", "limit=abc"]] })).toBe(69);
    expect(h.err.text).toBe(
      `✗ Galaxy answered HTTP 400 (Bad Request) to GET /api/histories: ${line}; second\n`,
    );
  });

  it("refuses a redirect, sends nothing on, and says where it pointed without its query", async () => {
    const galaxy = await start();
    const elsewhere = await start();
    galaxy.setRedirect("/api/histories", `${elsewhere.baseUrl}/api/histories?sig=presigned-secret`);
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/histories")).toBe(64);
    expect(h.out.text).toBe("");
    expect(h.err.text).toBe(
      `✗ Galaxy answered 302 and redirects are not followed; Galaxy redirected to ${elsewhere.baseUrl}/api/histories -- check GALAXY_URL. The key was not sent on.\n`,
    );
    expect(elsewhere.requests).toEqual([]);
  });

  it("says when Galaxy cannot be reached, with exit 69", async () => {
    const base = `http://127.0.0.1:${await closedPort()}`;
    const h = apiHarness({ baseUrl: base });
    expect(await h.run("/api/histories")).toBe(69);
    expect(h.out.text).toBe("");
    expect(h.err.text).toMatch(
      new RegExp(`^✗ Could not reach ${base.replace(/\./g, "\\.")}: .*ECONNREFUSED`),
    );
  });

  it("names a proxy variable Node is ignoring, never its value", async () => {
    const base = `http://127.0.0.1:${await closedPort()}`;
    const h = apiHarness({
      baseUrl: base,
      env: { HTTPS_PROXY: "http://user:proxy-secret@proxy:3128" },
    });
    await h.run("/api/histories");
    expect(h.err.text).toContain(
      "HTTPS_PROXY is set, but Node ignores it unless NODE_USE_ENV_PROXY=1",
    );
    expect(h.err.text).not.toContain("proxy-secret");
  });

  it("says when the answer stops part way, with exit 69", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/datasets/1/display", {
      body: "x".repeat(200_000),
      truncate: true,
      headers: { "content-type": "text/plain" },
    });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    expect(await h.run("/api/datasets/1/display")).toBe(69);
    expect(h.err.text).toMatch(
      /^✗ The answer to GET \/api\/datasets\/1\/display stopped part way: /,
    );
  });

  it("stops on Ctrl-C with 130", async () => {
    const galaxy = await start();
    galaxy.setRoute("GET", "/api/slow", { hang: true });
    const h = apiHarness({ baseUrl: galaxy.baseUrl });
    const ac = new AbortController();
    const done = h.run("/api/slow", { signal: ac.signal });
    await vi.waitFor(() => {
      expect(galaxy.requestsTo("/api/slow")).toHaveLength(1);
    });
    ac.abort();
    expect(await done).toBe(130);
    expect(h.err.text).toBe("Cancelled.\n");
  });
});

describe("gxy api: refused before anything is sent", () => {
  it("stops on Ctrl-C while it waits for a body on stdin, with 130 and nothing sent", async () => {
    const galaxy = await start();
    const h = apiHarness({ baseUrl: galaxy.baseUrl, stdinOpen: true });
    const ac = new AbortController();
    const done = h.run("/api/histories", { method: "POST", input: "-", signal: ac.signal });
    await vi.waitFor(() => {
      expect(h.stdinReads).toBe(1);
    });
    ac.abort();
    expect(await done).toBe(130);
    expect(h.err.text).toBe("Cancelled.\n");
    expect(h.sent).toEqual([]);
    expect(galaxy.requests).toEqual([]);
  });

  it("does not connect for a bad argument", async () => {
    const h = apiHarness();
    expect(await h.run("/api/x", { method: "FETCH" })).toBe(64);
    expect(h.connects).toBe(0);
    expect(h.sent).toEqual([]);
    expect(h.err.text).toBe(
      '✗ Unknown method "FETCH". Use one of: GET, POST, PUT, PATCH, DELETE.\n',
    );
  });

  it("exits with connect's code when there is no Galaxy or key, sending nothing", async () => {
    const h = apiHarness({ conn: 77 });
    expect(await h.run("/api/x")).toBe(77);
    expect(h.sent).toEqual([]);
  });

  it("refuses a URL for another Galaxy, and reads no input for it", async () => {
    const h = apiHarness({ stdin: "{}" });
    expect(await h.run("https://evil.example/api/x", { method: "POST", input: "-" })).toBe(64);
    expect(h.sent).toEqual([]);
    expect(h.stdinReads).toBe(0);
    expect(h.err.text).toContain("is not under https://galaxy.example.org/api/");
  });

  it("refuses an input file it cannot read, with exit 66", async () => {
    const h = apiHarness();
    expect(await h.run("/api/x", { method: "POST", input: "nope.json" })).toBe(66);
    expect(h.sent).toEqual([]);
    expect(h.err.text).toBe("✗ Cannot read nope.json for --input: ENOENT.\n");
  });
});

describe("gxy api and colour", () => {
  it("colours the mark on a terminal, and only the mark", async () => {
    const h = apiHarness({ env: { CLICOLOR_FORCE: "1" } });
    await h.run("/api/x", { method: "FETCH" });
    expect(h.err.text.startsWith("\u001b[31m✗\u001b[39m Unknown method")).toBe(true);
  });
});
