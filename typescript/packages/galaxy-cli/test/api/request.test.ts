import { describe, expect, it } from "vitest";
import fc from "fast-check";
import {
  apiUrl,
  ApiArgError,
  buildApiRequest,
  parseApiArgs,
  type ApiArgs,
  type Readers,
} from "../../src/api/request";
import { fieldArgs } from "./harness";

const BASE = "https://galaxy.example.org";
const PREFIXED = "https://example.org/galaxy";

/** `parseApiArgs` for a target and fields as a person types them. */
function args(
  target: string,
  opts: { method?: string; fields?: ["-f" | "-F", string][]; input?: string } = {},
): ApiArgs {
  const { rawField, field } = fieldArgs(opts.fields ?? []);
  return parseApiArgs({
    target,
    ...(opts.method === undefined ? {} : { method: opts.method }),
    fields: [...rawField, ...field],
    ...(opts.input === undefined ? {} : { input: opts.input }),
  });
}

/** The error `fn` throws, which must be an `ApiArgError`. */
function refusal(fn: () => unknown): ApiArgError {
  try {
    fn();
  } catch (e) {
    expect(e).toBeInstanceOf(ApiArgError);
    return e as ApiArgError;
  }
  throw new Error("expected a refusal");
}

async function refusalOf(p: Promise<unknown>): Promise<ApiArgError> {
  const e: unknown = await p.then(
    () => undefined,
    (x: unknown) => x,
  );
  expect(e).toBeInstanceOf(ApiArgError);
  return e as ApiArgError;
}

function readers(files: Record<string, string> = {}, stdin = ""): Readers & { reads: string[] } {
  const reads: string[] = [];
  return {
    reads,
    readFile: async (path) => {
      reads.push(path);
      const f = files[path];
      if (f === undefined) throw Object.assign(new Error("no such file"), { code: "ENOENT" });
      return Buffer.from(f);
    },
    readStdin: async () => {
      reads.push("-");
      return Buffer.from(stdin);
    },
  };
}

describe("parseApiArgs", () => {
  it("defaults to GET, whatever fields are given", () => {
    expect(args("/api/histories").method).toBe("GET");
    // gh api would make this a POST; here only -X changes Galaxy.
    expect(args("/api/histories", { fields: [["-f", "name=x"]] }).method).toBe("GET");
  });

  it("takes the method in any case", () => {
    expect(args("/api/x", { method: "delete" }).method).toBe("DELETE");
    expect(args("/api/x", { method: "Patch" }).method).toBe("PATCH");
  });

  it("refuses a method Galaxy does not use, with exit 64, naming the ones it does", () => {
    const e = refusal(() => args("/api/x", { method: "DELTE" }));
    expect(e.exitCode).toBe(64);
    expect(e.message).toBe('Unknown method "DELTE". Use one of: GET, POST, PUT, PATCH, DELETE.');
  });

  it("does not echo control characters from a method it refuses", () => {
    expect(refusal(() => args("/api/x", { method: "GET\u001b[2J" })).message).not.toContain(
      "\u001b",
    );
  });

  it("refuses an empty path", () => {
    expect(refusal(() => args("  ")).message).toContain("Give the API path");
  });

  it.each(["name", "=value", ""])("refuses -f %j, which is not key=value", (text) => {
    const e = refusal(() => args("/api/x", { fields: [["-f", text]] }));
    expect(e.exitCode).toBe(64);
    expect(e.message).toContain("-f takes key=value");
  });

  it("names -F when it is the -F that is malformed", () => {
    expect(refusal(() => args("/api/x", { fields: [["-F", "n"]] })).message).toContain(
      "-F takes key=value",
    );
  });

  it("splits a field at its first =, so a value can hold one", () => {
    expect(args("/api/x", { fields: [["-f", "q=a=b"]] }).fields).toEqual([
      { name: "q", value: "a=b", typed: false },
    ]);
  });

  it("keeps -f and -F in the order they were typed", () => {
    const parsed = args("/api/x", {
      fields: [
        ["-f", "q=name"],
        ["-F", "qv=1"],
        ["-f", "q=deleted"],
        ["-F", "qv=false"],
      ],
    });
    expect(parsed.fields.map((f) => `${f.name}=${f.value}`)).toEqual([
      "q=name",
      "qv=1",
      "q=deleted",
      "qv=false",
    ]);
  });

  // Galaxy 26.1 answers HEAD with 404 on every route, /api/version included, so it would only
  // ever say "not found".
  it.each(["HEAD", "head"])("refuses -X %s, saying Galaxy does not answer it", (method) => {
    const e = refusal(() => args("/api/version", { method }));
    expect(e.exitCode).toBe(64);
    expect(e.message).toBe(
      "Galaxy's API does not answer HEAD: it gives 404 for every route. Use GET.",
    );
  });

  it.each(["GET"])("refuses --input with %s, which cannot carry a body", (method) => {
    const e = refusal(() => args("/api/x", { method, input: "body.json" }));
    expect(e.exitCode).toBe(64);
    expect(e.message).toContain(`which ${method} cannot have`);
    expect(e.message).toContain("-X");
  });

  it("refuses --input with no -X rather than guessing POST", () => {
    expect(refusal(() => args("/api/x", { input: "-" })).message).toContain("GET cannot have");
  });

  it("refuses reading stdin twice", () => {
    expect(
      refusal(() => args("/api/x", { method: "POST", input: "-", fields: [["-F", "a=@-"]] }))
        .message,
    ).toContain("Only one value can be read from stdin");
    expect(
      refusal(() =>
        args("/api/x", {
          method: "POST",
          fields: [
            ["-F", "a=@-"],
            ["-F", "b=@-"],
          ],
        }),
      ).message,
    ).toContain("Only one value");
  });

  it("does not count -f key=@- as stdin: -f is text", () => {
    expect(
      args("/api/x", { method: "POST", input: "-", fields: [["-f", "a=@-"]] }).fields,
    ).toHaveLength(1);
  });
});

/** `apiUrl`, or undefined when it refuses; anything but an `ApiArgError` escaping fails the test. */
const attempt = (base: string, target: string): URL | undefined => {
  try {
    return apiUrl(base, target);
  } catch (e) {
    if (!(e instanceof ApiArgError)) throw e;
    return undefined;
  }
};

describe("apiUrl", () => {
  it.each([
    ["histories", "/api/histories"],
    ["/histories", "/api/histories"],
    ["api/histories", "/api/histories"],
    ["/api/histories", "/api/histories"],
    ["///api/histories", "/api/histories"],
    ["api", "/api"],
    ["/api/", "/api/"],
    // Only `api` as a whole segment is the API root.
    ["apis/x", "/api/apis/x"],
    ["api?x=1", "/api"],
  ])("puts %j under the Galaxy's /api/", (target, path) => {
    expect(apiUrl(BASE, target).pathname).toBe(path);
    expect(apiUrl(BASE, target).origin).toBe(BASE);
  });

  it("keeps the Galaxy's path prefix, with or without a trailing slash", () => {
    expect(apiUrl(PREFIXED, "/api/histories").href).toBe(`${PREFIXED}/api/histories`);
    expect(apiUrl(`${PREFIXED}/`, "histories").href).toBe(`${PREFIXED}/api/histories`);
  });

  it("keeps a query given in the path, and drops a fragment", () => {
    const url = apiUrl(BASE, "/api/histories?limit=5&q=name#top");
    expect(url.search).toBe("?limit=5&q=name");
    expect(url.hash).toBe("");
  });

  it("takes a whole URL under the Galaxy's /api/, as one copied from a browser", () => {
    expect(apiUrl(PREFIXED, `${PREFIXED}/api/histories?limit=1`).href).toBe(
      `${PREFIXED}/api/histories?limit=1`,
    );
  });

  it.each([
    ["another origin", "https://evil.example/api/histories"],
    ["another port", "https://galaxy.example.org:8443/api/histories"],
    ["plain http", "http://galaxy.example.org/api/histories"],
    ["the Galaxy, outside /api/", "https://galaxy.example.org/histories/list"],
    ["a host that only starts like it", "https://galaxy.example.org.evil.example/api/x"],
  ])("refuses a whole URL for %s, with exit 64", (_what, target) => {
    const e = refusal(() => apiUrl(BASE, target));
    expect(e.exitCode).toBe(64);
    expect(e.message).toContain(`is not under ${BASE}/api/`);
    expect(e.message).toContain("nothing was sent");
  });

  it("refuses a URL on the same host but outside the prefix", () => {
    expect(refusal(() => apiUrl(PREFIXED, "https://example.org/api/histories")).message).toContain(
      `is not under ${PREFIXED}/api/`,
    );
    expect(refusal(() => apiUrl(PREFIXED, "https://example.org/galaxyx/api/h")).message).toContain(
      "is not under",
    );
  });

  it("shows a refused URL without its query", () => {
    const e = refusal(() => apiUrl(BASE, "https://evil.example/api/x?token=secret-in-query"));
    expect(e.message).not.toContain("secret-in-query");
  });

  it.each([
    "../admin",
    "/api/../../admin",
    "api/%2e%2e/%2e%2e/x",
    "..\\..\\x",
    "/api/..",
    "%2e%2e/x",
  ])("refuses %j, which climbs out of /api/", (target) => {
    const e = refusal(() => apiUrl(PREFIXED, target));
    expect(e.message).toContain(`leads outside ${PREFIXED}/api/`);
  });

  // A proxy that decodes %2F (or %5C) and then resolves `..` would send these to another
  // application on the same host. Found by an independent review of the first version.
  it.each([
    ["api/..%2Fx", BASE],
    ["api/%2e%2e%2fx", BASE],
    ["api/..%5Cx", BASE],
    ["..%2F..%2Fother/x", PREFIXED],
    ["/api/histories/..%2F..%2F..%2Fother", PREFIXED],
  ])("refuses %j, which climbs out of /api/ once a proxy decodes the slash", (target, base) => {
    expect(refusal(() => apiUrl(base, target)).message).toContain("leads outside");
  });

  it("still takes an encoded slash that stays inside /api/, as a Galaxy tool id has", () => {
    const id = "toolshed.g2.bx.psu.edu%2Frepos%2Fdevteam%2Ffastqc%2Ffastqc%2F0.74%2Bgalaxy1";
    expect(apiUrl(BASE, `/api/tools/${id}`).pathname).toBe(`/api/tools/${id}`);
  });

  it.each([
    "127.0.0.1:8080",
    "galaxy.example.org",
    "user:secret-pass@galaxy.example.org",
    "ftp://galaxy.example.org",
  ])("refuses the Galaxy address %j, which is not an http(s) URL, without repeating it", (base) => {
    const e = refusal(() => apiUrl(base, "/api/histories"));
    expect(e.exitCode).toBe(64);
    expect(e.message).toContain("needs http:// or https:// in front");
    expect(e.message).not.toContain("secret-pass");
  });

  it("allows .. that stays inside /api/", () => {
    expect(apiUrl(BASE, "/api/histories/../datasets").pathname).toBe("/api/datasets");
  });

  it("refuses a URL with a user name or password in it", () => {
    expect(refusal(() => apiUrl(BASE, "https://u:p@galaxy.example.org/api/x")).message).toContain(
      "user name or password",
    );
  });

  it("refuses a target with a scheme that is not a URL", () => {
    expect(refusal(() => apiUrl(BASE, "http://[::1")).message).toContain("is not a URL");
  });

  // Whatever is typed, the key can only go to the Galaxy's own API. This is the property every
  // case above is an instance of.
  it("never returns a URL outside the Galaxy's /api/", () => {
    const segment = fc.oneof(
      fc.constantFrom(
        "..",
        ".",
        "%2e%2e",
        "%2E.",
        "api",
        "",
        "\\..",
        "x",
        "?",
        "#",
        "@",
        ":",
        "..%2F..",
        "%2f",
        "%5C..",
      ),
      fc.string({ maxLength: 6 }),
    );
    const target = fc.oneof(
      fc.array(segment, { maxLength: 6 }).map((parts) => parts.join("/")),
      fc.webUrl(),
      fc.string(),
    );
    fc.assert(
      fc.property(fc.constantFrom(BASE, PREFIXED, `${PREFIXED}/`), target, (base, t) => {
        const url = attempt(base, t);
        if (url === undefined) return;
        const b = new URL(base);
        const root = `${b.pathname.replace(/\/+$/, "")}/api`;
        expect(url.origin).toBe(b.origin);
        expect(url.pathname === root || url.pathname.startsWith(`${root}/`)).toBe(true);
        expect(url.username + url.password).toBe("");
        // Read as a proxy that decodes an encoded slash would read it, too.
        const decoded = new URL(`${b.origin}${url.pathname.replace(/%2f|%5c/gi, "/")}`).pathname;
        expect(decoded === root || decoded.startsWith(`${root}/`)).toBe(true);
      }),
      { numRuns: 2000 },
    );
  });
});

describe("buildApiRequest", () => {
  it("puts GET fields in the query string, repeats and all, in order", async () => {
    const req = await buildApiRequest(
      args("/api/histories?limit=5", {
        fields: [
          ["-f", "q=name"],
          ["-f", "qv=rna seq"],
          ["-f", "q=deleted"],
          ["-F", "qv=false"],
        ],
      }),
      BASE,
      readers(),
    );
    expect(req.method).toBe("GET");
    expect(req.body).toBeUndefined();
    expect(req.url.search).toBe("?limit=5&q=name&qv=rna+seq&q=deleted&qv=false");
  });

  it("writes -F values in a query string as their JSON, and text as it is", async () => {
    const req = await buildApiRequest(
      args("/api/x", {
        fields: [
          ["-F", "n=5"],
          ["-F", "z=null"],
          ["-F", 'ids=["a","b"]'],
          ["-F", "word=plain"],
        ],
      }),
      BASE,
      readers(),
    );
    expect([...req.url.searchParams]).toEqual([
      ["n", "5"],
      ["z", "null"],
      ["ids", '["a","b"]'],
      ["word", "plain"],
    ]);
  });

  it("keeps a query given in the path of a write, with the fields in the body", async () => {
    const req = await buildApiRequest(
      args("/api/histories/1?view=summary", { method: "PUT", fields: [["-f", "name=x"]] }),
      BASE,
      readers(),
    );
    expect(req.url.search).toBe("?view=summary");
    expect(JSON.parse(String(req.body))).toEqual({ name: "x" });
  });

  it("makes a JSON body of the fields for POST, PUT, PATCH and DELETE", async () => {
    for (const method of ["POST", "PUT", "PATCH", "DELETE"]) {
      const req = await buildApiRequest(
        args("/api/histories", {
          method,
          fields: [
            ["-f", "name=RNA-seq"],
            ["-f", "count=5"],
            ["-F", "n=5"],
            ["-F", "big=1e5"],
            ["-F", "purge=true"],
            ["-F", "none=null"],
            ["-F", 'tags=["a","b"]'],
            ["-F", 'meta={"k":1}'],
            ["-F", "word=plain"],
            ["-F", 'quoted="5"'],
          ],
        }),
        BASE,
        readers(),
      );
      expect(req.contentType).toBe("application/json");
      expect(req.url.search).toBe("");
      expect(JSON.parse(String(req.body))).toEqual({
        name: "RNA-seq",
        count: "5",
        n: 5,
        big: 100000,
        purge: true,
        none: null,
        tags: ["a", "b"],
        meta: { k: 1 },
        word: "plain",
        quoted: "5",
      });
    }
  });

  it("sends an empty value as an empty string, from -f and from -F", async () => {
    const get = await buildApiRequest(args("/api/x", { fields: [["-f", "a="]] }), BASE, readers());
    expect(get.url.search).toBe("?a=");
    const post = await buildApiRequest(
      args("/api/x", {
        method: "POST",
        fields: [
          ["-f", "a="],
          ["-F", "b="],
        ],
      }),
      BASE,
      readers(),
    );
    expect(JSON.parse(String(post.body))).toEqual({ a: "", b: "" });
  });

  it("sends no body for a write with no fields", async () => {
    const req = await buildApiRequest(args("/api/x", { method: "POST" }), BASE, readers());
    expect(req.body).toBeUndefined();
    expect(req.contentType).toBeUndefined();
  });

  it("refuses a name given twice in a JSON body, and says how to send a list", async () => {
    const e = await refusalOf(
      buildApiRequest(
        args("/api/x", {
          method: "POST",
          fields: [
            ["-f", "ids=a"],
            ["-f", "ids=b"],
          ],
        }),
        BASE,
        readers(),
      ),
    );
    expect(e.exitCode).toBe(64);
    expect(e.message).toBe(
      `ids was given twice. A JSON body has one value per name: for a list, pass -F 'ids=["a","b"]'.`,
    );
  });

  it("sends a field called __proto__ as a member, not as the body's prototype", async () => {
    const req = await buildApiRequest(
      args("/api/x", { method: "POST", fields: [["-F", '__proto__={"polluted":true}']] }),
      BASE,
      readers(),
    );
    expect(String(req.body)).toBe('{"__proto__":{"polluted":true}}');
    expect(({} as { polluted?: unknown }).polluted).toBeUndefined();
  });

  it("reads -F key=@file as JSON, or as text when it is not JSON", async () => {
    const r = readers({ "inputs.json": '{"a": [1, 2]}\n', "notes.txt": "hello\n" });
    const req = await buildApiRequest(
      args("/api/x", {
        method: "POST",
        fields: [
          ["-F", "inputs=@inputs.json"],
          ["-F", "notes=@notes.txt"],
        ],
      }),
      BASE,
      r,
    );
    expect(JSON.parse(String(req.body))).toEqual({ inputs: { a: [1, 2] }, notes: "hello\n" });
    expect(r.reads).toEqual(["inputs.json", "notes.txt"]);
  });

  it("reads -F key=@- from stdin", async () => {
    const req = await buildApiRequest(
      args("/api/x", { method: "PUT", fields: [["-F", "inputs=@-"]] }),
      BASE,
      readers({}, '{"from": "stdin"}'),
    );
    expect(JSON.parse(String(req.body))).toEqual({ inputs: { from: "stdin" } });
  });

  it("sends -f key=@file as the text, reading nothing", async () => {
    const r = readers();
    const req = await buildApiRequest(
      args("/api/x", { method: "POST", fields: [["-f", "at=@home"]] }),
      BASE,
      r,
    );
    expect(JSON.parse(String(req.body))).toEqual({ at: "@home" });
    expect(r.reads).toEqual([]);
  });

  it("sends --input as it is, as JSON, with the fields in the query string", async () => {
    const r = readers({ "body.json": '{"name": "x"}' });
    const req = await buildApiRequest(
      args("/api/histories/1", {
        method: "PUT",
        input: "body.json",
        fields: [["-f", "view=summary"]],
      }),
      BASE,
      r,
    );
    expect(Buffer.from(req.body as Uint8Array).toString()).toBe('{"name": "x"}');
    expect(req.contentType).toBe("application/json");
    expect(req.url.search).toBe("?view=summary");
  });

  it("reads --input - from stdin", async () => {
    const req = await buildApiRequest(
      args("/api/x", { method: "POST", input: "-" }),
      BASE,
      readers({}, "{}"),
    );
    expect(Buffer.from(req.body as Uint8Array).toString()).toBe("{}");
  });

  it("says which file could not be read and why, with exit 66", async () => {
    const e = await refusalOf(
      buildApiRequest(args("/api/x", { method: "POST", input: "missing.json" }), BASE, readers()),
    );
    expect(e.exitCode).toBe(66);
    expect(e.message).toBe("Cannot read missing.json for --input: ENOENT.");
    const f = await refusalOf(
      buildApiRequest(
        args("/api/x", { method: "POST", fields: [["-F", "inputs=@gone.json"]] }),
        BASE,
        readers(),
      ),
    );
    expect(f.message).toBe("Cannot read gone.json for -F inputs: ENOENT.");
  });

  it("checks the URL before reading any file", async () => {
    const r = readers({ "body.json": "{}" });
    await refusalOf(buildApiRequest(args("../x", { method: "POST", input: "body.json" }), BASE, r));
    expect(r.reads).toEqual([]);
  });
});
