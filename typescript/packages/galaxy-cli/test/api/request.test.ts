import { describe, expect, it } from "vitest";
import fc from "fast-check";
import {
  apiUrl,
  ApiArgError,
  buildApiRequest,
  parseApiArgs,
  touchesApiKey,
  type ApiArgs,
  type Readers,
} from "../../src/api/request";
import { fieldArgs } from "./harness";

const BASE = "https://galaxy.example.org";
const PREFIXED = "https://example.org/galaxy";

/** `parseApiArgs` for a target and fields as a person types them. */
function args(
  target: string,
  opts: { method?: string; fields?: ["-f" | "-F", string][] } = {},
): ApiArgs {
  const { rawField, field } = fieldArgs(opts.fields ?? []);
  return parseApiArgs({
    target,
    ...(opts.method === undefined ? {} : { method: opts.method }),
    fields: [...rawField, ...field],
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
  it.each(["GET", "get"])("takes -X %s, the one method it sends", (method) => {
    expect(args("/api/histories", { method }).target).toBe("/api/histories");
  });

  // Reads only, for now: a raw write waits for a design that keeps it off an agent's easy path.
  it.each(["POST", "put", "PATCH", "DELETE", "HEAD", "DELTE"])(
    "refuses -X %s with exit 64, saying it only reads and what to use instead",
    (method) => {
      const e = refusal(() => args("/api/histories", { method }));
      expect(e.exitCode).toBe(64);
      expect(e.message).toBe(
        `api only reads for now, so -X ${method} is refused and nothing was sent. To change something in Galaxy, use the operation that does it (--help lists them).`,
      );
    },
  );

  it("does not echo control characters from a method it refuses", () => {
    expect(refusal(() => args("/api/x", { method: "POST\u001b[2J" })).message).not.toContain(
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

  it("refuses reading stdin twice", () => {
    expect(
      refusal(() =>
        args("/api/x", {
          fields: [
            ["-F", "a=@-"],
            ["-F", "b=@-"],
          ],
        }),
      ).message,
    ).toBe("Only one value can be read from stdin (-F key=@-).");
  });

  it("does not count -f key=@- as stdin: -f is text", () => {
    expect(
      args("/api/x", {
        fields: [
          ["-F", "a=@-"],
          ["-f", "b=@-"],
        ],
      }).fields,
    ).toHaveLength(2);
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
    // Encoded twice, for two proxies, or one that decodes twice.
    ["..%252F..%252Fother", BASE],
    ["api/%252e%252e%252fx", BASE],
    ["api/..%255Cx", BASE],
    // Decoded twice this stays under /api/, but decoded once it does not.
    ["/api/a%252Fb%2F..%2F..%2Fother", BASE],
    [`${BASE}/api/..%252Fx`, BASE],
  ])("refuses %j, which can climb out of /api/ once a proxy decodes it", (target, base) => {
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

  // They print the key (into an agent's transcript), replace it or delete it. Galaxy decodes the
  // path before routing, and a proxy may decode it again, so every spelling is refused.
  it.each([
    ["/api/users/current/api_key", BASE],
    ["users/f2db41e1fa331b3e/api_key", BASE],
    ["/api/users/current/api_key/detailed", BASE],
    ["/api/users/current/api_key/", BASE],
    ["/api/users/current/api_key?x=1", BASE],
    ["/api/users/current/API_KEY", BASE],
    ["/api/users/current/api%5Fkey", BASE],
    ["/api/users/current/api%5fkey", BASE],
    ["/api/users/current/%61pi_key", BASE],
    ["/api/users/current/api%255Fkey", BASE],
    ["/api/users/current/x%2F..%2Fapi_key", BASE],
    ["/api/users/current/x%5C..%5Capi_key", BASE],
    ["/api/users/current%2Fapi_key", BASE],
    ["/api/users/current/api_key", PREFIXED],
    [`${BASE}/api/users/current/api_key`, BASE],
  ])("refuses %j, one of Galaxy's api_key routes, with exit 64", (target, base) => {
    const e = refusal(() => apiUrl(base, target));
    expect(e.exitCode).toBe(64);
    expect(e.message).toBe(
      "api does not call Galaxy's api_key routes, which print, replace or delete your API key, so nothing was sent. Manage keys in Galaxy's user preferences.",
    );
  });

  it.each(["/api/users/current", "/api/users/current/api_keys", "/api/histories?q=api_key"])(
    "still takes %j, which is not an api_key route",
    (target) => {
      expect(attempt(BASE, target)).toBeDefined();
    },
  );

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
        "..%252F..",
        "%252e%252e%2f",
        "a%252Fb%2F..",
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
        // And as two proxies would read it, each decoding slashes, backslashes and dots, and then
        // resolving `..`.
        let seen = url.pathname;
        for (let hop = 0; hop < 2; hop++) {
          const path = seen
            .replace(/%2f|%5c/gi, "/")
            .replace(/%2e/gi, ".")
            .replace(/%25/g, "%");
          seen = new URL(`${b.origin}${path}`).pathname;
          expect(seen === root || seen.startsWith(`${root}/`)).toBe(true);
        }
        expect(touchesApiKey(url.pathname)).toBe(false);
      }),
      { numRuns: 2000 },
    );
  });

  // Whatever spelling reaches `/api/users/<id>/api_key` once decoded, it is refused.
  it("refuses every spelling of an api_key route it is given", () => {
    const encode = (c: string) => `%${c.charCodeAt(0).toString(16).padStart(2, "0")}`;
    const spelling = fc
      .array(fc.tuple(fc.boolean(), fc.boolean(), fc.boolean()), {
        minLength: 7,
        maxLength: 7,
      })
      .map((flags) =>
        Array.from({ length: 7 }, (_, i) => "api_key".charAt(i))
          .map((c, i) => {
            const [enc, twice, upper] = flags[i] ?? [false, false, false];
            const ch = upper ? c.toUpperCase() : c;
            if (!enc) return ch;
            const once = encode(ch);
            return twice ? once.replace("%", "%25") : once;
          })
          .join(""),
      );
    fc.assert(
      fc.property(spelling, fc.constantFrom("", "/", "/detailed"), (key, tail) => {
        expect(attempt(BASE, `/api/users/current/${key}${tail}`)).toBeUndefined();
      }),
      { numRuns: 500 },
    );
  });
});

describe("buildApiRequest", () => {
  it("puts the fields in the query string, repeats and all, in order", async () => {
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
    expect(req.url.search).toBe("?limit=5&q=name&qv=rna+seq&q=deleted&qv=false");
  });

  it("writes -F values in the query string as their JSON, and text as it is", async () => {
    const req = await buildApiRequest(
      args("/api/x", {
        fields: [
          ["-F", "n=5"],
          ["-F", "z=null"],
          ["-F", 'ids=["a","b"]'],
          ["-F", 'meta={ "k": 1 }'],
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
      ["meta", '{"k":1}'],
      ["word", "plain"],
    ]);
  });

  it("sends an empty value as an empty parameter, from -f and from -F", async () => {
    const req = await buildApiRequest(
      args("/api/x", {
        fields: [
          ["-f", "a="],
          ["-F", "b="],
        ],
      }),
      BASE,
      readers(),
    );
    expect(req.url.search).toBe("?a=&b=");
  });

  it("reads -F key=@file as JSON, or as text when it is not JSON", async () => {
    const r = readers({ "ids.json": '["a", "b"]\n', "notes.txt": "hello\n" });
    const req = await buildApiRequest(
      args("/api/x", {
        fields: [
          ["-F", "ids=@ids.json"],
          ["-F", "notes=@notes.txt"],
        ],
      }),
      BASE,
      r,
    );
    expect([...req.url.searchParams]).toEqual([
      ["ids", '["a","b"]'],
      ["notes", "hello\n"],
    ]);
    expect(r.reads).toEqual(["ids.json", "notes.txt"]);
  });

  it("reads -F key=@- from stdin", async () => {
    const req = await buildApiRequest(
      args("/api/x", { fields: [["-F", "q=@-"]] }),
      BASE,
      readers({}, "name"),
    );
    expect(req.url.searchParams.get("q")).toBe("name");
  });

  it("sends -f key=@file as the text, reading nothing", async () => {
    const r = readers();
    const req = await buildApiRequest(args("/api/x", { fields: [["-f", "at=@home"]] }), BASE, r);
    expect(req.url.searchParams.get("at")).toBe("@home");
    expect(r.reads).toEqual([]);
  });

  it("says which file could not be read and why, with exit 66", async () => {
    const e = await refusalOf(
      buildApiRequest(args("/api/x", { fields: [["-F", "inputs=@gone.json"]] }), BASE, readers()),
    );
    expect(e.exitCode).toBe(66);
    expect(e.message).toBe("Cannot read gone.json for -F inputs: ENOENT.");
  });

  it("checks the URL before reading any file", async () => {
    const r = readers({ "ids.json": "[]" });
    await refusalOf(buildApiRequest(args("../x", { fields: [["-F", "ids=@ids.json"]] }), BASE, r));
    await refusalOf(
      buildApiRequest(
        args("/api/users/current/api_key", { fields: [["-F", "ids=@ids.json"]] }),
        BASE,
        r,
      ),
    );
    expect(r.reads).toEqual([]);
  });
});
