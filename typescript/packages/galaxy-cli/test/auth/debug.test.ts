/**
 * `GXY_DEBUG` in isolation: the scrubber's rules, the line format, and each wrapper's lines.
 * That no scenario of the whole CLI can print a secret is debug-secrets.test.ts.
 */
import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  Scrubber,
  createDebug,
  debugFetch,
  debugKeyring,
  debugSetting,
  debugStore,
  debugWhoami,
  describeEnvironment,
  describeError,
  describeUrl,
  noDebug,
  pollOutcome,
} from "../../src/auth/debug";
import { KeyringStore, type KeyringBackend } from "../../src/auth/keyring-store";
import { FileStore } from "../../src/auth/file-store";
import { CombinedStore } from "../../src/auth/store";
import { AuthError, type AuthDeps } from "../../src/auth/types";
import { canRedraw } from "../../src/auth/status-line";
import { FakeKeyring, FakeStore, fakeLogin, useTempDir, HOST } from "./harness";
import { join } from "node:path";

/** A debug log that writes to a string, on a clock that moves only when told. */
function logger(setting: string | null = "1") {
  let now = 1000;
  const lines: string[] = [];
  const debug = createDebug(
    setting === null ? {} : { GXY_DEBUG: setting },
    {
      write: (s) => void lines.push(s),
    },
    () => now,
  );
  return { debug, lines, tick: (ms: number) => void (now += ms), text: () => lines.join("") };
}

const SECRET = "s3cr3t-Tok3n/with+chars=0123456789";

describe("GXY_DEBUG as a setting", () => {
  it.each([
    [null, "off"],
    ["", "off"],
    ["0", "off"],
    ["false", "off"],
    ["FALSE", "off"],
    ["1", "on"],
    ["true", "on"],
    ["yes", "on"],
    ["api", "on-api"],
    ["API", "on-api"],
  ])("%j is %s", (value, expected) => {
    const l = logger(value);
    const got = debugSetting(value ?? undefined);
    expect(got === "api" ? "on-api" : got).toBe(expected);
    expect(l.debug.enabled).toBe(expected !== "off");
    expect(l.debug.api).toBe(expected === "on-api");
  });

  it("is noDebug when off, and writes nothing, even for a secret or an error", () => {
    const l = logger("0");
    expect(l.debug).toBe(noDebug);
    l.debug.register(SECRET);
    l.debug.log("x", SECRET);
    l.debug.error(new Error(SECRET));
    l.debug.begin("x", "y")("z");
    expect(l.lines).toEqual([]);
  });
});

describe("a debug line", () => {
  it("is `[debug +Nms] topic: message`, with the milliseconds since the command began", () => {
    const l = logger();
    l.tick(123);
    l.debug.log("http", "GET https://x.example/api/version");
    l.tick(877);
    l.debug.log("oauth", "polling");
    expect(l.lines).toEqual([
      "[debug +123ms] http: GET https://x.example/api/version\n",
      "[debug +1000ms] oauth: polling\n",
    ]);
  });

  it("is one line, whatever the message holds (a server's text cannot add lines or move the cursor)", () => {
    const l = logger();
    l.debug.log("http", "a\nb\r[debug +0ms] forged\u001b[2J‮");
    expect(l.lines).toHaveLength(1);
    expect(l.text()).toBe("[debug +0ms] http: ab[debug +0ms] forged[2J\n");
  });

  it("times an operation with begin()", () => {
    const l = logger();
    const end = l.debug.begin("keyring", "get");
    l.tick(42);
    end("entry found");
    expect(l.text()).toBe("[debug +42ms] keyring: get -> entry found (42 ms)\n");
  });

  it("is not broken by a stderr that throws", () => {
    const debug = createDebug(
      { GXY_DEBUG: "1" },
      {
        write: () => {
          throw new Error("EPIPE");
        },
      },
    );
    expect(() => {
      debug.log("x", "y");
    }).not.toThrow();
  });
});

describe("the scrubber", () => {
  const scrub = (secret: string, text: string) => {
    const s = new Scrubber();
    s.add(secret);
    return s.mask(text);
  };

  it("masks a registered secret wherever it is, as many times as it is", () => {
    expect(scrub(SECRET, `a ${SECRET} b ${SECRET}${SECRET}`)).toBe("a [masked] b [masked][masked]");
  });

  it("masks nothing before the secret is registered, and everything after", () => {
    const s = new Scrubber();
    expect(s.mask(SECRET)).toBe(SECRET);
    s.add(SECRET);
    expect(s.mask(SECRET)).toBe("[masked]");
  });

  it("masks its URL-encoded, form-encoded and JSON-escaped forms", () => {
    const secret = 'pa ss/wo+rd"with\\odd&chars=1';
    const forms = [
      encodeURIComponent(secret),
      encodeURI(secret),
      new URLSearchParams({ k: secret }).toString().slice(2),
      JSON.stringify(secret).slice(1, -1),
    ];
    for (const form of forms) expect(scrub(secret, `x ${form} y`)).toBe("x [masked] y");
  });

  it("masks its base64 and base64url forms wherever it sits in the encoded text", () => {
    // The same secret at the three alignments of base64's three-byte groups, in the middle of other data.
    for (const pad of ["", "x", "xy"]) {
      const text = Buffer.from(`${pad}${SECRET}-and-more`).toString("base64");
      expect(scrub(SECRET, text), `pad ${JSON.stringify(pad)}`).not.toContain(
        Buffer.from(SECRET).toString("base64").slice(4, 30),
      );
      const url = Buffer.from(`${pad}${SECRET}-and-more`).toString("base64url");
      expect(scrub(SECRET, url), `url pad ${JSON.stringify(pad)}`).toContain("[masked]");
    }
    // A Basic credential: `user:secret`.
    const basic = Buffer.from(`alice:${SECRET}`).toString("base64");
    expect(scrub(SECRET, `Authorization: ${basic}`)).not.toContain(basic.slice(8, 30));
  });

  it("masks the head and the tail of a long secret, so a shortened one does not slip through", () => {
    const long = "abcdefgh-the-middle-part-of-the-token-ijklmnop";
    expect(scrub(long, `head ${long.slice(0, 8)}`)).toBe("head [masked]");
    expect(scrub(long, `tail ${long.slice(-8)}`)).toBe("tail [masked]");
    // Not a fragment: one character short of the head is left alone, because every word would otherwise match something.
    expect(scrub(long, `near ${long.slice(0, 7)}`)).toBe(`near ${long.slice(0, 7)}`);
  });

  it("masks a secret that was assembled from two log fields", () => {
    // The scrub runs on the finished line, so a secret split across the fields that made it is still one string.
    const l = logger();
    l.debug.register(SECRET);
    const [a, b] = [SECRET.slice(0, 11), SECRET.slice(11)];
    l.debug.log("x", `${a}${b}`);
    l.debug.log("x", `${a}${[b].join("")} and ${[a, b].join("")}`);
    expect(l.text()).not.toContain(SECRET);
    expect(l.text()).not.toContain(a);
  });

  it("leaves a secret split by other text alone, which is the limit of matching strings", () => {
    const l = logger();
    l.debug.register("0123456789abcdef-the-secret");
    l.debug.log("x", "0123456789abcdef-the [x] secret");
    // The head (first 8 characters) is masked all the same.
    expect(l.text()).toBe("[debug +0ms] x: [masked]89abcdef-the [x] secret\n");
  });

  it("ignores values too short to be a secret, so a word is not masked everywhere", () => {
    expect(scrub("abc", "abc abc")).toBe("abc abc");
    expect(scrub("", "x")).toBe("x");
    expect(new Scrubber().mask("x")).toBe("x");
  });

  it("masks anything shaped like a Galaxy API key, registered or not", () => {
    const key = "0123456789abcdef0123456789abcdef";
    expect(new Scrubber().mask(`key ${key}.`)).toBe("key [masked].");
    expect(new Scrubber().mask(`KEY ${key.toUpperCase()}`)).toBe("KEY [masked]");
    expect(new Scrubber().mask(`longer ${key}${key}`)).toBe("longer [masked]");
    // Embedded: no word boundary is needed to leak one.
    expect(new Scrubber().mask(`id=${key}x`)).toBe("id=[masked]x");
    // 31 digits is not one.
    expect(new Scrubber().mask(key.slice(1))).toBe(key.slice(1));
  });

  it("masks Bearer and Basic credentials and JWTs, whatever they hold", () => {
    const s = new Scrubber();
    expect(s.mask("authorization: Bearer abc.def-123")).toBe("authorization: Bearer [masked]");
    expect(s.mask("authorization: bearer   xyz")).toBe("authorization: bearer [masked]");
    expect(s.mask("authorization: Basic dXNlcjpwYXNz")).toBe("authorization: Basic [masked]");
    expect(s.mask("Some basic checks, and Basic auth failed")).toBe(
      "Some basic checks, and Basic auth failed",
    );
    expect(s.mask("id_token eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.sig")).toBe("id_token [masked]");
  });

  it("never prints a registered secret, in any form, whatever surrounds it (property)", () => {
    const token = fc.stringMatching(/^[\w+/=.~-]{12,48}$/);
    const text = fc.string({ maxLength: 20 });
    fc.assert(
      fc.property(token, text, text, (secret, before, after) => {
        const forms = [
          secret,
          encodeURIComponent(secret),
          JSON.stringify(secret).slice(1, -1),
          Buffer.from(secret).toString("base64url"),
        ];
        for (const form of forms) {
          const out = scrub(secret, `${before}${form}${after}`);
          expect(out).not.toContain(secret);
          expect(out).not.toContain(form);
        }
      }),
      { seed: 20260707, numRuns: 300 },
    );
  });
});

describe("describeUrl", () => {
  it("drops the query, the fragment and the credentials, and marks a query", () => {
    expect(describeUrl("https://alice:pw@galaxy.example/galaxy/oauth/token?code=abc#frag")).toBe(
      "https://galaxy.example/galaxy/oauth/token?[query stripped]",
    );
    expect(describeUrl(new URL("http://127.0.0.1:8080/api/version"))).toBe(
      "http://127.0.0.1:8080/api/version",
    );
    expect(describeUrl(new Request("https://g.example/x?y=1"))).toBe(
      "https://g.example/x?[query stripped]",
    );
    expect(describeUrl("not a url")).toBe("(unparseable URL)");
  });
});

describe("describeError and pollOutcome", () => {
  it("name the classes, codes and kind down the chain, and never a message", () => {
    const root = Object.assign(new Error(`connect ECONNREFUSED ${SECRET}`), {
      code: "ECONNREFUSED",
    });
    const e = new AuthError("network", `could not reach ${SECRET}`, {
      cause: new TypeError(`fetch failed ${SECRET}`, { cause: root }),
    });
    const text = describeError(e);
    expect(text).toBe("AuthError kind=network <- TypeError <- Error code=ECONNREFUSED");
    expect(text).not.toContain(SECRET);
    expect(describeError("a string")).toBe("string");
  });

  it("show the OAuth error code a poll got, only when it looks like one", () => {
    expect(pollOutcome({ error: "authorization_pending", response: { status: 400 } })).toBe(
      "error=authorization_pending (HTTP 400)",
    );
    expect(pollOutcome({ error: "slow_down" })).toBe("error=slow_down");
    expect(pollOutcome({ error: `bad error with spaces ${SECRET}` })).toBe("error=(unrecognised)");
    expect(pollOutcome({ cause: { status: 503 } })).toBe("HTTP 503");
    expect(pollOutcome(new TypeError("fetch failed"))).toBe("TypeError");
  });
});

describe("describeEnvironment", () => {
  it("names the settings that are set and never their values", () => {
    const line = describeEnvironment(
      {
        GXY_CONFIG_DIR: "/home/alice/secret-dir",
        HTTPS_PROXY: "http://u:pw@proxy",
        GALAXY_API_KEY: SECRET,
      },
      "1.2.3",
    );
    expect(line).toContain("gxy 1.2.3");
    expect(line).toContain("GXY_CONFIG_DIR, GALAXY_API_KEY, HTTPS_PROXY");
    expect(line).not.toContain("secret-dir");
    expect(line).not.toContain("pw");
    expect(line).not.toContain(SECRET);
  });
});

describe("describeEnvironment's program name", () => {
  it("names the program that was run", () => {
    expect(describeEnvironment({}, "1.2.3", "galaxy-cli")).toContain("galaxy-cli 1.2.3");
    expect(describeEnvironment({}, "1.2.3")).toContain("gxy 1.2.3");
  });
});

describe("debugWhoami", () => {
  it("passes every argument on, hooks included", async () => {
    const seen: unknown[][] = [];
    const inner = (async (...args: unknown[]) => {
      seen.push(args);
      return { username: "u" };
    }) as unknown as AuthDeps["whoami"];
    const l = logger();
    const hooks = { onSlowRequest: () => {} };
    const signal = new AbortController().signal;
    await debugWhoami(inner, l.debug)("http://x" as never, "tok_abcdefgh", signal, hooks);
    expect(seen).toEqual([["http://x", "tok_abcdefgh", signal, hooks]]);
  });
});

describe("debugFetch", () => {
  /** A fetch that answers with this, and remembers what it was asked. */
  function stub(res: () => Response | Promise<Response>) {
    const calls: Parameters<typeof fetch>[] = [];
    const impl: typeof fetch = async (input, init) => {
      calls.push([input, init]);
      return res();
    };
    return { impl, calls };
  }

  it("is the same function when debug is off", () => {
    const { impl } = stub(() => new Response());
    expect(debugFetch(impl, noDebug)).toBe(impl);
  });

  it("logs the method, the URL without its query, and the status, time, type and length", async () => {
    const l = logger();
    const { impl } = stub(
      () =>
        new Response("{}", {
          status: 200,
          headers: { "content-type": "application/json", "content-length": "2" },
        }),
    );
    await debugFetch(impl, l.debug)("https://g.example/api/version?key=" + SECRET);
    expect(l.lines).toEqual([
      "[debug +0ms] http: GET https://g.example/api/version?[query stripped]\n",
      "[debug +0ms] http: GET https://g.example/api/version?[query stripped] -> 200, content-type=application/json, content-length=2 (0 ms)\n",
    ]);
    expect(l.text()).not.toContain(SECRET);
  });

  it("names a form's fields and never its values, and masks the values of the secret ones", async () => {
    const l = logger();
    const { impl } = stub(() => new Response("{}", { status: 400 }));
    const body = new URLSearchParams({
      client_id: "galaxy-cli",
      grant_type: "device_code",
      device_code: "the-device-code-value",
      refresh_token: "the-refresh-token-value",
    });
    await debugFetch(impl, l.debug)("https://g.example/oauth/token", { method: "POST", body });
    expect(l.lines[0]).toBe(
      `[debug +0ms] http: POST https://g.example/oauth/token (form fields: client_id, grant_type, device_code, refresh_token, ${body.toString().length} body bytes)\n`,
    );
    // Not the values, though client_id is public: values are never printed at all.
    expect(l.text()).not.toContain("the-device-code-value");
    expect(l.text()).not.toContain("galaxy-cli");
    // A later line that does quote them is masked.
    l.debug.log("later", "the-device-code-value the-refresh-token-value galaxy-cli");
    expect(l.lines.at(-1)).toBe("[debug +0ms] later: [masked] [masked] galaxy-cli\n");
  });

  it("reads a form that is sent as text with a form content type", async () => {
    const l = logger();
    const { impl } = stub(() => new Response(null, { status: 200 }));
    await debugFetch(impl, l.debug)("https://g.example/oauth/revoke", {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: `token=${SECRET}&token_type_hint=access_token`,
    });
    expect(l.lines[0]).toContain("form fields: token, token_type_hint");
    expect(l.text()).not.toContain(SECRET);
    l.debug.log("later", SECRET);
    expect(l.lines.at(-1)).toContain("[masked]");
  });

  it("registers the credentials in headers, for a URL and init or for a Request", async () => {
    const l = logger();
    const { impl } = stub(() => new Response("{}"));
    const f = debugFetch(impl, l.debug);
    await f("https://g.example/a", { headers: { Authorization: "Bearer bearer-secret-value" } });
    await f(
      new Request("https://g.example/b", { headers: { "x-api-key": "api-key-secret-value" } }),
    );
    await f("https://g.example/c", { headers: { cookie: "sid=cookie-secret-value; other=2" } });
    l.debug.log("later", "bearer-secret-value api-key-secret-value cookie-secret-value");
    expect(l.lines.at(-1)).toBe("[debug +0ms] later: [masked] [masked] [masked]\n");
    // The words of the scheme are not secrets and stay readable.
    l.debug.log("later", "Bearer is a scheme");
    expect(l.lines.at(-1)).toContain("Bearer [masked]");
  });

  it("never reads the body, and still hands it back", async () => {
    const l = logger();
    const res = new Response("never read");
    const { impl } = stub(() => res);
    const got = await debugFetch(impl, l.debug)("https://g.example/x");
    expect(got).toBe(res);
    expect(got.bodyUsed).toBe(false);
  });

  it("says where a redirect points (without its query) and when to retry", async () => {
    const l = logger();
    const { impl } = stub(
      () =>
        new Response(null, {
          status: 302,
          headers: { location: "/elsewhere?code=" + SECRET, "retry-after": "7" },
        }),
    );
    await debugFetch(impl, l.debug)("https://g.example/x");
    expect(l.lines[1]).toContain("302");
    expect(l.lines[1]).toContain("location=https://g.example/elsewhere?[query stripped]");
    expect(l.lines[1]).toContain("retry-after=7");
    expect(l.text()).not.toContain(SECRET);
  });

  it("adds the names of the response's headers, never their values, with GXY_DEBUG=api only", async () => {
    const make = () =>
      new Response("{}", { headers: { "set-cookie": "sid=" + SECRET, "x-trace": "abc" } });
    const plain = logger("1");
    await debugFetch(stub(make).impl, plain.debug)("https://g.example/x");
    expect(plain.text()).not.toContain("header names");
    const api = logger("api");
    await debugFetch(stub(make).impl, api.debug)("https://g.example/x");
    expect(api.lines[1]).toContain("header names: content-type, set-cookie, x-trace");
    expect(api.text()).not.toContain(SECRET);
  });

  it("logs a request that fails, and rethrows the same error", async () => {
    const l = logger();
    const boom = Object.assign(new TypeError("fetch failed"), {
      cause: Object.assign(new Error("connect " + SECRET), { code: "ECONNREFUSED" }),
    });
    const f = debugFetch(() => Promise.reject(boom), l.debug);
    await expect(f("https://g.example/x")).rejects.toBe(boom);
    expect(l.lines[1]).toBe(
      "[debug +0ms] http: GET https://g.example/x -> failed: TypeError <- Error code=ECONNREFUSED (0 ms)\n",
    );
    expect(l.text()).not.toContain(SECRET);
  });

  it("does not take a body's length or type from a hostile server on trust", async () => {
    const l = logger();
    const { impl } = stub(
      () =>
        new Response("x", {
          headers: { "content-type": "a\u001b[2Jb", "content-length": "9; rm" },
        }),
    );
    await debugFetch(impl, l.debug)("https://g.example/x");
    expect(l.lines[1]).toContain("content-type=a[2Jb, content-length=unknown");
  });
});

describe("debugWhoami's trace", () => {
  it("registers the token before asking, and logs the answer without the user", async () => {
    const l = logger();
    const whoami = debugWhoami(
      async () => ({ username: "alice", email: "alice@example.org", isAdmin: true }),
      l.debug,
    );
    await whoami(HOST, SECRET);
    expect(l.text()).toBe("[debug +0ms] whoami: " + HOST + " -> accepted (admin) (0 ms)\n");
    l.debug.log("later", SECRET);
    expect(l.lines.at(-1)).toContain("[masked]");
  });

  it("logs a refusal's kind, not its message", async () => {
    const l = logger();
    const whoami = debugWhoami(
      () => Promise.reject(new AuthError("not_logged_in", `no ${SECRET}`)),
      l.debug,
    );
    await expect(whoami(HOST, SECRET)).rejects.toThrow();
    expect(l.text()).toContain("failed: AuthError kind=not_logged_in");
    expect(l.text()).not.toContain(SECRET);
  });
});

describe("storage lines", () => {
  const dir = useTempDir();

  it("debugStore says which backend answered, and registers the token it was given or returned", async () => {
    const l = logger();
    const store = debugStore(new FakeStore().seed(fakeLogin({ token: SECRET })), l.debug);
    await store.get(HOST);
    await store.list();
    await store.put(fakeLogin({ token: "another-token-123456" }), { insecureStorage: true });
    await store.delete(HOST);
    const text = l.text();
    expect(text).toContain(`store: get ${HOST} -> login kept in the keyring`);
    expect(text).toContain("store: list -> 1 login");
    expect(text).toContain(`put ${HOST} (device login, insecureStorage) -> stored in the file`);
    expect(text).toContain(`delete ${HOST} -> removed`);
    l.debug.log("later", `${SECRET} another-token-123456`);
    expect(l.lines.at(-1)).toBe("[debug +0ms] later: [masked] [masked]\n");
  });

  // A new process has not seen it, and `login` goes on to revoke it.
  it("debugStore registers the token of the login a put replaced", async () => {
    const l = logger();
    const store = debugStore(new FakeStore().seed(fakeLogin({ token: SECRET })), l.debug);
    await store.put(fakeLogin({ token: "another-token-123456" }));
    l.debug.log("later", SECRET);
    expect(l.lines.at(-1)).toBe("[debug +0ms] later: [masked]\n");
  });

  it("debugStore says why a put went to the file, and a failure's kind", async () => {
    const l = logger();
    const keyring = new FakeKeyring();
    keyring.mode = "throw";
    const file = new FileStore(
      join(dir.path, "cfg"),
      undefined,
      undefined,
      undefined,
      dir.path,
      l.debug,
    );
    const store = debugStore(
      new CombinedStore(
        file,
        new KeyringStore(debugKeyring(keyring, l.debug), 50, { debug: l.debug }),
      ),
      l.debug,
    );
    await store.put(fakeLogin({ token: SECRET }));
    const text = l.text();
    expect(text).toMatch(/keyring: set -> failed: Error/);
    expect(text).toMatch(/store: put .* -> stored in the file; with a warning/);
    expect(text).not.toContain("No system keyring available");
    expect(text).toContain(`file: write ${join("~", "cfg", "hosts.yml")} -> ok`);
    expect(text).toContain(`file: read ${join("~", "cfg", "hosts.yml")} -> ok`);
    expect(text).not.toContain(SECRET);
  });

  it("debugKeyring names each call and its time, masks what it handled, and keeps selfTimed", async () => {
    const l = logger();
    const fake = new FakeKeyring();
    const wrapped = debugKeyring(fake, l.debug);
    await wrapped.set("gxy:x", "alice", SECRET);
    expect(await wrapped.get("gxy:x", "alice")).toBe(SECRET);
    expect(await wrapped.get("gxy:x", "nobody")).toBeNull();
    expect(await wrapped.delete("gxy:x", "alice")).toBe(true);
    expect(l.lines.map((x) => x.replace(/^\[debug \+\d+ms\] /, ""))).toEqual([
      "keyring: set -> ok (0 ms)\n",
      "keyring: get -> entry found (0 ms)\n",
      "keyring: get -> no entry (0 ms)\n",
      "keyring: delete -> deleted (0 ms)\n",
    ]);
    l.debug.log("later", SECRET);
    expect(l.lines.at(-1)).toContain("[masked]");
    const selfTimed: KeyringBackend = {
      get: (service, account) => fake.get(service, account),
      set: (service, account, secret) => fake.set(service, account, secret),
      delete: (service, account) => fake.delete(service, account),
      selfTimed: true,
    };
    expect(debugKeyring(selfTimed, l.debug).selfTimed).toBe(true);
    expect(debugKeyring(fake, noDebug)).toBe(fake);
  });

  it("KeyringStore says when a call timed out, and that later ones were not tried", async () => {
    const l = logger();
    const keyring = new FakeKeyring();
    keyring.mode = "hang";
    const store = new KeyringStore(debugKeyring(keyring, l.debug), 30, { debug: l.debug });
    await expect(store.get(HOST, "alice")).rejects.toThrow();
    await expect(store.get(HOST, "alice")).rejects.toThrow();
    expect(l.text()).toContain("keyring: read timed out (limit 30 ms)");
    expect(l.text()).toContain("keyring: read skipped: an earlier call timed out");
  });

  // The call's own line says only "failed: Error" (never the message), so without these the trace
  // could not tell a dismissed prompt from any other failure, nor say why the next call never ran.
  it("KeyringStore says when an unlock prompt was dismissed, and that later calls were not tried", async () => {
    const l = logger();
    const keyring = new FakeKeyring();
    keyring.mode = "dismiss";
    const store = new KeyringStore(debugKeyring(keyring, l.debug), 30, { debug: l.debug });
    await expect(store.get(HOST, "alice")).rejects.toThrow();
    await expect(store.set(HOST, "alice", SECRET)).rejects.toThrow();
    expect(l.text()).toContain("keyring: get -> failed: Error");
    expect(l.text()).toContain("keyring: read: its unlock prompt was dismissed");
    expect(l.text()).toContain("keyring: write skipped: its unlock prompt was dismissed");
    expect(l.text()).not.toContain(SECRET);
  });
});

describe("the approval countdown", () => {
  it("is not redrawn in place while GXY_DEBUG is on, so trace lines are not overwritten", () => {
    const tty = { isTTY: true };
    expect(canRedraw(tty, { TERM: "xterm" })).toBe(true);
    expect(canRedraw(tty, { TERM: "xterm", GXY_DEBUG: "1" })).toBe(false);
    expect(canRedraw(tty, { TERM: "xterm", GXY_DEBUG: "api" })).toBe(false);
    expect(canRedraw(tty, { TERM: "xterm", GXY_DEBUG: "0" })).toBe(true);
  });
});
