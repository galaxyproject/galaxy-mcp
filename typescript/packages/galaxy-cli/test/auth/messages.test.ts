/**
 * The words of `auth` that a person reads: what each message names, how failures are marked, and
 * what each one tells them to do. The waits are in waits.test.ts; the paths are in paths.test.ts.
 */
import { describe, expect, it } from "vitest";
import { fail } from "../../src/auth/commands/common";
import { headersCommand } from "../../src/auth/commands/headers";
import { loginCommand } from "../../src/auth/commands/login";
import { statusCommand } from "../../src/auth/commands/status";
import { tokenCommand } from "../../src/auth/commands/token";
import { markAnswered } from "../../src/auth/network";
import { AuthError, RefusedTokenError } from "../../src/auth/types";
import { FAKE_TOKEN, HOST, OTHER, expectNoSecrets, fakeLogin, harness } from "./harness";

const KEY = `gxy auth login --host ${HOST} --with-token`;

describe("a failure that ends a command", () => {
  it("is marked ✗ on its first line only, with the message itself unmarked", () => {
    const h = harness();
    const error = new AuthError("denied", "The login was denied on the approval page.");
    expect(fail(h.deps, error)).toBe(77);
    expect(h.cap.err).toBe("✗ The login was denied on the approval page.\n");
    // The mark is not part of the error, so what matches on a message still reads plainly.
    expect(error.message).toBe("The login was denied on the approval page.");
  });

  it("indents the lines after the first to line up under the text", () => {
    const h = harness();
    fail(
      h.deps,
      new AuthError("network", "http://x answered 502.\nIf it doesn't offer it, paste a key."),
    );
    expect(h.cap.err).toBe("✗ http://x answered 502.\n  If it doesn't offer it, paste a key.\n");
  });

  it("indents the proxy hint that follows a network failure", () => {
    const h = harness({ env: { HTTPS_PROXY: "http://proxy.example.org:3128" } });
    expect(fail(h.deps, new AuthError("network", "Could not reach http://x: ECONNREFUSED."))).toBe(
      69,
    );
    const [first, hint] = h.cap.err.trimEnd().split("\n");
    expect(first).toBe("✗ Could not reach http://x: ECONNREFUSED.");
    expect(hint).toMatch(/^ {2}HTTPS_PROXY is set, but Node ignores it/);
  });

  it("marks an error that is not ours as unexpected, exit 70", () => {
    const h = harness();
    expect(fail(h.deps, new Error("boom"))).toBe(70);
    expect(h.cap.err).toBe("✗ Unexpected error: boom\n");
  });

  it("is not how a cancel ends: that is Cancelled, with no mark, exit 130", async () => {
    const h = harness();
    const ac = new AbortController();
    ac.abort();
    expect(await loginCommand({ host: HOST, signal: ac.signal }, h.deps)).toBe(130);
    expect(h.cap.err).toContain("Cancelled.\n");
    expect(h.cap.err).not.toContain("✗");
  });

  it.each([
    ["token", tokenCommand],
    ["headers", headersCommand],
  ] as const)("is how %s says it cannot hand out a token", async (_name, run) => {
    const h = harness();
    h.deps.env.CLAUDE_CODE_MCP_SERVER_URL = `${HOST}/api/mcp`;
    expect(await run({}, h.deps)).toBe(77);
    expect(h.cap.err).toMatch(/^✗ /);
  });
});

describe("naming the Galaxy", () => {
  it("shows the full URL, scheme included, in the heading and the success line", async () => {
    const h = harness();
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(0);
    expect(h.cap.err.split("\n")[0]).toBe(`Logging in to ${HOST}…`);
    expect(h.cap.err).toContain(`✓ Logged in to ${HOST} as aioue\n`);
  });

  it("does not say the same thing twice at the start: no 'Requesting access', and the scopes stay", async () => {
    const h = harness();
    await loginCommand({ host: HOST, scopes: ["histories:read"] }, h.deps);
    expect(h.cap.err).not.toContain("Requesting access");
    expect(h.cap.err).toContain("  Scopes  histories:read\n");
    const none = harness();
    await loginCommand({ host: HOST }, none.deps);
    expect(none.cap.err).toContain("  Scopes  server default\n");
  });

  it("names the Galaxy once in an error, and says 'it' after that", async () => {
    const h = harness();
    h.knobs.discoverError = markAnswered(
      new AuthError(
        "network",
        `${HOST} answered 502 when asked for its OAuth metadata. It may be restarting; try again in a moment.`,
      ),
      502,
    );
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(69);
    expect(h.cap.err).toBe(
      `Logging in to ${HOST}…\n` +
        `✗ ${HOST} answered 502 when asked for its OAuth metadata. It may be restarting; try again in a moment.\n` +
        `  If it doesn't offer device login yet, paste an API key instead: ${KEY}\n`,
    );
  });

  it("shows the URL on status, in the header and in the not-logged-in line", async () => {
    const h = harness({ stored: [fakeLogin()] });
    await statusCommand({}, h.deps);
    expect(h.cap.err.split("\n")[0]).toBe(HOST);
    const none = harness({ stored: [fakeLogin()] });
    expect(await statusCommand({ host: OTHER }, none.deps)).toBe(77);
    expect(none.cap.err).toBe(`Not logged in to ${OTHER}. Run: gxy auth login --host ${OTHER}\n`);
  });

  it("shows the URLs, scheme included, when headers refuses a host that is not the server's", async () => {
    const h = harness({ stored: [fakeLogin()] });
    h.deps.env.CLAUDE_CODE_MCP_SERVER_URL = `${HOST}/api/mcp`;
    expect(await headersCommand({ host: OTHER }, h.deps)).toBe(77);
    expect(h.cap.err).toContain(
      `${OTHER} (from --host or --url) is not the server Claude Code is connecting to (${HOST})`,
    );
  });
});

describe("not logged in", () => {
  it("says the same on status and on token, with the exit code unchanged", async () => {
    const s = harness();
    expect(await statusCommand({}, s.deps)).toBe(77);
    expect(s.cap.err).toBe("Not logged in. Run: gxy auth login --host <url>\n");
    const t = harness();
    expect(await tokenCommand({}, t.deps)).toBe(77);
    expect(t.cap.err).toBe("✗ Not logged in. Run: gxy auth login --host <url>\n");
  });
});

describe("a token the client refused", () => {
  const refused = `${HOST} sent a login token that gxy can't use: its expiry time is missing or invalid. The token was revoked and nothing was saved.`;

  it("is followed by the way round it, which only the command knows how to spell", async () => {
    const h = harness();
    h.server.pending.outcome = new RefusedTokenError(refused);
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(76);
    expect(h.cap.err.split("\n").slice(-2)[0]).toBe(
      `✗ ${refused} This is a problem on the server's side; you can log in with an API key instead: ${KEY}`,
    );
  });

  it("keeps the instruction to revoke by hand when revoking failed", async () => {
    const h = harness();
    h.server.pending.outcome = new RefusedTokenError(
      `${HOST} sent a login token that gxy can't use: its token type is not one gxy supports. Revoking it failed, so revoke it in Galaxy's user preferences. Nothing was saved.`,
    );
    await loginCommand({ host: HOST }, h.deps);
    expect(h.cap.err).toContain(
      "so revoke it in Galaxy's user preferences. Nothing was saved. This is a problem",
    );
    expectNoSecrets(h.cap.err, [FAKE_TOKEN]);
  });

  it("is not about a token when the server's answer was refused for want of one, and says so", async () => {
    const h = harness();
    h.server.pending.outcome = new RefusedTokenError(
      `${HOST} sent a login token that gxy can't use: the response had no access token. Nothing was saved.`,
    );
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(76);
    expect(h.cap.err).toContain(
      "the response had no access token. Nothing was saved. This is a problem",
    );
  });
});

describe("a key or token that Galaxy does not accept", () => {
  const notAccepted = new AuthError(
    "not_logged_in",
    "Galaxy did not accept the token: it may be invalid.",
  );

  it("names the Galaxy and where to get a current key, for a pasted API key", async () => {
    const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
    h.knobs.whoami = notAccepted;
    expect(await loginCommand({ host: HOST, withToken: true }, h.deps)).toBe(77);
    expect(h.cap.err).toBe(
      `Logging in to ${HOST}…\n` +
        `✗ ${HOST} did not accept the API key: it may be invalid, replaced by a newer key, expired, or belong to a deactivated account. Get a current key in Galaxy under User → Preferences → Manage API Key.\n`,
    );
    expect(h.store.putCalls).toEqual([]);
  });

  it("calls it a login token, and points at an API key instead, for the device flow", async () => {
    const h = harness();
    h.knobs.whoami = notAccepted;
    expect(await loginCommand({ host: HOST }, h.deps)).toBe(77);
    expect(h.cap.err).toContain(
      `✗ ${HOST} did not accept the login token it just issued. This is a problem on the server's side; you can log in with an API key instead: ${KEY}`,
    );
    expect(h.cap.err).not.toContain("Manage API Key");
    // And the token is taken back, as for any token that cannot be kept.
    expect(h.server.revoked).toEqual([FAKE_TOKEN]);
    expectNoSecrets(h.cap.err, [FAKE_TOKEN]);
  });

  it("leaves other whoami failures as they were", async () => {
    const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
    h.knobs.whoami = new AuthError("network", "Could not reach http://x: ECONNREFUSED.");
    expect(await loginCommand({ host: HOST, withToken: true }, h.deps)).toBe(69);
    expect(h.cap.err).toContain("✗ Could not reach http://x: ECONNREFUSED.");
    expect(h.cap.err).not.toContain("API key");
  });
});

describe("where the token went", () => {
  it("is said once: a storage warning already said it, so the success line only confirms the token", async () => {
    const h = harness();
    h.store.nextStorage = "file";
    h.store.nextWarning =
      "GXY_NO_KEYRING is set; token saved in plain text at ~/.config/gxy/hosts.yml (readable only by you)";
    await loginCommand({ host: HOST }, h.deps);
    expect(h.cap.err).toContain(
      "! GXY_NO_KEYRING is set; token saved in plain text at ~/.config/gxy/hosts.yml",
    );
    expect(h.cap.err).toContain("✓ Token stored (expires 2026-11-06 18:42 UTC)\n");
    expect(h.cap.err).not.toContain("readable only by you)\n✓ Token stored in");
    expect(h.cap.err.match(/readable only by you/g)).toHaveLength(1);
  });

  // CombinedStore.put also warns when the new token is stored but the earlier user's token could
  // not be removed from the keyring. That warning is about the old token, so the success line
  // still says where the new one went, whichever store it is in.
  it.each([
    ["keyring", "✓ Token stored in the system keyring (expires 2026-11-06 18:42 UTC)\n"],
    ["file", "✓ Token stored in a file"],
  ] as const)(
    "still says the new token is in the %s when the warning is about an earlier token",
    async (storage, line) => {
      const h = harness();
      h.store.nextStorage = storage;
      h.store.nextLeftover =
        'The earlier token for http://x (user bob) may still be in the system keyring. Remove the entry "gxy:http://x" for that user with your keyring\'s own tool';
      await loginCommand({ host: HOST }, h.deps);
      expect(h.cap.err).toContain("! The earlier token for http://x (user bob) may still be");
      expect(h.cap.err).toContain(line);
      expect(h.cap.err).not.toMatch(/✓ Token stored \(/);
    },
  );

  it("says (no expiry) for a pasted key that had a warning", async () => {
    const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
    h.store.nextStorage = "file";
    h.store.nextWarning = "No system keyring available (x); token saved in plain text at ~/h.yml";
    await loginCommand({ host: HOST, withToken: true }, h.deps);
    expect(h.cap.err).toContain("✓ Token stored (no expiry)\n");
  });

  it("keeps the full line when nothing was warned about", async () => {
    const h = harness();
    await loginCommand({ host: HOST }, h.deps);
    expect(h.cap.err).toContain(
      "✓ Token stored in the system keyring (expires 2026-11-06 18:42 UTC)\n",
    );
    const file = harness();
    file.store.nextStorage = "file";
    await loginCommand({ host: HOST }, file.deps);
    expect(file.cap.err).toMatch(/✓ Token stored in a file .* \(expires /);
  });
});

describe("marks", () => {
  it("open a warning with ! and a finished step with ✓, and a wait carries neither", async () => {
    const h = harness();
    await loginCommand({ host: HOST }, h.deps);
    const lines = h.cap.err.split("\n").filter(Boolean);
    expect(lines.find((l) => l.startsWith("Logging in"))).toBe(`Logging in to ${HOST}…`);
    expect(lines.find((l) => l.includes("Only approve"))).toBe(
      "! Only approve this code if you ran this command yourself.",
    );
    expect(lines.find((l) => l.includes("Waiting for approval"))).toMatch(
      /^Waiting for approval .*…$/,
    );
    expect(lines.find((l) => l.includes("Approved"))).toBe("✓ Approved.");
  });

  it("open the browser notices with !", async () => {
    const h = harness({ interactive: true });
    h.deps.openBrowser = async () => false;
    h.server.pending.outcome = "hang";
    const ac = new AbortController();
    const p = loginCommand({ host: HOST, signal: ac.signal }, h.deps);
    await new Promise((r) => setImmediate(r));
    h.stdin.write("\n");
    await new Promise((r) => setTimeout(r, 20));
    ac.abort();
    await p;
    expect(h.cap.err).toContain("! Could not open a browser. Open the page yourself.");
  });
});
