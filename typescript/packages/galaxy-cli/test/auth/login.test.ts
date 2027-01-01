/**
 * `login` as a command, in process: fakes for the server, the store and the terminal, so every
 * branch can be reached and each run's output read back. The one block that uses real discovery
 * says so. The real binary, a real SIGINT and real terminals are in e2e.int.test.ts.
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { afterEach, beforeEach, describe, it, expect, vi } from "vitest";
import { loginCommand } from "../../src/auth/commands/login";
import { discover } from "../../src/auth/oauth";
import { markAnswered } from "../../src/auth/network";
import { createWhoami } from "../../src/auth/whoami";
import { KeyringStore, noKeyringBackend } from "../../src/auth/keyring-store";
import { CombinedStore } from "../../src/auth/store";
import { AuthError, RefusedTokenError, type BaseUrl, type StoredLogin } from "../../src/auth/types";
import { useFakeGalaxies, type MetadataMode } from "../support/fake-galaxy";
import {
  FAKE_TOKEN,
  HOST,
  OTHER,
  REFUSED_WITHOUT_KEYRING,
  FakeKeyring,
  fakeLogin,
  harness,
  realStore,
  useTempDir,
  type Harness,
} from "./harness";

const HOST_ARG = "https://dev.galaxy.example.org";
const never = <T>() => new Promise<T>(() => {});

describe("login (device flow)", () => {
  it("shows the code and page on stderr, stores the login, and keeps stdout empty", async () => {
    const h = harness();
    h.knobs.whoami = { username: "fake-user" };
    const code = await loginCommand(
      { host: HOST_ARG, scopes: ["histories:read", "tools:run"] },
      h.deps,
    );
    expect(code).toBe(0);
    expect(h.cap.out).toBe("");
    expect(h.cap.err).toContain("WDJB-MJHT");
    expect(h.cap.err).toContain("https://dev.galaxy.example.org/login/device");
    // RFC 8628 §5.4 (remote phishing): anyone can start a login and ask someone else to approve its code.
    expect(h.cap.err).toMatch(/only approve this code/i);
    expect(h.cap.err).toContain("Logged in to https://dev.galaxy.example.org as fake-user");
    expect(h.cap.err).toMatch(/stored in the system keyring/);
    expect(h.server.startedWith).toEqual([["histories:read", "tools:run"]]);
    expect(h.server.revoked).toEqual([]); // a good login keeps its token
    expect(h.store.putCalls[0]!.login).toMatchObject({
      baseUrl: HOST,
      username: "fake-user",
      method: "device",
      scopes: ["histories:read"],
      token: FAKE_TOKEN,
      expiresAt: "2026-11-06T18:42:00.000Z",
    });
  });

  it("asks for no scopes when --scopes is not given", async () => {
    const h = harness();
    await loginCommand({ host: HOST_ARG }, h.deps);
    expect(h.server.startedWith).toEqual([undefined]);
  });

  it("stores no expiry when the server gave none, and relays the store's warning", async () => {
    const h = harness();
    h.server.pending.outcome = { accessToken: FAKE_TOKEN, scopes: [] };
    h.store.nextStorage = "file";
    h.store.nextWarning = "No keyring here; the token went to a file.";
    await loginCommand({ host: HOST_ARG }, h.deps);
    expect(h.store.putCalls[0]!.login.expiresAt).toBeNull();
    expect(h.cap.err).toContain("No keyring here; the token went to a file.");
    // The warning has said where the token went, so the success line does not say it again.
    expect(h.cap.err).toContain("✓ Token stored (no expiry)\n");
    expect(h.cap.err).not.toMatch(/stored in a file/);
  });

  it("with --insecure-storage, keeps the token in the file", async () => {
    const h = harness();
    await loginCommand({ host: HOST_ARG, insecureStorage: true }, h.deps);
    expect(h.store.logins.get(HOST)?.storage).toBe("file");
  });

  // An explicit key beats a stored login for operations (config.ts), so a login stored now would
  // quietly go unused. The warning says so, and never repeats the value.
  it("warns that GALAXY_API_KEY takes precedence, without printing it", async () => {
    const h = harness({ env: { GALAXY_API_KEY: "irrelevant" } });
    await loginCommand({ host: HOST_ARG }, h.deps);
    expect(h.cap.err).toContain("GALAXY_API_KEY is set and will take precedence");
    expect(h.cap.err).not.toContain("irrelevant");
  });

  describe("the browser", () => {
    it("is offered, and opens the approval page on Enter, when interactive", async () => {
      const h = harness({ interactive: true });
      h.server.pending.outcome = "hang";
      const ac = new AbortController();
      const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
      await vi.waitFor(() => {
        expect(h.cap.err).toContain("Waiting for approval");
      });
      expect(h.cap.err).toContain("Press Enter");
      expect(h.opened).toEqual([]);
      h.stdin.write("\n");
      await vi.waitFor(() => {
        expect(h.opened).toEqual(["https://dev.galaxy.example.org/login/device"]);
      });
      ac.abort();
      expect(await p).toBe(130);
    });

    // Polling goes on whatever happens to the offer, as `gh auth login` does: a browser that does
    // not open, or a stdin that fails while waiting for Enter, is a warning, never a crash. An
    // unhandled rejection ends the process after approval, without the revoke.
    describe("when the offer fails", () => {
      const rejections: unknown[] = [];
      const onRejection = (r: unknown) => rejections.push(r);
      beforeEach(() => {
        rejections.length = 0;
        process.on("unhandledRejection", onRejection);
      });
      afterEach(() => {
        process.off("unhandledRejection", onRejection);
      });
      /** A turn of the event loop, for a rejection that is raised after the command returns. */
      const settle = () => new Promise<void>((r) => setTimeout(r, 20));

      /** The approval, held until the test says so, so it lands after the offer has failed. */
      function approveLater(h: ReturnType<typeof harness>) {
        let approve!: () => void;
        const gate = new Promise<void>((r) => {
          approve = r;
        });
        const grant = { accessToken: FAKE_TOKEN, scopes: [] };
        h.server.pending.waitForApproval = async () => {
          await gate;
          return grant;
        };
        return approve;
      }

      it.each([
        ["throws", () => Promise.reject(new Error("spawn xdg-open ENOENT"))],
        ["returns false", () => Promise.resolve(false)],
      ])("still logs in when opening the browser %s", async (_how, open) => {
        const h = harness({ interactive: true });
        h.deps.openBrowser = open;
        const approve = approveLater(h);
        const p = loginCommand({ host: HOST_ARG }, h.deps);
        await vi.waitFor(() => {
          expect(h.cap.err).toContain("Waiting for approval");
        });
        h.stdin.write("\n");
        await vi.waitFor(() => {
          expect(h.cap.err).toContain("Could not open a browser. Open the page yourself.");
        });
        approve();
        expect(await p).toBe(0);
        await settle();
        expect(h.cap.err).toContain("Logged in to https://dev.galaxy.example.org");
        expect(rejections).toEqual([]);
      });

      it("still logs in when stdin errors while waiting for Enter", async () => {
        const h = harness({ interactive: true });
        const approve = approveLater(h);
        const p = loginCommand({ host: HOST_ARG }, h.deps);
        await vi.waitFor(() => {
          expect(h.cap.err).toContain("Waiting for approval");
        });
        h.stdin.destroy(new Error("EIO: read failed"));
        await vi.waitFor(() => {
          expect(h.cap.err).toContain("Could not read from the terminal. Open the page yourself.");
        });
        expect(h.cap.err).not.toContain("Could not open a browser");
        expect(h.opened).toEqual([]);
        approve();
        expect(await p).toBe(0);
        await settle();
        expect(h.cap.err).toContain("Logged in to https://dev.galaxy.example.org");
        expect(h.server.revoked).toEqual([]);
        expect(rejections).toEqual([]);
      });

      it("prints nothing after the command has finished", async () => {
        const h = harness({ interactive: true });
        const approve = approveLater(h);
        let release!: () => void;
        const browserDone = new Promise<void>((r) => {
          release = r;
        });
        let openCalls = 0;
        h.deps.openBrowser = async () => {
          openCalls++;
          await browserDone;
          return false;
        };
        const p = loginCommand({ host: HOST_ARG }, h.deps);
        await vi.waitFor(() => {
          expect(h.cap.err).toContain("Waiting for approval");
        });
        h.stdin.write("\n");
        await vi.waitFor(() => {
          expect(openCalls).toBe(1);
        });
        // The command finishes while the browser is still starting.
        approve();
        expect(await p).toBe(0);
        const after = h.cap.err;
        release();
        await settle();
        expect(h.cap.err).toBe(after);
        expect(h.cap.err).not.toContain("Could not open a browser");
      });

      it("does not open the page when Enter comes after approval, while whoami runs", async () => {
        const h = harness({ interactive: true });
        let release!: () => void;
        const gate = new Promise<void>((r) => {
          release = r;
        });
        h.deps.whoami = async (baseUrl, token) => {
          h.whoamiCalls.push({ baseUrl, token });
          await gate;
          return { username: "aioue", email: "a@example.org" };
        };
        const p = loginCommand({ host: HOST_ARG }, h.deps);
        await vi.waitFor(() => {
          expect(h.whoamiCalls).toHaveLength(1);
        });
        h.stdin.write("\n");
        await settle();
        release();
        expect(await p).toBe(0);
        await settle();
        expect(h.opened).toEqual([]);
        expect(h.cap.err).not.toContain("Could not open a browser");
        expect(h.cap.err).toContain("Logged in to https://dev.galaxy.example.org");
      });
    });

    // Interactive means stdin and stderr are both terminals. Anything else (a pipe, a file) must
    // not wait for Enter, and e2e.int.test.ts shows that on real streams.
    it.each([
      ["not interactive", { interactive: false }, {}],
      ["--no-browser is given", { interactive: true }, { browser: false }],
      ["no browser is available", { interactive: true, noBrowser: true }, {}],
    ] as const)("is not offered when %s", async (_when, setup, opts) => {
      const h = harness({ interactive: setup.interactive });
      if ("noBrowser" in setup) h.knobs.browserAvailable = false;
      expect(await loginCommand({ host: HOST_ARG, ...opts }, h.deps)).toBe(0);
      expect(h.cap.err).not.toContain("Press Enter");
      expect(h.opened).toEqual([]);
    });
  });

  // Once the server has issued a token, one that cannot be checked or kept would stay valid (an
  // admin's too) until it expires, with nothing local pointing at it. So login takes it back, and
  // says what happened either way, since the person may have to revoke it by hand.
  describe("when something goes wrong", () => {
    it("stores nothing, exits 77 and takes the token back when Galaxy refuses it", async () => {
      const h = harness();
      h.knobs.whoami = new AuthError("not_logged_in", "Galaxy rejected the token.");
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(77);
      expect(h.store.putCalls).toEqual([]);
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
    });

    // 77 is EX_NOPERM and 69 EX_UNAVAILABLE (exit.ts): being refused and not being able to ask stay
    // different codes.
    it.each([
      ["denied", 77],
      ["expired", 77],
      ["not_logged_in", 77],
      ["network", 69],
      ["unsupported", 76],
      ["protocol", 76],
      ["insecure", 76],
      ["store", 65],
      ["usage", 64],
    ] as const)("exits %s -> %i, relays the message and stores nothing", async (kind, exit) => {
      const h = harness();
      h.server.pending.outcome = new AuthError(kind, `it was ${kind}`);
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(exit);
      expect(h.cap.err).toContain(`it was ${kind}`);
      expect(h.store.putCalls).toEqual([]);
    });

    // The client layer revokes a token it cannot use before it refuses it, and says what became of
    // it. Login must not revoke again, or hide that message.
    it("exits 76 with the refused-token message, and leaves the revoking to the client layer", async () => {
      const h = harness();
      const message =
        "https://dev.galaxy.example.org issued an access token that this client cannot use. " +
        "The token response had an unusable expires_in. The token was revoked.";
      h.server.pending.outcome = new AuthError("protocol", message);
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(76);
      expect(h.cap.err).toContain(message);
      expect(h.cap.err).not.toContain("Cancelled");
      expect(h.server.revoked).toEqual([]);
      expect(h.store.putCalls).toEqual([]);
    });

    // The same for what whoami or the store say once the token exists: the exit code follows the
    // kind, and the token is taken back whichever it was.
    it.each([
      ["whoami", "store", 65],
      ["whoami", "network", 69],
      ["put", "store", 65],
      ["put", "denied", 77],
      ["put", "usage", 64],
    ] as const)("%s failing with %s exits %i and revokes the token", async (where, kind, exit) => {
      const h = harness();
      const error = new AuthError(kind, `it was ${kind}`);
      if (where === "whoami") h.knobs.whoami = error;
      else h.store.putError = error;
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(exit);
      expect(h.cap.err).toContain(`it was ${kind}`);
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
    });

    it("revokes the token it was just given when the login cannot be stored", async () => {
      const h = harness();
      h.store.putError = new Error("disk full");
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).not.toBe(0);
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err).toContain("so it was revoked");
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
    });

    it("revokes the token when whoami fails unexpectedly", async () => {
      const h = harness();
      h.deps.whoami = async () => {
        throw new Error("whoami exploded");
      };
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).not.toBe(0);
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err).toContain("so it was revoked");
      expect(h.store.putCalls).toEqual([]);
    });

    it("revokes the token of an admin who is refused for lack of a keyring, without echoing it", async () => {
      const h = harness();
      h.store.keyringAvailable = false;
      h.knobs.whoami = { username: "root", isAdmin: true };
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(77);
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err).toContain("so it was revoked");
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
    });

    it("says to revoke it by hand when that revocation fails too", async () => {
      const h = harness();
      h.store.putError = new Error("disk full");
      h.server.revokeError = new Error("no route");
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).not.toBe(0);
      expect(h.cap.err).toContain("revoking it failed");
      expect(h.cap.err).toContain("user preferences");
    });

    it("says to revoke it by hand when the server has no revocation endpoint", async () => {
      const h = harness();
      h.store.putError = new Error("disk full");
      h.server.supportsRevocation = false;
      expect(await loginCommand({ host: HOST_ARG }, h.deps)).not.toBe(0);
      expect(h.server.revoked).toEqual([]);
      expect(h.cap.err).toContain("cannot be revoked from here");
    });
  });

  // A flag that does not apply is a usage error, as `--profile` is (register.ts), and is found
  // before anything is asked, read or sent.
  describe("flags that do not apply", () => {
    it.each([
      ["--scopes", { scopes: ["histories:read"] }],
      ["--no-browser", { browser: false }],
      ["--scopes and --no-browser", { scopes: ["histories:read"], browser: false }],
    ])("%s with --with-token: exits 64 before the key is read or sent", async (flags, opts) => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      expect(await loginCommand({ host: HOST_ARG, withToken: true, ...opts }, h.deps)).toBe(64);
      expect(h.cap.err).toContain(`${flags} `);
      expect(h.cap.err).toMatch(/not apply with --with-token/);
      expect(h.cap.err).not.toContain("Logging in to");
      expect(h.whoamiCalls).toEqual([]);
      expect(h.store.putCalls).toEqual([]);
      expect(h.stdin.readableLength).toBeGreaterThan(0);
    });

    it("an empty --scopes is a usage error that asks the server for nothing", async () => {
      const h = harness();
      expect(await loginCommand({ host: HOST_ARG, scopes: [] }, h.deps)).toBe(64);
      expect(h.cap.err).toContain("--scopes needs at least one scope");
      expect(h.server.startedWith).toEqual([]);
    });

    it("are refused before the Galaxy URL is asked for", async () => {
      const h = harness({ interactive: true });
      expect(await loginCommand({ withToken: true, scopes: ["a"] }, h.deps)).toBe(64);
      expect(h.cap.err).not.toContain("Galaxy URL (");
    });
  });

  // `--quiet` drops this command's own warning that GALAXY_API_KEY outranks the login and nothing
  // else: a refusal is the result of the command, not a warning, and must reach a wrapper that
  // reads stderr.
  describe("with --quiet", () => {
    it("still says why when no Galaxy is named", async () => {
      const h = harness();
      expect(await loginCommand({ quiet: true }, h.deps)).toBe(64);
      expect(h.cap.err).toContain("No Galaxy named");
    });

    it("still says why when the store refuses before a token is issued", async () => {
      const h = harness();
      h.store.preflightError = new AuthError("usage", "nothing was stored: rerun it");
      expect(await loginCommand({ host: HOST_ARG, quiet: true }, h.deps)).toBe(64);
      expect(h.cap.err).toContain("nothing was stored: rerun it");
    });

    it("still says the token was revoked when it could not be kept", async () => {
      const h = harness();
      h.store.putError = new AuthError("store", "cannot write hosts.yml");
      expect(await loginCommand({ host: HOST_ARG, quiet: true }, h.deps)).toBe(65);
      expect(h.cap.err).toContain("cannot write hosts.yml");
      expect(h.cap.err).toContain("so it was revoked");
    });

    it("still prints the code to approve, and drops only the GALAXY_API_KEY warning", async () => {
      const h = harness({ env: { GALAXY_API_KEY: "irrelevant" } });
      expect(await loginCommand({ host: HOST_ARG, quiet: true }, h.deps)).toBe(0);
      expect(h.cap.err).toContain("WDJB-MJHT");
      expect(h.cap.err).not.toContain("GALAXY_API_KEY is set");
    });
  });

  // The host is shown before a key is read or a code is requested, so the person sees where it is
  // going while they can still stop it (login.ts).
  describe("naming the Galaxy", () => {
    it("shows the host before a pasted key is read or sent", async () => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      const seen: string[] = [];
      h.deps.whoami = async () => {
        seen.push(h.cap.err);
        return { username: "fake-user" };
      };
      await loginCommand({ host: HOST, withToken: true }, h.deps);
      expect(seen[0]).toContain("Logging in to https://dev.galaxy.example.org");
    });

    it("shows the host before the device flow starts", async () => {
      const h = harness();
      const seen: string[] = [];
      h.deps.discover = async () => {
        seen.push(h.cap.err);
        return h.server;
      };
      await loginCommand({ host: HOST }, h.deps);
      expect(seen[0]).toContain("Logging in to https://dev.galaxy.example.org");
    });

    // A login mints or takes a new token, which need not belong to the Galaxy already stored: with a
    // login for A, `printf %s "$KEY_FOR_B" | gxy auth login --with-token` must not send B's key to A,
    // and the device flow must not ask A for a token the person never asked A for. So login never
    // falls back to the only stored login, as `token`, `logout` and `status` may.
    describe("with nothing naming one", () => {
      const stored = [fakeLogin({ baseUrl: OTHER })];
      const refusal = /^✗ No Galaxy named\. Pass --host <url> \(or --url\), or set GALAXY_URL/m;

      it("--with-token: exits 64 before the key is read or sent, whatever is stored", async () => {
        const h = harness({ stdinText: `${FAKE_TOKEN}\n`, stored });
        expect(await loginCommand({ withToken: true }, h.deps)).toBe(64);
        expect(h.cap.err).toMatch(refusal);
        expect(h.cap.err).not.toContain("Logging in to");
        expect(h.whoamiCalls).toEqual([]);
        expect(h.store.putCalls).toEqual([]);
        expect(h.stdin.readableLength).toBeGreaterThan(0);
      });

      it("--with-token at a terminal: refuses rather than ask for a URL, as stdin is for the key", async () => {
        const h = harness({ interactive: true, stored });
        expect(await loginCommand({ withToken: true }, h.deps)).toBe(64);
        expect(h.cap.err).toMatch(refusal);
        expect(h.cap.err).not.toContain("Galaxy URL (");
        expect(h.cap.err).not.toContain("Paste your Galaxy API key");
      });

      it("the device flow without a terminal: exits 64 naming --host, and asks the server for nothing", async () => {
        const h = harness({ stored, stdinText: "other.example.org\n" });
        let discovered = 0;
        h.deps.discover = async () => {
          discovered += 1;
          return h.server;
        };
        expect(await loginCommand({}, h.deps)).toBe(64);
        expect(h.cap.err).toMatch(refusal);
        expect(h.cap.err).not.toContain("Galaxy URL (");
        expect(discovered).toBe(0);
        expect(h.server.startedWith).toEqual([]);
        expect(h.store.putCalls).toEqual([]);
      });

      it("the device flow at a terminal: asks for the URL and offers nothing from the store", async () => {
        const h = harness({ interactive: true, stored });
        h.stdin.write("dev.galaxy.example.org\n");
        expect(await loginCommand({ browser: false }, h.deps)).toBe(0);
        expect(h.cap.err).toContain("Galaxy URL (for example https://usegalaxy.org): ");
        // The stored login's Galaxy is neither listed, suggested nor used.
        expect(h.cap.err).not.toContain("other.example.org");
        expect(h.store.putCalls.map((c) => c.login.baseUrl)).toEqual([HOST]);
        expect(h.cap.err).toContain("Logging in to https://dev.galaxy.example.org");
      });

      it("an empty answer, or the end of input, is a usage error and requests nothing", async () => {
        for (const typed of ["\n", "  \n"]) {
          const h = harness({ interactive: true, stored });
          h.stdin.write(typed);
          expect(await loginCommand({}, h.deps)).toBe(64);
          expect(h.cap.err).toContain("No Galaxy URL given. Pass --host <url>.");
          expect(h.server.startedWith).toEqual([]);
        }
        const h = harness({ interactive: true, stored });
        h.stdin.end();
        expect(await loginCommand({}, h.deps)).toBe(64);
        expect(h.server.startedWith).toEqual([]);
      });

      it("an answer that is not an https Galaxy URL is refused before anything is requested", async () => {
        const h = harness({ interactive: true, stored });
        h.stdin.write("http://dev.galaxy.example.org\n");
        expect(await loginCommand({}, h.deps)).toBe(76); // as for `--host http://...`
        expect(h.server.startedWith).toEqual([]);
        expect(h.store.putCalls).toEqual([]);
      });

      it("GALAXY_URL in the environment names the Galaxy, so nothing is asked", async () => {
        const h = harness({ interactive: true, stored, hostFromEnv: HOST_ARG });
        expect(await loginCommand({ browser: false }, h.deps)).toBe(0);
        expect(h.cap.err).not.toContain("Galaxy URL (");
        expect(h.store.putCalls.map((c) => c.login.baseUrl)).toEqual([HOST]);
      });

      // When `.env` is the only thing that names a Galaxy, the refusal alone would leave the person
      // wondering why their GALAXY_URL was not used.
      it("names an ignored .env GALAXY_URL when it refuses for want of a Galaxy", async () => {
        const h = harness({
          stdinText: `${FAKE_TOKEN}\n`,
          ignoredLoginHost: { source: "dotenv", url: "https://other.example.org" },
        });
        expect(await loginCommand({ withToken: true }, h.deps)).toBe(64);
        const note = h.cap.err.indexOf("Ignoring GALAXY_URL from .env (https://other.example.org)");
        expect(note).toBeGreaterThanOrEqual(0);
        expect(note).toBeLessThan(h.cap.err.indexOf("No Galaxy named"));
      });

      it("says so once, before the prompt, when .env names one it will not use", async () => {
        const h = harness({
          interactive: true,
          ignoredLoginHost: { source: "dotenv", url: "https://other.example.org" },
        });
        h.stdin.write("dev.galaxy.example.org\n");
        expect(await loginCommand({ browser: false }, h.deps)).toBe(0);
        const notes = h.cap.err.split("Ignoring GALAXY_URL from .env").length - 1;
        expect(notes).toBe(1);
        expect(h.cap.err.indexOf("Ignoring GALAXY_URL")).toBeLessThan(
          h.cap.err.indexOf("Galaxy URL ("),
        );
        expect(h.store.putCalls.map((c) => c.login.baseUrl)).toEqual([HOST]);
      });
    });

    // Login never takes its host from `.env` or a profile (`pickHost`): a repository must not choose where
    // your credentials go. When one names a different Galaxy, login says so, before "Logging in to",
    // so the person is not left wondering why it went elsewhere.
    it("says so when .env names a different Galaxy than the one it uses", async () => {
      const h = harness({
        hostFromEnv: HOST_ARG,
        ignoredLoginHost: { source: "dotenv", url: "https://other.example.org" },
      });
      expect(await loginCommand({}, h.deps)).toBe(0);
      const note = h.cap.err.indexOf("Ignoring GALAXY_URL from .env (https://other.example.org)");
      expect(note).toBeGreaterThanOrEqual(0);
      expect(note).toBeLessThan(h.cap.err.indexOf("Logging in to"));
    });

    it("names --url as well as --host and GALAXY_URL in the note", async () => {
      const h = harness({
        hostFromEnv: HOST_ARG,
        ignoredLoginHost: { source: "dotenv", url: "https://other.example.org" },
      });
      await loginCommand({}, h.deps);
      expect(h.cap.err).toContain(
        "login only uses --host, --url or GALAXY_URL from the environment",
      );
    });

    it("shows an ignored URL without its credentials, query, fragment or control characters", async () => {
      const h = harness({
        hostFromEnv: HOST_ARG,
        ignoredLoginHost: {
          source: "dotenv",
          url: "https://user:pw@other.example.org/galaxy?token=secret#frag",
        },
      });
      await loginCommand({}, h.deps);
      expect(h.cap.err).toContain("(https://other.example.org/galaxy)");
      for (const leak of ["user:pw", "pw@", "secret", "frag"]) {
        expect(h.cap.err).not.toContain(leak);
      }
    });

    it("strips terminal escapes from an ignored value that is not a URL", async () => {
      const h = harness({
        hostFromEnv: HOST_ARG,
        ignoredLoginHost: { source: "dotenv", url: "evil\x1b[2J\x07 host" + "x".repeat(500) },
      });
      await loginCommand({}, h.deps);
      // eslint-disable-next-line no-control-regex -- the point is that no control character survives
      expect(h.cap.err).not.toMatch(/[\x00-\x09\x0b-\x1f\x7f]/);
      expect(h.cap.err).toContain("evil[2J host");
      expect(h.cap.err).not.toContain("x".repeat(200));
    });

    it.each([
      [
        "when .env names the chosen host, even written differently",
        {
          hostFromEnv: HOST_ARG,
          ignoredLoginHost: { source: "dotenv" as const, url: `${HOST_ARG}/` },
        },
        {},
      ],
      [
        "with --host, which is named on purpose",
        { ignoredLoginHost: { source: "dotenv" as const, url: "https://other.example.org" } },
        { host: HOST_ARG },
      ],
    ])("stays quiet about .env %s", async (_when, setup, opts) => {
      const h = harness(setup);
      await loginCommand(opts, h.deps);
      expect(h.cap.err).not.toContain("Ignoring");
    });
  });
});

// A Galaxy can lack device login in three ways: a 404 for its metadata, a page that is not JSON, or
// metadata with no device endpoint. All three get one message and exit 76, EX_PROTOCOL, with the
// hint to paste a key instead. Broken metadata and metadata for another issuer are different
// faults, and get no such hint.
describe("login against a Galaxy with no device login", () => {
  const galaxyOf = useFakeGalaxies();

  /** Real discovery against the fake, so the wording follows what Galaxy actually sends. */
  async function login(mode: MetadataMode | "no-device") {
    const galaxy = await galaxyOf();
    if (mode === "no-device") galaxy.setDeviceFlow(false);
    else galaxy.setMetadataMode(mode);
    const h = harness();
    h.deps.discover = (u: BaseUrl, signal?: AbortSignal) => discover(u, { signal });
    const code = await loginCommand({ host: galaxy.baseUrl }, h.deps);
    return {
      code,
      err: h.cap.err,
      hint: `gxy auth login --host ${galaxy.baseUrl} --with-token`,
      galaxy,
      h,
    };
  }

  it.each(["not-found", "not-json", "no-device"] as const)(
    "exits 76 with the --with-token hint (%s)",
    async (mode) => {
      const { code, err, hint } = await login(mode);
      expect(code).toBe(76);
      expect(err).toContain("does not offer device login");
      expect(err).toContain(`Paste an API key instead: ${hint}`);
    },
  );

  // The reason names which of the ways it was, and nothing was set in motion: no code was asked
  // for, so there is no token to store or take back.
  it.each([
    ["not-found", "it publishes no OAuth metadata"],
    ["not-json", "it publishes no OAuth metadata"],
    ["no-device", "it may be switched off by its admins"],
  ] as const)("says why (%s), asks for no code and stores nothing", async (mode, why) => {
    const { err, galaxy, h } = await login(mode);
    expect(err).toContain(why);
    expect(err).not.toMatch(/One-time code|Waiting for approval|Logged in/);
    expect(galaxy.requestsTo("/oauth/device_authorization")).toEqual([]);
    expect(galaxy.pendingCodes()).toEqual([]);
    expect(h.store.putCalls).toEqual([]);
  });

  // A 503 for the metadata is a proxy answering while Galaxy restarts, not a Galaxy without device
  // login: it exits 69, EX_UNAVAILABLE, and still offers the pasted key as a way past it.
  it("calls a 503 for the metadata unreachable (69), not a Galaxy without device login", async () => {
    const { code, err, hint, galaxy, h } = await login("unavailable");
    expect(code).toBe(69);
    expect(err).toContain(`${galaxy.baseUrl} answered 503 when asked for its OAuth metadata.`);
    expect(err).toContain(`paste an API key instead: ${hint}`);
    expect(err).not.toContain("does not offer device login");
    expect(err).not.toMatch(/One-time code|Waiting for approval|Logged in/);
    expect(galaxy.requestsTo("/oauth/device_authorization")).toEqual([]);
    expect(h.store.putCalls).toEqual([]);
  });

  it("does not offer the hint for malformed metadata, which is a protocol problem", async () => {
    const { code, err } = await login("malformed");
    expect(code).toBe(76);
    expect(err).not.toContain("does not offer device login");
  });

  it("calls metadata for another issuer insecure, without the hint", async () => {
    const { code, err } = await login("wrong-issuer");
    expect(code).not.toBe(0);
    expect(err).toContain("different issuer");
    expect(err).not.toContain("does not offer device login");
  });
});

// A Galaxy whose proxy answers 5xx for the metadata path (usegalaxy.eu) is unreachable and exits 69,
// but a person can still paste a key, so that failure gets the hint `unsupported` gets. A failure to
// reach the server at all does not: `--with-token` would fail the same way.
describe("login when discovery fails with a network error", () => {
  const PROXY = { HTTPS_PROXY: "http://proxy.example.org:3128" };
  const hint = `gxy auth login --host ${HOST} --with-token`;

  it("adds the paste-a-key line when the server answered, and no proxy hint", async () => {
    const h = harness({ env: PROXY });
    h.knobs.discoverError = markAnswered(
      new AuthError(
        "network",
        "https://dev.galaxy.example.org answered HTTP 502 for its metadata.",
      ),
      502,
    );
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(69);
    expect(h.cap.err).toContain("answered HTTP 502 for its metadata.");
    expect(h.cap.err).toContain(`paste an API key instead: ${hint}`);
    expect(h.cap.err).not.toContain("NODE_USE_ENV_PROXY");
    expect(h.server.startedWith).toEqual([]);
  });

  // The metadata path is at the root of the origin and Galaxy may not be, so its 5xx alone does not
  // say that Galaxy is down. `/api/version` does, and then a pasted key would fail the same way.
  describe("and the version probe", () => {
    const run = async (probeError: AuthError | undefined) => {
      const h = harness();
      h.knobs.discoverError = markAnswered(new AuthError("network", "metadata: 503."), 503);
      h.knobs.probeError = probeError;
      return { code: await loginCommand({ host: HOST_ARG }, h.deps), err: h.cap.err };
    };

    it("says Galaxy is down, and nothing of a key, when that is a 5xx too", async () => {
      const { code, err } = await run(markAnswered(new AuthError("network", "It is down."), 503));
      expect(code).toBe(69);
      expect(err).toBe(`Logging in to ${HOST}…\n✗ It is down.\n`);
    });

    it.each([
      ["succeeds", undefined],
      ["finds no Galaxy", new AuthError("protocol", "not a Galaxy")],
      ["gets no answer", new AuthError("network", "no route")],
      ["is rate limited", markAnswered(new AuthError("network", "slow down"), 429)],
    ])("keeps the metadata failure and its hint when that %s", async (_what, probeError) => {
      const { code, err } = await run(probeError);
      expect(code).toBe(69);
      expect(err).toContain("✗ metadata: 503.");
      expect(err).toContain(`paste an API key instead: ${hint}`);
    });

    it("is cancelled by Ctrl-C", async () => {
      const h = harness();
      const ac = new AbortController();
      h.knobs.discoverError = markAnswered(new AuthError("network", "metadata: 503."), 503);
      h.deps.probe = () => {
        ac.abort();
        return new Promise(() => {});
      };
      expect(await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps)).toBe(130);
      expect(h.cap.err).toContain("Cancelled.");
      expect(h.cap.err).not.toContain("metadata: 503.");
    });
  });

  // A 429 is rate limiting, not a Galaxy without the feature: pasting a key would not help.
  it("adds no paste-a-key line for a 429, and no proxy hint", async () => {
    const h = harness({ env: PROXY });
    h.knobs.discoverError = markAnswered(
      new AuthError("network", "https://dev.galaxy.example.org answered 429 for its metadata."),
      429,
    );
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(69);
    expect(h.cap.err).toContain("answered 429 for its metadata.");
    expect(h.cap.err).not.toContain("--with-token");
    expect(h.cap.err).not.toContain("NODE_USE_ENV_PROXY");
    expect(h.server.startedWith).toEqual([]);
  });

  it("adds nothing when the server could not be reached, and keeps the proxy hint", async () => {
    const h = harness({ env: PROXY });
    h.knobs.discoverError = new AuthError("network", "Could not reach it: ECONNREFUSED.");
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(69);
    expect(h.cap.err).toContain("Could not reach it: ECONNREFUSED.");
    expect(h.cap.err).not.toContain("--with-token");
    expect(h.cap.err).toContain("NODE_USE_ENV_PROXY");
  });
});

// Denied on the approval page, against the real client and the fake Galaxy: the wait ends with 77,
// EX_NOPERM, and the reason. No token was issued, so there is nothing to store or take back.
describe("a device login denied on the approval page", () => {
  const galaxyOf = useFakeGalaxies();

  it("exits 77, says it was denied, and stores and revokes nothing", async () => {
    const galaxy = await galaxyOf();
    const h = harness();
    h.deps.now = () => new Date(); // the client dates its codes by the real clock
    h.deps.discover = (u: BaseUrl, signal?: AbortSignal) =>
      discover(u, { signal, minIntervalMs: 0 });
    const p = loginCommand({ host: galaxy.baseUrl }, h.deps);
    await vi.waitFor(() => {
      expect(galaxy.pendingCodes()).toHaveLength(1);
    });
    galaxy.deny(galaxy.pendingCodes()[0]!);
    expect(await p).toBe(77);
    expect(h.cap.err).toContain("The login was denied on the approval page.");
    expect(h.cap.err).not.toContain("Logged in");
    expect(galaxy.issuedTokens()).toEqual([]);
    expect(galaxy.requestsTo("/oauth/revoke")).toEqual([]);
    expect(h.store.putCalls).toEqual([]);
  });
});

// The server picks the approval URL and the CLI prints and opens it, so a Galaxy behind a
// misconfigured proxy must not be able to point people at another host (login.ts). The origin must
// match exactly: host, port and scheme, and plain http only to loopback. 76 is EX_PROTOCOL.
describe("the approval page must be on the Galaxy", () => {
  it.each([
    ["another host", "https://evil.example/login/device"],
    ["plain http on the same host", "http://dev.galaxy.example.org/login/device"],
    ["another port", "https://dev.galaxy.example.org:8443/login/device"],
    ["a non-http scheme", "javascript:alert(1)"],
    ["not a URL", "nonsense"],
  ])("refuses %s: nothing shown, opened or polled", async (_n, uri) => {
    const h = harness({ interactive: true });
    h.server.pending.verificationUri = uri;
    const waited = vi.spyOn(h.server.pending, "waitForApproval");
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(76);
    expect(h.cap.err).toContain("not an https page on it");
    expect(h.cap.err).toContain("--with-token");
    expect(h.cap.err).not.toContain("One-time code");
    expect(h.opened).toEqual([]);
    expect(waited).not.toHaveBeenCalled();
    expect(h.store.putCalls).toEqual([]);
  });

  // The WHATWG parser drops a tab or newline, so the check passes, but a launcher or a terminal
  // would see them: what is printed and opened is the parser's form.
  it("prints and opens the normalised URL, without a tab or newline the parser strips", async () => {
    const h = harness({ interactive: true });
    h.server.pending.verificationUri = "https://dev.galaxy.example.org/login/de\tvi\nce";
    h.server.pending.outcome = "hang";
    const ac = new AbortController();
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.cap.err).toContain("Waiting for approval");
    });
    expect(h.cap.err).toContain("Enter it at https://dev.galaxy.example.org/login/device\n");
    h.stdin.write("\n");
    await vi.waitFor(() => {
      expect(h.opened).toEqual(["https://dev.galaxy.example.org/login/device"]);
    });
    ac.abort();
    await p;
  });

  it("allows http to a loopback Galaxy, on its own origin", async () => {
    const h = harness();
    h.server.pending.verificationUri = "http://127.0.0.1:8080/login/device";
    expect(await loginCommand({ host: "http://127.0.0.1:8080" }, h.deps)).toBe(0);
    expect(h.cap.err).toContain("http://127.0.0.1:8080/login/device");
  });
});

// The caller hands `loginCommand` an `AbortSignal` (commands do not touch process signals), and
// every step either takes it or is raced against it. Each test cancels at a different step, since
// each is a different place to be left holding something: a code on the server, a token, a terminal
// in raw mode. 130 is 128 plus SIGINT's 2, the shell's code for a Ctrl-C. A real SIGINT is in
// e2e.int.test.ts.
describe("cancelling with Ctrl-C", () => {
  const expectCancelled = (h: ReturnType<typeof harness>, code: number) => {
    expect(code).toBe(130);
    expect(h.cap.err).toContain("Cancelled");
    expect(h.store.putCalls).toEqual([]);
    expect(h.cap.out).toBe("");
  };

  it("while waiting for approval", async () => {
    const h = harness();
    h.server.pending.outcome = "hang";
    const ac = new AbortController();
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.cap.err).toContain("Waiting for approval");
    });
    ac.abort();
    expectCancelled(h, await p);
  });

  // Ctrl-C can land as the token arrives. The client layer then revokes the token it cannot use
  // and rejects with an `AuthError` saying what became of it, not with the abort reason. If that
  // says the token is still valid, "Cancelled." alone would lose it.
  it("still shows what became of a token the client refused as the cancel landed", async () => {
    const h = harness();
    const ac = new AbortController();
    const message =
      "https://dev.galaxy.example.org sent a login token that gxy can't use: its expiry time is missing or invalid. " +
      "Revoking it failed, so revoke it in Galaxy's user preferences. Nothing was saved.";
    h.server.pending.waitForApproval = async () => {
      ac.abort();
      throw new RefusedTokenError(message);
    };
    expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
    // The command adds the way round, which only it knows how to spell.
    expect(h.cap.err).toContain(
      `${message} This is a problem on the server's side; you can log in with an API key instead: gxy auth login --host ${HOST} --with-token\nCancelled.`,
    );
    expect(h.server.revoked).toEqual([]);
  });

  // Only the refused-token error is worth showing after a cancel; any other error from the wait is
  // the cancel's own fallout.
  it("does not show another AuthError from the wait after a cancel", async () => {
    const h = harness();
    const ac = new AbortController();
    h.server.pending.waitForApproval = async () => {
      ac.abort();
      throw new AuthError("protocol", "SOMETHING-ELSE the server said.");
    };
    expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
    expect(h.cap.err).not.toContain("SOMETHING-ELSE");
  });

  it("does nothing when the signal is already aborted", async () => {
    const h = harness();
    const ac = new AbortController();
    ac.abort();
    expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
    expect(h.server.startedWith).toEqual([]);
  });

  it("during discovery, which is told to stop, so no device authorization starts", async () => {
    const h = harness();
    const ac = new AbortController();
    let seen: AbortSignal | undefined;
    h.deps.discover = (_b, signal) => ((seen = signal), never());
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(seen).toBeDefined();
    });
    ac.abort();
    expectCancelled(h, await p);
    expect(seen!.aborted).toBe(true);
    expect(h.server.startedWith).toEqual([]);
  });

  it("creates no server-side code when the cancel lands as discovery finishes", async () => {
    const h = harness();
    const ac = new AbortController();
    h.deps.discover = async () => {
      ac.abort();
      return h.server;
    };
    expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
    expect(h.server.startedWith).toEqual([]);
  });

  it("while the device authorization request is out", async () => {
    const h = harness();
    const ac = new AbortController();
    h.server.startDeviceLogin = (scopes) => (h.server.startedWith.push(scopes), never());
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.server.startedWith).toHaveLength(1);
    });
    ac.abort();
    expectCancelled(h, await p);
  });

  it("during whoami after approval, which is told to stop, and stores nothing", async () => {
    const h = harness();
    const ac = new AbortController();
    let seen: AbortSignal | undefined;
    h.deps.whoami = (_b, _t, signal) => ((seen = signal), never());
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(seen).toBeDefined();
    });
    ac.abort();
    expectCancelled(h, await p);
    expect(seen!.aborted).toBe(true);
  });

  it("without writing the store when the cancel lands as whoami answers", async () => {
    const h = harness();
    const ac = new AbortController();
    h.deps.whoami = async () => {
      ac.abort();
      return { username: "aioue" };
    };
    expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
  });

  // Once the server has issued a token, a Ctrl-C must still take it back: the revocation is a call
  // of its own, not the login's signal, which has aborted by then. (The in-process server refuses
  // a revoke handed an aborted signal, as the real one does.)
  describe("after the server has issued a token", () => {
    const tmp = useTempDir("gxy-lg-");
    /** Cancel while whoami is out, then return the result of the command. */
    async function cancelDuringWhoami(h: ReturnType<typeof harness>) {
      const ac = new AbortController();
      h.deps.whoami = () => (ac.abort(), never());
      return loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    }

    it("revokes it, and says it was cancelled and the token revoked", async () => {
      const h = harness();
      expectCancelled(h, await cancelDuringWhoami(h));
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err).toContain(
        "Cancelled; the token https://dev.galaxy.example.org had issued was revoked.",
      );
      expect(h.cap.err).not.toMatch(/could not be kept/);
      expect(h.cap.err).not.toContain("Cancelled.\n"); // said once
      expect(h.cap.err).not.toContain(FAKE_TOKEN);
    });

    it("revokes it when the cancel lands just as whoami answers", async () => {
      const h = harness();
      const ac = new AbortController();
      h.deps.whoami = async () => (ac.abort(), { username: "fake-user" });
      expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
    });

    it("revokes it when Ctrl-C lands during the keyring write, and stores nothing", async () => {
      const h = harness();
      const kr = new FakeKeyring();
      const { file, store } = realStore(tmp.path, kr);
      h.deps.store = store;
      const ac = new AbortController();
      kr.set = async () => {
        ac.abort();
        throw new Error("helper killed by SIGINT");
      };
      expectCancelled(h, await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps));
      expect(h.server.revoked).toEqual([FAKE_TOKEN]);
      expect(h.cap.err).not.toContain("Logged in");
      expect(h.cap.err).not.toContain("plain text");
      await expect(readFile(file.path, "utf8")).rejects.toMatchObject({ code: "ENOENT" });
    });

    it("says to revoke it by hand when that fails", async () => {
      const h = harness();
      h.server.revokeError = new Error("no route");
      expectCancelled(h, await cancelDuringWhoami(h));
      expect(h.cap.err).toContain(
        "Cancelled, but https://dev.galaxy.example.org had issued a token",
      );
      expect(h.cap.err).toContain("revoking it failed");
      expect(h.cap.err).toContain("user preferences");
    });

    it("says to revoke it by hand when the server cannot revoke", async () => {
      const h = harness();
      h.server.supportsRevocation = false;
      expectCancelled(h, await cancelDuringWhoami(h));
      expect(h.server.revoked).toEqual([]);
      expect(h.cap.err).toContain("cannot be revoked from here");
    });

    it("gives up on a revocation that never answers after 5 s", async () => {
      vi.useFakeTimers();
      try {
        const h = harness();
        h.server.revoke = () => never();
        const p = cancelDuringWhoami(h);
        await vi.advanceTimersByTimeAsync(5100);
        expectCancelled(h, await p);
        expect(h.cap.err).toContain("revoking it failed");
      } finally {
        vi.useRealTimers();
      }
    });
  });

  // The same, against the real client and a real Galaxy: the fake `AuthServer` above only proves
  // what login asks for, and the signal that broke this was baked into the real one by `discover`.
  describe("against a real Galaxy", () => {
    const galaxyOf = useFakeGalaxies();

    it("takes the token back when Ctrl-C lands during whoami, so it no longer works", async () => {
      const galaxy = await galaxyOf();
      const h = harness();
      const ac = new AbortController();
      h.deps.now = () => new Date(); // the client dates its codes by the real clock
      h.deps.discover = (u: BaseUrl, signal?: AbortSignal) =>
        discover(u, { signal, minIntervalMs: 0 });
      h.deps.whoami = () => (ac.abort(), never());
      const p = loginCommand({ host: galaxy.baseUrl, signal: ac.signal }, h.deps);
      await vi.waitFor(() => {
        expect(galaxy.pendingCodes()).toHaveLength(1);
      });
      galaxy.approve(galaxy.pendingCodes()[0]!);
      expectCancelled(h, await p);
      const [token] = galaxy.issuedTokens();
      expect(token).toBeDefined();
      expect(galaxy.isTokenValid(token!)).toBe(false);
      expect(h.cap.err).toContain("Cancelled; the token");
    });
  });

  // A token response with a huge `expires_in` once made `toISOString` throw after the token was issued.
  describe("with an absurd expires_in", () => {
    const galaxyOf = useFakeGalaxies();

    it("stores a valid expiry, capped", async () => {
      const galaxy = await galaxyOf();
      const h = harness();
      h.deps.now = () => new Date(); // the client dates its codes by the real clock
      h.deps.discover = (u: BaseUrl, signal?: AbortSignal) =>
        discover(u, { signal, minIntervalMs: 0 });
      const p = loginCommand({ host: galaxy.baseUrl }, h.deps);
      await vi.waitFor(() => {
        expect(galaxy.pendingCodes()).toHaveLength(1);
      });
      galaxy.approve(galaxy.pendingCodes()[0]!, { expiresIn: 1e20 });
      expect(await p).toBe(0);
      const expiresAt = [...h.store.logins.values()][0]?.expiresAt;
      expect(Number.isNaN(Date.parse(expiresAt!))).toBe(false);
    });
  });

  it("at the Galaxy URL prompt", async () => {
    const h = harness({ interactive: true });
    const ac = new AbortController();
    const p = loginCommand({ signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.cap.err).toContain("Galaxy URL");
    });
    ac.abort();
    expectCancelled(h, await p);
    // The prompt has no newline of its own, so "Cancelled." must not share its line.
    expect(h.cap.err).toMatch(/Galaxy URL \(for example https:\/\/usegalaxy\.org\): \nCancelled\./);
  });

  // The keyring write is the one step that can last (an unlock prompt), and Ctrl-C kills its helper.
  // That must cancel, not fall back to a plaintext token in hosts.yml with "Logged in".
  describe("during the keyring write", () => {
    const tmp = useTempDir("gxy-lg-");

    it("exits 130, says Cancelled and stores nothing", async () => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      const kr = new FakeKeyring();
      const { file, store } = realStore(tmp.path, kr);
      h.deps.store = store;
      const ac = new AbortController();
      kr.set = async () => {
        ac.abort();
        throw new Error("helper killed by SIGINT");
      };
      expect(
        await loginCommand({ host: HOST_ARG, withToken: true, signal: ac.signal }, h.deps),
      ).toBe(130);
      expect(h.cap.err).toContain("Cancelled.");
      expect(h.cap.err).not.toContain("Logged in");
      expect(h.cap.err).not.toContain("plain text");
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
      expect(h.cap.out).toBe("");
      await expect(readFile(file.path, "utf8")).rejects.toMatchObject({ code: "ENOENT" });
      expect(kr.data.size).toBe(0);
    });
  });

  it("while reading a piped key, before any whoami, leaving no listener on stdin", async () => {
    const h = harness(); // stdin stays open and empty
    const ac = new AbortController();
    const p = loginCommand({ host: HOST_ARG, withToken: true, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.cap.err).toContain("Logging in to");
    });
    ac.abort();
    expectCancelled(h, await p);
    expect(h.whoamiCalls).toEqual([]);
    expect(h.stdin.listenerCount("data")).toBe(0);
  });
});

describe("login --with-token", () => {
  it("reads the key from stdin, trims it, and stores a pasted login without using the device flow", async () => {
    const h = harness({ stdinText: `  ${FAKE_TOKEN}\n` });
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(0);
    expect(h.whoamiCalls).toEqual([{ baseUrl: HOST, token: FAKE_TOKEN }]);
    expect(h.store.putCalls[0]!.login).toMatchObject({
      method: "pasted",
      scopes: [],
      expiresAt: null,
      token: FAKE_TOKEN,
      username: "aioue",
    });
    expect(h.server.startedWith).toEqual([]);
    expect(h.cap.err).toContain("Logged in to https://dev.galaxy.example.org as aioue");
    expect(h.cap.out).toBe("");
  });

  it.each([
    ["empty", ""],
    ["blank", "  \n"],
    ["multi-line", "abc\ndef\n"],
  ])("refuses %s input", async (_n, text) => {
    const h = harness({ stdinText: text });
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(64);
    expect(h.store.putCalls).toEqual([]);
    expect(h.cap.err).not.toContain("abc");
  });

  it("exits 77 and stores nothing when Galaxy rejects the key", async () => {
    const h = harness({ stdinText: FAKE_TOKEN });
    h.knobs.whoami = new AuthError("not_logged_in", "Galaxy rejected the key.");
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(77);
    expect(h.store.putCalls).toEqual([]);
  });

  // The file is the person's to fix, not a bug in gxy: the message as it is, and 65, not "Unexpected error" and 70.
  it("reports a store that refuses its file with that message and 65, not as an unexpected error", async () => {
    const h = harness({ stdinText: FAKE_TOKEN });
    h.store.putError = new AuthError(
      "store",
      "Refusing to use /home/x/.config/gxy/hosts.yml: it is a symbolic link. Remove it or point GXY_CONFIG_DIR somewhere else.",
    );
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(65);
    expect(h.cap.err).toContain("Refusing to use /home/x/.config/gxy/hosts.yml");
    expect(h.cap.err).not.toContain("Unexpected error");
    expect(h.cap.err).not.toContain(FAKE_TOKEN);
  });

  it("names the certificate setting when Galaxy cannot be reached securely", async () => {
    const h = harness({ stdinText: FAKE_TOKEN });
    const tls = (async () => {
      throw new TypeError("fetch failed", {
        cause: Object.assign(new Error("self-signed certificate"), {
          code: "DEPTH_ZERO_SELF_SIGNED_CERT",
        }),
      });
    }) as unknown as typeof fetch;
    h.deps.whoami = createWhoami(tls);
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(69);
    expect(h.cap.err).toContain("NODE_EXTRA_CA_CERTS");
    expect(h.store.putCalls).toEqual([]);
  });

  describe("proxy hint on a network failure", () => {
    const HINT = "Node ignores it unless NODE_USE_ENV_PROXY=1 is also set";
    const failWith = async (
      env: Record<string, string>,
      err = new AuthError("network", "Could not reach it."),
    ) => {
      const h = harness({ env, stdinText: FAKE_TOKEN });
      h.deps.whoami = async () => {
        throw err;
      };
      const code = await loginCommand({ host: HOST_ARG, withToken: true }, h.deps);
      return { code, err: h.cap.err, out: h.cap.out };
    };

    it.each(["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"])(
      "names %s when it is set without NODE_USE_ENV_PROXY",
      async (name) => {
        const r = await failWith({ [name]: "http://proxy.example.org:3128" });
        expect(r.code).toBe(69);
        expect(r.err).toContain(`${name} is set, but ${HINT} (Node 22.21+ or 24+).`);
      },
    );

    it("is absent when NODE_USE_ENV_PROXY=1", async () => {
      const r = await failWith({
        HTTPS_PROXY: "http://proxy.example.org:3128",
        NODE_USE_ENV_PROXY: "1",
      });
      expect(r.code).toBe(69);
      expect(r.err).not.toContain(HINT);
    });

    it("is absent when no proxy variable is set", async () => {
      const r = await failWith({});
      expect(r.code).toBe(69);
      expect(r.err).not.toContain(HINT);
    });

    // The server answered (a 5xx, a 429), so an ignored proxy is not the cause.
    it("is absent when the server answered", async () => {
      const r = await failWith(
        { HTTPS_PROXY: "http://proxy.example.org:3128" },
        markAnswered(new AuthError("network", "https://x answered HTTP 503.")),
      );
      expect(r.code).toBe(69);
      expect(r.err).not.toContain(HINT);
    });

    it("is absent for an error that is not a network error", async () => {
      const r = await failWith(
        { HTTPS_PROXY: "http://proxy.example.org:3128" },
        new AuthError("not_logged_in", "Galaxy rejected the key."),
      );
      expect(r.code).toBe(77);
      expect(r.err).not.toContain(HINT);
    });

    it("never prints the proxy URL or its credentials", async () => {
      const r = await failWith({ HTTPS_PROXY: "http://user:secret@proxy.example.org:3128" });
      expect(r.err).toContain(HINT);
      for (const text of [r.err, r.out]) {
        expect(text).not.toContain("secret");
        expect(text).not.toContain("user:");
        expect(text).not.toContain("proxy.example.org");
      }
    });
  });

  describe("on a pipe", () => {
    it("does not prompt, even when otherwise interactive", async () => {
      const h = harness({ interactive: true, stdinText: FAKE_TOKEN });
      expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(0);
      expect(h.cap.err).not.toContain("Paste your Galaxy API key");
    });

    // An API key is tens of characters (stdin.ts), so a pipe that is far larger is not one, and is
    // refused before anything is sent to Galaxy.
    it("refuses more than 16 KiB with a usage error, before any whoami, without echoing it", async () => {
      const h = harness({ stdinText: "k".repeat(16 * 1024 + 1) });
      expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(64);
      expect(h.cap.err).toContain("16 KiB");
      expect(h.whoamiCalls).toEqual([]);
      expect(h.cap.err).not.toContain("kkkk");
    });
  });

  describe("at a terminal", () => {
    /**
     * A stdin that looks like a TTY and records raw mode. The terminal is restored when `raw` ends on
     * false: raw mode (no echo, no line editing) outlasts the process if it is left on.
     */
    function terminal() {
      const h = harness({ interactive: true });
      const raw: boolean[] = [];
      Object.assign(h.stdin, { isTTY: true, setRawMode: (m: boolean) => void raw.push(m) });
      return {
        h,
        raw,
        prompted: () =>
          vi.waitFor(() => {
            expect(h.cap.err).toContain("Paste your Galaxy API key");
          }),
      };
    }

    it("prompts on stderr, reads without echo, and restores the terminal", async () => {
      const { h, raw, prompted } = terminal();
      const p = loginCommand({ host: HOST_ARG, withToken: true }, h.deps);
      await prompted();
      h.stdin.write(`${FAKE_TOKEN}\r`);
      expect(await p).toBe(0);
      expect(raw.at(-1)).toBe(false);
      expect(h.whoamiCalls).toEqual([{ baseUrl: HOST, token: FAKE_TOKEN }]);
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
      expect(h.cap.out).toBe("");
    });

    // In raw mode Ctrl-C arrives as the character \x03, not as SIGINT, so the prompt has to cancel itself.
    it("cancels on Ctrl-C at the prompt: exit 130, nothing stored, terminal restored", async () => {
      const { h, raw, prompted } = terminal();
      const p = loginCommand({ host: HOST_ARG, withToken: true }, h.deps);
      await prompted();
      h.stdin.write("fake\x03");
      expect(await p).toBe(130);
      expect(raw.at(-1)).toBe(false);
      expect(h.cap.err).toContain("Cancelled.");
      expect(h.whoamiCalls).toEqual([]);
      expect(h.store.putCalls).toEqual([]);
    });

    it("restores the terminal when the abort signal fires instead", async () => {
      const { h, raw, prompted } = terminal();
      const ac = new AbortController();
      const p = loginCommand({ host: HOST_ARG, withToken: true, signal: ac.signal }, h.deps);
      await prompted();
      ac.abort();
      expect(await p).toBe(130);
      expect(raw.at(-1)).toBe(false);
    });

    it("restores the terminal when the key is refused", async () => {
      const { h, raw, prompted } = terminal();
      h.knobs.whoami = new AuthError("not_logged_in", "Galaxy rejected the key.");
      const p = loginCommand({ host: HOST_ARG, withToken: true }, h.deps);
      await prompted();
      h.stdin.write("fake-key\n");
      expect(await p).toBe(77);
      expect(raw.at(-1)).toBe(false);
    });

    // Ctrl-D, or Enter, on an empty prompt: "on stdin" would be the wrong place to say it was wanted.
    it("says no key was entered, not that stdin had none, when the prompt is left empty", async () => {
      const { h, raw, prompted } = terminal();
      const p = loginCommand({ host: HOST_ARG, withToken: true }, h.deps);
      await prompted();
      h.stdin.write("\x04");
      expect(await p).toBe(64);
      expect(raw.at(-1)).toBe(false);
      expect(h.cap.err).toContain("No API key entered");
      expect(h.cap.err).not.toContain("on stdin");
      expect(h.whoamiCalls).toEqual([]);
    });

    // The prompt goes to stderr. With stderr redirected (`2>log`, `| tee`) nobody sees it, and
    // reading stdin as a pipe would echo the typed key in cooked mode: so it is refused, not read.
    it("refuses, reading nothing, when stderr is not a terminal", async () => {
      const h = harness({ interactive: false });
      const raw: boolean[] = [];
      Object.assign(h.stdin, { isTTY: true, setRawMode: (m: boolean) => void raw.push(m) });
      h.stdin.write(`${FAKE_TOKEN}\n`);
      expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(64);
      expect(raw).toEqual([]);
      expect(h.cap.err).toContain("stdin is a terminal but stderr is not");
      expect(h.cap.err).toContain(`printf %s "$KEY" | gxy auth login --host ${HOST}`);
      expect(h.cap.err).not.toContain("Paste your Galaxy API key");
      expect(h.cap.err + h.cap.out).not.toContain(FAKE_TOKEN);
      expect(h.whoamiCalls).toEqual([]);
    });
  });
});

// An admin token is never written to the plaintext file unless `--insecure-storage` asks for it
// (login.ts), since a stolen one carries full admin rights. With no keyring it is refused with 77,
// after the warning, rather than quietly saved to a file.
// A login over one kept in the keyring, with the keyring switched off: replacing the record would
// orphan the old token, so login refuses (64), says how to proceed, and says nothing of success.
// The record of the earlier login is replaced, so `logout` could never find its token again.
describe("logging in again over an earlier login", () => {
  const OLD_TOKEN = "fake-token-earlier-987654321";
  const again = async (
    over: Partial<StoredLogin> = {},
    setUp: (h: Harness) => void = () => {},
    withToken = false,
    signal?: AbortSignal,
  ) => {
    const h = harness({
      stored: [fakeLogin({ token: OLD_TOKEN, ...over })],
      ...(withToken ? { stdinText: "fake-pasted-key\n" } : {}),
    });
    setUp(h);
    const code = await loginCommand({ host: HOST_ARG, withToken, signal }, h.deps);
    expect(h.cap.err + h.cap.out).not.toContain(OLD_TOKEN);
    return { h, code };
  };

  it.each([
    ["the device flow", false],
    ["a pasted key", true],
  ])("revokes the earlier device login's token after %s", async (_what, withToken) => {
    const { h, code } = await again({}, undefined, withToken);
    expect(code).toBe(0);
    expect(h.server.revoked).toEqual([OLD_TOKEN]);
    expect(h.cap.err).toContain("✓ Revoked the token of your earlier login");
  });

  it.each([
    ["a pasted key, which may be in use elsewhere", { method: "pasted", expiresAt: null }],
    ["a token that has expired", { expiresAt: "2026-11-01T00:00:00.000Z" }],
    ["the same token", { token: FAKE_TOKEN }],
  ] as const)("leaves alone, and says nothing of, %s", async (_what, over) => {
    const h = harness({ stored: [fakeLogin({ token: OLD_TOKEN, ...over })] });
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(0);
    expect(h.server.revoked).toEqual([]);
    expect(h.cap.err).not.toMatch(/earlier login/);
  });

  it.each([
    [
      "the revocation fails",
      (h: Harness) => (h.server.revokeError = new Error("server said no.")),
      "server said no",
      "may stay",
    ],
    [
      "the server cannot revoke",
      (h: Harness) => (h.server.supportsRevocation = false),
      `${HOST} does not offer token revocation`,
      "stays",
    ],
    [
      "the earlier token cannot be read",
      (h: Harness) => (h.store.replacedUnreadable = true),
      "it could not be read",
      "stays",
    ],
  ])("still logs in, and says the token stays valid, when %s", async (_what, setUp, why, stays) => {
    const { h, code } = await again({}, setUp);
    expect(code).toBe(0);
    expect(h.store.logins.get(HOST)?.token).toBe(FAKE_TOKEN);
    expect(h.cap.err).toContain(
      `! Could not revoke the token of your earlier login (${why}). It ${stays} valid until it expires (2026-11-06 18:42 UTC).`,
    );
  });

  it("does not wait for a server that never answers once Ctrl-C is pressed", async () => {
    const ac = new AbortController();
    const h = harness({ stored: [fakeLogin({ token: OLD_TOKEN })] });
    let asked: AbortSignal | undefined;
    h.server.revoke = (_token, signal) => {
      asked = signal;
      ac.abort();
      return never();
    };
    expect(await loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps)).toBe(130);
    expect(h.cap.err).toContain("earlier login (interrupted). It may stay valid");
    expect(h.store.logins.get(HOST)?.token).toBe(FAKE_TOKEN);
    expect(asked?.aborted).toBe(true); // or the request would keep the process alive
  });

  it("says what a cancelled login left behind in the keyring", async () => {
    const ac = new AbortController();
    const { h, code } = await again(
      {},
      (x) => {
        x.deps.store.put = (_login, opts) => {
          ac.abort();
          opts?.onLeftover?.("The earlier login may no longer work");
          return Promise.reject(new Error("cancelled"));
        };
      },
      false,
      ac.signal,
    );
    expect(code).toBe(130);
    expect(h.cap.err).toContain("! The earlier login may no longer work.\n");
  });

  it("keeps the earlier token working when the new login is not stored", async () => {
    const { h, code } = await again({}, (x) => (x.store.putError = new Error("disk full")));
    expect(code).not.toBe(0);
    expect(h.server.revoked).toEqual([FAKE_TOKEN]); // the new one
    expect(h.store.logins.get(HOST)?.token).toBe(OLD_TOKEN);
  });
});

describe("over a keyring login while GXY_NO_KEYRING is set", () => {
  const tmp = useTempDir("gxy-nk-");
  it("exits 64, stores nothing and leaves the old login as it was", async () => {
    const kr = new FakeKeyring();
    const { file, store } = realStore(tmp.path, kr);
    await store.put(fakeLogin());
    const before = await readFile(file.path, "utf8");
    const h = harness({ stdinText: "fake-token-second-0123456789\n" });
    h.deps.store = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(64);
    expect(h.cap.err).toContain("which GXY_NO_KEYRING switches off, so nothing was stored");
    expect(h.cap.err).toContain("Rerun without GXY_NO_KEYRING.");
    expect(h.cap.err).not.toMatch(/Logged in|plain text/);
    expect(h.cap.err + h.cap.out).not.toContain("fake-token-second");
    expect(await readFile(file.path, "utf8")).toBe(before);
    expect(kr.data.size).toBe(1);
  });
});

// What would stop a login being kept is found before the device flow issues a token, so none is
// issued and then revoked (or, if the revocation fails, left valid). Over the real store, since what
// the store refuses is its own rule. Each case checks that the server was asked for nothing and
// that `hosts.yml` and the keyring are as they were.
describe("a device login that the store would refuse", () => {
  const tmp = useTempDir("gxy-pf-");

  function overRealStore() {
    const kr = new FakeKeyring();
    const { file, store } = realStore(tmp.path, kr);
    const h = harness();
    h.deps.store = store;
    return { h, kr, file, store };
  }
  const nothingAsked = (h: ReturnType<typeof harness>) => {
    expect(h.server.startedWith).toEqual([]);
    expect(h.server.revoked).toEqual([]);
    expect(h.whoamiCalls).toEqual([]);
  };

  it("over a keyring login while GXY_NO_KEYRING is set: exits 64 and asks the server for nothing", async () => {
    const { h, kr, file, store } = overRealStore();
    await store.put(fakeLogin());
    const before = await readFile(file.path, "utf8");
    h.deps.store = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(64);
    expect(h.cap.err).toContain("which GXY_NO_KEYRING switches off, so nothing was stored");
    expect(h.cap.err).toContain("Rerun without GXY_NO_KEYRING.");
    expect(h.cap.err).not.toMatch(/WDJB|Requesting access|Logged in|plain text/);
    nothingAsked(h);
    expect(await readFile(file.path, "utf8")).toBe(before);
    expect(kr.data.size).toBe(1);
  });

  it("over a file login while GXY_NO_KEYRING is set: goes ahead", async () => {
    const { h, file, store } = overRealStore();
    await store.put(fakeLogin(), { insecureStorage: true });
    h.deps.store = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(0);
    expect(h.server.startedWith).toHaveLength(1);
  });

  it("over a login a newer gxy wrote: exits 65, says so, and asks the server for nothing", async () => {
    const { h, file } = overRealStore();
    await mkdir(file.dir, { mode: 0o700 });
    await writeFile(
      file.path,
      `hosts:\n  ${HOST}:\n    username: u\n    method: pasted\n    storage: vault\n    obtained_at: "2026-11-06T10:44:00.000Z"\n`,
      { mode: 0o600 },
    );
    const before = await readFile(file.path, "utf8");
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(65);
    expect(h.cap.err).toContain("written by a newer version of gxy");
    nothingAsked(h);
    expect(await readFile(file.path, "utf8")).toBe(before);
  });

  it("with a hosts.yml that is not YAML: exits 65 naming the file, asks the server for nothing, and leaves the file as it was", async () => {
    const { h, file } = overRealStore();
    await mkdir(file.dir, { mode: 0o700 });
    await writeFile(file.path, "hosts: [this, is: not valid\n", { mode: 0o600 });
    const before = await readFile(file.path, "utf8");
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(65);
    expect(h.cap.err).toContain(file.path);
    expect(h.cap.err).toContain("Fix or delete it");
    expect(h.cap.err).not.toContain("Unexpected error");
    nothingAsked(h);
    expect(await readFile(file.path, "utf8")).toBe(before);
  });

  it("is asked before discovery, so nothing reaches the network either", async () => {
    const h = harness();
    h.store.preflightError = new AuthError("store", "cannot read hosts.yml");
    let discovered = 0;
    h.deps.discover = async () => {
      discovered += 1;
      return h.server;
    };
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(65);
    expect(discovered).toBe(0);
    expect(h.store.preflightCalls).toEqual([HOST]);
    expect(h.cap.err).toContain("cannot read hosts.yml");
  });

  it("is not asked for a pasted key, whose key exists already", async () => {
    const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
    expect(await loginCommand({ host: HOST_ARG, withToken: true }, h.deps)).toBe(0);
    expect(h.store.preflightCalls).toEqual([]);
  });

  it("a Ctrl-C while it is being asked ends the command with 130", async () => {
    const h = harness();
    const ac = new AbortController();
    h.deps.store.preflight = () => new Promise(() => undefined);
    const p = loginCommand({ host: HOST_ARG, signal: ac.signal }, h.deps);
    await vi.waitFor(() => {
      expect(h.cap.err).toContain("Logging in to");
    });
    ac.abort();
    expect(await p).toBe(130);
    expect(h.cap.err).toContain("Cancelled.");
    nothingAsked(h);
  });
});

describe("tokens that carry admin rights", () => {
  const admin = { username: "root", isAdmin: true };

  it("get a warning, printed once, and the login is still stored", async () => {
    const h = harness();
    h.knobs.whoami = admin;
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(0);
    expect(
      h.cap.err.match(/full admin rights on https:\/\/dev\.galaxy\.example\.org/g),
    ).toHaveLength(1);
    expect(h.store.logins.size).toBe(1);
    // The admin put is what makes the store refuse a plaintext fallback.
    expect(h.store.putCalls[0]!.opts).toMatchObject({ requireKeyring: true });
  });

  // Both ways of logging in end in one shared step (login.ts, `storeLogin`); this pins what it
  // hands the store for an admin, whichever way they came.
  it.each([
    ["pasted", true],
    ["device", false],
  ])(
    "(%s) are stored with requireKeyring and the signal, without --insecure-storage",
    async (_how, withToken) => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      h.knobs.whoami = admin;
      const ac = new AbortController();
      expect(await loginCommand({ host: HOST_ARG, withToken, signal: ac.signal }, h.deps)).toBe(0);
      expect(h.store.putCalls).toHaveLength(1);
      expect(h.store.putCalls[0]!.opts).toEqual({
        insecureStorage: undefined,
        requireKeyring: true,
        signal: ac.signal,
        onLeftover: expect.any(Function) as unknown,
      });
    },
  );

  it("do not make an ordinary user's login warn", async () => {
    const h = harness();
    await loginCommand({ host: HOST_ARG }, h.deps);
    expect(h.cap.err).not.toContain("admin rights");
    expect(h.store.putCalls[0]!.opts?.requireKeyring).toBeUndefined();
  });

  it.each([
    ["device", false],
    ["pasted", true],
  ])(
    "(%s) are refused with 77, after the warning, when there is no keyring",
    async (_how, withToken) => {
      const h = harness({ stdinText: `${FAKE_TOKEN}\n` });
      h.store.keyringAvailable = false;
      h.knobs.whoami = admin;
      expect(await loginCommand({ host: HOST_ARG, withToken }, h.deps)).toBe(77);
      expect(h.store.logins.size).toBe(0);
      const warned = h.cap.err.indexOf("full admin rights");
      expect(warned).toBeGreaterThanOrEqual(0);
      expect(h.cap.err.indexOf(REFUSED_WITHOUT_KEYRING)).toBeGreaterThan(warned);
      expect(h.cap.err).not.toContain(FAKE_TOKEN);
    },
  );

  it("are kept in the file when --insecure-storage says so", async () => {
    const h = harness();
    h.store.keyringAvailable = false;
    h.knobs.whoami = admin;
    expect(await loginCommand({ host: HOST_ARG, insecureStorage: true }, h.deps)).toBe(0);
    expect(h.store.logins.get(HOST)?.storage).toBe("file");
    expect(h.store.putCalls[0]!.opts).toMatchObject({
      insecureStorage: true,
      requireKeyring: true,
    });
  });

  it("do not stop an ordinary user falling back to the file", async () => {
    const h = harness();
    h.store.keyringAvailable = false;
    expect(await loginCommand({ host: HOST_ARG }, h.deps)).toBe(0);
    expect(h.store.logins.size).toBe(1);
  });

  it("add their warning to a pasted key's own no-expiry warning", async () => {
    const plain = harness({ stdinText: `${FAKE_TOKEN}\n` });
    await loginCommand({ host: HOST_ARG, withToken: true }, plain.deps);
    expect(plain.cap.err).toContain("no expiry");
    expect(plain.cap.err).not.toContain("admin rights");

    const root = harness({ stdinText: `${FAKE_TOKEN}\n` });
    root.knobs.whoami = admin;
    await loginCommand({ host: HOST_ARG, withToken: true }, root.deps);
    expect(root.cap.err).toContain("admin rights");
    expect(root.cap.err).toContain("no expiry");
  });
});
