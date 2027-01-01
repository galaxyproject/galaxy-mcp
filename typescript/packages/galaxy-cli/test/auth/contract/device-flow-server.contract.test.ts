/**
 * The server contract for `gxy auth login`'s device flow (checks.ts), run against a Galaxy.
 *
 * By default it runs against the in-repo fake Galaxy, to show that the fake honours the contract.
 * That is what CI does. Set `GXY_CONTRACT_GALAXY_URL` to run it against a real Galaxy instead, and
 * it fails, saying what is wrong, wherever that Galaxy does not meet the contract.
 *
 *   GXY_CONTRACT_GALAXY_URL   The Galaxy's base URL, e.g. https://galaxy.example.org or
 *                             https://example.org/galaxy. Switches the suite to that Galaxy.
 *   GXY_CONTRACT_DEVICE_LOGIN Set to 1 to get a token by running a device login: the suite prints a
 *                             code and a URL on stderr, and you approve it in a browser. This is
 *                             the only way to see the `token_type` the server really answers.
 *   GXY_CONTRACT_SCOPE        The scope that login asks for. The token has to be able to read
 *                             /api/users/current. Without it none is asked for, as gxy does.
 *   GXY_CONTRACT_TOKEN        Instead, a token you already hold. `GXY_CONTRACT_TOKEN_TYPE` is the
 *                             `token_type` its response carried; without it the type check is skipped.
 *   GXY_CONTRACT_ALLOW_REVOKE Set to 1 to let the suite revoke that token. Revocation kills it, and
 *                             where the token is a user's API key it kills the key everywhere.
 *
 * The whole contract, on a test Galaxy that issues a token per login (never one where the token is
 * the user's API key, since this revokes it). Without ALLOW_REVOKE the revocation check is SKIPPED,
 * a green run says nothing about it, and the token of the login stays valid (the suite says so at the
 * end). `enable_oauth_device_flow` has to be on in galaxy.yml:
 *
 *   GXY_CONTRACT_GALAXY_URL=<url> GXY_CONTRACT_DEVICE_LOGIN=1 GXY_CONTRACT_ALLOW_REVOKE=1 \
 *     pnpm --filter @galaxyproject/galaxy-cli exec vitest run test/auth/contract
 *
 * The proxy and TLS variables are cleared for tests (leaky-env.ts), so a Galaxy behind a proxy or a
 * private CA is not reachable from here.
 */
import { inspect, stripVTControlCharacters } from "node:util";
import { afterAll, beforeAll, describe, expect, inject, it } from "vitest";
import {
  startFakeGalaxy,
  type Approval,
  type FakeGalaxy,
  type FakeGalaxyOptions,
} from "../../support/fake-galaxy";
import {
  ContractViolation,
  checkRevocationAdvertised,
  checkRevocationWorks,
  checkTokenTypeHonest,
  fetchMetadata,
  obtainGrant,
  type Grant,
  type Metadata,
} from "./checks";

/** A Galaxy that meets the whole contract. The fake refuses Bearer otherwise, as Galaxy does today. */
const COMPLETE: FakeGalaxyOptions = { acceptBearer: true };

const REAL_URL = process.env.GXY_CONTRACT_GALAXY_URL?.replace(/\/+$/, "");

/** GXY_CONTRACT_TOKEN, which global-setup.ts takes out of the environment. */
const heldToken = inject("gxyContractToken");

/** What the checks run against: a base URL, and a way to get a token from it, if there is one. */
interface Target {
  baseUrl: string;
  /** A token response from this server, or why there is none. Fetched once and shared. */
  grant(): Promise<Grant | { skip: string }>;
  /** Whether the suite may revoke the token it was given. */
  mayRevoke: boolean;
  /** Told that the token was revoked, once the check for it has passed. */
  onRevoked?(): void;
  /** Called at the end, whatever failed. */
  close?(): Promise<void> | void;
}

/** The fake can be polled as fast as it answers. */
const FAST = { sleep: () => Promise.resolve() };

/** Approve a device login on the fake as soon as it asks. */
const grantFromFake = (galaxy: FakeGalaxy, approval?: Approval) => async (metadata: Metadata) =>
  obtainGrant(
    metadata,
    ({ user_code }) => {
      galaxy.approve(user_code, approval);
    },
    { timeoutMs: 10_000, ...FAST },
  );

function realTarget(baseUrl: string): Target {
  let memo: Promise<Grant | { skip: string }> | undefined;
  let liveToken = false;
  return {
    baseUrl,
    onRevoked: () => void (liveToken = false),
    close: () => {
      if (liveToken)
        process.stderr.write(
          `\n[contract] The token from this login was not shown to be revoked, so it may still work. If this Galaxy issues a token per login, delete it in the user's preferences.\n`,
        );
    },
    mayRevoke: process.env.GXY_CONTRACT_ALLOW_REVOKE === "1",
    grant: () =>
      (memo ??= (async () => {
        const token = heldToken;
        if (token)
          return {
            access_token: token,
            ...(process.env.GXY_CONTRACT_TOKEN_TYPE
              ? { token_type: process.env.GXY_CONTRACT_TOKEN_TYPE }
              : {}),
          };
        if (process.env.GXY_CONTRACT_DEVICE_LOGIN !== "1")
          return {
            skip: "set GXY_CONTRACT_DEVICE_LOGIN=1 or GXY_CONTRACT_TOKEN to get a token",
          };
        const metadata = await fetchMetadata(baseUrl);
        const grant = await obtainGrant(
          metadata,
          (d) => {
            const code = stripVTControlCharacters(d.user_code).replace(/\p{C}/gu, "");
            process.stderr.write(
              `\n[contract] Approve the device login: open ${d.verification_uri} and enter ${code}\n`,
            );
          },
          { scope: process.env.GXY_CONTRACT_SCOPE },
        );
        liveToken = true;
        return grant;
      })()),
  };
}

/** The checks, in order: revocation last, since it kills the token the others use. */
function contract(describeName: string, make: () => Promise<Target>) {
  // eslint-disable-next-line vitest/valid-title -- the title is this helper's parameter
  describe(describeName, () => {
    let target: Target;
    beforeAll(async () => {
      target = await make();
    }, 30_000);
    afterAll(async () => {
      await target.close?.();
    });
    const metadata = () => fetchMetadata(target.baseUrl);

    // 40 s: a request is given 30, and a slow Galaxy should fail with what it did, not a timeout.
    it(
      "serves its metadata at the RFC 8414 location for its issuer",
      { timeout: 40_000 },
      async () => {
        // The check compares the issuer itself, as gxy does: "https://host/" for "https://host" is fine.
        await expect(metadata()).resolves.toBeDefined();
      },
    );

    it("advertises a revocation_endpoint in its metadata", { timeout: 40_000 }, async () => {
      const m = await metadata();
      expect(() => {
        checkRevocationAdvertised(m);
      }).not.toThrow();
    });

    it(
      "answers a token_type that the token is accepted under",
      { timeout: 20 * 60_000 },
      async ({ skip }) => {
        const g = await target.grant();
        if ("skip" in g) return skip(g.skip);
        if (g.token_type === undefined && REAL_URL && heldToken)
          return skip("with GXY_CONTRACT_TOKEN, set GXY_CONTRACT_TOKEN_TYPE as well");
        await expect(checkTokenTypeHonest(target.baseUrl, g)).resolves.toBeUndefined();
      },
    );

    it(
      "revokes an issued token (RFC 7009), after which it is rejected",
      { timeout: 20 * 60_000 },
      async ({ skip }) => {
        if (!target.mayRevoke)
          return skip("revoking kills the token: set GXY_CONTRACT_ALLOW_REVOKE=1");
        const g = await target.grant();
        if ("skip" in g) return skip(g.skip);
        await expect(
          checkRevocationWorks(target.baseUrl, await metadata(), g),
        ).resolves.toBeUndefined();
        target.onRevoked?.();
      },
    );
  });
}

// Against the fake, at the root and under a prefix (the path-inserted form of the metadata).
describe.skipIf(REAL_URL)("the in-repo fake Galaxy meets the contract", () => {
  for (const pathPrefix of [undefined, "/galaxy"]) {
    contract(pathPrefix ? `served under ${pathPrefix}` : "served at the root", async () => {
      const galaxy = await startFakeGalaxy({ ...COMPLETE, pathPrefix });
      let memo: Promise<Grant> | undefined;
      return {
        close: () => galaxy.close(),
        baseUrl: galaxy.baseUrl,
        mayRevoke: true,
        grant: () => (memo ??= fetchMetadata(galaxy.baseUrl).then(grantFromFake(galaxy))),
      };
    });
  }
});

// Against a real Galaxy, when GXY_CONTRACT_GALAXY_URL names one.
if (REAL_URL) contract(`the Galaxy at ${REAL_URL}`, () => Promise.resolve(realTarget(REAL_URL)));

// -------------------------------------------------------------------------------------------------
// NEGATIVE CONTROLS. These test the checks, not a server we support: each runs a check against a
// fake that has been deliberately broken in the way the check is for, and asserts that the check
// reports exactly that defect. Without them a check that always passed would look the same as a
// server that met the contract.
// -------------------------------------------------------------------------------------------------
describe.skipIf(REAL_URL)(
  "negative controls: the checks catch a deliberately broken server",
  () => {
    const open: FakeGalaxy[] = [];
    afterAll(async () => {
      await Promise.all(open.map((g) => g.close()));
    });
    const broken = async (options: FakeGalaxyOptions) => {
      const g = await startFakeGalaxy({ ...COMPLETE, ...options });
      open.push(g);
      return g;
    };
    it("metadata only inside the prefix: the metadata check says RFC 8414 §3.1 and names the prefix", async () => {
      const g = await broken({
        pathPrefix: "/galaxy",
      });
      g.setMetadataMode("not-found");
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(ContractViolation);
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(
        /RFC 8414 §3\.1: expected .*HTTP 404.*only inside the prefix/,
      );
    });

    it("metadata that names another issuer: the metadata check says RFC 8414 §3.3", async () => {
      const g = await broken({});
      g.setMetadataMode("wrong-issuer");
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(/RFC 8414 §3\.3/);
    });

    it("no revocation_endpoint: the advertisement check says so", async () => {
      const g = await broken({ revocationEndpoint: false });
      const metadata = await fetchMetadata(g.baseUrl);
      expect(() => {
        checkRevocationAdvertised(metadata);
      }).toThrow(/gxy needs RFC 7009.*no "revocation_endpoint"/);
    });

    it("a revocation endpoint that does not exist: the revocation check says RFC 7009 §2.2", async () => {
      const g = await broken({});
      g.setMetadataOverrides({
        revocation_endpoint: `${g.baseUrl}/oauth/nowhere`,
      });
      const metadata = await fetchMetadata(g.baseUrl);
      const grant = await grantFromFake(g)(metadata);
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /RFC 7009 §2\.2.*HTTP 404/,
      );
    });

    const grantAndMetadata = async (g: FakeGalaxy, approval?: Approval) => {
      const metadata = await fetchMetadata(g.baseUrl);
      return { metadata, grant: await grantFromFake(g, approval)(metadata) };
    };
    /** What a check that could not be made says: an `Error`, and no verdict on the server. */
    const unsettled = async (p: Promise<unknown>) => {
      const e: unknown = await p.then(
        () => "it passed",
        (reason: unknown) => reason,
      );
      return e instanceof Error && !(e instanceof ContractViolation) ? e.message : e;
    };

    it("a revocation endpoint that does nothing: the revocation check says the token still works", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      g.setRoute("POST", "/oauth/revoke", { status: 200, body: "" });
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /RFC 7009 §2\.2.*still identifies a user after the revocation/,
      );
      expect(g.isTokenValid(grant.access_token)).toBe(true);
    });

    it("a server that breaks after the revocation: the check does not take a 503 for a rejected token", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      g.setRoute("POST", "/oauth/revoke", () => {
        g.setUsersCurrentStatus(503);
        return { status: 200, body: "" };
      });
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /HTTP 503.*settles nothing/,
      );
    });

    it("a revocation endpoint that redirects: the token is not sent on", async () => {
      const g = await broken({});
      const other = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      g.setRedirect("/oauth/revoke", `${other.baseUrl}/oauth/revoke`, 307);
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /RFC 7009 §2\.2.*HTTP 307/,
      );
      expect(other.requests).toHaveLength(0);
    });

    it.each(["device_authorization_endpoint", "token_endpoint", "revocation_endpoint"])(
      "a %s on another origin: the metadata check refuses it",
      async (field) => {
        const g = await broken({});
        g.setMetadataOverrides({ [field]: "https://elsewhere.example/oauth" });
        await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(
          new RegExp(`gxy's own rule: "${field}" is https://elsewhere`),
        );
      },
    );

    it("grant types without the device grant: the metadata check says RFC 8414 §2", async () => {
      const g = await broken({});
      g.setMetadataOverrides({ grant_types_supported: ["authorization_code"] });
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(/RFC 8414 §2.*device_code/);
    });

    it("a token that is someone else's as Bearer: the token_type check names both users", async () => {
      const g = await broken({});
      const { grant } = await grantAndMetadata(g);
      g.setRoute("GET", "/api/users/current", (req) => ({
        status: 200,
        body: JSON.stringify({
          id: "1",
          username: req.headers.authorization ? "mallory" : "fake-user",
        }),
      }));
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(
        /"mallory" as Bearer but "fake-user" as x-api-key/,
      );
    });

    it("a revoked token that still works as Bearer: the revocation check says so", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      let revoked = false;
      g.setRoute("POST", "/oauth/revoke", () => {
        revoked = true;
        return { status: 200, body: "" };
      });
      g.setRoute("GET", "/api/users/current", (req) => ({
        status: 200,
        body: revoked && !req.headers.authorization ? "{}" : `{"id":"1","username":"fake-user"}`,
      }));
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /RFC 7009 §2\.2.*still identifies a user as Bearer/,
      );
    });

    it("a second revocation that is refused: the revocation check says RFC 7009 §2.2", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      let calls = 0;
      g.setRoute("POST", "/oauth/revoke", () => ({ status: ++calls === 1 ? 200 : 400, body: "" }));
      g.setRoute("GET", "/api/users/current", () => ({
        status: 200,
        body: calls > 0 ? "{}" : `{"id":"1","username":"fake-user"}`,
      }));
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /already revoked answered HTTP 400/,
      );
    });

    it("a 403 after the revocation: rejected if Galaxy says it is nobody's, unsettled if not", async () => {
      const nobody = await broken({});
      const a = await grantAndMetadata(nobody);
      nobody.setInvalidKeyResponse("forbidden");
      await expect(
        checkRevocationWorks(nobody.baseUrl, a.metadata, a.grant),
      ).resolves.toBeUndefined();

      const g = await broken({});
      const b = await grantAndMetadata(g);
      g.setRoute("POST", "/oauth/revoke", () => {
        g.setUsersCurrentStatus(403, { err_code: 403005 });
        return { status: 200, body: "" };
      });
      await expect(checkRevocationWorks(g.baseUrl, b.metadata, b.grant)).rejects.toThrow(
        /403005.*GXY_CONTRACT_SCOPE/,
      );
    });

    // What Galaxy itself answers once the token is gone.
    it("a 401 after the revocation: the token is rejected, as it should be", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      g.setRoute("GET", "/api/users/current", () =>
        g.requestsTo("/oauth/revoke").length > 0
          ? { status: 401, body: '{"err_code":401001}' }
          : { body: '{"id":"1","username":"fake-user"}' },
      );
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).resolves.toBeUndefined();
      expect(g.requestsTo("/oauth/revoke")).toHaveLength(2);
    });

    it("a user record without an id: the check says gxy takes it for no user", async () => {
      const g = await broken({});
      const { grant } = await grantAndMetadata(g);
      g.setRoute("GET", "/api/users/current", { body: '{"username":"fake-user"}' });
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(/gives no "id"/);
    });

    it.each(["html", "redirect"] as const)(
      "an address that is no Galaxy (%s for its version): the token is not sent there",
      async (mode) => {
        const g = await broken({});
        const { metadata, grant } = await grantAndMetadata(g);
        g.setVersionMode(mode);
        for (const check of [
          checkTokenTypeHonest(g.baseUrl, grant),
          checkRevocationWorks(g.baseUrl, metadata, grant),
        ])
          await expect(check).rejects.toThrow(/without a Galaxy version.*No token was sent/);
        expect(g.requestsTo("/api/users/current")).toHaveLength(0);
      },
    );

    it("a token that is not plain text: not sent, and not shown", async () => {
      const g = await broken({});
      const token = "fake-SECRET\nfake-SECRET";
      const e: unknown = await checkTokenTypeHonest(g.baseUrl, { access_token: token }).catch(
        (reason: unknown) => reason,
      );
      const issued: unknown = await grantAndMetadata(g, {
        tokenResponse: { access_token: token },
      }).catch((reason: unknown) => reason);
      expect(issued).toBeInstanceOf(ContractViolation);
      for (const error of [e, issued]) {
        expect((error as Error).message).toContain("cannot go in a header");
        expect(inspect(error)).not.toContain("SECRET");
      }
      expect(g.requestsTo("/api/users/current")).toHaveLength(0);
    });

    // An outage is no verdict on the server, whichever request meets it.
    it("a 503 or a dropped connection settles nothing", async () => {
      const g = await broken({});
      const { metadata, grant } = await grantAndMetadata(g);
      let revocations = 0;
      g.setRoute("POST", "/oauth/revoke", () => ({ status: ++revocations === 1 ? 503 : 200 }));
      const revoking = () => unsettled(checkRevocationWorks(g.baseUrl, metadata, grant));
      expect(await revoking()).toMatch(/HTTP 503.*revoke the token,/);
      revocations = -1;
      g.setRoute("GET", "/api/users/current", () => ({
        body: revocations < 0 ? '{"id":"1","username":"fake-user"}' : "{}",
      }));
      g.setRoute("POST", "/oauth/revoke", () => ({ status: ++revocations === 0 ? 200 : 503 }));
      expect(await revoking()).toMatch(/HTTP 503.*revoke the token again/);
      g.setDeviceAuthorizationOverride({ status: 503, body: "" });
      expect(await unsettled(obtainGrant(metadata, () => undefined))).toMatch(
        /HTTP 503.*login code/,
      );
      g.setVersionOverride({ status: 503, body: "" });
      expect(await unsettled(checkTokenTypeHonest(g.baseUrl, grant))).toMatch(/HTTP 503.*version/);
      g.setMetadataMode("unavailable");
      expect(await unsettled(fetchMetadata(g.baseUrl))).toMatch(/HTTP 503.*metadata/);
      const gone = await startFakeGalaxy();
      await gone.close();
      expect(await unsettled(fetchMetadata(gone.baseUrl))).toMatch(/fetch failed/);
    });

    it("a token Galaxy does not know: nothing is revoked, and the check does not pass", async () => {
      const g = await broken({});
      const metadata = await fetchMetadata(g.baseUrl);
      await expect(
        checkRevocationWorks(g.baseUrl, metadata, { access_token: "fake-unknown" }),
      ).rejects.toThrow(/does not know the token/);
      expect(g.requests.filter((r) => r.url.endsWith("/oauth/revoke"))).toHaveLength(0);
    });

    it("a redirect when asked whose the token is: the token is not sent on", async () => {
      const g = await broken({});
      const other = await broken({});
      const { grant } = await grantAndMetadata(g);
      g.setRedirect("/api/users/current", `${other.baseUrl}/api/users/current`, 307);
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(/HTTP 307/);
      expect(other.requests).toHaveLength(0);
    });

    it("plain http to another machine: refused before anything is sent, a token you hold too", async () => {
      const url = "http://galaxy.invalid";
      for (const check of [
        fetchMetadata(url),
        checkTokenTypeHonest(url, { access_token: "fake-token" }),
      ])
        await expect(check).rejects.toThrow(/gxy's own rule.*plain http/);
    });

    it("metadata that is not JSON: the metadata check says RFC 8414 §3.2", async () => {
      const g = await broken({});
      g.setMetadataMode("malformed");
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(/RFC 8414 §3\.2.*not with JSON/);
    });

    it.each([
      ["device_authorization_endpoint", /RFC 8628 §4/],
      ["token_endpoint", /RFC 8414 §2/],
    ])("no %s: the metadata check says so", async (field, rfc) => {
      const g = await broken({});
      g.setMetadataOverrides({ [field]: undefined });
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(rfc);
    });

    const deviceResponse = (g: FakeGalaxy, fields: Record<string, unknown>) => {
      g.setDeviceAuthorizationOverride({
        status: 200,
        body: JSON.stringify({
          device_code: "fake-device-code",
          user_code: "FAKE-0001",
          verification_uri: `${g.baseUrl}/oauth/device`,
          expires_in: 600,
          interval: 0.01,
          ...fields,
        }),
      });
    };

    it.each(["https://elsewhere.example/oauth/device", "javascript:alert(1)", "not a URL"])(
      "a code to be entered at %s: the login stops before anyone is sent there",
      async (verification_uri) => {
        const g = await broken({});
        deviceResponse(g, { verification_uri });
        let sent = false;
        await expect(
          obtainGrant(await fetchMetadata(g.baseUrl), () => void (sent = true)),
        ).rejects.toThrow(/gxy's own rule: the code is to be entered at/);
        expect(sent).toBe(false);
      },
    );

    it.each(["device_code", "user_code", "verification_uri", "expires_in"])(
      "a device response without %s: the login says RFC 8628 §3.2",
      async (field) => {
        const g = await broken({});
        deviceResponse(g, { [field]: undefined });
        await expect(obtainGrant(await fetchMetadata(g.baseUrl), () => undefined)).rejects.toThrow(
          new RegExp(`RFC 8628 §3\\.2.*"${field}"`),
        );
      },
    );

    it("a device request that is refused, or answered without a JSON object: the login says RFC 8628 §3.2", async () => {
      const g = await broken({});
      const metadata = await fetchMetadata(g.baseUrl);
      for (const [answer, says] of [
        [{ status: 400, body: "{}" }, /RFC 8628 §3\.2.*HTTP 400/],
        [{ status: 200, body: '"text"' }, /RFC 8628 §3\.2.*without a JSON object/],
      ] as const) {
        g.setDeviceAuthorizationOverride(answer);
        await expect(obtainGrant(metadata, () => undefined)).rejects.toThrow(says);
      }
    });

    // gxy ends the login on each of these. A server that fills its models in, rather than leaving out
    // what it has no value for, sends the nulls.
    it.each([
      ["interval", null],
      ["interval", 0],
      ["expires_in", -1],
      ["verification_uri_complete", null],
    ])("a device response with %s as %s: the login says so", async (field, value) => {
      const g = await broken({});
      deviceResponse(g, { [field]: value });
      await expect(obtainGrant(await fetchMetadata(g.baseUrl), () => undefined)).rejects.toThrow(
        new RegExp(`RFC 8628 §3\\.2.*"${field}"`),
      );
    });

    it.each([
      ["access_token", undefined],
      ["expires_in", null],
      ["expires_in", 0],
      ["expires_in", "abc"],
      ["scope", null],
      ["scope", ["read"]],
      ["refresh_token", null],
    ])("a token response with %s as %s: the login says RFC 6749 §5.1", async (field, value) => {
      const g = await broken({});
      await expect(grantAndMetadata(g, { tokenResponse: { [field]: value } })).rejects.toThrow(
        new RegExp(`RFC 6749 §5\\.1.*"${field}"`),
      );
    });

    it.each([
      [
        "as a redirect",
        { status: 302, body: '{"error":"authorization_pending"}' },
        /RFC 6749 §5\.2.*302/,
      ],
      [
        "as plain text",
        {
          status: 400,
          body: '{"error":"authorization_pending"}',
          contentType: "text/plain",
        },
        /RFC 6749 §5\.2.*text\/plain/,
      ],
      [
        "with an unknown error",
        { status: 400, body: '{"error":"no_idea"}' },
        /RFC 8628 §3\.5.*"no_idea"/,
      ],
    ])("a poll answered %s: the login says so", async (_how, answer, says) => {
      const g = await broken({});
      g.setTokenOverride(answer);
      await expect(
        obtainGrant(await fetchMetadata(g.baseUrl), () => undefined, FAST),
      ).rejects.toThrow(says);
    });

    // The waits are recorded, not waited.
    describe("polls no faster than gxy", () => {
      const waits = async (
        interval: unknown,
        before: (g: FakeGalaxy) => void = () => undefined,
      ) => {
        const g = await broken({});
        const metadata = await fetchMetadata(g.baseUrl);
        deviceResponse(g, { interval });
        before(g);
        const slept: number[] = [];
        await obtainGrant(metadata, () => undefined, {
          sleep: async (ms) => {
            slept.push(ms);
            if (slept.length === 3)
              g.setRoute("POST", "/oauth/token", { body: '{"access_token":"fake"}' });
          },
        });
        return slept;
      };
      const pending = (g: FakeGalaxy) => {
        g.setRoute("POST", "/oauth/token", {
          status: 400,
          body: '{"error":"authorization_pending"}',
        });
      };

      it.each([
        ["the 5 s of RFC 8628 when it names none", undefined, 5000],
        ["what the server asks", 7, 7000],
        ["at least a second", 0.01, 1000],
        ["at most a minute", 3600, 60_000],
      ])("waits %s", async (_what, interval, ms) => {
        expect(await waits(interval, pending)).toEqual([ms, ms, ms]);
      });

      it("waits 5 s more from each slow_down on", async () => {
        const slow = (g: FakeGalaxy) => {
          g.setRoute("POST", "/oauth/token", { status: 400, body: '{"error":"slow_down"}' });
        };
        expect(await waits(1, slow)).toEqual([1000, 6000, 11_000]);
      });

      it("waits out a Retry-After, up to a minute", async () => {
        const limited = (retryAfter: string) => (g: FakeGalaxy) => {
          g.setRoute("POST", "/oauth/token", {
            status: 429,
            headers: { "retry-after": retryAfter },
          });
        };
        expect(await waits(1, limited("20"))).toEqual([1000, 20_000, 20_000]);
        expect(await waits(1, limited("9999"))).toEqual([1000, 60_000, 60_000]);
      });
    });

    it("a login the person denies is not the server's fault", async () => {
      const g = await broken({});
      const denied = obtainGrant(
        await fetchMetadata(g.baseUrl),
        ({ user_code }) => {
          g.deny(user_code);
        },
        FAST,
      );
      await expect(denied).rejects.toThrow(/access_denied.*nothing was checked/);
      await expect(denied).rejects.not.toBeInstanceOf(ContractViolation);
    });

    it("the scope asked for reaches the server, and none is sent by default", async () => {
      const g = await broken({});
      const metadata = await fetchMetadata(g.baseUrl);
      const approve = ({ user_code }: { user_code: string }) => {
        g.approve(user_code);
      };
      await obtainGrant(metadata, approve, FAST);
      await obtainGrant(metadata, approve, { scope: "account:read", ...FAST });
      const scopes = g.requests
        .filter((r) => r.url.endsWith("/oauth/device_authorization"))
        .map((r) => r.form.scope);
      expect(scopes).toEqual([undefined, "account:read"]);
    });

    it("ten HTTP 502s in a row while waiting end the wait, as they end gxy's, and are no violation", async () => {
      const g = await broken({});
      g.failTokenPolls(10, { status: 502 });
      const stuck = grantFromFake(g)(await fetchMetadata(g.baseUrl));
      await expect(stuck).rejects.toThrow(/HTTP 502 to 10 polls in a row/);
      await expect(stuck).rejects.not.toBeInstanceOf(ContractViolation);
    });

    it("nine 502s, an answer and nine more do not end the wait", async () => {
      const g = await broken({});
      let polls = 0;
      g.setRoute("POST", "/oauth/token", () => {
        polls += 1;
        if (polls === 20) return { body: '{"access_token":"fake"}' };
        return polls === 10
          ? { status: 400, body: '{"error":"authorization_pending"}' }
          : { status: 502 };
      });
      await obtainGrant(await fetchMetadata(g.baseUrl), () => undefined, FAST);
      expect(polls).toBe(20);
    });

    it("a login nobody approves in time is no verdict on the server", async () => {
      const g = await broken({});
      const login = obtainGrant(await fetchMetadata(g.baseUrl), () => undefined, {
        timeoutMs: 50,
        ...FAST,
      });
      expect(await unsettled(login)).toMatch(/not approved in time/);
    });

    it("a token without a revocation_endpoint to send it to: the revocation check says so", async () => {
      const g = await broken({ revocationEndpoint: false });
      const { metadata, grant } = await grantAndMetadata(g);
      await expect(checkRevocationWorks(g.baseUrl, metadata, grant)).rejects.toThrow(
        /no "revocation_endpoint"/,
      );
    });

    it("metadata without an issuer: the metadata check says RFC 8414 §2", async () => {
      const g = await broken({});
      g.setMetadataOverrides({ issuer: undefined });
      await expect(fetchMetadata(g.baseUrl)).rejects.toThrow(/RFC 8414 §2.*no "issuer"/);
    });

    it("a token_type nobody can present: the token_type check says RFC 6749 §7.1", async () => {
      const g = await broken({});
      const { grant } = await grantAndMetadata(g, { tokenResponse: { token_type: "mac" } });
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(/RFC 6749 §7\.1.*"mac"/);
    });

    it.each([429, 502])(
      "one HTTP %i while waiting for approval does not end the login",
      async (status) => {
        const g = await broken({});
        g.failTokenPolls(1, { status });
        const { grant } = await grantAndMetadata(g);
        expect(g.isTokenValid(grant.access_token)).toBe(true);
      },
    );

    it("one dropped connection while waiting for approval does not end the login", async () => {
      const g = await broken({});
      g.failTokenPolls(1, { reset: true });
      const { grant } = await grantAndMetadata(g);
      expect(g.isTokenValid(grant.access_token)).toBe(true);
    });

    it("Bearer advertised but the token accepted only as x-api-key: the token_type check says RFC 6750", async () => {
      const g = await broken({ acceptBearer: false });
      const grant = await grantFromFake(g)(await fetchMetadata(g.baseUrl));
      expect(grant.token_type).toBe("Bearer");
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(
        /RFC 6750 §2\.1.*token_type "Bearer".*does not accept the token as "Authorization: Bearer.*x-api-key/,
      );
    });

    it("no token_type in the response: the token_type check says RFC 6749 §5.1", async () => {
      const g = await broken({});
      const { grant } = await grantAndMetadata(g, { tokenResponse: { token_type: undefined } });
      await expect(checkTokenTypeHonest(g.baseUrl, grant)).rejects.toThrow(/RFC 6749 §5\.1/);
    });
  },
);
