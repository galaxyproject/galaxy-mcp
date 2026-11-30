/**
 * `doctor` against the fake Galaxy over a real socket: what it asks, in what order, with what, and
 * that the fetch it was given is the one it uses.
 */
import { describe, expect, it, vi } from "vitest";
import { normalizeBaseUrl } from "../../src/auth/base-url";
import { startFakeGalaxy, useFakeGalaxies } from "../support/fake-galaxy";
import { doctorHarness, fakeLogin } from "./harness";
import { refused, row, runJson } from "./helpers";

const start = useFakeGalaxies();
const loginFor = (baseUrl: string, token: string, username = "ann") => ({
  login: fakeLogin({ baseUrl: normalizeBaseUrl(baseUrl), token, username }),
  storage: "file" as const,
});

describe("doctor against a Galaxy", () => {
  it("passes for a login that works, asking only for the version and the user", async () => {
    const galaxy = await start();
    const token = galaxy.issueToken({ username: "ann" });
    const h = doctorHarness({ stored: [loginFor(galaxy.baseUrl, token)] });
    const { rows, code } = await runJson(h);
    expect(code).toBe(0);
    expect(rows.map((r) => r.status)).toEqual(["ok", "ok", "ok", "ok", "ok", "ok"]);
    expect(row(rows, "login").summary).toBe("logged in as ann with the stored login");
    // Exactly these requests: the reach check, the version probe that precedes any key, the user.
    expect(galaxy.requests.map((r) => `${r.method} ${r.url}`)).toEqual([
      "GET /api/version",
      "GET /api/version",
      "GET /api/users/current",
    ]);
    // The key goes to the user lookup and nowhere else; the reach check sends none and says who it is.
    expect(galaxy.requests.map((r) => r.headers["x-api-key"])).toEqual([undefined, undefined, token]);
    expect(galaxy.requests[0]!.headers["user-agent"]).toMatch(/^gxy\//);
    expect(galaxy.requests.every((r) => r.method === "GET" && r.body === "")).toBe(true);
  });

  it("calls the fetch it was given (the positive control), and never the global one", async () => {
    const global = vi.spyOn(globalThis, "fetch");
    const calls: string[] = [];
    const h = doctorHarness({
      env: { GALAXY_URL: "https://dev.galaxy.example.org", GALAXY_API_KEY: "tok-aaaaaaaa" },
      fetch: async (input) => {
        calls.push(String(input instanceof Request ? input.url : input));
        throw refused();
      },
    });
    const { rows } = await runJson(h);
    expect(calls).toEqual(["https://dev.galaxy.example.org/api/version"]);
    expect(row(rows, "reach").status).toBe("fail");
    expect(global).not.toHaveBeenCalled();
    global.mockRestore();
  });

  it("asks nothing when there is nothing to ask", async () => {
    const h = doctorHarness({});
    await h.run();
    expect(h.fetched).toEqual([]);
  });

  it("reports a Galaxy that is not there, and a key it refuses, in one run", async () => {
    const up = await start();
    const down = await startFakeGalaxy();
    const downUrl = down.baseUrl;
    const downToken = down.issueToken();
    await down.close();
    const h = doctorHarness({
      stored: [loginFor(up.baseUrl, "not-a-token-12345678", "ann"), loginFor(downUrl, downToken, "bob")],
    });
    const { rows, code } = await runJson(h);
    expect(code).toBe(1);
    expect(row(rows, "config").status).toBe("fail");
    const hostOf = (u: string) => new URL(u).host;
    expect(row(rows, `login:${hostOf(up.baseUrl)}`).status).toBe("fail");
    expect(row(rows, `reach:${hostOf(downUrl)}`).status).toBe("fail");
    expect(row(rows, `login:${hostOf(downUrl)}`).status).toBe("skip");
  });

  it("follows a Galaxy that answers a redirect no further, and sends no key", async () => {
    const galaxy = await start();
    galaxy.setVersionMode("redirect");
    const h = doctorHarness({ stored: [loginFor(galaxy.baseUrl, galaxy.issueToken())] });
    const { rows } = await runJson(h);
    expect(row(rows, "reach").summary).toContain("redirects (HTTP 302)");
    expect(galaxy.requests.map((r) => r.url)).toEqual(["/api/version"]);
  });

  it("measures the clock against the real Date header", async () => {
    const galaxy = await start();
    const h = doctorHarness({ stored: [loginFor(galaxy.baseUrl, galaxy.issueToken())], now: () => new Date(Date.now() + 5 * 60_000) });
    const { rows } = await runJson(h);
    expect(row(rows, "clock")).toMatchObject({ status: "warn", summary: expect.stringMatching(/ahead of the Galaxy's/) });
  });
});
