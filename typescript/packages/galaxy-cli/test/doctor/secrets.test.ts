/**
 * Nothing it prints may carry a key: not as it was given, not base64, not inside a Basic header.
 * The report is built without secrets, and then scrubbed of every one it handled, so these cases
 * also feed secrets into the one place a server controls: the text of an error.
 */
import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { AuthError } from "../../src/auth/types";
import { scrub, secretForms } from "../../src/doctor/util";
import { doctorHarness, fakeLogin } from "./harness";
import { HOST, NOW, galaxyFetch, refused, runJson } from "./helpers";

const params = { seed: 20261130, numRuns: 60 };
const token = fc.stringMatching(/^[A-Za-z0-9_-]{12,64}$/);
const b64 = (s: string) => Buffer.from(s).toString("base64");

/** Every way a copy of the token could be written into a report, all of which must be absent. */
const forms = (t: string): string[] => [
  t,
  b64(t),
  Buffer.from(t).toString("base64url"),
  Buffer.from(t).toString("hex"),
  encodeURIComponent(t),
  b64(`user:${t}`),
  b64(`u:${t}`),
  `Bearer ${t}`,
  `x-api-key: ${t}`,
];

/** Where a key can come from, each given the same token. */
const channels: Record<string, (t: string) => Parameters<typeof doctorHarness>[0]> = {
  "a stored login": (t) => ({ stored: [{ login: fakeLogin({ baseUrl: HOST, token: t }), storage: "file" }] }),
  "a keyring login": (t) => ({ stored: [{ login: fakeLogin({ baseUrl: HOST, token: t }), storage: "keyring" }] }),
  GALAXY_API_KEY: (t) => ({ env: { GALAXY_URL: HOST, GALAXY_API_KEY: t } }),
  "--api-key": (t) => ({ globals: { url: HOST, apiKey: t } }),
  ".env": (t) => ({ dotenv: { GALAXY_URL: HOST, GALAXY_API_KEY: t } }),
  "a profile": (t) => ({ globals: { profile: "p" }, profiles: { p: { galaxy_url: HOST, galaxy_user_key: t } } }),
};

/** The ways a hostile or careless server or library can echo a key back in an error. */
const reflect = (t: string): Error[] => [
  new AuthError("not_logged_in", `bad key ${t}`),
  new Error(`request failed; Authorization: Basic ${b64(`user:${t}`)}`),
  new AuthError("network", `GET /api/users/current?key=${encodeURIComponent(t)} failed ${Buffer.from(t).toString("hex")}`),
  refused(),
];

describe("no secret is printed", () => {
  for (const [name, setup] of Object.entries(channels)) {
    it(`from ${name}, in either mode, whatever the server says back`, () => {
      return fc.assert(
        fc.asyncProperty(token, fc.nat({ max: 3 }), async (t, which) => {
          for (const json of [false, true]) {
            const h = doctorHarness({ now: () => NOW, ...setup(t), fetch: galaxyFetch({ users: { [t]: "ann" } }), whoami: async () => { throw reflect(t)[which]!; } });
            await h.run({ json });
            const seen = h.all();
            for (const form of forms(t)) expect(seen, `${form} leaked`).not.toContain(form);
          }
        }),
        params,
      );
    });
  }

  it("also when the check passes: a login that works shows its user and nothing of its key", () =>
    fc.assert(
      fc.asyncProperty(token, async (t) => {
        const h = doctorHarness({ now: () => NOW, ...channels["a stored login"]!(t), fetch: galaxyFetch({ users: { [t]: "ann" } }) });
        expect(await h.run()).toBe(0);
        expect(h.all()).toContain("logged in as ann");
        for (const form of forms(t)) expect(h.all()).not.toContain(form);
      }),
      params,
    ));

  it("removes a key that a server put into an error, wherever it shows up", async () => {
    const t = "tok-0123456789abcdef";
    const h = doctorHarness({ now: () => NOW, ...channels["GALAXY_API_KEY"]!(t), fetch: galaxyFetch(), whoami: async () => { throw new Error(`nope ${t} / ${b64(`user:${t}`)}`); } });
    const { rows } = await runJson(h);
    const login = rows.find((r) => r.id === "login")!;
    expect(login.summary).toMatch(/^nope \[removed\] \/ /);
    expect(login.summary).not.toContain(t);
    expect(login.summary).not.toContain(b64(`user:${t}`));
  });
});

describe("what is printed is safe to paste", () => {
  it("shows paths under home as ~/…, never the user name", async () => {
    const h = doctorHarness({ now: () => NOW, dotenv: { GALAXY_URL: HOST, GALAXY_API_KEY: "tok-aaaaaaaa" }, fetch: galaxyFetch() });
    await h.run();
    expect(h.cap.err).toContain("~/project/.env");
    expect(h.cap.err).not.toContain("/home/test");
  });
  it("shows no credentials or query of a URL it was given", async () => {
    const h = doctorHarness({ now: () => NOW, env: { GALAXY_URL: "https://alice:hunter2pass@dev.galaxy.example.org/g?token=abcdefgh12345", GALAXY_API_KEY: "tok-aaaaaaaa" }, fetch: galaxyFetch() });
    await h.run();
    for (const s of ["hunter2pass", "alice", "abcdefgh12345", "token="]) expect(h.all()).not.toContain(s);
    expect(h.cap.err).toContain("https://dev.galaxy.example.org/g");
  });
});

describe("the scrub", () => {
  it("covers a secret at each offset inside a longer base64 string", () =>
    fc.assert(
      fc.property(token, fc.string({ minLength: 0, maxLength: 5 }), (t, prefix) => {
        const wrapped = b64(`${prefix}${t}`);
        expect(scrub(wrapped, [t])).not.toContain(wrapped.slice(Math.ceil((prefix.length * 4) / 3) + 1, -2));
      }),
      params,
    ));
  it("leaves a secret of one or two characters alone: it would shred the report", () => {
    expect(scrub("a b ab short", ["a", "b", "ab"])).toBe("a b ab short");
    expect(secretForms("short")).toEqual([]);
  });
  it("removes a short key (3 to 7 characters) as a whole word, and in its plain encodings", () => {
    for (const key of ["dev", "abc12", "hunter2"]) {
      const text = `bad key ${key}: key=${key}; ${Buffer.from(key).toString("hex")} ${encodeURIComponent(key)} ${Buffer.from(key).toString("base64")}`;
      const out = scrub(text, [key]);
      expect(out).not.toContain(key);
      expect(out).not.toContain(Buffer.from(key).toString("hex"));
      expect(out).not.toContain(Buffer.from(key).toString("base64"));
      expect(out).toMatch(/^bad key \[removed\]: key=\[removed\];/);
    }
  });
  it("does not shred longer words that contain a short key", () => {
    expect(scrub("development devices; a dev-ops team", ["dev"])).toBe("development devices; a dev-ops team");
  });
  it("keeps a short key out of a doctor report that an error echoes it into", async () => {
    const h = doctorHarness({ now: () => NOW, ...channels["GALAXY_API_KEY"]!("abc12"), fetch: galaxyFetch(), whoami: async () => { throw new Error("the key abc12 was refused"); } });
    const { rows } = await runJson(h);
    expect(rows.find((r) => r.id === "login")!.summary).toBe("the key [removed] was refused");
    expect(h.all()).not.toContain("abc12");
  });
});
