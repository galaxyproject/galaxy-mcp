/**
 * A locked Secret Service shows its own unlock dialog when a token is read from it, and `doctor`
 * can neither answer nor dismiss it. So on Linux `doctor` asks whether the keyring is locked
 * first, and does not read a locked one.
 */
import { describe, expect, it, vi } from "vitest";
import type { KeyringBackend } from "../../src/auth/keyring-store";
import { KeyringUnavailableError } from "../../src/auth/keyring-store";
import { AuthError } from "../../src/auth/types";
import { KeyringLockedError, isKeyringLocked, lockGuarded, probeKeyringLocked } from "../../src/doctor/keyring-lock";
import { doctorHarness } from "./harness";
import { HOST, row, runJson } from "./helpers";
import { fakeLogin } from "./harness";

const backend = (): KeyringBackend & { get: ReturnType<typeof vi.fn> } => ({
  get: vi.fn(async () => "tok-secret"),
  set: vi.fn(async () => {}),
  delete: vi.fn(async () => true),
});

describe("probeKeyringLocked", () => {
  it("reads the Locked property of the default collection with busctl, and nothing else", async () => {
    const run = vi.fn(async () => "b true\n");
    expect(await probeKeyringLocked("linux", run)).toBe(true);
    const [file, args] = run.mock.calls[0] as unknown as [string, string[]];
    expect(file).toBe("busctl");
    expect(args).toEqual(expect.arrayContaining(["get-property", "org.freedesktop.secrets", "org.freedesktop.Secret.Collection", "Locked"]));
    expect(args).not.toContain("call");
  });
  it("says unlocked for b false", async () => {
    expect(await probeKeyringLocked("linux", async () => "b false\n")).toBe(false);
  });
  it.each(["", "s \"true\"\n", "b maybe\n"])("cannot tell from %j", async (out) => {
    expect(await probeKeyringLocked("linux", async () => out)).toBeNull();
  });
  it("cannot tell when busctl is missing or the service is not on the bus", async () => {
    expect(await probeKeyringLocked("linux", async () => Promise.reject(new Error("spawn busctl ENOENT")))).toBeNull();
  });
  it.each(["darwin", "win32"])("does not run anything on %s", async (p) => {
    const run = vi.fn(async () => "b true\n");
    expect(await probeKeyringLocked(p, run)).toBeNull();
    expect(run).not.toHaveBeenCalled();
  });
});

describe("lockGuarded", () => {
  it("does not read a locked keyring: the read fails at once and the backend is never called", async () => {
    const inner = backend();
    const guarded = lockGuarded(inner, async () => true);
    await expect(guarded.get("gxy:x", "ann")).rejects.toBeInstanceOf(KeyringLockedError);
    expect(inner.get).not.toHaveBeenCalled();
  });
  it("reads an unlocked keyring, and one it cannot tell about", async () => {
    for (const answer of [false, null]) {
      const inner = backend();
      expect(await lockGuarded(inner, async () => answer).get("gxy:x", "ann")).toBe("tok-secret");
      expect(inner.get).toHaveBeenCalledTimes(1);
    }
  });
  it("reads when the probe itself fails", async () => {
    const inner = backend();
    expect(await lockGuarded(inner, () => Promise.reject(new Error("boom"))).get("gxy:x", "ann")).toBe("tok-secret");
  });
  it("asks once per run, however many tokens are read", async () => {
    const probe = vi.fn(async () => false);
    const guarded = lockGuarded(backend(), probe);
    await guarded.get("gxy:a", "ann");
    await guarded.get("gxy:b", "bob");
    expect(probe).toHaveBeenCalledTimes(1);
  });
  it("keeps the inner backend's selfTimed flag", () => {
    expect(lockGuarded({ ...backend(), selfTimed: true }, async () => false).selfTimed).toBe(true);
  });
  it("is a keyring-unavailable error, found bare or as the cause", () => {
    const e = new KeyringLockedError();
    expect(e).toBeInstanceOf(KeyringUnavailableError);
    expect(e.timedOut).toBe(false);
    expect(isKeyringLocked(e)).toBe(true);
    expect(isKeyringLocked(new AuthError("not_logged_in", "x", { cause: e }))).toBe(true);
    expect(isKeyringLocked(new KeyringUnavailableError("x", { timedOut: true }))).toBe(false);
  });
});

describe("doctor with a locked keyring", () => {
  it("warns that it is locked and that nothing was read, with no timeout and no wait", async () => {
    const h = doctorHarness({ stored: [{ login: fakeLogin({ baseUrl: HOST }), storage: "keyring" }], timeouts: { keyringMs: 60_000 } });
    vi.spyOn(h.store, "get").mockRejectedValue(
      new AuthError("not_logged_in", "The token is in the system keyring, which is not available: locked", { cause: new KeyringLockedError() }),
    );
    const t0 = Date.now();
    const { rows } = await runJson(h);
    expect(Date.now() - t0).toBeLessThan(2000);
    const r = row(rows, "logins");
    expect(r.status).toBe("warn");
    expect(r.summary).toMatch(/keyring is locked.*not read/);
    expect(r.summary).not.toMatch(/timed out/);
    expect(r.fix).toContain("unlock the keyring");
  });
});
