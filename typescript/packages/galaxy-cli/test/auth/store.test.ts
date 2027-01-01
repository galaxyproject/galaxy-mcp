import { readFile } from "node:fs/promises";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { FileStore } from "../../src/auth/file-store";
import { KeyringStore, noKeyringBackend } from "../../src/auth/keyring-store";
import { CombinedStore } from "../../src/auth/store";
import {
  FAKE_TOKEN,
  HOST,
  FakeKeyring,
  authErrorOf,
  fakeLogin,
  realStore,
  useTempDir,
} from "./harness";

// The real `CombinedStore` over a real `hosts.yml` in a temp directory, with only the keyring
// faked (`FakeKeyring`, which can also fail, lose writes or read back wrong). What is being
// tested is how the two stores are kept in step, so the assertions look at what is actually in each
// (`kr.data` and the text of the file) and not at which calls were made.
const SECOND_TOKEN = "fake-token-second-0123456789";
// The entry's key, written out rather than built by `keyringService`, as in the keyring-store tests.
const entryKey = `gxy:${HOST}|aioue`;

const tmp = useTempDir("gxy-st-");
let kr: FakeKeyring;
let file: FileStore;
let store: CombinedStore;
// New fakes and a new directory for every test, because tests change `kr.mode` and write the file.
beforeEach(() => {
  kr = new FakeKeyring();
  ({ file, store } = realStore(tmp.path, kr));
});

describe("storing a login", () => {
  it("puts the token in the keyring, not the file", async () => {
    expect(await store.put(fakeLogin())).toEqual({ storage: "keyring" });
    expect(await readFile(file.path, "utf8")).not.toContain(FAKE_TOKEN);
    expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    expect(await store.get(HOST)).toEqual({ ...fakeLogin(), storage: "keyring" });
    expect(JSON.stringify(await store.list())).not.toContain(FAKE_TOKEN);
  });

  // The four ways a keyring can fail: it throws, it never answers, it accepts a write and then
  // serves nothing ("lossy"), or it serves something other than what was written ("wrong"). The
  // last two raise no error at all; only reading the token back after writing it catches them.
  it.each(["throw", "hang", "lossy", "wrong"] as const)(
    "falls back to the file with a warning when the keyring is %s",
    async (mode) => {
      kr.mode = mode;
      const res = await store.put(fakeLogin());
      expect(res.storage).toBe("file");
      expect(res.warning).toMatch(/No system keyring.*plain text/);
      expect(res.warning).toContain(file.path);
      expect(res.fellBack).toBe(true);
      expect(await store.get(HOST)).toEqual({ ...fakeLogin(), storage: "file" });
    },
  );

  // A failed write can leave an empty item behind (KDE, lost session). The fallback removes it, and
  // whatever the removal does, the person sees the same warning and the same outcome.
  it("removes a partly created keyring entry when the write fails and the token goes to the file", async () => {
    const set = kr.set.bind(kr);
    kr.set = async (...a) => {
      await set(a[0], a[1], "");
      throw new Error("Platform failure: DBus error: Can't find session /s/3");
    };
    const res = await store.put(fakeLogin());
    expect(res.storage).toBe("file");
    expect(res.warning).toMatch(/No system keyring.*Can't find session.*plain text/);
    expect(kr.data.has(entryKey)).toBe(false);
  });
  it("ignores a failing cleanup after a failed keyring write", async () => {
    kr.set = async () => {
      throw new Error("write failed");
    };
    kr.delete = async () => {
      throw new Error("delete failed");
    };
    const res = await store.put(fakeLogin());
    expect(res).toMatchObject({ storage: "file" });
    expect(res.warning).toMatch(/write failed/);
    expect(res.warning).not.toMatch(/delete failed/);
  });

  // The keyring is set to throw so that a put that did try it would fall back and carry a warning.
  // But a keyring that throws stores nothing either way, so the data it holds says nothing about
  // whether it was asked. The calls it recorded do: there must be none.
  it("with insecureStorage, uses the file without a warning and never touches the keyring", async () => {
    kr.mode = "throw";
    expect(await store.put(fakeLogin(), { insecureStorage: true })).toEqual({ storage: "file" });
    expect(kr.calls).toEqual([]);
  });

  // Ctrl-C while the keyring helper runs (an unlock prompt) kills the helper along with the process
  // group, so the write fails. That is a cancel, not a missing keyring: the token must not land in
  // the plaintext file, and nothing says it did.
  it("cancels, writing no file, when the keyring fails during an abort", async () => {
    const ac = new AbortController();
    kr.set = async () => {
      ac.abort();
      throw new Error("helper killed by SIGINT");
    };
    // It throws (no result, so no warning to print) with the abort's own reason.
    await expect(store.put(fakeLogin(), { signal: ac.signal })).rejects.toMatchObject({
      name: "AbortError",
    });
    await expect(readFile(file.path, "utf8")).rejects.toMatchObject({ code: "ENOENT" });
    expect(await store.get(HOST)).toBeNull();
    expect(kr.data.size).toBe(0);
  });

  // `requireKeyring` is for a token that must not sit in a plaintext file (an admin key). The refusal
  // has to name the way out (`--insecure-storage`), what that would do (write `hosts.yml`) and the
  // alternative that stores nothing (`GALAXY_API_KEY`), and the file must hold no login after it.
  it("with requireKeyring and no keyring, stores nothing and says how to opt in", async () => {
    kr.mode = "throw";
    await expect(store.put(fakeLogin(), { requireKeyring: true })).rejects.toMatchObject({
      kind: "denied",
      message: expect.stringMatching(/--insecure-storage.*hosts\.yml.*GALAXY_API_KEY/s) as string,
    });
    expect(await file.list()).toEqual([]);
  });

  it("with requireKeyring and insecureStorage, the file is used by choice", async () => {
    kr.mode = "throw";
    expect(
      (await store.put(fakeLogin(), { requireKeyring: true, insecureStorage: true })).storage,
    ).toBe("file");
  });
});

// The warning is the only place a person learns why their token is in plain text, so it carries the
// keyring's own reason, which differs between a timeout, a locked store and a missing module.
describe("saying why the keyring was not used", () => {
  it.each([
    ["throw", /no secret service/],
    ["hang", /did not answer a write within 50 ms/],
    ["lossy", /did not read back/],
  ] as const)("names the reason in the fallback warning (%s)", async (mode, why) => {
    kr.mode = mode;
    expect((await store.put(fakeLogin())).warning).toMatch(why);
  });

  it("names the reason in an admin refusal too", async () => {
    kr.mode = "throw";
    await expect(store.put(fakeLogin(), { requireKeyring: true })).rejects.toThrow(
      /no secret service/,
    );
  });

  it("does not let the keyring's own text drive the terminal", async () => {
    kr.set = () => Promise.reject(new Error("locked\u001b[2J\u0007"));
    const w = (await store.put(fakeLogin())).warning ?? "";
    // eslint-disable-next-line no-control-regex -- the assertion is that no control character is left
    expect(w).not.toMatch(/[\u0000-\u001f]/);
    expect(w).toContain("locked[2J");
  });

  // Off by request is not broken: say so, instead of "no keyring available", and keep the refusal
  // for an admin token accurate too.
  it("says GXY_NO_KEYRING when the keyring is switched off", async () => {
    const off = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
    const w = (await off.put(fakeLogin())).warning;
    expect(w).toMatch(/GXY_NO_KEYRING is set/);
    expect(w).not.toMatch(/available/);
    await expect(off.put(fakeLogin(), { requireKeyring: true })).rejects.toThrow(
      /switched off by GXY_NO_KEYRING/,
    );
  });
});

// A `set` that failed may still have created an empty item (KDE), so one best-effort delete follows
// it. After a timeout there is none: the store is wedged and would wait on the same keyring again.
describe("cleaning up after a failed keyring write", () => {
  it("makes one best-effort delete when the write itself failed", async () => {
    kr.mode = "throw";
    await store.put(fakeLogin());
    expect(kr.calls).toEqual(["set", "delete"]);
  });
  it("does not ask a keyring that timed out to delete", async () => {
    kr.mode = "hang";
    await store.put(fakeLogin());
    expect(kr.calls).toEqual(["set"]);
  });

  it("does not wait for a second timeout after a write that never answered", async () => {
    kr.mode = "hang";
    await store.put(fakeLogin());
    // One call that timed out, and no cleanup delete (or read-back) queued behind it.
    expect(kr.calls).toEqual(["set"]);
  });

  it("does not ask again after the person dismissed the unlock prompt", async () => {
    kr.mode = "dismiss";
    const put = await store.put(fakeLogin());
    expect(put.storage).toBe("file");
    expect(put.warning).toMatch(/^No system keyring available \(.*unlock prompt was dismissed\)/);
    expect(kr.calls).toEqual(["set"]);
  });

  it("still deletes a write that was accepted but did not read back", async () => {
    kr.mode = "lossy";
    await store.put(fakeLogin());
    expect(kr.calls).toEqual(["set", "get", "delete", "get"]);
  });

  // A read that times out, then a delete: the delete must not wait out another timeout.
  it("a logout on a keyring that never answers waits once", async () => {
    await store.put(fakeLogin());
    kr.calls.length = 0;
    kr.mode = "hang";
    await expect(store.get(HOST)).rejects.toMatchObject({ kind: "not_logged_in" });
    await expect(store.delete(HOST)).rejects.toThrow(/may remain/);
    // The read timed out; the delete was never put to the wedged keyring.
    expect(kr.calls).toEqual(["get"]);
  });
});

// A login that moves between the two stores, or changes user, must not leave a copy of the old
// token behind: a secret that no record points at is one `logout` can never find.
describe("replacing a login", () => {
  it("removes the plaintext token when the new one goes to the keyring", async () => {
    await store.put(fakeLogin(), { insecureStorage: true });
    expect(await readFile(file.path, "utf8")).toContain(FAKE_TOKEN);
    await store.put(fakeLogin({ token: SECOND_TOKEN }));
    expect(await readFile(file.path, "utf8")).not.toMatch(/fake-token|token:/);
    expect((await store.get(HOST))?.token).toBe(SECOND_TOKEN);
  });

  it("removes the keyring entry when the new one goes to the file", async () => {
    await store.put(fakeLogin());
    const put = await store.put(fakeLogin(), { insecureStorage: true });
    expect(put.storage).toBe("file");
    expect(put.warning).toBeUndefined();
    expect(kr.data.size).toBe(0);
  });

  // Its dialog is for a read only, and the delete is what the person asked for.
  it("still removes the old entry when nobody answers macOS's dialog for reading it", async () => {
    await store.put(fakeLogin());
    const real = kr.get.bind(kr);
    kr.get = (s, a) => (kr.data.size ? new Promise<never>(() => {}) : real(s, a));
    const mac = new CombinedStore(file, new KeyringStore(kr, 50, { platform: "darwin" }));
    const put = await mac.put(fakeLogin({ token: SECOND_TOKEN }), { insecureStorage: true });
    expect(kr.data.size).toBe(0);
    expect(put.warning).toBeUndefined();
    expect(put.replaced?.token).toBeUndefined(); // so it is said that it could not be revoked
  });

  // No record points at the old token after this, so the caller is handed it to revoke.
  describe("hands back the device login it replaced", () => {
    it.each([
      ["in the keyring", false, {}, {}],
      ["in the file", true, {}, {}],
      ["in the keyring, when the new one goes to the file", false, {}, { insecureStorage: true }],
      ["of another user", false, { username: "bob" }, {}],
    ])("%s", async (_what, insecureStorage, over, opts) => {
      await store.put(fakeLogin(), { insecureStorage });
      const put = await store.put(fakeLogin({ token: SECOND_TOKEN, ...over }), opts);
      expect(put.replaced).toMatchObject({ username: "aioue", token: FAKE_TOKEN });
      expect(put.warning).toBeUndefined();
    });

    it("without its token when the keyring cannot be read", async () => {
      await store.put(fakeLogin());
      kr.mode = "throw";
      const { replaced } = await store.put(fakeLogin({ token: SECOND_TOKEN }));
      expect(replaced).toMatchObject({ username: "aioue" });
      expect(replaced?.token).toBeUndefined();
    });

    it("but not a pasted key, which may be in use elsewhere, or nothing at all", async () => {
      const first = await store.put(fakeLogin({ method: "pasted", expiresAt: null }));
      expect(first.replaced).toBeUndefined();
      expect((await store.put(fakeLogin({ token: SECOND_TOKEN }))).replaced).toBeUndefined();
    });
  });

  // The old secret is out of reach (the keyring is off, or will not confirm the delete), so no record
  // points at it and `logout` could never remove it: the login says it remains, and which entry.
  // Switched off is not broken: rerunning without GXY_NO_KEYRING replaces both, so replacing the
  // record now would orphan a token nothing points at. Nothing is stored, with or without
  // --insecure-storage, and the old login is left as it was.
  it.each([false, true])(
    "refuses to replace a keyring login while GXY_NO_KEYRING is set (--insecure-storage %s)",
    async (insecureStorage) => {
      await store.put(fakeLogin());
      const before = await readFile(file.path, "utf8");
      const off = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
      const err = (await off
        .put(fakeLogin({ token: SECOND_TOKEN }), { insecureStorage })
        .catch((e: unknown) => e)) as Error;
      expect(err).toMatchObject({ kind: "usage" });
      expect(err.message).toBe(
        `The login for ${HOST} (user aioue) keeps its token in the system keyring, which GXY_NO_KEYRING switches off, so nothing was stored: replacing it now would leave that token behind. Rerun without GXY_NO_KEYRING.`,
      );
      expect(await readFile(file.path, "utf8")).toBe(before);
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    },
  );

  it("still replaces a file login while GXY_NO_KEYRING is set", async () => {
    kr.mode = "throw";
    await store.put(fakeLogin(), { insecureStorage: true });
    const off = new CombinedStore(file, new KeyringStore(noKeyringBackend, 50));
    expect((await off.put(fakeLogin({ token: SECOND_TOKEN }))).storage).toBe("file");
    expect((await file.get(HOST))?.token).toBe(SECOND_TOKEN);
  });

  it("says so too when the keyring will not confirm the old secret is gone, with no other warning", async () => {
    await store.put(fakeLogin());
    kr.mode = "undeletable";
    const put = await store.put(fakeLogin({ token: SECOND_TOKEN }), { insecureStorage: true });
    expect(put.storage).toBe("file");
    expect(put.warning).toMatch(/^The earlier token for .* may still be in the system keyring/);
    expect(put.warning).not.toMatch(/plain text/);
    // Not the fallback's warning, so it does not say where the new token went.
    expect(put.fellBack).toBeUndefined();
  });

  it("returns the leftover warning without fellBack when the new token landed in the keyring", async () => {
    await store.put(fakeLogin());
    kr.mode = "undeletable";
    const put = await store.put(fakeLogin({ username: "bob", token: SECOND_TOKEN }));
    expect(put.storage).toBe("keyring");
    expect(put.warning).toMatch(
      /^The earlier token for .* \(user aioue\) may still be in the system keyring/,
    );
    expect(put.fellBack).toBeUndefined();
  });

  // The read of the old secret raises the dialog first. Once it is dismissed, the write and the old
  // entry's delete are not put to the person again: the login goes to the file and names the entry.
  it("asks once when the unlock prompt is dismissed, and names the entry it left", async () => {
    await store.put(fakeLogin());
    kr.calls.length = 0;
    kr.mode = "dismiss";
    const put = await store.put(fakeLogin({ token: SECOND_TOKEN }));
    expect(put.storage).toBe("file");
    expect(kr.calls).toEqual(["get"]);
    expect(put.warning).toMatch(/dismissed, so a write was not tried\); token saved in plain text/);
    expect(put.warning).toMatch(
      /The earlier token for .* \(user aioue\) may still be in the system keyring.*dismissed, so a delete was not tried.*"gxy:/,
    );
    expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
  });

  describe("on macOS, where node was upgraded and the person presses Deny", () => {
    let mac: CombinedStore;
    // One store lives for one command.
    const command = () => new CombinedStore(file, new KeyringStore(kr, 50, { platform: "darwin" }));
    beforeEach(async () => {
      await store.put(fakeLogin());
      kr.calls.length = 0;
      kr.mode = "deny";
      mac = command();
    });

    it("asks once, gives the reason and what to do, and names the entry it left", async () => {
      const put = await mac.put(fakeLogin({ token: SECOND_TOKEN }));
      expect(put.storage).toBe("file");
      expect(kr.calls).toEqual(["get", "delete"]); // the delete raises no dialog
      expect(put.warning).toMatch(
        /^gxy could not use this login in the macOS Keychain \(User canceled the operation\), so a write was not tried; token saved in plain text/,
      );
      expect(put.warning).not.toMatch(/No system keyring|already exists/);
      expect(put.warning).toContain(
        "If macOS asked for access, run this again and choose Always Allow",
      );
      expect(put.warning).toMatch(
        /The earlier token for .* \(user aioue\) may still be in the system keyring.*"gxy:/,
      );
      expect(put.warning).not.toContain(FAKE_TOKEN);
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    // The login is in the file by now, so nothing is read first and the write is what is refused.
    it("says so on the next login too, when only the entry left behind is refused", async () => {
      await mac.put(fakeLogin({ token: SECOND_TOKEN }));
      const put = await command().put(fakeLogin({ token: SECOND_TOKEN }));
      expect(put.storage).toBe("file");
      expect(put.warning).toMatch(/^gxy could not use this login in the macOS Keychain/);
      expect(put.warning).not.toMatch(/No system keyring/);
    });

    it("says what to do when an operation or status cannot read the token", async () => {
      await expect(mac.get(HOST)).rejects.toMatchObject({
        kind: "not_logged_in",
        message: `The token for ${HOST} is out of reach: gxy could not use this login in the macOS Keychain (User canceled the operation). If macOS asked for access, run this again and choose Always Allow.`,
      });
    });

    it("tells an admin to allow access, and stores nothing", async () => {
      await expect(
        mac.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      ).rejects.toThrow(
        /could not use this login in the macOS Keychain.*Nothing was stored\. If macOS asked for access, run this again and choose Always Allow\. Or rerun with --insecure-storage/,
      );
      expect((await file.get(HOST))?.storage).toBe("keyring");
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    // Allowed to read and write, then refused when the write is read back: the old token is in hand,
    // and putting it back is worth asking for.
    it("puts the old token back when only the read-back was refused", async () => {
      kr.mode = "ok";
      const get = kr.get.bind(kr);
      let reads = 0;
      kr.get = async (service, account) => {
        if (++reads === 2) throw new Error("Platform failure: User canceled the operation.");
        return get(service, account);
      };
      await expect(
        mac.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      ).rejects.toThrow(/could not use this login in the macOS Keychain/);
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });
  });

  it("removes the old keyring entry when the username changes", async () => {
    await store.put(fakeLogin());
    await store.put(fakeLogin({ username: "bob" }));
    expect([...kr.data.keys()]).toEqual([`gxy:${HOST}|bob`]);
  });
});

// The keyring is written before the record that points at it, so a failure in between can leave an
// entry nothing refers to. The file's own failure paths are tested in its own file; here the file
// write is made to fail with a spy so that what the store does about the entry it already made
// can be seen.
describe("a keyring write that cannot be kept", () => {
  it("takes the new entry back out when the file write fails", async () => {
    vi.spyOn(file, "put").mockRejectedValueOnce(new Error("disk full"));
    await expect(store.put(fakeLogin())).rejects.toThrow("disk full");
    expect(kr.data.size).toBe(0);
  });

  // Same host and user, so the new write replaced the entry the existing record uses. Deleting it
  // would turn a failed re-login into the loss of a login that worked.
  it("leaves the entry alone when the file write fails and a record already points at it", async () => {
    await store.put(fakeLogin());
    vi.spyOn(file, "put").mockRejectedValueOnce(new Error("disk full"));
    await expect(store.put(fakeLogin({ token: SECOND_TOKEN }))).rejects.toThrow("disk full");
    expect(kr.data.size).toBe(1);
  });

  // The write landed, the read-back timed out, and that wedges the keyring, so the clean-up delete
  // fails at once. The secret may be in the keyring with no record pointing at it: say so.
  it("says the new secret may remain when the clean-up delete fails after a read-back timeout", async () => {
    kr.get = async () => new Promise<never>(() => {});
    const r = await store.put(fakeLogin());
    expect(r.storage).toBe("file");
    expect(r.warning).toMatch(/No system keyring available/);
    expect(r.warning).toMatch(/new token for .* may still be in the system keyring/);
    expect(r.warning).toContain(`"gxy:${HOST}" for that user`);
    expect(r.warning).toContain("user aioue");
    expect(r.warning).not.toContain(FAKE_TOKEN);
    expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
  });

  it("says so in the error when the file write fails and the clean-up delete cannot run", async () => {
    vi.spyOn(file, "put").mockRejectedValueOnce(new Error("disk full"));
    const realDelete = kr.delete.bind(kr);
    kr.delete = async () => {
      throw new Error("no secret service");
    };
    await expect(store.put(fakeLogin())).rejects.toThrow(
      /disk full\. The new token .* may still be in the system keyring.*"gxy:/,
    );
    kr.delete = realDelete;
  });

  // Same host and user: the new write replaced the entry the existing record uses, and the old
  // login's token must come back if the put does not complete.
  describe("when it replaced the entry an existing record points at", () => {
    /** Reads honestly once (the old secret, before the write) and then reads back wrong. */
    const readBackWrong = () => {
      let n = 0;
      const real = kr.get.bind(kr);
      kr.get = async (s: string, a: string) => (++n === 1 ? real(s, a) : "something-else");
    };

    it("puts the old secret back when the read-back fails (requireKeyring)", async () => {
      await store.put(fakeLogin());
      readBackWrong();
      await expect(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      ).rejects.toMatchObject({ kind: "denied" });
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    it("puts the old secret back when the file write fails", async () => {
      await store.put(fakeLogin());
      vi.spyOn(file, "put").mockRejectedValueOnce(new Error("disk full"));
      await expect(store.put(fakeLogin({ token: SECOND_TOKEN }))).rejects.toThrow("disk full");
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    it("puts the old secret back when the put is cancelled after the write", async () => {
      await store.put(fakeLogin());
      const ac = new AbortController();
      let n = 0;
      const real = kr.get.bind(kr);
      kr.get = async (s: string, a: string) => {
        if (++n === 1) return real(s, a);
        ac.abort();
        throw new Error("helper killed by SIGINT");
      };
      await expect(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { signal: ac.signal }),
      ).rejects.toMatchObject({ name: "AbortError" });
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    it("says the earlier login may not work when the old secret cannot be put back", async () => {
      await store.put(fakeLogin());
      readBackWrong();
      const realSet = kr.set.bind(kr);
      let sets = 0;
      kr.set = async (s: string, a: string, v: string) => {
        if (++sets > 1) throw new Error("locked");
        await realSet(s, a, v);
      };
      await expect(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      ).rejects.toThrow(/earlier login for .* \(user aioue\) may no longer work.*Log in again/);
    });

    it("says it too when the old secret could not be read beforehand", async () => {
      await store.put(fakeLogin());
      const real = kr.get.bind(kr);
      let n = 0;
      kr.get = async (s: string, a: string) => {
        if (++n === 1) throw new Error("locked");
        return n === 2 ? "something-else" : real(s, a);
      };
      await expect(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      ).rejects.toThrow(/may no longer work.*could not be read beforehand/);
    });

    // KDE's ksecretd can lose the session mid-write: the write fails, and the entry is left empty.
    describe("and the write fails, leaving the entry empty", () => {
      const emptiesThenFails = (then: () => void = () => {}) => {
        const real = kr.set.bind(kr);
        // Only the new token's: the same call again is retried, and the old one must go back in.
        vi.spyOn(kr, "set").mockImplementation(async (s, a, secret) => {
          if (secret !== SECOND_TOKEN) return real(s, a, secret);
          await real(s, a, "");
          then();
          throw new Error("Platform failure: DBus error: Can't find session /s/3");
        });
      };

      it("puts the old secret back when nothing is stored (requireKeyring)", async () => {
        await store.put(fakeLogin());
        emptiesThenFails();
        const e = await authErrorOf(
          store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
        );
        expect(e.kind).toBe("denied");
        expect(e.message).not.toMatch(/may no longer work/);
        expect((await store.get(HOST))?.token).toBe(FAKE_TOKEN);
      });

      it("puts the old secret back when the put is cancelled", async () => {
        await store.put(fakeLogin());
        const ac = new AbortController();
        emptiesThenFails(() => {
          ac.abort();
        });
        await expect(
          store.put(fakeLogin({ token: SECOND_TOKEN }), { signal: ac.signal }),
        ).rejects.toMatchObject({ name: "AbortError" });
        expect((await store.get(HOST))?.token).toBe(FAKE_TOKEN);
      });

      it("puts the old secret back when the file write then fails too", async () => {
        await store.put(fakeLogin());
        emptiesThenFails();
        vi.spyOn(file, "put").mockRejectedValueOnce(new Error("disk full"));
        await expect(store.put(fakeLogin({ token: SECOND_TOKEN }))).rejects.toThrow("disk full");
        expect((await store.get(HOST))?.token).toBe(FAKE_TOKEN);
      });
    });

    it("writes nothing more when the write failed and changed nothing", async () => {
      await store.put(fakeLogin());
      const set = vi.spyOn(kr, "set").mockRejectedValueOnce(new Error("no secret service"));
      const e = await authErrorOf(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      );
      expect(e.message).not.toMatch(/may no longer work/);
      expect(set).toHaveBeenCalledTimes(1);
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
    });

    it("says the earlier login may not work when a failed write cannot be checked", async () => {
      await store.put(fakeLogin());
      vi.spyOn(kr, "set").mockImplementationOnce(async () => {
        kr.mode = "throw"; // the reads after it too
        throw new Error("DBus error: Did not receive a reply");
      });
      const e = await authErrorOf(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      );
      expect(e.message).toMatch(
        /earlier login for .* may no longer work: the system keyring failed/,
      );
    });

    it("does not say so when the write was stopped at its prompt", async () => {
      await store.put(fakeLogin());
      vi.spyOn(kr, "set").mockImplementationOnce(() => {
        kr.mode = "dismiss";
        return Promise.reject(new Error("Secret Service: unlock prompt was dismissed"));
      });
      const e = await authErrorOf(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      );
      expect(e.message).not.toMatch(/may no longer work/);
    });

    it("tells the caller so when the put is cancelled, and checks for 2 s at most", async () => {
      const slow = new CombinedStore(file, new KeyringStore(kr, 60_000));
      await slow.put(fakeLogin());
      const ac = new AbortController();
      vi.spyOn(kr, "set").mockImplementationOnce(async () => {
        ac.abort();
        kr.mode = "hang";
        throw new Error("helper killed by SIGINT");
      });
      const notes: string[] = [];
      const started = Date.now();
      await expect(
        slow.put(fakeLogin({ token: SECOND_TOKEN }), {
          signal: ac.signal,
          onLeftover: (note) => notes.push(note),
        }),
      ).rejects.toMatchObject({ name: "AbortError" });
      expect(Date.now() - started).toBeLessThan(4000);
      expect(notes).toEqual([expect.stringMatching(/earlier login for .* may no longer work/)]);
    });

    it("says the earlier login may not work when the keyring stops answering mid-write", async () => {
      await store.put(fakeLogin());
      vi.spyOn(kr, "set").mockImplementationOnce(() => new Promise<never>(() => {}));
      const e = await authErrorOf(
        store.put(fakeLogin({ token: SECOND_TOKEN }), { requireKeyring: true }),
      );
      expect(e.message).toMatch(/earlier login for .* may no longer work.*stopped answering/);
    });

    it("does not read the keyring first when there is no earlier keyring login", async () => {
      await store.put(fakeLogin());
      expect(kr.calls).toEqual(["set", "get"]);
    });
  });

  // KDE: a write whose session key was mismatched can store garbage that every read reports as
  // not UTF-8. One more write (a new session) stores the token; only a second garbled write falls back.
  describe("a write that the keyring stored garbled", () => {
    const garbleWrites = (n: number) => {
      const set = kr.set.bind(kr);
      const get = kr.get.bind(kr);
      let left = n;
      kr.set = async (service, account, secret) =>
        set(service, account, left-- > 0 ? "\u0000garbled" : secret);
      kr.get = async (service, account) => {
        const v = await get(service, account);
        if (v?.startsWith("\u0000")) throw new Error("Password data is not valid UTF-8");
        return v;
      };
    };
    it("writes the token again and keeps it in the keyring", async () => {
      garbleWrites(1);
      expect(await store.put(fakeLogin())).toEqual({ storage: "keyring" });
      expect(kr.data.get(entryKey)).toBe(FAKE_TOKEN);
      // The read-back, its own retry, the second write and its read-back.
      expect(kr.calls).toEqual(["set", "get", "get", "set", "get"]);
    });
    it("falls back to the file, removing the entry, when the second write is garbled too", async () => {
      garbleWrites(2);
      const res = await store.put(fakeLogin());
      expect(res.storage).toBe("file");
      expect(res.warning).toMatch(/not valid UTF-8/);
      expect(kr.data.size).toBe(0);
    });
  });

  it("deletes an entry that reads back wrong before falling back to the file", async () => {
    kr.mode = "wrong";
    const r = await store.put(fakeLogin());
    expect(r.storage).toBe("file");
    kr.mode = "ok";
    expect(kr.data.size).toBe(0);
  });

  // The refusal path cleans up too, and it must make the same exception for an existing record.
  it("leaves the entry alone when an existing record points at it, even if it then refuses (requireKeyring)", async () => {
    await store.put(fakeLogin());
    kr.mode = "wrong";
    await expect(store.put(fakeLogin(), { requireKeyring: true })).rejects.toMatchObject({
      kind: "denied",
    });
    expect(kr.data.size).toBe(1);
  });
});

// A record that says the token is in the keyring, with no token there, is a login that cannot be
// used. It must be reported as one, and never come back as `null`, which callers would take for a
// clean slate.
describe("reading a login", () => {
  it("says the keyring has no secret when the record points at it ('no login' would be wrong)", async () => {
    await store.put(fakeLogin());
    kr.data.clear();
    await expect(store.get(HOST)).rejects.toMatchObject({
      kind: "not_logged_in",
      message: expect.stringContaining("did not return it") as string,
    });
  });

  // A closed KDE wallet answers "no entry" rather than an error. The message must say the keyring
  // may be locked, and the record must stay, so that unlocking and retrying works.
  it("names a locked or closed keyring when it returns nothing, and keeps the record", async () => {
    await store.put(fakeLogin());
    const before = await readFile(file.path, "utf8");
    const saved = new Map(kr.data);
    kr.data.clear(); // what a closed wallet looks like from here
    await expect(store.get(HOST)).rejects.toMatchObject({
      kind: "not_logged_in",
      message: expect.stringMatching(/locked or closed.*unlock it and retry/s) as string,
    });
    expect(await readFile(file.path, "utf8")).toBe(before);
    // Unlocked again: the same record works.
    for (const [k, v] of saved) kr.data.set(k, v);
    expect((await store.get(HOST))?.token).toBe(FAKE_TOKEN);
  });

  it("explains an unreachable keyring instead of returning a login without a token", async () => {
    await store.put(fakeLogin());
    kr.mode = "throw";
    await expect(store.get(HOST)).rejects.toMatchObject({ kind: "not_logged_in" });
  });

  it("returns null for a host it has no record for", async () => {
    expect(await store.get(HOST)).toBeNull();
  });
});

// `delete` removes the record whatever the keyring does: a login that cannot be found cannot be
// used by mistake. It then says so when the keyring could not confirm that the secret is gone.
describe("deleting and listing", () => {
  it("delete removes the keyring entry and the record, and is false the second time", async () => {
    await store.put(fakeLogin());
    expect(await store.delete(HOST)).toBe(true);
    expect(kr.data.size).toBe(0);
    expect(await store.get(HOST)).toBeNull();
    expect(await store.delete(HOST)).toBe(false);
  });

  it.each(["throw", "undeletable"] as const)(
    "delete still removes the record when the keyring is %s, and says the secret may remain",
    async (mode) => {
      await store.put(fakeLogin());
      kr.mode = mode;
      const err = (await store.delete(HOST).catch((e: unknown) => e)) as Error;
      expect(err).toMatchObject({ kind: "leftover" });
      expect(err.message).toMatch(/may remain/);
      // Names the entry to remove and its user, as `put`'s leftover warning does.
      expect(err.message).toContain(`"gxy:${HOST}" for that user`);
      expect(err.message).toContain("user aioue");
      expect(await file.list()).toEqual([]);
    },
  );

  // A closed KDE wallet finds nothing to delete and reports no error. The record is then the only
  // pointer to the secret, so it stays, and a second logout works once the wallet is open.
  it("delete keeps the record and says the secret may remain when the keyring finds nothing", async () => {
    await store.put(fakeLogin());
    const saved = new Map(kr.data);
    kr.data.clear(); // what a closed wallet looks like from here
    const err = (await store.delete(HOST).catch((e: unknown) => e)) as Error;
    expect(err).toMatchObject({ kind: "leftover" });
    expect(err.message).toMatch(/may remain/);
    expect(err.message).toMatch(/unlock it and run logout again/);
    expect(err.message).toContain(`"gxy:${HOST}" for that user`);
    expect((await file.list()).map((s) => s.baseUrl)).toEqual([HOST]);
    for (const [k, v] of saved) kr.data.set(k, v); // unlocked
    expect(await store.delete(HOST)).toBe(true);
    expect(kr.data.size).toBe(0);
    expect(await file.list()).toEqual([]);
  });

  // The keyring is broken here, so a `list` that reached for a token would fail.
  it("list works without reading any secret", async () => {
    await store.put(fakeLogin());
    kr.mode = "throw";
    expect((await store.list()).map((s) => s.baseUrl)).toEqual([HOST]);
  });
});
