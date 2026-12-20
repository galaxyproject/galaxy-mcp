/**
 * The last step of a device login: the system's own opener (`xdg-open`, `rundll32
 * url.dll,FileProtocolHandler`, `open`) handing the approval page to the default browser, which
 * then asks Galaxy for it. Every other test stops at a stub `$BROWSER`, so nothing else shows that
 * the opener starts at all, that the browser it starts gets the address intact, or that gxy falls
 * back to it when `$BROWSER` fails.
 *
 * It is off unless `GXY_SYSTEM_BROWSER` is `1`, because it opens the machine's real default
 * browser: the `system-browser` CI job sets it, with a browser set up as the default
 * (`pnpm test:browser`). `safe-env.ts` points HOME and `XDG_CONFIG_HOME` at a temp directory and
 * clears `DISPLAY`, which is where `xdg-open` looks for the default browser and the screen, so they
 * are put back for each test: the real home from `os.userInfo()`, and the display from
 * `GXY_SYSTEM_BROWSER_DISPLAY`. The opener inherits this process's environment.
 */
import { describe, expect, test as base, vi } from "vitest";
import { userInfo } from "node:os";
import { openBrowser } from "../../src/auth/browser";
import { startFakeGalaxy, type FakeGalaxy } from "../support/fake-galaxy";

const ON = process.env.GXY_SYSTEM_BROWSER === "1";
const DISPLAY = process.env.GXY_SYSTEM_BROWSER_DISPLAY;

/** A browser cold-starting on a loaded runner: Edge has taken 20 s. */
const BROWSER_STARTS_MS = 60_000;

/**
 * A `$BROWSER` that starts and fails at once, so gxy moves on to the system's opener. On Windows
 * `false` is not a command at all, which is a different failure (it never starts).
 */
const FAILING =
  process.platform === "win32"
    ? ["cmd /c exit 1", "a-browser-that-is-not-installed"]
    : ["false", "a-browser-that-is-not-installed"];

const test = base.extend<{ galaxy: FakeGalaxy; env: Record<string, string | undefined> }>({
  galaxy: async ({ onTestFinished }, use) => {
    const g = await startFakeGalaxy();
    onTestFinished(() => g.close());
    await use(g);
  },
  env: async ({}, use) => {
    const home = userInfo().homedir;
    vi.stubEnv("HOME", home);
    vi.stubEnv("USERPROFILE", home);
    vi.stubEnv("XDG_CONFIG_HOME", undefined);
    if (DISPLAY) vi.stubEnv("DISPLAY", DISPLAY);
    await use({ ...process.env });
    vi.unstubAllEnvs();
  },
});

/**
 * The approval page, with a query whose `&` a shell (`cmd /c start`) would take as the end of the
 * command, and a value with an encoded `&` and space in it. A browser sends `%26` and `%20` as they
 * are, so they arrive unchanged only if nothing on the way decoded them (a decoded `%26` reaches the
 * fake as a bare `&`) or encoded them again (`%2526`). Each test has a fake Galaxy, and so a port, of
 * its own, so a page a slow browser opens late cannot pass for another test's.
 */
const page = (galaxy: FakeGalaxy) =>
  `${galaxy.baseUrl}/oauth/device?user_code=FAKE-0001&from=gxy%20%26%20test`;

/**
 * A browser's User-Agent: `Mozilla/5.0`, then a rendering engine (`AppleWebKit/` for Chrome, Edge
 * and Safari, `Gecko/` for Firefox). PowerShell's `Invoke-WebRequest` also starts with
 * `Mozilla/5.0`, so the prefix alone is not enough; it names no engine.
 */
const BROWSER_AGENT = /^Mozilla\/5\.0 \(.*\) (AppleWebKit|Gecko)\/\d/;

/** Wait for a browser to ask the fake Galaxy for exactly `url`, and return its User-Agent. */
async function browserVisit(galaxy: FakeGalaxy, url: string): Promise<string> {
  const path = url.slice(galaxy.baseUrl.length);
  let agent = "";
  await vi.waitFor(
    () => {
      const visit = galaxy.requests.find((r) => r.method === "GET" && r.url === path);
      const seen = galaxy.requests.map((r) => `${r.method} ${r.url}`);
      expect(visit, `requests so far: ${JSON.stringify(seen)}`).toBeDefined();
      agent = String(visit!.headers["user-agent"]);
    },
    { timeout: BROWSER_STARTS_MS, interval: 200 },
  );
  return agent;
}

describe.skipIf(!ON)("the system's opener and default browser", () => {
  test(
    "opens the page in the default browser, with its address intact",
    { timeout: BROWSER_STARTS_MS + 10_000 },
    async ({ galaxy, env }) => {
      const url = page(galaxy);
      expect(await openBrowser(url, { ...env, BROWSER: undefined })).toBe(true);
      expect(await browserVisit(galaxy, url)).toMatch(BROWSER_AGENT);
    },
  );

  test.for(FAILING)(
    "falls back to it when $BROWSER is %s",
    { timeout: BROWSER_STARTS_MS + 10_000 },
    async (browser, { galaxy, env }) => {
      const url = page(galaxy);
      expect(await openBrowser(url, { ...env, BROWSER: browser })).toBe(true);
      expect(await browserVisit(galaxy, url)).toMatch(BROWSER_AGENT);
    },
  );
});
