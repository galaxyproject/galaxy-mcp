/** The marks that open a line, and when they are coloured. */
import { describe, expect, it } from "vitest";
import { fail } from "../../src/auth/commands/common";
import { loginCommand } from "../../src/auth/commands/login";
import { logoutCommand } from "../../src/auth/commands/logout";
import { statusCommand } from "../../src/auth/commands/status";
import { colourEnabled, paintMarks } from "../../src/auth/marks";
import { AuthError } from "../../src/auth/types";
import { fakeLogin, harness } from "./harness";

const GREEN = "\x1b[32m✓\x1b[39m";
const YELLOW = "\x1b[33m!\x1b[39m";
const RED = "\x1b[31m✗\x1b[39m";

describe("colourEnabled", () => {
  const tty = { isTTY: true };
  const pipe = {};

  it("is on for a terminal, off for a pipe or a file", () => {
    expect(colourEnabled(tty, {})).toBe(true);
    expect(colourEnabled(pipe, {})).toBe(false);
    expect(colourEnabled({ isTTY: false }, {})).toBe(false);
  });

  it("is off on a terminal that says it is dumb", () => {
    expect(colourEnabled(tty, { TERM: "dumb" })).toBe(false);
    expect(colourEnabled(tty, { TERM: "xterm-256color" })).toBe(true);
  });

  it("is turned off by NO_COLOR set to anything, and not by an empty one", () => {
    expect(colourEnabled(tty, { NO_COLOR: "1" })).toBe(false);
    expect(colourEnabled(tty, { NO_COLOR: "0" })).toBe(false);
    expect(colourEnabled(tty, { NO_COLOR: "anything" })).toBe(false);
    expect(colourEnabled(tty, { NO_COLOR: "" })).toBe(true);
  });

  it("is turned off by CLICOLOR=0, and left alone by any other value", () => {
    expect(colourEnabled(tty, { CLICOLOR: "0" })).toBe(false);
    expect(colourEnabled(tty, { CLICOLOR: "1" })).toBe(true);
    expect(colourEnabled(pipe, { CLICOLOR: "1" })).toBe(false);
  });

  it("is forced on by CLICOLOR_FORCE, even for a pipe or a dumb terminal", () => {
    expect(colourEnabled(pipe, { CLICOLOR_FORCE: "1" })).toBe(true);
    expect(colourEnabled(pipe, { CLICOLOR_FORCE: "yes" })).toBe(true);
    expect(colourEnabled(tty, { CLICOLOR_FORCE: "1", TERM: "dumb" })).toBe(true);
    expect(colourEnabled(pipe, { CLICOLOR_FORCE: "0" })).toBe(false);
    expect(colourEnabled(pipe, { CLICOLOR_FORCE: "" })).toBe(false);
  });

  it("lets CLICOLOR_FORCE beat CLICOLOR=0, and NO_COLOR beat both", () => {
    expect(colourEnabled(pipe, { CLICOLOR_FORCE: "1", CLICOLOR: "0" })).toBe(true);
    expect(colourEnabled(tty, { NO_COLOR: "1", CLICOLOR_FORCE: "1" })).toBe(false);
    expect(colourEnabled(pipe, { NO_COLOR: "1", CLICOLOR_FORCE: "1", CLICOLOR: "1" })).toBe(false);
  });
});

describe("paintMarks", () => {
  it("colours the mark and only the mark", () => {
    expect(paintMarks("✓ Logged in", true)).toBe(`${GREEN} Logged in`);
    expect(paintMarks("! Careful", true)).toBe(`${YELLOW} Careful`);
    expect(paintMarks("✗ Failed", true)).toBe(`${RED} Failed`);
  });

  it("keeps the indentation of a mark in a block", () => {
    expect(paintMarks("  ✓ Logged in as aioue", true)).toBe(`  ${GREEN} Logged in as aioue`);
  });

  it("marks each line of a block, and leaves other lines alone", () => {
    expect(paintMarks("✗ Failed\n  try again\n! also", true)).toBe(
      `${RED} Failed\n  try again\n${YELLOW} also`,
    );
  });

  it("does not touch a mark that is not at the start of a line, or has no space after it", () => {
    expect(paintMarks("Waiting! ✓ not a mark", true)).toBe("Waiting! ✓ not a mark");
    expect(paintMarks("!important", true)).toBe("!important");
  });

  it("is the identity when colour is off", () => {
    expect(paintMarks("✓ a\n! b\n✗ c", false)).toBe("✓ a\n! b\n✗ c");
  });
});

describe("the marks in a command's output", () => {
  it("are coloured on a terminal", async () => {
    const h = harness({ tty: true, interactive: false });
    expect(await loginCommand({ host: "https://dev.galaxy.example.org" }, h.deps)).toBe(0);
    expect(h.cap.err).toContain(`${YELLOW} Only approve this code`);
    expect(h.cap.err).toContain(`${GREEN} Logged in to https://dev.galaxy.example.org as aioue`);
    expect(h.cap.err).toContain(`${GREEN} Approved.`);
    // The message is plain: only the mark carries colour.
    expect(h.cap.err).toContain("\x1b[39m Logged in to https://dev.galaxy.example.org as aioue\n");
  });

  it("are plain, byte for byte, when stderr is not a terminal", async () => {
    const h = harness();
    expect(await loginCommand({ host: "https://dev.galaxy.example.org" }, h.deps)).toBe(0);
    expect(h.cap.err).not.toContain("\x1b");
    expect(h.cap.err).toContain("✓ Logged in to https://dev.galaxy.example.org as aioue\n");
  });

  it.each([
    ["NO_COLOR", { NO_COLOR: "1" }, false],
    ["CLICOLOR=0", { CLICOLOR: "0" }, false],
    ["TERM=dumb", { TERM: "dumb" }, false],
    ["NO_COLOR with CLICOLOR_FORCE", { NO_COLOR: "1", CLICOLOR_FORCE: "1" }, false],
  ])("are plain on a terminal with %s", async (_what, env, coloured) => {
    const h = harness({ tty: true, env });
    await loginCommand({ host: "https://dev.galaxy.example.org" }, h.deps);
    expect(h.cap.err.includes("\x1b[3")).toBe(coloured);
    expect(h.cap.err).toContain("✓ Logged in to");
  });

  it("are coloured in a pipe when CLICOLOR_FORCE asks for it", async () => {
    const h = harness({ env: { CLICOLOR_FORCE: "1" } });
    await loginCommand({ host: "https://dev.galaxy.example.org" }, h.deps);
    expect(h.cap.err).toContain(`${GREEN} Logged in to`);
    // Forced colour is not a terminal: nothing is redrawn.
    expect(h.cap.err).not.toContain("\r");
  });

  it("are coloured by logout, status and a failure", async () => {
    const env = { CLICOLOR_FORCE: "1" };
    const out = harness({ stored: [fakeLogin()], env });
    expect(await logoutCommand({}, out.deps)).toBe(0);
    expect(out.cap.err).toContain(`${GREEN} Revoked the token on`);
    expect(out.cap.err).toContain(`${GREEN} Removed the stored login for`);

    const status = harness({ stored: [fakeLogin()], env });
    await statusCommand({}, status.deps);
    expect(status.cap.err).toContain(`  ${GREEN} Logged in as aioue`);

    const failed = harness({ env });
    expect(fail(failed.deps, new AuthError("denied", "The login was denied."))).toBe(77);
    expect(failed.cap.err).toBe(`${RED} The login was denied.\n`);
  });
});
