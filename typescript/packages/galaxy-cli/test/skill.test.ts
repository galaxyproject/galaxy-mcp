import { afterEach, describe, expect, it, vi } from "vitest";
import { mkdir, readdir, readFile, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parse as parseYaml } from "yaml";
import { Command } from "commander";
import { allOperations } from "@galaxyproject/galaxy-ops";
import { keptPositionals } from "../src/flags";
import { buildProgram } from "../src/program";
import {
  AUTH_PRINTS_SECRET,
  skillCommands,
  skillDescription,
  hasDeviceLogin,
  skillProse,
  oneLine,
  renderSkill,
} from "../src/skill";
import { version } from "../package.json";
import { useTempDir } from "./auth/harness";

/**
 * Auth wiring that fails the test if anything reaches for it: the keyring, the credential store
 * and the network all hang off these, and `skill` must touch none of them.
 */
const forbidden = (what: string) => () => {
  throw new Error(`skill must not touch ${what}`);
};
function program(invokedAs = "gxy"): Command {
  return buildProgram({
    invokedAs,
    makeAuthDeps: forbidden("the auth dependencies"),
    makeContext: forbidden("a Galaxy context"),
  });
}

async function runCli(argv: string[], invokedAs = "gxy") {
  const out = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
  const err = vi.spyOn(console, "error").mockImplementation(() => {});
  process.exitCode = 0;
  try {
    await program(invokedAs).parseAsync(["node", invokedAs, "skill", ...argv]);
    return {
      stdout: out.mock.calls.map((c) => String(c[0])).join(""),
      stderr: err.mock.calls.flat().join("\n"),
      exitCode: Number(process.exitCode ?? 0),
    };
  } finally {
    out.mockRestore();
    err.mockRestore();
    process.exitCode = 0;
  }
}

/** Split a SKILL.md into its YAML frontmatter (parsed) and Markdown body. */
function split(text: string): { meta: Record<string, unknown>; body: string } {
  const m = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(text);
  if (!m) throw new Error("no frontmatter");
  return { meta: parseYaml(m[1]!) as Record<string, unknown>, body: m[2]! };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("gxy skill", () => {
  it("prints a SKILL.md to stdout and exits 0", async () => {
    const { stdout, stderr, exitCode } = await runCli([]);
    expect(exitCode).toBe(0);
    expect(stderr).toBe("");
    expect(stdout.startsWith("---\nname: ")).toBe(true);
    expect(stdout.endsWith("\n")).toBe(true);
  });

  it("touches no credential store, keyring, context or network", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("no network"));
    const { exitCode, stderr } = await runCli([]);
    // The auth deps and the context factory throw if built; the run must not have needed them.
    expect(stderr).toBe("");
    expect(exitCode).toBe(0);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("is guarded by wiring that does fail when something uses it (control)", async () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    const write = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    process.exitCode = 0;
    try {
      await program().parseAsync(["node", "gxy", "auth", "status"]);
      expect(process.exitCode).toBe(70);
      expect(write.mock.calls.flat().join("")).toContain("skill must not touch the auth dependencies");
    } finally {
      err.mockRestore();
      write.mockRestore();
      process.exitCode = 0;
    }
  });

  it("is listed in the program's own help, with how to install it", () => {
    const sub = program().commands.find((c) => c.name() === "skill")!;
    expect(sub).toBeDefined();
    let text = "";
    sub.configureOutput({ writeOut: (s) => (text += s), writeErr: (s) => (text += s) });
    sub.outputHelp();
    expect(text).toContain("--out <dir>");
    expect(text).toContain(".claude/skills/gxy/SKILL.md");
    expect(text).toContain("~/.claude/skills");
    expect(text).toContain(".agents/skills");
    expect(text).toContain("AGENTS.md");
  });
});

describe("frontmatter", () => {
  const { meta, body } = split(renderSkill(program(), "1.2.3"));

  it("parses as YAML with the fields the Agent Skills spec requires", () => {
    expect(meta.name).toBe("gxy");
    expect(typeof meta.description).toBe("string");
    // agentskills.io: name 1-64 chars of [a-z0-9-], not starting or ending with a hyphen, no "--".
    expect(String(meta.name)).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
    expect(String(meta.name).length).toBeLessThanOrEqual(64);
    // description 1-1024 chars (the spec); Claude Code's listing cut is 1536.
    expect(String(meta.description).length).toBeGreaterThan(0);
    expect(String(meta.description).length).toBeLessThanOrEqual(1024);
  });

  it("uses only fields the spec or Claude Code knows, and string metadata values", () => {
    expect(Object.keys(meta).sort()).toEqual(["description", "metadata", "name"]);
    const metadata = meta.metadata as Record<string, unknown>;
    for (const value of Object.values(metadata)) expect(typeof value).toBe("string");
  });

  it("says when to use it, in the words a user would", () => {
    const d = String(meta.description);
    for (const word of ["histories", "datasets", "tools", "workflows", "IWC", "Use when"]) {
      expect(d).toContain(word);
    }
    expect(d).not.toMatch(/[<>]/); // Claude Code escapes angle brackets in a description
  });

  it("carries the version it was generated from, in the frontmatter and the text", () => {
    expect((meta.metadata as Record<string, string>)["galaxy-cli-version"]).toBe("1.2.3");
    expect(body).toContain("gxy 1.2.3");
    expect(body).toMatch(/regenerate it/);
  });

  it("defaults to the package's own version", () => {
    expect(renderSkill(program())).toContain(`gxy ${version}`);
  });

  it("keeps the YAML valid whatever the version looks like", () => {
    const { meta: m } = split(renderSkill(program(), "1.0"));
    expect((m.metadata as Record<string, unknown>)["galaxy-cli-version"]).toBe("1.0");
  });

  it("has a description function that agrees with the output", () => {
    expect(meta.description).toBe(skillDescription("gxy"));
  });
});

describe("generated command list", () => {
  const text = renderSkill(program(), "0.0.0");

  it("lists every operation, with its required arguments", () => {
    for (const op of allOperations) {
      expect(text, op.name).toMatch(new RegExp(`^- \`${op.name}[ \`]`, "m"));
    }
    expect(text).toMatch(/^- `run_tool <toolId> <historyId> --inputs` -- /m);
    expect(text).toMatch(/^- `get_histories` -- /m);
  });

  it("marks writes, destructive operations and version requirements from the operation metadata", () => {
    for (const op of allOperations) {
      const line = text.split("\n").find((l) => l.startsWith(`- \`${op.name}`))!;
      expect(/\[[^\]]*\bwrite\b/.test(line), `${op.name} write`).toBe(op.readOnly === false);
      expect(/\[[^\]]*\bdestructive\b/.test(line), `${op.name} destructive`).toBe(op.destructive === true);
      expect(line.includes(`Galaxy ${op.requires?.galaxy}`), `${op.name} requires`).toBe(Boolean(op.requires));
    }
    // At least one of each, or the loop above proves nothing.
    expect(allOperations.some((o) => o.destructive)).toBe(true);
    expect(allOperations.some((o) => o.requires)).toBe(true);
  });

  it("is one line per operation, none of them long", () => {
    for (const line of text.split("\n").filter((l) => /^- `[a-z_]+[ `]/.test(l) && !l.startsWith("- `auth"))) {
      expect(line.length, line).toBeLessThan(260);
    }
  });

  it("lists the global flags from the program", () => {
    for (const o of buildProgram().options) expect(text).toContain(`\`${o.flags}\``);
    expect(text).toContain("`--format <fmt>` -- output format: table|json|text (default: table)");
  });

  it("lists the auth subcommands from the program, and marks the ones that print the token", () => {
    const auth = buildProgram().commands.find((c) => c.name() === "auth")!;
    for (const sub of auth.commands) {
      const line = text.split("\n").find((l) => l.startsWith(`- \`auth ${sub.name()}\``));
      expect(line, sub.name()).toBeDefined();
      expect(line!.includes("Prints the token"), sub.name()).toBe(AUTH_PRINTS_SECRET.includes(sub.name()));
    }
    for (const name of AUTH_PRINTS_SECRET) expect(auth.commands.map((c) => c.name())).toContain(name);
  });

  it("lists doctor from the program, with its flags", () => {
    const doctor = buildProgram().commands.find((c) => c.name() === "doctor")!;
    const line = text.split("\n").find((l) => l.startsWith("- `doctor`"));
    expect(line).toContain(doctor.description());
    for (const o of doctor.options) expect(line).toContain(`\`${o.flags}\``);
  });

  it("is deterministic and sorted, whatever order the registry holds", () => {
    expect(renderSkill(program(), "0.0.0")).toBe(text);
    const saved = [...allOperations];
    try {
      allOperations.reverse();
      expect(renderSkill(program(), "0.0.0")).toBe(text);
    } finally {
      allOperations.splice(0, allOperations.length, ...saved);
    }
    // Within each domain the operations are in name order.
    for (const group of skillCommands(program(), "gxy").split("\n#### ").slice(1)) {
      const names = [...group.matchAll(/^- `([a-z_]+)/gm)].map((m) => m[1]!);
      expect(names).toEqual([...names].sort());
    }
  });
});

describe("hand-written guidance", () => {
  const prose = skillProse("gxy", "0.0.0-test");

  it("is as reviewed (snapshot, login by API key)", () => {
    expect(prose).toMatchSnapshot();
  });

  it("is as reviewed (snapshot, login by device flow)", () => {
    expect(skillProse("gxy", "0.0.0-test", true)).toMatchSnapshot();
  });

  describe.each([false, true])("names only operations, flags and auth commands that exist (device login: %s)", (device) => {
    it("holds", () => {
      const prose = skillProse("gxy", "0.0.0-test", device);
      const root = buildProgram();
      const ops = new Set(allOperations.map((o) => o.name));
      // `--no-browser` is on `auth login` only where the device flow is; its own tests build that program.
      const flags = new Set(["--help", "--flag", "--no-flag", ...(device ? ["--no-browser"] : [])]);
      const walk = (c: Command) => {
        for (const o of c.options) if (o.long) flags.add(o.long);
        c.commands.forEach(walk);
      };
      walk(root);
      // An operation named in backticks, as `run_tool` or `get_job_logs <jobId>`.
      const named = [...prose.matchAll(/`([a-z]+(?:_[a-z]+)+)[` ]/g)];
      const auth = new Map(root.commands.find((c) => c.name() === "auth")!.commands.map((c) => [c.name(), c] as const));
      const authed = [...prose.matchAll(/`(?:gxy )?auth ([a-z]+)/g)];
      // A flag written inside a span that starts with a command, as `get_invocations --invocation-id <id>`
      // or `auth status --json`, must belong to that command (or be a global option). Elsewhere the
      // flag stands alone and only has to exist somewhere. The `<word>` placeholders written between the
      // command and its first flag, as `get_job_logs <jobId>`, are its positionals: each must be one the
      // command takes as a required argument, or keeps as an optional one (`keptPositionals`). A
      // placeholder after a flag is that flag's value (`--history-id <id>`) and is not checked.
      const global = new Set(["--help", ...root.options.flatMap((o) => (o.long ? [o.long] : []))]);
      const own = (c: Command, extra: string[] = []) =>
        new Set([...global, ...extra, ...c.options.flatMap((o) => (o.long ? [o.long] : []))]);
      const takes = (c: Command, kept: readonly string[] = []) =>
        new Set([...c.registeredArguments.filter((a) => a.required).map((a) => a.name()), ...kept]);
      const commandOf = (
        words: string[],
      ): { label: string; allowed: Set<string>; positionals: Set<string> } | undefined => {
        const first = words[0] === "gxy" ? words.slice(1) : words;
        if (first[0] === "auth" && auth.has(first[1]!)) {
          const sub = auth.get(first[1]!)!;
          return {
            label: `auth ${first[1]}`,
            allowed: own(sub, first[1] === "login" && device ? ["--no-browser"] : []),
            positionals: takes(sub),
          };
        }
        if (first[0] === "api") {
          const api = root.commands.find((c) => c.name() === "api")!;
          return { label: "api", allowed: own(api), positionals: takes(api) };
        }
        const op = root.commands.find((c) => c.name() === first[0] && ops.has(first[0]!));
        return op ? { label: first[0]!, allowed: own(op), positionals: takes(op, keptPositionals(op.name())) } : undefined;
      };
      const placeholders: { label: string; name: string; positionals: Set<string> }[] = [];
      const perCommand: { label: string; flag: string; allowed: Set<string> }[] = [];
      // A span may wrap onto a second line (`get_workflow_input_template` then `<workflowId>`), so it is
      // not cut at a newline.
      const standalone = prose.replace(/`([^`]+)`/g, (span, inner: string) => {
        const words = inner.trim().split(/\s+/);
        const cmd = commandOf(words);
        if (!cmd) return span;
        const after = words.slice(words[0] === "gxy" ? 1 : 0).slice(cmd.label.startsWith("auth ") ? 2 : 1);
        const flagAt = after.findIndex((w) => w.startsWith("--"));
        for (const w of flagAt === -1 ? after : after.slice(0, flagAt)) {
          const m = /^<(\w+)>$/.exec(w);
          if (m) placeholders.push({ label: cmd.label, name: m[1]!, positionals: cmd.positionals });
        }
        for (const f of inner.matchAll(/(?<![\w-])--[a-z][a-z-]*/g)) perCommand.push({ label: cmd.label, flag: f[0], allowed: cmd.allowed });
        return "";
      });
      const flagged = [...standalone.matchAll(/(?<![\w-])--[a-z][a-z-]*/g)];
      // The patterns must find something, or a typo in them would pass for a clean check.
      expect(named.length).toBeGreaterThan(15);
      expect(flagged.length).toBeGreaterThan(8);
      expect(authed.length).toBeGreaterThan(4);
      expect(perCommand.length).toBeGreaterThan(6);
      expect(perCommand.some((m) => m.label === "get_invocations")).toBe(true);
      expect(perCommand.some((m) => m.label === "auth status")).toBe(true);
      expect(perCommand.some((m) => m.label === "api")).toBe(true);
      expect(placeholders.some((m) => m.label === "api")).toBe(true);
      expect(placeholders.length).toBeGreaterThan(8);
      expect(placeholders.some((m) => m.label === "get_job_logs")).toBe(true);
      expect(placeholders.some((m) => m.label === "get_workflow_input_template")).toBe(true); // a wrapped span
      for (const m of named) expect(ops.has(m[1]!), m[1]).toBe(true);
      for (const m of flagged) expect(flags.has(m[0]), m[0]).toBe(true);
      for (const m of authed) expect(auth.has(m[1]!), m[1]).toBe(true);
      for (const m of perCommand) expect(m.allowed.has(m.flag), `${m.label} ${m.flag}`).toBe(true);
      for (const m of placeholders) expect(m.positionals.has(m.name), `${m.label} <${m.name}>`).toBe(true);
    });
  });

  it("has an exit-code row for every code the CLI exits with", () => {
    for (const code of [0, 64, 65, 66, 69, 70, 76, 77, 130, 1]) {
      expect(prose, String(code)).toMatch(new RegExp(`^\\| ${code} \\|`, "m"));
    }
  });

  it("says the safety things that matter", () => {
    expect(prose).toMatch(/Never put an API key in a command/);
    expect(prose).toMatch(/auth token.*print the token/s);
    expect(prose).toMatch(/untrusted/);
    expect(prose).toMatch(/destructive/);
  });
});

/** A program with just an `auth login` that has, or lacks, the option only the device flow has. */
function loginProgram(device: boolean): Command {
  const p = new Command("gxy");
  const login = p.command("auth").command("login").option("--host <url>").option("--with-token");
  if (device) login.option("--no-browser", "do not offer to open the approval page in a browser");
  return p;
}

describe("login paragraph follows the program's `auth login`", () => {
  const section = (text: string) => /## Authentication\n([\s\S]*?)\n## /.exec(text)![1]!.replace(/\s+/g, " ");
  // What holds whichever way the person logs in.
  const always = (auth: string) => {
    expect(auth).toContain("in their own terminal");
    expect(auth).toContain("Never run `auth login` yourself");
    expect(auth).toContain("never ask the user to paste a key into the chat");
    expect(auth).toContain("`gxy auth status`");
  };

  it("detects the device flow from --no-browser", () => {
    expect(hasDeviceLogin(loginProgram(true))).toBe(true);
    expect(hasDeviceLogin(loginProgram(false))).toBe(false);
    expect(hasDeviceLogin(new Command("gxy"))).toBe(false); // no auth group at all
  });

  it("with the device flow: approve a code first, --with-token as the fallback", () => {
    const auth = section(renderSkill(loginProgram(true), "0.0.0"));
    always(auth);
    expect(auth).toContain("`gxy auth login --host <galaxy-url>`");
    expect(auth).toContain("one-time code");
    expect(auth).toContain("approves the code in the browser");
    expect(auth).toContain("--no-browser");
    expect(auth).toContain("does not offer device login");
    expect(auth).toContain("`gxy auth login --host <galaxy-url> --with-token`");
    // The device flow is described before its fallback.
    expect(auth.indexOf("one-time code")).toBeLessThan(auth.indexOf("--with-token"));
  });

  it("without it: only --with-token, and nothing about a code or a browser", () => {
    const auth = section(renderSkill(loginProgram(false), "0.0.0"));
    always(auth);
    expect(auth).toContain("`gxy auth login --host <galaxy-url> --with-token`");
    expect(auth).not.toMatch(/one-time code|approval page|approves|--no-browser|device/);
  });

  it("is the one the real program's `auth login` calls for", () => {
    const real = program();
    const auth = section(renderSkill(real, "0.0.0"));
    expect(auth.includes("one-time code")).toBe(hasDeviceLogin(real));
  });
});

describe("bin name", () => {
  it("is substituted everywhere for galaxy-cli", () => {
    const text = renderSkill(program("galaxy-cli"), "0.0.0");
    expect(split(text).meta.name).toBe("galaxy-cli");
    expect(text).toContain("`galaxy-cli auth status`");
    expect(text).toContain("galaxy-cli skill --out <skills-dir> --force");
    // Left over would be advice that runs the wrong command. What may stay: the one sentence that
    // names both programs, and the config directory.
    const rest = text
      .replace("`gxy` and `galaxy-cli` are two names\nfor one program.", "")
      .replaceAll("~/.config/gxy", "");
    expect(rest).not.toMatch(/\bgxy\b/);
  });

  it("is gxy for gxy", () => {
    const text = renderSkill(program("gxy"), "0.0.0");
    expect(text).toContain("`gxy auth status`");
    expect(split(text).meta.name).toBe("gxy");
  });
});

describe("size", () => {
  // The skill is loaded whole when an agent activates it, and every token is paid on each use.
  // The Agent Skills spec says under 500 lines and about 5000 tokens (roughly 20 KB). The budget
  // is tighter: 260 lines and 18500 bytes (about 4600 tokens) against 251 lines and 18.2 KB today.
  // Adding operations grows it; if this fails, shorten the prose or the summaries, or raise the
  // budget on purpose. It was 17500 bytes until `api` (its Raw API calls section and its line in
  // the command list) took the file past it.
  const MAX_LINES = 260;
  const MAX_BYTES = 18_500;
  const text = renderSkill(program(), version);

  it(`stays within ${MAX_LINES} lines`, () => {
    expect(text.split("\n").length).toBeLessThanOrEqual(MAX_LINES);
  });
  it(`stays within ${MAX_BYTES} bytes`, () => {
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(MAX_BYTES);
  });
});

describe("oneLine", () => {
  it("keeps the first sentence", () => {
    expect(oneLine("Create a thing. Then it does more.")).toBe("Create a thing.");
  });
  it("does not split on e.g. or a lowercase follow-on", () => {
    expect(oneLine("Tool id, e.g. 'fastqc/0.74' or so.")).toBe("Tool id, e.g. 'fastqc/0.74' or so.");
  });
  it("cuts a long sentence at a word", () => {
    const cut = oneLine("word ".repeat(60));
    expect(cut.length).toBeLessThanOrEqual(120);
    expect(cut.endsWith("...")).toBe(true);
    expect(cut).not.toMatch(/wor\.\.\.$/);
  });
  it("collapses newlines", () => {
    expect(oneLine("one\n  two.")).toBe("one two.");
  });
});

describe("--out", () => {
  const dir = useTempDir("gxy-skill-");

  it("writes <dir>/gxy/SKILL.md, creating the directories, and prints nothing to stdout", async () => {
    const out = join(dir.path, "a", "b", "skills");
    const { stdout, stderr, exitCode } = await runCli(["--out", out]);
    const target = join(out, "gxy", "SKILL.md");
    expect(exitCode).toBe(0);
    expect(stdout).toBe("");
    expect(stderr).toContain(`Wrote ${target}`);
    const written = await readFile(target, "utf8");
    expect(written).toBe((await runCli([])).stdout);
    expect(split(written).meta.name).toBe("gxy");
  });

  it("names the directory after the bin it was run as", async () => {
    const { exitCode } = await runCli(["--out", dir.path], "galaxy-cli");
    expect(exitCode).toBe(0);
    const written = await readFile(join(dir.path, "galaxy-cli", "SKILL.md"), "utf8");
    expect(split(written).meta.name).toBe("galaxy-cli");
  });

  it("refuses to overwrite without --force, and leaves the file as it was", async () => {
    const target = join(dir.path, "gxy", "SKILL.md");
    await mkdir(join(dir.path, "gxy"));
    await writeFile(target, "mine\n");
    const { exitCode, stderr, stdout } = await runCli(["--out", dir.path]);
    expect(exitCode).toBe(64);
    expect(stderr).toContain("--force");
    expect(stdout).toBe("");
    expect(await readFile(target, "utf8")).toBe("mine\n");
  });

  it("overwrites with --force", async () => {
    const target = join(dir.path, "gxy", "SKILL.md");
    await mkdir(join(dir.path, "gxy"));
    await writeFile(target, "mine\n");
    const { exitCode } = await runCli(["--out", dir.path, "--force"]);
    expect(exitCode).toBe(0);
    expect(split(await readFile(target, "utf8")).meta.name).toBe("gxy");
  });

  it("leaves no temporary file beside the target after --force", async () => {
    await mkdir(join(dir.path, "gxy"));
    await writeFile(join(dir.path, "gxy", "SKILL.md"), "mine\n");
    expect((await runCli(["--out", dir.path, "--force"])).exitCode).toBe(0);
    expect(await readdir(join(dir.path, "gxy"))).toEqual(["SKILL.md"]);
  });

  it("with --force and no existing file, just writes it", async () => {
    expect((await runCli(["--out", dir.path, "--force"])).exitCode).toBe(0);
    expect(await readdir(join(dir.path, "gxy"))).toEqual(["SKILL.md"]);
  });

  it.skipIf(process.platform === "win32")("refuses a symlink at the target, even with --force", async () => {
    const real = join(dir.path, "real.md");
    await writeFile(real, "precious\n");
    await mkdir(join(dir.path, "gxy"));
    const target = join(dir.path, "gxy", "SKILL.md");
    await symlink(real, target);
    const { exitCode, stderr } = await runCli(["--out", dir.path, "--force"]);
    expect(exitCode).toBe(73);
    expect(stderr).toContain("symbolic link");
    expect(await readFile(real, "utf8")).toBe("precious\n");
    expect(await readdir(join(dir.path, "gxy"))).toEqual(["SKILL.md"]);
  });

  it.skipIf(process.platform === "win32")("refuses a symlink at the target without --force too", async () => {
    const real = join(dir.path, "real.md");
    await writeFile(real, "precious\n");
    await mkdir(join(dir.path, "gxy"));
    await symlink(real, join(dir.path, "gxy", "SKILL.md"));
    const { exitCode } = await runCli(["--out", dir.path]);
    expect(exitCode).toBe(64);
    expect(await readFile(real, "utf8")).toBe("precious\n");
  });

  it("fails with 73 when the directory cannot be made", async () => {
    const blocker = join(dir.path, "file");
    await writeFile(blocker, "x");
    const { exitCode, stderr } = await runCli(["--out", join(blocker, "sub")]);
    expect(exitCode).toBe(73);
    expect(stderr).toContain("Cannot write");
  });

  it("is quiet with --quiet", async () => {
    const out = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      await program().parseAsync(["node", "gxy", "--quiet", "skill", "--out", dir.path]);
      expect(err).not.toHaveBeenCalled();
    } finally {
      out.mockRestore();
      err.mockRestore();
      process.exitCode = 0;
    }
  });
});
