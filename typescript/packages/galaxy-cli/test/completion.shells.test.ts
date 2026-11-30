/**
 * The generated scripts, run in real shells. Each shell sources the script a real `gxy completion
 * <shell>` printed, then is asked what it would offer for a partial command line, and the answer
 * is compared with what the engine should have said.
 *
 * What each shell lets a script test do without a terminal:
 * - bash: set COMP_WORDS and COMP_CWORD as bash does, and call the completion function. `compopt`
 *   only works inside a real completion, so it is replaced by a function that records its calls.
 * - zsh: set `words`, `CURRENT` and `PREFIX` as the completion system does and call the function,
 *   with `_describe` and `_files` replaced by functions that print what they were given. That
 *   covers the script and not zsh's own matching; it was also run in a real terminal (a
 *   pseudo-terminal with compinit), by hand.
 * - PowerShell: `TabExpansion2`, the engine behind TAB, so this one is the real thing.
 * - fish: `complete -C`, the real thing too.
 *
 * A shell that is not installed is skipped, and the test's name says so.
 */
import { describe, it, expect, beforeAll } from "vitest";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { execa } from "execa";
import { buildBins } from "./support/gxy-bins";

const installed = (shell: string): boolean => spawnSync(shell, ["--version"], { stdio: "ignore" }).status === 0;
/** A shell that is not installed is skipped, and its tests are named so. */
const title = (shell: string): string => (installed(shell) ? shell : `${shell} (skipped: ${shell} is not installed)`);

let bin = "";
let work = "";

beforeAll(async () => {
  const root = mkdtempSync(join(process.env.GXY_TEST_ROOT ?? process.env.HOME ?? ".", "gxy-shells-"));
  bin = await buildBins(root);
  // The directory the shells run in, with files to complete.
  work = join(root, "work");
  mkdirSync(join(work, "data", "inputs-dir"), { recursive: true });
  writeFileSync(join(work, "payload.txt"), "");
  writeFileSync(join(work, "data", "inputs.json"), "{}");
  mkdirSync(join(work, "sp"));
  writeFileSync(join(work, "sp", "a b.json"), "{}");
}, 120_000);

interface Case {
  id: string;
  /** The line as typed, for the shells that take one. */
  line: string;
  /** The words as bash's COMP_WORDS has them: split at `=`, quotes kept. */
  words: string[];
  /** What should be offered, as a set. A function is a check on the list. */
  expect: string[] | ((got: string[]) => void);
}

const same = (want: string[]) => (got: string[]) => expect([...got].sort()).toEqual([...want].sort());

const CASES: Case[] = [
  {
    id: "top",
    line: "gxy ",
    words: ["gxy", ""],
    expect: (got) => {
      expect(got).toEqual(expect.arrayContaining(["auth", "get_user", "get_history_contents", "completion", "help"]));
      expect(got).not.toContain("__complete");
    },
  },
  { id: "prefix", line: "gxy au", words: ["gxy", "au"], expect: ["auth"] },
  {
    id: "nested",
    line: "gxy auth ",
    words: ["gxy", "auth", ""],
    expect: ["login", "status", "token", "env", "headers", "logout", "help"],
  },
  { id: "flag", line: "gxy get_history_contents id --or", words: ["gxy", "get_history_contents", "id", "--or"], expect: ["--order"] },
  {
    id: "enum",
    line: "gxy get_history_contents id --order name",
    words: ["gxy", "get_history_contents", "id", "--order", "name"],
    expect: ["name-asc", "name-dsc"],
  },
  { id: "format", line: "gxy --format ", words: ["gxy", "--format", ""], expect: ["table", "json", "text"] },
  { id: "unknown", line: "gxy bogus ", words: ["gxy", "bogus", ""], expect: [] },
  { id: "dashes", line: "gxy get_user -- ", words: ["gxy", "get_user", "--", ""], expect: [] },
  {
    id: "quoted",
    line: 'gxy get_histories --name "my history" --q',
    words: ["gxy", "get_histories", "--name", '"my history"', "--q"],
    expect: ["--quiet"],
  },
];

// The files are listed by the shell, so what it calls them differs (`./payload.txt` in PowerShell).
const FILE_CASES = {
  positional: { line: "gxy upload_file ", words: ["gxy", "upload_file", ""] },
  // A path with a directory in it: PowerShell reads `@name` as a splat and `@./x` as two words, so
  // a person there quotes the value, and only this form reaches the script as one word.
  atFile: { line: "gxy invoke_workflow wf --inputs @data/inp", words: ["gxy", "invoke_workflow", "wf", "--inputs", "@data/inp"] },
};

/** Parse a driver's output: `@@ id`, then the candidates, then `## notes`. */
function blocks(
  stdout: string,
  valueOf: (line: string) => string = (line) => line.split("\t")[0] as string,
): Map<string, { values: string[]; notes: string[] }> {
  const out = new Map<string, { values: string[]; notes: string[] }>();
  let cur: { values: string[]; notes: string[] } | undefined;
  for (const raw of stdout.split("\n")) {
    const line = raw.replace(/\r$/, "");
    if (line.startsWith("@@ ")) {
      cur = { values: [], notes: [] };
      out.set(line.slice(3), cur);
    } else if (cur && line.startsWith("## ")) cur.notes.push(line.slice(3));
    else if (cur && line.trim() !== "") cur.values.push(valueOf(line));
  }
  return out;
}

function check(c: Case, got: string[]) {
  if (typeof c.expect === "function") c.expect(got);
  else same(c.expect)(got);
}

const env = () => ({ ...process.env, PATH: `${bin}:${process.env.PATH}`, TERM: "dumb" });

const q = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

describe(title("bash"), () => {
  const ok = installed("bash");
  const driver = (name: string) => `
source <(${name} completion bash)
COMPOPTS=()
compopt() { COMPOPTS+=("$*"); }
drive() {
  local id=$1; shift
  COMP_WORDS=("$@"); COMP_CWORD=$(($# - 1)); COMP_LINE="$*"; COMP_POINT=\${#COMP_LINE}
  COMP_WORDBREAKS=$' \\t\\n"\\'><=;|&(:'
  COMPREPLY=(); COMPOPTS=()
  _${name.replace(/[^A-Za-z0-9]/g, "_")}_complete
  echo "@@ $id"
  ((\${#COMPREPLY[@]})) && printf '%s\\n' "\${COMPREPLY[@]}"
  echo "## \${COMPOPTS[*]}"
}
`;
  async function run(name: string, drives: [string, string[]][]) {
    const script = driver(name) + drives.map(([id, words]) => `drive ${id} ${words.map(q).join(" ")}`).join("\n");
    const r = await execa("bash", ["-c", script], { cwd: work, env: env(), reject: false });
    expect(r.stderr).toBe("");
    expect(r.exitCode).toBe(0);
    return blocks(r.stdout);
  }

  it.skipIf(!ok)("offers what the engine does, for each case", async () => {
    const got = await run("gxy", CASES.map((c) => [c.id, c.words]));
    for (const c of CASES) check(c, got.get(c.id)!.values);
  });

  it.skipIf(!ok)("puts the pieces of --flag=value back together, and offers the value alone", async () => {
    const got = await run("gxy", [
      ["split", ["gxy", "--format", "=", "j"]],
      ["splitEmpty", ["gxy", "--format", "="]],
      ["order", ["gxy", "get_history_contents", "id", "--order", "=", "name-a"]],
    ]);
    expect(got.get("split")!.values).toEqual(["json"]);
    expect(got.get("splitEmpty")!.values).toEqual(["table", "json", "text"]);
    expect(got.get("order")!.values).toEqual(["name-asc"]);
  });

  it.skipIf(!ok)("says no files for a directive of 4, and leaves them to bash for a path", async () => {
    const got = await run("gxy", [
      ["unknown", ["gxy", "bogus", ""]],
      ["enum", ["gxy", "--format", ""]],
      ["file", FILE_CASES.positional.words],
    ]);
    expect(got.get("unknown")!.notes[0]).toContain("+o default");
    expect(got.get("enum")!.notes[0]).toContain("+o default");
    expect(got.get("file")!.values).toEqual([]);
    expect(got.get("file")!.notes[0]).not.toContain("+o default");
  });

  it.skipIf(!ok)("lists @files with no space after, and quotes a name with a space in it", async () => {
    const got = await run("gxy", [
      ["at", FILE_CASES.atFile.words],
      ["space", ["gxy", "invoke_workflow", "wf", "--inputs", "@sp/a"]],
    ]);
    expect(got.get("at")!.values).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
    expect(got.get("at")!.notes[0]).toContain("-o nospace");
    expect(got.get("space")!.values).toEqual(["@sp/a\\ b.json"]);
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [
      ["top", ["galaxy-cli", "au"]],
      ["flag", ["galaxy-cli", "get_user", "--for"]],
    ]);
    expect(got.get("top")!.values).toEqual(["auth"]);
    expect(got.get("flag")!.values).toEqual(["--format"]);
  });

  it.skipIf(!ok)("says nothing, and prints no error, when the program it calls is not there", async () => {
    const got = await run("gxy", [["gone", ["gxy-is-not-installed", "x"]]]);
    expect(got.get("gone")!.values).toEqual([]);
  });
});

describe(title("zsh"), () => {
  const ok = installed("zsh");
  const driver = (name: string) => `
compdef() { :; }
_describe() { print -r -- "## describe $*"; print -rl -- "\${(@P)4}"; }
_files() { print -r -- "## files"; }
source <(${name} completion zsh)
drive() {
  local id=$1; shift
  words=("$@"); CURRENT=$#words; PREFIX=\${words[CURRENT]}
  print "@@ $id"
  _${name.replace(/[^A-Za-z0-9]/g, "_")}_complete
}
`;
  async function run(name: string, drives: [string, string[]][]) {
    const script = driver(name) + drives.map(([id, words]) => `drive ${id} ${words.map(q).join(" ")}`).join("\n");
    const r = await execa("zsh", ["-f", "-c", script], { cwd: work, env: env(), reject: false });
    expect(r.stderr).toBe("");
    expect(r.exitCode).toBe(0);
    // zsh's _describe lines are `value:description`; none of the values has a colon in it.
    return blocks(r.stdout, (line) => line.split(":")[0] as string);
  }

  it.skipIf(!ok)("offers what the engine does, for each case", async () => {
    const got = await run("gxy", CASES.map((c) => [c.id, c.words]));
    for (const c of CASES) check(c, got.get(c.id)!.values);
  });

  it.skipIf(!ok)("gives the descriptions to _describe", async () => {
    const script = driver("gxy") + "drive d gxy auth lo";
    const r = await execa("zsh", ["-f", "-c", script], { cwd: work, env: env(), reject: false });
    expect(r.stdout).toContain("login:Store an API key read from stdin");
    expect(r.stdout).toContain("-t gxy-values gxy described");
  });

  it.skipIf(!ok)("offers the --flag=value form with the flag in it", async () => {
    const got = await run("gxy", [["eq", ["gxy", "--format=j"]]]);
    expect(got.get("eq")!.values).toEqual(["--format=json"]);
  });

  it.skipIf(!ok)("falls back to _files for a path, and offers nothing else for an unknown command", async () => {
    const got = await run("gxy", [
      ["file", FILE_CASES.positional.words],
      ["unknown", ["gxy", "bogus", ""]],
    ]);
    expect(got.get("file")!.notes).toContain("files");
    expect(got.get("unknown")!.notes).not.toContain("files");
    expect(got.get("unknown")!.values).toEqual([]);
  });

  it.skipIf(!ok)("lists @files and asks for no space after them", async () => {
    const got = await run("gxy", [["at", FILE_CASES.atFile.words]]);
    expect(got.get("at")!.values).toContain("@data/inputs-dir/");
    expect(got.get("at")!.values).toContain("@data/inputs.json");
    expect(got.get("at")!.notes.join("\n")).toMatch(/-S/);
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [["top", ["galaxy-cli", "au"]]]);
    expect(got.get("top")!.values).toEqual(["auth"]);
  });
});

describe(title("pwsh"), () => {
  const ok = installed("pwsh");
  async function run(name: string, lines: [string, string][]) {
    const script = `
${name} completion powershell | Out-String | Invoke-Expression
foreach ($c in @(${lines.map(([id, line]) => `[pscustomobject]@{ id = '${id}'; line = '${line.replace(/'/g, "''")}' }`).join(", ")})) {
  "@@ $($c.id)"
  $r = TabExpansion2 -inputScript $c.line -cursorColumn $c.line.Length
  foreach ($m in $r.CompletionMatches) { $m.CompletionText }
}
`;
    const file = join(work, `driver-${Math.random().toString(36).slice(2)}.ps1`);
    writeFileSync(file, script);
    const r = await execa("pwsh", ["-NoProfile", "-NonInteractive", "-File", file], { cwd: work, env: env(), reject: false });
    expect(r.stderr).toBe("");
    expect(r.exitCode).toBe(0);
    return blocks(r.stdout);
  }
  const noSpaceOnly = (v: string[]) => v.filter((x) => x.trim() !== "");

  it.skipIf(!ok)("offers what the engine does, for each case", async () => {
    const got = await run("gxy", CASES.map((c) => [c.id, c.line]));
    for (const c of CASES) check(c, noSpaceOnly(got.get(c.id)!.values));
  });

  it.skipIf(!ok)("offers the --flag=value form with the flag in it", async () => {
    const got = await run("gxy", [["eq", "gxy --format=j"]]);
    expect(got.get("eq")!.values).toEqual(["--format=json"]);
  });

  it.skipIf(!ok)("leaves files to PowerShell for a path, and gives none for an unknown command", async () => {
    const got = await run("gxy", [
      ["file", FILE_CASES.positional.line],
      ["unknown", "gxy bogus "],
    ]);
    expect(got.get("file")!.values.some((v) => v.endsWith("payload.txt"))).toBe(true);
    expect(noSpaceOnly(got.get("unknown")!.values)).toEqual([]);
  });

  it.skipIf(!ok)("lists @files", async () => {
    const got = await run("gxy", [["at", FILE_CASES.atFile.line]]);
    expect(got.get("at")!.values.sort()).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [["top", "galaxy-cli au"]]);
    expect(got.get("top")!.values).toEqual(["auth"]);
  });
});

describe(title("fish"), () => {
  const ok = installed("fish");
  async function run(name: string, lines: [string, string][]) {
    const script = `
${name} completion fish | source
${lines.map(([id, line]) => `echo '@@ ${id}'; complete -C ${q(line)}`).join("\n")}
`;
    const r = await execa("fish", ["--no-config", "-c", script], { cwd: work, env: env(), reject: false });
    expect(r.exitCode).toBe(0);
    return blocks(r.stdout);
  }

  it.skipIf(!ok)("offers what the engine does, for each case", async () => {
    const got = await run("gxy", CASES.map((c) => [c.id, c.line]));
    for (const c of CASES) check(c, got.get(c.id)!.values);
  });

  it.skipIf(!ok)("leaves files to fish for a path, and lists @files", async () => {
    const got = await run("gxy", [
      ["file", FILE_CASES.positional.line],
      ["at", FILE_CASES.atFile.line],
    ]);
    expect(got.get("file")!.values).toContain("payload.txt");
    expect(got.get("at")!.values.sort()).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [["top", "galaxy-cli au"]]);
    expect(got.get("top")!.values).toEqual(["auth"]);
  });
});
