/**
 * The generated scripts, run in real shells. Each shell sources the script a real `gxy completion
 * <shell>` printed, then is asked what it would offer for a partial command line, and the answer
 * is compared with what the engine should have said.
 *
 * What each shell lets a script test do without a terminal:
 * - bash: set COMP_LINE and COMP_POINT as bash does, and call the completion function. `compopt`
 *   only works inside a real completion, so it is replaced by a function that records its calls.
 *   What readline then does with the reply is checked separately, in a pseudo-terminal.
 * - zsh: set `words`, `CURRENT` and `PREFIX` as the completion system does and call the function,
 *   with `_describe` and `_files` replaced by functions that print what they were given. That
 *   covers the script and not zsh's own matching; it was also run in a real terminal (a
 *   pseudo-terminal with compinit), by hand.
 * - PowerShell: `TabExpansion2`, the engine behind TAB, so this one is the real thing. It runs in
 *   PowerShell 7 (`pwsh`) and, on Windows, in Windows PowerShell 5.1 (`powershell`) too.
 * - fish: `complete -C`, the real thing too.
 *
 * A shell that is not installed is skipped, and the test's name says so.
 */
import { describe, it, expect, beforeAll } from "vitest";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { delimiter, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { execa } from "execa";
import { buildBins } from "./support/gxy-bins";

// Windows PowerShell 5.1 has no --version (its -Version picks an engine), so it is asked to exit.
const probe = (shell: string): string[] => (shell === "powershell" ? ["-NoProfile", "-Command", "exit 0"] : ["--version"]);
const installed = (shell: string): boolean => spawnSync(shell, probe(shell), { stdio: "ignore" }).status === 0;
/** A shell that is not installed is skipped, and its tests are named so. */
const title = (shell: string): string => (installed(shell) ? shell : `${shell} (skipped: ${shell} is not installed)`);
/**
 * The bash script needs bash 4 or later, as the README says. macOS's stock /bin/bash is 3.2, where
 * `source <(...)` loads nothing, so there the bash tests are skipped rather than failing.
 */
const bashVersion = spawnSync("bash", ["-c", 'echo "$BASH_VERSINFO"'], { encoding: "utf8" });
const bashMajor = bashVersion.status === 0 ? Number.parseInt(bashVersion.stdout, 10) : Number.NaN;
const bashOk = bashMajor >= 4;
const bashTitle =
  bashOk || Number.isNaN(bashMajor) ? title("bash") : `bash (skipped: bash ${bashMajor} is older than 4, which the script needs)`;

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
  /** The words as the shells that take words (zsh) have them, quotes kept. */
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
  { id: "authFlag", line: "gxy auth --fo", words: ["gxy", "auth", "--fo"], expect: ["--format"] },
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
  { id: "shells", line: "gxy completion ", words: ["gxy", "completion", ""], expect: ["bash", "zsh", "fish", "powershell"] },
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
  // A path with a directory in it, which PowerShell lets through unquoted (`@name` alone is a splat).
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

// The variable is `Path` on Windows, and two spellings of it would not both reach the child, so reuse the one that is there.
const pathKey = Object.keys(process.env).find((k) => k.toUpperCase() === "PATH") ?? "PATH";
const env = () => ({ ...process.env, [pathKey]: `${bin}${delimiter}${process.env[pathKey]}`, TERM: "dumb" });

const q = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

/** What bash starts with: `bash --norc -i` shows exactly this. It has `@`, which readline treats specially. */
const BASH_WORDBREAKS = `$' \\t\\n"\\'@><=;|&(:'`;
/** The same without `@`, as a person's own setting or another distribution's may be. */
const BASH_WORDBREAKS_NO_AT = `$' \\t\\n"\\'><=;|&(:'`;

describe(bashTitle, { timeout: 60_000 }, () => {
  const ok = bashOk;
  const driver = (name: string, breaks: string) => `
source <(${name} completion bash)
COMPOPTS=()
compopt() { COMPOPTS+=("$*"); }
drive() {
  local id=$1 line=$2 point=\${3:-\${#2}}
  # bash sets COMP_LINE and COMP_POINT to the command and the cursor in it. The script reads those
  # and not COMP_WORDS, which is cut at every character in COMP_WORDBREAKS.
  COMP_LINE=$line; COMP_POINT=$point
  COMP_WORDS=($line); COMP_CWORD=$((\${#COMP_WORDS[@]} - 1)); [[ $line == *' ' ]] && COMP_CWORD=\${#COMP_WORDS[@]}
  COMP_WORDBREAKS=${breaks}
  COMPREPLY=(); COMPOPTS=()
  _${name.replace(/[^A-Za-z0-9]/g, "_")}_complete
  echo "@@ $id"
  ((\${#COMPREPLY[@]})) && printf '%s\\n' "\${COMPREPLY[@]}"
  echo "## \${COMPOPTS[*]}"
}
`;
  async function run(name: string, drives: [string, string, number?][], breaks = BASH_WORDBREAKS) {
    const script =
      driver(name, breaks) + drives.map(([id, line, point]) => `drive ${id} ${q(line)}${point === undefined ? "" : ` ${point}`}`).join("\n");
    const r = await execa("bash", ["-c", script], { cwd: work, env: env(), reject: false });
    expect(r.stderr).toBe("");
    expect(r.exitCode).toBe(0);
    return blocks(r.stdout);
  }

  for (const [label, breaks] of [
    ["bash's default COMP_WORDBREAKS", BASH_WORDBREAKS],
    ["COMP_WORDBREAKS without @", BASH_WORDBREAKS_NO_AT],
  ] as const) {
    describe(label, () => {
      it.skipIf(!ok)("offers what the engine does, for each case", async () => {
        const got = await run("gxy", CASES.map((c) => [c.id, c.line]), breaks);
        for (const c of CASES) check(c, got.get(c.id)!.values);
      });

      it.skipIf(!ok)("offers the value alone for --flag=value, however the line was split", async () => {
        const got = await run(
          "gxy",
          [
            ["split", "gxy --format=j"],
            ["splitEmpty", "gxy --format="],
            ["order", "gxy get_history_contents id --order=name-a"],
            ["at", "gxy invoke_workflow wf --inputs=@data/inputs."],
            ["atEq", "gxy invoke_workflow wf --inputs=@"],
          ],
          breaks,
        );
        expect(got.get("split")!.values).toEqual(["json"]);
        expect(got.get("splitEmpty")!.values).toEqual(["table", "json", "text"]);
        expect(got.get("order")!.values).toEqual(["name-asc"]);
        expect(got.get("at")!.values).toEqual(["@data/inputs.json"]);
        expect(got.get("atEq")!.values).toEqual(["@data/", "@payload.txt", "@sp/"]);
      });

      it.skipIf(!ok)("lists @files, even though @ breaks a word, with no space after a directory", async () => {
        const got = await run(
          "gxy",
          [
            ["at", FILE_CASES.atFile.line],
            ["atBare", "gxy invoke_workflow wf --inputs @d"],
            ["atOnly", "gxy invoke_workflow wf --inputs @"],
          ],
          breaks,
        );
        expect(got.get("at")!.values).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
        expect(got.get("at")!.notes[0]).toContain("-o nospace");
        expect(got.get("atBare")!.values).toEqual(["@data/"]);
        expect(got.get("atOnly")!.values).toEqual(["@data/", "@payload.txt", "@sp/"]);
      });

      it.skipIf(!ok)("leaves bash to add a space after a single file", async () => {
        const got = await run("gxy", [["one", "gxy invoke_workflow wf --inputs @data/inputs.j"]], breaks);
        expect(got.get("one")!.values).toEqual(["@data/inputs.json"]);
        expect(got.get("one")!.notes[0]).not.toContain("nospace");
      });

      it.skipIf(!ok)("quotes a name with a space in it, unless the word is already inside quotes", async () => {
        const got = await run(
          "gxy",
          [
            ["bare", "gxy invoke_workflow wf --inputs @sp/a"],
            ["single", "gxy invoke_workflow wf --inputs '@sp/a"],
            ["double", 'gxy invoke_workflow wf --inputs "@sp/a'],
            ["eqSingle", "gxy invoke_workflow wf --inputs='@sp/a"],
            ["escaped", "gxy invoke_workflow wf --inputs @sp/a\\ "],
          ],
          breaks,
        );
        expect(got.get("bare")!.values).toEqual(["@sp/a\\ b.json"]);
        expect(got.get("single")!.values).toEqual(["@sp/a b.json"]);
        expect(got.get("double")!.values).toEqual(["@sp/a b.json"]);
        expect(got.get("eqSingle")!.values).toEqual(["@sp/a b.json"]);
        expect(got.get("escaped")!.values).toEqual(["@sp/a\\ b.json"]);
      });

      it.skipIf(!ok)("completes a word that starts with a quote, and passes the program the unquoted words", async () => {
        const got = await run(
          "gxy",
          [
            ["single", "gxy 'au"],
            ["double", 'gxy "au'],
            ["quotedWord", "gxy 'get_history_contents' id --or"],
            ["spaceWord", 'gxy get_histories --name "my history" --q'],
            ["closed", "gxy 'auth' lo"],
            ["flag", "gxy get_user '--for"],
          ],
          breaks,
        );
        expect(got.get("single")!.values).toEqual(["auth"]);
        expect(got.get("double")!.values).toEqual(["auth"]);
        expect(got.get("quotedWord")!.values).toEqual(["--order"]);
        expect(got.get("spaceWord")!.values).toEqual(["--quiet"]);
        expect(got.get("closed")!.values).toEqual(["login", "logout"]);
        expect(got.get("flag")!.values).toEqual(["--format"]);
      });

      it.skipIf(!ok)("completes at the cursor, not at the end of the line", async () => {
        const got = await run("gxy", [["mid", "gxy au --format json", 6]], breaks);
        expect(got.get("mid")!.values).toEqual(["auth"]);
      });
    });
  }

  it.skipIf(!ok)("says no files for a directive of 4, and leaves them to bash for a path", async () => {
    const got = await run("gxy", [
      ["unknown", "gxy bogus "],
      ["enum", "gxy --format "],
      ["file", FILE_CASES.positional.line],
    ]);
    expect(got.get("unknown")!.notes[0]).toContain("+o default");
    expect(got.get("enum")!.notes[0]).toContain("+o default");
    expect(got.get("file")!.values).toEqual([]);
    expect(got.get("file")!.notes[0]).not.toContain("+o default");
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [
      ["top", "galaxy-cli au"],
      ["flag", "galaxy-cli get_user --for"],
    ]);
    expect(got.get("top")!.values).toEqual(["auth"]);
    expect(got.get("flag")!.values).toEqual(["--format"]);
  });

  it.skipIf(!ok)("says nothing, and prints no error, when the program it calls is not there", async () => {
    const got = await run("gxy", [["gone", "gxy-is-not-installed x"]]);
    expect(got.get("gone")!.values).toEqual([]);
  });
});

/**
 * bash in a real terminal: readline decides where in the word the reply goes, and a test that calls
 * the function can't see that. (readline keeps an `@` that breaks a word as the start of what it
 * replaces, and drops any other break character, which the script has to allow for.) It needs
 * python3, to drive the terminal.
 */
// Python's `pty` module is Unix-only, so on Windows there is no terminal to drive.
const ptyTitle =
  process.platform === "win32"
    ? "bash in a pseudo-terminal (skipped: Python's pty module is Unix-only)"
    : installed("python3")
      ? bashTitle + " in a pseudo-terminal"
      : "bash in a pseudo-terminal (skipped: python3 is not installed)";
describe(ptyTitle, { timeout: 60_000 }, () => {
  const ok = bashOk && installed("python3") && process.platform !== "win32";
  const helper = fileURLToPath(new URL("./support/readline-bash.py", import.meta.url));
  /** Type `typed` (a `\t` is TAB) into an interactive bash that has sourced the script. */
  async function type(typed: string, setup = "") {
    const r = await execa(
      "python3",
      ["-I", helper, work, `export PATH=${q(bin)}:$PATH; ${setup}\nsource <(gxy completion bash)`, typed],
      { env: env(), reject: false },
    );
    expect(r.exitCode).toBe(0);
    return r.stdout.replace(/\n$/, "");
  }
  const noAt = "COMP_WORDBREAKS=${COMP_WORDBREAKS//@/}"; // eslint-disable-line no-template-curly-in-string

  it.skipIf(!ok)("completes after an @ without losing it, with the default COMP_WORDBREAKS", async () => {
    const [dir, file, eq] = await Promise.all([
      type("gxy invoke_workflow wf --inputs @d\\t"),
      type("gxy invoke_workflow wf --inputs @data/inputs.j\\t"),
      type("gxy invoke_workflow wf --inputs=@data/inputs.j\\t"),
    ]);
    expect(dir).toBe("gxy invoke_workflow wf --inputs @data/");
    // A directory is not the end of the word, so no space; a file is, so one space.
    expect(file).toMatch(/--inputs @data\/inputs\.json $/);
    expect(eq).toMatch(/--inputs=@data\/inputs\.json $/);
  });

  it.skipIf(!ok)("does the same when @ is not in COMP_WORDBREAKS", async () => {
    const [dir, eq] = await Promise.all([
      type("gxy invoke_workflow wf --inputs @d\\t", noAt),
      type("gxy invoke_workflow wf --inputs=@data/inputs.j\\t", noAt),
    ]);
    expect(dir).toBe("gxy invoke_workflow wf --inputs @data/");
    expect(eq).toMatch(/--inputs=@data\/inputs\.json $/);
  });

  it.skipIf(!ok)("completes a path after --flag=, as it does after the flag and a space", async () => {
    const [eq, space, quoted] = await Promise.all([
      type("gxy download_dataset id --file-path=./pay\\t"),
      type("gxy download_dataset id --file-path ./pay\\t"),
      type("gxy download_dataset id --file-path='./pay\\t"),
    ]);
    expect(eq).toMatch(/--file-path=\.\/payload\.txt $/);
    expect(space).toMatch(/--file-path \.\/payload\.txt $/);
    expect(quoted).toMatch(/--file-path='\.\/payload\.txt' $/);
  });

  it.skipIf(!ok)("completes a word that starts with a quote, and closes the quote", async () => {
    const [single, double, file, bare] = await Promise.all([
      type("gxy 'au\\t"),
      type('gxy "au\\t'),
      type("gxy invoke_workflow wf --inputs '@sp/a\\t"),
      type("gxy invoke_workflow wf --inputs @sp/a\\t"),
    ]);
    expect(single).toMatch(/^gxy 'auth'\s*$/);
    expect(double).toMatch(/^gxy "auth"\s*$/);
    expect(file).toMatch(/--inputs '@sp\/a b\.json' $/);
    expect(bare).toMatch(/--inputs @sp\/a\\ b\.json\s*$/);
  });
});

describe(title("zsh"), { timeout: 60_000 }, () => {
  const ok = installed("zsh");
  const driver = (name: string) => `
compdef() { :; }
_describe() { print -r -- "## describe $*"; print -rl -- "\${(@P)4}"; }
_files() { print -r -- "## files"; print -r -- "## prefix $PREFIX"; }
# compset only works inside a real completion. This one does what \`compset -P '*='\` does to PREFIX.
compset() { [[ $1 == -P && $2 == '*=' && $PREFIX == *=* ]] && PREFIX=\${PREFIX#*=}; }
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
    expect(r.stdout).toContain("login:Log in with the device flow, or store an API key from stdin");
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

  it.skipIf(!ok)("gives _files the path alone after --flag=, and leaves other words as they are", async () => {
    const got = await run("gxy", [
      ["eq", ["gxy", "download_dataset", "id", "--file-path=./o"]],
      ["sep", ["gxy", "download_dataset", "id", "--file-path", "./o"]],
      ["pos", ["gxy", "upload_file", "./o"]],
    ]);
    expect(got.get("eq")!.notes).toEqual(["files", "prefix ./o"]);
    expect(got.get("sep")!.notes).toEqual(["files", "prefix ./o"]);
    expect(got.get("pos")!.notes).toEqual(["files", "prefix ./o"]);
  });

  it.skipIf(!ok)("lists @files and asks for no space after them", async () => {
    const got = await run("gxy", [["at", FILE_CASES.atFile.words]]);
    expect(got.get("at")!.values).toContain("@data/inputs-dir/");
    expect(got.get("at")!.values).toContain("@data/inputs.json");
    expect(got.get("at")!.notes.join("\n")).toMatch(/-S/);
  });

  it.skipIf(!ok)("registers itself when sourced after compinit", async () => {
    const script = `autoload -U compinit; compinit -u -D; source <(gxy completion zsh); print -r -- "$_comps[gxy]"`;
    const r = await execa("zsh", ["-f", "-c", script], { cwd: work, env: env(), reject: false });
    expect(r.stderr).toBe("");
    expect(r.stdout.trim()).toBe("_gxy_complete");
  });

  it.skipIf(!ok)("says so, and does not fail, when sourced before compinit", async () => {
    const r = await execa("zsh", ["-f", "-c", "source <(gxy completion zsh); echo done=$?"], { cwd: work, env: env(), reject: false });
    expect(r.stdout.trim()).toBe("done=0");
    expect(r.stderr).toContain("compinit has not run");
    expect(r.stderr).not.toContain("command not found");
  });

  it.skipIf(!ok)("asks for no space after a directory but leaves it for a single file", async () => {
    const got = await run("gxy", [
      ["dir", ["gxy", "invoke_workflow", "wf", "--inputs", "@data/inputs-d"]],
      ["file", ["gxy", "invoke_workflow", "wf", "--inputs", "@data/inputs.j"]],
    ]);
    expect(got.get("dir")!.notes.join("\n")).toMatch(/-S/);
    expect(got.get("file")!.values).toEqual(["@data/inputs.json"]);
    expect(got.get("file")!.notes.join("\n")).not.toMatch(/-S/);
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [["top", ["galaxy-cli", "au"]]]);
    expect(got.get("top")!.values).toEqual(["auth"]);
  });
});

// Each case starts pwsh and, on Windows, a .cmd shim and node for every TAB, which takes longer than the default 5 s.
for (const shell of ["pwsh", "powershell"]) describe(title(shell), { timeout: 60_000 }, () => {
  const ok = installed(shell);
  async function run(name: string, lines: [string, string][], prelude = "") {
    const script = `
${prelude}
${name} completion powershell | Out-String | Invoke-Expression
foreach ($c in @(${lines.map(([id, line]) => `[pscustomobject]@{ id = '${id}'; line = '${line.replace(/'/g, "''")}' }`).join(", ")})) {
  "@@ $($c.id)"
  $r = TabExpansion2 -inputScript $c.line -cursorColumn $c.line.Length
  foreach ($m in $r.CompletionMatches) { $m.CompletionText }
}
`;
    const file = join(work, `driver-${Math.random().toString(36).slice(2)}.ps1`);
    writeFileSync(file, script);
    // Windows PowerShell 5.1 runs no script files by default on Windows 10 and 11. This allows them
    // for this one process. A Group Policy still wins.
    const policy = shell === "powershell" ? ["-ExecutionPolicy", "Bypass"] : [];
    const r = await execa(shell, ["-NoProfile", "-NonInteractive", ...policy, "-File", file], { cwd: work, env: env(), reject: false });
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

  it.skipIf(!ok)("completes a word that starts with a quote, and quotes what it offers the same way", async () => {
    const got = await run("gxy", [
      ["single", "gxy 'au"],
      ["double", 'gxy "au'],
      ["flag", "gxy get_user '--for"],
      ["atSingle", "gxy invoke_workflow wf --inputs '@data/inp"],
      ["atDouble", 'gxy invoke_workflow wf --inputs "@data/inp'],
      ["atSpace", "gxy invoke_workflow wf --inputs '@sp/a"],
      ["atSpaceDouble", 'gxy invoke_workflow wf --inputs "@sp/a'],
      ["atFlat", "gxy invoke_workflow wf --inputs '@pay"],
      ["after", "gxy get_histories --name 'my history' --q"],
    ]);
    expect(got.get("single")!.values).toEqual(["'auth'"]);
    expect(got.get("double")!.values).toEqual(['"auth"']);
    expect(got.get("flag")!.values).toEqual(["'--format'"]);
    expect(got.get("atSingle")!.values.sort()).toEqual(["'@data/inputs-dir/'", "'@data/inputs.json'"]);
    expect(got.get("atDouble")!.values.sort()).toEqual(['"@data/inputs-dir/"', '"@data/inputs.json"']);
    expect(got.get("atSpace")!.values).toEqual(["'@sp/a b.json'"]);
    expect(got.get("atSpaceDouble")!.values).toEqual(['"@sp/a b.json"']);
    expect(got.get("atFlat")!.values).toEqual(["'@payload.txt'"]);
    expect(got.get("after")!.values).toEqual(["--quiet"]);
  });

  // PowerShell reads an unquoted `@name` as splatting. These are the forms it lets through, and
  // the one it doesn't, as `gxy invoke_workflow --help` and the README say.
  it.skipIf(!ok)("lists @files in the forms PowerShell lets reach the script", async () => {
    const got = await run("gxy", [
      ["lone", "gxy invoke_workflow wf --inputs @"],
      ["dirName", "gxy invoke_workflow wf --inputs @data/inp"],
      ["equals", "gxy invoke_workflow wf --inputs=@data/inp"],
      ["quotedBare", "gxy invoke_workflow wf --inputs '@d"],
      ["bareName", "gxy invoke_workflow wf --inputs @d"],
    ]);
    expect(got.get("lone")!.values).toContain("@data/");
    // A name with nothing after the "@" but a name is a splat, so it is quoted when it is offered.
    expect(got.get("lone")!.values).toContain("'@payload.txt'");
    expect(got.get("dirName")!.values.sort()).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
    expect(got.get("equals")!.values.sort()).toEqual(["--inputs=@data/inputs-dir/", "--inputs=@data/inputs.json"]);
    expect(got.get("quotedBare")!.values).toContain("'@data/'");
    // The one that does not work: PowerShell completes variable names and never calls the script.
    expect(got.get("bareName")!.values).not.toContain("@data/");
  });

  // The empty word after a space has to reach `__complete` as an empty argument. Legacy passing
  // (Windows PowerShell 5.1, and pwsh with the variable set to Legacy, or on a .cmd launcher in
  // Windows mode) drops it unless it is sent as two quotes; Standard would send the two quotes as
  // they are. Setting the variable here covers the modes on any host; the .cmd case in Windows
  // mode is only reached on a Windows host. Windows PowerShell 5.1 has no such variable (it
  // always passes the Legacy way), so there it is left unset, as it is on a person's machine.
  for (const mode of shell === "pwsh" ? ["Legacy", "Standard", "Windows"] : [undefined]) {
    it.skipIf(!ok)(`gives the empty word after a space to the program in ${mode ?? "its own"} passing`, async () => {
      const got = await run("gxy", [["subs", "gxy auth "], ["top", "gxy "]], mode ? `$PSNativeCommandArgumentPassing = '${mode}'` : "");
      expect(got.get("subs")!.values.sort()).toEqual(["env", "headers", "help", "login", "logout", "status", "token"]);
      expect(got.get("top")!.values).toContain("auth");
    });
  }

  it.skipIf(!ok)("leaves a word it has nothing for as it is, rather than replacing it with a space", async () => {
    const got = await run("gxy", [
      ["free", "gxy get_histories --name fo"],
      ["quoted", "gxy get_histories --name 'fo"],
    ]);
    expect(got.get("free")!.values).toEqual(["fo"]);
    expect(got.get("quoted")!.values).toEqual(["'fo'"]);
  });

  it.skipIf(!ok)("lists @files", async () => {
    const got = await run("gxy", [["at", FILE_CASES.atFile.line]]);
    expect(got.get("at")!.values.sort()).toEqual(["@data/inputs-dir/", "@data/inputs.json"]);
  });

  // On Windows a path is typed with a backslash, and what is offered keeps it, in every form
  // PowerShell lets an @file through. Typed bare or quoted, it is offered quoted; after `=`, as
  // the whole `--inputs=@...` word, unquoted. Elsewhere a backslash is part of a name, not a
  // separator.
  it.skipIf(!ok || process.platform !== "win32")("lists @files after a backslash, keeping it", async () => {
    const got = await run("gxy", [
      ["bare", "gxy invoke_workflow wf --inputs @data\\inp"],
      ["quoted", "gxy invoke_workflow wf --inputs '@data\\inp"],
      ["equals", "gxy invoke_workflow wf --inputs=@data\\inp"],
    ]);
    const offered = Object.fromEntries(["bare", "quoted", "equals"].map((id) => [id, got.get(id)!.values.sort()]));
    expect(offered).toEqual({
      bare: ["'@data\\inputs-dir\\'", "'@data\\inputs.json'"],
      quoted: ["'@data\\inputs-dir\\'", "'@data\\inputs.json'"],
      equals: ["--inputs=@data\\inputs-dir\\", "--inputs=@data\\inputs.json"],
    });
  });

  it.skipIf(!ok)("completes galaxy-cli when it is the one that printed the script", async () => {
    const got = await run("galaxy-cli", [["top", "galaxy-cli au"]]);
    expect(got.get("top")!.values).toEqual(["auth"]);
  });

  // In Windows passing, npm's .ps1 shim is what runs, and it hands the words to node.exe in
  // Standard, so the empty word must go as it is even though a .cmd sits beside it. Get-Command
  // answers here as Windows does for npm's layout, so this runs on any host where the program
  // that really starts is Standard too. It is skipped on Windows: `& gxy` does not go through the
  // faked Get-Command, it starts the .cmd that buildBins put on the PATH, which gets Legacy and
  // drops the empty word, so the fake would disagree with the program. The next test is the same
  // check against a real .ps1 shim with a .cmd beside it, and it runs on Windows.
  it.skipIf(!ok || process.platform === "win32")("sends the empty word as it is when the program found first is a .ps1 script, in Windows passing", async () => {
    const prelude = `$PSNativeCommandArgumentPassing = 'Windows'
function global:Get-Command {
  [CmdletBinding()] param([Parameter(Position = 0)] [string]$Name, [string]$CommandType)
  if ($CommandType -eq 'Application') { [pscustomobject]@{ CommandType = 'Application'; Source = 'C:\\npm\\gxy.cmd' } }
  else { [pscustomobject]@{ CommandType = 'ExternalScript'; Source = 'C:\\npm\\gxy.ps1' } }
}`;
    const got = await run("gxy", [["subs", "gxy auth "], ["top", "gxy "]], prelude);
    expect(got.get("subs")!.values.sort()).toEqual(["env", "headers", "help", "login", "logout", "status", "token"]);
    expect(got.get("top")!.values).toContain("auth");
  });

  // npm installs a global program as a .cmd and a .ps1 shim, and PowerShell prefers the .ps1. It
  // forwards \`$args\`, and a bare \`--\` never gets into \`$args\`: the binder takes it as the end of
  // parameters. Without the \`--\`, the flags in the line would be read as flags of \`__complete\`.
  // The .cmd beside it is there as in npm's layout: the completer must not take it for what runs,
  // or on Windows it would send the empty word as two quotes, which node.exe gets as two quotes.
  // Windows passing is set, as pwsh 7.3+ has it by default on Windows, so the cases with an empty
  // word (`gxy `, `gxy auth `) are the ones that check this on a Windows host.
  it.skipIf(!ok)("works when the program is a .ps1 shim that forwards $args, as npm's is", async () => {
    const dir = join(dirname(bin), "shim");
    mkdirSync(dir, { recursive: true });
    const js = join(dirname(bin), "dist", "gxy.js");
    writeFileSync(
      join(dir, "gxy.ps1"),
      `#!/usr/bin/env pwsh\n& '${process.execPath.replace(/'/g, "''")}' '${js.replace(/'/g, "''")}' $args\nexit $LASTEXITCODE\n`,
    );
    writeFileSync(join(dir, "gxy.cmd"), `@echo off\r\n"${process.execPath}" "${js}" %*\r\n`);
    const prelude = `${shell === "pwsh" ? "$PSNativeCommandArgumentPassing = 'Windows'" : ""}
$env:${pathKey} = '${dir.replace(/'/g, "''")}' + [System.IO.Path]::PathSeparator + $env:${pathKey}
if ((Get-Command gxy | Select-Object -First 1).CommandType -ne 'ExternalScript') { throw 'gxy is not the .ps1 shim' }`;
    const got = await run("gxy", CASES.map((c) => [c.id, c.line]), prelude);
    for (const c of CASES) check(c, noSpaceOnly(got.get(c.id)!.values));
    expect(got.get("nested")!.values.sort()).toEqual(["env", "headers", "help", "login", "logout", "status", "token"]);
    expect(got.get("top")!.values).toContain("auth");
  });
});

describe(title("fish"), { timeout: 60_000 }, () => {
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
