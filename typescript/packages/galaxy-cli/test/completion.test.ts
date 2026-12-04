import { describe, it, expect, vi, afterEach, beforeAll } from "vitest";
import { mkdirSync, mkdtempSync, writeFileSync, symlinkSync } from "node:fs";
import { join } from "node:path";
import { allOperations } from "@galaxyproject/galaxy-ops";
import { z } from "zod";
import { buildProgram } from "../src/program";
import { complete, format, DIRECTIVE_NO_FILE, DIRECTIVE_NO_SPACE } from "../src/completion/complete";
import { SHELLS, completionScript } from "../src/completion/scripts";
import { classifyField, enumValues, flagName, pathFields } from "../src/flags";
import { EX_USAGE } from "../src/exit";

/** Candidate values for a partial command line, the last word being the one under the cursor. */
function values(...words: string[]): string[] {
  return complete(buildProgram({ invokedAs: "gxy" }), words).candidates.map((c) => c.value);
}
function directive(...words: string[]): number {
  return complete(buildProgram({ invokedAs: "gxy" }), words).directive;
}

/** Runs the real program on argv, in process, with the console captured. */
async function run(argv: string[], invokedAs = "gxy", deps: Parameters<typeof buildProgram>[0] = {}) {
  const out = vi.spyOn(console, "log").mockImplementation(() => {});
  const err = vi.spyOn(console, "error").mockImplementation(() => {});
  process.exitCode = 0;
  try {
    await buildProgram({ invokedAs, ...deps }).parseAsync(["node", invokedAs, ...argv]);
    return {
      stdout: out.mock.calls.flat().join("\n"),
      stderr: err.mock.calls.flat().join("\n"),
      exitCode: process.exitCode ?? 0,
    };
  } finally {
    out.mockRestore();
    err.mockRestore();
    process.exitCode = 0;
  }
}

afterEach(() => {
  vi.restoreAllMocks();
  process.exitCode = 0;
});

describe("completion engine: subcommands", () => {
  it("offers every command at the top level, with the nested group, and hides __complete", () => {
    const got = values("");
    expect(got).toContain("auth");
    expect(got).toContain("completion");
    expect(got).toContain("help");
    for (const op of allOperations) expect(got).toContain(op.name);
    expect(got).not.toContain("__complete");
  });

  it("narrows by the partial word", () => {
    expect(values("au")).toEqual(["auth"]);
    expect(values("comp")).toEqual(["completion"]);
    expect(values("get_hist").sort()).toEqual(
      allOperations.map((o) => o.name).filter((n) => n.startsWith("get_hist")).sort(),
    );
  });

  it("completes the nested auth subcommands", () => {
    expect(values("auth", "").sort()).toEqual(["env", "headers", "help", "login", "logout", "status", "token"]);
    expect(values("auth", "lo").sort()).toEqual(["login", "logout"]);
  });

  it("skips the global flags and their values on the way to the command", () => {
    expect(values("--format", "json", "au")).toEqual(["auth"]);
    expect(values("--quiet", "--url", "https://g.example", "auth", "to")).toEqual(["token"]);
  });

  it("completes the command `help` shows help for", () => {
    expect(values("help", "")).toContain("auth");
    expect(values("help", "")).not.toContain("help");
    expect(values("help", "auth", "")).toContain("login");
  });

  it("gives a description to show beside each command", () => {
    const c = complete(buildProgram({ invokedAs: "gxy" }), ["auth", ""]).candidates.find((x) => x.value === "login");
    expect(c?.description).toBe("Log in with the device flow, or store an API key from stdin");
  });

  it("completes nothing for an empty command line", () => {
    expect(complete(buildProgram(), [])).toEqual({ candidates: [], directive: DIRECTIVE_NO_FILE });
  });
});

describe("completion engine: flags", () => {
  it("offers the command's own flags and the global ones, long names only", () => {
    const got = values("get_history_contents", "historyId", "--");
    expect(got).toEqual(expect.arrayContaining(["--limit", "--offset", "--order", "--deleted", "--no-deleted", "--visible"]));
    expect(got).toEqual(expect.arrayContaining(["--format", "--url", "--profile", "--quiet", "--timeout", "--api-key", "--help"]));
    expect(got.every((v) => v.startsWith("--"))).toBe(true);
  });

  it("offers each operation's inputs as flags, spelled as the command line takes them", () => {
    for (const op of allOperations) {
      const got = values(op.name, "--");
      for (const [key, schema] of Object.entries(op.input)) {
        if (classifyField(schema as z.ZodTypeAny) === "positional") continue;
        expect(got, `${op.name} --${flagName(key)}`).toContain(`--${flagName(key)}`);
      }
    }
  });

  it("offers a group's global flags too", () => {
    expect(values("auth", "login", "--")).toEqual(expect.arrayContaining(["--host", "--with-token", "--insecure-storage", "--url"]));
  });

  it("narrows by the partial flag", () => {
    expect(values("get_history_contents", "id", "--li")).toEqual(["--limit"]);
    expect(values("get_history_contents", "id", "--no-")).toEqual(["--no-deleted", "--no-visible"]);
  });

  it("does not offer a flag that is already on the line, nor its negation", () => {
    expect(values("get_history_contents", "id", "--deleted", "--")).not.toContain("--deleted");
    expect(values("get_history_contents", "id", "--deleted", "--")).not.toContain("--no-deleted");
    expect(values("--quiet", "get_user", "--q")).toEqual([]);
  });

  it("offers a variadic flag again, since it can be given twice", () => {
    expect(values("recommend_biocontainer", "--packages", "samtools", "--pack")).toEqual(["--packages"]);
  });

  it("offers nothing for a flag it does not know", () => {
    expect(values("get_user", "--zzz")).toEqual([]);
    expect(directive("get_user", "--zzz")).toBe(DIRECTIVE_NO_FILE);
  });

  it("describes a flag with the first sentence of its help", () => {
    const c = complete(buildProgram({ invokedAs: "gxy" }), ["--"]).candidates;
    expect(c.find((x) => x.value === "--format")?.description).toBe("output format: table|json|text");
    expect(c.every((x) => !(x.description ?? "").includes("\n"))).toBe(true);
  });
});

describe("completion engine: values", () => {
  it("offers the global --format values", () => {
    expect(values("--format", "")).toEqual(["table", "json", "text"]);
    expect(values("--format", "j")).toEqual(["json"]);
    expect(values("get_user", "--format", "t")).toEqual(["table", "text"]);
  });

  it("offers the shell names after `completion`, and nothing after the shell", () => {
    expect(values("completion", "")).toEqual(["bash", "zsh", "fish", "powershell"]);
    expect(values("completion", "p")).toEqual(["powershell"]);
    expect(directive("completion", "")).toBe(DIRECTIVE_NO_FILE);
    expect(values("completion", "bash", "")).toEqual([]);
  });

  it("offers the values of --format given as --format=value, with the flag kept", () => {
    expect(values("--format=")).toEqual(["--format=table", "--format=json", "--format=text"]);
    expect(values("--format=j")).toEqual(["--format=json"]);
    expect(values("get_user", "--format=x")).toEqual([]);
  });

  it("offers an operation's enum values, read from its schema", () => {
    const orders = values("get_history_contents", "id", "--order", "");
    expect(orders).toEqual(expect.arrayContaining(["hid-asc", "name-dsc"]));
    expect(values("get_history_contents", "id", "--order", "name")).toEqual(["name-asc", "name-dsc"]);
    expect(values("get_history_contents", "id", "--order=name-a")).toEqual(["--order=name-asc"]);
  });

  it("offers the shells of `auth env --shell`", () => {
    expect(values("auth", "env", "--shell", "")).toEqual(["sh", "fish", "powershell"]);
  });

  it("offers nothing for a free-text value, and no files", () => {
    expect(values("get_histories", "--name", "")).toEqual([]);
    expect(directive("get_histories", "--name", "")).toBe(DIRECTIVE_NO_FILE);
    expect(values("get_histories", "--name=al")).toEqual([]);
    // A positional that is an id is free text as well.
    expect(directive("get_history_details", "")).toBe(DIRECTIVE_NO_FILE);
  });

  it("takes the word after a flag as its value, even if it looks like a flag", () => {
    // Commander does the same: --name takes the next word whatever it is.
    expect(values("get_histories", "--name", "--quiet", "--q")).toEqual(["--quiet"]);
  });

  it("copes with values that have spaces or quotes in them", () => {
    expect(values("get_histories", "--name", "my history", "--q")).toEqual(["--quiet"]);
    expect(values("get_histories", '--name="my history"', "--q")).toEqual(["--quiet"]);
    expect(values("get_histories", "--name", `it's "x"`, "--q")).toEqual(["--quiet"]);
    // A quote opening the word under the cursor is not something it can match.
    expect(values("get_histories", '"--q')).toEqual([]);
  });
});

describe("completion engine: files", () => {
  it("leaves the file names to the shell for a path positional or flag", () => {
    expect(directive("upload_file", "")).toBe(0);
    expect(values("upload_file", "")).toEqual([]);
    expect(directive("download_dataset", "d1", "--file-path", "")).toBe(0);
    expect(directive("download_dataset", "d1", "--file-path=./o")).toBe(0);
    // the second positional of upload_file is not a path
    expect(directive("upload_file", "p", "")).toBe(DIRECTIVE_NO_FILE);
  });

  it("names a real field for each path it claims", () => {
    for (const name of ["upload_file", "download_dataset"]) {
      const op = allOperations.find((o) => o.name === name);
      expect(op, name).toBeDefined();
      for (const key of pathFields(name)) expect(Object.keys(op!.input), `${name}.${key}`).toContain(key);
    }
  });

  describe("@file for a JSON flag", () => {
    let dir: string;
    beforeAll(() => {
      dir = mkdtempSync(join(process.env.GXY_TEST_ROOT ?? process.env.HOME ?? ".", "gxy-at-"));
      writeFileSync(join(dir, "inputs.json"), "{}");
      writeFileSync(join(dir, "other.txt"), "");
      writeFileSync(join(dir, ".hidden.json"), "{}");
      mkdirSync(join(dir, "sub dir"));
      mkdirSync(join(dir, "inputs-dir"));
      // "junction" is what Windows allows without administrator rights; elsewhere the type is ignored.
      symlinkSync(join(dir, "inputs-dir"), join(dir, "inputs-link"), "junction");
    });
    // The directory is under the run's temp directory, which global-setup removes at the end.

    it("lists files only once the value starts with @", () => {
      expect(values("invoke_workflow", "wf", "--inputs", "")).toEqual([]);
      expect(values("invoke_workflow", "wf", "--inputs", "{}")).toEqual([]);
      expect(values("invoke_workflow", "wf", "--inputs", "@")).not.toEqual([]);
    });

    it("lists a directory's entries, directories with a trailing slash, and not the hidden ones", () => {
      const got = values("invoke_workflow", "wf", "--inputs", `@${dir}/`);
      expect(got).toEqual([
        `@${dir}/inputs-dir/`,
        `@${dir}/inputs-link/`,
        `@${dir}/inputs.json`,
        `@${dir}/other.txt`,
        `@${dir}/sub dir/`,
      ]);
    });

    // The platform is passed in, so these run on any host. A Linux directory can have a backslash in
    // its name, and that is what lets a Windows-style path reach real entries here.
    describe("a backslash as the separator", () => {
      const at = (platform: NodeJS.Platform, partial: string) =>
        complete(buildProgram({ invokedAs: "gxy" }), ["invoke_workflow", "wf", "--inputs", partial], platform).candidates.map(
          (c) => c.value,
        );
      const bs = process.platform === "win32" ? it.skip : it;
      const stem = () => `@${dir}/win\\data\\`;
      beforeAll(() => {
        if (process.platform === "win32") return;
        mkdirSync(join(dir, "win\\data\\"));
        writeFileSync(join(dir, "win\\data\\", "inputs.json"), "{}");
        mkdirSync(join(dir, "win\\data\\", "inputs-dir"));
      });

      bs("completes after a backslash on win32 and keeps it", () => {
        expect(at("win32", `${stem()}inp`)).toEqual([`${stem()}inputs-dir\\`, `${stem()}inputs.json`]);
      });

      bs("keeps a slash when that is what was typed, on win32 too", () => {
        expect(at("win32", `@${dir}/in`).every((v) => !v.includes("\\"))).toBe(true);
        expect(at("win32", `@${dir}/inputs-d`)).toEqual([`@${dir}/inputs-dir/`]);
      });

      bs("uses the last separator when both are mixed", () => {
        expect(at("win32", `@${dir}/win\\data\\inputs.`)).toEqual([`${stem()}inputs.json`]);
      });

      bs("does not read a backslash as a separator elsewhere", () => {
        expect(at("linux", `${stem()}inp`)).toEqual([]);
        expect(at("darwin", `${stem()}inp`)).toEqual([]);
      });

      bs("takes a backslash after the flag's equals sign and counts it as a directory end", () => {
        const got = complete(
          buildProgram({ invokedAs: "gxy" }),
          ["invoke_workflow", "wf", `--inputs=${stem()}inputs-d`],
          "win32",
        );
        expect(got.candidates.map((c) => c.value)).toEqual([`--inputs=${stem()}inputs-dir\\`]);
        expect(got.directive).toBe(DIRECTIVE_NO_FILE | DIRECTIVE_NO_SPACE);
      });
    });

    it("narrows by the part of the name typed, and shows hidden files for a leading dot", () => {
      expect(values("invoke_workflow", "wf", "--inputs", `@${dir}/in`)).toHaveLength(3);
      expect(values("invoke_workflow", "wf", "--inputs", `@${dir}/inputs.`)).toEqual([`@${dir}/inputs.json`]);
      expect(values("invoke_workflow", "wf", "--inputs", `@${dir}/.h`)).toEqual([`@${dir}/.hidden.json`]);
    });

    it("works for --flag=@path too, keeping the flag in the candidate", () => {
      expect(values("invoke_workflow", "wf", `--inputs=@${dir}/inputs.`)).toEqual([`--inputs=@${dir}/inputs.json`]);
    });

    it("asks for no space after the candidate and no other files", () => {
      expect(directive("invoke_workflow", "wf", "--inputs", `@${dir}/`)).toBe(DIRECTIVE_NO_FILE | DIRECTIVE_NO_SPACE);
    });

    it("allows a space after a single file, but not after a directory or several candidates", () => {
      expect(directive("invoke_workflow", "wf", "--inputs", `@${dir}/inputs.`)).toBe(DIRECTIVE_NO_FILE);
      expect(directive("invoke_workflow", "wf", `--inputs=@${dir}/inputs.`)).toBe(DIRECTIVE_NO_FILE);
      expect(directive("invoke_workflow", "wf", "--inputs", `@${dir}/inputs-d`)).toBe(
        DIRECTIVE_NO_FILE | DIRECTIVE_NO_SPACE,
      );
      expect(directive("invoke_workflow", "wf", "--inputs", `@${dir}/in`)).toBe(DIRECTIVE_NO_FILE | DIRECTIVE_NO_SPACE);
    });

    it("offers nothing for a directory that does not exist", () => {
      expect(values("invoke_workflow", "wf", "--inputs", `@${dir}/nope/x`)).toEqual([]);
    });
  });
});

describe("completion engine: after `--` and for unknown commands", () => {
  it("offers nothing after --", () => {
    expect(values("get_user", "--", "")).toEqual([]);
    expect(values("get_user", "--", "--")).toEqual([]);
    expect(values("--", "")).toEqual([]);
    expect(values("get_user", "--", "a", "--for")).toEqual([]);
    expect(directive("get_user", "--", "")).toBe(DIRECTIVE_NO_FILE);
  });

  it("offers nothing for an unknown command, or after one", () => {
    expect(values("bogus", "")).toEqual([]);
    expect(values("bogus", "--")).toEqual([]);
    expect(values("auth", "bogus", "")).toEqual([]);
    expect(values("auth", "bogus", "--")).toEqual([]);
    expect(directive("bogus", "")).toBe(DIRECTIVE_NO_FILE);
  });

  it("offers nothing once an operation has all its positionals", () => {
    expect(values("get_history_details", "id", "")).toEqual([]);
  });
});

describe("the __complete command", () => {
  it("prints one candidate per line, a tab before its description, and the directive last", async () => {
    const r = await run(["__complete", "--", "auth", "lo"]);
    expect(r.stdout.split("\n")).toEqual(["login\tLog in with the device flow, or store an API key from stdin", "logout\tRevoke the token where possible and delete the stored login", ":4"]);
    expect(r.exitCode).toBe(0);
    expect(r.stderr).toBe("");
  });

  it("formats a result with no description as the bare value", () => {
    expect(format({ candidates: [{ value: "a" }, { value: "b", description: "x\ty\nz" }], directive: 6 })).toBe("a\nb\tx y z\n:6");
  });

  it("is hidden from --help", async () => {
    const text = buildProgram({ invokedAs: "gxy" }).helpInformation();
    expect(text).toContain("auth");
    expect(text).not.toContain("__complete");
  });

  it("passes words that look like its own or the program's flags through untouched", async () => {
    const r = await run(["__complete", "--", "get_history_contents", "id", "--order", "name"]);
    expect(r.stdout).toBe("name-asc\nname-dsc\n:4");
    const h = await run(["__complete", "--", "--help"]);
    expect(h.stdout).toBe("--help\tdisplay help for command\n:4");
    expect(h.exitCode).toBe(0);
  });

  it("exits 0 with only the directive for an unknown command, and says nothing on stderr", async () => {
    for (const words of [["bogus", ""], ["auth", "bogus", "--"], ["--", ""], []]) {
      const r = await run(["__complete", "--", ...words]);
      expect(r.stdout).toBe(":4");
      expect(r.stderr).toBe("");
      expect(r.exitCode).toBe(0);
    }
  });

  it("works under the other name", async () => {
    const r = await run(["__complete", "--", "au"], "galaxy-cli");
    expect(r.stdout.split("\n")[0]).toMatch(/^auth\t/);
  });
});

describe("completion never reaches the network, the keyring or the config", () => {
  const trap = {
    makeAuthDeps: () => {
      throw new Error("auth deps were built: the keyring or the network could be reached");
    },
    makeContext: () => {
      throw new Error("a Galaxy context was built: the network could be reached");
    },
  };

  it("does not build auth deps or a Galaxy context, call fetch, or print anything but the answer", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("network"));
    const lines = [
      ["__complete", "--", ""],
      ["__complete", "--", "auth", ""],
      ["__complete", "--", "auth", "login", "--"],
      ["__complete", "--", "get_history_contents", "id", "--order", ""],
      ["__complete", "--", "invoke_workflow", "wf", "--inputs", "@"],
      // These would print the deprecation warning and run an operation if they ran.
      ["__complete", "--", "--api-key", "k", "get_user", "--"],
      ["__complete", "--", "get_user", "--api-key=k", "--q"],
      ["completion", "bash"],
      ["completion", "zsh"],
      ["completion", "fish"],
      ["completion", "powershell"],
    ];
    for (const argv of lines) {
      const r = await run(argv, "gxy", trap);
      expect(r.stderr, argv.join(" ")).toBe("");
      expect(r.exitCode, argv.join(" ")).toBe(0);
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("does not run an operation's action", async () => {
    const makeContext = vi.fn();
    const r = await run(["__complete", "--", "get_user", ""], "gxy", { makeContext });
    expect(makeContext).not.toHaveBeenCalled();
    expect(r.stdout).toBe(":4");
  });
});

describe("gxy completion <shell>", () => {
  for (const shell of SHELLS) {
    it(`prints the ${shell} script on stdout and exits 0`, async () => {
      const r = await run(["completion", shell]);
      expect(r.exitCode).toBe(0);
      expect(r.stderr).toBe("");
      expect(r.stdout).toBe(completionScript(shell, "gxy").trimEnd());
    });
  }

  it("calls __complete with the program's own name, for each shell", () => {
    const bash = completionScript("bash", "gxy");
    expect(bash).toContain('"${words[0]}" __complete -- "${words[@]:1}"');
    expect(bash).toContain("complete -o default -F _gxy_complete gxy");

    const zsh = completionScript("zsh", "gxy");
    expect(zsh.split("\n")[0]).toBe("#compdef gxy");
    expect(zsh).toContain('__complete -- "${(@)words[2,CURRENT-1]}" "$PREFIX"');
    expect(zsh).toContain("compdef _gxy_complete gxy");

    const fish = completionScript("fish", "gxy");
    expect(fish).toContain('($tokens[1] __complete -- $tokens[2..-1] "$cur" 2>/dev/null)');
    expect(fish).toContain("complete -c gxy -n '_gxy_complete_prepare' -f -a '$_gxy_complete_results'");

    const ps = completionScript("powershell", "gxy");
    expect(ps).toContain("Register-ArgumentCompleter -Native -CommandName 'gxy'");
    // The `--` is quoted: bare, a .ps1 shim never receives it.
    expect(ps).toContain("& $words[0] __complete '--' @rest");
    expect(ps).not.toMatch(/__complete -- /);
  });

  it("is written for the bin it was run as: galaxy-cli completes galaxy-cli", async () => {
    for (const shell of SHELLS) {
      const r = await run(["completion", shell], "galaxy-cli");
      expect(r.stdout, shell).toContain("galaxy-cli");
      expect(r.stdout, shell).not.toMatch(/\bgxy\b/);
    }
    const bash = (await run(["completion", "bash"], "galaxy-cli")).stdout;
    expect(bash).toContain("complete -o default -F _galaxy_cli_complete galaxy-cli");
    expect((await run(["completion", "fish"], "galaxy-cli")).stdout).toContain("complete -c galaxy-cli ");
    expect((await run(["completion", "powershell"], "galaxy-cli")).stdout).toContain("-CommandName 'galaxy-cli'");
    expect((await run(["completion", "zsh"], "galaxy-cli")).stdout.split("\n")[0]).toBe("#compdef galaxy-cli");
  });

  it("refuses a name that could not be a bin, rather than writing it into shell code", () => {
    for (const bad of ["", "a b", "x;rm", "$(x)", "x'y", "-x"]) {
      expect(() => completionScript("bash", bad), bad).toThrow();
    }
  });

  it.each([
    ["no shell", ["completion"], "Missing the shell"],
    ["an unknown shell", ["completion", "tcsh"], 'Unknown shell "tcsh"'],
    ["a shell in the wrong case", ["completion", "Bash"], 'Unknown shell "Bash"'],
    ["an extra argument", ["completion", "bash", "zsh"], "Too many arguments"],
  ])("is a usage error (64) that lists the valid shells for %s", async (_label, argv, message) => {
    const r = await run(argv);
    expect(r.exitCode).toBe(EX_USAGE);
    expect(r.exitCode).toBe(64);
    expect(r.stdout).toBe("");
    expect(r.stderr).toContain(message);
    for (const shell of SHELLS) expect(r.stderr).toContain(shell);
    expect(r.stderr).toContain("Usage: gxy completion <bash|zsh|fish|powershell>");
  });

  describe("--help", () => {
    function help(invokedAs: string): string {
      let text = "";
      const completion = buildProgram({ invokedAs }).commands.find((c) => c.name() === "completion")!;
      completion.configureOutput({ writeOut: (s) => (text += s), writeErr: (s) => (text += s) });
      completion.outputHelp();
      return text;
    }

    it("shows the PowerShell forms in which an @file value completes", () => {
      const text = help("gxy");
      expect(text).toContain("--inputs '@in<TAB>");
      expect(text).toContain("--inputs=@in<TAB>");
      expect(text).toContain("--inputs @data/in<TAB>");
      expect(text).toContain("not for @./x, @../x, @~/x or @/x");
    });

    it("shows how to install the script for each shell", () => {
      const text = help("gxy");
      expect(text).toContain("source <(gxy completion bash)");
      expect(text).toContain("~/.local/share/bash-completion/completions/gxy");
      expect(text).toContain("autoload -U compinit; compinit");
      expect(text).toContain('gxy completion zsh > "${fpath[1]}/_gxy"');
      expect(text).toContain("gxy completion fish > ~/.config/fish/completions/gxy.fish");
      expect(text).toContain("gxy completion powershell | Out-String | Invoke-Expression");
      expect(text).toContain("$PROFILE");
      expect(text).toContain("one of: bash, zsh, fish, powershell");
    });

    it("names the bin it was run as", () => {
      const text = help("galaxy-cli");
      expect(text).toContain("source <(galaxy-cli completion bash)");
      expect(text).not.toMatch(/\bgxy\b/);
    });

    it("lists the command in the program's help", async () => {
      expect(buildProgram({ invokedAs: "gxy" }).helpInformation()).toMatch(/completion \[shell\]/);
    });
  });
});

describe("how the operations' inputs are tagged for completion", () => {
  it("reads enum values from a zod enum, through optional and default wrappers", () => {
    expect(enumValues(z.enum(["a", "b"]))).toEqual(["a", "b"]);
    expect(enumValues(z.enum(["a", "b"]).default("a"))).toEqual(["a", "b"]);
    expect(enumValues(z.enum(["a", "b"]).optional().nullable())).toEqual(["a", "b"]);
    expect(enumValues(z.string())).toBeUndefined();
    expect(enumValues(z.number().optional())).toBeUndefined();
  });

  it("does not change what the flag accepts: an unlisted value still reaches the schema", async () => {
    // Completion's hints are advisory. A value outside the set is the schema's to refuse, with
    // its own message and exit code, not commander's.
    const r = await run(["get_history_contents", "id", "--order", "sideways"], "gxy", {
      makeContext: () => {
        throw new Error("not reached: the input is refused first");
      },
    });
    expect(r.exitCode).toBe(EX_USAGE);
    expect(r.stderr).toContain("order");
  });
});
