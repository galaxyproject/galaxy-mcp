import type { Command } from "commander";
import { complete, format as formatCompletion } from "./complete";
import { setHint } from "./hints";
import { SHELLS, completionScript, isShell } from "./scripts";
import { EX_USAGE } from "../exit";
import { exitQuietlyOnEpipe } from "../auth/epipe";
import { FORMATS } from "../render";
import { SHELLS as ENV_SHELLS } from "../auth/commands/env";

/**
 * Add what shell completion needs to the program. Call it last, once every command is registered:
 * `__complete` walks the tree as it stands then.
 */
export function registerCompletion(program: Command): void {
  // The two flags that are declared as free text but take a fixed set; the others with one are
  // the operations' enums, which `applyInputs` tags as it adds them.
  const formatFlag = program.options.find((o) => o.long === "--format");
  if (formatFlag) setHint(formatFlag, { kind: "values", values: FORMATS });
  const shell = program.commands
    .find((c) => c.name() === "auth")
    ?.commands.find((c) => c.name() === "env")
    ?.options.find((o) => o.long === "--shell");
  if (shell) setHint(shell, { kind: "values", values: ENV_SHELLS });

  const name = program.name();
  const completion = program
    .command("completion")
    .description(`Print a script that adds TAB completion of ${name} to a shell`)
    .argument("[shell]", `one of: ${SHELLS.join(", ")}`)
    // Checked below, so that a missing, unknown or extra argument is a usage error (64) here as
    // elsewhere, not commander's own exit code.
    .allowExcessArguments()
    .addHelpText("after", installHelp(name))
    .action((shell: string | undefined, _opts: unknown, cmd: Command) => {
      if (shell === undefined || cmd.args.length > 1 || !isShell(shell)) {
        const problem =
          shell === undefined ? "Missing the shell"
          : cmd.args.length > 1 ? "Too many arguments"
          : `Unknown shell "${shell}"`;
        console.error(
          `${problem}. Use one of: ${SHELLS.join(", ")}.\n` +
            `Usage: ${name} completion <${SHELLS.join("|")}>`,
        );
        process.exitCode = EX_USAGE;
        return;
      }
      exitQuietlyOnEpipe();
      console.log(completionScript(shell, name).trimEnd());
    });
  const shellArg = completion.registeredArguments[0];
  if (shellArg) setHint(shellArg, { kind: "values", values: SHELLS });

  // Hidden: the shell scripts call it on every TAB; people never type it. It takes the words after
  // the program name, after a `--` that keeps commander from reading them as its own flags, with
  // the word being completed last. It has to print the answer and nothing else, whatever goes
  // wrong, and it exits 0: a completion that fails is an empty menu, not an error on the prompt.
  program
    .command("__complete", { hidden: true })
    .description("Print completion candidates for the shell scripts")
    .helpOption(false)
    .allowUnknownOption()
    .allowExcessArguments()
    .argument("[words...]")
    .action((words: string[]) => {
      let text: string;
      try {
        text = formatCompletion(complete(program, words));
      } catch {
        text = ":4";
      }
      console.log(text);
    });
}

function installHelp(name: string): string {
  return `
The script is not a list of commands: each TAB asks \`${name}\` for matches, so it stays right
after an upgrade and does not need to be generated again.

Install it once:

  bash   Needs bash 4 or later. For this session:
           source <(${name} completion bash)
         For every session, with the bash-completion package installed:
           ${name} completion bash > ~/.local/share/bash-completion/completions/${name}

  zsh    Completion must be on (add \`autoload -U compinit; compinit\` to ~/.zshrc if it is not).
           ${name} completion zsh > "\${fpath[1]}/_${name}"
         then start a new shell. Or, without a file, put this in ~/.zshrc after compinit:
           source <(${name} completion zsh)

  fish   ${name} completion fish > ~/.config/fish/completions/${name}.fish

  powershell
         For this session:
           ${name} completion powershell | Out-String | Invoke-Expression
         For every session, add that line to your profile (\`echo $PROFILE\` shows where it is).

\`@file\` values (\`--inputs @inputs.json\`) complete in every shell, but PowerShell reads a bare
\`@name\` as a splat and completes variable names instead. There, write it in one of these forms:
  --inputs '@in<TAB>         in quotes: this works for every path
  --inputs=@in<TAB>          with an equals sign: this works for every path
  --inputs @data/in<TAB>     a directory first: works, but not for @./x, @../x, @~/x or @/x`;
}
