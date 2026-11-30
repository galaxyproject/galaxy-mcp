import type { Command } from "commander";
import { complete, format as formatCompletion } from "./complete";
import { setHint } from "./hints";
import { FORMATS } from "../render";
import { SHELLS } from "../auth/commands/env";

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
  if (shell) setHint(shell, { kind: "values", values: SHELLS });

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
