import { readdirSync, statSync } from "node:fs";
import { homedir } from "node:os";
import type { Command, Option } from "commander";
import { hintFor, type ValueHint } from "./hints";

/**
 * Bits of the directive that goes back to the shell with the candidates (the same ones cobra uses,
 * so anyone who has read a cobra completion script can read these). No bits set means "nothing
 * here, let the shell complete file names", which only ever goes with no candidates.
 */
export const DIRECTIVE_NO_SPACE = 2;
export const DIRECTIVE_NO_FILE = 4;

export interface Candidate {
  value: string;
  description?: string;
}

export interface Completion {
  candidates: Candidate[];
  directive: number;
}

const NOTHING: Completion = { candidates: [], directive: DIRECTIVE_NO_FILE };
const FILES: Completion = { candidates: [], directive: 0 };

/** A description for a menu is the first sentence, cut short. */
function brief(text: string): string | undefined {
  const flat = text.replace(/\s+/g, " ").trim();
  const stop = flat.search(/\. /);
  const line = stop >= 0 ? flat.slice(0, stop) : flat.replace(/\.$/, "");
  if (!line) return undefined;
  return line.length > 80 ? `${line.slice(0, 77)}...` : line;
}

function startsWith(prefix: string) {
  return (c: Candidate) => c.value.startsWith(prefix);
}

/** Every option a command accepts after its name: its own, then each ancestor's, none hidden. */
function acceptedOptions(cmd: Command): Option[] {
  const out: Option[] = [];
  for (let c: Command | null = cmd; c; c = c.parent) {
    // `visibleOptions` is the options a person sees in --help: no hidden ones, and `--help` itself.
    out.push(...c.createHelp().visibleOptions(c).filter((o) => o.long));
  }
  return out;
}

function findOption(cmd: Command, flag: string): Option | undefined {
  return acceptedOptions(cmd).find((o) => o.long === flag || o.short === flag);
}

function takesValue(o: Option): boolean {
  return Boolean(o.required || o.optional);
}

/**
 * Entries of a directory for `@path` completion, or none if it can't be listed. On Windows a
 * backslash separates directories as well as a slash, and what is offered keeps the one the
 * person typed (a slash when they typed neither).
 */
function listPaths(partial: string, platform: NodeJS.Platform): string[] {
  const windows = platform === "win32";
  const isSep = (c: string | undefined) => c === "/" || (windows && c === "\\");
  let cut = -1;
  for (let i = partial.length - 1; i >= 0 && cut < 0; i--) if (isSep(partial[i])) cut = i;
  const dir = cut >= 0 ? partial.slice(0, cut + 1) : "";
  const base = partial.slice(cut + 1);
  const sep = cut >= 0 ? partial[cut]! : "/";
  const real = dir.replace(windows ? /^~(?=[\\/]|$)/ : /^~(?=\/|$)/, homedir()) || ".";
  let entries;
  try {
    entries = readdirSync(real, { withFileTypes: true });
  } catch {
    return [];
  }
  const out: string[] = [];
  for (const e of entries) {
    if (!e.name.startsWith(base)) continue;
    if (e.name.startsWith(".") && !base.startsWith(".")) continue;
    let isDir = e.isDirectory();
    if (!isDir && e.isSymbolicLink()) {
      try {
        isDir = statSync(`${real}${isSep(real.slice(-1)) ? "" : "/"}${e.name}`).isDirectory();
      } catch {
        // a dangling link is a file as far as completion goes
      }
    }
    out.push(`${dir}${e.name}${isDir ? sep : ""}`);
  }
  return out.sort();
}

/** What a value of this kind can be, for a word the person has typed `typed` of. */
function valueCompletion(hint: ValueHint | undefined, typed: string, lead: string, platform: NodeJS.Platform): Completion {
  if (!hint) return NOTHING;
  if (hint.kind === "file") return FILES;
  if (hint.kind === "values") {
    const candidates = hint.values.filter((v) => v.startsWith(typed)).map((v) => ({ value: lead + v }));
    return { candidates, directive: DIRECTIVE_NO_FILE };
  }
  // at-file: only an `@` says it is a path, and what follows is the path to complete.
  if (!typed.startsWith("@")) return NOTHING;
  const candidates = listPaths(typed.slice(1), platform).map((p) => ({ value: `${lead}@${p}` }));
  // A directory is not the end of the word, so no space after it, nor after several candidates
  // (the shell inserts what they share). One file is the end of the word, so the shell may add one.
  const [only] = candidates;
  const done = candidates.length === 1 && only !== undefined && !/[\\/]$/.test(only.value);
  return { candidates, directive: done ? DIRECTIVE_NO_FILE : DIRECTIVE_NO_FILE | DIRECTIVE_NO_SPACE };
}

/**
 * Work out what the shell should offer. `words` is what is on the command line after the program
 * name, up to the cursor; the last one is the word being completed and is empty when the cursor is
 * after a space. It is a walk over the commander tree and nothing else: no action runs, and nothing
 * reads the config, the keyring or the network.
 */
export function complete(program: Command, words: readonly string[], platform: NodeJS.Platform = process.platform): Completion {
  if (words.length === 0) return NOTHING;
  const typed = words[words.length - 1] ?? "";
  const before = words.slice(0, -1);

  let cmd = program;
  // Set once a bare word is not a subcommand of a command that has some: the run is a usage error,
  // so nothing after it is worth completing.
  let lost = false;
  let afterDashes = false;
  let positionals = 0;
  // The flag that is waiting for its value, and whether it can take more than one.
  let pending: Option | undefined;
  let repeating: Option | undefined;
  const used = new Set<string>();
  // After `help`, the next words name a command to show help for.
  let helping = false;

  for (const w of before) {
    if (afterDashes) {
      positionals++;
      continue;
    }
    if (pending) {
      pending = undefined;
      continue;
    }
    if (w === "--") {
      afterDashes = true;
      repeating = undefined;
      continue;
    }
    if (w.startsWith("-") && w.length > 1 && !helping) {
      repeating = undefined;
      const eq = w.indexOf("=");
      const flag = w.startsWith("--") && eq >= 0 ? w.slice(0, eq) : w;
      const opt = findOption(cmd, flag);
      if (!opt) continue;
      used.add(opt.attributeName());
      if (takesValue(opt) && eq < 0 && !opt.optional) {
        if (opt.variadic) repeating = opt;
        else pending = opt;
      }
      continue;
    }
    // A bare word.
    if (helping) {
      const sub = cmd.commands.find((c) => c.name() === w || c.aliases().includes(w));
      if (sub) cmd = sub;
      else lost = true;
      continue;
    }
    if (positionals === 0 && !repeating) {
      const sub = cmd.commands.find((c) => c.name() === w || c.aliases().includes(w));
      if (sub) {
        cmd = sub;
        continue;
      }
      if (w === "help" && cmd.commands.length > 0) {
        helping = true;
        continue;
      }
      if (cmd.commands.length > 0) {
        lost = true;
        continue;
      }
    }
    // A value of the variadic flag before it, or a positional argument.
    if (!repeating) positionals++;
  }
  if (lost) return NOTHING;
  if (afterDashes) return NOTHING;

  // The value of a flag given as `--flag=value`.
  if (typed.startsWith("--") && typed.includes("=")) {
    const eq = typed.indexOf("=");
    const opt = findOption(cmd, typed.slice(0, eq));
    if (!opt || !takesValue(opt)) return NOTHING;
    return valueCompletion(hintFor(opt), typed.slice(eq + 1), typed.slice(0, eq + 1), platform);
  }
  // The value of the flag before this word.
  if (pending) return valueCompletion(hintFor(pending), typed, "", platform);

  if (typed.startsWith("-")) {
    const candidates: Candidate[] = [];
    const seen = new Set<string>();
    for (const o of acceptedOptions(cmd)) {
      const long = o.long as string;
      if (seen.has(long)) continue;
      seen.add(long);
      if (used.has(o.attributeName()) && !o.variadic) continue;
      candidates.push({ value: long, description: brief(o.description) });
    }
    // `-` alone offers the long flags too; there are no short ones to show but `-h`.
    return { candidates: candidates.filter(startsWith(typed)).sort(byValue), directive: DIRECTIVE_NO_FILE };
  }

  if (repeating) return valueCompletion(hintFor(repeating), typed, "", platform);

  if (helping) return subcommands(cmd, typed, false);
  if (positionals === 0 && cmd.commands.length > 0) return subcommands(cmd, typed, true);

  // A positional argument: the one at this position, or the variadic one at the end.
  const args = cmd.registeredArguments;
  const last = args[args.length - 1];
  const target = args[positionals] ?? (last?.variadic ? last : undefined);
  return target ? valueCompletion(hintFor(target), typed, "", platform) : NOTHING;
}

function byValue(a: Candidate, b: Candidate): number {
  return a.value < b.value ? -1 : a.value > b.value ? 1 : 0;
}

function subcommands(cmd: Command, typed: string, withHelp: boolean): Completion {
  const candidates: Candidate[] = [];
  for (const c of cmd.createHelp().visibleCommands(cmd)) {
    if (c.name() === "help" && !withHelp) continue;
    candidates.push({ value: c.name(), description: brief(c.description()) });
  }
  return { candidates: candidates.filter(startsWith(typed)), directive: DIRECTIVE_NO_FILE };
}

/** The text a shell script reads: one candidate per line, `value<TAB>description`, then `:directive`. */
export function format(result: Completion): string {
  const lines = result.candidates.map((c) =>
    c.description ? `${c.value}\t${c.description.replace(/[\t\r\n]+/g, " ")}` : c.value,
  );
  lines.push(`:${result.directive}`);
  return lines.join("\n");
}
