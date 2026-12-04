import type { Command } from "commander";
import type { AnyOperation } from "@galaxyproject/galaxy-ops";
import { type ZodTypeAny } from "zod";
import { classifyField, enumValues, flagName, inCliNames, keptPositionals, pathFields } from "./flags";
import { setHint, type ValueHint } from "./completion/hints";

export function applyInputs(cmd: Command, op: AnyOperation): void {
  const kept = keptPositionals(op.name);
  for (const [key, schema] of Object.entries(op.input) as [string, ZodTypeAny][]) {
    const kind = classifyField(schema);
    const flag = flagName(key);
    const help = describe(schema, op) ?? key;
    const before = { args: cmd.registeredArguments.length, opts: cmd.options.length };
    if (kind === "positional") cmd.argument(`<${key}>`, help);
    // A field kept as a positional is also the flag it would be anyway; see keptPositionals.
    else if (kept.includes(key)) {
      cmd.argument(`[${key}]`, `${help} (also --${flag})`);
      cmd.option(`--${flag} <value>`, help);
    }
    else if (kind === "boolean") {
      cmd.option(`--${flag}`, help);
      cmd.option(`--no-${flag}`, `Set ${flag} to false.`);
    }
    else if (kind === "json") cmd.option(`--${flag} <json>`, `${help} (JSON or @file.json)`);
    // Variadic: `--packages a b` and `--packages a --packages b` both build the same list.
    else if (kind === "array") cmd.option(`--${flag} <value...>`, help);
    else cmd.option(`--${flag} <value>`, help);
    // Tell completion what the arguments and flags just added take. Parsing is not affected.
    const hint = hintFor(op.name, key, schema, kind);
    if (hint) {
      for (const a of cmd.registeredArguments.slice(before.args)) setHint(a, hint);
      for (const o of cmd.options.slice(before.opts)) if (!o.negate) setHint(o, hint);
    }
  }
}

function hintFor(opName: string, key: string, schema: ZodTypeAny, kind: ReturnType<typeof classifyField>): ValueHint | undefined {
  const values = enumValues(schema);
  if (values) return { kind: "values", values };
  if (kind === "json") return { kind: "at-file" };
  if (pathFields(opName).includes(key)) return { kind: "file" };
  return undefined;
}

/** A field's help, with any parameter it names spelled the way this CLI takes it. */
function describe(schema: ZodTypeAny, op: AnyOperation): string | undefined {
  const text = (schema as unknown as { description?: string }).description;
  return text === undefined ? undefined : inCliNames(text, op.input);
}
