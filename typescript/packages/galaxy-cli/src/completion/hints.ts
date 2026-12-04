import type { Argument, Option } from "commander";

/**
 * What a flag or positional takes, for completion. Commander knows a value is expected but not
 * what kind, so the places that declare an option say so here, and `complete.ts` reads it. Nothing
 * about parsing changes: an option with a hint is parsed exactly as it was without one.
 *
 * - `values`: one of a fixed set (`--format table|json|text`).
 * - `file`: a path, so the shell's own file completion is the answer.
 * - `at-file`: JSON text, or `@path` to read it from a file. The shell can't complete after the
 *   `@`, so `complete.ts` lists the files itself, and only once the value starts with `@`.
 *
 * A flag with no hint takes free text, and nothing is offered for it.
 */
export type ValueHint =
  | { readonly kind: "values"; readonly values: readonly string[] }
  | { readonly kind: "file" }
  | { readonly kind: "at-file" };

const hints = new WeakMap<Option | Argument, ValueHint>();

export function setHint(target: Option | Argument, hint: ValueHint): void {
  hints.set(target, hint);
}

export function hintFor(target: Option | Argument): ValueHint | undefined {
  return hints.get(target);
}
