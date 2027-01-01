import { Command } from "commander";
import {
  allOperations,
  describeOperation,
  runWithEnvelope,
  createGalaxyContext,
  type GalaxyContext,
} from "@galaxyproject/galaxy-ops";
import type { Connection } from "./config";
import { connectForRun, warnApiKeyFlag } from "./connect";
import { applyInputs } from "./flags-apply";
import { buildInput, inCliNames, keptPositionals } from "./flags";
import { render, type Format } from "./render";
import { exitCodeFor, EX_INTERRUPTED, EX_USAGE, EX_SOFTWARE } from "./exit";
import { registerSkill } from "./skill";
import { registerAuth } from "./auth/register";
import { registerCompletion } from "./completion/register";
import { createAuthDeps } from "./auth/deps";
import { registerDoctor } from "./doctor/register";
import { registerApi } from "./api/register";
import type { AuthDeps } from "./auth/types";

export interface CliDeps {
  makeContext?: (conn: Connection) => GalaxyContext;
  /** Tests inject fakes here; by default the real wiring in `auth/deps.ts`. */
  makeAuthDeps?: (commandName: string) => AuthDeps;
  /**
   * The name the program prints in usage and hints: `gxy` or `galaxy-cli`. Each name has its own
   * entry file (`gxy.ts`, `index.ts`) that passes it, because the name a person typed is not
   * available at run time: pnpm and Windows shims run `node dist/<file>.js`, so `process.argv[1]`
   * is the file and never the command.
   */
  invokedAs?: string;
}

export function buildProgram(deps: CliDeps = {}): Command {
  const program = new Command();
  program
    .name(deps.invokedAs ?? "galaxy-cli")
    .description("Galaxy agent operations on the command line")
    .option("--url <url>", "Galaxy base URL")
    .option("--api-key <key>", "Galaxy API key (deprecated: use `auth login` or GALAXY_API_KEY)")
    .option("--profile <name>", "planemo profile name")
    .option("--format <fmt>", "output format: table|json|text", "table")
    .option("--quiet", "suppress status messages", false)
    .option("--timeout <ms>", "poll timeout for blocking ops");

  // `auth` shares the operations' host rule, so it needs the global --url and --profile, and
  // --api-key for the key `status` reports (all read at run time).
  registerAuth(
    program,
    deps.makeAuthDeps ??
      ((name) =>
        createAuthDeps(name, () =>
          program.opts<{ url?: string; apiKey?: string; profile?: string; format?: string }>(),
        )),
  );

  registerSkill(program);
  registerDoctor(program);
  registerApi(program);

  for (const op of allOperations) {
    const cmd = program.command(op.name).description(inCliNames(describeOperation(op), op.input));
    applyInputs(cmd, op);
    cmd.action(async (...args: unknown[]) => {
      // commander passes positionals..., the command's own options, then the Command.
      const command = args[args.length - 1] as Command;
      const localOpts = args[args.length - 2] as Record<string, unknown>;
      const positionals = args.slice(0, -2) as (string | undefined)[];
      const globals = command.optsWithGlobals<{ url?: string; apiKey?: string; profile?: string; format: Format; quiet: boolean; timeout?: string }>();

      warnApiKeyFlag(globals, program.name(), (line) => console.error(line));

      const parsed = buildInput(op.input, positionals, localOpts, keptPositionals(op.name));
      if (!parsed.success) {
        console.error(parsed.error.message);
        process.exitCode = EX_USAGE;
        return;
      }
      // When a context factory is injected (tests), skip credential resolution entirely.
      let conn: Connection = { baseUrl: "", apiKey: "", keySource: "flag" };
      if (!deps.makeContext) {
        const connected = await connectForRun(globals, program.name(), (line) => console.error(line));
        if (typeof connected === "number") {
          process.exitCode = connected;
          return;
        }
        conn = connected;
      }

      // Ends the process here, rather than asking the operation to stop: it has nothing to tidy up,
      // and a request to a Galaxy (or quay.io) that has stopped answering would hold it for minutes.
      // Nothing is half printed: the result goes out in one go, after which this is removed.
      const onSig = () => {
        const line =
          op.readOnly === false
            ? "Cancelled. Galaxy still acts on any request it already has, so check what changed before you run this again."
            : "Cancelled.";
        // Once written: on Windows a write can still be pending when the call returns.
        process.stderr.write(`${line}\n`, () => process.exit(EX_INTERRUPTED));
      };
      process.once("SIGINT", onSig);
      const ctx = (deps.makeContext ?? ((c) => createGalaxyContext({ ...c, poll: globals.timeout ? { timeoutMs: Number(globals.timeout) } : undefined })))(conn);
      try {
        // No serializer of its own: the budget is measured on the compact line,
        // as it is on the MCP surface and on the Python server, and the indented
        // printing happens afterwards. A page is the same page whoever reads it.
        const result = await runWithEnvelope(op as never, parsed.data as never, ctx);
        render(result, { format: globals.format, quiet: globals.quiet });
        process.exitCode = exitCodeFor(result.errorKind);
      } catch (e) {
        console.error((e as Error).stack ?? String(e)); // non-Galaxy error = a bug
        process.exitCode = EX_SOFTWARE;
      } finally {
        process.removeListener("SIGINT", onSig);
      }
    });
  }
  registerCompletion(program);
  return program;
}
