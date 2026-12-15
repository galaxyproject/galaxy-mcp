import type { Command } from "commander";
import { Option } from "commander";
import { setHint } from "../completion/hints";
import { exitQuietlyOnEpipe } from "../auth/epipe";
import { EX_SOFTWARE, EX_USAGE } from "../exit";
import type { RunGlobals } from "../connect";
import { createApiDeps } from "./deps";
import { collectField, METHODS } from "./request";
import { apiCommand, type ApiDeps, type ApiOptions } from "./run";

/**
 * Add `api`. `makeDeps` is called per run, so `--help` and the other commands never touch the
 * store or the network. Tests pass fakes; the default is the real wiring.
 */
export function registerApi(
  program: Command,
  makeDeps: (commandName: string) => ApiDeps = (name) =>
    createApiDeps(name, () => program.opts<RunGlobals>()),
): void {
  const bin = program.name();
  const method = new Option(
    "-X, --method <method>",
    `HTTP method: ${METHODS.join(", ")} (default: GET)`,
  );
  setHint(method, { kind: "values", values: METHODS });
  const input = new Option("--input <file>", "send this file as the request body (- for stdin)");
  setHint(input, { kind: "file" });

  program
    .command("api")
    .description("Call the Galaxy API with your login and print the answer")
    .argument("<path>", "API path, such as /api/histories (the /api/ may be left off)")
    .addOption(method)
    .option(
      "-f, --raw-field <key=value>",
      "a parameter whose value is sent as text (repeatable)",
      collectField(false),
    )
    .option(
      "-F, --field <key=value>",
      "a parameter whose value is JSON (5, true, null, [...], {...}), or @file to read it (repeatable)",
      collectField(true),
    )
    .addOption(input)
    .addHelpText(
      "after",
      `
For an endpoint no operation covers. The Galaxy and the key are the ones an operation would use
(\`${bin} auth login\`, --url, GALAXY_URL and the rest), and the key goes only to that Galaxy's
/api/: a URL elsewhere is refused before anything is sent, and redirects are not followed.

GET is the default, so a request changes Galaxy only when -X says so. The fields (-f, -F) go in the
query string for GET, and with --input; for the other methods they make a JSON object body. A query
parameter on a write goes in the path: -X PUT '/api/histories/<id>?view=summary' -f name=x.
Use -f for ids and other text: -F would read 1e5 as a number.

stdout is the body as Galaxy sent it, byte for byte (on a terminal, JSON is indented and control
characters are removed). Errors go to stderr. Exit codes are the ones an operation has for the same
answer: 0 for 2xx, 77 for 401 or 403, 66 for 404, 69 for any other status or no answer, 64 for a
redirect or a bad argument, 66 for a file that cannot be read.

Examples:
  ${bin} api /api/histories -f limit=5
  ${bin} api /api/datasets/<id>/display > dataset.tsv
  ${bin} api -X POST /api/histories -f name="RNA-seq run"
  ${bin} api -X PUT /api/histories/<id> --input changes.json
  ${bin} api -X DELETE /api/histories/<id> -F purge=true`,
    )
    .action(async (path: string, o: Omit<ApiOptions, "signal">) => {
      // The body is printed as Galaxy sent it, whatever --format says. `json` is what it is anyway,
      // and agents add it by habit, so it is accepted; a table or text asked for by name is refused
      // rather than quietly not given (as for `auth`).
      const format = program.opts<{ format?: string }>().format;
      if (program.getOptionValueSource("format") === "cli" && format !== "json") {
        process.stderr.write(
          `--format ${format ?? ""} does not apply to \`${bin} api\`: it prints the body Galaxy sent (JSON as it is).\n`,
        );
        process.exitCode = EX_USAGE;
        return;
      }
      exitQuietlyOnEpipe();
      let deps: ApiDeps;
      try {
        deps = makeDeps(bin);
      } catch (e) {
        process.stderr.write(`${(e as Error).message}\n`);
        process.exitCode = EX_SOFTWARE;
        return;
      }
      const ac = new AbortController();
      const onSig = () => {
        ac.abort();
      };
      process.once("SIGINT", onSig);
      try {
        process.exitCode = await apiCommand(path, { ...o, signal: ac.signal }, deps);
      } finally {
        process.removeListener("SIGINT", onSig);
      }
    });
}
