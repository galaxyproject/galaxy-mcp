import type { Command } from "commander";
import { Option } from "commander";
import { exitQuietlyOnEpipe } from "../auth/epipe";
import { EX_SOFTWARE } from "../exit";
import { createDoctorDeps } from "./deps";
import { doctorCommand } from "./run";
import type { DoctorDeps } from "./types";

/**
 * Add `doctor`. `makeDeps` is called per run, so `--help` and the other commands never touch the
 * store or the network. Tests pass fakes; the default is the real wiring.
 */
export function registerDoctor(
  program: Command,
  makeDeps: (commandName: string) => DoctorDeps = (name) =>
    createDoctorDeps(name, () => program.opts<{ url?: string; apiKey?: string; profile?: string; quiet?: boolean }>()),
): void {
  program
    .command("doctor")
    .description("Check your setup and say how to fix each problem")
    .addOption(
      new Option("--host <url>", "check this Galaxy (default: the one operations would use, else each stored login)"),
    )
    .option("--json", "print the results as a JSON array on stdout")
    .addHelpText(
      "after",
      [
        "",
        "Checks Node.js, which Galaxy and key operations would use and where each comes from, stored",
        "logins and their expiry, whether the Galaxy answers (and how fast, and over what TLS), the",
        "clock against the Galaxy's, and whether the key works.",
        "",
        "Read-only: it never logs in, writes or repairs a file, and asks you nothing. On Linux it does",
        "not read a locked keyring (that would open its unlock prompt): it says so. Where it cannot tell,",
        "a read may show the keyring's own prompt, and doctor gives up on it after 5 s. Exits 0 unless a check fails (warnings are allowed), and 1 if one does. The output is safe",
        "to paste into an issue apart from the Galaxy URL: it never prints a key or token, and paths",
        "under your home show as ~/.",
      ].join("\n"),
    )
    .action(async (o: { host?: string; json?: boolean }) => {
      exitQuietlyOnEpipe();
      let deps: DoctorDeps;
      try {
        deps = makeDeps(program.name());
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
        process.exitCode = await doctorCommand({ ...o, signal: ac.signal }, deps);
      } finally {
        process.removeListener("SIGINT", onSig);
      }
    });
}
