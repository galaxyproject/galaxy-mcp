import type { Command } from "commander";
import { describe, expect, it, vi } from "vitest";
import { buildProgram } from "../../src/program";
import { registerDoctor } from "../../src/doctor/register";
import { Command as Cmd } from "commander";
import { useFakeGalaxies } from "../support/fake-galaxy";
import { doctorHarness } from "./harness";

const start = useFakeGalaxies();

function contained(command: Command): Command {
  command.exitOverride().configureOutput({ writeOut: () => {}, writeErr: () => {} });
  for (const sub of command.commands) contained(sub);
  return command;
}

describe("the doctor command", () => {
  it("is a top-level command of both programs, with --host and --json", () => {
    const doctor = buildProgram().commands.find((c) => c.name() === "doctor")!;
    expect(doctor).toBeDefined();
    expect(doctor.options.map((o) => o.long).sort()).toEqual(["--host", "--json"]);
    expect(doctor.helpInformation()).toContain("Check your setup");
  });
  it("says in its help that the output is safe to share apart from the URL, and that it only reads", () => {
    let text = "";
    const doctor = buildProgram().commands.find((c) => c.name() === "doctor")!;
    doctor.configureOutput({ writeOut: (s) => void (text += s) });
    doctor.outputHelp();
    const flat = text.replace(/\s+/g, " ");
    expect(flat).toContain("safe to paste into an issue apart from the Galaxy URL");
    expect(flat).toContain("Read-only");
  });
  it("does not claim the keyring is never asked: where the lock cannot be checked it may show its own prompt, which doctor gives up on", () => {
    let text = "";
    const doctor = buildProgram().commands.find((c) => c.name() === "doctor")!;
    doctor.configureOutput({ writeOut: (s) => void (text += s) });
    doctor.outputHelp();
    const flat = text.replace(/\s+/g, " ");
    expect(flat).toContain("does not read a locked keyring");
    expect(flat).toContain("a read may show the keyring's own prompt");
    expect(flat).toContain("gives up on it after 5 s");
    expect(flat).not.toMatch(/never (prompts|asks the keyring)|or prompts/);
  });
  it("builds its deps only when it runs, with the program's name, and sets the exit code", async () => {
    const h = doctorHarness({});
    const makeDeps = vi.fn(() => h.deps);
    const program = new Cmd().name("galaxy-cli");
    registerDoctor(program, makeDeps);
    contained(program);
    process.exitCode = 0;
    await expect(program.parseAsync(["node", "x", "doctor", "--help"])).rejects.toThrow();
    expect(makeDeps).not.toHaveBeenCalled();
    await program.parseAsync(["node", "x", "doctor", "--json"]);
    expect(makeDeps).toHaveBeenCalledWith("galaxy-cli");
    expect(process.exitCode).toBe(1);
    process.exitCode = 0;
    expect(JSON.parse(h.cap.out)[0].id).toBe("node");
  });
  it("takes the global --url, as an operation does", async () => {
    const galaxy = await start();
    const out: string[] = [];
    const write = vi.spyOn(process.stdout, "write").mockImplementation((s: string | Uint8Array) => (out.push(String(s)), true));
    process.exitCode = 0;
    try {
      await buildProgram({ invokedAs: "gxy" }).parseAsync(["node", "gxy", "--url", galaxy.baseUrl, "doctor", "--json"]);
    } finally {
      write.mockRestore();
    }
    process.exitCode = 0;
    const rows = JSON.parse(out.join("")) as { id: string; status: string; summary: string }[];
    expect(rows.find((r) => r.id === "config")!.status).toBe("fail");
    expect(rows.find((r) => r.id === "reach")).toMatchObject({ status: "ok" });
    expect(galaxy.requestsTo("/api/version")).toHaveLength(1);
  });
});
