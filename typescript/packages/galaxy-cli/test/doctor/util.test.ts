import { describe, expect, it } from "vitest";
import { execFileSync } from "node:child_process";
import { shellPath, tilde } from "../../src/doctor/util";

describe("tilde", () => {
  it("rewrites home itself and paths under it", () => {
    expect(tilde("/home/al", "/home/al")).toBe("~");
    expect(tilde("/home/al/.config/gxy/hosts.yml", "/home/al")).toBe("~/.config/gxy/hosts.yml");
    expect(tilde("EACCES: open '/home/al/x' and /home/al/y", "/home/al")).toBe("EACCES: open '~/x' and ~/y");
    expect(tilde("in /home/al.", "/home/al")).toBe("in ~.");
  });
  it("leaves a sibling directory that merely starts with home's name", () => {
    expect(tilde("/home/alice/.config/gxy/hosts.yml", "/home/al")).toBe("/home/alice/.config/gxy/hosts.yml");
    expect(tilde("/home/al.bak/x /home/al-2 /home/al_x", "/home/al")).toBe("/home/al.bak/x /home/al-2 /home/al_x");
  });
  it("leaves a path that only ends with home's name", () => {
    expect(tilde("/srv/home/al/x", "/home/al")).toBe("/srv/home/al/x");
  });
  it("copes with a trailing slash on home and with regex characters in it", () => {
    expect(tilde("/home/al/x", "/home/al/")).toBe("~/x");
    expect(tilde("/home/a.l/x /home/abl/x", "/home/a.l")).toBe("~/x /home/abl/x");
  });
  it("does nothing for a home that is empty or the root", () => {
    expect(tilde("/etc/x", "")).toBe("/etc/x");
    expect(tilde("/etc/x", "/")).toBe("/etc/x");
  });
});

describe("shellPath", () => {
  it("leaves a plain path as it is, with the home as ~", () => {
    expect(shellPath("/home/al/.config/gxy/hosts.yml", "/home/al")).toBe("~/.config/gxy/hosts.yml");
    expect(shellPath("/home/al", "/home/al")).toBe("~");
    expect(shellPath("/etc/gxy", "/home/al")).toBe("/etc/gxy");
  });
  it("does not treat /home/alice as under /home/al", () => {
    expect(shellPath("/home/alice/x", "/home/al")).toBe("/home/alice/x");
  });
  it("quotes what the shell would split or expand", () => {
    expect(shellPath("/srv/my dir/x", "/home/al")).toBe("'/srv/my dir/x'");
    expect(shellPath("/home/al/my dir", "/home/al")).toBe("~/'my dir'");
    expect(shellPath("/srv/it's", "/home/al")).toBe("'/srv/it'\\''s'");
  });
  it.skipIf(process.platform === "win32")("round-trips through a real shell, expanding ~ and nothing else", () => {
    const home = "/home/al";
    for (const p of ["/home/al/.config/gxy", "/srv/a b/$HOME/`id`/*;x", "/home/al/it's \"q\" & $x", "/tmp/new\nline", "/home/al/-rf"]) {
      const out = execFileSync("sh", ["-c", `printf %s ${shellPath(p, home)}`], { env: { HOME: home, PATH: process.env.PATH ?? "" } }).toString();
      expect(out).toBe(p);
    }
  });
});
