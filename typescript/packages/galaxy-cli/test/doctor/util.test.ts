import { describe, expect, it } from "vitest";
import { tilde } from "../../src/doctor/util";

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
