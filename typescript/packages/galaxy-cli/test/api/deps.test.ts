import { PassThrough } from "node:stream";
import { describe, expect, it } from "vitest";
import { readAll } from "../../src/api/deps";

describe("reading a value from stdin", () => {
  it("reads all of it, strings and bytes alike", async () => {
    const stdin = new PassThrough();
    const read = readAll(stdin, { write: () => {} });
    stdin.write('{"a":');
    stdin.write(Buffer.from("1}"));
    stdin.end();
    expect(Buffer.from(await read).toString()).toBe('{"a":1}');
  });

  it("says how to finish when stdin is a terminal, and only then", async () => {
    let said = "";
    const tty = Object.assign(new PassThrough(), { isTTY: true });
    const read = readAll(tty, { write: (s) => void (said += s) });
    tty.end();
    await read;
    expect(said).toContain("End it with Ctrl-D");
    said = "";
    const pipe = new PassThrough();
    const piped = readAll(pipe, { write: (s) => void (said += s) });
    pipe.end();
    await piped;
    expect(said).toBe("");
  });

  // `api` handles SIGINT itself, so a read that ignored the signal would leave the first Ctrl-C
  // doing nothing until stdin closed, and an open stdin would keep the process alive.
  it("stops on the signal with an AbortError, and lets go of stdin", async () => {
    const stdin = new PassThrough();
    const ac = new AbortController();
    const read = readAll(stdin, { write: () => {} }, ac.signal);
    stdin.write("partial");
    ac.abort();
    await expect(read).rejects.toMatchObject({ name: "AbortError" });
    expect(stdin.destroyed).toBe(true);
  });
});
