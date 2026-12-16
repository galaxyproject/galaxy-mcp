import { chmodSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "tsup";

const root = fileURLToPath(new URL("../..", import.meta.url));
const ops = fileURLToPath(new URL("../../../galaxy-ops/src/index.ts", import.meta.url));

/**
 * Bundle the program from source into `dir` and put a `gxy` and a `galaxy-cli` executable in
 * `dir/bin` (on Windows a `.cmd` for each as well, as npm installs both), for a test that needs a real command on the PATH (a shell that calls back into it).
 * Tests run before `pnpm build` in CI, so they cannot use `dist/`; this is the same entry files
 * bundled on the spot, with galaxy-ops taken from its source as vitest does, and everything else
 * inlined so the result runs from anywhere. The keyring is the one native module, and nothing
 * here touches it.
 */
export async function buildBins(dir: string): Promise<string> {
  await build({
    config: false,
    silent: true,
    entry: { gxy: join(root, "src/gxy.ts"), "galaxy-cli": join(root, "src/index.ts") },
    outDir: join(dir, "dist"),
    format: ["esm"],
    target: "es2022",
    dts: false,
    clean: true,
    noExternal: [/.*/],
    external: ["@napi-rs/keyring"],
    banner: {
      js: "import { createRequire as __createRequire } from 'node:module'; const require = __createRequire(import.meta.url);",
    },
    esbuildOptions(options) {
      options.alias = { "@galaxyproject/galaxy-ops": ops };
    },
  });
  const bin = join(dir, "bin");
  mkdirSync(bin, { recursive: true });
  for (const name of ["gxy", "galaxy-cli"]) {
    const file = join(bin, name);
    const script = join(dir, "dist", `${name}.js`);
    if (process.platform === "win32") {
      // cmd and PowerShell find `gxy` through PATHEXT, so the shim they run is a .cmd.
      writeFileSync(`${file}.cmd`, `@echo off\r\n"${process.execPath}" "${script}" %*\r\n`);
      // Git Bash (and Cygwin) does not look at PATHEXT, so npm also installs an extensionless `sh`
      // script beside the .cmd, and so does this. Its paths use forward slashes, which those shells
      // and Windows both accept, in single quotes so that nothing in them is expanded.
      const posix = (p: string) => `'${p.replace(/\\/g, "/").replace(/'/g, `'\\''`)}'`;
      writeFileSync(file, `#!/bin/sh\nexec ${posix(process.execPath)} ${posix(script)} "$@"\n`);
    } else {
      writeFileSync(file, `#!/bin/sh\nexec "${process.execPath}" "${script}" "$@"\n`);
      chmodSync(file, 0o755);
    }
  }
  return bin;
}
