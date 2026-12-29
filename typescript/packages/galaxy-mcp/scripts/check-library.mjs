// Run after a build: imports this package by its own name, the way a program that installed it
// would, and checks the entry it gets. Node resolves the name through package.json's `exports`,
// so a missing file or a wrong path there fails here rather than for whoever installs the package.
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
const functions = ["buildServer", "createHttpHandler", "startHttpServer", "httpConfig", "toolNames", "toolAnnotations", "HttpStartupError"];
const strings = ["ALLOW_LOCAL_FILES_ENV", "APPS_ENV"];
const types = ["ServerOptions", "HttpConfig", "HttpFlags", "HttpGuards", "HttpServerOptions"];
const problems = [];
try {
  const library = await import(pkg.name);
  problems.push(...functions.filter((name) => typeof library[name] !== "function").map((name) => `${name} is not exported as a function`));
  problems.push(...strings.filter((name) => typeof library[name] !== "string").map((name) => `${name} is not exported as a string`));
  const manifest = await import(`${pkg.name}/package.json`, { with: { type: "json" } });
  if (manifest.default.name !== pkg.name) problems.push(`${pkg.name}/package.json does not resolve to this package's manifest`);
} catch (error) {
  problems.push(`importing "${pkg.name}" failed: ${error.message}`);
}
try {
  const declarations = readFileSync(fileURLToPath(new URL(`../${pkg.exports["."].types}`, import.meta.url)), "utf8");
  problems.push(...[...functions, ...strings, ...types].filter((name) => !new RegExp(`\\b${name}\\b`).test(declarations)).map((name) => `${name} is not declared in ${pkg.exports["."].types}`));
} catch (error) {
  problems.push(`reading the declarations failed: ${error.message}`);
}
for (const file of ["pdf-library.json.gz", "pdf-library.LICENSE.txt"]) {
  if (!existsSync(new URL(`../dist/${file}`, import.meta.url))) problems.push(`dist/${file} is missing`);
}
if (problems.length) {
  console.error(`${pkg.name} does not import as a library:\n  ${problems.join("\n  ")}`);
  process.exit(1);
}
console.log(`${pkg.name} imports as a library: ${functions.length} functions, ${strings.length} constants, ${types.length} types`);
