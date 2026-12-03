// typescript-eslint cannot use TypeScript 7 yet (typescript-eslint/typescript-eslint#10940). Its
// experimental `tsgo` backend (see galaxy-cli's eslint.config.js) wants TypeScript 6 as
// `typescript` and TypeScript 7.1 as `@typescript/native`. The workspace's own TypeScript is 7,
// so pnpm would hand typescript-eslint that one. This gives typescript-eslint's packages their own
// copies instead. Only the linter sees them: tsc, tsup and the tests keep resolving TypeScript 7.
//
// The two versions below are exact on purpose. A range such as `^7.1.0-beta` also matches the
// nightlies (`7.1.0-dev.*`), and Dependabot then moves the alias to a newer nightly. Dependabot
// cannot see the versions in this file, so bump them by hand: TypeScript 6 to its newest 6.x, and
// `@typescript/native` to the newest 7.1 beta, rc or release, never a `-dev.` nightly.
//
// Delete this file once typescript-eslint supports TypeScript 7 (#10940), and then use
// `projectService: true` in eslint.config.js.
const TYPESCRIPT_6 = "6.0.3";
const TYPESCRIPT_NATIVE = "npm:typescript@7.1.0-beta";

const tseslintPackages = /^(typescript-eslint|@typescript-eslint\/.+)$/;

function readPackage(pkg) {
  if (!tseslintPackages.test(pkg.name) || !pkg.peerDependencies?.typescript) return pkg;

  delete pkg.peerDependencies.typescript;
  pkg.dependencies = { ...pkg.dependencies, typescript: TYPESCRIPT_6 };

  if (pkg.peerDependencies["@typescript/native"]) {
    delete pkg.peerDependencies["@typescript/native"];
    pkg.dependencies["@typescript/native"] = TYPESCRIPT_NATIVE;
  }
  return pkg;
}

module.exports = { hooks: { readPackage } };
