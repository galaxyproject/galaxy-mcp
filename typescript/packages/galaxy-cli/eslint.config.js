// ESLint is not installed or run yet. It waits for typescript-eslint to support TypeScript 7
// (typescript-eslint/typescript-eslint#10940); until then CI runs Prettier only. This config is
// kept, with its `eslint-disable` comments in src/auth, ready for that day. To turn ESLint on:
//   - add these devDependencies to this package (the versions that were locked when it was
//     last run): eslint ^10.13.0 (10.15.0), typescript-eslint ^8.74.0 (8.74.0),
//     eslint-plugin-n ^18.5.0 (18.5.0), eslint-plugin-regexp ^3.3.1 (3.3.3) and
//     @vitest/eslint-plugin ^1.6.28 (1.6.28);
//   - add the script `"lint": "eslint --max-warnings 0"` here and `"lint": "pnpm -r --if-present lint"`
//     in typescript/package.json;
//   - add a "Lint (ESLint)" step (`pnpm lint`) back to .github/workflows/agent-tools-tests.yml.
// While typescript-eslint cannot load TypeScript 7, it needed a pnpmfile giving it its own
// TypeScript 6 and `projectService: { EXPERIMENTAL_backend: "tsgo" }`. Dependabot never fetches a
// pnpmfile, which broke its lockfiles, so check whether the version you install loads TypeScript 7
// itself first.

// Lint and format cover the `gxy auth` code only: src/auth, test/auth and test/support. The
// other files here are not listed in any `files` glob, so ESLint never looks at them.
import tseslint from "typescript-eslint";
import regexp from "eslint-plugin-regexp";
import nodePlugin from "eslint-plugin-n";
import vitest from "@vitest/eslint-plugin";

// The auth scope is listed here and in .prettierignore (which alone sets Prettier's scope). ESLint
// has no way to read that file, so a new auth directory needs an entry in both.
const authSource = ["src/auth/**/*.ts"];
const authTests = ["test/auth/**/*.ts", "test/support/**/*.ts"];
const authFiles = [...authSource, ...authTests];

// The one file that legitimately reads the real process environment: the wiring that builds
// `deps.env`. Commands take `deps.env`. The few helpers whose default parameter is the real
// environment (browser.ts, store.ts, keyring-store.ts) carry an `eslint-disable-next-line` at that
// parameter instead, so a new `process.env` read in those files is still an error.
const mayReadProcessEnv = ["src/auth/deps.ts"];

export default tseslint.config(
  { ignores: ["dist/**", "node_modules/**"] },
  {
    linterOptions: { reportUnusedDisableDirectives: "error" },
  },

  // Type-aware strict rules.
  {
    files: authFiles,
    extends: [
      tseslint.configs.strictTypeChecked,
      regexp.configs["flat/recommended"],
      nodePlugin.configs["flat/recommended-module"],
    ],
    languageOptions: {
      parserOptions: {
        // test/tsconfig.json extends tsconfig.test.json, so the tests have a project too.
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: {
      "@typescript-eslint/switch-exhaustiveness-check": "error",
      "@typescript-eslint/consistent-type-imports": "error",

      // Numbers in a template are fine: `${n} ms` cannot print "[object Object]" or "undefined",
      // which is what this rule is for. Everything else it bans stays banned.
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
      // `const { token: _token, ...rest } = x` is how a field is left out of a copy.
      "@typescript-eslint/no-unused-vars": ["error", { ignoreRestSiblings: true }],

      // Security-relevant core rules.
      "no-eval": "error",
      "no-implied-eval": "error",
      "no-new-func": "error",
      eqeqeq: ["error", "always"],

      // TypeScript resolves imports (extensionless, the workspace alias), and the package is
      // bundled by tsup, so these two Node-resolution rules only produce noise.
      "n/no-missing-import": "off",
      "n/no-unpublished-import": "off",
    },
  },

  // Commands write through `deps.io` and read `deps.env`.
  {
    files: authSource,
    rules: {
      "no-console": "error",
      "no-restricted-properties": [
        "error",
        {
          object: "process",
          property: "env",
          message: "Read the injected `deps.env`; only the wiring files may touch process.env.",
        },
      ],
    },
  },
  { files: mayReadProcessEnv, rules: { "no-restricted-properties": "off" } },

  // Tests.
  {
    files: authTests,
    extends: [vitest.configs.recommended],
    rules: {
      // Fakes that stand in for an async interface are `async` without awaiting anything, so
      // that a throw becomes a rejection as it would in the real thing; and `x!` on a lookup the
      // test has just arranged fails the test with a TypeError if it is wrong.
      "@typescript-eslint/require-await": "off",
      "@typescript-eslint/no-non-null-assertion": "off",
      "vitest/expect-expect": [
        "error",
        { assertFunctionNames: ["expect", "expectTokenOnlyWhereAllowed", "expectCancelled"] },
      ],
      "vitest/no-conditional-expect": "error",
      "vitest/no-focused-tests": "error",
      // vitest's `expect(value, message)` takes a second argument.
      "vitest/valid-expect": ["error", { maxArgs: 2 }],
      "vitest/no-disabled-tests": "warn",
    },
  },
);
