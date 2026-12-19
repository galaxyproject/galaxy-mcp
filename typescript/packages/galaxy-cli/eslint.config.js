// Lint and format cover the `gxy auth` and `gxy api` code only: src/auth, src/api, src/connect.ts
// (which both use), test/auth, test/api and test/support. The other files here are not listed in
// any `files` glob, so ESLint never looks at them.
import tseslint from "typescript-eslint";
import regexp from "eslint-plugin-regexp";
import nodePlugin from "eslint-plugin-n";
import vitest from "@vitest/eslint-plugin";

// The scope is listed here and in .prettierignore (which alone sets Prettier's scope). ESLint has
// no way to read that file, so a new directory needs an entry in both.
const checkedSource = ["src/auth/**/*.ts", "src/api/**/*.ts", "src/connect.ts"];
const checkedTests = ["test/auth/**/*.ts", "test/api/**/*.ts", "test/support/**/*.ts"];
const checkedFiles = [...checkedSource, ...checkedTests];

// The one file that legitimately reads the real process environment: the wiring that builds
// `deps.env`. Commands take `deps.env`. The few helpers whose default parameter is the real
// environment (browser.ts, store.ts, keyring-store.ts) carry an `eslint-disable-next-line` at that
// parameter instead, so a new `process.env` read in those files is still an error.
const mayReadProcessEnv = ["src/auth/deps.ts", "src/api/deps.ts"];

export default tseslint.config(
  { ignores: ["dist/**", "node_modules/**"] },
  {
    linterOptions: { reportUnusedDisableDirectives: "error" },
  },

  // Type-aware strict rules.
  {
    files: checkedFiles,
    extends: [
      tseslint.configs.strictTypeChecked,
      regexp.configs["flat/recommended"],
      nodePlugin.configs["flat/recommended-module"],
    ],
    languageOptions: {
      parserOptions: {
        // test/tsconfig.json extends tsconfig.test.json, so the tests have a project too.
        // The `tsgo` backend is typescript-eslint's experimental way of reading TypeScript 7.1's
        // native compiler. typescript-eslint cannot load TypeScript 7 itself yet
        // (typescript-eslint/typescript-eslint#10940), so /typescript/.pnpmfile.cjs gives it
        // TypeScript 6 and 7.1. Once typescript-eslint supports TypeScript 7, use
        // `projectService: true` here and delete that file.
        projectService: { EXPERIMENTAL_backend: "tsgo" },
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
    files: checkedSource,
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
    files: checkedTests,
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
