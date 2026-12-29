import { writeFile } from "node:fs/promises";
import { defineConfig } from "tsup";
import { PDF_LIBRARY_FILE, packPdfLibrary, pdfLibraryLicenses } from "./src/apps/pdf-library";
export default defineConfig([
  // The command.
  {
    entry: ["src/index.ts"],
    format: ["esm"],
    dts: false,
    clean: true,
    target: "es2022",
    banner: { js: "#!/usr/bin/env node" },
    onSuccess: async () => {
      await writeFile(`dist/${PDF_LIBRARY_FILE}`, await packPdfLibrary());
      await writeFile("dist/pdf-library.LICENSE.txt", await pdfLibraryLicenses());
    },
  },
  // The library, for a program that builds the server itself.
  {
    entry: ["src/library.ts"],
    format: ["esm"],
    dts: false,
    target: "es2022",
    sourcemap: true,
  },
]);
