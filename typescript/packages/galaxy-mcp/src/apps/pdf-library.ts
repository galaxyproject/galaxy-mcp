/**
 * PDF.js as a card takes it: one gzipped JSON file of its two scripts, the page's half and the
 * worker's, and of two symbol fonts.
 *
 * The build writes the file beside the bundle, so an installed package has no pdfjs-dist. From
 * source it is packed on first use.
 */
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { promisify } from "node:util";
import { gzip } from "node:zlib";

export const PDF_LIBRARY_FILE = "pdf-library.json.gz";

// The legacy build, for the older browsers that phones keep.
const SCRIPTS = ["legacy/build/pdf.min.mjs", "legacy/build/pdf.worker.min.mjs"];
// PDF.js takes the other fonts a PDF names without carrying, such as Helvetica in R's, from the
// device. These two have symbols no other font stands in for.
const FONTS = ["FoxitSymbol.pfb", "FoxitDingbats.pfb"];

const pdfjs = () => dirname(createRequire(import.meta.url).resolve("pdfjs-dist/package.json"));

export async function packPdfLibrary(): Promise<Buffer> {
  const root = pdfjs();
  const scripts = await Promise.all(SCRIPTS.map((name) => readFile(join(root, name), "utf8")));
  const fonts = await Promise.all(FONTS.map(async (name) => [name, await readFile(join(root, "standard_fonts", name), "base64")]));
  return promisify(gzip)(JSON.stringify({ scripts, fonts: Object.fromEntries(fonts) }), { level: 9 });
}

/**
 * The licences of what the file holds, for the package that carries it. PDF.js's own scripts carry
 * core-js, whose licence is not among the package's files.
 */
export async function pdfLibraryLicenses(): Promise<string> {
  const [version, apache, foxit] = await Promise.all([
    readFile(join(pdfjs(), "package.json"), "utf8").then((text) => (JSON.parse(text) as { version: string }).version),
    readFile(join(pdfjs(), "LICENSE"), "utf8"),
    readFile(join(pdfjs(), "standard_fonts/LICENSE_FOXIT"), "utf8"),
  ]);
  return [
    `${PDF_LIBRARY_FILE} holds PDF.js ${version} (pdfjs-dist), under this licence:`, apache,
    "PDF.js carries core-js, under this licence:", CORE_JS_LICENSE,
    `It also holds ${FONTS.join(" and ")}, under this licence:`, foxit,
  ].join("\n\n");
}

let library: Promise<Buffer> | undefined;

export function pdfLibrary(): Promise<Buffer> {
  library ??= readLibrary().catch((error: unknown) => {
    library = undefined;
    throw error;
  });
  return library;
}

async function readLibrary(): Promise<Buffer> {
  try {
    return await readFile(new URL(PDF_LIBRARY_FILE, import.meta.url));
  } catch {
    // From source there is no file; pdfjs-dist is there instead.
    return packPdfLibrary().catch(() => {
      throw new Error("This server was installed without PDF.js, so its cards cannot draw PDFs");
    });
  }
}

const CORE_JS_LICENSE = `Copyright (c) 2013–2025 Denis Pushkarev (zloirock.ru)
Copyright (c) 2025–2026 CoreJS Company (core-js.io)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.`;
