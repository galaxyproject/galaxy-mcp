/** Where a Galaxy's uploads go, replayed from contract/upload-route.json. */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { uploadRouteOf } from "../src/upload-route";

const { cases } = JSON.parse(
  readFileSync(fileURLToPath(new URL("../../../../contract/upload-route.json", import.meta.url)), "utf8"),
) as { cases: { galaxy_url: string; origin: string; prefix: string }[] };

describe("uploadRouteOf", () => {
  it.each(cases)("$galaxy_url", ({ galaxy_url, origin, prefix }) => {
    expect(uploadRouteOf(galaxy_url)).toEqual({ origin, prefix });
  });
});
