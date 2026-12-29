import { describe, expect, it } from "vitest";
import { createPageOp } from "../../src/operations/create-page";
import { updatePageOp } from "../../src/operations/update-page";

describe("the tools that write a page", () => {
  // Galaxy saves a directive outside a galaxy block as text, without an error to learn from.
  it.each([createPageOp, updatePageOp])("$name says how to show a dataset", ({ input }) => {
    const said = input.content.description;
    for (const words of ["```galaxy", "history_dataset_as_image(", "history_dataset_as_table(", "history_dataset_display("]) expect(said).toContain(words);
  });
});
