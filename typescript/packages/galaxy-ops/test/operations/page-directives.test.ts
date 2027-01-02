import { describe, expect, it } from "vitest";
import { createPageOp } from "../../src/operations/create-page";
import { updatePageOp } from "../../src/operations/update-page";

describe("the tools that write a page", () => {
  // Galaxy saves a directive outside a galaxy block as text, without an error to learn from.
  it.each([createPageOp, updatePageOp])("$name says how to show a dataset", ({ input }) => {
    const said = input.content.description;
    for (const words of [
      "alone in a fenced block opened with ```galaxy. ",
      "history_dataset_as_image(history_dataset_id=ID) for an image",
      'history_dataset_as_table(history_dataset_id=ID, title="...") for a tabular dataset',
      "history_dataset_display(history_dataset_id=ID) for any other dataset",
      "history_dataset_collection_display(history_dataset_collection_id=ID) for a collection",
      "A bare directive outside such a block is saved as plain text",
    ]) {
      expect(said).toContain(words);
    }
  });
});
