import { describe, expect, it } from "vitest";
import { cardPage } from "../src/apps/card-page";
import { datasetsCard, historiesCard, historyCard } from "../src/apps/cards";
import { runCard } from "./card-host";
import { answer, contents, histories, openings } from "./preview/sample";

const result = (tool: string, args: Record<string, unknown>) => ({ content: [{ type: "text", text: JSON.stringify(answer(tool, args)) }] });

describe("the preview's sample results", () => {
  it("page like the reads, so a previewed card can fetch its next page", () => {
    const first = answer("show_histories", { limit: 10 });
    expect(first.data).toHaveLength(10);
    expect(first.pagination).toMatchObject({ total_items: histories.length, has_next: true, next_offset: 10 });
    const rest = answer("get_histories", { limit: 20, offset: 10 });
    expect(rest.data).toHaveLength(histories.length - 10);
    expect(rest.pagination).toMatchObject({ has_next: false, next_offset: null });
  });

  it("leave deleted and hidden items out unless asked, then add them to the rest, and can run newest first", () => {
    const shown = (args: Record<string, unknown>) => (answer("get_history_contents", { history_id: "h1", limit: 100, ...args }).data as { contents: { hid: number }[] }).contents.map((item) => item.hid);
    const active = shown({});
    expect(active).not.toContain(16);
    expect(active).not.toContain(17);
    expect(shown({ deleted: true })).toEqual([...active, 16].sort((a, b) => a - b));
    expect(shown({ visible: false })).toEqual([...active, 17].sort((a, b) => a - b));
    expect(shown({ order: "hid-dsc" })[0]).toBe(24);
    expect(answer("get_history_contents", { history_id: "elsewhere" }).success).toBe(false);
  });

  it("cover what a card treats differently: both kinds of item, a failure, and names that look like markup", () => {
    expect(new Set(contents.map((item) => item.history_content_type))).toEqual(new Set(["dataset", "dataset_collection"]));
    const states = contents.flatMap((item) => ("state" in item ? [item.state] : []));
    for (const state of ["ok", "error", "running", "queued", "new", "paused", "upload"]) expect(states, state).toContain(state);
    expect(contents.some((item) => item.name.includes("<img"))).toBe(true);
    expect(histories.some((history) => history.name.includes("<b>"))).toBe(true);
  });

  it("open each card as a host would, with every kind of selected dataset", async () => {
    for (const [name, card] of Object.entries({ histories: historiesCard, history: historyCard, datasets: datasetsCard, dataset: datasetsCard })) {
      const { tool, args } = openings[name]!;
      const shown = runCard(cardPage(card));
      await shown.initialize();
      await shown.deliver({ method: "ui/notifications/tool-input", params: { arguments: args } });
      await shown.deliver({ method: "ui/notifications/tool-result", params: result(tool, args) });
      // Opened on its one dataset, or listing its rows.
      expect(shown.rows().length || shown.root.text.includes("Back"), name).toBeTruthy();
    }
    const selected = (answer("show_datasets", openings.datasets!.args).data as { selected: { status: string }[] }).selected;
    expect(new Set(selected.map((entry) => entry.status))).toEqual(new Set(["available", "unavailable", "inaccessible"]));
  });

  it("open a text, a table and an HTML report, each as the card shows it", async () => {
    const opened = async (id: string) => {
      const card = runCard(cardPage(datasetsCard, "usegalaxy.example", "https://usegalaxy.example/"));
      await card.initialize();
      const args = { history_id: "h1", dataset_ids: [id] };
      await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: args } });
      await card.deliver({ method: "ui/notifications/tool-result", params: result("show_datasets", args) });
      const call = card.sent.at(-1)!;
      expect(call.params.name).toBe("get_dataset_details");
      await card.deliver({ id: call.id, result: result(call.params.name, call.params.arguments) });
      return card;
    };
    const fasta = await opened("d4");
    expect(fasta.root.all((n) => n.tag === "pre")[0]!.text.split("\n")).toHaveLength(20);
    expect(fasta.root.text).toContain("The first 20 lines; the assistant can read more.");
    const counts = await opened("d23");
    expect(counts.root.all((n) => n.tag === "pre")[0]!.text).toContain("Assigned\t812345");
    const report = await opened("d8");
    const copy = report.root.all((n) => n.className === "content report")[0]!;
    expect(copy.all((n) => n.tag === "img")).toHaveLength(1);
    expect(copy.all((n) => n.tag === "table")).toHaveLength(1);
    expect(copy.text).not.toContain("interactive control");
    const bam = await opened("d16");
    expect(bam.root.text).toContain("No text preview");
  });
});
