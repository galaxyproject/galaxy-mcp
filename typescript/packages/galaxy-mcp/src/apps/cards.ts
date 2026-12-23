/**
 * The cards and the read each one pages through. Everything here past the URIs is
 * page-side JavaScript: it runs in the host's frame, against the result of a tool call.
 */
import type { CardSpec } from "./card-page.js";

export const HISTORIES_CARD_URI = "ui://galaxy/histories.html";
export const HISTORY_CARD_URI = "ui://galaxy/history.html";
export const DATASETS_CARD_URI = "ui://galaxy/datasets.html";

// A page of a paged read: its rows, Galaxy's total and where the next page starts.
const paged = (items: string) => `(page) => ({
  items: ${items} || [],
  total: typeof page.pagination?.total_items === "number" ? page.pagination.total_items : null,
  nextOffset: page.pagination?.has_next ? page.pagination.next_offset : null,
})`;

const datasetDetail = `[
  ["Format", item.extension], ["State", item.state], ["Size", bytes(item.file_size)],
  ["Created", galaxyTime(item.create_time)], ["Updated", galaxyTime(item.update_time)],
  ["Deleted", item.deleted ? "yes" : ""], ["Hidden", item.visible === false ? "yes" : ""], ["ID", item.id],
]`;

// Its own page in Galaxy, with its content and every detail.
const datasetPage = `"datasets/" + encodeURIComponent(item.id) + "/preview"`;

/**
 * How many lines of a dataset an opened row asks for: a glimpse, which keeps the reply small.
 * Reading more is the assistant's job, which can quote lines or tabulate them in the chat.
 */
const PREVIEW_LINES = 20;

/**
 * An HTML report is read whole, as far as Galaxy's text route reads: its first 1,000,000
 * characters, which can never be more lines than this. Much of the report is often on one line.
 */
const REPORT_LINES = 1_000_001;

// Its arguments for get_dataset_details. Only a dataset in the ok state has a preview to read.
const datasetContent = `item.state === "ok"
  ? { dataset_id: item.id, include_preview: true, preview_lines: item.extension === "html" ? ${REPORT_LINES} : ${PREVIEW_LINES} }
  : undefined`;

/** What get_dataset_details gives for an opened dataset, drawn under its detail. */
const showDataset = `(data, args) => {
  if (data?.dataset_id !== args.dataset_id || data.dataset?.id !== args.dataset_id) throw new Error("Galaxy's answer was not for this dataset.");
  const preview = data.preview;
  const said = (text) => el("p", { className: "message" }, text);
  if (!preview) return [said("Galaxy has no preview of this dataset while it is " + data.dataset.state + ".")];
  // A datatype Galaxy has no text preview for comes with Galaxy's flag; a read that failed, without.
  if (preview.lines === null && !("content_truncated_by_galaxy" in preview)) throw new Error(preview.error);
  if (preview.lines === null) return [said(preview.error)];
  if (preview.lines === "") return [said("The dataset is empty.")];
  if (data.dataset.extension === "html") {
    const { node, shown, cut } = staticHtml(preview.lines);
    // Cut by the copy's caps, by the lines asked for, or by Galaxy's megabyte.
    const partial = cut || preview.truncated || preview.content_truncated_by_galaxy;
    if (!shown) {
      return [said(partial
        ? "Only the start of this report can be shown here, and it has no text or images."
        : "Nothing in this report can be shown without its scripts and styles.")];
    }
    const start = partial ? " Only its start fits here." : "";
    // Named as the report's, so nothing in it passes for the card's own words or the assistant's.
    return [el("p", { className: "label" }, "Report"), node, said("The report's text, tables and images, without its scripts, styles and links." + start)];
  }
  const cut = preview.truncated ? "The first " + preview.preview_lines + " lines" : preview.content_truncated_by_galaxy ? "The start of the dataset" : "";
  return [textBlock(preview.lines), cut ? said(cut + "; the assistant can read more.") : null];
}`;

const readDataset = { tool: "get_dataset_details", show: showDataset };

export const historiesCard: CardSpec = {
  uri: HISTORIES_CARD_URI,
  title: "Galaxy histories",
  pageTool: "get_histories",
  openTool: "get_histories",
  keep: ["name"],
  read: `(page, kept) => ({
    ...(${paged("page.data")})(page),
    scope: kept.name !== undefined && kept.name !== null ? "Named \\u201c" + kept.name + "\\u201d" : "Your histories",
  })`,
  row: `(history) => ({
    name: history.name || "Unnamed history",
    meta: [],
    side: [
      galaxyDate(history.update_time) && "Updated " + galaxyDate(history.update_time),
      typeof history.count === "number" ? history.count + (history.count === 1 ? " item" : " items") : "",
    ],
  })`,
  empty: "No histories yet.",
};

export const historyCard: CardSpec = {
  uri: HISTORY_CARD_URI,
  title: "Galaxy history",
  pageTool: "get_history_contents",
  openTool: "get_history_contents",
  keep: ["history_id", "deleted", "visible", "order"],
  read: `(page, kept) => ({
    ...(${paged("page.data?.contents")})(page),
    // show_history names the history; the pages the card fetches after it do not need to.
    title: page.data?.history_name || "",
    // Said only where the list is not the ordinary one: get_history_contents leaves deleted and
    // hidden items out unless asked for them, and the rows' numbers show an order by number. Every
    // other order get_history_contents takes has a caption; a test checks the list stays complete.
    scope: [
      [kept.deleted ? "deleted" : "", kept.visible === false ? "hidden" : ""].filter(Boolean).join(" and ").replace(/^(.+)$/, "Including $1 items"),
      (([key, direction]) => ({
        name: "Sorted by name" + (direction === "dsc" ? ", Z to A" : ""),
        create_time: "Sorted by creation time, " + (direction === "dsc" ? "newest first" : "oldest first"),
        update_time: "Sorted by update time, " + (direction === "dsc" ? "newest first" : "oldest first"),
        extension: "Sorted by format" + (direction === "dsc" ? ", Z to A" : ""),
        size: "Sorted by size, " + (direction === "dsc" ? "largest first" : "smallest first"),
      })[key])(String(kept.order || "").split("-")),
    ].filter(Boolean).join(" \\u00b7 "),
  })`,
  row: `(item) => item.history_content_type === "dataset_collection"
    ? {
        name: item.name || "Unnamed collection",
        number: item.hid,
        kind: "SET",
        meta: [(item.collection_type || "collection") + (typeof item.element_count === "number" ? ", " + item.element_count + " elements" : "")],
        state: item.populated_state && item.populated_state !== "ok" ? item.populated_state : "",
      }
    : {
        name: item.name || "Unnamed dataset",
        number: item.hid,
        kind: kindOf(item.extension),
        meta: [item.extension, item.deleted ? "deleted" : "", item.visible === false ? "hidden" : ""],
        state: item.state,
        detail: ${datasetDetail},
        content: ${datasetContent},
        page: ${datasetPage},
      }`,
  content: readDataset,
  empty: "Nothing in this history matches.",
};

export const datasetsCard: CardSpec = {
  uri: DATASETS_CARD_URI,
  title: "Selected datasets",
  openTool: "show_datasets",
  keep: [],
  read: `(page) => {
    const selected = page.data?.selected || [];
    const missing = selected.length - (page.data?.available ?? 0);
    return {
      items: selected,
      total: selected.length,
      nextOffset: null,
      caption: page.data?.caption || "",
      scope: ["Chosen by the assistant", missing ? missing + " unavailable" : ""].filter(Boolean).join(" \\u00b7 "),
    };
  }`,
  row: `(entry) => {
    const item = entry.dataset || {};
    const name = item.hid !== undefined ? item.name || "Unnamed dataset" : entry.id;
    // A dash where the datatype would be, so these rows line up with the ones Galaxy returned.
    if (entry.status === "unavailable") return { name, number: item.hid, kind: "\\u2013", meta: ["Not available in this history"], state: "" };
    if (entry.status === "inaccessible") return { name, number: item.hid, kind: "\\u2013", meta: ["You do not have access to this dataset"], state: "" };
    return { name: name + (item.name_truncated ? "\\u2026" : ""), number: item.hid, kind: kindOf(item.extension), meta: [item.extension, bytes(item.file_size)], state: item.state, detail: ${datasetDetail}, content: ${datasetContent}, page: ${datasetPage} };
  }`,
  content: readDataset,
  openSingle: true,
  empty: "No datasets were selected.",
};
