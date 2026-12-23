import { crc32, deflateSync } from "node:zlib";

/**
 * Made-up results for looking at the cards without a Galaxy: enough histories and items to page
 * through, one item in each state a card treats differently, names a card must show as text, and
 * the content of a text, a table and an HTML report to open.
 *
 * `answer` stands in for the server. It returns the envelope a read would, cut to the page that
 * was asked for, so "Show more" on a previewed card fetches a real second page.
 */

const DAY = 24 * 60 * 60 * 1000;
const day = (n: number) => new Date(Date.UTC(2026, 0, 31) - n * DAY).toISOString().replace("Z", "");

export const histories = [
  "RNA-seq: liver vs. kidney",
  "16S amplicon, soil cores",
  "Variant calling, trio",
  "ChIP-seq H3K27ac",
  "",
  "Assembly, long reads",
  "Proteomics, label-free",
  "Single-cell, PBMC 3k",
  "Metagenomics, wastewater",
  "ATAC-seq time course",
  "<b>Named like markup</b>",
  "A history with a name long enough that it has to be cut short where the card runs out of room",
].map((name, index) => ({ id: `h${index + 1}`, name, count: [24, 61, 18, 33, 0, 7][index % 6]!, update_time: day(index * 3) }));

const dataset = (hid: number, name: string, extension: string, state: string, extra: Record<string, unknown> = {}) => ({
  id: `d${hid}`,
  hid,
  name,
  history_content_type: "dataset",
  extension,
  state,
  deleted: false,
  visible: true,
  file_size: hid * 91_337,
  create_time: day(30 - hid),
  update_time: day(30 - hid),
  ...extra,
});

const collection = (hid: number, name: string, collection_type: string, element_count: number, populated_state = "ok") => ({
  id: `c${hid}`,
  hid,
  name,
  history_content_type: "dataset_collection",
  collection_type,
  element_count,
  populated_state,
  deleted: false,
  visible: true,
});

/** One history's items, oldest first. */
export const contents = [
  dataset(1, "reads_R1.fastq.gz", "fastqsanger.gz", "ok"),
  dataset(2, "reads_R2.fastq.gz", "fastqsanger.gz", "ok"),
  collection(3, "Paired reads", "list:paired", 6),
  dataset(4, "reference.fasta", "fasta", "ok"),
  dataset(5, "genes.gtf", "gtf", "ok"),
  dataset(6, "Trimmed reads R1", "fastqsanger.gz", "ok"),
  dataset(7, "Trimmed reads R2", "fastqsanger.gz", "error"),
  dataset(8, "FastQC on R1", "html", "ok"),
  dataset(9, "An upload still arriving", "auto", "upload"),
  dataset(10, "Waiting for a node", "bam", "queued"),
  dataset(11, "Not started yet", "bam", "new"),
  dataset(12, "Paused behind a failed input", "tabular", "paused"),
  dataset(13, "Metadata being set", "vcf", "setting_metadata"),
  dataset(14, "Cancelled", "tabular", "discarded"),
  dataset(15, "An empty result", "txt", "empty"),
  dataset(16, "A deleted intermediate", "bam", "ok", { deleted: true }),
  dataset(17, "A hidden intermediate", "bam", "ok", { visible: false }),
  dataset(18, '<img src=x onerror="alert(1)"> named like markup', "txt", "ok"),
  dataset(19, "", "tabular", "ok"),
  dataset(20, "A dataset with a name long enough that it has to be cut short where the row runs out of room", "tabular", "ok"),
  collection(21, "A collection that failed to fill", "list", 0, "failed"),
  collection(22, "HISAT2 alignments", "list", 6),
  dataset(23, "featureCounts summary", "tabular", "ok"),
  dataset(24, "MultiQC report", "html", "running"),
];

/** A PNG of bars, as a report embeds a plot: one height in pixels for each bar. */
function bars(heights: number[]): string {
  const [width, height] = [heights.length * 6, 60];
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const check = Buffer.alloc(4);
    check.writeUInt32BE(crc32(body));
    return Buffer.concat([length, body, check]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8); // 8-bit RGB
  const rows = Array.from({ length: height }, (_, y) => {
    const row = Buffer.alloc(1 + width * 3, 255);
    row[0] = 0;
    for (let x = 0; x < width; x++) {
      if (x % 6 < 5 && height - y <= heights[Math.floor(x / 6)]!) row.set([52, 168, 83], 1 + x * 3);
    }
    return row;
  });
  const png = Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", header), chunk("IDAT", deflateSync(Buffer.concat(rows))), chunk("IEND", Buffer.alloc(0))]);
  return `data:image/png;base64,${png.toString("base64")}`;
}

const reads = (name: string) =>
  Array.from({ length: 12 }, (_, n) => `@${name}.${n + 1}\nGATTACAGATTACACCGTAGCTAGCTAGGCTTAACG\n+\nIIIIIIIIIIIIIIIIIIIIIIIHHHHHGGGFFF##`).join("\n") + "\n";

/** FastQC's report, as far as a card can show it, with what it cannot show left in. */
const fastqc = `<!doctype html><html><head><title>FastQC report</title><style>body { font-family: serif; }</style>
<script>document.title = "ran";</script></head><body>
<h1>FastQC report: reads_R1.fastq.gz</h1>
<h2>Basic Statistics</h2>
<table><thead><tr><th>Measure</th><th>Value</th></tr></thead><tbody>
<tr><td>Total Sequences</td><td>1,204,331</td></tr><tr><td>Sequence length</td><td>35-151</td></tr><tr><td>%GC</td><td>48</td></tr>
</tbody></table>
<h2>Per base sequence quality</h2>
<p><img src="${bars([52, 54, 55, 55, 54, 53, 51, 50, 48, 46, 43, 40, 36, 31, 26])}" alt="Per base quality graph"></p>
<p>Scores fall towards the end of the reads. <a href="https://www.bioinformatics.babraham.ac.uk/projects/fastqc/">FastQC</a> flags this as a warning.</p>
<img src="https://example.org/logo.png" alt="(an outside image, left out)">
<button onclick="alert('report')">An interactive control, left out</button>
</body></html>`;

/** What get_content_as_text gives for each dataset with text. Any other has none, as a BAM has none. */
const texts: Record<string, string> = {
  d1: reads("R1"),
  d2: reads("R2"),
  d6: reads("R1.trimmed"),
  d4: ">chr1 reference\n" + Array.from({ length: 30 }, (_, n) => "ACGT".repeat(15).slice(n % 4) + "ACGT".slice(0, n % 4)).join("\n") + "\n",
  d5: 'chr1\tHAVANA\tgene\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000223972"; gene_name "DDX11L1";\n',
  d8: fastqc,
  d18: "This text looks like markup and is shown as text: <img src=x onerror=\"alert(1)\">\n",
  d19: "",
  d20: "id\tvalue\nA\t1\nB\t2\n",
  d23: "Status\treads_R1.bam\nAssigned\t812345\nUnassigned_Unmapped\t40211\nUnassigned_NoFeatures\t90117\nUnassigned_Ambiguity\t11023\n",
};

/** The call that opens each card, as a host would hand it over. */
export const openings: Record<string, { tool: string; args: Record<string, unknown> }> = {
  histories: { tool: "show_histories", args: { limit: 10 } },
  history: { tool: "show_history", args: { history_id: "h1", limit: 10, order: "hid-dsc" } },
  datasets: {
    tool: "show_datasets",
    args: { history_id: "h1", dataset_ids: ["d24", "d23", "d7", "not-in-this-history", "d-private"], caption: "The reports from today's run, and the read that failed" },
  },
  dataset: { tool: "show_datasets", args: { history_id: "h1", dataset_ids: ["d8"] } },
};

interface Envelope {
  success: boolean;
  data?: unknown;
  message: string;
  count?: number | null;
  pagination?: Record<string, unknown> | null;
}

function page<T>(items: T[], args: Record<string, unknown>) {
  const limit = typeof args.limit === "number" ? args.limit : 20;
  const offset = typeof args.offset === "number" ? args.offset : 0;
  const shown = items.slice(offset, offset + limit);
  const next = offset + shown.length;
  return {
    shown,
    pagination: {
      total_items: items.length,
      returned_items: shown.length,
      limit,
      offset,
      has_next: next < items.length,
      has_previous: offset > 0,
      next_offset: next < items.length ? next : null,
      previous_offset: offset > 0 ? Math.max(0, offset - limit) : null,
    },
  };
}

/** What the server would answer, for the tools a card opens with or pages through. */
export function answer(tool: string, args: Record<string, unknown>): Envelope {
  if (tool === "show_histories" || tool === "get_histories") {
    const named = typeof args.name === "string" ? histories.filter((history) => history.name === args.name) : histories;
    const { shown, pagination } = page(named, args);
    return { success: true, data: shown, message: `Retrieved ${shown.length} histories`, count: shown.length, pagination };
  }
  if (tool === "show_history" || tool === "get_history_contents") {
    if (args.history_id !== "h1") return { success: false, message: `History ID '${String(args.history_id)}' not found.` };
    // As the read does: deleted and hidden items are left out unless asked for, and then come alongside the rest.
    const kept = contents.filter((item) => (args.deleted === true || !item.deleted) && (args.visible === false || item.visible));
    const ordered = typeof args.order === "string" && args.order.endsWith("-dsc") ? [...kept].reverse() : kept;
    const { shown, pagination } = page(ordered, args);
    // show_history names the history for the card's title; the pages fetched after it do not.
    const named = tool === "show_history" ? { history_name: histories[0]!.name } : {};
    return { success: true, data: { history_id: "h1", contents: shown, ...named }, message: `Retrieved ${shown.length} items from history`, count: shown.length, pagination };
  }
  if (tool === "show_datasets") {
    const ids = Array.isArray(args.dataset_ids) ? args.dataset_ids.map(String) : [];
    const selected = ids.map((id) => {
      if (id === "d-private") return { id, status: "inaccessible", dataset: { id, hid: 99, name: "Someone else's dataset" } };
      const found = contents.find((item) => item.id === id && item.history_content_type === "dataset");
      return found ? { id, status: "available", dataset: found } : { id, status: "unavailable" };
    });
    const available = selected.filter((entry) => entry.status === "available").length;
    return {
      success: true,
      data: { history_id: args.history_id, selected, available, ...(typeof args.caption === "string" && { caption: args.caption }) },
      message: `Showing ${available} of ${selected.length} selected datasets`,
      count: selected.length,
    };
  }
  if (tool === "get_dataset_details") {
    const found = contents.find((item) => item.id === args.dataset_id && item.history_content_type === "dataset");
    if (!found) return { success: false, message: `Dataset ID '${String(args.dataset_id)}' not found.` };
    // As the read slices Galaxy's text, and leaves it out for a dataset that is not ok.
    const text = texts[found.id];
    const count = typeof args.preview_lines === "number" ? args.preview_lines : 10;
    const lines = text?.split("\n");
    const preview = lines
      ? { lines: lines.slice(0, count).join("\n"), preview_lines: Math.min(count, lines.length), truncated: lines.length > count, content_truncated_by_galaxy: false }
      : { lines: null, error: "No text preview: Galaxy previews text datatypes only", content_truncated_by_galaxy: false };
    const shown = "state" in found && found.state === "ok" && args.include_preview !== false;
    return {
      success: true,
      data: { dataset: found, dataset_id: found.id, ...(shown && { preview }) },
      message: `Retrieved details for dataset '${found.name}'`,
    };
  }
  return { success: false, message: `The preview has no answer for ${tool}.` };
}
