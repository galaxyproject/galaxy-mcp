/**
 * The page behind each MCP Apps card: a compact list the user can page, collapse and open.
 *
 * The host renders the page in a sandboxed frame when a `show_*` tool returns, and hands it that
 * tool's arguments and result. The card never talks to Galaxy and holds no credential: "Show
 * more" first reveals rows it already has, then asks the host to call the card's read tool for
 * the next page (from the result's `next_offset`, with the arguments the card was opened with).
 * Opening a row asks the host the same way for what the row holds, where the card has a read
 * for it. The page has no external scripts, styles or images: a figure's bytes, and PDF.js for a
 * figure that is a PDF, come through the host like everything else.
 *
 * Protocol: https://github.com/modelcontextprotocol/ext-apps (`ui/initialize`,
 * `ui/notifications/tool-input` and `tool-result`, `tools/call`, `ui/request-display-mode`,
 * `ui/open-link`, `ui/resource-teardown`, `ui/notifications/size-changed`).
 */
import type { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";

const MIME_TYPE = "text/html;profile=mcp-app";

export interface CardSpec {
  uri: string;
  title: string;
  /** The read tool "Show more" calls once the rows the card holds run out. Absent: nothing to fetch. */
  pageTool?: string;
  /** The tool Retry calls, with the opening call's arguments, when that call failed. */
  openTool?: string;
  /** Arguments of the opening call to repeat on every page, by their wire names. */
  keep: string[];
  /**
   * Page-side JavaScript: `(envelope, kept) => ({ items, total, nextOffset, scope, caption, title })`.
   * `total` and `nextOffset` are null when unknown or when there is nothing more to fetch. `title`
   * heads the card in place of its own when the result names what is shown.
   */
  read: string;
  /**
   * Page-side JavaScript:
   * `(item) => ({ name, number, kind, meta: [string], state, side: [string], detail: [[label, value]], content, page, elsewhere })`.
   * `number` is the item's place in its history, shown before the name. `kind` is a few letters for
   * the tile that leads the row; rows without one have no tile. `meta` goes under the name; `state`,
   * Galaxy's own word for it, and `side` go at the row's end. Rows without `detail` cannot be
   * opened. `content` is the arguments for the card's content read, for a row that has some, and
   * `page` the path of the item's own page under the Galaxy's address. `elsewhere` says what a row
   * holds that the card leaves to Galaxy, such as an HTML report; the opened row adds where to see it when it links to the item's page.
   */
  row: string;
  /**
   * What an opened row shows under its detail. `tool` is called with the row's `content` when the
   * row opens, and `show`, page-side `(data, args) => [Node]`, draws that result's `data` for those
   * arguments, throwing to report a reply it cannot show. Without it, or for a row without
   * `content`, the detail is all there is.
   */
  content?: { tool: string; show: string };
  /**
   * How an opened row shows a figure. A row whose `figure` is `{ dataset_id, extension, type, size }`
   * is read whole through `tool`, in pieces, and drawn in place of its `content`. A PDF also needs
   * PDF.js, which `pdfTool` hands over the same way the first time the card opens one; without it a
   * PDF is no figure.
   */
  figure?: { tool: string; pdfTool?: string };
  /** Open the row of a result that holds only one, rather than list it. */
  openSingle?: boolean;
  empty: string;
}

const STEP = 5;
const FETCH = 20;
/** The largest figure a card reads: it all passes through the host, a piece at a time. */
const FIGURE_MAX = 10 * 1024 * 1024;

/**
 * A Galaxy's address as a card shows it: the host, and any path the Galaxy is served under.
 * Nothing for an address that is not a URL, which a card then leaves out.
 */
export function galaxyLabel(baseUrl: string | undefined): string | undefined {
  try {
    const url = new URL(baseUrl ?? "");
    return url.host + url.pathname.replace(/\/+$/, "");
  } catch {
    return undefined;
  }
}

/**
 * The page for one card. `galaxy` names the Galaxy it shows, under its title, and `address` is
 * that Galaxy's address, which an opened row's page is under. With several Galaxies each is
 * given for each server name, and the card uses the one its result came from.
 */
export function cardPage(card: CardSpec, galaxy?: string | Record<string, string>, address?: string | Record<string, string>): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${card.title}</title>
<style>
  /* Quiet and neutral: colour only for a state. */
  :root {
    color-scheme: light dark;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", "Helvetica Neue", sans-serif;
    --text: light-dark(#1d1d1f, #f5f5f7);
    --secondary: light-dark(#6e6e73, #a1a1a6);
    --surface: light-dark(rgba(255, 255, 255, .94), rgba(28, 28, 30, .96));
    --row: light-dark(rgba(0, 0, 0, .025), rgba(255, 255, 255, .045));
    --hover: light-dark(rgba(0, 0, 0, .04), rgba(255, 255, 255, .06));
    --line: light-dark(rgba(0, 0, 0, .08), rgba(255, 255, 255, .11));
    --strong: light-dark(rgba(0, 0, 0, .16), rgba(255, 255, 255, .2));
    --good: light-dark(#248a3d, #30d158);
    --busy: light-dark(#9a6700, #ffd60a);
    --bad: light-dark(#d70015, #ff453a);
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 6px; color: var(--text); background: transparent; }
  p { margin: 0; }
  .card { padding: 14px; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); box-shadow: 0 1px 2px light-dark(rgba(0, 0, 0, .04), rgba(0, 0, 0, .3)); overflow: hidden; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .mark { flex: none; display: grid; place-items: center; width: 34px; height: 34px; border: 1px solid var(--line); border-radius: 10px; background: #fff; }
  .mark svg { display: block; width: 26px; height: auto; }
  .heading { display: grid; min-width: 0; }
  .title { font-size: 1.02rem; font-weight: 600; letter-spacing: -.025em; line-height: 1.25; overflow-wrap: anywhere; }
  .origin { margin-top: 1px; color: var(--secondary); font-size: .76rem; overflow-wrap: anywhere; }
  .header-actions { display: flex; flex: none; align-items: center; gap: 8px; }
  .status, .message { margin-top: 10px; color: var(--secondary); font-size: .82rem; line-height: 1.4; overflow-wrap: anywhere; }
  .note { margin-top: 10px; padding: 8px 10px; border-radius: 8px; background: var(--row); font-size: .82rem; line-height: 1.4; }
  .note b { margin-right: 8px; font-weight: 600; }
  ul { margin: 10px 0 0; padding: 0; border-top: 1px solid var(--line); list-style: none; }
  li { min-width: 0; border-bottom: 1px solid var(--line); }
  .row { display: flex; align-items: center; gap: 12px; width: 100%; min-width: 0; padding: 7px 4px; border: 0; border-radius: 8px; background: transparent; color: inherit; font: inherit; text-align: left; }
  button.row { cursor: pointer; }
  button.row:hover { background: var(--hover); }
  .kind { flex: none; display: grid; place-items: center; width: 32px; height: 32px; border-radius: 8px; background: var(--row); color: var(--secondary); font: 600 .6rem/1 ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .02em; }
  .name { flex: 1; min-width: 0; overflow: hidden; font-size: .92rem; font-weight: 550; letter-spacing: -.012em; line-height: 1.3; text-overflow: ellipsis; white-space: nowrap; }
  .hid { margin-right: 6px; color: var(--secondary); font-weight: 400; font-variant-numeric: tabular-nums; }
  .meta { display: block; margin-top: 1px; overflow: hidden; color: var(--secondary); font-size: .75rem; font-weight: 400; letter-spacing: 0; text-overflow: ellipsis; }
  .side { flex: none; display: grid; gap: 1px; color: var(--secondary); font-size: .72rem; line-height: 1.25; text-align: right; overflow-wrap: anywhere; }
  .state { font-size: .76rem; font-weight: 500; }
  /* A state in the colour Galaxy's history panel gives it: done, at work, failed. Waiting stays plain. */
  .state.ok { color: var(--good); }
  .state.running, .state.setting_metadata, .state.upload { color: var(--busy); }
  .state.error, .state.failed, .state.failed_metadata, .state.discarded { color: var(--bad); }
  p.error { margin-top: 10px; color: var(--bad); font-size: .82rem; line-height: 1.4; overflow-wrap: anywhere; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .actions.paging { justify-content: center; }
  button.link { min-height: 28px; padding: 3px 10px; border: 1px solid var(--strong); border-radius: 8px; background: var(--surface); color: var(--text); font: inherit; font-size: .78rem; font-weight: 500; cursor: pointer; }
  button.link:hover:not(:disabled) { background: var(--hover); }
  button.link:disabled { color: var(--secondary); background: var(--row); cursor: default; }
  button:focus-visible { outline: 2px solid var(--text); outline-offset: 2px; }
  .opened { display: block; margin-top: 10px; font-size: .92rem; font-weight: 550; }
  dl { display: grid; grid-template-columns: 7em minmax(0, 1fr); gap: 4px 12px; margin: 10px 0 0; font-size: .86rem; }
  dt { color: var(--secondary); }
  dd { margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
  /* An opened row's content: its own box, scrolled within the card. */
  .content { max-height: 360px; margin: 10px 0 0; padding: 8px 10px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--row); font-size: .78rem; line-height: 1.4; }
  pre.content { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre; }
  /* A figure on white, as it was made to be read, whatever the theme. Zoomed, it scrolls in its box. */
  .figure { display: grid; place-items: center; margin-top: 10px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
  .figure:empty, .message:empty { display: none; }
  .figure > * { display: block; max-width: 100%; max-height: 560px; }
  .fullscreen .figure > * { max-height: max(560px, calc(100vh - 260px)); }
  .figure.zoomed { max-height: 560px; place-items: start; }
  .fullscreen .figure.zoomed { max-height: max(560px, calc(100vh - 260px)); }
  .figure.zoomed > * { width: 200%; max-width: var(--most, none); max-height: none; }
  .pages { display: flex; align-items: center; justify-content: center; gap: 8px; margin-top: 8px; color: var(--secondary); font-size: .78rem; font-variant-numeric: tabular-nums; }
  /* In a narrow frame the header's buttons drop under the title, and a row's end keeps each line whole. */
  @media (max-width: 520px) {
    body { padding: 4px; }
    .card { padding: 12px; border-radius: 14px; }
    header { flex-wrap: wrap; gap: 8px; }
    .row { align-items: flex-start; }
    .side span { white-space: nowrap; }
  }
</style>
</head>
<body>
<main class="card" id="card"></main>
<script>
  const STEP = ${STEP};
  const FIGURE_MAX = ${FIGURE_MAX};
  const PDF = "application/pdf";
  // How large a page is drawn: sharp on a phone's screen and when zoomed, a long one too.
  const PDF_PIXELS = 4_000_000;
  const PDF_SIDE = 8000;
  const FETCH = ${FETCH};
  const PAGE_TOOL = ${JSON.stringify(card.pageTool ?? null)};
  const OPEN_TOOL = ${JSON.stringify(card.openTool ?? null)};
  const KEEP = ${JSON.stringify(card.keep)};
  const TITLE = ${JSON.stringify(card.title)};
  const GALAXY = ${JSON.stringify(typeof galaxy === "string" ? galaxy : null)};
  // Maps, so a server named like an object's own property (constructor, say) finds nothing it was not given.
  const ORIGINS = new Map(Object.entries(${JSON.stringify(typeof galaxy === "object" ? galaxy : {})}));
  const ADDRESS = ${JSON.stringify(typeof address === "string" ? address : null)};
  const ADDRESSES = new Map(Object.entries(${JSON.stringify(typeof address === "object" ? address : {})}));
  const EMPTY = ${JSON.stringify(card.empty)};
  const CONTENT_TOOL = ${JSON.stringify(card.content?.tool ?? null)};
  const FIGURE_TOOL = ${JSON.stringify(card.figure?.tool ?? null)};
  const PDF_TOOL = ${JSON.stringify(card.figure?.pdfTool ?? null)};
  const OPEN_SINGLE = ${JSON.stringify(card.openSingle === true)};
  const read = ${card.read};
  const rowOf = ${card.row};
  const showContent = ${card.content?.show ?? "null"};
  const root = document.getElementById("card");
  const pending = new Map();
  let nextId = 1;
  let canCallTools = false;
  let canOpenLinks = false;
  let displayModes = [];
  let displayMode = "inline";
  // What the card holds and shows. Showing fewer rows never forgets rows or moves the cursor.
  const kept = {};
  let opening = {}; // the opening call's arguments, for Retry
  let view = null; // { items, total, nextOffset, scope, caption, title } once a result arrives
  let shown = STEP;
  let collapsed = false;
  let opened = null; // index of the row whose detail is open
  let content = null; // the open row's content: { loading }, { nodes } or { error }
  let reading = 0; // counts content reads, so a reply for a row the user has left is dropped
  let loading = false;
  let failure = null;
  let rowUnopened = null; // the address of the open row's page, when the host did not open it
  let origin = GALAXY;
  let galaxyAddress = ADDRESS;

  function post(message) {
    window.parent.postMessage(message, "*");
  }

  /** A request that "asks" is one the host may put to the user first, so it waits as long as they take. */
  function request(method, params, asks = false) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = asks ? undefined : setTimeout(() => {
        pending.delete(id);
        reject(new Error("The host did not answer."));
      }, 30000);
      pending.set(id, { resolve, reject, timer });
      post({ jsonrpc: "2.0", id, method, params });
    });
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window.parent) return;
    const message = event.data;
    if (message?.jsonrpc !== "2.0") return;
    if (message.method === undefined && pending.has(message.id)) {
      const { resolve, reject, timer } = pending.get(message.id);
      pending.delete(message.id);
      clearTimeout(timer);
      if (message.error) reject(new Error(message.error.message || "The host refused the request."));
      else resolve(message.result);
    } else if (message.method === "ui/notifications/tool-input") {
      const args = message.params?.arguments ?? {};
      opening = args;
      for (const key of KEEP) if (args[key] !== undefined) kept[key] = args[key];
    } else if (message.method === "ui/notifications/tool-result") {
      show(message.params);
    } else if (message.method === "ui/resource-teardown") {
      post({ jsonrpc: "2.0", id: message.id, result: {} });
    } else if (message.method === "ui/notifications/host-context-changed") {
      applyHost(message.params);
      render();
    }
  });

  /** A tool result's envelope: the JSON text this server answers with. */
  function envelope(result) {
    if (result?.isError) throw new Error(result.content?.[0]?.text || "Galaxy returned an error.");
    const text = result?.content?.find((block) => block.type === "text")?.text;
    try {
      return JSON.parse(text);
    } catch {
      // A host can hand over its own note in place of a result it found too large to pass on.
      throw new Error(text ? text.slice(0, 300) : "The result did not reach the card.");
    }
  }

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (key === "aria") for (const [name, v] of Object.entries(value)) node.setAttribute("aria-" + name, v);
      else node[key] = value;
    }
    node.append(...children.filter((child) => child !== null && child !== undefined && child !== false));
    return node;
  }

  /** Galaxy writes UTC times without a zone. */
  function parseTime(value) {
    if (!value) return null;
    const time = new Date(/[zZ]|[+-]\\d\\d:?\\d\\d$/.test(value) ? value : value + "Z");
    return Number.isNaN(time.getTime()) ? null : time;
  }

  function galaxyTime(value) {
    return parseTime(value)?.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) ?? "";
  }

  /** The day alone, for a row. */
  function galaxyDate(value) {
    return parseTime(value)?.toLocaleDateString(undefined, { dateStyle: "medium" }) ?? "";
  }

  function bytes(value) {
    if (typeof value !== "number") return "";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let n = value;
    let unit = 0;
    while (n >= 1024 && unit < units.length - 1) { n /= 1024; unit++; }
    return (unit === 0 ? n : n.toFixed(1)) + " " + units[unit];
  }

  /** The tile for a dataset: its datatype in a few letters, without what follows a sequence format. */
  function kindOf(extension) {
    const format = String(extension || "").toLowerCase();
    if (/^fast[aq]/.test(format)) return format.slice(0, 5).toUpperCase();
    // Five letters at most: the 32px tile has room for no more.
    return format === "tabular" ? "TABLE" : format.slice(0, 5).toUpperCase() || "DATA";
  }

  /**
   * Galaxy's mark, drawn here because the page carries no image: two bars and a third that fades
   * out, as in the project's own logo (galaxyLogo.duotone.svg in galaxyproject/galaxy).
   */
  function mark() {
    const shape = (tag, attributes) => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
      return node;
    };
    const bar = (x, y, width, fill, opacity = 1) => shape("rect", { x, y, width, height: 145, rx: 12, fill, opacity });
    const svg = shape("svg", { viewBox: "0 0 591 469", "aria-hidden": "true" });
    svg.append(
      bar(0, 0, 512, "#58585a"), bar(0, 162, 418, "#58585a"), bar(187, 324, 190, "#d1be04"),
      ...[0.75, 0.55, 0.38, 0.24, 0.12].map((opacity, step) => bar(365 + step * 44, 324, 50, "#d1be04", opacity)),
    );
    return el("span", { className: "mark" }, svg);
  }

  function counts() {
    if (!view) return "";
    const held = view.items.length;
    const total = typeof view.total === "number" ? view.total : view.nextOffset === null ? held : held + "+";
    return "Showing " + Math.min(shown, held) + " of " + total;
  }

  /**
   * With several Galaxies a result names the one that answered. Every later call the card makes
   * names it too, so paging or a retry never reaches another Galaxy.
   */
  function follow(answer) {
    if (typeof answer?.server !== "string") return answer;
    kept.server = answer.server;
    opening = { ...opening, server: answer.server };
    origin = ORIGINS.get(answer.server) ?? answer.server;
    galaxyAddress = ADDRESSES.get(answer.server) ?? null;
    return answer;
  }

  function show(result) {
    try {
      view = read(follow(envelope(result)), kept);
      failure = null;
      shown = Math.min(STEP, view.items.length);
    } catch (error) {
      view = null;
      failure = error.message;
    }
    closeRow();
    if (OPEN_SINGLE && view?.items.length === 1 && rowOf(view.items[0]).detail) return openRow(0);
    render();
  }

  function openRow(index) {
    opened = index;
    content = null;
    reading++;
    render();
    readContent();
  }

  function closeRow() {
    opened = null;
    rowUnopened = null;
    content?.close?.();
    content = null;
    reading++;
  }

  /** Reads what the open row holds, where the card has a read for it and the host relays calls. */
  async function readContent() {
    const row = rowOf(view.items[opened]);
    const args = row.content;
    const figure = figureOf(row);
    if (figure && canCallTools) return readFigure(figure);
    if (!CONTENT_TOOL || !args || !canCallTools) return;
    const ticket = ++reading;
    content = { loading: true };
    render();
    // The Galaxy the card's result came from, as paging does.
    const call = { name: CONTENT_TOOL, arguments: kept.server === undefined ? args : { ...args, server: kept.server } };
    let reply;
    try {
      reply = await request("tools/call", call);
    } catch (error) {
      reply = error;
    }
    // The user has gone back, or opened another row, since this was asked for: nothing to draw.
    if (ticket !== reading) return;
    try {
      if (reply instanceof Error) throw reply;
      const answer = envelope(reply);
      // With several Galaxies an answer names the one that gave it, which must be the card's.
      if (answer?.server !== kept.server) throw new Error("The answer came from another Galaxy.");
      content = { nodes: showContent(answer.data, args) };
    } catch (error) {
      content = { error: error.message };
    }
    render();
  }

  /** The figure this card can draw for a row, if any. */
  function figureOf({ figure }) {
    return FIGURE_TOOL && figure && (PDF_TOOL || figure.type !== PDF) ? figure : undefined;
  }

  /** Reads the open row's figure whole and draws it. */
  async function readFigure(figure) {
    const ticket = ++reading;
    const current = () => ticket === reading;
    // The text alone: drawing the card again would take a button away under the user's pointer.
    const loading = el("p", { className: "message" }, "Loading content\u2026");
    const progress = (share) => { loading.textContent = share === undefined ? "Too many requests at once. Going on shortly\u2026" : share < 1 ? "Loading\u2026 " + Math.round(share * 100) + "%" : "Loading content\u2026"; };
    content = { nodes: [loading] };
    render();
    try {
      checkSize(figure.size);
      const pdf = figure.type === PDF;
      const { dataset_id, extension } = figure;
      const [data] = await Promise.all([readBytes(FIGURE_TOOL, { dataset_id, extension }, current, progress), pdf ? loadPdfLibrary(progress) : null]);
      if (!current()) return;
      const drawn = pdf ? await pdfFigure(data) : { nodes: await imageFigure(data, figure.type) };
      if (!current()) return drawn.close?.();
      content = drawn;
    } catch (error) {
      if (!current()) return;
      // Whatever is still being read, or waits to be, is of no use now.
      reading++;
      content = error.final ? { nodes: [el("p", { className: "message" }, error.message)] } : { error: error.message };
    }
    render();
  }

  /** What reading the file again would not change, so there is no Retry beside it. */
  const final = (message) => Object.assign(new Error(message), { final: true });

  function checkSize(size) {
    if (size === 0) throw final("The dataset is empty.");
    if (size > FIGURE_MAX) throw final("This file is " + bytes(size) + ", too large to show here.");
  }

  /** One file through a tool that answers a piece at a time: the first piece says how long it is. */
  async function readBytes(tool, args, current = () => true, progress = () => {}) {
    // The library is this server's own; a figure is on the Galaxy the card's result came from.
    const server = tool === PDF_TOOL ? undefined : kept.server;
    let limited = false;
    // A host or a Galaxy may allow only so many calls at a time, which a few large figures reach.
    // The read then waits, a little longer each time, and goes on with one call at a time.
    const piece = async (offset) => {
      for (let wait = 2000; ; wait *= 2) {
        try {
          return await askFor(offset);
        } catch (error) {
          if (!/\\b429\\b|too many requests|rate limit/i.test(error.message) || wait > 32000) throw error;
          limited = true;
          progress();
          // Not all at the same moment, where several cards wait.
          await new Promise((resolve) => setTimeout(resolve, wait * (1 + Math.random() / 2)));
          if (!current()) throw error;
        }
      }
    };
    const askFor = async (offset) => {
      const call = { name: tool, arguments: { ...args, offset, ...(server !== undefined && { server }) } };
      const result = await request("tools/call", call);
      if (result?.isError) throw new Error(result.content?.[0]?.text || "Galaxy returned an error.");
      const answer = result?.structuredContent;
      if (typeof answer?.bytes !== "string" || typeof answer.total !== "number") throw new Error("The file did not reach the card.");
      if (answer.server !== server) throw new Error("The answer came from another Galaxy.");
      return { total: answer.total, data: Uint8Array.from(atob(answer.bytes), (c) => c.charCodeAt(0)) };
    };
    const first = await piece(0);
    checkSize(first.total);
    const size = first.data.length;
    if (size === 0 || size > first.total) throw new Error("Part of the file is missing.");
    const whole = new Uint8Array(first.total);
    whole.set(first.data);
    let next = size;
    let held = size;
    // A few at once: each waits on the host, the server and Galaxy in turn.
    await Promise.all(Array.from({ length: 4 }, async (_, lane) => {
      while (next < whole.length && current() && !(limited && lane > 0)) {
        const offset = next;
        next += size;
        // One piece that fails ends the read, so the others ask for no more.
        const { data } = await piece(offset).catch((error) => { next = whole.length; throw error; });
        if (data.length !== Math.min(size, whole.length - offset)) throw new Error("Part of the file is missing.");
        whole.set(data, offset);
        held += data.length;
        progress(held / whole.length);
      }
    }));
    return whole;
  }

  /** The figure in its box, and the button that enlarges it. */
  function figureBox(node) {
    const box = el("div", { className: "figure", tabIndex: 0, onscroll: () => { box.scrolled = [box.scrollTop, box.scrollLeft]; } }, node);
    const zoom = el("button", { type: "button", className: "link", onclick: () => {
      const zoomed = box.className === "figure";
      box.className = zoomed ? "figure zoomed" : "figure";
      zoom.textContent = zoomed ? "Zoom out" : "Zoom in";
    } }, "Zoom in");
    return { box, zoom };
  }

  async function imageFigure(data, type) {
    let text = "";
    for (let at = 0; at < data.length; at += 32768) text += String.fromCharCode(...data.subarray(at, at + 32768));
    // As an image an SVG runs no script and loads nothing.
    const image = el("img", { alt: rowOf(view.items[opened]).name, src: "data:" + type + ";base64," + btoa(text) });
    await image.decode().catch(() => { throw final("This image could not be shown."); });
    // Zoomed, up to twice its own size; an SVG has no size it is best at.
    if (type !== "image/svg+xml") image.style.setProperty("--most", 2 * image.naturalWidth + "px");
    const { box, zoom } = figureBox(image);
    return [box, el("div", { className: "pages" }, zoom)];
  }

  /**
   * PDF.js, run as an inline script: the page's own scripts are inline too, so a host that shows
   * the card allows it. Its worker runs in the page, because a frame may not start one.
   */
  let pdfLibrary = null;
  let libraryWaits = null; // tells the row now open, which may have joined a load another began
  function loadPdfLibrary(progress) {
    if (progress) libraryWaits = progress;
    pdfLibrary ??= (async () => {
      const packed = await readBytes(PDF_TOOL, {}, undefined, (share) => { if (share === undefined) libraryWaits(); });
      const { scripts, fonts } = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
      for (const script of scripts) document.head.append(el("script", { type: "module", textContent: script }));
      for (let waited = 0; !(globalThis.pdfjsLib && globalThis.pdfjsWorker); waited += 50) {
        if (waited > 10000) throw new Error("This host does not let the card draw a PDF.");
        await new Promise((resolve) => setTimeout(resolve, 50));
      }
      return fonts;
    })().catch((error) => { pdfLibrary = null; throw error; });
    return pdfLibrary;
  }

  async function pdfFigure(data) {
    // Taken now: by the time they are used the user may have gone back.
    const { name } = rowOf(view.items[opened]);
    const elsewhere = inGalaxy();
    const fonts = await loadPdfLibrary();
    let missing = false;
    const task = pdfjsLib.getDocument({
      data,
      // What a PDF needs beside itself PDF.js asks for here. Two symbol fonts come with it, and it
      // finds a stand-in for any other font. Its image decoders and Asian character maps are not
      // carried, since a frame may not run the decoders, and without them it draws the rest and
      // says nothing.
      BinaryDataFactory: class {
        async fetch({ filename }) {
          if (Object.hasOwn(fonts, filename)) return Uint8Array.from(atob(fonts[filename]), (c) => c.charCodeAt(0));
          if (!/\\.(pfb|ttf)$/.test(filename)) missing = true;
          throw new Error("Not carried: " + filename);
        }
      },
      // Only that these are given matters: PDF.js then asks above.
      standardFontDataUrl: "carried/",
      cMapUrl: "carried/",
      wasmUrl: "carried/",
      useWorkerFetch: false,
    });
    const file = await task.promise.catch((error) => {
      void task.destroy();
      throw final(error.name === "PasswordException" ? "This PDF needs a password." + elsewhere : "This PDF could not be opened: " + error.message);
    });
    const { box, zoom } = figureBox(el("canvas"));
    const place = el("span");
    const note = el("p", { className: "message" });
    let at = 1;
    const turn = async (to) => {
      previous.disabled = next.disabled = true;
      at = to;
      let drawn = null;
      try {
        const page = await file.getPage(at);
        const { width, height } = page.getViewport({ scale: 1 });
        const viewport = page.getViewport({ scale: Math.min(Math.sqrt(PDF_PIXELS / (width * height)), PDF_SIDE / Math.max(width, height)) });
        const canvas = el("canvas", { width: Math.ceil(viewport.width), height: Math.ceil(viewport.height), role: "img", aria: { label: name + ", page " + at } });
        await page.render({ canvas, viewport }).promise;
        page.cleanup();
        drawn = canvas;
      } catch {
        // Said below. The other pages may still be fine.
      }
      box.replaceChildren(...(drawn ? [drawn] : []));
      place.textContent = "Page " + at + " of " + file.numPages;
      note.textContent = !drawn ? "This page could not be drawn." + elsewhere : missing ? "Parts of this PDF could not be drawn here." + elsewhere : "";
      previous.disabled = at === 1;
      next.disabled = at === file.numPages;
    };
    const turner = (label, step) => el("button", { type: "button", className: "link", onclick: () => turn(at + step) }, label);
    const previous = turner("Previous", -1);
    const next = turner("Next", 1);
    await turn(1);
    const nodes = [box, el("div", { className: "pages" }, ...(file.numPages > 1 ? [previous, place, next] : []), zoom), note];
    return { nodes, close: () => { void task.destroy(); } };
  }

  async function reopen() {
    loading = true;
    render();
    try {
      show(await request("tools/call", { name: OPEN_TOOL, arguments: opening }));
    } catch (error) {
      failure = error.message;
    } finally {
      loading = false;
      render();
    }
  }

  async function showMore() {
    if (shown < view.items.length) {
      shown = Math.min(view.items.length, shown + STEP);
      return render();
    }
    if (!PAGE_TOOL || view.nextOffset === null || !canCallTools) return;
    loading = true;
    failure = null;
    render();
    try {
      const page = read(envelope(await request("tools/call", {
        name: PAGE_TOOL,
        arguments: { ...kept, limit: FETCH, offset: view.nextOffset },
      })), kept);
      view.items.push(...page.items);
      view.nextOffset = page.nextOffset;
      if (typeof page.total === "number") view.total = page.total;
      shown = Math.min(view.items.length, shown + STEP);
    } catch (error) {
      failure = error.message;
    } finally {
      loading = false;
      render();
    }
  }

  async function toggleFullscreen() {
    try {
      const result = await request("ui/request-display-mode", { mode: displayMode === "fullscreen" ? "inline" : "fullscreen" });
      if (result?.mode) displayMode = result.mode;
    } catch {
      // The host keeps its current mode; nothing to undo.
    }
    render();
  }

  function render() {
    root.className = displayMode === "fullscreen" ? "card fullscreen" : "card";
    const header = el("header", {},
      el("div", { className: "brand" },
        mark(),
        el("div", { className: "heading" },
          el("span", { className: "title" }, view?.title || TITLE),
          origin ? el("span", { className: "origin" }, origin) : null,
        ),
      ),
      el("div", { className: "header-actions" },
        displayModes.includes("fullscreen")
          ? el("button", { type: "button", className: "link", onclick: toggleFullscreen }, displayMode === "fullscreen" ? "Exit full screen" : "Full screen")
          : null,
        el("button", { type: "button", className: "link", aria: { expanded: String(!collapsed) }, onclick: () => { collapsed = !collapsed; render(); } }, collapsed ? "Expand" : "Collapse"),
      ),
    );
    // What is shown, and how much of it: kept when the card is collapsed.
    const status = el("p", { className: "status" },
      view ? [view.scope, counts()].filter(Boolean).join(" \\u00b7 ") : failure ? "Could not load" : "Waiting for Galaxy\\u2026");
    if (collapsed) return root.replaceChildren(header, status);
    root.replaceChildren(header, status, ...(opened === null ? list() : detail()).filter(Boolean));
    // An opened row's content is the same nodes on every render, put back where they were scrolled.
    for (const node of content?.nodes ?? []) if (node?.scrolled) [node.scrollTop, node.scrollLeft] = node.scrolled;
  }

  function list() {
    if (!view) {
      if (!failure) return [];
      const retry = OPEN_TOOL && canCallTools;
      return [
        el("p", { className: "error" }, failure),
        retry ? el("div", { className: "actions" }, el("button", { type: "button", className: "link", disabled: loading, onclick: reopen }, loading ? "Loading\\u2026" : "Retry")) : null,
      ];
    }
    const rows = view.items.slice(0, shown).map((item, index) => {
      const row = rowOf(item);
      const meta = row.meta.filter(Boolean).join(" \\u00b7 ");
      const content = [
        row.kind ? el("span", { className: "kind", aria: { hidden: "true" } }, row.kind) : null,
        el("span", { className: "name" }, numbered(row), row.name, meta ? el("span", { className: "meta" }, meta) : null),
        el("span", { className: "side" },
          row.state ? el("span", { className: "state " + row.state }, row.state) : null,
          ...(row.side || []).filter(Boolean).map((line) => el("span", {}, line)),
        ),
      ];
      return el("li", {}, row.detail
        ? el("button", { type: "button", className: "row", onclick: () => openRow(index) }, ...content)
        : el("div", { className: "row" }, ...content));
    });
    const more = shown < view.items.length || (PAGE_TOOL && view.nextOffset !== null && canCallTools);
    const actions = [
      shown > STEP ? el("button", { type: "button", className: "link", onclick: () => { shown = Math.max(STEP, shown - STEP); render(); } }, "Show less") : null,
      more || failure ? el("button", { type: "button", className: "link", disabled: loading, onclick: showMore }, loading ? "Loading\\u2026" : failure ? "Retry" : "Show more") : null,
    ].filter(Boolean);
    return [
      assistantNote(),
      rows.length ? el("ul", {}, ...rows) : el("p", { className: "message" }, EMPTY),
      failure ? el("p", { className: "error" }, failure) : null,
      actions.length ? el("div", { className: "actions paging" }, ...actions) : null,
    ];
  }

  /** The assistant's caption, over the list and over a row opened from it alike. */
  function assistantNote() {
    return view.caption ? el("p", { className: "note" }, el("b", {}, "Assistant note"), view.caption) : null;
  }

  /** An item's number in its history, before its name, as Galaxy lists it. */
  function numbered(row) {
    return typeof row.number === "number" ? el("span", { className: "hid" }, row.number + ":") : null;
  }

  /** The address of a row's page in Galaxy, where the card links to it. */
  const pageOf = (row) => (row.page && galaxyAddress && canOpenLinks ? galaxyAddress + row.page : null);
  /** Points only to a link the card shows. */
  const inGalaxy = () => (pageOf(rowOf(view.items[opened])) ? " Open it in Galaxy to see it." : "");

  function detail() {
    const row = rowOf(view.items[opened]);
    const figure = figureOf(row);
    const page = pageOf(row);
    return [
      assistantNote(),
      el("div", { className: "actions" },
        el("button", { type: "button", className: "link", onclick: () => { closeRow(); render(); } }, "Back"),
        page ? el("button", { type: "button", className: "link", onclick: () => { openLink(page); } }, "Open in Galaxy") : null,
      ),
      rowUnopened ? el("p", { className: "message" }, "The link was not opened. The address is " + rowUnopened) : null,
      el("b", { className: "opened" }, numbered(row), row.name),
      // A figure is what the row was opened for, so it goes above the detail; text goes under it.
      ...(figure ? contentOf() : []),
      el("dl", {}, ...row.detail.filter(([, value]) => value !== "" && value !== undefined && value !== null).flatMap(([label, value]) => [el("dt", {}, label), el("dd", {}, String(value))])),
      row.elsewhere ? el("p", { className: "message" }, row.elsewhere + inGalaxy()) : null,
      ...(figure ? [] : contentOf()),
    ];
  }

  /** Asks the host to open the row's page. When it does not, the row shows the address. */
  async function openLink(url) {
    const row = opened;
    const was = view;
    rowUnopened = null;
    render();
    const answer = await request("ui/open-link", { url }, true).catch(() => ({ isError: true }));
    if (answer?.isError && view === was && opened === row) rowUnopened = url;
    render();
  }

  function contentOf() {
    if (!content) return [];
    if (content.loading) return [el("p", { className: "message" }, "Loading content\u2026")];
    if (content.error !== undefined) {
      return [
        el("p", { className: "error" }, content.error),
        el("div", { className: "actions" }, el("button", { type: "button", className: "link", onclick: readContent }, "Retry")),
      ];
    }
    return content.nodes;
  }

  /** Text as it is, in a box of its own that scrolls, and keeps where it was scrolled to for the next render. */
  function textBlock(text) {
    const box = el("pre", { className: "content", tabIndex: 0, onscroll: () => { box.scrolled = [box.scrollTop, box.scrollLeft]; } }, text);
    return box;
  }

  function applyHost(context) {
    if (!context) return;
    if (Array.isArray(context.availableDisplayModes)) displayModes = context.availableDisplayModes;
    if (context.displayMode) displayMode = context.displayMode;
    if (context.theme === "light" || context.theme === "dark") document.documentElement.style.colorScheme = context.theme;
  }

  render();
  request("ui/initialize", {
    appInfo: { name: TITLE, version: "1" },
    appCapabilities: { availableDisplayModes: ["inline", "fullscreen"] },
    protocolVersion: "2026-01-26",
  }).then((result) => {
    canCallTools = Boolean(result?.hostCapabilities?.serverTools);
    canOpenLinks = Boolean(result?.hostCapabilities?.openLinks);
    applyHost(result?.hostContext);
    render();
    post({ jsonrpc: "2.0", method: "ui/notifications/initialized", params: {} });
    // Sizes are reported once the host has the card, starting now; collapsing shrinks it.
    new ResizeObserver(() => {
      post({ jsonrpc: "2.0", method: "ui/notifications/size-changed", params: { height: Math.ceil(document.documentElement.getBoundingClientRect().height) } });
    }).observe(document.documentElement);
  }, (error) => {
    failure = error.message;
    render();
  });
</script>
</body>
</html>
`;
}

/** Serve a card's page. A tool shows it by naming its URI in `_meta.ui.resourceUri`. */
export function registerCard(
  server: McpServer,
  name: string,
  card: CardSpec,
  galaxy?: string | Record<string, string>,
  address?: string | Record<string, string>,
): void {
  const html = cardPage(card, galaxy, address);
  const meta = { ui: { prefersBorder: false } };
  server.registerResource(name, card.uri, { title: card.title, mimeType: MIME_TYPE, _meta: meta }, (uri) => ({
    contents: [{ uri: uri.href, mimeType: MIME_TYPE, text: html, _meta: meta }],
  }));
}
