/**
 * The page behind each MCP Apps card: a compact list the user can page, collapse and open.
 *
 * The host renders the page in a sandboxed frame when a `show_*` tool returns, and hands it that
 * tool's arguments and result. The card never talks to Galaxy and holds no credential: "Show
 * more" first reveals rows it already has, then asks the host to call the card's read tool for
 * the next page (from the result's `next_offset`, with the arguments the card was opened with).
 * Opening a row asks the host the same way for what the row holds, where the card has a read
 * for it. The page has no external scripts, styles or images.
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
   * holds that the card leaves to Galaxy, such as an HTML report; the opened row adds where to see it.
   */
  row: string;
  /**
   * What an opened row shows under its detail. `tool` is called with the row's `content` when the
   * row opens, and `show`, page-side `(data, args) => [Node]`, draws that result's `data` for those
   * arguments, throwing to report a reply it cannot show. Without it, or for a row without
   * `content`, the detail is all there is.
   */
  content?: { tool: string; show: string };
  /** Open the row of a result that holds only one, rather than list it. */
  openSingle?: boolean;
  empty: string;
}

const STEP = 5;
const FETCH = 20;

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
  .status, .message { margin-top: 10px; color: var(--secondary); font-size: .82rem; line-height: 1.4; }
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
  p.error { margin-top: 10px; color: var(--bad); font-size: .82rem; line-height: 1.4; }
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
  /* A report's copy, in the card's own type: none of the report's styles come with it. */
  /* Set off by a rule at its left rather than a box, under its label. */
  .report { max-height: 480px; margin-top: 4px; padding: 0 0 0 10px; border: 0; border-left: 2px solid var(--strong); border-radius: 0; background: none; font-size: .82rem; overflow-wrap: anywhere; }
  .report :is(h1, h2, h3, h4, h5, h6) { margin: 10px 0 4px; font-size: .92rem; }
  .report :is(p, pre, blockquote, table) { margin: 6px 0; }
  .report dl { display: block; margin: 6px 0; font-size: inherit; }
  .report ul, .report ol { margin: 6px 0; padding-left: 1.4em; border-top: 0; list-style: revert; }
  .report li { border-bottom: 0; }
  .report table { border-collapse: collapse; }
  .report th, .report td { padding: 2px 6px; border: 1px solid var(--line); text-align: left; vertical-align: top; }
  .label { margin: 12px 0 0; color: var(--secondary); font-size: .72rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; }
  .report img { display: block; max-width: 100%; height: auto; margin: 6px 0; }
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
  let origin = GALAXY;
  let galaxyAddress = ADDRESS;

  function post(message) {
    window.parent.postMessage(message, "*");
  }

  function request(method, params) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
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
    content = null;
    reading++;
  }

  /** Reads what the open row holds, where the card has a read for it and the host relays calls. */
  async function readContent() {
    const args = rowOf(view.items[opened]).content;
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

  function detail() {
    const row = rowOf(view.items[opened]);
    const page = row.page && galaxyAddress && canOpenLinks ? galaxyAddress + row.page : null;
    return [
      assistantNote(),
      el("div", { className: "actions" },
        el("button", { type: "button", className: "link", onclick: () => { closeRow(); render(); } }, "Back"),
        page ? el("button", { type: "button", className: "link", onclick: () => openLink(page) }, "Open in Galaxy") : null,
      ),
      el("b", { className: "opened" }, numbered(row), row.name),
      el("dl", {}, ...row.detail.filter(([, value]) => value !== "" && value !== undefined && value !== null).flatMap(([label, value]) => [el("dt", {}, label), el("dd", {}, String(value))])),
      // Pointing only to a link the card shows.
      row.elsewhere ? el("p", { className: "message" }, row.elsewhere + (page ? " Open it in Galaxy to see it." : " Ask the assistant to read it.")) : null,
      ...contentOf(),
    ];
  }

  function openLink(url) {
    // The host may ask the user first; when they say no there is nothing to undo.
    request("ui/open-link", { url }).catch(() => {});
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

  /** A box of its own that scrolls, and keeps where it was scrolled to for the next render. */
  function scrollBox(tag, className, ...children) {
    const box = el(tag, { className, tabIndex: 0, onscroll: () => { box.scrolled = [box.scrollTop, box.scrollLeft]; } }, ...children);
    return box;
  }

  /** Text as it is, in a box of its own that scrolls. */
  function textBlock(text) {
    return scrollBox("pre", "content", text);
  }

  // What a static copy of an HTML report keeps: these tags, rebuilt here, with their text.
  const KEPT_TAGS = new Set("div span p h1 h2 h3 h4 h5 h6 table caption thead tbody tfoot tr th td ul ol li dl dt dd strong b em i u s sub sup small pre code blockquote br hr".split(" "));
  // What it drops whole, with everything inside. Any other tag goes, and its content stays.
  const DROPPED_TAGS = new Set("script style noscript template iframe object embed form input button textarea select svg math canvas audio video".split(" "));
  // An image the report carries itself. SVG can hold script, so it is not one of them.
  const IMAGE = /^data:image\\/(?:png|gif|jpeg|webp);base64,[a-z0-9+\\/]*={0,2}$/i;
  const MOST_NODES = 10000;
  const DEEPEST = 60;
  // The most pixels an embedded image may have: a small file can decode to an enormous bitmap.
  const MOST_PIXELS = 16000000;

  /** An embedded image's width and height, from its PNG, GIF, WebP or JPEG header; null when unreadable. */
  function imageSize(url) {
    let bytes;
    try {
      bytes = atob(url.slice(url.indexOf(",") + 1));
    } catch {
      return null; // not whole base64, as where Galaxy's megabyte cut it
    }
    const size = headerSize(bytes);
    // A header cut short reads as NaN, and a side of 0 says nothing of what would be drawn.
    return size && size.every((side) => side > 0) ? size : null;
  }

  function headerSize(bytes) {
    const at = (i) => bytes.charCodeAt(i);
    const be16 = (i) => at(i) * 256 + at(i + 1);
    const le16 = (i) => at(i) + at(i + 1) * 256;
    const le24 = (i) => le16(i) + at(i + 2) * 65536;
    if (bytes.startsWith("\\x89PNG")) return [be16(16) * 65536 + be16(18), be16(20) * 65536 + be16(22)];
    if (bytes.startsWith("GIF8")) {
      if (le16(6) === 0 || le16(8) === 0) return null;
      // A browser grows the canvas to fit the first frame, so that frame bounds the size too. It
      // follows the global colour table and any extension blocks, each a run of sized sub-blocks.
      let i = 13 + (at(10) & 0x80 ? 3 << ((at(10) & 7) + 1) : 0);
      while (at(i) === 0x21) {
        for (i += 2; at(i) > 0; i += at(i) + 1);
        i++;
      }
      if (at(i) !== 0x2c) return null;
      return [Math.max(le16(6), le16(i + 1) + le16(i + 5)), Math.max(le16(8), le16(i + 3) + le16(i + 7))];
    }
    if (bytes.startsWith("RIFF") && bytes.slice(8, 12) === "WEBP") {
      const chunk = bytes.slice(12, 16);
      if (chunk === "VP8X") return [1 + le24(24), 1 + le24(27)];
      if (chunk === "VP8L") return [1 + (((at(22) & 0x3f) << 8) | at(21)), 1 + (((at(24) & 0x0f) << 10) | (at(23) << 2) | (at(22) >> 6))];
      if (chunk === "VP8 ") return [le16(26) & 0x3fff, le16(28) & 0x3fff];
      return null;
    }
    if (!bytes.startsWith("\\xff\\xd8")) return null;
    // A JPEG's size is in its start-of-frame segment. The markers before it are walked as libjpeg
    // walks them: bytes that are not a marker are skipped, as are fill bytes and a stuffed FF 00,
    // markers that stand alone take no length, and every other segment is skipped by its length.
    for (let i = 2; i + 8 < bytes.length; ) {
      const marker = at(i + 1);
      if (at(i) !== 0xff || marker === 0xff) i += 1;
      else if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) i += 2;
      // Every SOFn: C4, C8 and CC, between them, are other segments.
      else if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return [be16(i + 7), be16(i + 5)];
      else i += 2 + be16(i + 2);
    }
    return null;
  }

  /**
   * An HTML report as a static copy in a box of its own. The browser parses the report into a
   * document that runs nothing and loads nothing; the copy is then built here from its text, the
   * tags above, a cell's span and images carried as data. No attribute, style, link or element of
   * the report is carried over, and only so much of it is copied. \`shown\` says whether anything
   * was; \`cut\` that the report was longer than that.
   */
  function staticHtml(html) {
    // Read through the DOM's own getters: an element the report names, an input called childNodes
    // or an image called body, shadows the property of that name on its form or document.
    const getter = (type, name) => Object.getOwnPropertyDescriptor(type.prototype, name).get;
    const [typeOf, childrenOf, textOf] = [getter(Node, "nodeType"), getter(Node, "childNodes"), getter(CharacterData, "data")];
    const [namespaceOf, tagOf] = [getter(Element, "namespaceURI"), getter(Element, "localName")];
    const [pageOf, bodyOf] = [getter(Document, "documentElement"), getter(Document, "body")];
    const attribute = (element, name) => Element.prototype.getAttribute.call(element, name);
    const report = new DOMParser().parseFromString(html, "text/html");
    const copy = scrollBox("div", "content report");
    let seen = 0;
    let shown = false;
    let cut = false;
    const walk = (node, into, depth) => {
      for (const child of childrenOf.call(node)) {
        if (++seen > MOST_NODES || depth > DEEPEST) {
          cut = true;
          return;
        }
        const type = typeOf.call(child);
        if (type === 3) {
          const text = textOf.call(child);
          into.append(text);
          shown ||= text.trim() !== "";
          continue;
        }
        if (type !== 1 || namespaceOf.call(child) !== "http://www.w3.org/1999/xhtml") continue;
        const tag = tagOf.call(child);
        // What the report hides stays hidden: the copy keeps no attribute to hide it with.
        if (DROPPED_TAGS.has(tag) || attribute(child, "hidden") !== null) continue;
        if (tag === "img") {
          const source = attribute(child, "src") || "";
          const alt = attribute(child, "alt") || "";
          const embedded = IMAGE.test(source);
          const size = embedded ? imageSize(source) : null;
          if (size && size[0] * size[1] <= MOST_PIXELS) into.append(el("img", { src: source, alt }));
          else if (size) into.append("[" + (alt || "An image") + ": too large to show here]");
          else if (embedded) into.append("[" + (alt || "An image") + ": could not be read]");
          else if (alt) into.append(alt);
          shown ||= embedded || alt.trim() !== "";
          continue;
        }
        if (!KEPT_TAGS.has(tag)) {
          walk(child, into, depth + 1);
          continue;
        }
        const span = {};
        for (const [name, property] of [["colspan", "colSpan"], ["rowspan", "rowSpan"]]) {
          const value = tag === "td" || tag === "th" ? attribute(child, name) : null;
          if (/^[1-9][0-9]?$/.test(value || "")) span[property] = Number(value);
        }
        const kept = el(tag, span);
        into.append(kept);
        walk(child, kept, depth + 1);
      }
    };
    // A report hidden whole, at its html or its body, shows nothing.
    const [page, body] = [pageOf.call(report), bodyOf.call(report)];
    if (attribute(page, "hidden") === null && attribute(body, "hidden") === null) walk(body, copy, 0);
    return { node: copy, shown, cut };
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
