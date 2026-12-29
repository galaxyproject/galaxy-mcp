/**
 * A stand-in MCP Apps host for card tests: runs a card page's script against the few DOM pieces
 * it uses, and lets a test deliver host messages and click the card's buttons.
 */
import { runInNewContext } from "node:vm";

export const toolResult = (data: unknown, pagination: Record<string, unknown> | null = null, server?: string) => ({
  content: [{ type: "text", text: JSON.stringify({ success: true, data, pagination, server }) }],
});

/** The few DOM pieces the page uses. Text is kept as plain strings among the children. */
export class Node {
  children: (Node | string)[] = [];
  attributes: Record<string, string> = {};
  listeners: Record<string, () => unknown> = {};
  className = "";
  type = "";
  disabled = false;
  constructor(readonly tag: string) {}
  append(...nodes: (Node | string)[]) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes: (Node | string)[]) {
    // As in a browser, a box taken out of the page loses where it was scrolled to.
    for (const child of this.children) if (typeof child !== "string" && "scrollTop" in child) Object.assign(child, { scrollTop: 0, scrollLeft: 0 });
    this.children = nodes;
  }
  addEventListener(type: string, listener: () => unknown) {
    this.listeners[type] = listener;
  }
  /** An image's. One whose bytes start with "broken" cannot be decoded. */
  src = "";
  naturalWidth = 100;
  async decode() {
    if (atob(this.src.split(",")[1] ?? "").startsWith("broken")) throw new Error("The source image cannot be decoded.");
  }
  style = { setProperty() {} };
  set textContent(text: string) {
    this.children = [text];
  }
  setAttribute(name: string, value: string) {
    this.attributes[name] = value;
  }
  get text(): string {
    return this.children.map((child) => (typeof child === "string" ? child : child.text)).join("");
  }
  all(match: (node: Node) => boolean): Node[] {
    const found: Node[] = [];
    for (const child of this.children) {
      if (typeof child === "string") continue;
      if (match(child)) found.push(child);
      found.push(...child.all(match));
    }
    return found;
  }
}

export function runCard(html: string) {
  const root = new Node("main");
  const head = new Node("head");
  const sent: Record<string, any>[] = [];
  const parent = { postMessage: (message: Record<string, any>) => sent.push(message) };
  const listeners: ((event: { source: unknown; data: unknown }) => void)[] = [];
  const script = html.match(/<script>([\s\S]*)<\/script>/)![1]!;
  const page: Record<string, unknown> = {
    window: { parent, addEventListener: (type: string, f: (typeof listeners)[number]) => type === "message" && listeners.push(f) },
    document: {
      head,
      getElementById: () => root,
      createElement: (tag: string) => new Node(tag),
      createElementNS: (_namespace: string, tag: string) => new Node(tag),
      documentElement: { style: {}, getBoundingClientRect: () => ({ height: 200 }) },
    },
    ResizeObserver: class {
      constructor(private readonly report: () => void) {}
      observe() {
        this.report();
      }
    },
    setTimeout,
    clearTimeout,
    atob,
    btoa,
    Blob,
    Response,
    DecompressionStream,
  };
  runInNewContext(script, page);
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const card = {
    root,
    head,
    /** The page's globals, for what a script the card adds would leave behind. */
    page,
    sent,
    deliver: async (data: Record<string, unknown>) => {
      for (const listener of listeners) listener({ source: parent, data: { jsonrpc: "2.0", ...data } });
      await settle();
    },
    initialize: (hostContext: Record<string, unknown> = {}) =>
      card.deliver({ id: sent[0]!.id, result: { hostCapabilities: { serverTools: {} }, hostContext } }),
    open: async (args: Record<string, unknown>, data: unknown, pagination: Record<string, unknown> | null, server?: string) => {
      await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: args } });
      await card.deliver({ method: "ui/notifications/tool-result", params: toolResult(data, pagination, server) });
    },
    button: (label: string) => root.all((n) => n.tag === "button" && n.text === label)[0],
    click: async (label: string) => {
      const button = card.button(label);
      if (!button) throw new Error(`no "${label}" button in: ${root.text}`);
      await button.listeners.click!();
      await settle();
    },
    // A row's name, without the number before it or the line under it.
    rows: () => root.all((n) => n.tag === "li").map((li) => li.all((n) => n.className === "name")[0]!.children.find((child) => typeof child === "string")),
    numbers: () => root.all((n) => n.className === "hid").map((n) => n.text),
    title: () => root.all((n) => n.className === "title")[0]!.text,
    // What the card says it is showing and how much of it: the line under its header.
    scope: () => root.all((n) => n.className === "status")[0]?.text ?? "",
    origin: () => root.all((n) => n.className === "origin")[0]?.text,
  };
  return card;
}
