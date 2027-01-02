/**
 * A stand-in MCP Apps host for card tests: runs a card page's script against the few DOM pieces
 * it uses, and lets a test deliver host messages and click the card's buttons.
 */
import { runInNewContext } from "node:vm";

export const toolResult = (data: unknown, pagination: Record<string, unknown> | null = null) => ({
  content: [{ type: "text", text: JSON.stringify({ success: true, data, pagination }) }],
});

/** The few DOM pieces the page uses. Text is kept as plain strings among the children. */
export class Node {
  children: (Node | string)[] = [];
  attributes: Record<string, string> = {};
  listeners: Record<string, () => unknown> = {};
  className = "";
  type = "";
  disabled = false;
  files: unknown[] = [];
  constructor(readonly tag: string) {}
  append(...nodes: (Node | string)[]) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes: (Node | string)[]) {
    this.children = nodes;
  }
  addEventListener(type: string, listener: () => unknown) {
    this.listeners[type] = listener;
  }
  click() {}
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

export function runCard(html: string, fetch?: (url: string, init: RequestInit) => Promise<Response>) {
  let created: Node | undefined;
  const root = new Node("main");
  const sent: Record<string, any>[] = [];
  const parent = { postMessage: (message: Record<string, any>) => sent.push(message) };
  const listeners: ((event: { source: unknown; data: unknown }) => void)[] = [];
  const script = html.match(/<script>([\s\S]*)<\/script>/)![1]!;
  runInNewContext(script, {
    window: { parent, addEventListener: (type: string, f: (typeof listeners)[number]) => type === "message" && listeners.push(f) },
    document: {
      getElementById: () => root,
      createElement: (tag: string) => {
        const node = new Node(tag);
        if (tag === "input") created = node;
        return node;
      },
      createElementNS: (_namespace: string, tag: string) => new Node(tag),
      documentElement: { style: {}, getBoundingClientRect: () => ({ height: 200 }) },
    },
    ResizeObserver: class {
      constructor(private readonly report: () => void) {}
      observe() {
        this.report();
      }
    },
    // The page waits before it tries an upload again; only its wait for the host is kept.
    setTimeout: (f: () => void, ms: number) => setTimeout(f, ms < 30000 ? 0 : ms),
    clearTimeout,
    AbortController,
    fetch,
  });
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  const card = {
    root,
    sent,
    deliver: async (data: Record<string, unknown>) => {
      for (const listener of listeners) listener({ source: parent, data: { jsonrpc: "2.0", ...data } });
      await settle();
    },
    initialize: (hostContext: Record<string, unknown> = {}) =>
      card.deliver({ id: sent[0]!.id, result: { hostCapabilities: { serverTools: {} }, hostContext } }),
    open: async (args: Record<string, unknown>, data: unknown, pagination: Record<string, unknown> | null) => {
      await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: args } });
      await card.deliver({ method: "ui/notifications/tool-result", params: toolResult(data, pagination) });
    },
    button: (label: string) => root.all((n) => n.tag === "button" && n.text === label)[0],
    click: async (label: string) => {
      const button = card.button(label);
      if (!button) throw new Error(`no "${label}" button in: ${root.text}`);
      await button.listeners.click!();
      await settle();
    },
    /** The user chooses this file in the picker the card opened. */
    pick: async (file: unknown) => {
      created!.files = [file];
      created!.listeners.change!();
      await settle();
    },
    /** The host answers the card's last request with this tool result. */
    answer: (result: unknown) => card.deliver({ id: sent.at(-1)!.id, result }),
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
