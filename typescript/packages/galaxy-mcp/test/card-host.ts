/**
 * A stand-in MCP Apps host for card tests: runs a card page's script against the few DOM pieces
 * it uses, and lets a test deliver host messages and click the card's buttons.
 */
import { runInNewContext } from "node:vm";
import { parse, type DefaultTreeAdapterTypes } from "parse5";

type Parsed = DefaultTreeAdapterTypes.Node;
const source = new WeakMap<object, Parsed>();
const of = (node: object) => source.get(node)!;

/**
 * Parsed nodes as the DOM shows them, for what the page reads: their type, tag, text, attributes
 * and children, from getters on the prototypes the page can reach as Node, CharacterData, Element
 * and Document. As in a browser, a form's named elements and a document's named images and forms
 * are own properties that shadow those getters (HTML's named properties).
 */
class ParsedNode {
  get nodeType() {
    const node = of(this);
    return node.nodeName === "#text" ? 3 : node.nodeName === "#document" ? 9 : "tagName" in node ? 1 : 8;
  }
  get childNodes() {
    const node = of(this);
    return "childNodes" in node ? node.childNodes.map(parsed) : [];
  }
}
class ParsedText extends ParsedNode {
  get data() {
    return (of(this) as DefaultTreeAdapterTypes.TextNode).value;
  }
}
class ParsedElement extends ParsedNode {
  get namespaceURI() {
    return (of(this) as DefaultTreeAdapterTypes.Element).namespaceURI;
  }
  get localName() {
    return (of(this) as DefaultTreeAdapterTypes.Element).tagName;
  }
  getAttribute(name: string) {
    return (of(this) as DefaultTreeAdapterTypes.Element).attrs.find((attribute) => attribute.name === name)?.value ?? null;
  }
}
class ParsedDocument extends ParsedNode {
  get documentElement() {
    return parsed(this.page());
  }
  get body() {
    return parsed(this.page().childNodes.find((node) => node.nodeName === "body")!);
  }
  private page() {
    return (of(this) as DefaultTreeAdapterTypes.Document).childNodes.find((node) => node.nodeName === "html") as DefaultTreeAdapterTypes.Element;
  }
}

const wrapped = new WeakMap<Parsed, object>();
function parsed(node: Parsed): object {
  if (wrapped.has(node)) return wrapped.get(node)!;
  const shown = new (node.nodeName === "#text" ? ParsedText : node.nodeName === "#document" ? ParsedDocument : "tagName" in node ? ParsedElement : ParsedNode)();
  source.set(shown, node);
  wrapped.set(node, shown);
  // A form's elements by name and id, and a document's images, forms, embeds and iframes by name.
  const named = node.nodeName === "form" ? (e: DefaultTreeAdapterTypes.Element) => [attr(e, "name"), attr(e, "id")]
    : node.nodeName === "#document" ? (e: DefaultTreeAdapterTypes.Element) => (["img", "form", "embed", "iframe", "object"].includes(e.tagName) ? [attr(e, "name")] : [])
    : null;
  if (named) {
    const byName = new Map<string, object[]>();
    for (const element of descendants(node)) for (const name of named(element)) if (name) byName.set(name, [...(byName.get(name) ?? []), parsed(element)]);
    for (const [name, found] of byName) Object.defineProperty(shown, name, { value: found.length === 1 ? found[0] : found });
  }
  return shown;
}
const attr = (element: DefaultTreeAdapterTypes.Element, name: string) => element.attrs.find((attribute) => attribute.name === name)?.value;
function* descendants(node: Parsed): Generator<DefaultTreeAdapterTypes.Element> {
  for (const child of "childNodes" in node ? node.childNodes : []) {
    if ("tagName" in child) yield child;
    yield* descendants(child);
  }
}

/**
 * The browser's DOMParser for an HTML page, so a test sees what a browser would make of a report:
 * parse5 is the HTML standard's parser, and a parsed document has scripting off. Everything the
 * page builds is still one of the stand-in nodes below.
 */
let parses = 0;
class DOMParser {
  parseFromString(html: string) {
    parses++;
    return parsed(parse(html, { scriptingEnabled: false }));
  }
}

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
  const sent: Record<string, any>[] = [];
  const parent = { postMessage: (message: Record<string, any>) => sent.push(message) };
  const listeners: ((event: { source: unknown; data: unknown }) => void)[] = [];
  const script = html.match(/<script>([\s\S]*)<\/script>/)![1]!;
  runInNewContext(script, {
    window: { parent, addEventListener: (type: string, f: (typeof listeners)[number]) => type === "message" && listeners.push(f) },
    document: {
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
    DOMParser,
    atob,
    Node: ParsedNode,
    CharacterData: ParsedText,
    Element: ParsedElement,
    Document: ParsedDocument,
    setTimeout,
    clearTimeout,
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
    // A row's name, without the number before it or the line under it.
    rows: () => root.all((n) => n.tag === "li").map((li) => li.all((n) => n.className === "name")[0]!.children.find((child) => typeof child === "string")),
    numbers: () => root.all((n) => n.className === "hid").map((n) => n.text),
    title: () => root.all((n) => n.className === "title")[0]!.text,
    // What the card says it is showing and how much of it: the line under its header.
    scope: () => root.all((n) => n.className === "status")[0]?.text ?? "",
    origin: () => root.all((n) => n.className === "origin")[0]?.text,
    // How many pages any card has parsed so far.
    parses: () => parses,
  };
  return card;
}
