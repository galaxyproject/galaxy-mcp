import { z } from "zod";
import type { GalaxyContext } from "../context";
import { GalaxyError, GalaxyValidationError } from "../errors";
import { legacyPost } from "../legacy";
import { comparePyStrings, pyRepr, pyStrip } from "../python-str";
import { pyStr } from "../python-values";
import { register, runOperation } from "./registry";
import type { AnyOperation, InputOf, Operation } from "./types";

/** server.py, MAX_COLLECTION_ELEMENTS: a sequencing run's samples, not a huge payload. */
export const MAX_COLLECTION_ELEMENTS = 500;
const ELEMENT_KEYS = ["name", "dataset", "forward", "reverse"];
/**
 * Where an element's own "__proto__" key is kept while it is parsed. Zod builds each parsed
 * object by assignment, which turns that key into a prototype and drops it, so the key would
 * slip past the unknown-key refusal the other server makes.
 */
const PROTO_KEY = "\u0000__proto__";
const keepProtoKey = (element: unknown): unknown =>
  element !== null && typeof element === "object" && Object.hasOwn(element, "__proto__")
    ? Object.fromEntries(Object.entries(element).map(([key, value]) => [key === "__proto__" ? PROTO_KEY : key, value]))
    : element;

export type CollectionType = "list" | "paired" | "list:paired";

/** What the caller names per element. The keys are single words, so they read the same on both wires. */
export type CollectionElement = Record<string, string>;

/** One of Galaxy's element_identifiers: a dataset, or a pair built inside a list:paired. */
export type ElementIdentifier =
  | { name: string; src: "hda"; id: string }
  | { name: string; src: "new_collection"; collection_type: "paired"; element_identifiers: ElementIdentifier[] };

export interface CreatedCollection {
  id: string;
  hid: number | null;
  name: string;
  collection_type: string;
  element_count: number | null;
  history_id: string;
}

const input = {
  historyId: z.string().describe("Encoded id of the history that holds the datasets and receives the collection"),
  name: z.string().describe("Name of the new collection"),
  collectionType: z
    .enum(["list", "paired", "list:paired"])
    .describe(
      '"list": one dataset per element. "paired": a single forward/reverse pair. "list:paired": one ' +
        "forward/reverse pair per sample.",
    ),
  // Not strict: an unknown key is refused in run() with the other server's sentence, rather
  // than by the schema in words of its own.
  elements: z
    .array(
      z.preprocess(
        keepProtoKey,
        z
          .object({
            name: z.string().optional().describe("Element or sample name; required and unique for list and list:paired"),
            dataset: z.string().optional().describe("list only: encoded dataset id"),
            forward: z.string().optional().describe("paired and list:paired: encoded id of the forward-read dataset"),
            reverse: z.string().optional().describe("paired and list:paired: encoded id of the reverse-read dataset"),
          })
          .catchall(z.string()),
      ),
    )
    .describe(
      `In the order the collection keeps, at most ${MAX_COLLECTION_ELEMENTS}; paired takes exactly one element. Use ` +
        "the ids get_history_contents lists, not hids, and check the datasets are ready first.",
    ),
};
type In = { historyId: string; name: string; collectionType: CollectionType; elements: CollectionElement[] };

const pair = (forward: string, reverse: string): ElementIdentifier[] => [
  { name: "forward", src: "hda", id: forward },
  { name: "reverse", src: "hda", id: reverse },
];

const refuse = (sentence: string): never => {
  throw new GalaxyValidationError(`${sentence} Nothing was sent to Galaxy.`);
};

/**
 * Galaxy's element_identifiers for the collection asked for, checked before Galaxy sees it.
 * The sentences are the Python server's, word for word (_collection_identifiers in
 * server.py); change both.
 */
export function collectionElementIdentifiers(collectionType: CollectionType, elements: CollectionElement[]): ElementIdentifier[] {
  if (elements.length === 0) refuse("elements must name at least one element.");
  if (elements.length > MAX_COLLECTION_ELEMENTS) {
    refuse(`A collection takes at most ${MAX_COLLECTION_ELEMENTS} elements in one call; got ${elements.length}.`);
  }
  for (const element of elements) {
    const unknown = Object.keys(element)
      .filter((key) => !ELEMENT_KEYS.includes(key))
      .map((key) => (key === PROTO_KEY ? "__proto__" : key))
      .sort(comparePyStrings);
    if (unknown.length) refuse(`An element takes name, dataset, forward and reverse; got ${pyRepr(unknown[0]!)}.`);
    if (Object.values(element).some((value) => pyStrip(value) === "")) {
      refuse("An element's name, dataset, forward and reverse must not be empty.");
    }
  }
  const has = (element: CollectionElement, key: string) => Object.hasOwn(element, key);
  if (collectionType === "paired") {
    const only = elements[0]!;
    if (elements.length !== 1 || has(only, "dataset") || has(only, "name") || !has(only, "forward") || !has(only, "reverse")) {
      refuse("A paired collection takes exactly one element with forward and reverse, and no name.");
    }
    return pair(only["forward"]!, only["reverse"]!);
  }
  const names = elements.map((element) => element["name"]);
  if (names.some((name) => name === undefined)) {
    refuse(`Every element of a ${collectionType} collection needs a name.`);
  }
  if (new Set(names).size !== names.length) refuse("Element names must be unique.");
  if (collectionType === "list") {
    if (elements.some((e) => !has(e, "dataset") || has(e, "forward") || has(e, "reverse"))) {
      refuse("Each list element takes a name and a dataset.");
    }
    return elements.map((e) => ({ name: e["name"]!, src: "hda", id: e["dataset"]! }));
  }
  if (elements.some((e) => has(e, "dataset") || !has(e, "forward") || !has(e, "reverse"))) {
    refuse("Each list:paired element takes a name, forward and reverse.");
  }
  return elements.map((e) => ({
    name: e["name"]!,
    src: "new_collection",
    collection_type: "paired",
    element_identifiers: pair(e["forward"]!, e["reverse"]!),
  }));
}

async function run(i: In, ctx: GalaxyContext): Promise<CreatedCollection> {
  const name = pyStrip(i.name);
  if (name === "") throw new GalaxyValidationError("name must not be empty. Nothing was sent to Galaxy.");
  const identifiers = collectionElementIdentifiers(i.collectionType, i.elements);
  let record: Record<string, unknown>;
  try {
    // What bioblend's histories.create_dataset_collection posts: Galaxy copies the datasets
    // into the collection, and the originals stay as they are.
    record = await legacyPost<Record<string, unknown>>(
      ctx,
      `/api/histories/${encodeURIComponent(i.historyId)}/contents`,
      {
        body: {
          name,
          type: "dataset_collection",
          collection_type: i.collectionType,
          element_identifiers: identifiers,
          copy_elements: true,
        },
      },
    );
  } catch (err) {
    // A 400 is Galaxy refusing what was named (a dataset id it cannot decode); the caller has
    // to change the call, so it is a validation failure.
    if (err instanceof GalaxyError && err.http?.status === 400) {
      const refused = new GalaxyValidationError(err.message, { cause: err });
      refused.http = err.http;
      if (err.errCode !== undefined) refused.errCode = err.errCode;
      throw refused;
    }
    throw err;
  }
  const recordedName = typeof record["name"] === "string" && record["name"] ? record["name"] : name;
  const recordedType =
    typeof record["collection_type"] === "string" && record["collection_type"] ? record["collection_type"] : i.collectionType;
  return {
    id: pyStr(record["id"] ?? null),
    hid: typeof record["hid"] === "number" ? record["hid"] : null,
    name: recordedName,
    collection_type: recordedType,
    element_count: typeof record["element_count"] === "number" ? record["element_count"] : null,
    history_id: i.historyId,
  };
}

export const createCollectionOp: Operation<typeof input, CreatedCollection> = {
  name: "create_collection",
  domain: "collections",
  summary:
    "Group datasets already in one history into a new list, paired or list:paired collection, as " +
    "workflows and batch tool runs expect. The datasets stay where they are; Galaxy copies them into the " +
    "collection, and nothing is uploaded, moved or deleted. Each element is an object: for list, " +
    "{name, dataset}; for list:paired, {name, forward, reverse}, one per sample; for paired, exactly one " +
    "{forward, reverse}. Answers with the new collection's id: pass it to a workflow or a collection input " +
    'as {"src": "hdca", "id": ...}; to run a tool once per element, pass ' +
    '{"batch": true, "values": [{"src": "hdca", "id": ...}]}; once per pair of a list:paired, add ' +
    '"map_over_type": "paired" next to src and id.',
  input,
  readOnly: false,
  run,
  project: (d) => ({
    message:
      `Created ${d.collection_type} collection '${d.name}' (id ${d.id}) in history ${d.history_id}.`,
  }),
  // server.py, create_collection: format_error with the history and the name as asked for.
  failure: {
    shape: "bioblend-write",
    action: "Create collection",
    context: (i) => ({ history_id: i.historyId, name: i.name }),
  },
};

register(createCollectionOp as AnyOperation);

export const createCollection = (i: In, ctx: GalaxyContext) =>
  runOperation(createCollectionOp, i as InputOf<typeof input>, ctx);
