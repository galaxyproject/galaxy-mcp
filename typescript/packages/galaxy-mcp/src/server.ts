import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import type { Transport } from "@modelcontextprotocol/sdk/shared/transport.js";
import { z, type ZodRawShape } from "zod";
import {
  allOperations,
  describeOperation,
  getHistoryName,
  getSelectedDatasets,
  MAX_SELECTED_DATASETS,
  readDatasetBytes,
  runWithEnvelope,
  type GalaxyContext,
} from "@galaxyproject/galaxy-ops";
import { galaxyLabel, registerCard, type CardSpec } from "./apps/card-page.js";
import { datasetsCard, historiesCard, historyCard } from "./apps/cards.js";
import { pdfLibrary } from "./apps/pdf-library.js";
import { LaxArgumentsTransport } from "./lax-transport.js";
import { galaxyUse, pickServer, readGalaxies, SERVER_PARAMETER, serverShape, shownUrl } from "./servers.js";
import { hiddenTools, type ToolFilter } from "./visibility.js";
import { inWireNames, toOperationInput, wireShape } from "./wire-names.js";
// The version a client is told, read from the package rather than written twice. tsup
// inlines it into dist/, so nothing looks for a package.json at run time.
import { version } from "../package.json";

/** The one tool that is this server's own rather than an op: it lists the Galaxies it holds. */
export const CONNECTIONS_TOOL = "get_galaxy_connections";

export function toolNames(): string[] {
  return [...allOperations.map((op) => op.name), CONNECTIONS_TOOL];
}

/** MCP annotations for a single op: read-only by default, destructive only when flagged. */
export function annotationsFor(op: { readOnly?: boolean; destructive?: boolean }): {
  readOnlyHint: boolean;
  destructiveHint: boolean;
} {
  return { readOnlyHint: op.readOnly !== false, destructiveHint: op.destructive === true };
}

/** Per-tool MCP annotations derived from each op's readOnly/destructive hints. */
export function toolAnnotations(): Record<string, { readOnlyHint: boolean; destructiveHint: boolean }> {
  const out: Record<string, { readOnlyHint: boolean; destructiveHint: boolean }> = {};
  for (const op of allOperations) {
    out[op.name] = annotationsFor(op);
  }
  out[CONNECTIONS_TOOL] = annotationsFor({});
  return out;
}

/**
 * What FastMCP puts in front of a tool's own sentence on the way out.
 *
 * Measured, not guessed (fastmcp 3.4.2, `mask_error_details` false by default): a tool that
 * raises anything but a ToolError reaches the client as
 * `ToolError(f"Error calling tool {name!r}: {e}")`, so the text block carries this prefix and
 * then the message. `{name!r}` is a Python repr of a str, and every tool name here is
 * lowercase ASCII with underscores, so a single-quoted name is the whole of that rule.
 */
const toolErrorPrefix = (tool: string): string => `Error calling tool '${tool}': `;

/**
 * One tool call's result, as the wire carries it.
 *
 * A success is the whole envelope as one text block, which is what a client decodes and a
 * model reads -- named rather than inlined because the ops measure their page caps against
 * exactly this shape and cannot import it; see the test that pins it.
 *
 * A failure is not an envelope at all. The Python server raises, FastMCP turns the exception
 * into an error result, and what a client gets is `isError` with one text block carrying the
 * prefix above and the tool's sentence -- no JSON, no structured content, nothing to parse.
 * This says the same thing: an agent that reads a failure here reads it the way it reads one
 * from that server, rather than a success-shaped object with `success: false` inside it.
 */
export function toolResult(
  tool: string,
  result: { success: boolean; message?: string },
): {
  content: [{ type: "text"; text: string }];
  isError: boolean;
} {
  if (!result.success) {
    const text = `${toolErrorPrefix(tool)}${result.message ?? ""}`;
    return { content: [{ type: "text", text }], isError: true };
  }
  return { content: [{ type: "text", text: JSON.stringify(result) }], isError: false };
}

/**
 * Tools that take a path on the machine running this server. Over stdio that machine is the
 * caller's own; over HTTP it is not, so they are refused there with the Python server's
 * sentence (its `require_local_files`), unless the operator turns them back on.
 */
const localFileTools: Record<string, { uses: (input: Record<string, unknown>) => boolean; action: string; alternative: string }> = {
  upload_file: {
    uses: () => true,
    action: "upload_file",
    alternative: "Use upload_file_from_url to load data the Galaxy server can fetch itself.",
  },
  download_dataset: {
    uses: (input) => Boolean(input.filePath),
    action: "download_dataset(file_path=...)",
    alternative: "Use get_dataset_details to read the start of a text dataset.",
  },
};

export const ALLOW_LOCAL_FILES_ENV = "GALAXY_MCP_ALLOW_LOCAL_FILES";
export const APPS_ENV = "GALAXY_MCP_APPS";

function localFilesRefusal({ action, alternative }: { action: string; alternative: string }): string {
  return (
    `${action} is disabled over HTTP transports, because the path would refer to the MCP ` +
    `server's filesystem rather than yours. ${alternative} Operators of a trusted single-user ` +
    `deployment can re-enable it with ${ALLOW_LOCAL_FILES_ENV}=1.`
  );
}

const MAX_CAPTION_LENGTH = 280;

/** show_datasets: a chosen set, not a read, so it has its own shape and answer. */
const showDatasetsShape = {
  history_id: z.string().describe("Encoded id of the history the datasets are in"),
  dataset_ids: z
    .array(z.string())
    .min(1)
    .max(MAX_SELECTED_DATASETS)
    .describe(
      `The datasets to show, in this order: their id from get_history_contents (not hid), 1 to ${MAX_SELECTED_DATASETS}`,
    ),
  caption: z
    .string()
    .max(MAX_CAPTION_LENGTH)
    .optional()
    .describe("A short note on why these datasets, shown as yours rather than Galaxy's"),
};

const showDatasetsDescription =
  "Show a chosen set of datasets from one history as a card: only these, in the order given. First read " +
  "with get_history_contents and pick the entries the user asked for, datasets only (history_content_type " +
  '"dataset"), passing their id, not their hid. For "the latest successful ones", for example, read with ' +
  'order="create_time-dsc" and take the first entries whose state is "ok", paging on until you have enough ' +
  "or saying how far you read. Galaxy supplies every name and state; an id that is not in this history, or " +
  "that the user cannot access, is shown as such. The card opens on five rows, or, given one id, on that " +
  "dataset, with the start of its text, or the figure itself (png, jpg, gif, webp, bmp, svg, pdf), where the card can read it; an HTML report's content is not shown in the card. Use a show_* tool " +
  "only when the user wants to see something, and show at most one card per reply across all of them.";

export interface ServerOptions extends ToolFilter {
  /** Whether tools may read or write paths on this machine. True over stdio. */
  allowLocalFiles?: boolean;
  /** Whether to add the MCP Apps cards and the show_* tools that open them. Off by default. */
  apps?: boolean;
  /** With several Galaxies: the one a read uses when it names none. Writes always name one. */
  defaultServer?: string;
  /**
   * When tools take `server`. "auto", the default, adds it only when there are several Galaxies,
   * so a server over one Galaxy is unchanged. "always" adds it for one named Galaxy too.
   */
  serverParameter?: "auto" | "always";
}

/**
 * How much of a file one call carries to a card. As base64 this stays under the 150,000
 * characters past which Claude may set a tool's result aside instead of passing it on.
 */
const PIECE = 96 * 1024;

/**
 * A piece of a file for a card's frame. The bytes are structured content, which a host with MCP Apps
 * passes to the card and keeps out of the model's context; the text says only how many there are.
 */
export const pieceResult = ({ bytes, offset, total }: { bytes: Uint8Array; offset: number; total: number }) => ({
  content: [{ type: "text" as const, text: `${bytes.length} bytes from ${offset} of ${total}` }],
  structuredContent: { bytes: Buffer.from(bytes).toString("base64"), offset, total } as Record<string, unknown>,
});

/** What a show_* tool adds to its read's `data` for the card, from the operation's own input. */
type Also = (input: Record<string, unknown>, ctx: GalaxyContext) => Promise<Record<string, unknown>>;

/**
 * Cards over a read. Each show_* tool runs an existing read and returns what it returns, with at
 * most what `also` adds for the card; the difference is the card the host renders beside it.
 * Reads stay card-free, so an agent can look things up without putting a card in front of the
 * user each time.
 */
const readCards: { name: string; operation: string; card: CardSpec; guidance: string; also?: Also }[] = [
  {
    name: "show_histories",
    operation: "get_histories",
    card: historiesCard,
    guidance:
      "Show the user's histories as a card they can page through, with a small limit such as 5 to 20: " +
      "without one, every history comes back at once. The card opens on five rows. Use a show_* tool only " +
      "when the user wants to see something, and show at most one card per reply across all of them. For " +
      "your own lookups and polling use get_histories, which shows nothing.",
  },
  {
    name: "show_history",
    operation: "get_history_contents",
    card: historyCard,
    guidance:
      "Show one history's datasets and collections as a card the user can page through and open, with a " +
      "small limit such as 5 to 20. An opened figure (png, jpg, gif, webp, bmp, svg, pdf) is shown as it is where the card can read it. The card opens on five rows. Use a show_* tool only when the user wants " +
      "to see something, and show at most one card per reply across all of them. For your own lookups and " +
      "polling use get_history_contents, which shows nothing. To show only some datasets, use show_datasets.",
    // The card is titled with the history's name, which its contents do not carry. A history
    // that will not give its name is still shown, under the card's own title.
    also: async (input, ctx) => {
      const name = await getHistoryName(String(input.historyId), ctx).catch(() => undefined);
      return name === undefined ? {} : { history_name: name };
    },
  },
];

/** Each card, under the show_* tool that opens it. */
const CARDS: { name: string; card: CardSpec }[] = [
  ...readCards.map(({ name, card }) => ({ name, card })),
  { name: "show_datasets", card: datasetsCard },
];

/** The tools a card cannot work without: the reads it pages through and reopens. */
const cardNeeds = (card: CardSpec): string[] =>
  [card.pageTool, card.openTool].filter((tool): tool is string => tool !== undefined);

/** Every tool a card's frame calls: those it needs, and the read an opened row shows. */
const cardCalls = (card: CardSpec): string[] => [
  ...cardNeeds(card),
  ...(card.content ? [card.content.tool] : []),
  ...(card.figure ? [card.figure.tool] : []),
  ...(card.figure?.pdfTool ? [card.figure.pdfTool] : []),
];

/**
 * A card as this server serves it. An opened row reads its content only while that read is
 * shown; with it hidden the row shows its detail, and an HTML report the line saying it is one, so
 * hiding it costs the card nothing else. With the read behind its figures hidden, a figure is
 * opened like any other dataset.
 */
function servedCard(card: CardSpec, hidden: Set<string>): CardSpec {
  const { content, figure, ...rest } = card;
  return {
    ...rest,
    ...(content && !hidden.has(content.tool) && { content }),
    ...(figure && !hidden.has(figure.tool) && { figure: { tool: figure.tool, ...(figure.pdfTool && !hidden.has(figure.pdfTool) && { pdfTool: figure.pdfTool }) } }),
  };
}

/**
 * With the cards on, a card's frame can call this server's tools. A card only calls the reads its
 * own definition names, so every other tool is kept to the model: a fault in a card's page can
 * then reach nothing that writes. The list is read off the cards that are shown, so a hidden card
 * leaves its reads to the model too.
 */
const cardCallable = (hidden: Set<string>): Set<string> =>
  new Set(CARDS.filter(({ name }) => !hidden.has(name)).flatMap(({ card }) => cardCalls(card)));

/**
 * The tools these options hide. Throws when the filter names a tool no server has, or, with the
 * cards on, hides a tool a shown card pages through or reopens with: the card would open and then
 * fail. Without the cards any tool can be hidden. Call it at startup to refuse a bad configuration
 * before serving.
 */
export function checkToolFilter({ apps = false, ...filter }: ServerOptions = {}): Set<string> {
  const hidden = hiddenTools(filter);
  if (apps) {
    for (const { name, card } of CARDS) {
      const needed = cardNeeds(card).find((tool) => hidden.has(tool));
      if (!hidden.has(name) && needed) {
        throw new Error(`${name} calls ${needed}, which is hidden: hide ${name} too, or leave ${needed} shown`);
      }
    }
  }
  return hidden;
}

/**
 * One MCP server over one Galaxy context, or over several by name (see servers.ts). Contexts
 * are passed in rather than built here so servers can share them, along with the Galaxy
 * version each caches.
 */
export function buildServer(
  given: GalaxyContext | Record<string, GalaxyContext>,
  { allowLocalFiles = true, apps = false, defaultServer, serverParameter, ...filter }: ServerOptions = {},
): McpServer {
  // A hidden tool is never registered, so it is neither listed nor callable.
  const hidden = checkToolFilter({ apps, ...filter });
  const galaxies = readGalaxies(given, { defaultServer, serverParameter });
  const serverParam = galaxies.named ? serverShape(galaxies) : {};
  /** The Galaxy one call goes to, or the sentence that refuses it. */
  const galaxyFor = (tool: string, readOnly: boolean, args: Record<string, unknown>) => {
    const named = args[SERVER_PARAMETER];
    const picked = pickServer(galaxies, { tool, readOnly, ...(typeof named === "string" && { server: named }) });
    return "error" in picked ? picked : { server: picked.server, ctx: galaxies.contexts.get(picked.server)! };
  };
  /** Says which Galaxy answered, when there was a choice. */
  const from = <T extends object>(result: T, name: string): T =>
    galaxies.named && (result as { success?: boolean }).success ? { ...result, [SERVER_PARAMETER]: name } : result;
  // Declared up front: the SDK only answers tools/list once a tool is registered, and a filter
  // may leave none.
  const server = new McpServer({ name: "galaxy", version }, { capabilities: { tools: {} } });
  const callable = cardCallable(hidden);
  const annotations = toolAnnotations();
  const shapes = new Map<string, ZodRawShape>();
  const register = (name: string, op: (typeof allOperations)[number], extra: { guidance?: string; _meta?: Record<string, unknown>; also?: Also } = {}) => {
    if (hidden.has(name)) return;
    // Advertised, validated and decoded under the Python parameter names; the op is handed
    // back its own. See wire-names.ts for why the rename stops at the top level.
    const use = galaxyUse(name);
    // A tool that never reaches Galaxy has no Galaxy to choose.
    const { shape, object, toInput } = wireShape(op, use === "none" ? {} : serverParam);
    shapes.set(name, shape);
    const description = inWireNames(describeOperation(op), op.input);
    const meta = apps && !callable.has(name)
      ? { ...extra._meta, ui: { ...(extra._meta?.["ui"] as Record<string, unknown> | undefined), visibility: ["model"] } }
      : extra._meta;
    server.registerTool(
      name,
      {
        description: extra.guidance ? `${extra.guidance}\n\n${description}` : description,
        inputSchema: object,
        annotations: annotations[op.name],
        ...(meta && { _meta: meta }),
      },
      async (args: unknown) => {
        const input = toOperationInput(args as Record<string, unknown>, toInput);
        const localFiles = localFileTools[op.name];
        if (!allowLocalFiles && localFiles?.uses(input as Record<string, unknown>)) {
          return toolResult(name, { success: false, message: localFilesRefusal(localFiles) });
        }
        if (use === "none") {
          return toolResult(name, await runWithEnvelope(op as never, input as never, galaxies.contexts.values().next().value!));
        }
        const galaxy = galaxyFor(name, use === "read", args as Record<string, unknown>);
        if ("error" in galaxy) return toolResult(name, { success: false, message: galaxy.error });
        // Started beside the read rather than after it; `also` settles its own failures.
        const added = extra.also?.(input as Record<string, unknown>, galaxy.ctx);
        // The budget is measured on what is sent, so on the result with its server named.
        const tagged = <T extends object>(result: T) => from(result, galaxy.server);
        const result = await runWithEnvelope(op as never, input as never, galaxy.ctx, (r) => JSON.stringify(tagged(r)));
        if (result.success && added) Object.assign(result.data as object, await added);
        return toolResult(name, tagged(result));
      },
    );
  };
  for (const op of allOperations) register(op.name, op);
  // Every connection here was made when the server was built, so each is connected.
  const connections = galaxies.names.map((name) => ({
    server: name,
    url: shownUrl(galaxies.contexts.get(name)!.baseUrl),
    default: name === galaxies.defaultName || galaxies.names.length === 1,
    connected: true,
  }));
  if (!hidden.has(CONNECTIONS_TOOL)) server.registerTool(
    CONNECTIONS_TOOL,
    {
      description:
        "List the Galaxy servers this session can use, without credentials. Each entry gives the name to " +
        "pass as server, the Galaxy's URL, whether calls that name no server use it (default), and whether " +
        "it is connected.",
      inputSchema: z.object({}).strict(),
      annotations: annotations[CONNECTIONS_TOOL],
      ...(apps && { _meta: { ui: { visibility: ["model"] } } }),
    },
    async () => {
      const listed = {
        success: true,
        data: { connections },
        message: `${connections.length} of ${connections.length} Galaxy connection(s) connected: ${galaxies.names.join(", ")}`,
        count: connections.length,
        pagination: null,
      };
      return toolResult(CONNECTIONS_TOOL, listed);
    },
  );
  shapes.set(CONNECTIONS_TOOL, {});
  if (apps) {
    // A card names the Galaxy it shows; with several, the one its result came from.
    // Two connections to one Galaxy, say under two accounts, would share a label, so each then
    // names its connection too.
    const labelOf = (name: string) => galaxyLabel(galaxies.contexts.get(name)!.baseUrl);
    const labels = new Map(galaxies.names.map((name) => [name, labelOf(name) ?? name]));
    const shared = (label: string) => [...labels.values()].filter((other) => other === label).length > 1;
    const origin = galaxies.named
      ? Object.fromEntries([...labels].map(([name, label]) => [name, shared(label) ? `${name} \u00b7 ${label}` : label]))
      : labelOf(galaxies.names[0]!);
    // And links to it, at the address get_galaxy_connections shows; to none where that shows none.
    const addressOf = (name: string) => shownUrl(galaxies.contexts.get(name)!.baseUrl) ?? undefined;
    const address = galaxies.named
      ? Object.fromEntries(galaxies.names.flatMap((name) => (addressOf(name) ? [[name, addressOf(name)!]] : [])))
      : addressOf(galaxies.names[0]!);
    for (const { name, operation, card, guidance, also } of readCards) {
      if (hidden.has(name)) continue;
      registerCard(server, name, servedCard(card, hidden), origin, address);
      const op = allOperations.find((candidate) => candidate.name === operation)!;
      register(name, op, { guidance, _meta: { ui: { resourceUri: card.uri } }, ...(also && { also }) });
    }
    if (!hidden.has("show_datasets")) {
      registerCard(server, "show_datasets", servedCard(datasetsCard, hidden), origin, address);
      const shownShape = { ...showDatasetsShape, ...serverParam };
      shapes.set("show_datasets", shownShape);
      server.registerTool(
        "show_datasets",
        {
          description: showDatasetsDescription,
          inputSchema: z.object(shownShape).strict(),
          annotations: annotationsFor({}),
          _meta: { ui: { resourceUri: datasetsCard.uri } },
        },
        async (args) => {
          const { history_id, dataset_ids, caption } = args as { history_id: string; dataset_ids: string[]; caption?: string };
          const galaxy = galaxyFor("show_datasets", true, args as Record<string, unknown>);
          if ("error" in galaxy) return toolResult("show_datasets", { success: false, message: galaxy.error });
          try {
            const shown = await getSelectedDatasets({ historyId: history_id, datasetIds: dataset_ids }, galaxy.ctx);
            const count = shown.selected.length;
            const answer = {
              success: true,
              data: { ...shown, ...(caption && { caption }) },
              message: `Showing ${shown.available} of ${count} selected datasets`,
              count,
            };
            return toolResult("show_datasets", from(answer, galaxy.server));
          } catch (error) {
            return toolResult("show_datasets", { success: false, message: `Failed to show datasets: ${(error as Error).message}` });
          }
        },
      );
    }
    // The reads behind a card's figures. They answer the card's frame and are no use to a model,
    // so they are kept from it.
    if (callable.has("read_dataset_bytes") && !hidden.has("read_dataset_bytes")) {
      const shape = {
        dataset_id: z.string().describe("Encoded dataset id"),
        extension: z.string().describe("The dataset's datatype, as Galaxy names it"),
        offset: z.number().int().min(0).default(0).describe("The byte to read from"),
        ...serverParam,
      };
      shapes.set("read_dataset_bytes", shape);
      server.registerTool(
        "read_dataset_bytes",
        {
          description:
            "For the cards alone: a piece of a dataset's file, as base64, for a card to draw an image or a PDF from. To read a " +
            "dataset yourself, use get_dataset_details.",
          inputSchema: z.object(shape).strict(),
          annotations: annotationsFor({}),
          _meta: { ui: { visibility: ["app"] } },
        },
        async (args) => {
          const { dataset_id, extension, offset } = args as { dataset_id: string; extension: string; offset: number };
          const galaxy = galaxyFor("read_dataset_bytes", true, args as Record<string, unknown>);
          if ("error" in galaxy) return toolResult("read_dataset_bytes", { success: false, message: galaxy.error });
          try {
            const { bytes, total } = await readDatasetBytes({ datasetId: dataset_id, extension, offset, length: PIECE }, galaxy.ctx);
            if (total === null) throw new Error("Galaxy did not say how large the file is");
            const answer = pieceResult({ bytes, offset, total });
            return { ...answer, structuredContent: { ...answer.structuredContent, ...(galaxies.named && { [SERVER_PARAMETER]: galaxy.server }) } };
          } catch (error) {
            return toolResult("read_dataset_bytes", { success: false, message: (error as Error).message });
          }
        },
      );
    }
    // Of no use once the read of the PDF itself is hidden.
    if (callable.has("read_pdf_library") && !hidden.has("read_pdf_library") && !hidden.has("read_dataset_bytes")) {
      const shape = { offset: z.number().int().min(0).default(0).describe("The byte to read from") };
      shapes.set("read_pdf_library", shape);
      server.registerTool(
        "read_pdf_library",
        {
          description: "For the cards alone: a piece of PDF.js, as base64, with which a card draws a PDF. It reads nothing from Galaxy.",
          inputSchema: z.object(shape).strict(),
          annotations: annotationsFor({}),
          _meta: { ui: { visibility: ["app"] } },
        },
        async (args) => {
          const { offset } = args as { offset: number };
          try {
            const library = await pdfLibrary();
            return pieceResult({ bytes: library.subarray(offset, offset + PIECE), offset, total: library.length });
          } catch (error) {
            return toolResult("read_pdf_library", { success: false, message: (error as Error).message });
          }
        },
      );
    }
  }
  // Arguments are decoded as a call arrives, under the same wire names they are validated
  // against; see LaxArgumentsTransport for why it is here and not in the handlers above.
  const connect = server.connect.bind(server);
  server.connect = (transport: Transport) => connect(new LaxArgumentsTransport(transport, shapes));
  return server;
}
