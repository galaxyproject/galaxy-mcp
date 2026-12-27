import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext, OUTPUT_BUDGET_BYTES, type GalaxyContext } from "@galaxyproject/galaxy-ops";
import { __resetIwcCacheForTest } from "../../galaxy-ops/src/iwc-manifest";
import { HISTORIES_CARD_URI } from "../src/apps/cards";
import { buildServer, type ServerOptions } from "../src/server";
import { galaxyUse, isUsableName, pickServer, serverShape, shownUrl } from "../src/servers";
import { runCard } from "./card-host";

interface Contract {
  parameter: { name: string; description: string; description_with_default: string };
  names: { usable: string[]; unusable: string[] };
  sentences: { not_connected: string };
  not_connected: {
    names: string;
    parameter: string;
    parameter_with_default: string;
    cases: (Contract["cases"][number] & { not_connected: string[] })[];
  };
  urls: { cases: { given: string; shown: string | null }[] };
  tools: { use: Record<string, "read" | "write" | "none"> };
  cases: {
    name: string;
    connections: string[];
    default: string | null;
    tool: string;
    read_only: boolean;
    server: string | null;
    expect: { server?: string; error?: string };
  }[];
}

const contract = JSON.parse(
  readFileSync(fileURLToPath(new URL("../../../../contract/server-selection.json", import.meta.url)), "utf8"),
) as Contract;

/** A Galaxy that answers every history listing with histories named after itself, one by default. */
function galaxy(name: string, seen: string[], count = 1): GalaxyContext {
  return createGalaxyContext({
    baseUrl: `https://${name}.example`,
    apiKey: `key-${name}`,
    serverVersion: "26.1",
    fetchImpl: async (input, init) => {
      const request = input instanceof Request ? input : new Request(input, init);
      seen.push(`${request.method} ${new URL(request.url).host} ${request.headers.get("x-api-key")}`);
      return Response.json(
        Array.from({ length: count }, (_, index) => ({ id: `h-${name}${index ? `-${index}` : ""}`, name: `History on ${name}`, deleted: false })),
      );
    },
  });
}

async function connect(given: Parameters<typeof buildServer>[0], options?: ServerOptions): Promise<Client> {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(given, options).connect(serverSide);
  const client = new Client({ name: "servers-test", version: "0" });
  await client.connect(clientSide);
  return client;
}

const properties = (tool: { inputSchema: { properties?: object } }) => Object.keys(tool.inputSchema.properties ?? {});
const text = (result: Awaited<ReturnType<Client["callTool"]>>) => (result.content as { text: string }[])[0]!.text;

describe("choosing a Galaxy for a call", () => {
  it.each(contract.cases)("$name", ({ connections, default: defaultName, tool, read_only, server, expect: expected }) => {
    const picked = pickServer(
      { names: connections, ...(defaultName !== null && { defaultName }) },
      { tool, readOnly: read_only, ...(server !== null && { server }) },
    );
    expect(picked).toEqual(expected);
  });

  it.each(contract.not_connected.cases)("$name", ({ connections, not_connected, default: defaultName, tool, read_only, server, expect: expected }) => {
    const picked = pickServer(
      { names: connections, notConnected: new Map(not_connected.map((name) => [name, {}])), ...(defaultName !== null && { defaultName }) },
      { tool, readOnly: read_only, ...(server !== null && { server }) },
    );
    expect(picked).toEqual(expected);
  });

  it("says in the parameter which Galaxies are not connected, in the contract's words", () => {
    const { names, parameter, parameter_with_default } = contract.not_connected;
    const fill = (template: string) =>
      template
        .replace("{names}", names.replace("{connected}", "us").replace("{not_connected}", "eu"))
        .replace("{default}", "us");
    const described = (defaultName?: string) =>
      (serverShape({ names: ["us", "eu"], notConnected: new Map([["eu", {}]]), ...(defaultName && { defaultName }) })[contract.parameter.name] as { description?: string }).description;
    expect(described()).toBe(fill(parameter));
    expect(described("eu")).toBe(fill(parameter));
    expect(described("us")).toBe(fill(parameter_with_default));
  });

  it("describes the parameter in the contract's words", () => {
    const fill = (template: string) => template.replace("{aliases}", "us, eu").replace("{default}", "us");
    const described = (defaultName?: string) =>
      (serverShape({ names: ["us", "eu"], ...(defaultName && { defaultName }) })[contract.parameter.name] as { description?: string }).description;
    expect(described()).toBe(fill(contract.parameter.description));
    expect(described("us")).toBe(fill(contract.parameter.description_with_default));
  });

  it.each(contract.urls.cases)("shows $given as $shown", ({ given, shown }) => {
    expect(shownUrl(given)).toBe(shown);
  });

  it.each(contract.urls.cases)("shows $given as $shown through the context it configures", ({ given, shown }) => {
    expect(shownUrl(createGalaxyContext({ baseUrl: given, apiKey: "k" }).baseUrl!)).toBe(shown);
  });

  it("takes a Galaxy's host or an alias as a name, as the contract lists them", () => {
    expect(contract.names.usable.filter((name) => !isUsableName(name))).toEqual([]);
    expect(contract.names.unusable.filter(isUsableName)).toEqual([]);
  });
});

describe("what each tool does with Galaxy", () => {
  it("is the contract's for every tool, and only a tool that reaches Galaxy takes server", async () => {
    const client = await connect({ us: galaxy("us", []), eu: galaxy("eu", []) }, { apps: true, defaultServer: "us" });
    const { tools } = await client.listTools();
    for (const tool of tools) {
      const expected = contract.tools.use[tool.name];
      expect(expected, tool.name).toBeDefined();
      expect(galaxyUse(tool.name), tool.name).toBe(expected);
      expect(properties(tool).includes("server"), tool.name).toBe(expected !== "none");
    }
  });

  it("lets download_dataset, which only reads Galaxy, use the default", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { defaultServer: "us" });
    const result = await client.callTool({ name: "download_dataset", arguments: { dataset_id: "d1" } });
    expect(text(result)).not.toContain("Pass server");
    expect(seen.length).toBeGreaterThan(0);
    expect(seen.every((call) => call.includes("us.example"))).toBe(true);
  });

  it("refuses server on a tool that never reaches Galaxy", async () => {
    const client = await connect({ us: galaxy("us", []), eu: galaxy("eu", []) }, { defaultServer: "us" });
    const refused = await client.callTool({ name: "search_iwc_workflows", arguments: { query: "rna", server: "eu" } });
    expect(refused.isError).toBe(true);
  });
});

describe("a server over several Galaxies", () => {
  it("is unchanged over one Galaxy: no server parameter, no server in a result", async () => {
    const seen: string[] = [];
    const one = await connect(galaxy("us", seen));
    const named = await connect({ us: galaxy("us", seen) });
    const noneLost = await connect(galaxy("us", seen), { notConnected: {} });
    const [plain, single, unchanged] = await Promise.all([one.listTools(), named.listTools(), noneLost.listTools()]);
    expect(single).toEqual(plain);
    expect(unchanged).toEqual(plain);
    expect(plain.tools.some((tool) => properties(tool).includes("server"))).toBe(false);
    const result = JSON.parse(text(await named.callTool({ name: "get_histories", arguments: {} })));
    expect(result).not.toHaveProperty("server");
  });

  it("gives every tool that reaches Galaxy the same optional server parameter and nothing else", async () => {
    const seen: string[] = [];
    const plain = (await (await connect(galaxy("us", seen))).listTools()).tools;
    const several = (await (await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { apps: false })).listTools()).tools;
    expect(several.map((tool) => tool.name)).toEqual(plain.map((tool) => tool.name));
    for (const [index, tool] of several.entries()) {
      const extra = contract.tools.use[tool.name] === "none" ? [] : ["server"];
      expect(properties(tool)).toEqual([...properties(plain[index]!), ...extra]);
      expect(tool.inputSchema.required ?? []).not.toContain("server");
      expect(tool.description).toBe(plain[index]!.description);
    }
  });

  it("sends a call to the Galaxy it names, with that Galaxy's key, and says which answered", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { defaultServer: "us" });
    const eu = JSON.parse(text(await client.callTool({ name: "get_histories", arguments: { server: "eu" } })));
    expect(eu).toMatchObject({ success: true, server: "eu", data: [{ id: "h-eu" }] });
    const fallback = JSON.parse(text(await client.callTool({ name: "get_histories", arguments: {} })));
    expect(fallback).toMatchObject({ server: "us", data: [{ id: "h-us" }] });
    expect(seen).toEqual(["GET eu.example key-eu", "GET us.example key-us"]);
  });

  it("refuses a write that names no Galaxy before anything is sent", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { defaultServer: "us" });
    const refused = await client.callTool({ name: "create_history", arguments: { history_name: "x" } });
    expect(refused.isError).toBe(true);
    expect(text(refused)).toBe(
      "Error calling tool 'create_history': Several Galaxies are connected (us, eu). Pass server to choose one for create_history.",
    );
    const unknown = await client.callTool({ name: "get_histories", arguments: { server: "au" } });
    expect(text(unknown)).toBe(`Error calling tool 'get_histories': Unknown server "au". Connected: us, eu.`);
    expect(seen).toEqual([]);
  });

  it("can take the parameter over one named Galaxy, where it stays optional", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen) }, { serverParameter: "always" });
    const { tools } = await client.listTools();
    expect(tools.every((tool) => properties(tool).includes("server") === (contract.tools.use[tool.name] !== "none"))).toBe(true);
    const result = JSON.parse(text(await client.callTool({ name: "get_histories", arguments: {} })));
    expect(result).toMatchObject({ success: true, server: "us" });
  });

  it("lets a card show which Galaxy its result came from and page through that one only", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen, 2), eu: galaxy("eu", seen, 2) }, { apps: true, defaultServer: "us" });
    const resource = await client.readResource({ uri: HISTORIES_CARD_URI });
    const card = runCard((resource.contents[0] as { text: string }).text);
    await card.initialize();
    const opening = { server: "eu", limit: 1 };
    const opened = await client.callTool({ name: "show_histories", arguments: opening });
    await card.deliver({ method: "ui/notifications/tool-input", params: { arguments: opening } });
    await card.deliver({ method: "ui/notifications/tool-result", params: opened });
    expect(card.origin()).toBe("eu.example");
    void card.click("Show more");
    const paged = card.sent.at(-1)!.params as { name: string; arguments: Record<string, unknown> };
    expect(paged).toEqual({ name: "get_histories", arguments: { server: "eu", limit: 20, offset: 1 } });
    // What the card asks for goes to the Galaxy it came from, never to the default.
    expect(JSON.parse(text(await client.callTool(paged)))).toMatchObject({ success: true, server: "eu", data: [{ id: "h-eu-1" }] });
    expect(seen.every((call) => call.includes("eu.example"))).toBe(true);
  });

  it("names the connection on a card when two connections share a Galaxy", async () => {
    const at = (apiKey: string) => createGalaxyContext({ baseUrl: "https://same.example", apiKey, serverVersion: "26.1", fetchImpl: async () => Response.json([]) });
    const client = await connect({ mine: at("k1"), lab: at("k2"), eu: galaxy("eu", []) }, { apps: true, defaultServer: "mine" });
    const page = ((await client.readResource({ uri: HISTORIES_CARD_URI })).contents[0] as { text: string }).text;
    const labelled = async (server: string) => {
      const card = runCard(page);
      await card.initialize();
      const answer = { success: true, data: [], pagination: { total_items: 0, has_next: false, next_offset: null }, server };
      await card.deliver({ method: "ui/notifications/tool-result", params: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
      return card.origin();
    };
    expect(await labelled("lab")).toBe("lab \u00b7 same.example");
    expect(await labelled("mine")).toBe("mine \u00b7 same.example");
    expect(await labelled("eu")).toBe("eu.example");
  });

  it("keeps a result within the output budget with its server named", async () => {
    // 100 datasets whose page, without a server named, is exactly the budget.
    const listing = (padding: number, extra: number) =>
      Array.from({ length: 100 }, (_, index) => ({
        id: `d${index}`, hid: index + 1, name: "x".repeat(padding + (index ? 0 : extra)),
        history_content_type: "dataset", extension: "txt", state: "ok",
      }));
    const over = (rows: object[]) =>
      createGalaxyContext({
        baseUrl: "https://eu.example", apiKey: "k", serverVersion: "26.1",
        fetchImpl: async () => Response.json({ contents: rows, stats: { total_matches: rows.length } }),
      });
    const sized = async (given: Parameters<typeof buildServer>[0], args: Record<string, unknown> = {}) =>
      text(await (await connect(given)).callTool({ name: "get_history_contents", arguments: { history_id: "h1", limit: 100, ...args } }));
    const room = OUTPUT_BUDGET_BYTES - (await sized(over(listing(0, 0)))).length;
    const exact = listing(Math.floor(room / 100), room % 100);
    expect((await sized(over(exact))).length).toBe(OUTPUT_BUDGET_BYTES);
    const named = await sized({ us: galaxy("us", []), eu: over(exact) }, { server: "eu" });
    expect(named.length).toBeLessThanOrEqual(OUTPUT_BUDGET_BYTES);
    expect(JSON.parse(named)).toMatchObject({ success: true, server: "eu" });
  });

  it("sends a write that names a Galaxy there, and nowhere else", async () => {
    const seen: string[] = [];
    const client = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { defaultServer: "us" });
    const made = JSON.parse(text(await client.callTool({ name: "create_history", arguments: { history_name: "x", server: "eu" } })));
    expect(made).toMatchObject({ success: true, server: "eu" });
    expect(seen).toContain("POST eu.example key-eu");
    expect(seen.every((call) => call.includes("eu.example"))).toBe(true);
  });

  it("shows datasets from the Galaxy named, or the default, and says which", async () => {
    const seen: string[] = [];
    const datasets = (name: string) =>
      createGalaxyContext({
        baseUrl: `https://${name}.example`, apiKey: `key-${name}`, serverVersion: "26.1",
        fetchImpl: async (input, init) => {
          const request = input instanceof Request ? input : new Request(input, init);
          seen.push(new URL(request.url).host);
          return Response.json([{ id: "d1", hid: 1, name: `reads on ${name}`, history_content_type: "dataset", extension: "txt", state: "ok", accessible: true }]);
        },
      });
    const client = await connect({ us: datasets("us"), eu: datasets("eu") }, { apps: true, defaultServer: "us" });
    const shown = (args: Record<string, unknown>) =>
      client.callTool({ name: "show_datasets", arguments: { history_id: "h1", dataset_ids: ["d1"], ...args } });
    const eu = JSON.parse(text(await shown({ server: "eu" })));
    expect(eu).toMatchObject({ success: true, server: "eu", data: { selected: [{ id: "d1", dataset: { name: "reads on eu" } }] } });
    expect(seen).toEqual(["eu.example"]);
    const fallback = JSON.parse(text(await shown({})));
    expect(fallback).toMatchObject({ success: true, server: "us", data: { selected: [{ id: "d1", dataset: { name: "reads on us" } }] } });
    expect(seen).toEqual(["eu.example", "us.example"]);
  });

  it("lists its connections, the default marked, and never their keys", async () => {
    const seen: string[] = [];
    const listed = async (client: Client) => {
      const tool = (await client.listTools()).tools.find((candidate) => candidate.name === "get_galaxy_connections")!;
      expect(properties(tool)).toEqual([]);
      expect(tool.annotations?.readOnlyHint).toBe(true);
      const result = await client.callTool({ name: "get_galaxy_connections", arguments: {} });
      expect(text(result)).not.toContain("key-");
      const answer = JSON.parse(text(result));
      expect(answer).not.toHaveProperty("server");
      return answer.data.connections;
    };
    expect(await listed(await connect(galaxy("us", seen)))).toEqual([
      { server: "default", url: "https://us.example/", default: true, connected: true },
    ]);
    const several = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) }, { defaultServer: "us" });
    expect(await listed(several)).toEqual([
      { server: "us", url: "https://us.example/", default: true, connected: true },
      { server: "eu", url: "https://eu.example/", default: false, connected: true },
    ]);
    const refused = await several.callTool({ name: "get_galaxy_connections", arguments: { server: "eu" } });
    expect(refused.isError).toBe(true);
    // With no default, reads have to name a Galaxy too, so none is marked.
    const undecided = await connect({ us: galaxy("us", seen), eu: galaxy("eu", seen) });
    expect((await listed(undecided)).map((entry: { default: boolean }) => entry.default)).toEqual([false, false]);
    expect(seen).toEqual([]);
  });

  it("lists a Galaxy's address without the credentials or query it was given with", async () => {
    const context = createGalaxyContext({
      baseUrl: "https://someone:hunter2@us.example/galaxy/?key=abc#frag",
      apiKey: "key-us",
      serverVersion: "26.1",
    });
    const client = await connect(context);
    const result = await client.callTool({ name: "get_galaxy_connections", arguments: {} });
    expect(JSON.parse(text(result)).data.connections[0].url).toBe("https://us.example/galaxy/");
    for (const secret of ["someone", "hunter2", "abc", "frag", "key-us"]) expect(text(result)).not.toContain(secret);
  });

  it("lists a Galaxy it cannot use after the connected ones, and refuses a call that picks it before anything is sent", async () => {
    const seen: string[] = [];
    const hint = "The user can sign in again from the connection page.";
    const client = await connect(
      { us: galaxy("us", seen) },
      {
        apps: true,
        defaultServer: "eu",
        notConnected: { eu: { url: "https://someone:hunter2@EU.example/galaxy?key=abc", hint }, au: { url: "https://au.example" } },
      },
    );
    const listed = JSON.parse(text(await client.callTool({ name: "get_galaxy_connections", arguments: {} })));
    expect(listed.data.connections).toEqual([
      { server: "us", url: "https://us.example/", default: false, connected: true },
      { server: "eu", url: "https://eu.example/galaxy/", default: true, connected: false, hint },
      { server: "au", url: "https://au.example/", default: false, connected: false },
    ]);
    expect(listed.message).toBe("1 of 3 Galaxy connection(s) connected: us");
    const refusal = `${contract.sentences.not_connected} ${hint}`;
    for (const [name, args] of [
      ["get_histories", { server: "eu" }],
      ["show_histories", { server: "eu" }],
      ["show_datasets", { history_id: "h1", dataset_ids: ["d1"], server: "eu" }],
      ["create_history", { history_name: "x", server: "eu" }],
    ] as const) {
      const refused = await client.callTool({ name, arguments: args });
      expect(refused.isError).toBe(true);
      expect(text(refused)).toBe(`Error calling tool '${name}': ${refusal}`);
    }
    // A read that fell to the default is told what it can name instead.
    for (const name of ["get_histories", "show_histories"]) {
      const fallen = await client.callTool({ name, arguments: {} });
      expect(text(fallen)).toBe(`Error calling tool '${name}': ${contract.sentences.not_connected} The default is eu. ${hint} Connected: us. Not connected now: eu, au. Pass server to choose one for ${name}.`);
    }
    const bare = await client.callTool({ name: "get_histories", arguments: { server: "au" } });
    expect(text(bare)).toBe(`Error calling tool 'get_histories': ${contract.sentences.not_connected}`);
    const write = await client.callTool({ name: "create_history", arguments: { history_name: "x" } });
    expect(text(write)).toBe(
      "Error calling tool 'create_history': Connected: us. Not connected now: eu, au. Pass server to choose one for create_history.",
    );
    expect(seen).toEqual([]);
    const us = JSON.parse(text(await client.callTool({ name: "get_histories", arguments: { server: "us" } })));
    expect(us).toMatchObject({ success: true, server: "us", data: [{ id: "h-us" }] });
    expect(seen).toEqual(["GET us.example key-us"]);
  });

  it("serves a user none of whose Galaxies is connected: lists them and refuses every call to Galaxy", async () => {
    const hint = "The user can sign in again from the connection page.";
    const client = await connect({}, { apps: true, notConnected: { eu: { url: "https://eu.example", hint } } });
    const listed = JSON.parse(text(await client.callTool({ name: "get_galaxy_connections", arguments: {} })));
    expect(listed.data.connections).toEqual([{ server: "eu", url: "https://eu.example/", default: true, connected: false, hint }]);
    expect(listed.message).toBe("Not connected to any Galaxy.");
    const needed: Record<string, object> = { create_history: { history_name: "x" }, show_datasets: { history_id: "h1", dataset_ids: ["d1"] } };
    for (const name of ["get_histories", "show_histories", "show_datasets", "create_history"]) {
      for (const named of [{}, { server: "eu" }]) {
        const refused = await client.callTool({ name, arguments: { ...named, ...needed[name] } });
        expect(text(refused)).toBe(`Error calling tool '${name}': ${contract.sentences.not_connected} ${hint}`);
      }
    }
  });

  describe("with no Galaxy connected", () => {
    afterEach(() => {
      vi.unstubAllGlobals();
      __resetIwcCacheForTest();
    });

    it("still answers the tools that never reach Galaxy, from IWC and quay.io only", async () => {
      __resetIwcCacheForTest();
      const hosts: string[] = [];
      vi.stubGlobal("fetch", async (input: Request | URL | string) => {
        const url = new URL(input instanceof Request ? input.url : String(input));
        hosts.push(url.host);
        return url.host === "quay.io" ? Response.json({ tags: { "1.17--h0_0": {} } }) : Response.json([{ workflows: [{ trsID: "#workflow/example/main", definition: { name: "RNA example" } }] }]);
      });
      const client = await connect({}, { notConnected: { eu: { url: "https://eu.example" } } });
      for (const [name, args] of [
        ["get_iwc_workflows", {}],
        ["search_iwc_workflows", { query: "rna" }],
        ["recommend_iwc_workflows", { intent: "rna" }],
        ["get_iwc_workflow_details", { trs_id: "#workflow/example/main" }],
        ["recommend_biocontainer", { packages: ["samtools=1.17"] }],
      ] as const) {
        const answer = JSON.parse(text(await client.callTool({ name, arguments: args })));
        expect(answer.success).toBe(true);
      }
      expect([...new Set(hosts)].sort()).toEqual(["iwc.galaxyproject.org", "quay.io"]);
    });
  });

  it("refuses names a model could not type back, and a default that is not connected", () => {
    const seen: string[] = [];
    expect(() => buildServer({ "US East": galaxy("us", seen) })).toThrow(/not a usable server name/);
    expect(() => buildServer({ us: galaxy("us", seen) }, { defaultServer: "eu" })).toThrow(/is not one of: us/);
    expect(() => buildServer({})).toThrow(/at least one Galaxy/);
  });

  it("refuses a Galaxy that is not connected under a name it could not take, or one already connected", () => {
    const seen: string[] = [];
    const lost = { url: "https://eu.example" };
    expect(() => buildServer({ us: galaxy("us", seen) }, { notConnected: { "EU West": lost } })).toThrow(/not a usable server name/);
    expect(() => buildServer({ us: galaxy("us", seen) }, { notConnected: { us: lost } })).toThrow(/"us" is both connected and in notConnected/);
    expect(() => buildServer(galaxy("us", seen), { notConnected: { eu: lost } })).toThrow(/by name too/);
    expect(() => buildServer({ us: galaxy("us", seen) }, { notConnected: { eu: lost }, defaultServer: "au" })).toThrow(/is not one of: us, eu/);
  });
});
