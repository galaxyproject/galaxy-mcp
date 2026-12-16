import { describe, expect, it } from "vitest";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { buildServer } from "../src/server";

// Nothing here reaches Galaxy: a call that gets that far fails at this fetch.
const ctx = createGalaxyContext({
  baseUrl: "http://galaxy.invalid",
  apiKey: "k",
  fetchImpl: async () => {
    throw new Error("no Galaxy in this test");
  },
});

async function connect(allowLocalFiles: boolean): Promise<Client> {
  const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
  await buildServer(ctx, { allowLocalFiles }).connect(serverSide);
  const client = new Client({ name: "local-files-test", version: "0" });
  await client.connect(clientSide);
  return client;
}

const text = (result: Awaited<ReturnType<Client["callTool"]>>) => JSON.stringify(result.content);

describe("tools that take a path on the server", () => {
  it.each([true, false])("list upload_file only when local files are on: %s", async (allowLocalFiles) => {
    const { tools } = await (await connect(allowLocalFiles)).listTools();
    const names = tools.map((tool) => tool.name);
    expect(names.includes("upload_file")).toBe(allowLocalFiles);
    expect(names).toContain("start_file_upload");
  });

  it("are refused with the Python server's sentence when local files are off", async () => {
    const client = await connect(false);
    const download = await client.callTool({ name: "download_dataset", arguments: { dataset_id: "d1", file_path: "/tmp/out" } });
    expect(download.isError).toBe(true);
    expect(download.content).toEqual([
      {
        type: "text",
        text:
          "Error calling tool 'download_dataset': download_dataset(file_path=...) is disabled over HTTP transports, " +
          "because the path would refer to the MCP server's filesystem rather than yours. Omit file_path to receive " +
          "the content in the response instead. Operators of a trusted single-user deployment can re-enable it with " +
          "GALAXY_MCP_ALLOW_LOCAL_FILES=1.",
      },
    ]);
  });

  it("let an empty file_path through, as Python does, since it writes nothing", async () => {
    const client = await connect(false);
    const result = await client.callTool({ name: "download_dataset", arguments: { dataset_id: "d1", file_path: "" } });
    expect(text(result)).not.toContain("disabled over HTTP");
  });

  it("are not refused when local files are on, as over stdio", async () => {
    const client = await connect(true);
    const result = await client.callTool({ name: "upload_file", arguments: { path: "/no/such/file" } });
    expect(text(result)).not.toContain("disabled over HTTP");
  });
});
