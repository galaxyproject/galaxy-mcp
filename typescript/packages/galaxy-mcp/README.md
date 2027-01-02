# @galaxyproject/galaxy-mcp

A [Model Context Protocol](https://modelcontextprotocol.io) server (Node) that
exposes [Galaxy](https://galaxyproject.org/) agent operations -- histories,
datasets, tools, workflows, pages, and the IWC catalog -- as MCP tools over stdio or
Streamable HTTP. Built
on [`@galaxyproject/galaxy-ops`](https://www.npmjs.com/package/@galaxyproject/galaxy-ops).

## Install / run

```bash
GALAXY_URL=https://usegalaxy.org/ GALAXY_API_KEY=your-api-key \
  npx @galaxyproject/galaxy-mcp
# -> "galaxy-mcp: connected on stdio"
```

Requires Node.js `>=22.19`. The server reads `GALAXY_URL` and `GALAXY_API_KEY`
from the environment and speaks MCP over stdio.

## Use with an MCP client

For example, in Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "galaxy": {
      "command": "npx",
      "args": ["-y", "@galaxyproject/galaxy-mcp"],
      "env": {
        "GALAXY_URL": "https://usegalaxy.org/",
        "GALAXY_API_KEY": "your-api-key"
      }
    }
  }
}
```

Every operation is registered as an MCP tool; read-only operations are flagged
with `readOnlyHint`.

## Serving over HTTP

```bash
GALAXY_URL=https://usegalaxy.org/ GALAXY_API_KEY=your-api-key \
  npx @galaxyproject/galaxy-mcp --transport streamable-http --port 8000
# -> "galaxy-mcp: listening on http://127.0.0.1:8000/"
```

The flags and environment variables are the [Python server's](https://github.com/galaxyproject/galaxy-mcp/tree/main/python#serving-over-http):
`--transport` / `GALAXY_MCP_TRANSPORT`, `--host` / `GALAXY_MCP_HOST` (default
`127.0.0.1`), `--port` / `GALAXY_MCP_PORT` (default `8000`) and `--path` /
`GALAXY_MCP_HTTP_PATH` (default `/`). Requests are stateless: each POST is answered
on its own, so there is no MCP session, `GET` and `DELETE` are not served, and the
server sends nothing outside the response to a request. None of the tools need more.

There is no OAuth on this server yet, so every caller acts with the configured
`GALAXY_API_KEY`. It applies the same guards the Python server applies without OAuth:

- **Loopback by default.** Binding to any other address is refused unless
  `--allow-unauthenticated` (`GALAXY_MCP_ALLOW_UNAUTHENTICATED=1`) says something
  else controls who can reach the listener, such as a container port published only
  to loopback or an authenticating reverse proxy.
- **Host and Origin checks.** Requests must carry a loopback `Host`, and browser
  requests are only answered for pages served from the same machine. Add names with
  `GALAXY_MCP_ALLOWED_HOSTS` and `GALAXY_MCP_ALLOWED_ORIGINS` (comma-separated; `*`
  disables the check).
- **No server-filesystem access.** `upload_file` and `download_dataset` with
  `file_path` would use paths on the machine running the server, so they are refused
  over HTTP. A trusted single-user deployment can turn them back on with
  `GALAXY_MCP_ALLOW_LOCAL_FILES=1`.

The older HTTP+SSE transport the Python server also offers (`--transport sse`) is deprecated
in MCP and not provided here.

## Use as a library

A program that builds the server itself, for example to serve it behind its own
authentication, imports it instead of running the command:

```ts
import { createGalaxyContext } from "@galaxyproject/galaxy-ops";
import { buildServer, createHttpHandler } from "@galaxyproject/galaxy-mcp";

const handle = createHttpHandler({
  path: "/mcp",
  allowedHosts: new Set(["mcp.example.org"]),
  allowedOrigins: new Set(),
  newServer: (req) =>
    buildServer(createGalaxyContext({ baseUrl: "https://usegalaxy.org", apiKey: keyFor(req) }), {
      allowLocalFiles: false,
    }),
});
```

`buildServer` returns an MCP server for one Galaxy context, and `createHttpHandler` answers
Streamable HTTP requests with the Host and Origin checks above. `newServer` is called once per
request with that request, so an embedder can build the server for the caller its own
authentication identified (`keyFor` above stands for that lookup). Turn away a caller it cannot
identify with its own 401 before the request reaches the handler: a throw from `newServer` is
answered with 500 and logged as a failure. The package also exports `startHttpServer`, `httpConfig`,
`HttpStartupError`, `toolNames`, `toolAnnotations`, `checkToolFilter`, `TOOL_TAGS` and the
`ALLOW_LOCAL_FILES_ENV`, `APPS_ENV`, `INCLUDE_TAGS_ENV`, `EXCLUDE_TAGS_ENV` and `EXCLUDE_TOOLS_ENV`
variable names, with their types.

## Cards (MCP Apps)

With `GALAXY_MCP_APPS=1` the server also offers cards for
[MCP Apps](https://github.com/modelcontextprotocol/ext-apps) hosts, over either transport.
They are off by default, which keeps the tool list identical to the Python server's.

| Tool | Card |
| --- | --- |
| `show_histories` | The user's histories. Returns what `get_histories` returns. |
| `show_history` | One history's datasets and collections, titled with its name. Returns what `get_history_contents` returns, plus the name as `history_name`. |
| `show_datasets` | Only the datasets an agent chose, in its order, with an optional caption shown as the assistant's note. Given one id, it opens on that dataset. |

Reads stay card-free. An agent looks things up with `get_*` and calls a `show_*` tool only when the
user wants to see something, at most once per reply. To show "the latest successful datasets", for
example, it reads with `get_history_contents(order="create_time-dsc")`, picks the datasets whose
state is `ok`, and passes their ids to `show_datasets`. Galaxy supplies every name and state. An id
that is not in the history, or that the user cannot access, is shown as such.

A card shows five rows, and Show more reveals rows it already holds before it fetches the next page.
Show less hides rows again, and Collapse leaves only the header with the card's scope and count. Rows
open into their details within the card, and Full screen appears where the host offers it.

An opened dataset in the ok state also shows what it holds, from `get_dataset_details` or, for a
figure, from its file:

- text as up to its first 20 lines. Reading more is the agent's job.
- a `png`, `jpg`, `jpeg`, `gif`, `webp`, `bmp` or `svg` image, or a `pdf` a page at a time, of up to
  10 MB, on white in either theme. Scans compressed as JPEG 2000, JBIG2 or CCITT, and some older
  Chinese, Japanese and Korean fonts, cannot be drawn; the card then says that parts are missing.
- for a datatype with no text preview, such as BAM, Galaxy's reason. A preview Galaxy failed to read
  can be retried.

A dataset of datatype `html` is not read: the card says it is an HTML report, and points to Open in
Galaxy where that link is shown. Other datatypes built on HTML, such as `ludwig_report.html`, are
read as text: up to their first 20 lines.

Open in Galaxy opens the dataset's page where the host opens links, at the address
`get_galaxy_connections` shows; a Galaxy whose address is not shown gets no link. When the host
refuses to open the link, the card shows its address.

A card is a self-contained page with no external resources. It reads only through tool calls the
host relays, so it never holds a Galaxy credential, and the server declares that it may call only
the reads it pages through, `get_dataset_details`, `read_dataset_bytes` and `read_pdf_library`; hosts
that honour `_meta.ui.visibility` enforce this. The last two are for the cards alone, and hand over a
file in pieces of 96 KB, as structured content, which hosts with MCP Apps keep out of the model's
context: a figure's own, and [PDF.js](https://mozilla.github.io/pdf.js/), which a card takes only when
it opens a PDF. Hiding `read_pdf_library` leaves the cards without PDFs, and hiding
`read_dataset_bytes` without any figure. Hosts without MCP Apps just see the `show_*` tools' results.

This package carries PDF.js as `dist/pdf-library.json.gz`, so a new version of it arrives with a new
version of this package; `dist/pdf-library.LICENSE.txt` names the version and its licences. A program
that bundles this package into a file of its own needs a copy of `pdf-library.json.gz` beside that
file to show PDFs.

## Hiding tools

A deployment can hide tools, with the same variables as the Python server. A hidden tool is not
registered, so it is neither listed nor callable.

```bash
export GALAXY_MCP_INCLUDE_TAGS="core,histories"   # show only tools carrying one of these
export GALAXY_MCP_EXCLUDE_TAGS="write"            # then drop any tool carrying one of these
export GALAXY_MCP_EXCLUDE_TOOLS="list_history_ids,get_tool_panel"   # then drop these by name
```

Each tool has the Python server's three tags: a family (`connection`, `user`, `histories`,
`datasets`, `jobs`, `tools`, `workflows`, `iwc`, `pages`), `read` or `write`, and a tier (`core`,
`extended` or `niche`). A card tool has the tags of the read it shows. `buildServer` takes the same
filters as `includeTags`, `excludeTags` and `excludeTools`.

A name no tool has stops the server at startup, so a misspelling does not leave the tool shown.
The Python server checks this list against its own tools, so `show_histories`, `show_history`,
`show_datasets`, `read_dataset_bytes` and `read_pdf_library`, which only this server has, stop it at
startup.
With the cards on, so does hiding a tool a shown card pages through, such as `get_history_contents`
for `show_history`: hide the card too, or leave the tool shown. `get_dataset_details` can be hidden:
an opened dataset then shows its details, and an HTML report the line that says it is one. Without the cards any tool can be hidden. An embedder can call `checkToolFilter` to make the same check before serving.

For a leaner catalog, set only `GALAXY_MCP_EXCLUDE_TAGS=pages` and
`GALAXY_MCP_EXCLUDE_TOOLS=get_tool_panel,list_history_ids,get_iwc_workflows`. This hides Galaxy
Pages, tool-panel browsing, and two listings already covered: `get_histories` returns history ids,
and `search_iwc_workflows` finds IWC workflows.

## Tool arguments

Parameters are spelled the way the [Python MCP server](https://github.com/galaxyproject/galaxy-mcp/tree/main/python)
spells them -- `history_id`, `tool_id`, `io_details` -- so one `tools/call` payload
works against either server:

```json
{
  "method": "tools/call",
  "params": {
    "name": "get_history_details",
    "arguments": { "history_id": "f2db41e1fa331b3e" }
  }
}
```

Keys *inside* an object-valued argument -- a workflow's `inputs`, a user tool's
`representation` -- are your own data and are sent to Galaxy exactly as written.

Every tool is closed to arguments it does not declare, exactly as the Python
server's schemas are, so a name nobody asked for is refused rather than dropped:

```
Unrecognized parameter: "historyId" -- did you mean "history_id"?
```

Since 0.2.0 the camelCase names used by
[`@galaxyproject/galaxy-ops`](https://www.npmjs.com/package/@galaxyproject/galaxy-ops)
are therefore not parameters of this server. Importing an op from that package
still uses camelCase, and `galaxy-cli`'s flags are unchanged.

A tool's description names its parameters in the spelling this server accepts
them, so a tool that tells you to pass `section_id` is telling you something you
can pass.

## Documentation

See the [TypeScript workspace README](https://github.com/galaxyproject/galaxy-mcp/tree/main/typescript#readme)
for the full list of operations exposed as tools.

## License

[MIT](https://github.com/galaxyproject/galaxy-mcp/blob/main/LICENSE)
