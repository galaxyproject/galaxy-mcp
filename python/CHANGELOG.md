# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

- Python 3.10 is no longer supported; galaxy-mcp now needs 3.11 or newer. 3.10 reached
  end of life on 2026-10-01, and Pillow 13, which carries a long run of security fixes,
  no longer installs on it.
- `get_history_contents` rows no longer carry `dataset_id`. It is the id of the Dataset
  under a history item, not of the item itself: no tool takes it, and passed where
  `id` belongs it names whichever item has that number rather than this one. Use `id`.
- `get_history_contents` refuses an `order` without a direction. A bare key was read as
  ascending here while Galaxy reads it as descending, so one request sorted two ways.
  `order` is one of Galaxy's sort keys for a history (`hid`, `create_time`,
  `update_time`, `name`, `extension`, `size`) with `-asc` or `-dsc`, e.g. `hid-asc`.
- `get_history_contents` rows are the contents index's summary view. Dataset rows are
  unchanged; collection rows gain `type_id` and `store_times_summary` and lose
  `model_class`, `populated` and `column_definitions`.
- Behaviour change: a `GALAXY_URL` from a `.env` file (in the working directory or any parent)
  is only used with the `GALAXY_API_KEY` from that same file. An exported `GALAXY_API_KEY` is
  only sent to an exported `GALAXY_URL`, or to a `url` passed to `connect()` along with a key.
  When the Galaxy would come from `.env` and the key from the environment, the server doesn't
  connect at startup and `connect()` refuses, saying to set `GALAXY_URL` in the environment or
  call `connect(url=..., api_key=...)`. That includes a `.env` holding both a URL and a key
  while a key is also exported: the exported key used to win and went to the `.env` URL; now
  it refuses rather than quietly switching keys. `connect(api_key=...)` without a `url` is
  likewise refused when the URL would come from `.env`, with or without OAuth. `${...}` is no
  longer expanded in a `.env`'s `GALAXY_URL` or `GALAXY_API_KEY`. `connect()` still reads
  `.env` again when credentials are missing, but only for those two values: it no longer
  merges the file into the environment, so it can't replace an exported `GALAXY_URL` or change
  other settings mid-run. An exported variable shadows the `.env`'s even when empty, and
  `PYTHON_DOTENV_DISABLED` is honoured. Unchanged: `GALAXY_URL` and `GALAXY_API_KEY` both in
  the same `.env`, both exported, an exported URL with the key in `.env`, and
  `connect(url=..., api_key=...)`.
- Behaviour change: besides `GALAXY_URL` and `GALAXY_API_KEY`, a `.env` now only supplies
  `GALAXY_MCP_DISCOVERY_MODE`, `GALAXY_MCP_INCLUDE_TAGS` and `GALAXY_MCP_EXCLUDE_TAGS`, applied
  once at startup without overriding the environment, and `${...}` is not expanded in any of
  its values. Every other setting -- the transport, host and port, `GALAXY_MCP_ALLOW_*` and
  `GALAXY_MCP_ALLOWED_*`, `GALAXY_MCP_EXTRA_ALLOWED_URLS`, the OAuth settings, proxy and
  CA-bundle variables, and FastMCP's own `FASTMCP_*` settings, which FastMCP read from `./.env`
  by itself -- used to take effect from whichever `.env` the server found, so a cloned
  repository could decide where requests went and who could reach the server. They now have to
  be exported or passed as flags, and the server logs the names of the ones it left out. A
  stdio launch now always runs over stdio. An HTTP deployment configured through `.env` needs
  to export its settings instead. Launches that import FastMCP first, such as
  `fastmcp run server.py`, still let FastMCP read `FASTMCP_*` from `./.env`, and the server
  warns when they did. To keep FastMCP off `./.env`, importing `galaxy_mcp` sets
  `FASTMCP_ENV_FILE` to the null device unless it is already exported; the process and its
  children keep that value, so a host that embeds the server should export its own.

### Added

- `create_collection` groups datasets already in a history into a new `list`, `paired` or
  `list:paired` collection (`POST /api/histories/{id}/contents`), so reads uploaded one file
  at a time can go to a workflow or a batch tool run as one input. Each element is an object:
  `{name, dataset}` for a list, `{name, forward, reverse}` per sample for `list:paired`, one
  `{forward, reverse}` for `paired`. Galaxy copies the datasets into the collection and the
  originals stay as they are. An element the collection type cannot take, a missing or
  repeated name, or more than 500 elements is refused before anything is sent.
- `run_tool`, `run_user_tool` and `create_history` take an optional `purpose`: why the run was
  submitted, or what the history is for, saved as an annotation so the reason stays next to the
  result in Galaxy. A run's purpose goes on the output datasets, in one batch update, and
  collections Galaxy's reply lists; a collection's counts only when Galaxy keeps it, which it
  does from 27.0. A history's is written straight after it is made, which works on any Galaxy.
  The annotation is prefixed `AI assistant: `. Leading and trailing whitespace is trimmed, and
  a blank purpose counts as none. One with a line break or other control character, or over 300
  characters for a run or 1000 for a history, is refused before anything is sent. The message
  gives how many outputs kept the purpose, or whether the history did; a purpose that is not
  saved never fails the run or the creation. `run_tool` and `run_user_tool` ask for a purpose
  on every analysis run, though it stays optional.
- `GALAXY_MCP_EXCLUDE_TOOLS` hides tools by name, after the tag filters, from both the list
  and direct calls. A name the server has no tool for stops it at startup.
- `import_workflow` imports a workflow from its definition: a `.ga` or Format2 dict, the
  same as a JSON object string, or Format2 YAML text. It posts to `POST /api/workflows`,
  with `fill_defaults` (default false) passed through, and answers with `missing_tools`:
  the tools the stored workflow uses that this Galaxy does not have, read back from its
  export, since Galaxy imports such a workflow without saying so. Until now the only way
  in was `import_workflow_from_iwc`, so a workflow an agent wrote could not be run through
  the server (#228).
- `invoke_workflow` takes `allow_tool_state_corrections`, Galaxy's own flag for running a
  workflow whose steps carry upgrade messages, such as a step whose tool version changed.
  Galaxy 26.2 and later no longer need it for a parameter that is only left unset
  (galaxyproject/galaxy#24825); an older Galaxy does. It defaults to false, as before (#228).
- `extract_workflow_from_history` turns jobs already run in a history into a stored
  workflow (`POST /api/workflows` with `from_history_id`), so a chain of tools can be invoked
  on other inputs with `invoke_workflow` instead of being re-run sample by sample. `job_ids`
  are encoded job ids and become the tool steps; `dataset_hids` and `collection_hids` are
  history item numbers, not ids -- Galaxy's form calls them `dataset_ids` and reads them as
  hids -- and become the inputs. An encoded id where a hid belongs, or an extraction that
  names nothing, is refused before anything is sent. The workflow's input slots are in the
  order the datasets and then the collections are listed in.
- `connect` takes `name` to keep a second Galaxy beside the current one instead of replacing
  it. A name is the Galaxy's host (`usegalaxy.eu`) or a shorter alias. While a session holds
  several, every other tool that reaches Galaxy takes an optional `server` and a result says which
  Galaxy answered; the IWC tools and `recommend_biocontainer` never reach Galaxy and take none. A
  read that names none uses the unnamed connection (`default`). If a failed connect or an
  eviction loses that connection, `default` is the operator's configured Galaxy when there is
  one, as with a single connection, or not connected; it is never a named Galaxy. Anything that
  changes Galaxy has to name one. With one connection nothing changes. The rule, and what each
  tool does with Galaxy, is `contract/server-selection.json`.
- `get_galaxy_connections` lists the Galaxies a session can use: for each, the name to pass as
  `server`, its URL, whether it is the default, and whether it is connected. It never returns a
  key, and a URL is shown without any user, password or query in it.
- `get_page` answers with `content_hash`, the hash Galaxy's page assistant uses over the
  editable source. Galaxy neither returns nor checks it; it is computed from the page as
  Galaxy sent it.
- `update_page` takes `section_heading` and `section_content` to replace one section by
  its heading line, as Galaxy's page editor does, and `expect_hash` to refuse a write
  when the page changed since it was read -- a read then the write, not one atomic
  request. The answer carries the page's new `content_hash`.
- `get_invocations` given an invocation id adds `job_states` and `outcome` (`failing`,
  `failed`, `cancelled`, `completed`), read from its jobs summary with one more request:
  Galaxy's `state` describes scheduling and reports `completed` for a run whose jobs
  failed. An invocation Galaxy marks failed is `failing` while its jobs still run, and one
  whose jobs someone deleted, with no failure, is `cancelled`. Listings are unchanged.
- `invoke_workflow(version=...)` runs a specific stored version of the workflow instead of the
  latest. Versions are numbered from 0, oldest first, which is the `version` that
  `get_workflow_details` reports and accepts. The input preflight reads that version's slots
  too, so inputs that are right for an older version aren't refused against the newest one's.
  A negative version is refused before anything is sent, since Galaxy would read it as a list
  index counted from the newest end. Without `version` the request is unchanged. A pinned run
  that fails names the version in its error.

### Changed

- `search_tools_by_name` returns what Galaxy's own search index (`GET /api/tools?q=`,
  which also reads help text and EDAM terms) finds for the query, in Galaxy's order, so a
  phrase describing the task finds tools too. Each tool is one row, its newest installed
  version (or the version a full versioned ID names), instead of a row per version. The
  tool whose ID is the query comes first. When the index request fails or finds nothing (a
  Galaxy whose search index has not been built yet), the tool listing is matched instead,
  one row per tool.

- `search_tools_by_keywords` searches Galaxy's index once per keyword, as Galaxy's own MCP
  server does, and returns the tools found, those whose name or description holds more of
  the keywords first. It no longer matches the file formats a tool accepts: that fetched
  the details of every tool that did not match by name, about 2,400 requests a call on
  usegalaxy.org.

- `import_workflow_from_iwc` posts to `POST /api/workflows`, as the TypeScript server
  does, instead of bioblend's deprecated `/api/workflows/upload`. Galaxy stores the
  workflow the same way.
- `run_tool` input description aligned with galaxy-ops: both list the batch form for
  mapping over a collection, `{"input_name": {"batch": true, "values": [{"src": "hdca", "id": "..."}]}}`,
  `map_over_type` for mapping over sub-collections, and flat `|`-joined keys for nested parameters.
- `get_history_contents` asks Galaxy for one filtered, sorted window and the count it
  matched, instead of fetching the whole history; a page over the output budget is cut,
  and its `pagination` names where to continue. A failure quotes the contents URL with
  its query. Any `order` other than `hid` goes out with `hid-asc` behind it, since Galaxy
  sorts by exactly the keys it is given and a sort on a key rows share would otherwise
  put the same item on two pages.
- `update_page` refuses, before anything is sent, content whose directives name an
  object by something other than an encoded id (a hid, a name). Galaxy already refuses
  those with a 400 when the page is stored, so what changes is the message. A section
  edit on a page authored as HTML is refused the same way.
- galaxy-mcp runs on FastMCP 4, which also speaks the sessionless 2026-07-28 MCP protocol
  that FastMCP 4 and MCP SDK v2 clients pick by default. On that protocol every request
  is its own session, so `connect(url=..., api_key=...)` can no longer keep a connection
  for the next call the way it does per MCP session. Over stdio there is only one client,
  so the connection is kept for the whole server process. Over HTTP nothing ties one call
  to the next, so `connect()` with a URL or key is refused there: sign in through OAuth,
  or set `GALAXY_URL` and `GALAXY_API_KEY` on the server. Clients on the older handshake
  protocols see no change, except against a server running stateless HTTP
  (`FASTMCP_STATELESS_HTTP`): it issues no sessions, so `connect()` with a URL or key is
  refused there too, where before it reported success and later calls quietly used the
  server's own `GALAXY_URL`. The TypeScript server has no `connect` tool and was never
  affected.

### Fixed

- `get_tool_input_template` gives the defaults the tool declares, and the conditional branch
  that is its default. Before, every number was `0`, every boolean `false`, every select its
  first choice and every conditional its first branch, so passing the template to `run_tool`
  ran the tool with other settings than its own, or was refused. Defaults have the shape
  that both `POST /api/tools` and the stricter `POST /api/jobs` take: numbers and columns as
  numbers, several choices as a list. (Galaxy 24.1 and older refuse a single column given
  as a number: write it as text there.) An optional parameter without a default, a dataset
  included, is `null` (unset); a required one is a placeholder to be filled in. A repeat
  shows only the instances the tool starts with, often none, instead of always one:
  `parameters` describes the params for adding one.
- `search_tools_by_name`, when it matches the tool listing (Galaxy's search index
  failed), also returns, after its substring matches, the tools whose name, ID
  and description hold every word of the query between them. A phrase that is no
  substring of any one of them, such as `count occurrences` for Count ("occurrences of
  each record"), found nothing. Punctuation around a word is ignored; a query with a
  single-character word finds no more.
- `download_dataset` no longer says that leaving out `file_path` returns the content. It never
  did; the tool now points to `get_dataset_details`, which previews text datasets.
- The code-mode instructions' `search_tools_by_name` example passed `name`; the parameter
  is `query`, so a model copying the example got a validation error.
- `upload_file` without a `history_id` picks the most recently used history before sending
  the file. Before, it sent every byte and Galaxy's fetch API then refused the missing
  history. An account with no history, or whose most recent history is archived, is refused
  with nothing sent.
- `upload_file` works when the path in `GALAXY_URL` has a `..` segment or a character that gets
  escaped when it is sent, such as a space. Before, the upload's address was checked against the
  path as typed, so Galaxy's own reply was refused and the upload failed.

## [1.12.0] - 2026-10-19

### Added

- `get_job_logs(job_id, log_bytes=4096)` reads a job's stdout and stderr: one
  `GET /api/jobs/{job_id}?full=true`, answered with only the six log fields the full record
  adds (`tool_stdout`, `tool_stderr`, `job_stdout`, `job_stderr`, `stdout`, `stderr`) and
  nothing the plain `get_job_details` read already has. The four `tool_*` and `job_*` fields
  are null until the job has written them and are then left out rather than returned empty;
  `stdout` and `stderr` are the older combined form Galaxy always answers as a string, so a
  job that has not run reads as those two, empty. A log longer than `log_bytes` keeps its
  first and last half, cut on line boundaries, with one line in the middle saying how many of
  how many bytes were omitted; the budget is in UTF-8 bytes and the cut never splits a
  multi-byte character.
  `log_bytes=0` returns every log uncut, and a negative value is refused before anything is
  sent. The same hex guard and the same answered-for-this-id check as `get_job_details` apply,
  and a 400 or 404 on the id reads as not found the same way. Ten golden cases pin it,
  including the cut's exact bytes through 2-, 3- and 4-byte text.
- `list_jobs` lists jobs a page at a time from Galaxy's job index, narrowed to one history,
  one state and a window of update time, sorted by update or create time, in the small
  `collection` view by default. It is the read an agent reconciling its own record of a history
  needs: the jobs updated since a time, in that history, by `limit` and `offset`. Galaxy puts no
  upper cap on `limit` and reports no total, so the result carries a count and no pagination
  block; a page shorter than `limit` is the last one. Galaxy filters the index by `history_id`
  without looking the history up, so the id of a history that does not exist answers with an
  empty page rather than a 404 -- the description says so and points at `get_history_details`
  for a reconcile that has to tell the two apart. A history the key cannot read is a 403, and
  an id Galaxy cannot decode a 400, which the tool follows with a hint of its own since the
  shared hint table has no 400 row.

- `get_invocations` can now walk a listing longer than one page. It takes `offset`, `sort_by`
  (`create_time` or `update_time`), `sort_desc` and `include_terminal`, all passed through to
  `/api/invocations`; the default request is unchanged. A `limit` above 100 is refused before
  anything is sent, with a sentence that names Galaxy's cap and the offset to page with, rather
  than letting Galaxy answer 400.

- `get_workflow_input_template` takes an optional `version`, counted the way `get_workflow_details`
  counts stored versions (0 is the oldest), and pins every read it makes to it -- the run model,
  the .ga export and the show the guide is built from -- so the run form of an older version can
  be read without mixing its slots with the latest version's docs. Left out, nothing changes. A
  version Galaxy does not have is Galaxy's own 400; a negative one is refused before anything is
  sent, because Galaxy would quietly serve some other version for it.

- `get_tool_details` takes an optional `tool_version`, so a tool can be described at the
  version a template was pinned to rather than at whichever version Galaxy picks for the id.
  Galaxy serves its newest installed version when the one asked for is missing, as a 200 with
  no word about it, so the tool refuses that answer by name instead of passing another
  version's parameters off as the pinned one. Without `tool_version` nothing changes.

- `get_user_tool(uuid)` reads one user-defined tool back by its UUID, with its full
  representation, through Galaxy's single-tool endpoint. Before this a caller holding a UUID from
  `list_user_tools` or `create_user_tool` had to page the whole list to find the one definition.
  A 404 and a value that is not a UUID both read as not found; the malformed one is refused
  before anything is sent, because Galaxy 26.0+ answers it with a 400 "Invalid UUID format"
  (older Galaxies with a 500 from the database driver), neither of which is a 404. The check
  accepts what Galaxy's own `uuid.UUID()` does, so the bare 32-digit, braced and `urn:uuid:`
  spellings find the tool as they already do for `delete_user_tool` and `run_user_tool`.

### Changed

- `get_job_details` takes a `job_id` as an alternative to `dataset_id`, so an agent holding
  the id of a job it started can read that job directly instead of going through one of its
  outputs. Exactly one of the two is required, and the tool refuses a call that gives neither
  or both before it asks Galaxy anything. The read is the plain job record on either path --
  state, exit code, tool id and version, params, inputs and outputs -- and the description
  now says so and points at `get_job_logs` for a job's stdout and stderr. A job id Galaxy
  answers 400 or 404 to -- one it cannot decode, or one it has no job for -- reads as not
  found, because the caller holding the id cannot act on the difference. Answers through a
  dataset are unchanged byte for byte; `dataset_id` is now optional in the tool's schema
  rather than required, and the signature is `dataset_id, history_id, job_id`, so a call that
  passed the history id positionally still does what it did.
- `get_job_details` by `job_id` and `get_invocations` by `invocation_id` refuse a value that is
  not hex before anything is sent, and refuse a 200 whose body is not a record carrying the id
  asked for. Galaxy's encoded ids are hex and it answers anything else with a 400 that both
  tools already reported as not found, so no answer changes; what changes is that a value such
  as `.` or `../histories`, which requests folds into `/api/jobs/` or `/api/histories`, is never
  sent, and the listing those paths answer with can no longer come back as a job or an
  invocation.

## [1.11.2] - 2026-10-12

### Fixed

- `get_collection_details` reported every element's `extension` as `''` and the collection's
  `state` as `'unknown'`. It read `extension` and `state`, which Galaxy never sends there; it now
  reads the element object's `file_ext` and the collection's `populated_state`. The TypeScript
  server had the same bug and is fixed alongside.
- `download_dataset` returned empty content on Galaxy 26.2 and later. bioblend downloads through
  the dataset's `download_url`, which there is the new `/download` route, and that route answers
  with a 302. GETs stop following redirects since 1.11.1, so the tool saved the empty redirect body
  and reported success. It now fetches `/api/datasets/{id}/display` directly, as the TypeScript op
  does, and treats any status other than 200 as an error instead of content. No redirects are
  followed. Released Galaxy versions serve `/display` as their `download_url` and were not affected.
- `download_dataset(file_path=...)` writes to a temporary file beside the target and moves it into
  place only once the download is complete, so a failed download leaves an existing file as it
  was. A 200 that hands the file to the web proxy (`X-Accel-Redirect`/`X-Sendfile`, an empty body
  when connected to Galaxy's application port) is now an error rather than an empty download.
- `file_path` is checked before anything is fetched, and some paths that plain `open()` accepted
  are now refused: anything that exists but is not a regular file (a device, FIFO or socket would
  otherwise be swapped for a regular file), a path ending in a separator, a symlink that does not
  resolve, and a writable file in a directory that is not writable (the temporary file needs that
  directory). Symlinks to files are still written through. Because the finished file is moved into
  place rather than written in place, an existing file gets a new inode and owner and loses any hard
  links; its permission bits are kept.
- Security: `upload_file`'s tus upload no longer follows redirects. tusclient sent its creation
  POST, PATCH and HEAD with requests' default `allow_redirects=True`, so a 3xx re-sent the API key
  to wherever `Location` pointed -- the last Python request that still did after 1.11.1. A 3xx
  (other than 304) on any tus request is now a final error naming the stripped target and saying
  to check `GALAXY_URL`, and it is never retried.
- Security: the upload no longer dials the host Galaxy's tus `Location` names. Galaxy builds that
  URL absolute from the Host it saw (or `X-Forwarded-Host`/`-Proto`), so behind a proxy it can be a
  different host from `GALAXY_URL`. The raw `Location` must be this Galaxy's
  `/api/upload/resumable_upload/<id>` route (one plain segment -- no `..`, escapes, backslashes
  or extra segments) and every later request goes to the configured origin with that path, so the
  key only ever reaches the configured Galaxy. Anything else is refused once, with no retry.
- A 401 or 403 on the upload now carries the same authentication/permission hint as other tools.
- `get_tool_citations` always answered zero citations: it read a `citations` key from
  `GET /api/tools/{id}`, which Galaxy never sends. It now reads `GET /api/tools/{id}/citations`,
  and each citation is Galaxy's `{"format": "bibtex", "content": ...}`. The tool show is still
  read first, for the name and version and so an unknown id still fails as not found. When
  Galaxy answers with an error entry instead -- its toolbox lost the id between the two reads,
  to a reload or another worker -- the call fails with Galaxy's text rather than counting it,
  and a reply that isn't a list fails rather than having its keys counted as citations.

## [1.11.1] - 2026-10-09

### Security

- Over the HTTP transports, `connect` only reaches the Galaxy in `GALAXY_URL` and any base URLs
  the operator lists in the new `GALAXY_MCP_EXTRA_ALLOWED_URLS`, matched exactly. Before this, an
  authenticated HTTP caller could pass any URL and a junk key, have the server request it, and read
  the reply back out of the connection error. `GALAXY_URL` is now required for HTTP use. stdio is
  unchanged: its caller is the operator.
- A failed connection over HTTP reports the HTTP status, not the body the remote host sent.
- Galaxy GET requests no longer follow redirects (bioblend already refused them on writes).
- A `.env` reloaded after startup can no longer send its `GALAXY_API_KEY` to a `GALAXY_URL` it
  replaced.
- A process serving HTTP never treats a tool call as the operator's, even when the call can't
  see its HTTP request. This applies to the `connect` allowlist, the local-file guard from 1.11.0
  and the OAuth rule against falling back to the operator's connection.

## [1.11.0] - 2026-10-05

### Security

Fixes [GHSA-8f3c-j762-q9q4](https://github.com/galaxyproject/galaxy-mcp/security/advisories/GHSA-8f3c-j762-q9q4).
galaxy-mcp is first of all a local server for the person running it, and several tools
assumed the caller owns the process. Over the HTTP transports that assumption did not hold.
Reported by Syed Anas Mohiuddin (items 1 and 2).

1. `upload_file(path)` read any path the server process could read into the caller's history.
2. HTTP transports bound `0.0.0.0` by default with no authentication unless OAuth was
   configured, and fell back to the operator's environment credentials.
3. `download_dataset(file_path=...)` wrote dataset contents to any path the process could write.
4. The CORS preflight handler reflected any `Origin`, and `Host` was never validated, so a web
   page open in the user's browser could drive a local unauthenticated HTTP server.
5. `connect(url=...)` without an `api_key` sent the environment's `GALAXY_API_KEY` to the
   caller-supplied URL.

What changed, and what to do if it affects you:

- `upload_file` and `download_dataset(file_path=...)` refuse over HTTP. Use
  `upload_file_from_url` and in-memory downloads, or set `GALAXY_MCP_ALLOW_LOCAL_FILES=1` on
  a trusted single-user deployment. Stdio is unchanged.
- HTTP binds `127.0.0.1` by default. A non-loopback bind without OAuth refuses to start unless
  you pass `--allow-unauthenticated` (`GALAXY_MCP_ALLOW_UNAUTHENTICATED=1`). The container
  image binds `0.0.0.0`, so running it over HTTP without OAuth now needs that flag.
- Without OAuth, requests must carry a loopback `Host`, and browser requests are only answered
  for loopback origins. Add names with `GALAXY_MCP_ALLOWED_HOSTS` / `GALAXY_MCP_ALLOWED_ORIGINS`.
  With OAuth the bearer token is the gate and behaviour is unchanged.
- `connect(url=...)` only pairs the environment's `GALAXY_API_KEY` with the configured
  `GALAXY_URL`; any other server needs an explicit `api_key`. With OAuth enabled the
  environment's credentials are never lent to a request, and an OAuth provider that fails to
  initialise now stops startup instead of running without auth.
- New `SECURITY.md`; the README has a "Serving over HTTP" section covering all of the above.

### Fixed

- The three raw requests over the unprivileged-tools API now check the status Galaxy answered
  with, as every other raw request in the server already did. `delete_user_tool` reported
  `deactivated: true` for a DELETE that 404'd or 403'd, `list_user_tools` sliced an error body
  as a page and reported the result as `List user tools failed: slice(0, 25, None)`, and
  `run_user_tool` read one as a tool record and answered "No user-defined tool found with
  UUID ...". All three now fail with the sentence `format_error` builds for a refused request.
- `get_invocations(invocation_id=..., step_details=True)` now sends `step_details` to Galaxy.
  The single-invocation path went through bioblend's `show_invocation`, which has no such
  parameter, so the flag was dropped and Galaxy answered with every step's `jobs` list empty --
  an invocation still running looked like one with nothing left to do. Without `step_details`
  the request is unchanged.

## [1.4.0] - 2026-04-22

### Added

- User-defined tool support: `create_user_tool`, `list_user_tools`, `delete_user_tool`, and `run_user_tool` for managing and executing unprivileged tools (PR #40)
- Galaxy tool credentials integration -- auto-discover and supply user credentials when running tools (PRs #41, #44)
- `User-Agent` header on all GalaxyInstance requests (`galaxy-mcp/{version} bioblend/{version}`) so Galaxy can identify agent traffic

### Changed

- Shared `GalaxyInstance` is now thread-safe, enabling concurrent MCP calls (PR #38)
- Upgraded to fastmcp >=3.0.0; IWC functions and integration tests updated for the new API (PR #35)
- Added upper-bound version pins to all production dependencies (PR #36)

### Fixed

- IWC workflow functions no longer break under fastmcp >= 3.0.0

## [1.3.0] - 2026-01-28

### Added

- `recommend_iwc_workflows` MCP tool for semantic search of IWC workflows using BM25 ranking
- `get_iwc_workflow_details` MCP tool for comprehensive workflow info before importing
- `GalaxyResult` and `PaginationInfo` structured response models for consistent API responses
- Browser-based OAuth authentication for Galaxy instances (PR #18)
- Dataset collection support with robust collection detection (PR #26)
- Real integration tests against live Galaxy instances

### Changed

- Enriched `search_iwc_workflows` with additional metadata (readme_summary, step_count, authors, categories, tools_used)
- Improved tool search to support substring matching in name, ID, and description (PR #27)
- Added `rank-bm25` dependency for semantic workflow search

## [1.2.0] - 2025-12-19

### Added

- `search_tools` MCP tool for searching Galaxy tools by name or keyword

### Changed

- Fixed release workflow to checkout correct tag during deployment

## [1.1.0] - 2025-06-23

### Fixed

- `download_dataset` now handles read-only filesystem environments gracefully by downloading to memory when no file path is specified
- Fixed Makefile `make dev` command to work with current uv version by removing unsupported `--from` flag

### Improved

- Enhanced `download_dataset` documentation with explicit LLM guidance for filesystem access requirements
- Added clear messaging about memory vs. filesystem download modes with suggested filename support
- Updated function signature to provide better error handling and user feedback

## [1.0.0] - 2025-06-22

### Added

- `get_dataset_details` MCP tool for comprehensive dataset metadata with optional content preview
- `download_dataset` MCP tool to download datasets to local filesystem with flexible naming options
- Binary file support in dataset content preview with hexadecimal display
- Enhanced parameter documentation with detailed Galaxy ID format examples and comprehensive descriptions

### Changed

- **BREAKING**: `get_job_details` now accepts `dataset_id` instead of `job_id` as primary parameter, using dataset provenance to find creating job
- Upgraded from FastMCP 1.0 to FastMCP2 with remote deployment support via SSE transport
- Simplified parameter validation by removing complex JSON string parsing across all functions
- Improved API consistency with plain string-only identifier parameters
- Consolidated dependency management to use uv with lock file
- Enhanced test coverage for job operations and dataset functionality

### Fixed

- Job lookup now works with the more commonly available dataset IDs instead of job IDs
- Fallback mechanism for job details when provenance data is unavailable
- Better error handling for dataset state validation in download operations

## [0.2.1] - 2025-06-11

### Added

- `filter_tools_by_dataset` MCP tool to recommend Galaxy tools based on dataset types/keywords
- Comprehensive test suite for the new filtering functionality

### Changed

- Improved error handling consistency across all MCP tools

## [0.2.0] - 2025-05-21

### Added

- `get_server_info` MCP tool to retrieve comprehensive Galaxy server information including version, URL, and configuration details

## [0.1.0] - 2025-01-16

### Added

- Initial release of galaxy-mcp
- MCP server implementation for Galaxy bioinformatics platform
- Connection and authentication with Galaxy instances
- History management (create, list, get details)
- Tool operations (search, run)
- Dataset operations (upload, download)
- Workflow operations (import from IWC, list invocations)
- Comprehensive test suite
- Command-line interface via `galaxy-mcp` command
- Environment variable support for configuration
