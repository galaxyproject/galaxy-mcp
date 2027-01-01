# Changelog

`@galaxyproject/galaxy-ops`, `@galaxyproject/galaxy-cli` and
`@galaxyproject/galaxy-mcp` share a version and are published together, so one
entry covers all three; where something only affects one surface, it says which.

## Unreleased

### `gxy auth` and `gxy doctor` wrap long lines to the terminal

On a terminal, a line that is too long is wrapped between words, with the rest of it indented, so only
the marks and the first line of each entry start at the left edge. A command in a message (`gxy auth
login --host …`, `chmod 600 …`) is never broken, so it can still be copied whole. Output to a pipe or a
file, and `--json`, are unchanged.

### `gxy auth logout` with nothing stored succeeds, and a login that times out says so plainly

`gxy auth logout` without `--host`, when nothing is stored, says "Not logged in to any Galaxy; nothing
to remove." and exits 0, as it already did with `--host`. Before, it exited 64 and asked for a host.
With `--format json` its `base_url` is `null`. If the only stored login was written by a newer gxy, it
says so and exits 65.

`gxy auth login`, when a Galaxy accepts the connection but never answers, ends with "... did not answer
within 15 s. Check the connection and try again." instead of "Could not reach ...: The operation was
aborted due to timeout."

### `gxy doctor` colours its marks

On a terminal, the `✓`, `!` and `✗` that open `gxy doctor`'s lines are green, yellow and red, as they
already are in `gxy auth`, and `NO_COLOR`, `CLICOLOR` and `CLICOLOR_FORCE` work the same. A blank line
now sets the summary apart from the checks, in a pipe too. `--json` is unchanged.

### `gxy api` reads any Galaxy API path with your login

`gxy api <path>` (also `galaxy-cli api`) makes one GET request to the Galaxy API and prints the body
Galaxy sent on stdout, for an endpoint that no operation covers, like `gh api`. It uses the Galaxy and
key an operation would, so a stored login needs no flags and the key never leaves gxy. The key goes
only to that Galaxy's `/api/`: a path that climbs out of it, or a URL for anywhere else, is refused
before anything is sent, and redirects are not followed. It only reads: `-X` with anything but GET is
refused, so a change goes through an operation. Galaxy's `api_key` routes are refused too, however
the path is spelled. `-f key=value` sends text and `-F key=value` JSON (or `@file`), in the query
string. The body reaches a pipe or a file byte for byte; on a terminal JSON is indented and control
characters are removed. On an error the body still goes to stdout, with one line on stderr quoting
Galaxy's `err_msg`, and the exit code is the one an operation has for the same status. `GXY_DEBUG`
traces the request. The skill file has a section on it, and its exit-code table now says not to
retry a write that got a 5xx or no answer, since it may have gone through.

### `gxy auth`: a request that a firewall blocked is no longer called a bad token

A 403 counts as a bad token only when Galaxy sent it, which its JSON error (`err_msg`, `err_code`) shows.
Any other 403, such as a firewall's page when it limits requests, now says that something in front of
Galaxy probably blocked the request and that the token may still be fine: `gxy auth status` gives `error`,
not `invalid`, and `gxy auth login` exits 69, not 77 (or 76, when the version check was blocked). It also
says to ask the people who run the Galaxy if it goes on, because a proxy can put its own page over Galaxy's
refusal of a token. `gxy doctor` says the same when its check of the Galaxy is blocked.

### `gxy auth`: a dropped connection is no longer called a bad token

When a Galaxy began to answer and the connection then dropped or stalled, `gxy auth status` reported the
login as `invalid` and `gxy auth login` said Galaxy did not accept the token (77), or that the address was
not a Galaxy (76). Both now say the Galaxy could not be reached: `status` gives `error`, and `login` exits
69, so a script can try again. So does `gxy doctor`. A device login keeps waiting for approval through such
a drop, as it does when a request fails outright, and still takes its new token back if it could not be
checked.

### `gxy auth`: an unlock dialog you dismiss is not raised again

When the system keyring is locked, gxy's keyring calls raise its unlock dialog. Escape or Cancel on
it now ends the keyring's part of the command: the calls after it fail at once with "the system
keyring's unlock prompt was dismissed, so a write was not tried", as they already did after a
keyring that never answered. Before, each call asked again. A login over a keyring login raised the
dialog up to three times (its read, its write and the old entry's delete), and an Escape on the
first left the next one up, holding the command for a minute before it fell back to the file. The
login still falls back to the plain-text file, and still names an old entry it could not remove.
A logout dismissed at its read (of the token, to revoke it) asked again for its delete. Now it does
not: it removes the login record and names the keyring entry it left, as it already did when the
keyring would not confirm a delete. This covers the Secret Service (GNOME and KDE), where it was
seen. The macOS Keychain has its own entry below, and Windows' Credential Manager has no unlock prompt.

### `gxy auth`: Deny on the macOS Keychain's dialog is an answer

macOS can ask whether `node` may use a login in the Keychain, for instance after a node upgrade. Deny
on that is now taken as an answer for that login: gxy does not read or write it again in the same
command, where a login used to ask a second time. It no longer says "No system keyring available", or
that the keyring is locked. The message gives macOS's reason and says to choose Always Allow, in
`auth login`, `auth status`, `auth token`, `gxy doctor` and operations. A login still falls back to
the plain-text file, and an admin's is still refused. Each login has a dialog of its own, so denying
one does not affect the others.

### `gxy` says when a Galaxy is down, and shows the server's message

When a Galaxy, or a proxy in front of it, answers the `/api/version` check with 5xx,
`gxy auth status` and `gxy auth login --with-token` say it may be down or restarting, where they used
to say the address does not look like a Galaxy API. They add the `err_msg` from the reply, if it has
one, as `The server said: …`, and so does `gxy doctor`. That login now exits 69 (try again later)
instead of 76. `auth status` still exits 1, and `--json` still gives `status` as `error`, with the new
text in `error`. No token is sent, as before. Plain `gxy auth login` already exited 69, but blamed
the OAuth metadata and offered `--with-token`; when all of the Galaxy is down it now says that
instead. `gxy doctor` no longer blames an ignored proxy when the Galaxy answers its login check with
a 5xx or a 429.

### A request Galaxy refuses is `validation`, not `connection`

Most 4xx replies other than 401, 403, 404, 408 and 429 (a 400, 409 or 422, say) are now
`validation` failures: the caller has to change the request, and retrying it cannot help. They used
to be `connection`, which told an agent to back off and retry. On the CLI they exit 64 instead of 69,
and `errorKind` in the `--format json` output changes the same way, as it does in the envelope
galaxy-ops callers get from `runWithEnvelope`. A 408 or 429 stays `connection` (exit 69), as does
a 5xx. Among the cases that move: `refused_by_galaxy` for `create_page`, `create_history`,
`create_user_tool`, `import_workflow`, `import_workflow_from_iwc`, `invoke_workflow` and
`update_history`; `version_out_of_range` for `invoke_workflow` and `get_workflow_input_template`;
and a malformed history id for `list_jobs`. Lookups by job or invocation id still treat a
400 as `not_found` and exit 66, such as `get_job_details`, `get_job_logs` and `get_invocations` for
a single invocation. The exit-code table that `gxy skill` prints has been updated.

### `create_collection`: datasets in a history, as one collection

A new write operation on both servers over `POST /api/histories/{id}/contents`, the request
bioblend's `create_dataset_collection` makes: datasets already in a history become a new
`list`, `paired` or `list:paired` collection, so reads uploaded one file at a time can be
handed to a workflow or mapped over by a tool as one input. Each element is an object --
`{name, dataset}` for a list, `{name, forward, reverse}` per sample for `list:paired`, one
`{forward, reverse}` for `paired` -- and an element the type cannot take, a missing or
repeated name, an unknown key or more than 500 elements is refused before anything is sent,
in the Python server's words. Galaxy copies the datasets in and the originals stay. A 400
from Galaxy is a `validation` failure (exit 64). It answers with the collection's id, hid,
name, type, element count and history. On the CLI a list of objects is one JSON flag:
`--elements '[...]'` or `--elements @elements.json`. A flag that takes only JSON, such as
`--elements`, now exits 64 with `--<flag> is not valid JSON: …` when its value is not JSON,
instead of throwing a SyntaxError; a flag that also takes text still passes it through.

### Purpose notes: `run_tool`, `run_user_tool` and `create_history` take a `purpose`

On both servers, `run_tool`, `run_user_tool` and `create_history` take an optional `purpose`,
saved in Galaxy as an annotation prefixed `AI assistant: `: on the output datasets, in one batch
update, and collections a run's reply lists, or on the history straight after it is made. A
collection's counts only when Galaxy keeps it (27.0 and newer). Leading and trailing whitespace
is trimmed, and a blank purpose counts as none. One with a line break or other control
character, or over 300 characters for a run or 1000 for a history, is a `validation` failure
before anything is sent. The message gives how many outputs kept the purpose, or whether the
history did; a purpose that is not saved never fails the run or the creation. `run_tool` and
`run_user_tool` ask for a purpose on every analysis run, though it stays optional.

### Uploads go to a history that takes them, and requests ignore a query on the Galaxy URL

`upload_file` without a `historyId` picks the most recently used history before sending the file,
as the Python server does. Before, it sent every byte and Galaxy's fetch API then refused the
missing history. An account with no history, or whose most recent history is archived, is refused
with nothing sent.

The client and `upload_file`'s tus upload drop a query, fragment or trailing slashes from the
configured Galaxy URL before adding a path; with them, every request reached the wrong path.
`get_server_info` reports the URL without its query or fragment, which can carry a secret.

### galaxy-mcp can hide tools

The tools carry the Python server's tags, and `GALAXY_MCP_INCLUDE_TAGS` and
`GALAXY_MCP_EXCLUDE_TAGS` filter them as they do there. `GALAXY_MCP_EXCLUDE_TOOLS`, new on both
servers, hides tools by name. `buildServer` takes the same filters as `includeTags`, `excludeTags`
and `excludeTools`. A hidden tool is not registered. A name no tool has stops the server at
startup, and so, with the cards on, does hiding a tool a shown card calls.

### `get_invocations`: `failing` while a failed invocation's jobs still run, `cancelled` for deleted jobs

On both servers, given an invocation id, `outcome` is now `failing`, not `failed`, while an
invocation Galaxy marks failed still has jobs running; it becomes `failed` once they settle. An
invocation whose jobs someone deleted, with no failure, is `cancelled`, not `failed`.

### galaxy-mcp can serve several Galaxies

`buildServer` takes one Galaxy context as before, or several under names. Over several, every
tool that reaches Galaxy takes an optional `server`, a call goes to the Galaxy it names, and a
result says which one answered; the IWC tools and `recommend_biocontainer` never reach Galaxy and
take none. A read that names none uses `defaultServer`; anything that changes Galaxy has to name
one (`download_dataset` only reads it). A name is the Galaxy's host or a shorter alias. A card
shows the Galaxy its result came from and pages through that one only. A new tool,
`get_galaxy_connections`, lists the Galaxies by name with their URLs and the default marked, and
never their keys. Over one Galaxy that tool is the only addition: the other tools and their results
are unchanged, and the `galaxy-mcp` command still takes one. The rule, and what each tool does with
Galaxy, is `contract/server-selection.json`.

### `search_tools_by_name` and `search_tools_by_keywords` use Galaxy's search index

`search_tools_by_name` returns what Galaxy's own search index (`GET /api/tools?q=`) finds, in
Galaxy's order, one row per tool (its newest installed version, or the version a full versioned ID
names) instead of a row per version. The tool whose ID is the query comes first. When the index
request fails or finds nothing (a Galaxy whose search index has not been built yet), the tool
listing is matched instead, one row per tool. The same change as the Python server's, held to
the same golden envelopes.

`search_tools_by_keywords` searches Galaxy's index once per keyword, as Galaxy's own MCP server does,
and returns the tools found, those whose name or description holds more of the keywords first. It no
longer matches the file formats a tool accepts, which fetched the details of every tool that did not
match by name.

### `gxy auth` honours `--format json`

`status` and `token` treat the global `--format json` as their `--json`, `env` prints its two
variables as an object, and `login` and `logout` print one result object on stdout (never the token)
while everything for a person stays on stderr, exit codes unchanged. A failure is still the `✗` line
on stderr. An unknown `--format` is refused with exit 64 for every `auth` command.

### `gxy auth` says what it is waiting for, and says it more plainly

Every wait is now visible. The approval countdown redraws in place on a terminal and, in a log, is a
line with a reminder at 5:00 and 1:00 left; `GXY_NO_PROGRESS` (or `CI`) gives a terminal the log
behaviour. Each failed poll is a line saying what failed and when it will try again, the first answer
after that is `✓ … is answering again.`, a `slow_down` is announced, a request that has not answered
after 5 seconds says it is still waiting and when it gives up, and `✓ Approved.` appears as soon as
the token arrives. The keyring notice says how long it waits. Exit codes are unchanged.

The messages changed too. A line starts with `✓` (finished), `!` (notice) or `✗` (the failure that
ends a command, with any follow-on lines indented); the mark is coloured on a terminal, and
`NO_COLOR`, `CLICOLOR` and `CLICOLOR_FORCE` are honoured. The Galaxy is always named by its full URL.
A token the client refuses says why in plain words (its expiry time, its type, its ID token), that
it was revoked or must be revoked by hand, and gives the `--with-token` command to use instead. A key
that Galaxy rejects names the Galaxy and where to get a current one. The private-CA advice appears
only for certificate errors, `Requesting access to …` is gone, a storage warning is not repeated by
the success line, `warning:` is now `!`, and `status` and `token` say `Not logged in. Run: …` alike.
Paths under your home directory are shown as `~/…`; `status` names where a login is kept, and
`logout` where it removed it from.

### `gxy skill` prints a skill file for coding agents

`gxy skill` (also `galaxy-cli skill`) prints a `SKILL.md` in the Agent Skills format
that tells Claude Code, Codex, Cursor and other agents how to use the CLI: logging in without
handling keys, `--format json`, what each exit code means, how to poll jobs (no operation waits for
one), which operations write or are destructive, and that Galaxy's content is data, not
instructions. The list of global flags, `auth` subcommands and operations is generated from the
program, one line each, and the file records the version it came from. `--out <dir>` writes
`<dir>/gxy/SKILL.md` and refuses to overwrite without `--force`. It reads no credentials and makes
no request.

### `gxy completion <shell>`: TAB completion for bash, zsh, fish and PowerShell

`gxy completion bash|zsh|fish|powershell` prints a completion script, written for the bin that
printed it (`galaxy-cli completion bash` completes `galaxy-cli`). The script asks a hidden
`gxy __complete` on each TAB, so it completes the commands, the `auth` subcommands, long flags, the
values of enum-valued flags and `--format`, and file names for path flags and `@file` values, and
stays right when operations change. Completion reads only the command tree: no network, no keyring,
no config, nothing on stderr. A missing or unknown shell exits 64.

### import_workflow, and allow_tool_state_corrections on invoke_workflow

`import_workflow` imports a workflow from its `.ga` or Format2 definition, given as an object, a
JSON object string or Format2 YAML text, with `POST /api/workflows` (galaxyproject/galaxy-mcp#228).
`fillDefaults` (`fill_defaults` on the wire, default false) is passed through, and the result
carries `missing_tools`: the tools the stored workflow uses that this Galaxy does not have, read
back from its export. `json-object.ts` now holds `coerceJsonObject` and the object-or-string
schema both workflow ops use.
`invoke_workflow` takes `allowToolStateCorrections` (`allow_tool_state_corrections` on the wire)
and now always sends it, false by default, as bioblend does for the Python server. Galaxy 26.2 and
later no longer need it for a parameter that is only left unset (galaxyproject/galaxy#24825); an
older Galaxy does, and any Galaxy does for a step whose tool version changed.
galaxy-cli hands a JSON flag that also takes a string over as text when it is not JSON, so
`import_workflow --definition @wf.gxwf.yml` (or the YAML inline) imports Format2 YAML; a non-JSON
`invoke_workflow --inputs` or `--params` is now refused with the field named (exit 64) instead of
crashing with a `SyntaxError`.

### galaxy-cli installs a `gxy` command (#214)

`@galaxyproject/galaxy-cli` now provides `gxy` as well as `galaxy-cli`. They are the same program;
`gxy` is the shorter name that the `gxy auth` commands below are written with.

### galaxy-cli keeps logins in a store of its own (#215)

A login (the Galaxy's address, who it is for and an API key) is kept in `hosts.yml` under
`$GXY_CONFIG_DIR`, else `$XDG_CONFIG_HOME/gxy`, else `~/.config/gxy`, readable only by the user. A
file that other users can write to, or an entry that a different version of `gxy` wrote, is refused
rather than trusted. A `hosts.yml` that gxy can't read or write exits 65 with the file named, not as
an unexpected error.

### `gxy auth login --with-token` (#216), `token` and `logout` (#218)

`gxy auth login --with-token` reads an API key from stdin (piped, or typed without echo at a
terminal), checks with the Galaxy that it works and stores it. It needs `--host`, `--url` or
`GALAXY_URL`: it never takes the Galaxy from a stored login, since the key it reads need not be that
Galaxy's. `gxy auth token` prints the stored token and `gxy auth logout` deletes the login. Ctrl-C at
any point cancels and stores nothing.

### galaxy-cli operations use stored logins, and `--api-key` is deprecated (#219)

With no flag or variable naming a key or a Galaxy, an operation finds both in the stored logins.
The key order is now `--api-key`, `--profile`, `GALAXY_API_KEY`, the stored login, then `.env`'s
key; the Galaxy order is `--url`, the `--profile` URL, `GALAXY_URL`, `.env`'s `GALAXY_URL`, then the
only stored login. For someone with no stored login, a `--profile` key now beats `GALAXY_API_KEY`
and a `.env` key, and a profile's `galaxy_url` beats `GALAXY_URL` and `.env`'s. A key that is not
from a stored login goes only to a Galaxy that something named, and an operation that uses a `.env`
key or Galaxy says so on stderr (`--quiet` silences it). A stored login for the Galaxy being used
that can't be used (expired, or unreadable) is never replaced by the `.env` key below it: the run
stops as it would with no `.env` key. A `GALAXY_URL` from `.env` is only used
with the key from that `.env`: with any other key the run stops with exit 77. The exception is a
profile with its own `galaxy_url`: that Galaxy outranks `.env`'s, so the profile's key goes there
rather than being refused, as the `.env` entry below would suggest. A `--profile` that is not in
`~/.planemo.yml` is a usage error (64). The `gxy auth` commands refuse `--api-key` (`status`
reports on it instead), and `login` refuses `--profile` too, with a usage error (64). `--api-key`
still works for operations but is deprecated, since the key shows in the process list.

### `gxy auth status`, `env` and `headers` (#220)

`gxy auth status` lists the stored logins, checked against each Galaxy, and says which key an
operation run with the same flags and environment would use (`key_source` in `--json`), or why
operations would be refused (a `.env` Galaxy with another key). `gxy auth
env` prints `GALAXY_URL` and `GALAXY_API_KEY` assignments for `eval`, and `gxy auth headers` prints
`{"x-api-key": ...}` as JSON, for an MCP `headersHelper`, only for the Galaxy that Claude Code's
`CLAUDE_CODE_MCP_SERVER_URL` names: without it, it refuses. Both write only to stdout, so a pipe
reads them and nothing else.

### galaxy-cli keeps tokens in the OS keyring (#221)

`gxy auth login` now stores the token in the operating system's keyring (Secret Service on Linux,
the platform keyring elsewhere), through `@napi-rs/keyring` run in a child process, and keeps only
the login's details in `hosts.yml`. Where there is no keyring it falls back to the plaintext
`hosts.yml`, with a warning. `GXY_NO_KEYRING` skips the keyring; `gxy auth login` and `logout` for a
login kept in the keyring then refuse (64) and change nothing, rather than leave the secret behind.

`--insecure-storage` now applies to any token, and an admin token goes in the keyring or, with no
keyring, only with `--insecure-storage`.

`gxy auth status` reports a login whose token cannot be read as `token unavailable` (`status:
"unavailable"` in `--json`), and a Ctrl-C during the check ends it with "Cancelled." and 130.

### galaxy-cli logs in with the device flow (#224)

`gxy auth login` now uses the device flow (RFC 8628) by default: it shows a code and a page to
approve it on, and stores the token it is given. `--with-token` still reads a pasted key from stdin.
`--scopes` asks for particular scopes, `--no-browser` does not try to open the page, and
`GXY_OAUTH_CLIENT_ID` sets the client id presented to the Galaxy.

No released Galaxy offers device login yet (it is being added in galaxyproject/galaxy#23645), so
today `gxy auth login --host <url>` says "does not offer device login yet", exits 76 and prints the
`--with-token` command to use instead. A Galaxy whose proxy answers 5xx for the metadata path
(usegalaxy.eu today) exits 69, with the same `--with-token` line. `--with-token` works on every
Galaxy.

Like `--with-token`, it takes its Galaxy only from `--host`, `--url` or `GALAXY_URL` in the
environment, never from a stored login, `.env` or a profile: the token it gets is a new one, and goes
only where you named. With no Galaxy named and a person at the terminal, `login` asks for the Galaxy
URL (it suggests nothing); otherwise it exits 64 naming `--host`.

The device flow checks that the login could be kept before it asks Galaxy for a code: a login a newer
`gxy` wrote or a `hosts.yml` that cannot be read (65), and a keyring login while `GXY_NO_KEYRING` is
set (64), stop it with nothing issued. `--scopes` and `--no-browser` with `--with-token` are usage
errors (64), as is an empty `--scopes`.

`gxy auth logout` revokes a device login where the server allows it. A Galaxy with no device login
ends `login` with exit 76 and a hint to use `--with-token`. `gxy auth status` shows `device login`
and the scopes that were granted.

SIGTERM and SIGHUP now end `login`, `status` and `logout` the way Ctrl-C does, with 143 and 129
rather than at once: `login` revokes a token already issued, and `logout` stops waiting for the
revocation, still deletes the login and says the token was not revoked.

### `GXY_DEBUG` traces `gxy auth` without printing a secret

`GXY_DEBUG=1` (any value but empty, `0` or `false`) prints a trace of `gxy auth` on stderr, one
`[debug +123ms]` line at a time: each HTTP request (method, URL without its query, status, time,
`content-type`, `content-length`, and the names of a form's fields), what discovery found, each poll's
outcome and the backoff, which storage backend a login went to and why, the files and keyring calls,
and the kind and cause chain of an error. `GXY_DEBUG=api` adds the names of each response's headers.
Unlike the debug output of some other CLIs it never includes a request or response body or a header
or field value, and a scrubber over every line masks the device code, the tokens, the pasted key and
anything shaped like an API key or a `Bearer` credential, so the output is safe to paste into an
issue (check the URLs first: they name your server). With it off, nothing changes.

### galaxy-cli: a `.env` URL is only used with the `.env` key

Behaviour change. A `GALAXY_URL` from a `.env` file in the current directory is now only used with
the `GALAXY_API_KEY` from that same file. When the Galaxy comes from `.env` and the key from
`--api-key`, the environment or a `--profile`, `galaxy-cli` refuses with exit code 77 and a message
saying how to proceed (set `GALAXY_URL` or pass `--url`), rather than sending the key to a host a
cloned repository chose. Previously `--profile` with a `.env` `GALAXY_URL` sent the profile's key to
the `.env` URL, since that outranked the profile's own. A `.env` with both URL and key, and every
combination where the Galaxy comes from `--url`, the environment or a profile, work as before.

### galaxy-mcp can be imported

`@galaxyproject/galaxy-mcp` now has a library entry beside its command: `buildServer`,
`createHttpHandler`, `startHttpServer` and `httpConfig`, with type declarations. A program that
serves Galaxy tools behind its own authentication can build the server per request instead of
copying it: `createHttpHandler` passes each request to its `newServer`. The package's `exports`
expose only that entry and `./package.json`, so other deep imports into the package no longer
resolve. The `galaxy-mcp` command is unchanged.

### galaxy-mcp can show cards (MCP Apps)

With `GALAXY_MCP_APPS=1` (or `buildServer(ctx, { apps: true })`), `galaxy-mcp` serves
[MCP Apps](https://github.com/modelcontextprotocol/ext-apps) cards and three tools that open them:

- `show_histories` returns what `get_histories` returns, beside a card of the user's histories.
- `show_history` returns what `get_history_contents` returns and the history's name, beside a
  card of one history titled with it.
- `show_datasets` shows only the datasets an agent chose.

Each card shows five rows and can show more, show less and collapse, and its rows open in
place. A card names the Galaxy it shows under its title, and a dataset's row leads with its number
in the history and a tile for its datatype. A card pages through the read tool with the arguments
it was opened with.
`@galaxyproject/galaxy-ops` exports the read behind `show_datasets` as `getSelectedDatasets`.
That is a helper, not an operation, so it adds no tool. Cards are off by default, so the tool
list and the parity report are unchanged unless they are turned on. With them on, a card's frame
is declared to call only the reads it pages through (`get_histories`, `get_history_contents`,
`show_datasets`); every other tool is advertised with `_meta.ui.visibility: ["model"]`, which
hosts that honour it enforce.

### `extract_workflow_from_history`: the tools already run, as a workflow

A new write operation over `POST /api/workflows` with `from_history_id`, on both servers:
the jobs already run in a history become the tool steps of a new stored workflow, and the
datasets or collections they read become its inputs, so the same chain can be invoked on
every remaining sample with `invoke_workflow` instead of being re-submitted one tool call
at a time. It takes the history, a name, `job_ids` (encoded job ids, which become the tool
steps -- without any there are none), `dataset_hids` and `collection_hids`. Those two are
history item numbers, not ids: Galaxy's own form calls them `dataset_ids` and
`dataset_collection_ids` and reads them as hids, so the operation names them for what they
are and refuses an encoded id or an extraction that names nothing before anything is sent.
A 400 from Galaxy -- a hid that is not a collection, a job from another history -- is a
`validation` failure (exit 64) rather than a `connection` one. It answers with the new
workflow's id and name, what was requested step by step and Galaxy's record. The steps are
made in the order the datasets, the collections and then the jobs are listed in, which is all
that tells the workflow's input slots apart: Galaxy does not name an input after its item, and
does not check that a dataset hid is in the history.

### galaxy-mcp serves Streamable HTTP

`galaxy-mcp --transport streamable-http` (or `GALAXY_MCP_TRANSPORT=streamable-http`) serves the
same tools over MCP's Streamable HTTP transport, statelessly, with the Python server's flags,
environment variables and defaults. Without OAuth it applies the Python server's unauthenticated
guards: it binds to loopback unless `--allow-unauthenticated` is given, checks the `Host` and
`Origin` headers (`GALAXY_MCP_ALLOWED_HOSTS`, `GALAXY_MCP_ALLOWED_ORIGINS`), and refuses
`upload_file` and `download_dataset(file_path=...)` with the Python server's sentence unless
`GALAXY_MCP_ALLOW_LOCAL_FILES` is set. stdio is unchanged, and remains the default. Unknown
command-line arguments are now refused rather than ignored, and an address that cannot be
listened on (a port in use, say) is reported in one line instead of a stack trace.

### galaxy-mcp's over-HTTP refusal of `download_dataset` points to `get_dataset_details`

When galaxy-mcp refuses `download_dataset(file_path=...)` over HTTP, it no longer says that leaving
out `file_path` returns the content. It never did; the sentence now points to
`get_dataset_details`, which previews text datasets.

### `invoke_workflow` takes a workflow `version`

All three surfaces take an optional `version` (`--version` on the CLI) to run one stored
version of the workflow instead of the latest -- numbered from 0, oldest first, the same
number `get_workflow_details` reports and accepts. It goes into the invocation POST, and the
input preflight reads that version's run model, so inputs that suit it aren't refused against
the newest version's slots. A negative version is refused before anything is sent, since
Galaxy would read it as a list index counted from the newest end. Without `version` the request
is unchanged. A pinned run that fails names the version in its error. Three new golden cases,
`invoke_workflow/with_version`, `invoke_workflow/oldest_version` and
`invoke_workflow/inputs_checked_against_that_version`, are answered only when `version` reaches
the request, so a surface dropping it fails the replay; `invoke_workflow/negative_version` pins
the refusal and `invoke_workflow/version_out_of_range` Galaxy's 400. The fixture route table can
now narrow a write on keys in its JSON body, which is what those cases need.

### zod 4.6

All three packages move from `zod ^4.3.0` to `^4.6.7`. The one visible change is in the JSON
Schema zod writes for a parameter that may be null: `type: ["string", "null"]` where it used to
write `anyOf: [{ type: "string" }, { type: "null" }]`. Both are valid JSON Schema for the same
contract, and every MCP client we know of reads both, but a consumer that pattern-matched on the
old `anyOf` will see the new spelling in the input schemas `galaxy-mcp` advertises and in what
`galaxy-ops` hands out. The parity comparison reads the list as the union it is, so the report
against the Python server is unchanged.

### `@galaxyproject/galaxy-api-client` 26.1

`galaxy-ops` moves from `galaxy-api-client ^26.0.1` to `^26.1.2`, and the response types it
re-exports follow Galaxy 26.1's schema. A user tool's `representation` may now also be a plain
`{ [key: string]: unknown }` object, so code that reached into `representation.inputs` needs to
narrow first, and a job's `job_messages` gains an output-collection security message type. 26.1
also adds `representation_errors` and `representation_status` to a user tool; a 26.0 server
does not send them, so `UserToolRecord` keeps both optional rather than promising fields that
can be missing at runtime.

### `run_tool` input description aligned with galaxy-mcp

The `inputs` description of `run_tool` lists the batch form for mapping over a collection,
`{"input_name": {"batch": true, "values": [{"src": "hdca", "id": "collection_id"}]}}`, and
`map_over_type` for mapping over sub-collections, in both galaxy-ops and galaxy-mcp.

### `gxy doctor`

`gxy doctor` checks a person's setup and says how to fix each problem. It reports, one line each,
the Node version, which Galaxy and key operations would use and where each came from (flagging an
exported `GALAXY_API_KEY` that shadows a stored login, a `.env` in use and the deprecated
`--api-key`), the stored logins and their expiry, whether the Galaxy answers (with TLS, proxy and
redirect problems explained), the clock against the Galaxy's, and whether the key works. A warning or
failure has a `Fix:` line, and the summary ends the report. Exit 0 with no failures (warnings
allowed), 1 with any. `--json` prints the results as an array on stdout. It is read-only and
asks nothing (on Linux it checks whether the keyring is locked and does not read a locked one; where
it cannot tell, the keyring may show its own unlock prompt, which it waits on for 5 s at most), and its output is safe to paste into an issue apart from the Galaxy URL.

A `hosts.yml` that other users can read is not tightened by `doctor`, as it is by the other commands
on their next read: `doctor` reports it with the `chmod` to run.

## 0.5.0 (2026-10-20)

### galaxy-mcp on `@modelcontextprotocol/sdk` 1.32 (#190)

The MCP server's SDK range moves from `^1.29.0` to `^1.32.1`, which is what a fresh install
was already resolving to. Two things the newer SDK does differently reach a caller. A refused
argument list is now one plain line per problem, with the parameter's path after it when there
is one (`Unrecognized parameter: "historyId" -- did you mean "history_id"?`), where it used to
be a JSON array of zod issues; the refusal this surface writes itself, for a key the SDK's
parser would otherwise drop, is rendered the same way. And a call whose `arguments` field is
present but `undefined`, which only an in-process transport can deliver, now runs as a call
with no arguments rather than being refused, as the SDK itself reads it. A symbol key inside an
object-valued parameter is still refused, but the SDK's formatter cannot print its path, so
the text is a TypeError's rather than the record's.

### `update_history` is marked destructive (#155, #184)

It sets MCP's `destructiveHint`, since it deletes the history when `deleted` is true.

### `search_tools_by_name` matches every word of a query (#155, #185)

After its substring matches, it also returns the tools whose name, ID and description
hold every word of the query between them. A phrase that is no substring of any one of
them, such as `count occurrences` for Count ("occurrences of each record"), found nothing.
Punctuation around a word is ignored; a query with a single-character word finds no more.

### One list of settled job states (#155, #186)

galaxy-ops keeps one list of the job states that will not change again, read off Galaxy's
`JobState`, and `isJobTerminal` reads it. Breaking for the library: `waitForJob` ends on a
skipped or stopped job with `JobFailedError` instead of polling until the timeout. The state
lists stay internal; `isJobTerminal` and `isJobSuccess` are still the exported reads.

### `get_invocations` says what one invocation amounted to (#155, #187)

Given an invocation id, the answer adds `job_states` and `outcome` (`failing`, `failed`,
`cancelled`, `completed`), read from its jobs summary with one more request: Galaxy's
`state` describes scheduling and reports `completed` for a run whose jobs failed.
Listings are unchanged. galaxy-ops exports `invocationOutcome`.

### `get_history_contents` pages with Galaxy's real total (#155, #188)

It asks Galaxy for one filtered, sorted window and the count it matched, instead of
fetching the whole history; a page over the output budget is cut, and its `pagination`
names where to continue. Breaking: rows no longer carry `dataset_id`, the id of the
Dataset under a history item rather than of the item, which no operation takes; use
`id`. An `order` without a direction is refused, because a bare key was read as
ascending here while Galaxy reads it as descending; `order` is one of Galaxy's sort keys
for a history (`hid`, `create_time`, `update_time`, `name`, `extension`, `size`) with
`-asc` or `-dsc`, e.g. `hid-asc`. Rows are the contents index's summary view: dataset
rows are unchanged, and collection rows gain `type_id` and `store_times_summary` and
lose `model_class`, `populated` and `column_definitions`. Any `order` other than `hid`
goes out with `hid-asc` behind it, since Galaxy sorts by exactly the keys it is given and
a sort on a key rows share would otherwise put the same item on two pages.

### `get_page` answers with a content hash (#155, #189)

The answer carries `content_hash`, the hash Galaxy's page assistant uses over the editable
source; Galaxy neither returns nor checks it. galaxy-ops exports `contentHash`.

### `update_page` replaces one section and refuses a stale write (#155, #189)

`update_page` takes `section_heading` and `section_content` to replace one section by
its heading line, as Galaxy's page editor does, and `expect_hash` to refuse a write when
the page changed since it was read -- a read then the write, not one atomic request. The
answer carries the page's new `content_hash`. It refuses, before anything is sent, content
whose directives name an object by something other than an encoded id (a hid, a name);
Galaxy already refuses those with a 400 when the page is stored, so what changes is the
message. A section edit on a page authored as HTML is refused the same way. galaxy-ops
exports `malformedObjectIds`.

## 0.4.0 (2026-10-19)

### `get_job_details` by job id (#167)

The op takes `jobId` as an alternative to `datasetId` -- exactly one of the two, refused as
`validation` (exit 64) when neither or both arrive. The read is the plain job record on either
path (state, exit code, tool id and version, params, inputs and outputs); the summary says so
and points at `get_job_logs` for a job's stdout and stderr. A job id Galaxy answers 400 or 404
to is reported as `not_found` (exit 66) with one sentence, because the agent holding the id is
asking whether the run still exists and cannot act on which of the two it was. `datasetId` is
no longer required, which by the CLI's own rule would make it `--dataset-id` only; it is kept
as the positional it was as well, so `galaxy-cli get_job_details <id>` still runs and
`--dataset-id <id>` is the same call (giving it both ways is a usage error, exit 64). The
input shape is declared in the Python signature's order, `datasetId, historyId, jobId`, and
`GetJobDetailsResult.dataset_id` is `null` when the job was asked for by id. Six golden cases
pin it on both surfaces; every answer through a dataset is unchanged.
### `get_job_logs` reads a job's stdout and stderr (#167)

A new op on all three surfaces, and the other half of the question `get_job_details` answers:
`getJobLogs({ jobId, logBytes })` sends one `GET /api/jobs/{job_id}?full=true` and returns
only the six log fields the full record adds -- `tool_stdout`, `tool_stderr`, `job_stdout`,
`job_stderr`, `stdout`, `stderr` -- as `JobLogs`, a partial record: the four `tool_*` and
`job_*` fields are null until the job has written them and are then absent rather than empty,
while `stdout` and `stderr` are the older combined form Galaxy always answers as a string, so
a job that has not run reads as those two, empty. A log longer than `logBytes` (default 4096)
keeps its first and last half, cut on line boundaries, with one line in the middle saying how
many of how many bytes were omitted; `logEnds(text, budget)` is exported and is the Python
server's `_log_ends` byte for byte, measured in UTF-8 bytes and never splitting a character.
`logBytes: 0` returns every log uncut; a negative or non-integer budget is `validation`
(exit 64) before anything is sent. The id goes through the same hex guard and the same
answered-for-this-id check as `get_job_details`, so a malformed id or a 400/404 is `not_found`
(exit 66) and a 200 that is not this job's record is `connection` (exit 69). On the CLI it is
`galaxy-cli get_job_logs <jobId> [--log-bytes N]`. Ten golden cases pin it, and the multibyte
one is replayed through `logEnds` directly so the two clamps are held to the same bytes.
### A read by id answers for that id, or not at all (#167)

`get_job_details` by `jobId` and `get_invocations` by `invocationId` refuse a value that is not
hex before sending anything (`not_found`, exit 66), and refuse a 200 whose body is not a record
carrying the id asked for (`connection`, exit 69). Galaxy's encoded ids are hex and it answers
anything else with a 400 that both ops already reported as not found, so no answer changes;
what changes is that a value such as `.` or `../histories`, which the fetch API folds into
`/api/jobs/` or `/api/histories`, is never sent, and the listing those paths answer with can
no longer come back as a job or an invocation. That is the check Loom's `verifyGalaxyRun`
makes on its own, and with it the two ops are the existence check it can route through.
`get_invocations` by id also refuses an `err_msg` body under a 200, the way the listing
already did. Golden cases: `get_job_details/job_id_malformed` and `get_invocations/malformed_id`
are now the pre-send refusal, and `answered_with_another_record` is new on both.
### `list_jobs` pages Galaxy's job index

A new op on both surfaces, wrapping `GET /api/jobs`: jobs narrowed to one history, one
state and a window of update time, sorted by update or create time, in the small
`collection` view by default, and paged by `limit` and `offset`. It is the read an agent
reconciling its own record of a history needs -- the jobs updated since a time, in that
history, a page at a time. Galaxy puts no upper cap on `limit` and reports no total, so
the envelope carries a count and no pagination block, and a page shorter than `limit` is
the last one. Galaxy filters the index by `history_id` without looking the history up, so
the id of a history that does not exist is not a 404 but an empty page, the same answer as
a history with no jobs; the description says so and points at `get_history_details` for a
reconcile that has to tell the two apart. A history the key cannot read is a 403 (exit 77 on
the CLI) and an id Galaxy cannot decode a 400 (exit 69), which both surfaces follow with a
sentence saying it is a filter Galaxy could not read. Nine golden cases under
`contract/envelopes/list_jobs` hold the two surfaces to the Python server's answer, the
empty page for an unknown history, those two refusals and the refusal of `limit` 0 among them.
### `get_invocations` pages, sorts and filters the listing (#167)

The op could only ever see the newest page: Galaxy caps `/api/invocations` at 100 rows, and
there was no way to ask for the next 100. It now takes `offset`, `sortBy` (`create_time` or
`update_time`), `sortDesc` and `includeTerminal`, passed through to the index the way the
Python tool passes them -- a zero offset and an unset sort are not sent, so the default
request is unchanged. A `limit` above 100 is refused before anything is sent, with the same
sentence the other windowed listings use, which names the cap and the offset to page with. On
a lookup by id, a 400 (an id Galaxy cannot decode) is classified `not_found` alongside the
404, so the CLI exits 66 for both. Six new golden cases: `second_page`,
`sorted_by_create_time_ascending`, `in_flight_only`, `limit_above_galaxys_cap`, `unknown_id`
and `malformed_id`.
### `get_workflow_input_template` reads a stored version

The op takes an optional `version`, counted the way `get_workflow_details` counts stored
versions (0 is the oldest), and sends it on every read it makes -- the `style=run` model,
the `.ga` export it falls back to and reads warnings from, and the show the guide is built
on -- so the run form of a workflow pinned below its latest can be read without one
version's slots meeting another's docs. Left out, no request changes. A version Galaxy does
not have is Galaxy's own 400 (`version_out_of_range`, exit 69 on the CLI); a negative one is
refused before anything is sent (`negative_version`, exit 64), because Galaxy indexes its
versions with a plain list subscript and would quietly serve some other version for it. The
`pinned_version_zero` golden case answers the pinned requests with a different workflow than
the bare ones, so a surface that drops the version from any one read fails the replay.
### `get_tool_details` describes a tool at a pinned version

`toolVersion` (`--tool-version`, `tool_version` on the wire) goes to `GET /api/tools/{id}`
as the query parameter Galaxy reads it from, which is still the classic controller the
26.0 bindings do not type, so it rides the same untyped call as before. Galaxy answers a
version it lacks with its newest installed one and a 200, so the op refuses that reply
as not found -- the Python server's own sentence, exit 66 on the CLI -- rather than hand
back another version's parameters as the pinned one. Three golden cases cover a pinned
version, one with `ioDetails`, and the refusal; a fourth pins Galaxy's 404 for an id it
has at no version, with the version in the context.
### `get_user_tool` reads one user-defined tool by uuid

A new read op on all three surfaces, mirroring the Python tool of the same name: one `GET
/api/unprivileged_tools/{uuid}` through the typed client, answering the record with its full
representation. Until now a caller holding a uuid from `list_user_tools` or `create_user_tool`
had to page the whole list to read one definition back. A 404 is `not_found` (exit 66 on the
CLI), and so is a value that is not a uuid -- that one is refused before any request goes out,
with the same sentence the Python server raises, because Galaxy 26.0+ answers it with a 400
"Invalid UUID format" (older Galaxies with a 500 from the database driver) and neither would
read as not found. The check accepts what Galaxy's own `uuid.UUID()` does, so the bare
32-digit, braced and `urn:uuid:` spellings find the tool as they already do for
`delete_user_tool` and `run_user_tool`. Four golden cases: `found`, `found_without_hyphens`,
`not_found`, `malformed_uuid`.

## 0.3.2 (2026-10-12)

### Redirects are no longer followed, so the API key cannot leak off-origin (security)

The client followed any 3xx Galaxy (or anything in front of it) answered with, and re-sent
`x-api-key` to wherever the `Location` pointed -- another origin, a protocol-relative URL, or
a same-origin hop that then redirected away. Every request now goes out with
`redirect: "manual"`, and a call can't opt back in, swap in its own `fetch` or `Request`, or
point at another `baseUrl`. A 3xx (not 304) is an error, never content, and its kind is
`validation` rather than `connection`: the redirect a real deployment sends is a proxy's
http -> https hop, which is a `GALAXY_URL` to fix, so agents shouldn't retry it and the CLI
exits 64 (`EX_USAGE`) instead of 69. The sentence names where it pointed (without userinfo,
query or fragment, and capped at 200 characters):
`Failed to get user: Galaxy answered 301 and redirects are not followed; Galaxy redirected to https://usegalaxy.org/api/users/current -- check GALAXY_URL`.

The Python server refuses the same hops on its GETs (`allow_redirects=False` since 1.11.1)
and on bioblend's writes, but its wording differs and is not copied: bioblend's text quotes
the body and never the `Location`, and its raise-for-status ops don't fail on a 3xx at all --
`get_page`, `list_pages`, `list_page_revisions`, `get_page_revision`, `list_user_tools`,
`run_user_tool`'s lookup and `get_job_details` go on to fail parsing the empty body
("Expecting value: line 1 column 1 (char 0)"), and `delete_user_tool` reports success. Here
every op fails with the sentence above inside its usual action and context. Python's
`upload_file` still follows redirects on its tus POST/PATCH with the key attached; that is a
separate fix on the Python side.

The tus upload no longer dials the creation reply's `Location` as given. Galaxy builds that
`Location` from the Host it saw (or `X-Forwarded-Host`/`-Proto`), so it is absolute and can
name a host the client never asked for. Its path must be the configured Galaxy's
`/api/upload/resumable_upload/<id>` -- checked on the raw header, so no `..` or `%2e%2e` gets
collapsed into something else -- and the upload is sent to the configured origin with that
path and query. A `Location` that is not the upload route is refused once, with no tus retry,
and a 3xx on any tus request is the same `validation` redirect refusal as everywhere else.
Any tus failure now comes back inside the envelope as `Failed to upload file: ...` instead of
escaping as an unhandled error (a CLI stack trace and exit 70): `auth` (exit 77) for a 401 or
403, `connection` otherwise.

### `get_collection_details` reads Galaxy's own keys

The op read `extension` off each element's object and `state` off the collection, and Galaxy
sends neither there, so every element came back with `extension: ""` and the collection with
`state: "unknown"`. The Python server did the same. Both now read `file_ext` and
`populated_state`; the envelope keeps its `extension` and `state` names. The canned Galaxy
replies behind the `get_collection_details` golden cases used the fake keys too, which is why
replay never caught it -- they now carry the real shape.

### `get_tool_citations` reads Galaxy's citations endpoint

The op read `citations` off `GET /api/tools/{id}`, a key Galaxy never sends, so every tool
came back with zero citations -- and the Python server did the same, which is why replay
never caught it: the golden canned reply served the key both sides expected. Both now read
`GET /api/tools/{id}/citations` after the show, and each citation is Galaxy's
`{ format: "bibtex", content }`. The canned replies now match the real endpoint, and a new
golden case, `get_tool_citations/citations_server_error`, covers the second read failing.

`ToolCitationsResult.citations` narrows from `unknown[]` to the new exported `ToolCitation[]`,
which a library caller typing against the old shape may notice.

Galaxy answers 200 with a `{ format: "error", error, tool_id }` entry when its toolbox can't
resolve the id. The show just resolved it, so that only happens in a race -- a toolbox reload,
or another worker that hasn't loaded the tool -- and it's never one bad citation among good
ones (a DOI that won't resolve comes back as a placeholder bibtex entry). Both servers now fail
the call with Galaxy's own text, as not found, rather than counting the error as a citation;
the golden case `get_tool_citations/error_entry` pins it. A 200 that isn't a list fails too,
as `connection` (`get_tool_citations/citations_not_a_list`), where the op used to throw a raw
`TypeError` out of the surface.

### A 401, 403 or 404 keeps Galaxy's own message

`classifyHttp` used to throw away Galaxy's `err_msg` on those three statuses and say only
`Unauthorized (<status>)` or `Not found (404)`. That is what an op without a `failure` contract
(`upload_file`, `upload_file_from_url`, `download_dataset`) reported, so a URL refused by
Galaxy's fetch allowlist -- a 403 with "Access to this address in not permitted by server
configuration" -- read like a bad API key. The status still picks the error kind; the text is
now Galaxy's `err_msg` when the reply has one, with the old sentences as the fallback, and
Galaxy's `err_code` rides along on the error as `errCode`. Ops with a `failure` contract
already worded these the Python server's way and their failures are unchanged, as is every
golden case. The one success-side change is `get_dataset_details`: when the preview read fails,
`preview.error` now carries Galaxy's `err_msg` on a 401, 403 or 404 instead of the bare
`Unauthorized (<status>)` or `Not found (404)`.

## 0.3.1 (2026-10-04)

### `get_invocations` sends `step_details` for one invocation (#152)

Given an `invocationId`, the op ignored `stepDetails` and Galaxy answered with every step's
`jobs` list empty, which is what the Python server did too -- both now send `step_details`
to `GET /api/invocations/{id}` when it is asked for, and the request is unchanged when it is
not. A new golden case, `get_invocations/single_step_details`, is answered only when the flag
arrives, so either surface dropping it again fails the replay.

## 0.3.0 (2026-10-04)

Breaking on both surfaces. 0.2.0 was tagged but never reached npm, so this release
carries both entries.

### Releases are staged and approved

The release workflow now stages each package on npm instead of publishing it, and the
trusted publishers are configured stage-only. A pushed `ts-v*` tag puts the three
packages in the registry where nobody can install them; a maintainer approves each one
with 2FA before it goes live.

### A failed call answers the way the Python server's failed call answers (#145)

Measured before anything was designed: drive the Python server through an in-memory
FastMCP client (fastmcp 3.4.2, `mask_error_details` false by default), call a tool under a
mocked Galaxy that refuses, and the client gets

```json
{ "content": [{ "type": "text", "text": "Error calling tool 'get_page': Get page failed: 404 Client Error: Not Found for url: https://galaxy.example/api/pages/p1 (Resource not found - check IDs and URLs). Context: page_id=p1" }], "isError": true }
```

No envelope. No `structuredContent`. One text block, `isError`, and a sentence that is
three layers deep: FastMCP's wrapper, then the tool's own action and context, then --
quoted verbatim in the middle of it -- the text bioblend or requests raised.

- **Breaking (MCP):** a failure is now an MCP error result. `isError` is true, the single
  text block is that sentence, and there is nothing to parse. A client that read
  `JSON.parse(text)` on a failure and looked at `success: false`, `message` or `errorKind`
  now has to read `isError` and the text. The MCP SDK surfaces the block as
  `result.content[0].text`; a client using `raise_on_error`-style helpers gets an
  exception carrying the same string.
- `errorKind` and the `GalaxyError` classes have not moved. They are still on the error a
  library caller catches from `@galaxyproject/galaxy-ops`, and still in the CLI's json.
  Only the MCP wire changed.
- **The CLI's json failure shape is the CLI's own**, and stays
  `{"success": false, "message": "...", "errorKind": "..."}` -- no data, no count, no
  pagination. The Python server has no command line, so there is nothing to be in parity
  with: the exit code has to be read off something, `errorKind` is what it is read off (see
  the exit-code table), and what parity means here is the SENTENCE. `message` is now the
  Python tool's sentence, word for word, without FastMCP's `Error calling tool '<name>': `
  wrapper -- which belongs to the MCP surface and not to the tool.
- **Every tool's failure sentence is that server's**, which means writing its client
  libraries' prose too. Three shapes reach a caller and which one appears depends on how
  the tool asked, not on what went wrong: a bioblend GET reports
  `GET: error 404: b'<body>', 0 attempts left: <body>` -- the body twice, once as a Python
  `bytes` repr -- a bioblend write reports `Unexpected HTTP status code: 404: <body>`, and
  a request made with requests directly reports `404 Client Error: Not Found for url:
  <url>`. Around that goes `<Action> failed:`, the hint for 401, 403, 404 and 500, and the
  context dict rendered as `. Context: k=v, k2=v2`. Each operation declares its own action,
  context and shape; `python-failure.ts` writes the library prose.
- **Breaking:** `update_history` refusing an update with no fields in it, and a tool run
  Galaxy refuses with a 400 -- over its inputs or over its credentials, on `run_tool` and
  `run_user_tool` alike -- now report `errorKind: "validation"` where they reported
  `"connection"`. The CLI exit code for those changes from 69 to 64. Both are usage errors:
  an agent told "connection" backs off and retries a call that can never succeed. A refusal
  on any other status keeps the kind its status was classified with, advice or no advice: a
  500 that happens to mention credentials is still a server that fell over. The CLI replay
  asserts the exact exit code for every one of the 65 failure cases now, rather than that it
  is not zero.
- **Breaking:** these sentences changed beyond the reformatting above, because one surface
  was refusing what the other answered, or refusing it somewhere else:
  - `get_user` no longer raises on the anonymous reply `/api/users/current` gives an
    unauthenticated session. The record is handed back as it arrived and the sentence names
    the user `'unknown'`, which is what the other server says. **Library callers:** the
    exported `CurrentUser` type says so now -- `id`, `email` and `username` are optional,
    because the endpoint answers `DetailedUserModel | AnonUserModel` and the anonymous model
    has none of the three. `user.username.toLowerCase()` used to compile and then throw; it
    is a compile error now, and code reading any of the three has to check first.
  - `create_page` no longer refuses a standalone report with no title or slug, and
    `update_page` no longer refuses an edit with nothing in it. Neither refusal exists over
    there: the request goes out and Galaxy answers with its own reason.
  - `list_history_ids` raises `Failed to list history IDs: 'id'` for a history record with
    no id, where it used to report the id as `""`. That sentence is a KeyError's text,
    quoted the way the tool quotes it.
  - `get_dataset_details` asks the collections API about an id it could not read as a
    dataset, and says `The ID '<id>' is a dataset collection, not a dataset` with the
    collection's name -- rather than reporting it as not found.
  - `get_job_details` holds a provenance failure back instead of raising it: the dataset's
    own record names the job that made it, so a history whose provenance is out of reach
    still answers. The held failure is reported only if the fallback fails too, or finds no
    job. A 404 anywhere in it keeps the tool's own sentence, which does not claim whether
    the dataset or the permission was missing.
  - `get_tool_panel`'s unknown section, the version guard's refusal (which now says
    "Nothing was sent to Galaxy."), the five IWC tools' manifest failures and the two
    trsID refusals, `create_user_tool`'s three argument refusals (a mistyped container now
    names Python's type: `got int: 3`), and `get_invocations`' 200-with-an-error-body all
    read as that server reads.
- **Breaking:** every parameter the Python server declares a null branch for now accepts an
  explicit `null` and treats it as unset, where thirteen of them across seven tools refused
  it outright -- `update_history`'s five fields, `create_page`'s five, `update_page`'s two,
  `get_job_details.history_id`, `get_tool_run_examples.tool_version`,
  `get_workflow_input_template.history_id`, `list_pages.history_id`, `list_pages.search`
  and `run_tool.tool_version`. Nothing that Python declares as a plain string or integer
  takes one. `update_history`'s message names only the fields it actually sent, so a field
  passed as null is not reported as updated by the call that left it out.
- **New requests, and two clauses that come with them.** `run_tool` reads the tool's schema
  before it submits -- only when an input looks like a dataset reference, which is the
  condition that decides whether the request happens at all -- and looks up the caller's
  stored credentials for the tool, sending them with the run. Its success message gains
  ` (with credentials)` when it found some, and
  ` (inputs not pre-checked: <why>)` when the schema could not be read, with all four
  reasons worded as over there. `run_user_tool` gets the second clause from the
  representation it already holds. A refused run gets the enriched explanation: the
  parameter list read back, a structural example from one of the tool's own tests, the
  warning about Galaxy's misleading wording, and -- for a refusal that mentions credentials
  -- what to check about those instead. The credentials advice is `run_tool`'s alone, as it is
  over there: a refused `run_user_tool` gets the input explanation whatever Galaxy's reply
  mentions, because a user-defined tool has no credentials path to configure.
- **Not ported, and it shows in one place:** the input checker itself. Walking Galaxy's
  parameter model -- conditionals, repeats, sections, datatype compatibility -- is its own
  piece of work. So where the other server refuses a run on its own evidence, this one
  submits it and lets Galaxy answer; and the two clauses that name which inputs the schema
  proves wrong, and which keys it does not model, are absent from the enriched refusal.
  Everything that does not depend on the check is there, including the requests.
- A failed request that never got a reply -- a refused connection, a DNS failure, an abort
  -- is now a typed failure with the shape of a Python one rather than an exception escaping
  as a bug. The text inside it is this runtime's and not requests', and no case pins either.
- **Seventy-one new cases** on both replay suites, which is a failure case for all 42 open
  tools plus the refusals that make no request: 385 files, 223 cases, of which 65 are
  failures.
  The generator drives the real server through an in-memory MCP client for those, because a
  failure has no envelope to write down -- what it records is the `CallToolResult` the wire
  carries, plus the tool's own sentence with FastMCP's wrapper stripped off.
- **Breaking:** an off-schema request whose reply carried no body is decided by the status
  now, where the guard asked whether there was an error body to read. openapi-fetch parses a
  failed reply's body as text, which for an empty body is the empty string -- falsy -- so
  `delete_user_tool` answered `{"deactivated": true}` with `success: true` for a DELETE
  Galaxy refused with a 403 or a 404 and no body. It now fails with the same sentence any
  other refused request gets. A 204 No Content is still a success, which is what a DELETE
  usually answers with.
- The Python server moved in one place, because it contradicted itself: the three raw
  requests over the unprivileged-tools API did not check the status Galaxy answered with,
  so `delete_user_tool` reported `deactivated: true` for a DELETE that 404'd,
  `list_user_tools` sliced an error body as a page and reported
  `List user tools failed: slice(0, 25, None)`, and `run_user_tool` read one as a tool
  record and said no such tool existed. All three now fail like their siblings. See
  `mcp-server-galaxy-py/CHANGELOG.md`.

**The `#145` is a guess** -- #144 is the merge this branch starts from -- so correct it
when the PR is opened.

### The MCP and CLI envelopes are the Python server's (#140)

A prompt written against the Python MCP server reads `data[0]` and
`pagination.next_offset`. Against these packages it got an object with the page
inside it under `items`, a pagination block in camelCase under different names,
a second copy of that block travelling inside `data`, and no `count` at all. Two
servers, the same tool names, two answers. The envelope is now that server's,
key for key, on the MCP text block and on `galaxy-cli --format json` alike.

- **Breaking:** a listing's `data` is the page itself, not `{ items, pagination }`.
  `data[0]` is the first row. The exceptions are the tools where the Python
  server returns an object too: `get_tool_panel` answers with `{ entries }` or
  `{ section_id, section_name, tools }`, and `get_history_contents` with
  `{ history_id, contents }` -- in each case without the pagination block that
  used to travel inside `data` as well.
- **Breaking:** the pagination keys are the Python server's names. Old to new:
  `total` -> `total_items`, `returned` -> `returned_items`,
  `hasNext` -> `has_next`, `hasPrevious` -> `has_previous`,
  `nextOffset` -> `next_offset`, `previousOffset` -> `previous_offset`,
  `helperText` -> `helper_text`. `limit` and `offset` keep their names. Every
  field is always present, `null` where there is nothing to say, rather than
  absent -- which is what the pydantic model on the other side serialises to.
- **Breaking:** `trimmedForSize` is gone from the wire. The Python server has no
  such field and folds the fact into the helper text, which this side already
  matched word for word: a cut page's `helper_text` says "This page was cut short
  to fit the output budget, not because there is nothing more." That sentence is
  how a cut page is told apart, and in numbers it is `has_next` true while
  `returned_items` is under the `limit` asked for. A short page on its own says
  nothing -- an ordinary last page is short too, and reports `has_next: false` --
  so comparing `returned_items` with `limit` and stopping there will call the end
  of a walk a cut. `recommend_iwc_workflows` has no pagination block at all -- a
  ranking has no offset to walk -- so its cut is reported at the end of `message`
  instead.
- **New:** `count`, the number of rows in this answer, for the tools the Python
  server counts: every listing, plus `get_tool_run_examples` (test cases),
  `get_tool_citations` (citations), `get_collection_details` (elements returned,
  after truncation), `get_workflow_input_template` (input slots),
  `get_invocations` (the list, not a single invocation), `list_pages`,
  `list_page_revisions`, and `get_history_details` -- which counts everything in
  the history, and now pays for the same second request the Python tool pays for
  to get it.
- `list_pages` reports a real `total_items`, taken from the `total_matches`
  response header, where before it returned only the window it had asked for.
  Its block comes from the shared describer, like every other listing's.
- `get_invocations` no longer sends a pagination block carrying just the `limit`.
  Galaxy windows that index itself and reports no total, so there was never a
  window to describe; the Python tool sends none either.
- `list_user_tools` sends "user tools" in its helper text where it sent "tools",
  which is the noun the Python tool uses. The noun changes on the way out: a
  direct `run()` caller still gets "tools" in `Paged.pagination.helperText`.
- **Breaking for anyone importing them:** `runWithEnvelope` now returns
  `GalaxyResult<unknown>` (a projection may emit something other than what `run`
  returned), `GalaxyResult` has gained `count`, `Pagination` is the wire shape
  above, and `Operation.project` returns the whole envelope body rather than just
  a message and a window. It also takes an optional third argument, the
  collector `runWithEnvelope` puts on the context for that one call, through
  which an op hands its projection a fact its return value has no room for -- a
  total off a response header, a count from a second request. Optional at both
  ends: a context built by hand carries none and an existing projection compiles
  unchanged.
- **Breaking:** `get_history_contents` checks its window before it asks Galaxy
  anything, where it used to check nothing at all. The whole rule, which is
  `validatePagination`'s and which most of the other listings were already under
  (the list is below): the `limit` must be a whole number ("limit must be a whole number (got
  1.5)") and at least 1 ("limit must be at least 1 (got 0)"), and the `offset`
  must be a whole number and 0 or greater, both refused with the one sentence
  ("offset must be 0 or greater (got -1)", "offset must be 0 or greater (got
  0.5)"). None of those windows had a page to describe: `limit: 0` reported more
  to come with a next offset equal to the one asked for, so a walk sat where it
  was for ever; a negative offset sliced from the end of the list and then
  claimed a next page back inside what it had just returned; and a fractional one
  is not a row count. There is still no ceiling on the limit, because neither
  server caps this tool.

  A fraction is where the two servers agree by different means, and it is worth
  knowing which: `_validate_pagination` over there never sees one, because the
  tool is typed `int` and pydantic refuses `1.5` at the boundary with "Input
  should be a valid integer, got a number with a fractional part". These surfaces
  declare `z.number().int()` for the same parameters, so a fractional window
  never reached the operation from the MCP or CLI wire either -- what is new is
  the library path, where `getHistoryContents({ historyId, limit: 1.5 })` used to
  return a page and now throws. Both sides refuse the same windows; only the
  sentence and the shape of the refusal differ, which is the failure envelope
  named at the end of this entry.

  Not every listing is under that rule, and the earlier claim that they all were
  was too broad. Ten check the window themselves, the same ten on both servers:
  `get_history_contents`, `get_iwc_workflows`, `get_tool_panel`,
  `list_history_ids`, `list_user_tools`, `list_workflows`,
  `recommend_iwc_workflows` (a limit and no offset -- a ranking has no window to
  walk), `search_iwc_workflows`, `search_tools_by_keywords` and
  `search_tools_by_name`. `list_pages` hands its `limit` and `offset` to Galaxy
  instead of slicing a page itself, so the window is Galaxy's to judge, and
  `get_invocations` likewise passes its limit along and takes no offset at all.
  And `get_histories` still validates nothing on either side: `limit: null` there
  means "every history" rather than a page size, so the floor is not its rule,
  and on that no-limit branch a negative offset is read differently by each
  server -- a divergence older than this entry, left alone deliberately rather
  than settled by a rule nobody has chosen yet.
- **Unchanged, with four exceptions:** every operation's `run()` result,
  `Paged<T>` and its camelCase `PaginationInfo`. A TypeScript caller importing an
  op directly, and code mode with it, sees exactly what it saw before -- the same
  wire-versus-library split as the parameter-name change above -- except for the
  four places where the library was not doing what the Python server does and so
  had to move with it:
  - `getHistoryContents` throws for the windows above instead of returning a page.
  - `recommendIwcWorkflows` tokenises intents and readmes by Unicode word
    boundaries, as `re` does and as JavaScript's `\b` does not. An intent of
    "café" has no searchable term in it rather than the term `caf`, a readme
    saying "protéomique" no longer indexes `prot`, and a ranking over text that is
    not plain ASCII can come back in a different order or not at all. Plain ASCII
    text, which is nearly all of the IWC manifest, ranks exactly as before.
  - `searchToolsByName`, `searchToolsByKeywords` and `searchIwcWorkflows` fold
    case with the Python server's `str.lower()` rather than `toLowerCase`, both
    the mapping and the final-sigma rule (below). A query of a capital letter
    Unicode gave a case mapping after that server's edition no longer matches a
    tool named with the small one -- the other server never made that match --
    and a capital sigma is final or not according to which characters that
    server calls cased, so a tool named U+1C8A followed by U+03A3 lowercases to
    an ordinary sigma and a query of an ordinary sigma finds it.
  - `cleanReadmeSummary` is `_clean_readme_summary`'s output now, which moves
    `readme_summary` on the four operations that enrich a manifest entry
    (`get_iwc_workflows`, `get_iwc_workflow_details`, `recommend_iwc_workflows`,
    `search_iwc_workflows`) and the summary line of a workflow guide. Whitespace
    is Python's set -- a leading byte order mark no longer hides a markdown
    heading, a next-line character now does -- and the 300-character cut is
    measured and taken in code points, so a summary carrying an emoji keeps it
    whole rather than ending in half of one.
- The `message` of the nine listings the output budget can cut --
  `get_iwc_workflows`, `get_tool_panel`, `list_history_ids`, `list_user_tools`,
  `list_workflows`, `recommend_iwc_workflows`, `search_iwc_workflows`,
  `search_tools_by_keywords`, `search_tools_by_name` -- is now the Python
  server's sentence word for word. That is not cosmetic: the budget is measured
  on the whole envelope, `message` included, so prose of a different length cuts
  the page at a different row. A page of two histories weighing exactly 50,000
  bytes with one sentence and 50,011 with the other returned two rows on one
  surface and one on the other. That includes a tool's early returns:
  `recommend_iwc_workflows` says "No workflows in IWC manifest" when the IWC
  manifest is empty and "No searchable terms in query" when the intent tokenises
  to nothing, rather than reporting that nothing matched -- three different
  reasons to get an empty ranking, and only one of them is the query being too
  broad. `list_history_ids` says "No histories found" for an account with none.
- **The Unicode data is the Python server's, by table rather than by rule.** A
  word boundary, the whitespace a summary is split on and a lowercased needle are
  all decided by Unicode data, and the two runtimes read different editions of it
  -- Node 22 is on 17.0, CPython 3.12 reports 15.0.0, and 9,661 code points are
  word characters to the first and not to the second. Spelling `\w` out as
  `[\p{L}\p{N}_]` therefore still put a word boundary in a different place on
  each side: an intent of "rnaseq" followed by one of those letters was five
  ranked workflows on one server and "No searchable terms in query" on the other.
  So the tokeniser and the text helpers read a table instead, generated from the
  contract interpreter's own answer for every code point in the space
  (`mcp-server-galaxy-py/tests/testdata/python-unicode-15.0.0.json`, written by
  `uv run python -m tests.python_unicode`) and copied into
  `packages/galaxy-ops/src/python-unicode-data.ts`, with a test comparing the two
  copies row for row. Whitespace needed no new table: `isPySpace` was already a
  written-down copy of that interpreter's 29 code points and still matches it
  exactly, and it is now compared against the file too. Lowercasing takes two
  tables and a rule, because `str.lower()` is two things: a mapping, shipped
  whole (1,433 code points, U+0130 to two of them), and one context-sensitive
  case -- a capital sigma is a FINAL sigma when a cased character stands behind
  it and none in front, with only case-ignorable characters in between. Which
  characters those are is Unicode data again, so both sets are read off the
  contract interpreter (4,259 cased code points in 150 ranges, 2,707
  case-ignorable in 437) and the rule is applied over them. Nothing in
  `pyLower` calls `toLowerCase` or a Unicode property class any more: a list of
  exceptions only covers the code points whose own lowercase differs, and in a
  name ending U+1C8A followed by a capital sigma neither character's own
  lowercase differs at all -- the name still ends in a final sigma under this
  runtime's tables and an ordinary one under that server's, which is one search
  result against none. The tables are held
  to the interpreter at both ends: it checks that the rule over them reproduces
  its `lower()` for every code point in the space in four contexts each, and
  the checked-in sample of its own output
  (`python-lower-probes-15.0.0.json`, 6,392 strings) is what this side's copy
  is compared against. Moving to an interpreter with newer tables is a
  deliberate regeneration and a note here, not a silent change of answer.
- **Not aligned yet, and not claimed to be:** the `message` text of every other
  tool, which the two servers still word differently, and the failure envelope --
  Python raises and FastMCP turns that into an MCP error, while these surfaces
  answer with `{ success: false, message, errorKind }`. Both are named as the
  next result-shape rows rather than quietly left out.

Backed by golden fixtures rather than by reading both sides: the Python suite
generates what its tools emit for a set of calls, with the Galaxy replies they
were answered with (`uv run python -m tests.envelope_fixtures`), and the MCP
server and the CLI each replay all 89 of those cases against those replies and
compare keys, `data`, `count` and `pagination` exactly, plus `message` for the
nine listings above. Nothing is skipped on either surface, the pages the budget
cut included -- which is also why `galaxy-cli` measures the budget against the
compact line the other surfaces measure and prints indented afterwards, rather
than measuring its own indentation and cutting a shorter page than MCP would
for the same call.

### What is inside `data` is the Python server's (#142)

The envelope PR settled the shape around the payload -- `data`, `success`,
`message`, `count`, `pagination` -- and left the payload itself alone. Three
tools got a `count` and no golden case because their `data` did not match at
all, and five smaller differences were written down and not acted on. This is
that list.

- **Breaking:** `get_history_details` answers with `{ history, contents_summary }`
  rather than the bare history record. `data.history` is what Galaxy sent;
  `data.contents_summary` is `{ total_items, note }`, the number of items in the
  history -- deleted and hidden included, which is why it costs a second request
  -- and the sentence the Python tool puts beside it. `run()` still returns the
  record itself.
- **Breaking:** `get_collection_details` answers with the Python tool's
  normalised object -- `{ collection_id, history_content_type, collection,
  elements, elements_truncated, note }` -- rather than Galaxy's record with its
  `elements` sliced. Each element is flattened to `{ element_index,
  element_identifier, element_type, object_id, name, state, extension,
  file_size }`, one level deep: a nested collection keeps its `object_id` and
  comes back with the dataset fields empty rather than recursed into. `run()`
  still returns Galaxy's record, truncated.
- **Breaking:** `get_tool_run_examples` always states `requested_version`. It is
  `null` when the caller named no version, where the key used to be absent.
- **Breaking:** `list_history_ids` calls a history with no name `"Unnamed"`,
  which is the word the other server uses, rather than the empty string. A name
  Galaxy sent as `null` stays null and an empty one stays empty -- the word
  stands in for a missing field, not for a blank one.
- **Breaking:** `list_pages` sends the same pagination block every other listing
  sends. It now carries `helper_text` instead of `null`, and `next_offset`
  advances by the rows that came back rather than by the `limit` asked for, so a
  short page no longer points past rows nobody has seen. The Python tool moved
  first: it was the last listing there still hand-building its own block.
- `get_workflow_input_template` builds the same slots as the other builder.
  `step_uuid` is stated as `null` for a step with no uuid rather than left out; a
  `step_index` Galaxy sent as null skips the step instead of falling through to
  its id; a tool step whose `type` happens to read as an input discriminator is
  no longer templated as an input; and an empty `parameter_type` on a param falls
  through to the step's.
- A workflow's steps are walked in a stated order on both servers, because a JSON
  object has none the two languages agree on: numeric key ascending for keys that
  are non-negative integers written canonically -- no leading zeros, no sign --
  then the remaining keys in the order they arrived. That changes `tools_used` on
  the four IWC operations, the `inputs` and `outputs` of
  `get_iwc_workflow_details`, and the slot order of `get_workflow_input_template`
  for any workflow whose step keys do not arrive sorted. The same rule says which
  key is a step index, which retires a second skew: `1e2` and `0x10` used to be
  read as indexes on one side and skipped on the other.
- `get_iwc_workflow_details` reads a step's `label` and `annotation` and an
  output's `label` the way the other server reads them: a value that is present
  is the value, `null` and `""` included, and only an absent key falls back to
  `Input N`, `Step N`, the `output_name` or `""`. A `.ga` export states the labels
  it does not have as `null`, so `name: null` is now the honest answer where it
  used to read `Step 7`.
- `searchToolsByName`, `searchToolsByKeywords` and `searchIwcWorkflows` test for
  a substring by code point, as Python's `in` does, rather than by UTF-16 code
  unit as `String.prototype.includes` does. A query that is half of a surrogate
  pair no longer matches the other half of an astral character. It takes a lone
  surrogate in the query to reach, which the JSON-RPC wire does carry.
- Not changed, deliberately: `get_tool_panel` gains no `tool_count` or
  `section_count` for the whole server. The Python tool has no such keys -- its
  overview answers with `entries`, and a section entry's `tool_count` is the
  tools directly inside that section, a sub-section neither counted nor walked
  through. Two fixtures on a nested panel pin that.

Twenty-one more golden cases, 89 in all across twenty tools, and the three tools
the envelope PR could only count are now compared in full on both surfaces. Still
not aligned: the `message` text of every tool but the nine listings, and the
failure envelope. One new wrinkle in that second one -- a lone-surrogate query is
a call the Python server cannot answer at all, because its message echoes the
query and `pydantic_core` refuses to serialise a lone surrogate, where these
surfaces answer with an empty page.

### A golden case for every open tool (#143)

The envelope and payload rounds compared twenty tools in full and left twenty-two
with no fixture at all, which is where a difference hides. Every open tool now has
golden cases generated from the Python server and replayed on both surfaces, and
the differences they turned up are below.

- **Breaking:** `run_tool` submits and returns, and answers with Galaxy's own
  submission record. It used to POST `/api/jobs`, poll `/api/tool_requests/{id}`
  and then wait for every job it spawned, answering with
  `{ toolRequestId, jobs, implicitCollections, state: "ok" }` once they were all
  terminal. The Python tool POSTs `/api/tools` and hands back what Galaxy said --
  `{ outputs, output_collections, jobs, implicit_collections, ... }` with the jobs
  in their starting state -- and a call that blocks for the length of a
  bioinformatics job is a different tool from one that queues it. Poll the jobs
  with `get_job_details`. The queue-and-wait path is still here and is now
  exported as `executeToolRequest`, with its `ToolRun` result, for a caller who
  wants it. The inputs go with it: `/api/tools` takes Galaxy's legacy format, as
  the Python tool sends it, so a parameter inside a section, conditional or
  repeat is one flat key joined with `|` (`advanced|threshold`), and the nested
  `{ advanced: { threshold } }` this op used to describe is read by the legacy
  parser as nothing at all -- the default applies. A `{ __class__: "Batch" }`
  wrapper is likewise the other path's spelling. The schema text and summary now
  say so.
- **Breaking:** `invoke_workflow` hands back every invocation a batch run made.
  Galaxy answers a batch with a list, and this took the first element of it and
  dropped the rest; the Python tool passes the list through, so now this does too.
  A single invocation is unchanged. `InvokeWorkflowResult` (the op's output type)
  is `InvocationResult | InvocationResult[]`, and the summary line names every id.
- **Breaking:** `get_server_info` answers the way the Python tool does, in three
  ways. The list of things this server is too old to run is `unsupported_tools`
  rather than `unsupported_ops`, and it is sorted by name. `config` is the sixteen
  fields that tool lifts out of `/api/configuration` by name -- `brand`,
  `logo_url`, `welcome_url`, `support_url`, `citation_url`, `terms_url`,
  `allow_user_creation`, `allow_user_deletion`, `enable_quotas`,
  `ftp_upload_site`, `wiki_url`, `screencasts_url`, `library_import_dir`,
  `user_library_import_dir`, `allow_library_path_paste` and
  `enable_unique_workflow_defaults` -- rather than Galaxy's whole configuration; a
  field Galaxy did not mention reads `null`, and an unmentioned `brand` reads
  `"Galaxy"`. And `version_source` is gone from the wire: the other server sends
  no such key, so a caller could not rely on it. Whether the version was supplied
  rather than fetched was still said in the summary line at this point; the entry
  below moves it onto the library result instead, because the other server's
  sentence does not say it either.
  `UnsupportedOp` is now
  `UnsupportedTool` and `ServerConfigSummary` is exported beside it.
- **Breaking:** `get_page`, `create_page` and `update_page` drop the expanded
  `content` on an HTML page too. They dropped it only for a page that had a
  `content_editor` to keep instead, which left an HTML page -- where Galaxy fills
  content_editor on the markdown path only -- answering with its rendered body
  where the Python tool answers without it. `content` is the expanded form either
  way, so a caller editing it and sending it back bakes the expansion into the
  page; `get_page`'s `includeRendered` is how to ask for it on purpose.
- **Breaking:** `get_dataset_details` answers with `{ dataset, dataset_id }` and
  puts `preview` beside them, rather than spreading Galaxy's record at the top
  level with the preview mixed in. `data.dataset` is what Galaxy sent and
  `data.dataset_id` is the id that was asked for, so it is there even for a record
  that carries no id -- and a Galaxy that grew a `preview` field of its own could
  no longer collide with ours. The preview itself has not moved.
- **Breaking:** `get_user` answers with Galaxy's whole user record rather than
  `{ id, email, username }`. A DetailedUserModel carries the disk usage, the
  quota, the tags in use and the stored preferences, and the Python tool passes
  all of it through. The three named fields are still there and are still what
  the anonymous-response guard insists on, so a caller reading only those is
  unaffected; `CurrentUser` has gained an index signature for the rest.

Fifty-three more golden cases, 143 in all across all forty-two open tools, so
every tool either surface serves is now replayed on both and compared key for key:
the key set, `data`, `success`, `count` and `pagination`, and `message` for the
nine budgeted listings. `PARITY.md` gains a `Cases` column saying how many each
tool has, and the parity check fails on an open tool that has none. Still not
aligned at this point: the `message` text of every tool but those nine -- which
is the entry below -- and the failure envelope.

### Every tool's `message` is the Python server's sentence (#144)

`message` is the first thing an agent reads and the only part of the answer
written for it rather than for a parser, and until now it was the one field the
two servers were free to word their own way. Nine of the forty-two open tools
matched, because their sentence is measured against the output budget and decides
where a page is cut; the other thirty-three said something of their own. Every
tool's sentence is now the Python server's, byte for byte, on the MCP text block
and on `galaxy-cli --format json` alike, and all 152 golden cases compare it
exactly rather than checking that it is a non-empty string.

- **Breaking:** the sentence changed for thirty tools. A caller matching on the
  old text will stop matching. In one line each, old to new:
  `cancel_workflow_invocation` "Cancelled invocation X" -> "Cancelled workflow
  invocation 'X'"; `create_history` "Created history ID (NAME)" -> "Created
  history 'NAME'", naming the name that was asked for rather than the record;
  `create_page` "Created page ID (TITLE)" -> "Created page 'ID'";
  `create_user_tool` "Created user tool UUID" -> "Created user-defined tool
  'NAME'", from the representation that was sent; `delete_user_tool`
  "Deactivated user tool UUID" -> "Deactivated user-defined tool 'UUID'";
  `get_collection_details` "Collection ID (N elements)" -> "Retrieved collection
  'NAME'"; `get_dataset_details` "Dataset ID state=S" -> "Retrieved details for
  dataset 'NAME'"; `get_histories` "N of M histories" -> "Retrieved N of M
  histories", and "Retrieved N histories" when no limit was given;
  `get_history_contents` "N of M item(s)" -> "Retrieved N items from history";
  `get_history_details` "History ID state=S" -> "Retrieved details for history
  'NAME'"; `get_invocations` "Invocation ID state=S" -> "Retrieved invocation
  'ID'" for one, and the plural is written for a list of one; `get_job_details`
  "Job J for dataset D" -> "Retrieved job details for dataset 'D'"; `get_page`
  "Page ID (TITLE)" -> "Retrieved page 'ID'"; `get_page_revision` "Revision R of
  page P (SOURCE, content_editor from X)" -> "Retrieved revision 'R' of page
  'P'"; `get_server_info` "Galaxy at URL (version V)" -> "Retrieved server info
  for URL"; `get_tool_citations` "N citation(s) for NAME" -> "Retrieved N
  citations for tool 'ID'"; `get_tool_details` "Tool ID (NAME vV)" -> "Retrieved
  details for tool 'ID'"; `get_tool_input_template` "Input template for ID (N
  top-level param(s))" -> "Built an input template for tool 'ID'. Replace
  placeholders (e.g. <dataset_id>) and pass the result as `inputs` to run_tool.";
  `get_tool_run_examples` "N test case(s) for ID" -> "Retrieved N test cases for
  tool 'ID'"; `get_user` "Authenticated as NAME <EMAIL>" -> "Retrieved user info
  for 'NAME'"; `get_workflow_details` "Workflow ID (NAME)" -> "Retrieved details
  for workflow 'NAME'"; `get_workflow_input_template` "N input slot(s) for
  workflow W" -> "Built an input template for workflow 'W' (N slot(s), source:
  style=run). Fill inputs_template and invoke with
  inputs_by='step_index|step_uuid'."; `import_workflow_from_iwc` "Imported
  workflow ID (NAME)" -> "Successfully imported workflow 'TRS_ID'";
  `invoke_workflow` "Invoked workflow W (invocation I)" -> "Invoked workflow 'W'";
  `list_page_revisions` "N revision(s) for page P" -> "Retrieved N revisions for
  page 'P'"; `list_pages` "N page(s)" -> "Retrieved N pages";
  `revert_page_revision` "Reverted page P to revision R as NEW" -> "Reverted page
  'P' to revision 'R'"; `run_tool` "Submitted T to history H (N job(s))" ->
  "Started tool 'T' in history 'H'"; `run_user_tool` "Submitted user tool UUID to
  history H" -> "Started user tool 'TOOL_ID' (UUID: UUID) in history 'H'";
  `update_page` "Updated page P (FIELDS)" -> "Updated page 'P'".
- **Breaking:** `get_server_info`'s wire answer no longer says whether the version
  it reports was supplied by the caller or fetched from the server -- the other
  server has no such field and its sentence does not say it, and nobody on the
  MCP or CLI surface can supply a version anyway. The one caller who can, a
  library caller handing `createGalaxyContext` a `serverVersion`, reads it on the
  op's own result: `ServerInfo.version_source` is `"server"`, `"supplied"` or
  `"unknown"`, and comes off in the projection to the wire, the way
  `trimmedForSize` does. A version that was never asked of the server is not
  reported as if it had been.
- **New in the sentence:** `run_tool` reports the version that RAN when a version
  was asked for, read off the jobs Galaxy answered with -- " at version 0.74", or
  " at version 0.74 (not the 0.72 requested)", or " at an unreported version (0.72
  requested)" when the jobs name none or disagree. Asking Galaxy for a version
  does not get you that version; its toolbox falls back to an installed one, and
  only the reply says which ran. `get_workflow_input_template` says which of its
  two sources the template was built from, and `run_user_tool` names the Galaxy
  tool id behind the uuid.
- **Not reachable here:** the Python `run_tool` and `run_user_tool` can add two
  more clauses, "(with credentials)" when a stored credential context went with
  the run and "(inputs not pre-checked: ...)" when their schema preflight could
  not be made. Neither piece of work exists on this surface, so neither clause is
  produced; the gap is the one the golden-fixtures entry above already recorded.
- Eight golden cases were added for message branches nothing exercised: a name
  read with `dict.get` falling back to the id in three tools, a created page whose
  reply carries no id, a representation whose name is stated as null, two of
  `run_tool`'s version branches, and a keyword search with two keywords, whose
  sentence joins them. 152 cases in all.
- The nine budgeted listings are untouched: their sentences already matched, so
  no page is cut at a different row than before.

## 0.2.0 (tagged, never published -- shipped in 0.3.0)

Breaking, and the first release since the packages went up on npm. Everything in
`0.1.0` that a caller could reach still works the same way except where this
entry says otherwise.

### MCP tools take the Python parameter names

The Python MCP server and this one exposed the same tools under different
parameter names -- `get_history_details` wanted `history_id` from one and
`historyId` from the other -- so a `tools/call` payload was only ever right
against the server it was written for. `galaxy-mcp` now advertises and accepts
the Python spelling for every parameter of every tool.

- **Breaking (`galaxy-mcp`):** every tool is now closed to arguments it does not
  declare (`additionalProperties: false`, as all 46 of the Python server's tool
  schemas do), so an unrecognised name is refused rather than dropped -- and a
  camelCase one is answered with the name to use: `Unrecognized parameter:
  "historyId" -- did you mean "history_id"?`. Dropping it was the dangerous
  answer: `upload_file_from_url` with the old `historyId` would have uploaded
  into the default history. That holds for every name a caller can write,
  including `__proto__`, which the MCP SDK's own argument parser discards before
  a tool's schema ever sees it and which is refused a step earlier for that
  reason. The argument list is read once, where the call arrives, and the keys
  counted there are counted off the same copy the SDK goes on to parse -- so a
  caller that hands over a live object rather than JSON text cannot answer one
  thing to the count and another to the parser. What is counted is the own
  string keys that parser drops: `__proto__`, and any property that is not
  enumerable. A symbol key is not one a caller can write as JSON text and is not
  in that count, so an enumerable one is refused by the parser itself as an
  invalid key and a hidden one is dropped as it always was.
- A `tools/call` that sends no `arguments` field at all is accepted for a tool
  whose parameters are all optional, which is what the Python server does;
  `get_user` was refused before.
- The server tells a client the version this package was published as, rather
  than `0.0.0`.
- Keys *inside* an object-valued argument -- a workflow's `inputs`, a tool's
  parameters, a user tool's `representation` -- are the caller's own data and are
  passed to Galaxy exactly as written. One key was not, in `0.1.0`, on the two
  surfaces that validate a call against these schemas: the five parameters that
  take an object (`run_tool.inputs`, `run_user_tool.inputs`,
  `create_user_tool.representation`, `invoke_workflow.inputs` and
  `invoke_workflow.params`) were declared as zod records, a record parses by
  copying the object into a fresh one, and zod skips a key named `__proto__`
  while copying -- so a `create_user_tool` whose representation carried one
  succeeded and posted a document its caller had not written, over MCP and from
  the CLI alike. An op imported straight from `@galaxyproject/galaxy-ops` runs
  without its schema being parsed at all and never lost the key. Those five are
  copied the way a record copies now, with that key carried across instead of
  dropped, which is what the Python server's `dict[str, Any]` does with it. That
  one key is the whole of it: everything else a record does with a key still
  holds -- an own property that is not enumerable is dropped, a symbol key is
  refused, a getter is read once and what it returned is what is stored -- and
  the object itself is read once, where it arrives, so what Galaxy is posted is
  what that one read found. One thing those five refuse where `0.1.0` took it: a
  value that presents itself as a record without being one -- a Proxy around a
  class instance that answers `Object` when it is asked for its `constructor` --
  is refused with `expected record, received <Name>`, because the question is
  asked of the copy this surface took and that copy is built on the prototype
  the value really had (a class instance plain and simple was refused before and
  is refused now). The schema each of them advertises has not changed by a byte.
- `@galaxyproject/galaxy-ops` still takes camelCase: an op imported from
  TypeScript is called exactly as it was. `galaxy-cli`'s flags are kebab-cased
  from those same TypeScript names and have not moved (`--tool-version`,
  `--history-id`).
- A tool's own help names a parameter the way the surface reading it takes that
  parameter -- `section_id` over MCP, `--section-id` from the CLI -- so following
  what a tool says about itself works on the surface you read it from.

### Listings page, cap and budget themselves (#127)

The history, tool, workflow and IWC listings return one page at a time, with the
defaults, ceilings and byte budget the Python server uses -- including where it
uses none.

- **Breaking:** these listings return a page rather than everything they find.
  Ten of them return it as `{ items, pagination }` where they used to hand back
  a bare array: `get_histories`, `get_history_contents`, `list_history_ids`,
  `list_workflows`, `list_user_tools`, `search_tools_by_name`,
  `search_tools_by_keywords`, `get_iwc_workflows`, `search_iwc_workflows` and
  `recommend_iwc_workflows`, whose `pagination` carries no offset because a
  ranking is one result rather than a window. `get_tool_panel` was an object
  before and has two shapes now: `{ entries, pagination }` for the overview of
  the sections, and `{ section_id, section_name, tools, pagination }` for one
  section's tools.
- Each of the eleven names its `limit` default in its own help except
  `get_histories`, which has none -- unset still returns every history Galaxy
  sends. Nine of them refuse a `limit` over their ceiling before the call goes
  out, and cut a page that would still be too large for a model to read, saying
  so in `pagination` (`trimmedForSize`, and a sentence in `helperText`).
  `get_histories` and `get_history_contents` are the two with neither a ceiling
  nor an output budget -- the Python server caps and budgets neither of them
  either -- so a page from those two goes out at whatever size it comes to.
- `get_histories` and `get_history_contents` fetch the whole list and then
  count, filter and slice here rather than asking Galaxy to, and
  `get_history_contents` sorts here too, so their totals are real totals.
- **Breaking:** the name filters on `get_histories` and `list_workflows` match
  the whole name, as bioblend does, rather than a case-insensitive substring.
- **Breaking:** `get_tool_panel` answers with an overview of the sections and
  drills into one with `section_id` (`--section-id`), instead of returning the
  whole panel. `get_iwc_workflows` hands back the same enriched summaries
  `search_iwc_workflows` does rather than raw manifest entries, because one raw
  entry runs to hundreds of KB; the full record is one
  `get_iwc_workflow_details` call away.
- A refused window reports `errorKind: "validation"` (CLI exit code 64).

### `get_invocations` lists as well as fetches (#128)

- **Breaking:** `invocation_id` is optional. Given one, the tool returns that
  invocation's detail as before; given anything else -- a workflow, a history, or
  nothing at all -- it returns a list of summaries, so the return is now a union
  of the two.
- **Breaking (`galaxy-cli`):** `get_invocations` takes `--invocation-id` rather
  than a positional argument, because it no longer has one required input.
- `invoke_workflow` accepts `inputs` and `params` as JSON strings as well as
  objects, which is what a CLI flag and some MCP clients actually send.
- **Breaking:** when `invoke_workflow`'s preflight refuses an input Galaxy would
  have rejected -- a VCF dataset handed to a FASTQ input -- it reports
  `errorKind: "validation"` and the CLI exits 64, where it reported
  `errorKind: "connection"` and exited 69. Nothing reached Galaxy in either case,
  and the message is word for word the one it was; what changes is what a caller
  branching on the kind or the exit status does about it. `"connection"` told an
  agent to back off and retry, which for a wrong argument loops for ever. A
  non-object `inputs` or `params` is `"validation"` for the same reason.

### Arguments are decoded the way the other server decodes them (#130)

FastMCP validates a tool call with pydantic in its non-strict mode, so the Python
server has always taken `"5"` for an integer and `"yes"` for a boolean. Both
surfaces here now do the same, at argument validation, without changing what the
schemas advertise.

- `"5"`, `" 5 "`, `"05"`, `"5.0"`, `"1_000"`, `5.0` and `true` are integers;
  `"yes"`, `"off"`, `"True"`, `1` and `0` are booleans -- the same table pydantic
  accepts, including its whitespace rules. Anything outside it is still refused.
- **Breaking:** `get_collection_details` truncates the element list whether or
  not you asked it to, which is what the Python tool has always done.
  `max_elements` declares its default of 100, and where omitting it used to hand
  back every element a collection had -- 101 of 101 -- it now hands back 100.
  Ask for more by asking.
- **Breaking:** the four schemas still built on `z.coerce.number()` --
  `get_collection_details`'s `max_elements`, `get_workflow_details`'s `version`
  and `list_pages`'s `limit` and `offset` -- are plain integers now, so what they
  take is the table above rather than whatever JavaScript's `Number()` makes of
  it. `"5"` and `true` still arrive as 5 and 1, and `false` still arrives as 0 on
  all four, because that is what pydantic makes of it. `"0x10"`, `"1e2"` and
  `[1]` are refused on all four where they used to become 16, 100 and 1. `""`
  and `[]` used to become 0 on `version` and `offset` and are refused now; on
  `max_elements` and `limit` they were already refused, because the 0 they
  coerced to failed those two schemas' positive floor. `null` is the one that
  changed meaning: `version: null` says "no version" rather than version 0,
  `offset: null` is refused where it used to be 0, and `max_elements: null` and
  `limit: null` were refused before and are refused now. (`list_pages` arrived
  after 0.1.0, so no published version ever coerced or floored its two.)
- **Breaking:** the floors those four carried go with the coercion, because the
  Python schemas declare bare integers and validate neither -- so a value this
  surface used to refuse now runs. A negative `version` or `offset` goes out to
  Galaxy as written. `max_elements: 0`, which `false` also decodes to, is
  accepted and hands back an element list with nothing in it; `list_pages`'s
  `limit: 0` is accepted and asks Galaxy for an empty page. Both of those were
  refused before. The nine capped listings validate their own window and still
  refuse one, with `errorKind: "validation"`.
- Ten other parameters declare in the advertised schema the default their op was
  already applying, so an agent reading a tool can see it; what those ten do is
  unchanged.
- An argument list that arrives as a live object rather than as JSON text is
  decoded even when this realm did not parse it: whether a value is an argument
  list at all is zod's own question now, the one the SDK's parser asks before it
  takes the object, and not a test of the prototype's identity -- so `"5"` in an
  object a `vm` context parsed becomes 5 the way it does from any other peer. A
  Date, a Map and a class instance are still not argument lists, and a call
  carrying one is still refused rather than run on its defaults. The container
  holding the call is read the way the SDK reads it too: a `params` that is a
  class instance, or that keeps `name` on a prototype, is a call the SDK runs, so
  it is a call this decodes and inspects -- and every field of it is read once,
  at the transport, so what is inspected is what runs. A caller sending JSON text
  is unaffected by any of this, while an in-process caller handing live objects
  over an `InMemoryTransport` has each of the fields those schemas declare, and
  each own enumerable key of the containers holding them, read exactly once, at
  the boundary, and what was read is what runs -- an object that answers
  differently when asked again has nothing further to say about those. What sits
  inside `_meta` or `task`, or on a prototype, is passed on rather than copied
  and is read by the SDK and by zod as often as they read it.

### `get_dataset_details` previews the dataset by default (#134)

- **Breaking:** `get_dataset_details` asks Galaxy for the dataset's own text
  peek (`GET /api/datasets/{id}/get_content_as_text`) whenever the dataset is in
  the `ok` state, and returns it as `preview` beside the dataset payload -- the
  first ten lines by default -- where `0.1.0` returned the payload alone and
  made no second request. `include_preview: false` (`includePreview` from
  galaxy-ops, `--no-include-preview` from the CLI) restores the single request;
  `preview_lines` sets the slice. The preview has the three shapes the Python
  tool returns: the text, `lines: null` with an `error` and Galaxy's own
  truncation flag for a datatype Galaxy has no text for, and `lines: null` with
  an `error` alone when the peek could not be taken -- a failed peek is reported
  in `preview`, never as a failure of the call.
- `download_dataset` declares `require_ok_state` (default true) and takes
  `use_default_filename` (default true) the way the Python tool takes it, which
  is to say it changes nothing: the flag is inert on both servers, and neither
  writes a file the caller did not name. Its description no longer claims the
  bytes come back "in memory" without `file_path`; what comes back then is
  metadata (`file_size`, `suggested_filename`, `content_available`), and
  `file_path` is the only way to get the content.
- `upload_file_from_url` declares the `file_type` (`"auto"`) and `dbkey` (`"?"`)
  defaults it was already applying.

### `recommend_biocontainer`, and a command line for list parameters (#136)

- `recommend_biocontainer` resolves a verified `quay.io/biocontainers` image for
  a list of conda packages (`samtools=1.17`, `bwa`), the way the Python server's
  tool of the same name does, and is the container to give `create_user_tool`
  instead of a guessed tag. It is a port of Galaxy's mulled recommender:
  the mulled-v2 name and version hashes, PEP 440 ordering with the legacy
  fallback, exact-or-newest selection, a five-minute cache, and Python's error
  model reply for reply -- which quay.io answers mean "no container", which
  become a failed lookup with the reason in `notes`, which fall back to the
  newest build along the way, and which are an error -- pinned by tests against
  Galaxy's own cases rather than restated here. It reaches quay.io directly,
  which is the second host besides Galaxy
  these packages talk to (the IWC manifest is the other). Where Node's runtime
  answers differently from CPython's on inputs a registry does not send --
  codec tables beyond UTF-8/16/32 and Latin-1, the JSON decoder's own error
  text and limits, socket timing at the edge of the twelve-second budget -- the
  difference is listed at the top of `galaxy-ops/src/mulled.ts` rather than
  ported.
- **Breaking (`galaxy-cli`):** a list-typed parameter is a repeatable flag.
  `search_tools_by_keywords` took its keywords as a positional that could only
  ever arrive as one string, which its schema refused, so the command had no
  working form; it takes `--keywords bwa concatenate` (or `--keywords bwa
  --keywords concatenate`) now, `update_history --tags` works the same way, and
  `recommend_biocontainer --packages samtools=1.17 bwa` runs end to end.

### Also since 0.1.0

- Pages: `list_pages`, `get_page`, `create_page`, `update_page`,
  `list_page_revisions`, `get_page_revision` and `revert_page_revision` (#112).
- Operations that need a newer Galaxy than the oldest these tools speak to
  declare it, and are refused before anything is sent: `errorKind: "version"`
  over MCP, exit code 76 from the CLI, and the bound in the tool description.
  `get_server_info` reports what the connected server cannot run (#114).
- `galaxy-ops` has an entry a browser can run. The default one registers every
  operation, and `download_dataset`, `upload_file` and `recommend_biocontainer`
  need a filesystem or `node:crypto`, so a bundler pulling the package in for
  the rest got the Node builtins with them. A bundler resolving the `browser`
  export condition, or an import of `@galaxyproject/galaxy-ops/browser`, now
  gets everything but those three and no `node:` import in the bundle.
- `galaxy-ops`'s `typescript` peer dependency is optional and accepts `>=5.5`
  rather than `>=6`, so a project on TypeScript 5 can use the emitted
  declarations, which need nothing newer.

## 0.1.0 (2026-06-26)

First release of the three packages on npm.
