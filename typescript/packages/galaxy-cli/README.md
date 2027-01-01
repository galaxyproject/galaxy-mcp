# @galaxyproject/galaxy-cli

Galaxy agent operations on the command line. One subcommand per operation --
histories, datasets, tools, workflows, pages, and the IWC catalog -- with table / JSON
output and meaningful exit codes. Built on
[`@galaxyproject/galaxy-ops`](https://www.npmjs.com/package/@galaxyproject/galaxy-ops).

## Install

```bash
npm install -g @galaxyproject/galaxy-cli   # provides `galaxy-cli` and `gxy` (the same program, shorter name)
# or run without installing:
npx @galaxyproject/galaxy-cli --help
```

Requires Node.js `>=22.19`.

## Usage

Set your [Galaxy](https://galaxyproject.org/) connection, then run a command:

```bash
export GALAXY_URL=https://usegalaxy.org/
export GALAXY_API_KEY=your-api-key

galaxy-cli get_user
galaxy-cli --format json get_histories --name rnaseq
galaxy-cli get_workflow_input_template <workflowId>
galaxy-cli invoke_workflow <workflowId> --inputs @inputs.json --history-name "WF run"
```

Credentials come from the `--url`/`--api-key` flags, the `GALAXY_URL`/`GALAXY_API_KEY`
environment variables, a stored login (`gxy auth login`), a `.env` file in the current
directory, or a planemo profile (`--profile <name>`); see "Which key and which Galaxy" below. Output is a table by
default; `--format json` prints the full result envelope for scripting. Exit
codes follow `sysexits.h` conventions (e.g. `77` for auth failures).

Run `galaxy-cli --help`, or `galaxy-cli <command> --help`, for the full list of
commands and their arguments.

## Logging in

`gxy auth` stores a login so you don't have to put an API key in a shell variable or a
command line. `gxy` and `galaxy-cli` are the same program.

No released Galaxy offers device login yet; it is being added in
[galaxyproject/galaxy#23645](https://github.com/galaxyproject/galaxy/issues/23645). Until a Galaxy
has it, paste an API key with `--with-token`, which works on every Galaxy today.

```bash
printf %s "$KEY" | gxy auth login --host https://usegalaxy.org --with-token   # paste an API key (works on every Galaxy today)
gxy auth login --host https://usegalaxy.org   # device flow, once your Galaxy offers it: approve a one-time code in your browser
gxy auth status                               # stored logins, checked against Galaxy
gxy get_user                                  # operations use the stored login, no flags
gxy auth token                                # print the stored token
gxy auth logout                               # revoke the token and delete it
```

| Command | Does |
| --- | --- |
| `auth login` | device flow, or `--with-token` to read a key from stdin; `--scopes`, `--no-browser`, `--insecure-storage` |
| `auth status` | show stored logins and check each one (`--json`, `--show-token`) |
| `auth token` | print the token on stdout (`--json` for an object with its expiry) |
| `auth env` | print `GALAXY_URL` and `GALAXY_API_KEY` assignments, for `eval` |
| `auth headers` | print `{"x-api-key": ...}` as JSON, for an MCP `headersHelper` |
| `auth logout` | revoke the token where the server allows it (waiting at most 5 seconds), and delete the stored login |

On a Galaxy that doesn't offer device login, `gxy auth login --host <url>` says it "does not offer
device login yet" (exit 76) and prints the `--with-token` command to use instead. A Galaxy whose
proxy answers 5xx for the metadata path only (usegalaxy.eu today) exits 69, with the same
`--with-token` line; one that is down altogether exits 69 too, and says so instead. So does a 403 that
Galaxy itself did not send, which usually means that a firewall or proxy in front of it blocked the
request (it may limit how many you can send): `auth login` keeps nothing and exits 69, and `auth status`
says `error`, not `invalid`. The stored token may be fine, so wait and try again before you replace it. If
it goes on, ask the people who run that Galaxy, since a proxy can also hide Galaxy's own refusal of a
token. A 403 for the metadata path only exits 76, with the `--with-token` line. If you already
have a key, pipe it in the same way:
`printf %s "$KEY" | gxy auth login --host <url> --with-token`.
At a terminal, `--with-token` asks for the key without echoing it. If stdin is a terminal but stderr
is redirected, where the prompt would go unseen, it refuses (exit 64) and asks you to pipe the key
in. `--scopes` and `--no-browser` belong to the device flow, so with `--with-token` they are a usage
error (exit 64), as is an empty `--scopes`. `auth logout` does not revoke a pasted API key, because
it may be in use elsewhere: it keeps working until you revoke it in Galaxy's user preferences, and
`auth logout` says so.

Ctrl-C while `gxy auth login` waits for approval cancels it (exit 130); SIGTERM and SIGHUP do the
same, ending with 143 and 129. `gxy auth logout` stops waiting for the revocation on any of them,
still deletes the stored login and says the token was not revoked. If you cancel after Galaxy
has already issued the token, `gxy` revokes it and says so. One gap can't be closed from this side:
a code or token that Galaxy issues at the very moment you cancel never reaches `gxy`, so it can't be
revoked, and it expires on its own.

On a terminal, `gxy auth login` offers to open the approval page when you press Enter. It tries
`$BROWSER` first (a colon-separated list of commands, with `%s` standing for the URL; quotes group a
command or argument that has spaces, but no shell is involved, so use a wrapper script for anything
more), then the system's opener. A launcher that exits with an error straight away counts as
failed, and a browser that needs a terminal (lynx, w3m) can't be used.

### Where logins are kept

Tokens live in the system keyring when there is one, otherwise in `hosts.yml` in the config
directory (`$GXY_CONFIG_DIR`, else `$XDG_CONFIG_HOME/gxy`, else `~/.config/gxy`; a relative path in
either variable is ignored), readable only by you. A token that carries admin rights is only ever
stored in the system keyring: with no keyring, `gxy auth login` refuses and stores nothing, unless
you add `--insecure-storage` to put it in `hosts.yml`.

`gxy` refuses a `hosts.yml` that other users can write to (it would not know what they put in it),
that is a symlink or belongs to someone else, and one it cannot make sense of rather than overwrite
it. A file or config directory that others can read or enter is narrowed to 600 or 700 with a
warning. An entry written by a different version of `gxy` (a storage or method this one does not
know) is skipped with a warning and kept in the file as it is, so it does not stop your other
logins from working; asking for that very Galaxy fails and says it was written by a newer version,
rather than that you are not logged in. Each refusal exits 65 (not 77, which would suggest logging in
again, and that meets the same refusal), names the file and what to do, and changes nothing.

If the credential store cannot be read (a corrupt `hosts.yml`, a config directory that is a
symlink), an operation with `--api-key`, a profile key or `GALAXY_API_KEY` does not read it at all.
One that has only a `.env` key still runs, with a warning on each run; any other fails, and the error
names the problem. Fix or remove the store, or set `GXY_CONFIG_DIR` somewhere it can be read, to stop
it. A stored login for the Galaxy being used that cannot be used (it has expired, a newer `gxy` wrote
it, or its token is in a system keyring that cannot be reached) is different: the `.env` key is never
used in its place, since that would run you as the `.env`'s account against the Galaxy you logged in
to. The run stops as it would with no `.env` key (77 for an expired login, 64 otherwise) and says the
key was passed over.

The system keyring is asked through a short-lived helper process that is killed if it does not
answer, so a dead D-Bus costs at most one wait per command before the keyring is reported as
unavailable: 5 seconds, or 60 when `gxy` is writing to a terminal, so that you have time to type a
password into a keyring unlock prompt (it says "Waiting for the system keyring" when that is what
it is doing). The warning when a token goes to `hosts.yml` instead says why. `GXY_NO_KEYRING=1`
skips the keyring entirely. If the keyring cannot be read, `auth logout` still removes the stored
record (it says the secret may remain in the keyring, and exits 1) and `auth status`
reports that host as "token unavailable" and exits 1. Logging in again over a login that is in the
keyring, when the keyring does not answer to remove the old secret, stores the new login and warns
that the old secret may remain, naming the entry (`gxy:<url>`) to remove with your keyring's own
tool. `auth logout` names the entry the same way when the keyring could not confirm the removal.
When the keyring is only switched off by `GXY_NO_KEYRING`, though, `auth login` and `auth logout`
for a login kept there change nothing and exit 64, asking you to rerun without `GXY_NO_KEYRING`,
rather than leave a secret that nothing points at. The device flow finds that out, and a login that a
newer `gxy` wrote or a `hosts.yml` that cannot be read (exit 65), before it asks Galaxy for a code, so
no token is issued that could not be kept. If one cannot be kept after all (the write fails, or an
admin's token has no keyring and no `--insecure-storage`), `gxy` revokes it and says so; if that
fails too, it says to revoke it in Galaxy's user preferences. A login over one that is in the keyring puts the
old secret back if it fails or is cancelled; if it cannot, it says the earlier login may no longer
work and that logging in again will fix it.

On a Mac, a login in the Keychain belongs to the `node` that stored it, so after you upgrade node macOS
may ask whether the new one can use each login. Type your Mac login password and choose Always Allow. If
you choose Deny, `gxy` can't use that login, and logging in again puts the new token in `hosts.yml` and
leaves the old one in the Keychain. You can delete it in Keychain Access: it's named `gxy:<url>`.

### Which key and which Galaxy an operation uses

The key, first match wins: `--api-key`, then the key of the `--profile` you name, then
`GALAXY_API_KEY` in the environment, then the stored login for the Galaxy being used, then
`GALAXY_API_KEY` in `.env`. The command line beats the environment, which beats files, as in the
aws CLI. Two things differ from before stored logins existed: a `--profile` with a key now beats
`GALAXY_API_KEY` and a `.env` key (it used to rank below both), and a stored login ranks above a
`.env` key. `--api-key` is deprecated (it shows in shell history).

The Galaxy: `--url`, then the `--profile` URL (when the profile has a `galaxy_url`: a profile is a
pair, so its key goes to its own Galaxy), then `GALAXY_URL` in the environment, then `GALAXY_URL` in
`.env`, then the only stored login. Before stored logins existed, `GALAXY_URL` and the `.env` URL
beat the profile's.

A `--profile` name that is not in `~/.planemo.yml` (a typo, or a file that cannot be read) is an
error (exit 64), not a profile with nothing in it: it never falls back to a stored login, which
could be for a different Galaxy than the one you named. The `gxy auth` commands other than `login`
(`status` included, with or without `--host`) refuse it too. `login` refuses `--profile` altogether, for any name, whether or not the profile
exists.

A key that is not the stored login's is only ever sent to a Galaxy that something named, never to
the only stored login by default: with a key and no Galaxy named, `gxy` stops with "No Galaxy
credentials" and asks for the Galaxy. A profile's key goes to its own URL, or to the Galaxy you
named with `--url` or `GALAXY_URL` when it has none. A stored token is only sent to the host it was
issued for: name another Galaxy with no key for it, and the error says which Galaxies you are
logged in to and how to log in to that one.

A `GALAXY_URL` from `.env` is only used with the `GALAXY_API_KEY` from that same `.env`, so a `.env`
in a cloned repository can't choose where your key goes. If the Galaxy came from `.env` and the key
from anywhere else (`--api-key`, `GALAXY_API_KEY` in the environment, or a `--profile` key with no
`galaxy_url`), the run stops with exit code `77` and says so. Set `GALAXY_URL` in the environment or
pass `--url` to send that key to this Galaxy. A stored login is not "another key" in this sense: if
the `.env` URL is the Galaxy you logged in to, its stored token is sent (and outranks the `.env`
key, as above), because that token only ever goes to the host it was issued for.

A `.env` comes with the directory you are in, often a clone of someone else's repository, so an
operation that uses its `GALAXY_API_KEY` or its `GALAXY_URL` says so on stderr, naming the file, and
says when a stored login outranked its key. `--quiet` silences both.

`gxy auth status` shows, for each login, which of these an operation run with the same flags and
environment would use for that Galaxy (`--api-key`, `--profile <name>`, `GALAXY_API_KEY`,
`stored login` or `.env`), says at the top when something outranks the stored logins, and reports the
same as `key_source` in `--json` (`flag`, `profile`, `env`, `stored`, `dotenv`). When an operation
with those flags would go to another Galaxy (a `--profile` or `GALAXY_URL` that names one), or would
stop with an error (a key and no Galaxy named, or several logins and none named), it names no
source: the line says `none` and why, and `key_source` is `null`. That includes an operation that
would be refused because a `.env` chose the Galaxy and the key is `--api-key`, `GALAXY_API_KEY` or a
profile's: the line gives the same reason the operation would (exit 77), and `status` itself still
exits as above.

The `auth` commands (except `login`) pick their Galaxy by this same order, so `gxy auth status` and
`gxy get_user` cannot disagree about which Galaxy a set of flags and variables means; `--host` is
the same as `--url`. They never use a key from `--api-key`, `GALAXY_API_KEY`, `.env` or a profile,
so they refuse `--api-key` with a usage error (exit 64, even with `--quiet`) before they do
anything, except `auth status`, which reports on the key an operation would use, `--api-key`
included. `auth login` picks its Galaxy by `--host`, then `GALAXY_URL` in the environment, and
refuses (exit 64) when neither names one. It never takes its host from `.env` or a profile (a
repository must not choose where your key goes), and never falls back to a stored login: the token
it stores is a new one, so it goes only where you named. With a login for A stored, a key for B
piped into a bare `auth login --with-token` would otherwise go to A, and a bare device login would
ask A for a token you never asked A for. The one exception is a question, not a fallback: when
nothing names a Galaxy and you are at a terminal (stdin and stderr both), the device flow asks
"Galaxy URL (for example https://usegalaxy.org):" and uses what you type. Nothing is filled in or
listed from a stored login, `.env` or a profile. Without a terminal, or with `--with-token`, where
stdin is for the key, it stops with a usage error (exit 64) that names `--host`.
`--profile` and `--api-key` do not apply to it, so it refuses either one with the same usage error
before it reads stdin, asks or sends anything: pipe the key in with `--with-token`.

### What is checked before a key is sent

Before a key goes anywhere, `gxy` checks that the address answers as a Galaxy (`/api/version`),
and it never follows a redirect with a key attached: a redirect is reported as a wrong address,
with the place it points to. A 5xx means the Galaxy may be down, not that the address is wrong:
`gxy` says so, with the server's own message if it sent one, and sends no key
(`auth login` exits 69). Plain `http://` is refused (exit 76) for any host but this machine
(`localhost`, `127.0.0.0/8`, `::1`), because a token would cross the network in the clear.

`auth login` and `auth status` check a Galaxy with two requests (a version probe, then the user
lookup). In `auth login` each gives up after 15 seconds; `auth status` allows each Galaxy 10 seconds
in all, and checks every stored login at once, printing them in stored order. Ctrl-C stops a check
at once.

A login counts as expired a minute before its expiry time, so a token that passes `auth token`
has time to do its job. `auth status` exits 1 when any login is not usable right now (expired, its
token unreadable, refused by Galaxy, or Galaxy did not answer), 0 when all are fine, and 77 when
nothing is stored. With `--json` it exits 0 whenever it prints the list (each entry's `status` says
how its check went); a failure before there is a list, such as an unreadable `hosts.yml`, still
exits non-zero.

| Variable | Does |
| --- | --- |
| `GXY_CONFIG_DIR` | Where `hosts.yml` lives (see above). A relative path is ignored, so the file does not follow the working directory |
| `GXY_OAUTH_CLIENT_ID` | The OAuth client id presented to the Galaxy during login (default `galaxy-cli`), for a Galaxy that registers clients by name |
| `GXY_NO_KEYRING` | `1` never touches the system keyring: tokens go to `hosts.yml`, with a warning. Use it on a box whose keyring is broken or locked, to skip the wait. A login already stored in the keyring then cannot be read (`auth token` exits 77, `auth status` shows "token unavailable"), and `auth login` and `auth logout` for it refuse (exit 64) until you rerun them without `GXY_NO_KEYRING` |
| `GXY_DEBUG` | Any value but empty, `0` or `false` turns on a trace of `gxy auth` on stderr (see below). `GXY_DEBUG=api` also names each response's headers |
| `GXY_NO_PROGRESS` | Set to anything but empty or `0`, `auth login` does not redraw the approval countdown in place, even on a terminal, and prints the `Still waiting for approval` reminders instead (for a screen reader, or a terminal that keeps every redraw). `CI` set to anything but empty, `0` or `false` does the same |
| `NO_COLOR` | Set to anything but empty, the `✓`, `!` and `✗` marks are not coloured ([no-color.org](https://no-color.org)). It beats `CLICOLOR_FORCE` |
| `CLICOLOR`, `CLICOLOR_FORCE` | `CLICOLOR=0` turns the colour off. `CLICOLOR_FORCE` set to anything but empty or `0` turns it on even when stderr is not a terminal. Without either, the marks are coloured only on a terminal whose `TERM` is not `dumb` |

#### Debugging with `GXY_DEBUG`

`GXY_DEBUG=1 gxy auth login --host https://galaxy.example.org` prints, on stderr, one line for each
thing `auth` does, each starting `[debug +123ms]` (the milliseconds since the command began), so
`2>debug.log` collects them and stdout stays what a script expects (`gxy auth token` still prints
only the token). It shows:

- each HTTP request: the method, the URL without its query, the status, the time taken, and the
  `content-type` and `content-length` the response gave (with `GXY_DEBUG=api`, also the names of its
  headers); for a form, the names of its fields. Where a redirect points, and `Retry-After`, are shown;
- the OAuth flow: what discovery found, the poll interval, the outcome of each poll (`authorization_pending`,
  `slow_down`, `HTTP 503`), how long it will back off, and why a token was refused;
- storage: where the config directory is, which backend a login went to and why, the name and time
  of each keyring call and when one timed out, and the path of each file read or written;
- an error's kind (`AuthError kind=network`) and the class names and codes down its causes.

It never shows a secret. No request or response body is read or printed, no header's value, and no
form field's value; only their names. As well, each line is scrubbed before it is written: the
device code, every token the server issues, the key you paste and anything the keyring returns are
masked (also URL-encoded, JSON-escaped or base64-encoded), and so is anything shaped like a Galaxy
API key (32 or more hex digits), a JWT or a `Bearer` credential. The output is therefore safe to
paste into an issue, but read the URLs first: they name your Galaxy server, and the file paths name
your home directory (shown as `~`). With it on, the approval countdown is printed as lines, as with `GXY_NO_PROGRESS`, so that the trace is not drawn over.

Behind a proxy, set `NODE_USE_ENV_PROXY=1` along with `HTTPS_PROXY` (and `NO_PROXY` for a Galaxy on
your own network). Node's `fetch` ignores the proxy variables without it, and reads it only at
startup, so it has to be in the environment before `gxy` runs. It needs Node 22.21+ or 24+. If
`gxy` cannot reach the Galaxy while a proxy variable is set and the flag is not, it says so (not when
the Galaxy answered with an error, which a proxy being ignored would not cause). For a Galaxy with a
certificate from a private CA, set `NODE_EXTRA_CA_CERTS=/path/to/ca.pem`. Login never offers to
switch off certificate checks.

```bash
printf %s "$KEY" | NODE_USE_ENV_PROXY=1 HTTPS_PROXY=http://proxy.example.org:3128 NO_PROXY=localhost gxy auth login --host https://galaxy.example.org --with-token
```

### What you see while it works

Every line `gxy auth` prints for a person goes to stderr, and starts with a mark you can scan for:
`✓` for something finished (`✓ Logged in to https://galaxy.example.org as ada`, `✓ Approved.`),
`!` for something to notice (a retry, a warning, a token kept in plain text) and `✗` for the failure
that ends a command, whose follow-on lines are indented under it. A wait has no mark and ends with
`…`. Only the mark is coloured (green, yellow, red), and only on a terminal; see the variables below. A line too long for the terminal is wrapped between
words and the rest of it indented, but a command in it is never broken, so it can be copied whole. In a
pipe or a file nothing is wrapped.

Whenever `gxy` is waiting, it says what for, how long it will wait at most, and what happens next,
and it does not go quiet for more than about five seconds:

- **Approval.** `Waiting for approval (code expires in 9:59)…` counts down in place on a terminal.
  In a log, a pipe or with `GXY_NO_PROGRESS` it is printed once, with
  `Still waiting for approval (code expires in 5:00)…` at 5:00 and 1:00 left. Approval ends it with
  `✓ Approved.`, before the check of the token and the keyring that follow.
- **A poll that fails** (a 5xx or 429, a timeout, no connection) gets one line before the wait for
  the next try: `! http://127.0.0.1:41303 answered 503; trying again in 8 s (3 of 10).` After ten in a
  row `login` gives up with the same message and exit code as before. The first answer afterwards is
  `✓ http://127.0.0.1:41303 is answering again.`
- **`slow_down`.** `Galaxy asked gxy to poll less often; now checking every 10 s.`
- **A slow request.** One that has not answered after 5 seconds gets
  `Still waiting for http://127.0.0.1:44725 to answer (gives up after 30 s)…`, with the limit that
  request really has (30 s for the OAuth requests, 15 s for the check of a key).
- **The keyring.** `Waiting for the system keyring; unlock it if asked (gives up after 60 s)…`

A path under your home directory is shown as `~/…`. `gxy auth status` says where each login is kept
(`Storage  plaintext file ~/.config/gxy/hosts.yml (readable only by you)`, or
`Storage  system keyring (gxy:https://galaxy.example.org)`), and `logout` says what it removed it from.

### `--format json` for `gxy auth`

The global `--format` (`table`, `json` or `text`) applies to `gxy auth` where a command has a result.
Anything else is refused with exit 64 before the command runs. With `--format json`, stdout carries
one JSON object (or list) and stderr is unchanged: a login still shows its code and its waits, and
a failure is still the `✗` line on stderr with the same exit code, with nothing on stdout.

| Command | `--format json` |
| --- | --- |
| `status` | the same as `--json` (a list; exits 0 once it is printed) |
| `token` | the same as `--json`: `{"version":1,"base_url":…,"token":…,"token_type":"x-api-key","expires_at":…}` |
| `env` | `{"GALAXY_URL":…,"GALAXY_API_KEY":…}` instead of shell syntax (`--shell` is then unused) |
| `headers` | no change: it is always JSON |
| `login` | on success, `{"base_url":…,"username":…,"is_admin":…,"storage":"keyring"\|"file","method":"device"\|"pasted","scopes":[…],"expires_at":…}`. Never the token |
| `logout` | `{"base_url":…,"revoked":true\|false\|null,"removed":["keyring","file"],"warnings":[…]}`; `revoked` is true when the server revoked the token, false when it should have been and was not (the server was unreachable, offers no revocation, or the stored token could not be read), and null when there was nothing to revoke (a pasted key, which is never revoked, or a device token that had already expired); `base_url` is null when nothing was stored and no `--host` given; `removed` lists what was actually removed, which on a failed delete (exit 1) can be only `["file"]` (the keyring would not confirm the secret is gone), only `["keyring"]`, or `[]` |

`table` and `text` are today's human output.

### Keeping tokens away from agents

`gxy auth env` puts the token in the environment of every process started from that shell,
and `gxy auth token`, `gxy auth headers` and `gxy auth status --show-token` print it where a
transcript can keep it. Agents should run
`gxy <operation>` and let it read the stored login, rather than handling tokens themselves.
In Claude Code you can say so in `.claude/settings.json`:

```json
{
  "permissions": {
    "deny": [
      "Bash(gxy auth token*)",
      "Bash(gxy auth env*)",
      "Bash(gxy auth headers*)",
      "Bash(gxy auth status*--show-token*)",
      "Read(~/.config/gxy/**)"
    ]
  }
}
```

These rules match the command text; they are not a sandbox. A different spelling of the
same command, or a script that runs it, is not caught.

### Galaxy's MCP endpoint

To give Claude Code the stored login for a Galaxy's `/api/mcp` endpoint without putting a key
in the config file:

```json
{
  "mcpServers": {
    "galaxy": {
      "type": "http",
      "url": "https://usegalaxy.org/api/mcp",
      "headersHelper": "gxy auth headers"
    }
  }
}
```

Claude Code runs the helper with `CLAUDE_CODE_MCP_SERVER_URL` set to the server's URL, and `gxy auth
headers` prints the token only for the stored login of that very Galaxy. Without that variable it
refuses (exit 77) rather than fall back to the only stored login, which would hand that token to
whichever server asked. `--host` may agree with the server but never stands in for it, and
`--profile` does not apply. Use `gxy auth token` to print a token yourself.

## Calling the API directly: gxy api

`gxy api <path>` reads from Galaxy's API, for an endpoint that no operation covers, in the spirit
of `gh api`. It uses the Galaxy and key an operation would (see [Which key and which Galaxy an
operation uses](#which-key-and-which-galaxy-an-operation-uses)), so with a stored login there is
nothing to pass and the key never has to leave `gxy`.

```bash
gxy api /api/histories -f limit=5 -f keys=id,name
gxy api /api/histories -f q=deleted -f qv=false    # repeated fields are kept, in order
gxy api /api/datasets/<id>/display > dataset.tsv   # the bytes as Galaxy sent them
```

- **It only reads.** Every request is a GET, and `-X` with anything else is refused (exit 64), so
  a change to Galaxy goes through an operation, which says what it changes. Writes may come later,
  once there's a way to keep them off an agent's easy path.
- **The path** is under the Galaxy's `/api/`. `histories`, `/api/histories` and a URL copied from a
  browser (`https://usegalaxy.org/api/histories`) all name the same route. A path that climbs out of
  `/api/` (with `..`, `%2e%2e` or a backslash), or a URL for anything else, is refused with exit 64
  before anything is sent. So is a `..` beside an encoded slash, such as `..%2F` or `..%252F`,
  because a proxy might decode it. To call another Galaxy, choose it with `--url`.
- **Galaxy's `api_key` routes are refused** (`/api/users/<id>/api_key` and below), however the path
  is spelled, because they print your key. Manage keys in Galaxy's user preferences.
- **Fields** go in the query string, in the order given and with repeats kept (Galaxy's `q` and `qv`
  filters pair up by position). `-f key=value` sends the value as text. `-F key=value` reads it as
  JSON and sends it compact, and anything that is not JSON as text. `-F key=@file` reads the value
  from a file (`@-` from stdin). Use `-f` for ids, because `-F` would read an id such as `1e5` as a
  number.
- **stdout** is the body exactly as Galaxy sent it, streamed, so `> file` and `| jq` get the real
  bytes. On a terminal, JSON is indented, and control characters are removed from whatever is shown
  (newlines and tabs stay), because an escape sequence in a dataset could otherwise rewrite your
  terminal. `--format json` is accepted and changes nothing; `--format table` and `text` are refused.
- **Errors.** Galaxy's error body goes to stdout as well, so a script can read its `err_code`, and
  one line goes to stderr, quoting Galaxy's `err_msg` when it sent one:

  ```text
  $ gxy api /api/histories -f limit=abc
  {"err_msg":"Input should be a valid integer, ...","err_code":400008,"validation_errors":[...]}
  ✗ Galaxy answered HTTP 400 to GET /api/histories: Input should be a valid integer, unable to parse string as an integer in ('query', 'limit')
  ```

- **Redirects** are not followed, as for every operation: a hop would carry the key to wherever it
  points. `gxy api` says where the redirect went and exits 64.
- **`GXY_DEBUG=1`** traces the request as it does for `auth`: the method, the URL without its query,
  the status and the time, and never the key.

The exit codes are the ones an operation has for the same answer, so a script can treat the two
alike:

| Exit | When |
| --- | --- |
| 0 | A 2xx answer. |
| 64 | Any other 4xx (400, 409, 422), a bad argument (`-X` with anything but GET included), a path outside `/api/` or to `api_key`, a redirect, or no credentials at all. |
| 66 | A 404, or a file named by `-F key=@file` that cannot be read. |
| 69 | No answer, an answer that stopped part way, a 5xx, a 408 or a 429. |
| 77 | A 401 or 403, or an expired login. |
| 130 | Ctrl-C. |

## Using gxy from coding agents

`gxy skill` prints a skill file (a `SKILL.md`, the open [Agent Skills](https://agentskills.io/specification)
format) that teaches a coding agent how to use `gxy` well: logging in without handling keys, `--format json`,
what each exit code means, how to wait for jobs, which operations change things, and treating Galaxy's
content as data rather than instructions. It ends with every command, built from the installed
program, so it cannot list one that does not exist.

```bash
gxy skill --out .claude/skills     # project: .claude/skills/gxy/SKILL.md, for Claude Code
gxy skill --out ~/.claude/skills   # you, in every project
gxy skill --out .agents/skills     # Codex and Cursor read this one (Cursor reads .claude/skills too)
gxy skill > SKILL.md               # or print it and put it wherever your agent looks
```

`--out <dir>` writes `<dir>/gxy/SKILL.md` (`<dir>/galaxy-cli/SKILL.md` if you ran `galaxy-cli`),
creating the directories, and refuses to overwrite a file unless you add `--force` (which writes a temporary file
and renames it over the old one, and still refuses a symbolic link at that path). For an agent
without skills support, add a line to its `AGENTS.md` (or `CLAUDE.md`) telling it to read that file
before working with Galaxy.

The file records the `gxy` version it came from. After upgrading `gxy`, run the command again. It
makes no network request and reads no credentials, so it is safe to run anywhere.

## Shell completion

`gxy completion <shell>` prints a script that adds TAB completion of `gxy` to bash, zsh, fish or
PowerShell. It completes commands (including `auth`'s), long flags, and the values of flags that take
a fixed set (`--format table|json|text`, `get_history_contents --order`), and then file names for the
flags that take a path and for `--inputs @file.json`. It offers nothing for free text such as ids and names.

Install it once. For `galaxy-cli`, put that name where `gxy` is: each script completes the program
that printed it.

| Shell | Install |
| --- | --- |
| bash (4 or later) | `source <(gxy completion bash)` in `~/.bashrc`, or `gxy completion bash > ~/.local/share/bash-completion/completions/gxy` with the bash-completion package |
| zsh | `gxy completion zsh > "${fpath[1]}/_gxy"` and start a new shell (completion must be on: `autoload -U compinit; compinit` in `~/.zshrc`), or `source <(gxy completion zsh)` in `~/.zshrc` after `compinit` |
| fish | `gxy completion fish > ~/.config/fish/completions/gxy.fish` |
| PowerShell | `gxy completion powershell \| Out-String \| Invoke-Expression` in your profile (`$PROFILE`) |

The script doesn't list the commands. Each TAB runs `gxy __complete`, a hidden command that reads
the command tree and prints the matches, so a new operation or flag completes after an upgrade with
nothing to regenerate. It starts Node, so a TAB takes about 70 to 90 ms; it never reads your
logins or calls Galaxy. An unknown shell is a usage error (exit 64).

`--inputs @file.json` completes the file name in every shell, with one catch in PowerShell, which
reads a bare `@name` as a splat and offers variable names instead. There, type the value in quotes
(`--inputs '@in` then TAB), or with an equals sign (`--inputs=@in`); both work for any path. An
unquoted `@data/in` works too, but not `@./x`, `@../x`, `@~/x` or `@/x`, because PowerShell drops the
`@` before the script sees the word. A name with a space in it, or one that is a bare `@name`, is
offered in quotes.

## Troubleshooting: gxy doctor

`gxy doctor` checks your setup and says how to fix each problem, like `brew doctor` or `flutter
doctor`. It makes one line per check on stderr, a `Fix:` under each warning or failure, and a
summary (abridged here):

```text
✓ Node.js: v22.20.0 on linux x64 (needs >=22.19)
✓ Configuration: https://usegalaxy.example.org (from the only stored login); key from stored login
! Key precedence: GALAXY_API_KEY (exported in your environment) is used instead of your stored login for usegalaxy.example.org
  Fix: Unset GALAXY_API_KEY to use the stored login, or leave it set if you meant to use that key instead.
✓ Galaxy: Galaxy 26.1.0 at https://usegalaxy.example.org, answered in 143 ms
✗ Login: Galaxy did not accept the GALAXY_API_KEY
  Fix: Check GALAXY_API_KEY, or unset it to use a stored login. Make a new key in Galaxy: ...

7 checks, 1 warning, 1 problem
```

On a terminal the marks are green, yellow and red, as in `gxy auth`, and `NO_COLOR`, `CLICOLOR` and
`CLICOLOR_FORCE` work the same. Long lines are wrapped there as `gxy auth`'s are.

What it checks, each on its own and with a time limit, so one that fails or hangs does not stop the
rest:

| Check (`--json` id)                | What it looks at                                                                                          |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Node.js (`node`)                   | The running Node against `engines` (>=22.19), and the platform.                                           |
| Configuration (`config`)           | Which Galaxy and which key an operation would use, and where each came from, by the order under [Which key and which Galaxy an operation uses](#which-key-and-which-galaxy-an-operation-uses). Extra lines when an exported `GALAXY_API_KEY` or `--api-key` or `--profile` key shadows a stored login (`config.shadowed-login`), when a `.env` is used (`config.dotenv`), and for the deprecated `--api-key` (`config.api-key-flag`). |
| Stored logins (`logins`)           | Each login's Galaxy, storage, method and expiry; a warning for one that has expired or expires within 24 hours, or whose token cannot be read from the keyring (on Linux it first checks whether the keyring is locked and does not read a locked one; if it cannot tell, it waits at most 5 s for the keyring, which may show its own unlock prompt, and carries on without it). `GXY_NO_KEYRING` is respected. |
| Credential file (`credential-file`) | Whether `hosts.yml` and its directory are private to you. Unlike other commands, `doctor` does not tighten a loose mode: it tells you the `chmod`. |
| Galaxy (`reach`)                   | `GET /api/version` with no key: the version, the round trip, and TLS, proxy and redirect problems, using the same wording as `auth login`. Plain `http://` to another machine is a warning (it is fine for one on this machine). |
| Clock (`clock`)                    | The Galaxy's `Date` header against your clock; more than 60 s apart is a warning, since token expiry and TLS depend on it. |
| Login (`login`)                    | `GET /api/users/current` with the key the configuration chose, reporting the username and never the key. For plain `http://` to another machine it sends nothing, and warns that your `gxy` commands would send the key unencrypted. |

`gxy doctor` checks the Galaxy that operations would use. With none chosen (several logins stored and
no `--url` or `GALAXY_URL`), it checks each stored login. `--host <url>` checks that one instead; with
several to check, the ids are suffixed with the host (`reach:usegalaxy.example.org`).

- **Exit code.** 0 when no check fails (warnings are allowed), 1 when any does, 64 for a `--host` that
  is not an address, 130 for Ctrl-C.
- **`--json`.** Prints an array of `{id, status, summary, detail?, fix?}` to stdout, where `status` is
  `ok`, `warn`, `fail` or `skip`. The exit code is the same.
- **Read only.** It writes nothing, repairs nothing, logs in to nothing and asks you nothing. On Linux
  a locked system keyring is not read, so no unlock prompt appears: `doctor` says it is locked. Where it
  cannot tell (no `busctl`, say), the keyring may show its own unlock prompt while `doctor` reads a
  token, but `doctor` does not wait for an answer past 5 s: it says the keyring did not answer, and goes on. Each
  token is read once per run.
- **Safe to paste.** The output is fit for a public issue apart from the Galaxy URL: it never prints
  a key, token or `Authorization` header (every key it handled is also scrubbed from the text,
  including base64 forms), and paths under your home show as `~/…`. A Galaxy URL's credentials and
  query are left out too.

## Documentation

See the [TypeScript workspace README](https://github.com/galaxyproject/galaxy-mcp/tree/main/typescript#readme)
for the full operation list, output formats, and exit-code reference.

## License

[MIT](https://github.com/galaxyproject/galaxy-mcp/blob/main/LICENSE)
