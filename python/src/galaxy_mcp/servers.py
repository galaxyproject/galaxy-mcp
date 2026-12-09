"""Choosing a Galaxy for a call when a server holds several connections.

A server normally holds one Galaxy and nothing here is in play. Given several, each under a
name, every tool takes an optional ``server`` and a call goes to the Galaxy it names. The rule
for a call that names none is ``contract/server-selection.json``, whose cases the tests
replay: a read may fall back to a default, and anything that changes Galaxy never does,
because a history created on the wrong Galaxy is not undone by noticing.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from contextvars import ContextVar
from dataclasses import dataclass

SERVER_PARAMETER = "server"
# The connection made without a name: the configured Galaxy, an OAuth login, or a plain connect().
DEFAULT_SERVER = "default"
# A connection is named by its Galaxy's host or by a shorter alias, never by a URL.
_NAME = re.compile(r"[a-z0-9][a-z0-9._:-]{0,63}")


def is_usable_name(name: str) -> bool:
    return bool(_NAME.fullmatch(name)) and name != DEFAULT_SERVER


_DEFAULT_PORTS = {"http": 80, "https": 443}
# The only addresses shown: a plain http(s) URL in printable ASCII, whose host is an ASCII name,
# a dotted IPv4 address or a bracketed IPv6 one, and whose path has no percent-encoding, no ";"
# and no "@". Anything else is shown as null; an "@" or a "/" in a password could otherwise move
# part of it into the host or the path. The TypeScript server reads an address with the same
# pattern and the same steps, without a URL parser, so the two always agree.
_SHOWABLE = re.compile(
    r"([Hh][Tt][Tt][Pp][Ss]?)://(?:[^/?#\\\[\]]*@)?(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9._-]+)(?::([0-9]{0,5}))?"
    r"(/[A-Za-z0-9._~!$&'()*+,=:/-]*)?(?:[?#][^@\\]*)?"
)
_PRINTABLE = re.compile(r"[\x21-\x7e]*")
_HEX_GROUP = re.compile(r"[0-9a-f]{1,4}")
_NUMERIC_LABEL = re.compile(r"[0-9]+|0x[0-9a-f]*")
_DOTTED_QUAD = re.compile(r"(?:0|[1-9][0-9]{0,2})(?:\.(?:0|[1-9][0-9]{0,2})){3}")


def _is_ipv6(text: str) -> bool:
    halves = text.split("::")
    groups = [group for half in halves if half for group in half.split(":")]
    if len(halves) > 2 or not all(_HEX_GROUP.fullmatch(group) for group in groups):
        return False
    return len(groups) < 8 if len(halves) == 2 else len(groups) == 8


def _host(host: str) -> str | None:
    host = host.lower()
    if host.startswith("["):
        return host if _is_ipv6(host[1:-1]) else None
    # A host ending in a number is an IPv4 address, which has several spellings; only the usual
    # one is shown, so that what is shown is the address a client reaches.
    last = host.removesuffix(".").rsplit(".", 1)[-1]
    if _NUMERIC_LABEL.fullmatch(last) and not (
        _DOTTED_QUAD.fullmatch(host) and all(int(n) <= 255 for n in host.split("."))
    ):
        return None
    return host


def shown_url(url: str | None) -> str | None:
    """A Galaxy's address as get_galaxy_connections shows it, or None.

    Only a plain http or https address is shown, and without anything that could carry a secret:
    no user, password, query or fragment. The scheme and host are lowercased, the default port
    goes, dot segments are resolved and the path ends in a slash.
    contract/server-selection.json lists the cases.
    """
    match = _SHOWABLE.fullmatch(url) if url and _PRINTABLE.fullmatch(url) else None
    if not match:
        return None
    scheme, host, port, path = match.groups()
    scheme = scheme.lower()
    host = _host(host)
    if host is None or (port and int(port) > 65535):
        return None
    if port and int(port) != _DEFAULT_PORTS[scheme]:
        host = f"{host}:{int(port)}"
    # Dot segments resolve as RFC 3986 resolves them: one at the end leaves a slash behind.
    given = (path or "").split("/")[1:]
    segments: list[str] = []
    for index, segment in enumerate(given):
        if segment in (".", ".."):
            if segment == ".." and segments:
                segments.pop()
            if index == len(given) - 1:
                segments.append("")
        else:
            segments.append(segment)
    path = "/" + "/".join(segments)
    return f"{scheme}://{host}{path if path.endswith('/') else path + '/'}"


@dataclass
class Call:
    """The tool call being answered: what it is, the Galaxy it named, and the one it got."""

    tool: str
    read_only: bool
    server: str | None = None
    picked: str | None = None


current_call: ContextVar[Call | None] = ContextVar("galaxy_mcp_current_call", default=None)


# Tools that never reach Galaxy: they read the IWC manifest, look up biocontainers or list the
# connections this server holds.
OFF_GALAXY = frozenset(
    {
        "get_galaxy_connections",
        "get_iwc_workflows",
        "get_iwc_workflow_details",
        "search_iwc_workflows",
        "recommend_iwc_workflows",
        "recommend_biocontainer",
    }
)


def galaxy_use(tool: str, tags: Collection[str]) -> str:
    """What a tool does with Galaxy: ``read``, ``write`` (tagged so) or ``none``.

    That is what the selection rule asks, and ``contract/server-selection.json`` lists it for
    every tool; the tests hold this to it.
    """
    if tool in OFF_GALAXY:
        return "none"
    return "write" if "write" in tags else "read"


class ServerSelectionError(ValueError):
    """A call named a Galaxy that is not connected, or had to name one and did not."""


def pick_server(
    names: Sequence[str],
    *,
    tool: str,
    read_only: bool,
    server: str | None = None,
    default: str | None = None,
) -> str:
    """Return the connection one call uses, or raise with the sentence that refuses it."""
    listed = ", ".join(names)
    if server is not None:
        if server in names:
            return server
        raise ServerSelectionError(f'Unknown server "{server}". Connected: {listed}.')
    if len(names) == 1:
        return names[0]
    if read_only and default is not None:
        return default
    raise ServerSelectionError(
        f"Several Galaxies are connected ({listed}). Pass server to choose one for {tool}."
    )


def server_parameter_description(names: Sequence[str], default: str | None = None) -> str:
    """What the ``server`` parameter says to a model, in the contract's words."""
    listed = ", ".join(names)
    if default is None:
        return f"Which connected Galaxy to use: {listed}. With several connected, name one."
    return (
        f"Which connected Galaxy to use: {listed}. Reads use {default} when this is omitted; "
        "anything that changes Galaxy must name one."
    )
