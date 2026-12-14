# Galaxy MCP Server
import contextlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import stat
import tempfile
import threading
import time
import types
import typing
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import lru_cache, partial, wraps
from pathlib import Path
from typing import Any, Literal, TypeVar, cast
from urllib.parse import quote, urlsplit

# isort: split
# Before fastmcp, also when this file is run as a script. The fastmcp CLI imports fastmcp
# itself first, so `fastmcp run server.py` is not covered.
import galaxy_mcp._fastmcp_env  # noqa: F401

# isort: split
import anyio
import bioblend
import pydantic_core
import requests
from dotenv import dotenv_values, find_dotenv
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_context
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.types.version import HANDSHAKE_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field
from starlette.requests import Request

from galaxy_mcp.auth import (
    GalaxyOAuthProvider,
    SessionSecretRequiredError,
    configure_auth_provider,
    get_active_session,
)
from galaxy_mcp.client import GalaxyInstance, normalize_galaxy_url
from galaxy_mcp.http_security import (
    ALLOW_UNAUTHENTICATED_ENV,
    ALLOWED_HOSTS_ENV,
    ALLOWED_ORIGINS_ENV,
    DEFAULT_HTTP_HOST,
    HTTPSecurityMiddleware,
    check_http_startup,
    env_flag,
    env_list,
    is_loopback_host,
    mark_serving_http,
    remote_caller_possible,
    require_local_files,
)
from galaxy_mcp.middleware import ServerSelectionMiddleware, ToolVisibilityMiddleware
from galaxy_mcp.servers import (
    DEFAULT_SERVER,
    current_call,
    is_usable_name,
    pick_server,
    shown_url,
)
from galaxy_mcp.tool_inputs import (
    SHAPE_HINT,
    USER_TOOL_SHAPE_HINT,
    ToolInputsUncheckableError,
    build_input_template,
    check_tool_inputs,
    format_input_mismatch_error,
    format_input_rejects,
    is_input_related_error,
    is_reference,
    schema_describes_tool,
    schema_has_inputs,
    summarize_tool_inputs,
)
from galaxy_mcp.tus_upload import upload_via_tus
from galaxy_mcp.version import (
    GalaxyVersion,
    GalaxyVersionError,
    GalaxyVersionReport,
    lookup_version,
    parse_requirement,
    record_requirement,
    requirement_sentence,
    satisfies,
    unsupported_tools,
)
from galaxy_mcp.workflow_inputs import (
    _clean_readme_summary,
    build_guide,
    build_workflow_input_template,
    find_legacy_warnings,
    normalize_ga_steps,
    normalize_run_model,
    steps_in_order,
    validate_inputs,
)

_galaxy_mcp_version = importlib.metadata.version("galaxy-mcp")
USER_AGENT = f"galaxy-mcp/{_galaxy_mcp_version} bioblend/{bioblend.__version__}"

T = TypeVar("T")

_gi_lock = threading.Lock()
_session_state_lock = threading.Lock()
_MAX_SESSION_CONNECTIONS = int(os.environ.get("GALAXY_MCP_MAX_SESSION_CONNECTIONS", 128))


@dataclass
class SessionGalaxyConnection:
    url: str
    api_key: str
    gi: GalaxyInstance
    last_accessed_at: float
    connected: bool = True


class _ProcessConnectionKey:
    """Names the one connection a sessionless stdio or in-memory caller shares.

    Deliberately not a string: a client can pick any string as its session id through the
    mcp-session-id header, and none of them may ever name the operator's connection.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<process connection>"


_PROCESS_CONNECTION_KEY = _ProcessConnectionKey()
ConnectionKey = str | _ProcessConnectionKey

_session_connections: dict[ConnectionKey, SessionGalaxyConnection] = {}


def _prune_session_connections() -> None:
    while len(_session_connections) > _MAX_SESSION_CONNECTIONS:
        least_recently_used_session_id = min(
            _session_connections,
            key=lambda session_id: _session_connections[session_id].last_accessed_at,
        )
        _session_connections.pop(least_recently_used_session_id, None)


def _make_thread_safe(gi: GalaxyInstance) -> GalaxyInstance:
    """Wrap a GalaxyInstance's HTTP methods with a lock for thread safety.

    bioblend's GalaxyClient uses shared mutable state (json_headers dict)
    and bare requests.get/post calls that aren't safe under concurrent access.
    """
    for method_name in (
        "make_get_request",
        "make_post_request",
        "make_put_request",
        "make_delete_request",
        "make_patch_request",
    ):
        original = getattr(gi, method_name)

        def locked_method(*args, _orig=original, **kwargs):
            with _gi_lock:
                return _orig(*args, **kwargs)

        setattr(gi, method_name, locked_method)
    return gi


def _is_sessionless(ctx: Any) -> bool:
    """True when the request came over a protocol era with no session to key on.

    The 2026-07-28 era mints a fresh session id for every request, so a connection stored
    under it is gone by the next call. Anything outside the handshake eras counts as
    sessionless, which keeps an unknown future revision from silently dropping state.
    """
    try:
        request_context = ctx.request_context
    except Exception:
        return False
    version = getattr(request_context, "protocol_version", None) if request_context else None
    return version is not None and version not in HANDSHAKE_PROTOCOL_VERSIONS


def _lacks_negotiated_http_session(ctx: Any) -> bool:
    """True for a streamable-HTTP request with no session the server issued.

    A stateless HTTP server issues none, and fastmcp then takes the session id from the
    client's own mcp-session-id header or makes up a new one per request: either the caller
    picks the key or it is gone by the next call. The SDK keeps the negotiated id on the
    session's connection; if that ever moves, this fails closed.
    """
    if getattr(ctx, "transport", None) != "streamable-http":
        return False
    try:
        session = ctx.request_context.session
    except Exception:
        return True
    connection = getattr(session, "_connection", None)
    return getattr(connection, "session_id", None) is None


def _untracked_remote_request() -> bool:
    """True when a remote caller's request carries nothing that ties it to its next call.

    That is any sessionless (2026-07-28) request that may be remote, and a handshake-era
    request to a stateless HTTP server. There is no safe place to keep a connection made
    with connect() for either.
    """
    try:
        ctx = get_context()
    except Exception:
        return False
    if _is_sessionless(ctx):
        transport = getattr(ctx, "transport", None)
        return transport in ("sse", "streamable-http") or remote_caller_possible()
    return _lacks_negotiated_http_session(ctx)


def _get_current_session_id() -> ConnectionKey | None:
    """The key the current caller's connect() connection is stored under.

    Handshake-era connections key on the MCP session. A sessionless (2026-07-28) request
    over stdio or in-memory has exactly one client, the operator, so it shares one
    process-wide key. A request that may be remote and carries no session the server
    issued gets no key at all.
    """
    try:
        ctx = get_context()
    except Exception:
        return None
    if _untracked_remote_request():
        return None
    if not _is_sessionless(ctx):
        try:
            return ctx.session_id
        except Exception:
            return None
    return _PROCESS_CONNECTION_KEY


def _get_session_connection(session_id: ConnectionKey) -> SessionGalaxyConnection | None:
    with _session_state_lock:
        session_connection = _session_connections.get(session_id)
        if not session_connection:
            return None
        session_connection.last_accessed_at = time.monotonic()
        return session_connection


def _set_session_connection(
    session_id: ConnectionKey,
    *,
    url: str,
    api_key: str,
    gi: GalaxyInstance,
    connected: bool = True,
) -> None:
    with _session_state_lock:
        now = time.monotonic()
        _session_connections[session_id] = SessionGalaxyConnection(
            url=url,
            api_key=api_key,
            gi=gi,
            connected=connected,
            last_accessed_at=now,
        )
        _prune_session_connections()


def _clear_session_connection(session_id: ConnectionKey) -> None:
    with _session_state_lock:
        _session_connections.pop(session_id, None)


# Connections a session made under a name, beside the one it made without. Kept apart from
# _session_connections so that naming a second Galaxy never replaces or evicts the first.
_MAX_NAMED_CONNECTIONS = 8
_named_connections: dict[ConnectionKey, dict[str, SessionGalaxyConnection]] = {}


def _get_named_connections(session_id: ConnectionKey | None) -> dict[str, SessionGalaxyConnection]:
    if session_id is None:
        return {}
    with _session_state_lock:
        named = _named_connections.pop(session_id, None)
        if named is None:
            return {}
        # Re-inserted last, so a session that keeps using its connections keeps them.
        _named_connections[session_id] = named
        return dict(named)


def _set_named_connection(
    session_id: ConnectionKey, name: str, *, url: str, api_key: str, gi: GalaxyInstance
) -> None:
    with _session_state_lock:
        named = _named_connections.pop(session_id, {})
        if name not in named and len(named) >= _MAX_NAMED_CONNECTIONS:
            _named_connections[session_id] = named
            raise _ConnectRefusedError(
                f"This session already holds {_MAX_NAMED_CONNECTIONS} named Galaxy connections."
            )
        named[name] = SessionGalaxyConnection(
            url=url, api_key=api_key, gi=gi, last_accessed_at=time.monotonic()
        )
        # Re-inserted last; reads do the same, so the session used longest ago is the first to go.
        _named_connections[session_id] = named
        while len(_named_connections) > _MAX_SESSION_CONNECTIONS:
            _named_connections.pop(next(iter(_named_connections)))


def _clear_named_connection(session_id: ConnectionKey, name: str) -> None:
    with _session_state_lock:
        named = _named_connections.get(session_id)
        if named is not None:
            named.pop(name, None)
            if not named:
                _named_connections.pop(session_id, None)


class WorkflowInputValidationError(ValueError):
    """Raised when invoke_workflow's preflight finds a provable input mismatch.

    Carries a complete, model-facing message (reasons + slot template); the
    outer handler re-raises it unchanged so the message isn't wrapped or duplicated.
    """


class ToolInputValidationError(ValueError):
    """Raised when run_tool's preflight finds a provable input mismatch.

    Mirrors WorkflowInputValidationError: it already carries a complete,
    model-facing message, so the handlers re-raise it rather than wrapping it in
    "Run tool failed: ..." and a context dump.
    """


# What one tool response may reach, in UTF-8 bytes. MCP clients cap tool output -- 50 KB
# is a common limit -- and a response past the cap arrives as truncated, unparseable JSON
# rather than as a short answer, which is worse than a short page.
#
# Measured on the TEXT content block, which is the JSON an adapter shows the model and so
# the thing a truncating one truncates. It is NOT the whole CallToolResult: FastMCP also
# attaches structuredContent carrying the same data, so what goes over the wire is about
# twice this. A client that counts the envelope rather than the text block therefore has
# half the room this assumes, which is an argument for lowering the number and not for
# measuring something the model never sees.
OUTPUT_BUDGET_BYTES = 50_000

# The most a caller may ask one list tool for in a single page. A ceiling on the
# request, not a promise about the response -- the response is bounded by
# OUTPUT_BUDGET_BYTES, which is the only thing that can be. These say what a sensible
# page looks like for the kind of item the tool returns, so an agent asking for a
# thousand tool records gets told no rather than getting a page cut to a fifth of it.
MAX_PAGE_SIZE = {
    # Galaxy's own ceiling: /api/invocations declares limit le=100 and answers 400 above it.
    "get_invocations": 100,
    "get_iwc_workflows": 100,
    "get_tool_panel": 500,
    "list_history_ids": 500,
    "list_user_tools": 100,
    "list_workflows": 200,
    "recommend_iwc_workflows": 25,
    "search_iwc_workflows": 100,
    "search_tools_by_keywords": 200,
    "search_tools_by_name": 100,
}


class PaginationInfo(BaseModel):
    """Pagination metadata for list operations."""

    total_items: int = Field(description="Total number of items available")
    returned_items: int = Field(description="Number of items in this response")
    limit: int = Field(description="Maximum items requested")
    offset: int = Field(description="Number of items skipped")
    has_next: bool = Field(description="Whether more items are available")
    has_previous: bool = Field(description="Whether previous items exist")
    next_offset: int | None = Field(default=None, description="Offset for next page")
    previous_offset: int | None = Field(default=None, description="Offset for previous page")
    helper_text: str | None = Field(default=None, description="Human-readable pagination hint")


class GalaxyResult(BaseModel):
    """Standardized response from Galaxy MCP tools."""

    data: Any = Field(description="Response data from Galaxy API")
    success: bool = Field(default=True, description="Whether the operation succeeded")
    message: str = Field(description="Human-readable status message")
    count: int | None = Field(default=None, description="Number of items returned")
    pagination: PaginationInfo | None = Field(
        default=None, description="Pagination info for list operations"
    )


# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Bounded list tools share these. MCP clients cap tool output (one common adapter
# truncates at 50 KB), and a truncated response reaches the model as broken JSON it
# cannot page past, so every list tool returns a window plus enough metadata to walk it.
def _validate_pagination(
    limit: int, offset: int, *, max_limit: int | None = None, pageable: bool = True
) -> None:
    """Reject page windows nobody should be asking for.

    ``max_limit`` is a ceiling on the request, not a promise about the response. What
    comes back is bounded by OUTPUT_BUDGET_BYTES, measured on the way out, because an
    item count cannot bound a response whose items have no maximum size. It is left
    out for a listing this server does not cap, which then takes any positive limit --
    the floor and the non-negative offset still apply, because the pagination the
    listing reports is only arithmetic for a window that has both.

    ``pageable`` is False for a tool with no ``offset`` parameter, which cannot act
    on advice to page through the rest.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1 (got {limit})")
    if max_limit is not None and limit > max_limit:
        rest = " and use offset to page through the rest" if pageable else ""
        raise ValueError(
            f"limit must be at most {max_limit} (got {limit}); request {max_limit} or fewer{rest}"
        )
    if offset < 0:
        raise ValueError(f"offset must be 0 or greater (got {offset})")


def _pagination_info(
    *,
    total_items: int,
    returned_items: int,
    limit: int,
    offset: int,
    noun: str,
    trimmed_for_size: bool = False,
) -> PaginationInfo:
    """Describe one page of ``total_items`` results.

    ``has_next`` comes from what was actually returned rather than from ``limit``
    so a short final page reports itself as the last one.

    ``trimmed_for_size`` says the page was cut to fit the output budget rather than
    because the caller asked for that many, so an agent reading a short page does not
    conclude the server had nothing more.
    """
    # A caller that pages server-side reads the total separately, so the two can
    # disagree. Items in hand prove a floor; an empty page proves nothing, so an
    # offset past the end must not inflate the total.
    if returned_items:
        total_items = max(total_items, offset + returned_items)
    has_next = (offset + returned_items) < total_items
    has_previous = offset > 0
    if returned_items == 0 and offset >= total_items and total_items > 0:
        helper_text = (
            f"offset {offset} is past the end of {total_items} {noun}; use a smaller offset"
        )
    else:
        cut = (
            " This page was cut short to fit the output budget, not because there is nothing more."
            if trimmed_for_size
            else ""
        )
        helper_text = (
            f"Showing {returned_items} of {total_items} {noun} (offset {offset}).{cut} "
            + (
                f"Use offset={offset + (returned_items or limit)} for the next page."
                if has_next
                else "This is the last page."
            )
        )

    return PaginationInfo(
        total_items=total_items,
        returned_items=returned_items,
        limit=limit,
        offset=offset,
        has_next=has_next,
        has_previous=has_previous,
        # Advance by what we got, falling back to limit so an empty page never stalls.
        next_offset=offset + (returned_items or limit) if has_next else None,
        previous_offset=max(0, offset - limit) if has_previous else None,
        helper_text=helper_text,
    )


def _paginate(
    items: Sequence[T], *, limit: int, offset: int, noun: str
) -> tuple[list[T], PaginationInfo]:
    """Slice ``items`` client-side and describe the window."""
    page = list(items[offset : offset + limit])
    return page, _pagination_info(
        total_items=len(items),
        returned_items=len(page),
        limit=limit,
        offset=offset,
        noun=noun,
    )


def _serialized_size(result: GalaxyResult) -> int:
    """How many bytes a client is handed for this result.

    The call FastMCP makes to turn a tool's return value into the text block it sends
    (``default_serializer`` in ``fastmcp.tools.base``), so this measures the payload
    itself rather than something standing in for it. Bytes, not characters: a name in
    a non-Latin script is several bytes per character and a length in characters can
    be half the truth.
    """
    return len(pydantic_core.to_json(result, fallback=str))


def _budgeted_page(
    items: Sequence[Any],
    *,
    limit: int,
    offset: int,
    noun: str,
    build: Callable[[list[Any], PaginationInfo], GalaxyResult],
    project: Callable[[Any], Any] | None = None,
) -> GalaxyResult:
    """One page, cut short if the text block a client reads would not fit its budget.

    A count cannot bound a response. Galaxy names, tool commands, descriptions and
    readmes have no useful maximum, so whatever item count we pick, items exist that
    beat it -- which is why ``limit`` is a ceiling on what a caller may ask for and
    not a promise about size. The promise is made here instead, on the thing that can
    actually be checked: the serialised result, measured and cut until it fits.

    A page cut this way still reports what it returned, so ``has_next`` and
    ``next_offset`` follow from it and a walk sees every item exactly once.

    One item that is over budget by itself is returned anyway. A list tool has nothing
    better to offer -- trimming fields inside the item would hand back something that
    is not the item.
    """
    window = list(items[offset : offset + limit])
    if project is not None:
        window = [project(item) for item in window]
    return _budgeted_window(
        window, total_items=len(items), limit=limit, offset=offset, noun=noun, build=build
    )


def _budgeted_window(
    window: list[Any],
    *,
    total_items: int,
    limit: int,
    offset: int,
    noun: str,
    build: Callable[[list[Any], PaginationInfo], GalaxyResult],
) -> GalaxyResult:
    """_budgeted_page for a window Galaxy already cut, with the total it counted.

    The page is measured and cut the same way, and a cut page still says where the next
    one starts: at the first item it did not return.
    """
    page = window
    while True:
        result = build(
            page,
            _pagination_info(
                total_items=total_items,
                returned_items=len(page),
                limit=limit,
                offset=offset,
                noun=noun,
                trimmed_for_size=len(page) < len(window),
            ),
        )
        size = _serialized_size(result)
        if size <= OUTPUT_BUDGET_BYTES or len(page) <= 1:
            return result
        # Scale by how far over budget we are, and always drop at least one item so
        # this cannot stall on a page whose overshoot is all envelope.
        page = page[: min(len(page) - 1, max(1, len(page) * OUTPUT_BUDGET_BYTES // size))]


def _get_tool_credentials_context(gi: GalaxyInstance, tool_id: str) -> list[dict[str, Any]] | None:
    """Return stored credentials for a tool, if any are configured for the current user."""
    user_info = gi.users.get_current_user()
    user_id = user_info["id"]
    return cast(list[dict[str, Any]] | None, gi.users.get_credentials_for_tool(user_id, tool_id))


def _is_credential_related_error(error: Exception) -> bool:
    """Return True when a tool run failure appears to involve Galaxy credentials."""
    error_text = str(error).lower()
    credential_markers = (
        "credential",
        "credentials",
        "credentials_context",
        "user_credentials",
        "service credential",
        "service credentials",
    )
    return any(marker in error_text for marker in credential_markers)


def _format_run_tool_credential_error(
    error: Exception,
    *,
    history_id: str,
    tool_id: str,
    used_credentials: bool,
) -> str:
    """Return an agent-friendly error for missing or invalid tool credentials."""
    base = format_error("Run tool", error, {"history_id": history_id, "tool_id": tool_id})
    if used_credentials:
        return (
            f"{base}. Galaxy rejected the run while using stored credentials for tool "
            f"'{tool_id}'. Check the configured credential values or active credential group "
            "for this tool, then try again."
        )

    return (
        f"{base}. This tool appears to require Galaxy tool credentials, but no stored "
        f"credentials were found for tool '{tool_id}'. Configure credentials for this tool "
        "in Galaxy, then retry the run."
    )


# One hint per status, in the order the text fallback below tries them.
_STATUS_HINTS = {
    401: "Authentication failed - check your API key",
    403: "Permission denied - check your account permissions",
    404: "Resource not found - check IDs and URLs",
    500: "Server error - try again later or contact admin",
}

# Tells "no status_code attribute" apart from one that is set to None.
_NO_STATUS_FIELD = object()


def _refuse_error_body(action: str, payload: Any) -> None:
    """Raise when a 200 carries an error message instead of the thing asked for.

    Galaxy's MessageExceptionModel is {err_msg, err_code}, and some endpoints answer
    with it under a 200 rather than a 4xx. bioblend hands that dict back as the result,
    so anything that measures the reply -- len() on a list of invocations, say -- reads
    an error as content and reports it as success.

    What is refused is any reply carrying err_msg, rather than exactly those two keys:
    err_code may be absent, and nothing this is used on has an err_msg of its own, so
    the one key is what says this is an error. Everything else is left alone.
    """
    if isinstance(payload, dict) and "err_msg" in payload:
        raise ValueError(
            format_error(
                action,
                Exception(str(payload.get("err_msg"))),
                {"err_code": payload.get("err_code")},
            )
        )


def _http_status(error: Exception) -> Any:
    """The HTTP status a failure carries: an int, None when there is none, or
    `_NO_STATUS_FIELD` when the failure says nothing either way.

    Two libraries, two spellings for the same two facts. bioblend puts the status on its
    ConnectionError as `status_code`, and its GET path substitutes an empty Response for
    a requests ConnectionError, which leaves that field None. requests carries the reply
    itself on `response`, and sets it to None when the request never completed. Both are
    read here so that nothing else has to know which library raised -- `get_job_details`
    calls the jobs API with requests directly, and the rest go through bioblend.

    The three answers are deliberately distinct. An int is a status somebody can act on.
    None is "there was no reply to take a status from", which is true of a connection
    never made and equally of a reply whose body failed partway through, so nothing can
    be concluded from it. The sentinel is an exception that carries no such field at all,
    which is not the same as one that says there is no status.

    Anything in either field that is not an int and not None is not a status this
    understands, and is treated as saying nothing.
    """
    status = getattr(error, "status_code", _NO_STATUS_FIELD)
    if status is _NO_STATUS_FIELD:
        response = getattr(error, "response", _NO_STATUS_FIELD)
        if response is _NO_STATUS_FIELD:
            return _NO_STATUS_FIELD
        if response is None:
            return None
        status = getattr(response, "status_code", _NO_STATUS_FIELD)
    if status is None or isinstance(status, int):
        return status
    return _NO_STATUS_FIELD


def _is_not_found(error: Exception) -> bool:
    """Whether the failure really was a 404.

    The question five tools used to answer with `"404" in str(e)`, which is true of a
    dataset id with 404 in it as readily as of a missing one: requests quotes the URL it
    could not reach, so a connection failure was being reported to the caller as a
    resource that does not exist. This asks the status instead, and a failure that
    carries no status is not a 404.
    """
    return _http_status(error) == 404


def format_error(action: str, error: Exception, context: dict | None = None) -> str:
    """Format error messages consistently.

    The hints are the same ones; where they come from is not. The status is read off the
    failure by `_http_status` -- from bioblend's field or from the reply requests kept --
    and never from the text, because the text is requests' own whenever the request did
    not complete and requests quotes the URL in it, so an identifier with "404" in it was
    being reported as a missing resource.

    A status of None means the failure has no HTTP status at all: there is nothing true
    to say about one that is not there, and nothing is said. The exception's own text is
    the whole answer in that case.

    An exception carrying no status field of either kind is the one case left to the text
    search, because there is nothing else to go on.
    """
    if context is None:
        context = {}
    error_str = str(error)
    msg = f"{action} failed: {error_str}"

    status = _http_status(error)
    if isinstance(status, int):
        if status in _STATUS_HINTS:
            msg += f" ({_STATUS_HINTS[status]})"
    elif status is not None:
        for code, hint in _STATUS_HINTS.items():
            if str(code) in error_str:
                msg += f" ({hint})"
                break

    # Add context if provided
    if context:
        context_str = ", ".join(f"{k}={v}" for k, v in context.items())
        msg += f". Context: {context_str}"

    return msg


# Cache tool io_details schemas. Keyed by (server base URL, tool_id, tool_version), so a
# run pinned to a version is never checked against the parameters of another one.
_TOOL_SCHEMA_CACHE: dict[tuple[str | None, str, str | None], dict[str, Any]] = {}

# Cache Galaxy's datatype class mapping per base URL -- it's static for a given server version,
# so one fetch per server is fine even across many requests.
_DATATYPES_MAPPING_CACHE: dict[str | None, dict[str, Any]] = {}


def _get_datatypes_mapping(gi: GalaxyInstance) -> dict[str, Any]:
    """Fetch and cache the datatypes class mapping (per Galaxy base URL).

    User-independent, so a base-URL-keyed cache is safe. Returns the inner
    ``datatypes_mapping`` object: {ext_to_class_name, class_to_classes}.
    """
    key = getattr(gi, "base_url", None)
    if key in _DATATYPES_MAPPING_CACHE:
        return _DATATYPES_MAPPING_CACHE[key]
    resp = gi.make_get_request(f"{gi.url}/datatypes/types_and_mapping?upload_only=false")
    _empty: dict[str, Any] = {"ext_to_class_name": {}, "class_to_classes": {}}
    if resp.status_code != 200:
        mapping: dict[str, Any] = _empty
    else:
        try:
            mapping = resp.json().get("datatypes_mapping", _empty)
        except Exception:  # noqa: BLE001 -- truncated or non-JSON 200 body; degrade gracefully
            mapping = _empty
    _DATATYPES_MAPPING_CACHE[key] = mapping
    return mapping


def _tool_schema_key(
    gi: GalaxyInstance, tool_id: str, tool_version: str | None = None
) -> tuple[Any, str, str | None]:
    """The cache key: the client's base URL verbatim, the tool id, the version asked for.

    Two Galaxy servers therefore never share an entry, and neither do two spellings
    of the same one. The version is in the key because an id on its own resolves to
    whichever version is installed: two versions of a tool can take different
    parameters, so an entry for one is not an answer about the other.
    """
    return (getattr(gi, "base_url", None), tool_id, tool_version)


def _get_tool_schema(
    gi: GalaxyInstance, tool_id: str, *, tool_version: str | None = None, refresh: bool = False
) -> dict[str, Any]:
    """Fetch (and cache) a tool's io_details schema using the given request-scoped client.

    The cache has no expiry and nothing invalidates it, so an entry is only ever
    evidence of what this tool looked like the first time this process asked. That is
    fine for building a message or a template out of, and never good enough to refuse
    a run on -- ``refresh`` is how the preflight re-reads before it blocks anything.

    ``tool_version`` asks Galaxy for that version rather than the installed default.
    bioblend's show_tool sends io_details and link_details and nothing else, so the
    request is built here: GET /api/tools/{id} reads tool_version out of the query
    string (v26.1.1 api/tools.py show), and make_get_request is the public method the
    thread-safety wrapper covers.
    """
    key = _tool_schema_key(gi, tool_id, tool_version)
    if refresh or key not in _TOOL_SCHEMA_CACHE:
        if tool_version is None:
            _TOOL_SCHEMA_CACHE[key] = gi.tools.show_tool(tool_id, io_details=True)
        else:
            response = gi.make_get_request(
                f"{gi.url}/tools/{tool_id}",
                params={
                    "io_details": True,
                    "link_details": False,
                    "tool_version": tool_version,
                },
            )
            response.raise_for_status()
            _TOOL_SCHEMA_CACHE[key] = response.json()
    return _TOOL_SCHEMA_CACHE[key]


def _supplies_a_reference(inputs: Any) -> bool:
    """Whether any supplied value could be a dataset or collection reference.

    check_tool_inputs only ever rejects a value is_reference() recognises, at the
    top level or inside a list, so a run made entirely of scalars has nothing to
    check. Saying so here skips a show_tool(io_details=True), which builds the whole
    tool form server-side and scans the caller's history for every data parameter.

    It asks the same predicate the checker asks, rather than a second copy of it:
    the skip is only safe while the two agree about what a reference is, and one
    function is how that stays true.
    """
    if not isinstance(inputs, dict):
        return False

    def carries_src(value: Any) -> bool:
        if isinstance(value, dict):
            return is_reference(value) or any(carries_src(item) for item in value.values())
        if isinstance(value, list):
            return any(carries_src(item) for item in value)
        return False

    return any(carries_src(value) for value in inputs.values())


def _schema_to_check(
    gi: GalaxyInstance, tool_id: str, *, tool_version: str | None = None, refresh: bool = False
) -> tuple[dict[str, Any], str | None]:
    """The schema to check inputs against, or the reason it cannot be checked on."""
    try:
        schema = _get_tool_schema(gi, tool_id, tool_version=tool_version, refresh=refresh)
    except Exception as e:  # noqa: BLE001 -- surfaced to the caller, not swallowed
        return {}, f"could not fetch the schema for '{tool_id}' ({e})"

    if not schema_describes_tool(tool_id, schema):
        described = schema.get("id") if isinstance(schema, dict) else None
        return schema, (
            f"Galaxy returned a schema for '{described}', not '{tool_id}', so it may "
            "describe a different version than the one being run"
        )

    if tool_version is not None:
        # Asking for a version is not the same as getting it: the toolbox returns the
        # newest installed version when the one asked for is missing (v26.1.1
        # tool_util/toolbox/base.py get_tool). Checking v1 inputs against v2's
        # parameters is how a preflight invents a mismatch, so say nothing instead.
        served = schema.get("version") if isinstance(schema, dict) else None
        if isinstance(served, str) and served != tool_version:
            return schema, (
                f"Galaxy described version {served} of '{tool_id}' rather than the "
                f"{tool_version} asked for, so its parameters are not the ones this "
                "run would use"
            )

    if not schema_has_inputs(schema):
        return schema, f"the definition of '{tool_id}' arrived without a parameter list"

    return schema, None


def _preflight_tool_inputs(
    gi: GalaxyInstance,
    tool_id: str,
    inputs: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    tool_version: str | None = None,
) -> str | None:
    """Check inputs against the tool's schema before anything is submitted.

    Raises ToolInputValidationError naming the mismatch when the schema proves one.
    Otherwise returns None, or -- when the check could not be made -- the reason
    why, so the caller can say the inputs went unchecked rather than imply they
    were vetted. invoke_workflow's preflight swallows that case silently; that is
    the part of it not worth copying.

    ``schema`` is for callers that already hold the definition, as run_user_tool
    does: a user-defined tool is scoped to its owner and never enters the global
    toolbox, so looking it up by id would just 404. A caller that holds one pays
    nothing, so its inputs are always checked; one that would have to fetch it
    does so only when the inputs contain something checkable.

    ``tool_version`` is the version the run will ask Galaxy for. The schema is
    fetched and cached for that version, because a run pinned to one version has
    nothing to do with the parameters of the version Galaxy would otherwise pick.
    """
    held_schema = schema is not None
    try:
        cached = False
        if schema is None:
            if not _supplies_a_reference(inputs):
                return None
            cached = _tool_schema_key(gi, tool_id, tool_version) in _TOOL_SCHEMA_CACHE
            schema, unchecked = _schema_to_check(gi, tool_id, tool_version=tool_version)
            if unchecked:
                return unchecked
        elif not schema_has_inputs(schema):
            return f"the definition of '{tool_id}' arrived without a parameter list"

        verdict = check_tool_inputs(schema, inputs)

        if verdict["rejects"] and cached:
            # A refusal must never rest on the cache. It has no expiry, so a tool
            # upgraded in place would go on failing a check the live definition
            # passes, for the life of the process. Read it again and believe that.
            schema, unchecked = _schema_to_check(
                gi, tool_id, tool_version=tool_version, refresh=True
            )
            if unchecked:
                return unchecked
            verdict = check_tool_inputs(schema, inputs)
    except ToolInputsUncheckableError as e:
        return f"the checker could not read the schema for '{tool_id}' ({e})"
    except Exception as e:  # noqa: BLE001 -- reported, never allowed to block a run
        return f"the input check for '{tool_id}' failed ({e})"

    if verdict["rejects"]:
        # A caller that handed us the definition is run_user_tool, and a user tool's
        # shape does not come back from the tool-template call the default hint names.
        hint = USER_TOOL_SHAPE_HINT if held_schema else SHAPE_HINT
        raise ToolInputValidationError(
            format_input_rejects(tool_id, verdict["rejects"], shape_hint=hint)
        )
    return None


def _format_tool_input_error(
    error: Exception,
    *,
    gi: GalaxyInstance,
    tool_id: str,
    history_id: str,
    inputs: dict[str, Any],
    action: str = "Run tool",
    schema: dict[str, Any] | None = None,
    shape_hint: str | None = None,
    tool_version: str | None = None,
) -> str:
    """Build a truthful enriched error for an input-related tool failure.

    Fetches the schema and one structural example using the SAME request-scoped
    ``gi`` (never the module global). Both fetches are best-effort: if either
    fails we still return the disclaimer + original error. This function must
    never raise.

    Naming an input as wrong is as definitive as refusing to submit one, so it gets
    the same treatment: the definition is read again rather than taken from the
    cache, and when it cannot be, nothing is named.

    ``schema`` is for a caller that already holds the definition, as run_user_tool
    does: a user tool is not in the toolbox, so every lookup by id here would 404
    and the message would come back with nothing in it. ``shape_hint`` is where to
    send that caller instead. ``tool_version`` is the version the run asked Galaxy
    for, so the definition read back here is that one and not the default.
    """
    schema_summary = None
    example = None
    detected: list[str] = []
    unmodelled: list[str] = []
    held_schema = schema is not None
    stale = False
    if not held_schema:
        with contextlib.suppress(Exception):
            schema = _get_tool_schema(gi, tool_id, tool_version=tool_version, refresh=True)
        if schema is None:
            stale = True
            with contextlib.suppress(Exception):
                schema = _get_tool_schema(gi, tool_id, tool_version=tool_version)
    if tool_version is not None and isinstance(schema, dict):
        # The toolbox falls back to an installed version when the one asked for is
        # missing, and naming an input off another version's parameters is the same
        # mistake as refusing on them.
        served = schema.get("version")
        if isinstance(served, str) and served != tool_version:
            stale = True
    if schema is not None and schema_has_inputs(schema):
        with contextlib.suppress(Exception):
            # An empty list dumped as "the expected parameters" is worse than saying
            # nothing and pointing at a call that can show them.
            schema_summary = summarize_tool_inputs(schema)
            # Galaxy has already rejected this, so say which input looks wrong if the
            # schema can tell -- but only when it is the schema for the tool that ran,
            # and never off a copy that could not be confirmed against the server.
            if schema_describes_tool(tool_id, schema):
                verdict = check_tool_inputs(schema, inputs)
                unmodelled = [w["param"] for w in verdict["warnings"]]
                if not stale:
                    detected = [f"  - {r['param']}: {r['reason']}" for r in verdict["rejects"]]
    if not held_schema:
        # Tests come from the toolbox too, so a tool that is not in it has none to ask for.
        with contextlib.suppress(Exception):
            tests = gi.tools.get_tool_tests(
                tool_id
            )  # any version's example is fine -- structural hint only
            if tests:
                example = tests[0].get("inputs")
    original = format_error(
        action, error, {"history_id": history_id, "tool_id": tool_id, "inputs": inputs}
    )
    return format_input_mismatch_error(
        original_error=original,
        tool_id=tool_id,
        schema_summary=schema_summary,
        example=example,
        detected=detected,
        unmodelled=unmodelled,
        stale_schema=stale,
        shape_hint=shape_hint,
    )


_CREDENTIAL_VARS = ("GALAXY_URL", "GALAXY_API_KEY")
# The only other settings a .env may supply. A .env belongs to the directory, so anything that
# decides where requests go or who can reach the server (transport, host, guards, proxies, CA
# bundles, OAuth) has to be exported or passed as a flag.
_DOTENV_SETTINGS = (
    "GALAXY_MCP_DISCOVERY_MODE",
    "GALAXY_MCP_INCLUDE_TAGS",
    "GALAXY_MCP_EXCLUDE_TAGS",
)
# A skipped name is only worth reporting if this server or its libraries would read it; a
# project's own .env (DATABASE_URL and the like) shouldn't warn on every start.
_DOTENV_REPORTED_PREFIXES = ("GALAXY_", "FASTMCP_")
_DOTENV_REPORTED_NAMES = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
)


@dataclass(frozen=True)
class _Dotenv:
    """A .env as read, kept apart from os.environ."""

    path: str | None = None
    values: typing.Mapping[str, str] = dataclass_field(default_factory=dict)


def _read_dotenv() -> _Dotenv:
    """The nearest .env, in this directory or a parent, unless PYTHON_DOTENV_DISABLED is set.

    Values are read literally: expanding ${...} would let the file copy an exported value,
    such as the exported key, into its own credentials or settings.
    """
    if os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold() in {"1", "true", "t", "yes", "y"}:
        return _Dotenv()
    path = find_dotenv(usecwd=True)
    if not path:
        return _Dotenv()
    # utf-8-sig: an editor's byte order mark would otherwise stick to the first name and
    # drop that line without a word.
    values = dotenv_values(path, interpolate=False, encoding="utf-8-sig")
    return _Dotenv(path, {name: value for name, value in values.items() if value is not None})


@dataclass(frozen=True)
class _ConfiguredCredentials:
    url: str | None
    url_from: Literal["environment", "dotenv"] | None
    api_key: str | None
    refusal: str | None = None


def _configured_credentials(
    exported: typing.Mapping[str, str], dotenv: _Dotenv
) -> _ConfiguredCredentials:
    """Pair GALAXY_URL with GALAXY_API_KEY from the environment and the .env, exported first.

    A .env belongs to the directory rather than to whoever runs the server here, so its
    GALAXY_URL is only used with the GALAXY_API_KEY from that same file, never an exported one.
    An exported variable, even an empty one, shadows the .env's, as load_dotenv() would.
    """

    def pick(name: str) -> tuple[str | None, Literal["environment", "dotenv"] | None]:
        if name in exported:
            return exported[name] or None, "environment"
        if dotenv.values.get(name):
            return dotenv.values[name], "dotenv"
        return None, None

    url, url_from = pick("GALAXY_URL")
    api_key, key_from = pick("GALAXY_API_KEY")
    if url_from == "dotenv" and key_from == "environment" and api_key:
        return _ConfiguredCredentials(
            url,
            url_from,
            None,
            refusal=(
                f"{_dotenv_url_only_with_its_key(dotenv)}, not with GALAXY_API_KEY from the "
                "environment. Set GALAXY_URL in the environment, or call "
                "connect(url=..., api_key=...), to use that key with this Galaxy."
            ),
        )
    return _ConfiguredCredentials(url, url_from, api_key)


def _dotenv_url_only_with_its_key(dotenv: _Dotenv) -> str:
    return (
        f"GALAXY_URL from {dotenv.path or '.env'} is only used with the GALAXY_API_KEY in the "
        "same file"
    )


def _dotenv_startup_settings(
    values: typing.Mapping[str, str], environ: typing.Mapping[str, str]
) -> tuple[dict[str, str], list[str]]:
    """Split .env values into the settings to apply and the names to report as skipped."""
    to_apply: dict[str, str] = {}
    skipped: list[str] = []
    for name, value in values.items():
        if name in environ or name in _CREDENTIAL_VARS:
            continue
        if name in _DOTENV_SETTINGS:
            to_apply[name] = value
        elif name.upper().startswith(_DOTENV_REPORTED_PREFIXES) or (
            name.upper() in _DOTENV_REPORTED_NAMES
        ):
            skipped.append(name)
    return to_apply, skipped


# GALAXY_URL and GALAXY_API_KEY from .env stay out of os.environ, so os.environ only ever holds
# what was exported. The _DOTENV_SETTINGS are applied once, here, without overriding; any other
# name in the .env is left out, and reported if it is one something here reads.
startup_dotenv = _read_dotenv()
if startup_dotenv.path:
    _dotenv_applied, _skipped_dotenv_settings = _dotenv_startup_settings(
        startup_dotenv.values, os.environ
    )
    os.environ.update(_dotenv_applied)
    logger.info("Read %s", startup_dotenv.path)
    if galaxy_mcp._fastmcp_env.FASTMCP_READ_DOTENV and (
        Path(startup_dotenv.path).parent.resolve() == Path.cwd().resolve()
    ):
        _fastmcp_read = [n for n in _skipped_dotenv_settings if n.upper().startswith("FASTMCP_")]
        _skipped_dotenv_settings = [n for n in _skipped_dotenv_settings if n not in _fastmcp_read]
        if _fastmcp_read:
            logger.warning(
                "FastMCP was imported before galaxy_mcp and read %s from %s itself, so they may "
                "have taken effect. Launch with galaxy-mcp, or export FASTMCP_ENV_FILE.",
                ", ".join(_fastmcp_read),
                startup_dotenv.path,
            )
    if _skipped_dotenv_settings:
        logger.warning(
            "Settings from %s not applied: %s. A .env only supplies GALAXY_URL, GALAXY_API_KEY, "
            "%s; export anything else, or pass it as a flag.",
            startup_dotenv.path,
            ", ".join(_skipped_dotenv_settings),
            ", ".join(_DOTENV_SETTINGS),
        )

# Configure Galaxy target and client state
startup_credentials = _configured_credentials(os.environ, startup_dotenv)
if startup_credentials.refusal:
    logger.warning(startup_credentials.refusal)
raw_galaxy_url = startup_credentials.url
normalized_galaxy_url = normalize_galaxy_url(raw_galaxy_url) if raw_galaxy_url else None
extra_allowed_galaxy_urls = tuple(
    normalize_galaxy_url(value.strip())
    for value in os.environ.get("GALAXY_MCP_EXTRA_ALLOWED_URLS", "").split(",")
    if value.strip()
)
galaxy_state: dict[str, Any] = {
    "url": normalized_galaxy_url,
    "api_key": startup_credentials.api_key,
    "gi": None,
    "connected": False,
}

# Configure OAuth provider if requested
public_base_url = os.environ.get("GALAXY_MCP_PUBLIC_URL")
session_secret = os.environ.get("GALAXY_MCP_SESSION_SECRET")
client_registry_path_env = os.environ.get("GALAXY_MCP_CLIENT_REGISTRY")
default_registry_path = Path.home() / ".galaxy-mcp" / "clients.json"
client_registry_path = (
    Path(client_registry_path_env).expanduser()
    if client_registry_path_env
    else default_registry_path
)
auth_provider: GalaxyOAuthProvider | None = None
if public_base_url and normalized_galaxy_url:
    try:
        auth_provider = GalaxyOAuthProvider(
            base_url=public_base_url,
            galaxy_url=normalized_galaxy_url,
            session_secret=session_secret,
            client_registry_path=client_registry_path,
        )
        configure_auth_provider(auth_provider)
        logger.info("OAuth login enabled for Galaxy at %s", normalized_galaxy_url)
    except SessionSecretRequiredError:
        # Misconfiguration, not a runtime fault -- starting up with OAuth silently
        # disabled would leave the server unauthenticated, so fail loudly instead.
        raise
    except Exception as exc:  # pragma: no cover - defensive logging
        # Same reasoning: the operator asked for OAuth, so don't carry on without it
        logger.error("Failed to initialize OAuth provider: %s", exc, exc_info=True)
        raise
elif public_base_url and not normalized_galaxy_url:
    logger.warning(
        "GALAXY_MCP_PUBLIC_URL is set but GALAXY_URL is missing. "
        "OAuth login remains disabled until GALAXY_URL is configured."
    )
else:
    logger.info(
        "OAuth login disabled. Configure GALAXY_MCP_PUBLIC_URL to enable browser-based login."
    )

# Create an MCP server (inject auth provider when available)
_discovery_mode = os.environ.get("GALAXY_MCP_DISCOVERY_MODE", "full").lower()
_transforms: list[Any] = []
if _discovery_mode == "code":
    try:
        import pydantic_monty  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "GALAXY_MCP_DISCOVERY_MODE=code requires the 'code-mode' extra. "
            "Install it with `pip install galaxy-mcp[code-mode]` (or "
            "`uv sync --extra code-mode`)."
        ) from exc

    from fastmcp.experimental.transforms.code_mode import CodeMode

    # Galaxy-mcp already ships a `run_tool` for Galaxy tool execution, so the
    # CodeMode execute meta-tool gets a distinct name to avoid collision.
    _transforms.append(CodeMode(execute_tool_name="run_galaxy_tool"))
    logger.info(
        "CodeMode discovery enabled -- tools exposed via search / get_schema / run_galaxy_tool."
    )
elif _discovery_mode != "full":
    logger.warning("Unknown GALAXY_MCP_DISCOVERY_MODE=%r; falling back to 'full'.", _discovery_mode)

_BASE_INSTRUCTIONS = """\
Galaxy MCP exposes the Galaxy bioinformatics platform. Most tasks follow the
same shape: pick or create a history, upload data, run a Galaxy tool on the
data, then read results back from the history.

Two kinds of "tool" exist here and are easy to confuse:
- MCP tools (registered by this server) are operations like `upload_file`,
  `run_tool`, `get_histories`, `invoke_workflow`. They appear in tools/list.
- Galaxy tools (FastQC, Trimmomatic, Bowtie2, ...) are bioinformatics programs
  inside a Galaxy instance. They are NOT in the MCP tools/list. Find them with
  the MCP tools `search_tools_by_name` or `search_tools_by_keywords` (which
  query the connected Galaxy's tool catalog), then execute via
  `run_tool(history_id, tool_id, inputs)`.

For curated multi-step analyses, prefer `search_iwc_workflows` to find a
vetted Interactive Workflow Composer (IWC) workflow, then
`import_workflow_from_iwc` and `invoke_workflow`.

User-defined tools (created via `create_user_tool`) are run with
`run_user_tool`, not `run_tool`. Both post to the same Galaxy endpoint; the
difference is that a user-defined tool is addressed by UUID rather than tool id.

Pages are Galaxy-flavored markdown documents: a history-attached page is a
"Notebook", a standalone page a "Report". Manage them with `list_pages`,
`get_page`, `create_page`, and `update_page`; inspect edit history via
`list_page_revisions` / `get_page_revision` / `revert_page_revision`. Page
content embeds datasets through directives that use ENCODED ids (e.g.
`history_dataset_display(history_dataset_id=<encoded-dataset-id>)`), which you get
from `get_history_contents` / `get_dataset_details`.
"""

_CODE_MODE_INSTRUCTIONS = """\

This server is running in `--discovery-mode code`. The MCP tool catalog is
collapsed into three meta-tools:
- `search(query, ...)` -- find MCP tools by BM25 over names/descriptions
- `get_schema(tools=[...])` -- fetch parameter schemas for specific tools
- `run_galaxy_tool(code=...)` -- execute a Python script that calls MCP tools

Inside `run_galaxy_tool`, the only injected callable is
`call_tool(name: str, params: dict) -> Any`. Chain multiple calls in one
script and `return` the final answer to avoid round-trips.

`search` indexes the MCP tools (above), NOT Galaxy's full tool catalog. To
find a Galaxy tool like FastQC, call
`await call_tool('search_tools_by_name', {'query': 'fastqc'})` from inside
`run_galaxy_tool`.
"""

_instructions = _BASE_INSTRUCTIONS
if _discovery_mode == "code":
    _instructions += _CODE_MODE_INSTRUCTIONS

_mcp_kwargs: dict[str, Any] = {"instructions": _instructions}
if _transforms:
    _mcp_kwargs["transforms"] = _transforms
if auth_provider:
    mcp: FastMCP = FastMCP("Galaxy", auth=auth_provider, **_mcp_kwargs)
else:
    mcp = FastMCP("Galaxy", **_mcp_kwargs)

_original_http_app = FastMCP.http_app


class _OAuthPublicRoutes:
    """Expose OAuth login and metadata routes without auth headers."""

    def __init__(self, app, provider: GalaxyOAuthProvider, base_path: str | None):
        self._app = app
        self._provider = provider
        self._login_paths = provider.get_login_paths(base_path)
        self._metadata_paths = provider.get_resource_metadata_paths(base_path)
        self.state = getattr(app, "state", None)
        self.router = getattr(app, "router", None)

    def __getattr__(self, item):
        return getattr(self._app, item)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        if path in self._metadata_paths:
            if method not in {"GET", "HEAD"}:
                await self._app(scope, receive, send)
                return
            request = Request(scope, receive=receive)
            response = await self._provider.handle_resource_metadata(request)
            await response(scope, receive, send)
            return

        if path in self._login_paths and method in {"GET", "POST"}:
            request = Request(scope, receive=receive)
            response = await self._provider.handle_login(request)
            await response(scope, receive, send)
            return

        await self._app(scope, receive, send)


def _http_app_with_security(self, *args, **kwargs):
    # Whoever serves the app (run_http_server, `fastmcp run`, a host mounting it), this
    # process now takes remote callers, so no call may pass for the operator's.
    mark_serving_http()
    app = _original_http_app(self, *args, **kwargs)
    app.add_middleware(
        HTTPSecurityMiddleware,
        auth_enabled=auth_provider is not None,
        allowed_hosts=env_list(ALLOWED_HOSTS_ENV),
        allowed_origins=env_list(ALLOWED_ORIGINS_ENV),
    )
    if auth_provider:
        base_path = kwargs.get("path")
        app = _OAuthPublicRoutes(app, auth_provider, base_path)
    return app


mcp.http_app = types.MethodType(_http_app_with_security, mcp)  # type: ignore[method-assign]


# Initialize Galaxy client if environment variables are set
if galaxy_state["url"] and galaxy_state["api_key"]:
    try:
        galaxy_state["gi"] = _make_thread_safe(
            GalaxyInstance(
                url=galaxy_state["url"], key=galaxy_state["api_key"], user_agent=USER_AGENT
            )
        )
        galaxy_state["connected"] = True
        logger.info(
            "Galaxy client initialized from environment variables (URL: %s)",
            galaxy_state["url"],
        )
    except Exception as e:
        logger.warning(f"Failed to initialize Galaxy client from environment variables: {e}")
        logger.warning("You'll need to use connect() to establish a connection.")


def _connection_names() -> list[str]:
    """Every Galaxy the current caller can name: the unnamed connection first.

    While a session holds named connections the unnamed one keeps its place, connected or not,
    so a call meant for it is never sent to a named Galaxy instead. If a failed connect or an
    eviction takes the session's own unnamed connection, ``default`` is what it would be with
    one connection: the operator's configured Galaxy when there is one, or not connected.
    """
    named = list(_get_named_connections(_get_current_session_id()))
    if named:
        return [DEFAULT_SERVER, *named]
    primary = _primary_connection_state()
    return [DEFAULT_SERVER] if primary["connected"] and primary["gi"] else []


def _get_request_connection_state() -> dict[str, Any]:
    """The Galaxy connection the current tool call uses.

    With one connection that is the connection. With several it is the one the call named,
    or the one ``pick_server`` allows it when it named none.
    """
    primary = _primary_connection_state()
    call = current_call.get()
    if call is None or call.tool == "connect":
        return primary
    session_id = _get_current_session_id()
    named = _get_named_connections(session_id)
    if not named and call.server is None:
        return primary
    names = _connection_names()
    if not names:
        return primary
    call.picked = pick_server(
        names,
        tool=call.tool,
        read_only=call.read_only,
        server=call.server,
        default=DEFAULT_SERVER,
    )
    if call.picked == DEFAULT_SERVER:
        return primary
    connection = named[call.picked]
    return {
        "url": connection.url,
        "api_key": connection.api_key,
        "gi": connection.gi,
        "connected": True,
        "source": "session",
        "session": {"id": session_id, "server": call.picked},
    }


def _primary_connection_state() -> dict[str, Any]:
    """
    Determine the unnamed Galaxy connection, preferring OAuth credentials when available.
    """
    if auth_provider:
        credentials, api_key = get_active_session(get_access_token)
        if credentials and api_key:
            try:
                gi = _make_thread_safe(
                    GalaxyInstance(url=credentials.galaxy_url, key=api_key, user_agent=USER_AGENT)
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.error("Failed to create Galaxy client for OAuth session: %s", exc)
            else:
                return {
                    "url": credentials.galaxy_url,
                    "api_key": api_key,
                    "gi": gi,
                    "connected": True,
                    "source": "oauth",
                    "session": credentials,
                }

    session_id = _get_current_session_id()
    if session_id:
        session_connection = _get_session_connection(session_id)
        if session_connection and session_connection.connected and session_connection.gi:
            return {
                "url": session_connection.url,
                "api_key": session_connection.api_key,
                "gi": session_connection.gi,
                "connected": True,
                "source": "session",
                "session": {"id": session_id},
            }

    # An OAuth request that couldn't resolve its own session must not borrow the operator's
    if auth_provider and remote_caller_possible():
        return {
            "url": normalized_galaxy_url,
            "api_key": None,
            "gi": None,
            "connected": False,
            "source": None,
            "session": None,
        }

    return {
        "url": galaxy_state.get("url") or normalized_galaxy_url,
        "api_key": galaxy_state.get("api_key"),
        "gi": galaxy_state.get("gi"),
        "connected": galaxy_state.get("connected", False) and bool(galaxy_state.get("gi")),
        "source": "global" if galaxy_state.get("connected") else None,
        "session": None,
    }


def ensure_connected() -> dict[str, Any]:
    """Helper function to ensure Galaxy connection is established."""
    state = _get_request_connection_state()
    if not state["connected"] or not state["gi"]:
        raise ValueError(
            "Not connected to Galaxy. Authenticate via OAuth or run connect() with your "
            "Galaxy URL and API key. Example: connect(url='https://your-galaxy.org', "
            "api_key='your-key')"
        )
    _assert_version_supported(state)
    return state


def _galaxy_version_report(state: dict[str, Any], *, refresh: bool = False) -> GalaxyVersionReport:
    """What the connected Galaxy says it is, asked once per server and remembered.

    Keyed by the address the connection resolved to, because a version is a property of the
    server and not of the caller, which is how the schema and datatype caches above are
    keyed too. Two sessions on two Galaxies therefore never share an answer; two ways of
    writing one Galaxy's address cost two entries, which is the cheaper mistake to make.
    ``refresh`` re-asks, which is how a server upgraded under a long-running process stops
    being judged on the version it used to report.
    """
    gi: GalaxyInstance = state["gi"]
    # base_url exactly as bioblend holds it, never the url in the state: the state keeps
    # what a caller typed, and bioblend is the one that decided whether that meant https or
    # http and where the trailing slash went. Requests go where base_url says, so that is
    # what an answer belongs to -- and it is used verbatim, because every part of a URL can
    # be something a gateway routes on.
    base_url = getattr(gi, "base_url", None)
    key = base_url if isinstance(base_url, str) else ""
    return lookup_version(key, gi.config.get_version, refresh=refresh)


def _connected_galaxy_version(state: dict[str, Any]) -> GalaxyVersion | None:
    """One connection's server version, or None when it will not say.

    A server we cannot read is an unknown version, and an unknown version refuses nothing:
    the flag exists to spare a caller a round trip that cannot succeed, not to gate a
    server whose answer we failed to get.
    """
    try:
        return _galaxy_version_report(state).version
    except Exception as exc:
        logger.debug("Galaxy version lookup failed for %s: %s", state.get("url"), exc)
        return None


# What the tool currently running declared it needs, if anything. Set by requires_galaxy for
# the length of one call and read by ensure_connected, which is where every tool body gets
# the connection it is about to use.
_active_requirement: ContextVar[tuple[str, str] | None] = ContextVar(
    "galaxy_mcp_active_requirement", default=None
)


def _assert_version_supported(state: dict[str, Any]) -> None:
    """Refuse the running tool when THIS connection's Galaxy is too old for it.

    Checked here rather than once on the way in, because a session can be reconnected to a
    different Galaxy while a call is in flight: a version checked against the server we had
    when the call started is no promise about the server the body is about to write to.
    Every body obtains its connection through ensure_connected, so checking here is checking
    the server the request will actually reach, however many times the body asks and whatever
    happened in between.
    """
    declared = _active_requirement.get()
    if declared is None:
        return
    tool_name, spec = declared
    version = _connected_galaxy_version(state)
    if version is None or satisfies(version, spec):
        return
    want = parse_requirement(spec)
    raise GalaxyVersionError(
        f"{tool_name} needs Galaxy {want.major}.{want.minor} or newer; this server reports "
        f"{version.raw}. Nothing was sent to Galaxy."
    )


def _describe_requirement(fn: Callable[..., Any], spec: str) -> str:
    """Put the declared minimum into the tool's description, after the summary paragraph.

    Generated from the same spec the guard compares, so an agent reading the description
    and the check it will run against cannot disagree. A one-paragraph docstring has
    nothing to come after, so the sentence lands at the end instead.
    """
    doc = inspect.getdoc(fn) or ""
    summary, separator, rest = doc.partition("\n\n")
    sentence = requirement_sentence(spec)
    if not separator:
        return f"{doc}\n\n{sentence}" if doc else sentence
    return f"{summary}\n\n{sentence}\n\n{rest}"


F = TypeVar("F", bound=Callable[..., Any])


def requires_galaxy(spec: str) -> Callable[[F], F]:
    """Declare the oldest Galaxy a tool works on, and refuse anything older before it runs.

    The declaration goes on the function itself rather than on the way in, because the tools
    are reached three ways -- over MCP, through code mode's call_tool, and directly by name
    in process -- and a check on one of those is a check the other two walk around. What the
    wrapper does is announce the requirement for the length of the call; ensure_connected
    does the comparing, against the connection it is handing over. Refusing there still means
    no request is sent, which matters most for the writes: a tool that fails after Galaxy has
    already created something leaves a mess behind.

    A tool that declares a minimum and then never calls ensure_connected would go unchecked;
    tests/test_version_requirements.py holds every gated tool to calling it, before its
    first request and outside any handler that would dress the refusal up as a Galaxy error.
    """
    parse_requirement(spec)

    def decorate(fn: F) -> F:
        record_requirement(fn.__name__, spec)

        @wraps(fn)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            token = _active_requirement.set((fn.__name__, spec))
            try:
                return fn(*args, **kwargs)
            finally:
                _active_requirement.reset(token)

        guarded.__doc__ = _describe_requirement(fn, spec)
        return cast(F, guarded)

    return decorate


def _parse_tag_env(var_name: str) -> set[str] | None:
    raw = os.environ.get(var_name)
    if not raw:
        return None
    tags = {tag.strip() for tag in raw.split(",") if tag.strip()}
    return tags or None


mcp.add_middleware(
    ToolVisibilityMiddleware(
        get_session_state=_get_request_connection_state,
        include_tags=_parse_tag_env("GALAXY_MCP_INCLUDE_TAGS"),
        exclude_tags=_parse_tag_env("GALAXY_MCP_EXCLUDE_TAGS"),
    )
)
mcp.add_middleware(
    ServerSelectionMiddleware(
        connection_names=_connection_names, session_key=_get_current_session_id
    )
)


def _same_galaxy_url(first: str, second: str) -> bool:
    def normalize(value: str) -> tuple[str, str, str]:
        parts = urlsplit(value.strip())
        return (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"))

    return normalize(first) == normalize(second)


class _ConnectRefusedError(ValueError):
    """A connect() refusal this server decided on, safe to show the caller verbatim."""


def _resolve_connect_credentials(
    url: str | None,
    api_key: str | None,
    dotenv: _Dotenv | None = None,
) -> tuple[str | None, str | None]:
    """Fill in connect() arguments from the environment and the .env, where that is safe.

    Over HTTP the caller is not the operator, so the destination has to be one the operator
    configured -- GALAXY_URL or GALAXY_MCP_EXTRA_ALLOWED_URLS, matched exactly -- or
    connect(url=...) would make this server fetch whatever URL it is handed. Over stdio the
    caller is the operator, and any Galaxy is fair game. Either way the configured API key only
    goes to the configured URL, a GALAXY_URL from .env only with the key from that .env (see
    _configured_credentials), and OAuth deployments never lend out the operator's credentials.

    ``dotenv`` is the .env to read, as from _read_dotenv(); the one found at startup by default.
    """
    dotenv = dotenv or startup_dotenv
    configured = _configured_credentials(os.environ, dotenv)
    if remote_caller_possible():
        env_url = normalized_galaxy_url
        if not env_url:
            raise _ConnectRefusedError(
                "The server administrator must configure GALAXY_URL before connecting."
            )
        use_url: str | None = env_url
        if url is not None:
            requested_url = normalize_galaxy_url(url)
            use_url = next(
                (
                    allowed_url
                    for allowed_url in (env_url, *extra_allowed_galaxy_urls)
                    if _same_galaxy_url(requested_url, allowed_url)
                ),
                None,
            )
            if use_url is None:
                raise _ConnectRefusedError("Galaxy URL is not allowed by this server.")
        url_from_dotenv = url is None and startup_credentials.url_from == "dotenv"
        # OAuth never lends out the configured key, so a caller's own key is all there is.
        if auth_provider and not (api_key and url_from_dotenv):
            return use_url, api_key
    else:
        env_url = configured.url
        use_url = url or env_url
        url_from_dotenv = not url and configured.url_from == "dotenv"

    if api_key and url_from_dotenv:
        # A remote caller isn't told where the server's .env lives.
        where = _Dotenv() if remote_caller_possible() else dotenv
        raise _ConnectRefusedError(
            f"{_dotenv_url_only_with_its_key(where)}, not with an api_key passed to "
            "connect(). Pass url as well, or set GALAXY_URL in the environment."
        )
    if api_key:
        return use_url, api_key

    # The allowlist is fixed at startup while the environment and .env can change after it,
    # so the key also has to belong to the GALAXY_URL configured right now.
    use_api_key = None
    if (
        use_url
        and env_url
        and configured.url
        and _same_galaxy_url(use_url, env_url)
        and _same_galaxy_url(use_url, configured.url)
    ):
        use_api_key = configured.api_key
    return use_url, use_api_key


def _connect_failure_summary(e: Exception) -> str:
    """Describe a failed connection without quoting what the remote server sent back."""
    status = getattr(e, "status_code", None)
    response = getattr(e, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    if status is not None:
        return f"HTTP {status}"
    return type(e).__name__


@mcp.tool(tags={"connection", "write", "core"})
def connect(
    url: str | None = None, api_key: str | None = None, name: str | None = None
) -> GalaxyResult:
    """
    Connect to Galaxy server

    Args:
        url: Galaxy server URL (optional, uses GALAXY_URL env var if not provided)
        api_key: Galaxy API key (optional, uses GALAXY_API_KEY env var if not provided)
        name: Keep this as an additional connection under this name, beside the current one,
            instead of replacing it. Use the Galaxy's host ("usegalaxy.eu") or a shorter
            alias. Needs url. Every tool then takes server=<name>, and server="default" for
            the connection made without a name.

    Returns:
        GalaxyResult with connection status and user information in data field
    """
    if name is not None:
        if not is_usable_name(name):
            raise _ConnectRefusedError(
                f"{name!r} is not a usable connection name: use the Galaxy's host or a short "
                f"lowercase alias, and not {DEFAULT_SERVER!r}."
            )
        if not url:
            raise _ConnectRefusedError(
                "A named connection needs the Galaxy's url (and its api_key)."
            )
        if not _connection_names():
            # A name tells this Galaxy apart from the unnamed connection, which calls that name
            # none go to; with nothing beside it there is nothing to tell apart.
            raise _ConnectRefusedError(
                "A named connection sits beside the unnamed one: connect without a name first."
            )
    use_url, use_api_key = _resolve_connect_credentials(url, api_key)
    galaxy_url: str | None = None

    try:
        # Reuse the active connection when no replacement credentials were supplied.
        state = _get_request_connection_state()
        session_id = _get_current_session_id()
        if (
            state["connected"]
            and state["gi"]
            and not url
            and not api_key
            and state.get("source") in {"oauth", "session", "global"}
        ):
            gi: GalaxyInstance = state["gi"]
            user_info = gi.users.get_current_user()
            return GalaxyResult(
                data={
                    "connected": True,
                    "user": user_info,
                    "url": state["url"],
                    "auth": cast(str, state["source"]),
                },
                success=True,
                message=f"Connected to Galaxy at {state['url']} via {state['source']}",
            )

        # Validating here and keeping nothing would report success, then let the next call
        # quietly run against the operator's GALAXY_URL instead.
        if (url or api_key or not state["connected"]) and _untracked_remote_request():
            if state.get("source") == "oauth":
                raise _ConnectRefusedError(
                    f"This client is already signed in through OAuth to {state['url']}; "
                    "call connect() without a URL or API key to use that connection. A "
                    "different Galaxy URL or key cannot be kept for this client, since nothing "
                    "on its HTTP requests ties one call to the next."
                )
            raise _ConnectRefusedError(
                "connect() cannot keep a Galaxy connection for this client: nothing on its "
                "HTTP requests ties one call to the next (it speaks the sessionless 2026-07-28 "
                "MCP protocol, or this server runs stateless HTTP). Sign in through OAuth if "
                "this server offers it, or ask the server operator to set GALAXY_URL and "
                "GALAXY_API_KEY."
            )

        if session_id and not url and not api_key and not state["connected"]:
            # Over stdio the caller is the operator, who needs to know why nothing connected;
            # an HTTP caller isn't told where the server's .env lives.
            if not remote_caller_possible():
                refusal = _configured_credentials(os.environ, _read_dotenv()).refusal
                if refusal:
                    raise _ConnectRefusedError(refusal)
            raise _ConnectRefusedError(
                "No Galaxy connection is available for this MCP session. "
                "It may not have been configured yet, or it may have been evicted from the "
                "session connection cache. Call connect(url='https://your-galaxy.org', "
                "api_key='your-key') again."
            )

        # Use provided parameters or fall back to environment variables
        use_url, use_api_key = _resolve_connect_credentials(url, api_key)

        # Check if we have the necessary credentials
        if not use_url or not use_api_key:
            # The .env may have been written or changed after startup, so read it again
            dotenv = _read_dotenv()
            if dotenv.path:
                use_url, use_api_key = _resolve_connect_credentials(url, api_key, dotenv)

            # If still missing credentials, report error
            if not use_url or not use_api_key:
                configured = _configured_credentials(os.environ, dotenv)
                if not url and not api_key and configured.refusal:
                    raise _ConnectRefusedError(configured.refusal)
                if url and not api_key and (configured.api_key or os.environ.get("GALAXY_API_KEY")):
                    raise _ConnectRefusedError(
                        "The configured GALAXY_API_KEY is only used with the configured "
                        "GALAXY_URL. Pass api_key explicitly to connect to a different server."
                    )
                missing = []
                if not use_url:
                    missing.append("URL")
                if not use_api_key:
                    missing.append("API key")
                missing_str = " and ".join(missing)
                raise _ConnectRefusedError(
                    f"Missing Galaxy {missing_str}. Please provide as arguments, "
                    f"set environment variables, or create a .env file with "
                    f"GALAXY_URL and GALAXY_API_KEY."
                )

        galaxy_url = use_url if use_url.endswith("/") else f"{use_url}/"

        # Create a new Galaxy instance to test connection
        gi = _make_thread_safe(
            GalaxyInstance(url=galaxy_url, key=use_api_key, user_agent=USER_AGENT)
        )

        # Test the connection by fetching user info
        user_info = gi.users.get_current_user()

        if name is not None:
            if not session_id:
                raise _ConnectRefusedError(
                    "A named connection needs an MCP session to be kept in, and this "
                    "request has none."
                )
            _set_named_connection(session_id, name, url=galaxy_url, api_key=use_api_key, gi=gi)
            return GalaxyResult(
                data={
                    "connected": True,
                    "user": user_info,
                    "url": galaxy_url,
                    "auth": "session",
                    "name": name,
                    "servers": _connection_names(),
                },
                success=True,
                message=(
                    f"Connected to Galaxy at {galaxy_url} as {name!r} for the current MCP "
                    f"session. Pass server={name!r} to use it."
                ),
            )

        if session_id:
            _set_session_connection(session_id, url=galaxy_url, api_key=use_api_key, gi=gi)

        return GalaxyResult(
            data={
                "connected": True,
                "user": user_info,
                "url": galaxy_url,
                "auth": "session" if session_id else "global",
            },
            success=True,
            message=(
                f"Connected to Galaxy at {galaxy_url} for the current MCP session"
                if session_id
                else f"Validated global Galaxy connection at {galaxy_url}"
            ),
        )
    except Exception as e:
        session_id = _get_current_session_id()
        if session_id and name is not None:
            # A named connection that failed leaves the others as they were.
            if not isinstance(e, _ConnectRefusedError):
                _clear_named_connection(session_id, name)
        elif session_id:
            _clear_session_connection(session_id)
        if isinstance(e, _ConnectRefusedError):
            raise

        galaxy_url = galaxy_url or use_url or normalized_galaxy_url or "unknown"
        # Over HTTP the response body is whatever the remote host said, and repeating it would
        # hand the caller a read of that host. Over stdio the caller is the operator.
        detail = _connect_failure_summary(e) if remote_caller_possible() else str(e)
        error_msg = f"Failed to connect to Galaxy at {galaxy_url}: {detail}"
        if "401" in detail or "authentication" in detail.lower():
            error_msg += " Check that your API key is valid and has the necessary permissions."
        elif "404" in detail or "not found" in detail.lower():
            error_msg += " Check that the Galaxy URL is correct and accessible."
        elif "connection" in detail.lower() or "timeout" in detail.lower():
            error_msg += " Check your network connection and that the Galaxy server is running."
        else:
            error_msg += " Verify the URL format (should end with /) and API key."

        raise ValueError(error_msg) from (None if remote_caller_possible() else e)


@mcp.tool(tags={"connection", "read", "core"})
def get_galaxy_connections() -> GalaxyResult:
    """
    List the Galaxy servers this session can use, without credentials

    Each entry gives the name to pass as server, the Galaxy's URL, whether calls that name no
    server use it (default), and whether it is connected. The unnamed connection is "default".

    Returns:
        GalaxyResult with data.connections, one entry per Galaxy
    """
    primary = _primary_connection_state()
    # (name, url, connected), the unnamed connection first: it is the default.
    held: list[tuple[str, str | None, bool]] = [
        (DEFAULT_SERVER, primary["url"], bool(primary["connected"] and primary["gi"]))
    ]
    for name, connection in _get_named_connections(_get_current_session_id()).items():
        held.append((name, connection.url, bool(connection.connected and connection.gi)))
    connections = [
        {
            "server": name,
            "url": shown_url(url),
            "default": name == DEFAULT_SERVER,
            "connected": is_connected,
        }
        for name, url, is_connected in held
    ]
    connected = [name for name, _, is_connected in held if is_connected]
    message = (
        f"{len(connected)} of {len(connections)} Galaxy connection(s) connected: "
        f"{', '.join(connected)}"
        if connected
        else "Not connected to any Galaxy. Run connect() with a Galaxy URL and API key."
    )
    return GalaxyResult(
        data={"connections": connections}, success=True, message=message, count=len(connections)
    )


def _word_matches(
    query_lower: str, all_tools: list[dict[str, Any]], found: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The tools whose name, ID and description hold every word of the query between them,
    beyond those already found.

    A phrase need not be a substring of any one field: "count occurrences" finds Count,
    described as "occurrences of each record". Punctuation around a word is ignored. A
    one-word query is left to the substring match, and a one-character word, which nearly
    every tool holds, makes the query find no more.
    """
    words = [w for w in (re.sub(r"^\W+|\W+$", "", word) for word in query_lower.split()) if w]
    if len(words) < 2 or any(len(word) < 2 for word in words):
        return []
    seen = {tool.get("id") for tool in found}
    matches = []
    for tool in all_tools:
        if tool.get("id") in seen:
            continue
        fields = [(tool.get(key) or "").lower() for key in ("name", "id", "description")]
        if all(any(word in field for field in fields) for word in words):
            matches.append(tool)
    return matches


def _tool_family(tool_id: str) -> str:
    """A tool ID without its version: a Tool Shed GUID loses its last segment.

    Galaxy's listing has a row per installed version, and its search answers with versioned
    GUIDs; both are grouped by this.
    """
    return tool_id.rsplit("/", 1)[0] if "/repos/" in tool_id else tool_id


def _short_tool_id(tool_id: str) -> str:
    """The tool's own ID: the segment of a Tool Shed GUID before the version."""
    parts = tool_id.split("/")
    return parts[-2] if "/repos/" in tool_id and len(parts) > 2 else tool_id


def _rank_tools(
    query: str,
    all_tools: list[dict[str, Any]],
    galaxy_ids: list[str] | None,
) -> list[dict[str, Any]]:
    """The tools a search returns, one row per tool, in the order of Galaxy's own search.

    ``all_tools`` is Galaxy's tool listing, a row per installed version. ``galaxy_ids`` is what
    Galaxy's search index answered for the query, best first, as versioned IDs, or None when
    the search failed or found nothing.

    First come the tools whose ID is the query, case ignored: a full versioned ID returns that
    version, a short or unversioned ID the newest. Then Galaxy's answer, each tool once, as the
    listing row whose version is the last of its ``versions``; IDs the listing does not hold are
    dropped. When Galaxy's search failed or found nothing, the listing's own matches take its
    place, in listing order: the query as a substring of a tool's name, ID or description, or
    every word of it held across them.
    """
    query_lower = query.lower().strip()
    newest: dict[str, dict[str, Any]] = {}
    for tool in all_tools:
        tool_id = str(tool.get("id") or "")
        if not tool_id:
            continue
        family = _tool_family(tool_id)
        versions = tool.get("versions") or []
        if family not in newest or (versions and tool.get("version") == versions[-1]):
            newest[family] = tool

    ranked: dict[str, dict[str, Any]] = {}
    if query_lower:
        # A versioned ID names that row; an unversioned one, the newest row with that ID.
        for tool in all_tools:
            tool_id = str(tool.get("id") or "")
            if tool_id and tool_id.lower() == query_lower:
                family = _tool_family(tool_id)
                ranked.setdefault(family, tool if family != tool_id else newest[family])
        for family, tool in newest.items():
            if query_lower in (_short_tool_id(str(tool["id"])).lower(), family.lower()):
                ranked.setdefault(family, tool)

    if galaxy_ids is not None:
        found = [_tool_family(galaxy_id) for galaxy_id in galaxy_ids]
    else:
        listed = [
            tool
            for tool in all_tools
            if query_lower in (tool.get("name") or "").lower()
            or query_lower in (tool.get("id") or "").lower()
            or query_lower in (tool.get("description") or "").lower()
        ]
        listed += _word_matches(query_lower, all_tools, listed)
        found = [_tool_family(str(tool.get("id") or "")) for tool in listed]
    for family in found:
        if family in newest:
            ranked.setdefault(family, newest[family])
    return list(ranked.values())


def _galaxy_tool_search(gi: GalaxyInstance, query: str) -> list[str] | None:
    """The tool IDs Galaxy's own search index returns for a query, best first.

    GET /api/tools?q= searches names, descriptions, help text and EDAM terms; bioblend has
    no wrapper for it. None when the search fails, answers with something other than a list
    of IDs, or finds nothing, and the search then falls back on the listing: Galaxy answers
    an empty list while its search index has not been built yet. An empty query is not sent
    and finds nothing, as in Galaxy.
    """
    if not query.strip():
        return []
    try:
        response = gi.make_get_request(f"{gi.url}/tools", params={"q": query})
        response.raise_for_status()
        found = response.json()
    except Exception as e:
        logger.debug("Galaxy tool search failed for %r: %s", query, e)
        return None
    if not isinstance(found, list) or not all(isinstance(item, str) for item in found):
        return None
    return found or None


@mcp.tool(tags={"tools", "read", "extended"})
def search_tools_by_name(query: str, limit: int = 25, offset: int = 0) -> GalaxyResult:
    """
    Search Galaxy tools by name, ID, description or a phrase describing the task, one row per
    tool, through Galaxy's own search index.

    Takes a tool name ("fastqc"), an ID ("tp_head_tool"), or a few words saying what the
    tool does ("select first lines", "convert xlsx to tabular"). Results come from Galaxy's
    own search index, which also reads help text and EDAM terms, in its order; a tool whose
    ID is the query comes first. Each tool appears once, as its newest
    installed version (or the version a full versioned ID names); the others are in its
    versions. If Galaxy's search fails or finds nothing, the tool listing is matched instead.

    Results are paginated. pagination.total_items is how many tools matched in total;
    pagination.next_offset is where the next page starts (None on the last page).

    RECOMMENDED WORKFLOW:
    1. Use this function to find tools by name/keyword
    2. Review the returned tool IDs and names
    3. Call get_tool_details(tool_id) for full input parameters
    4. Call run_tool() with the correct inputs

    Args:
        query: A tool name or ID, or a few words describing the task.
               Examples: "fastqc", "bwa mem", "sort rows by column", "Cut1"
        limit: Maximum tools to return per page (default 25, max 100). A page is
               also cut short when it would not fit the output budget, so ask for
               what you want and walk pagination.next_offset.
        offset: Skip this many matches (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult with:
        - data: This page of matching tools, as Galaxy's tool index returns them
          (id, name, version, versions, description, panel section, EDAM terms and more)
        - count: Number of tools on this page
        - pagination: Total matches, this window, and the offset for the next page
        - message: Summary of results

    Example:
        >>> search_tools_by_name("fastq")
        GalaxyResult(
            data=[
                {"id": "fastqc", "name": "FastQC", "version": "0.73+galaxy0", ...},
                {"id": "fastq_filter", "name": "Filter FASTQ", ...}
            ],
            count=15,
            message="Found 15 tools matching 'fastq', returning 15"
        )

    NEXT STEPS:
    - To see full tool parameters: get_tool_details(tool_id)
    - To see example inputs: get_tool_run_examples(tool_id)
    - To run a tool: run_tool(history_id, tool_id, inputs)
    - For the next page: search_tools_by_name(query, offset=pagination.next_offset)
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["search_tools_by_name"])
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        all_tools = gi.tools.get_tools()
        matching_tools = _rank_tools(
            query,
            all_tools,
            _galaxy_tool_search(gi, query),
        )

        # Galaxy's tool index has no pagination either, so the window is applied here.
        return _budgeted_page(
            matching_tools,
            limit=limit,
            offset=offset,
            noun="tools",
            build=lambda page, pagination: GalaxyResult(
                data=page,
                success=True,
                message=(
                    f"Found {len(matching_tools)} tools matching '{query}', returning {len(page)}"
                ),
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(format_error("Search tools", e, {"query": query})) from e


@mcp.tool(tags={"tools", "read", "extended"})
def search_tools_by_keywords(keywords: list[str], limit: int = 50, offset: int = 0) -> GalaxyResult:
    """
    Search Galaxy tools by several keywords at once, as Galaxy's own MCP server does.

    Each keyword is searched for on its own, as search_tools_by_name searches a query:
    through Galaxy's search index, which reads names, descriptions, help text and EDAM
    terms. The tools found by any keyword come back once each, those whose name or
    description holds more of the keywords first, otherwise in the order they were found.
    Results are paginated: pagination.total_items is the full match count,
    pagination.next_offset is where the next page starts.

    For one name, ID or phrase, use search_tools_by_name.

    Args:
        keywords (list[str]): Keywords or short phrases describing what you're looking for,
            e.g., ["rna", "alignment"] or ["csv", "convert"].
        limit: Maximum tools to return per page (default 50, max 200). A page is
               also cut short when it would not fit the output budget.
        offset: Skip this many matches (default 0). Pass pagination.next_offset for
            the following page.

    Returns:
        GalaxyResult with this page of tools in data, the page size in count, and the
        total match count in pagination.total_items
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["search_tools_by_keywords"])

    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        all_tools = gi.tools.get_tools()
        found: dict[str, dict[str, Any]] = {}
        for keyword in keywords:
            if not keyword.strip():
                continue
            for tool in _rank_tools(keyword, all_tools, _galaxy_tool_search(gi, keyword)):
                found.setdefault(_tool_family(str(tool["id"])), tool)
        keywords_lower = [k.lower() for k in keywords if k.strip()]

        def held(tool: dict[str, Any]) -> int:
            name = (tool.get("name") or "").lower()
            description = (tool.get("description") or "").lower()
            return sum(kw in name or kw in description for kw in keywords_lower)

        slim_tools = [_slim_tool(tool) for tool in sorted(found.values(), key=lambda t: -held(t))]

        return _budgeted_page(
            slim_tools,
            limit=limit,
            offset=offset,
            noun="tools",
            build=lambda page, pagination: GalaxyResult(
                data=page,
                success=True,
                message=(
                    f"Found {len(slim_tools)} tools matching keywords: "
                    f"{', '.join(keywords)}, returning {len(page)}"
                ),
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(f"Failed to search tools by keywords: {str(e)}") from e


@mcp.tool(tags={"tools", "read", "extended"})
def get_tool_details(
    tool_id: str, io_details: bool = False, tool_version: str | None = None
) -> GalaxyResult:
    """
    Get detailed information about a specific tool including its input parameters.

    RECOMMENDED WORKFLOW:
    1. First find tools using search_tools_by_name() or get_tool_panel()
    2. Call this function with io_details=True to see all input parameters
    3. Use the inputs schema to construct the inputs dict for run_tool()

    Args:
        tool_id: Galaxy tool identifier. Common formats:
                 - Simple: "fastqc", "bwa", "upload1"
                 - Toolshed: "toolshed.g2.bx.psu.edu/repos/devteam/fastqc/fastqc/0.73"
        io_details: Set True to include detailed input/output parameter schemas.
                    Essential for understanding how to call run_tool().
        tool_version: Describe this installed version of the tool rather than the one
                    Galaxy picks for the id. Refused when Galaxy answers with a
                    different version, so the answer is never about another one.

    Returns:
        GalaxyResult with tool info including:
        - id, name, version, description
        - inputs: Parameter definitions (when io_details=True)
        - outputs: Output file definitions

    Example:
        >>> get_tool_details("fastqc", io_details=True)
        GalaxyResult(
            data={
                "id": "fastqc",
                "name": "FastQC",
                "version": "0.73+galaxy0",
                "inputs": [
                    {"name": "input_file", "type": "data", "format": ["fastq"]},
                    {"name": "contaminants", "type": "data", "optional": True}
                ],
                ...
            }
        )

    NEXT STEPS:
    - To see example tool calls: get_tool_run_examples(tool_id)
    - To run the tool: run_tool(history_id, tool_id, inputs)

    ERROR HANDLING:
    - Tool not found: Check tool_id spelling or use search_tools_by_name()
    - Permission denied: Tool may be restricted to certain users
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    context: dict[str, Any] = {"tool_id": tool_id, "io_details": io_details}
    if tool_version is not None:
        context["tool_version"] = tool_version
    try:
        if tool_version is None:
            tool_info = gi.tools.show_tool(tool_id, io_details=io_details)
        else:
            # show_tool sends io_details and link_details and nothing else, and GET
            # /api/tools/{id} reads tool_version out of the query string (v26.1.1
            # api/tools.py show). Same client call underneath, so the request, the
            # retries and the failure wording match show_tool's.
            tool_info = gi.tools._get(
                id=tool_id,
                params={
                    "io_details": io_details,
                    "link_details": False,
                    "tool_version": tool_version,
                },
            )
    except Exception as e:
        raise ValueError(format_error("Get tool details", e, context)) from e

    if tool_version is None:
        return GalaxyResult(
            data=tool_info,
            success=True,
            message=f"Retrieved details for tool '{tool_id}'",
        )

    # Asking for a version is not the same as getting it: the toolbox answers with the
    # newest installed version when the one asked for is missing (v26.1.1
    # tool_util/toolbox/base.py get_tool), as a 200 with no word about it. A caller
    # pinning a version must not be handed another version's parameters as if they
    # were its own, so the mismatch is a refusal rather than a footnote.
    served = tool_info.get("version") if isinstance(tool_info, dict) else None
    if isinstance(served, str) and served != tool_version:
        raise ValueError(
            f"Galaxy described version {served} of tool '{tool_id}' rather than the "
            f"{tool_version} asked for, so that version is not installed on this server. "
            f"Call get_tool_details('{tool_id}') without tool_version to see the version "
            "Galaxy serves for this id."
        )
    return GalaxyResult(
        data=tool_info,
        success=True,
        message=f"Retrieved details for tool '{tool_id}' at version {tool_version}",
    )


@mcp.tool(tags={"tools", "read", "extended"})
def get_tool_run_examples(tool_id: str, tool_version: str | None = None) -> GalaxyResult:
    """
    Return the exact XML test definitions (inputs, outputs, assertions, required files)
    for a Galaxy tool so an LLM can study real, working run configurations.

    Args:
        tool_id: ID of the tool to inspect
        tool_version: Optional version selector (use '*' for all versions)

    Returns:
        GalaxyResult with test cases in data field
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        test_cases = gi.tools.get_tool_tests(tool_id, tool_version=tool_version)
        return GalaxyResult(
            data={
                "tool_id": tool_id,
                "requested_version": tool_version,
                "test_cases": test_cases,
            },
            success=True,
            message=f"Retrieved {len(test_cases)} test cases for tool '{tool_id}'",
            count=len(test_cases),
        )
    except Exception as e:
        context = {"tool_id": tool_id}
        if tool_version:
            context["tool_version"] = tool_version
        raise ValueError(format_error("Get tool run examples", e, context)) from e


@mcp.tool(tags={"tools", "read", "extended"})
def get_tool_input_template(tool_id: str) -> GalaxyResult:
    """Return a ready-to-fill ``inputs`` skeleton for a tool, plus a compact schema.

    Call this before run_tool when you are unsure how to shape ``inputs``. Replace
    placeholders (e.g. ``<dataset_id>``) with real values. Repeats show one
    instance (``name_0|...``); duplicate with ``name_1|...`` to add more. The
    flattened-key convention is ``section|param``, ``cond|selector``,
    ``repeat_0|param``.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    try:
        info = _get_tool_schema(gi, tool_id)
        return GalaxyResult(
            data={
                "tool_id": tool_id,
                "inputs_template": build_input_template(info),
                "parameters": summarize_tool_inputs(info),
            },
            success=True,
            message=(
                f"Built an input template for tool '{tool_id}'. Replace placeholders "
                f"(e.g. <dataset_id>) and pass the result as `inputs` to run_tool."
            ),
        )
    except Exception as e:
        raise ValueError(format_error("Get tool input template", e, {"tool_id": tool_id})) from e


@mcp.tool(tags={"tools", "read", "extended"})
def get_tool_citations(tool_id: str) -> GalaxyResult:
    """
    Get citation information for a specific tool

    Args:
        tool_id: ID of the tool

    Returns:
        GalaxyResult with tool citation information in data field. Each citation is
        Galaxy's {"format": "bibtex", "content": "<bibtex entry>"}, for the tool's
        default version.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # The show payload has no citations; it's here for name/version and so an unknown id
        # 404s -- the citations endpoint answers 200 with an error entry for one.
        tool_info = gi.tools.show_tool(tool_id)
        # Galaxy takes no version here and resolves the default one, as show_tool did, so
        # tool_version below is the version these citations belong to.
        citations = gi.tools.get_citations(tool_id)
        # Anything but a list is not a citations reply -- an unquoted id with a "?" in it lands
        # the request on the show route, say -- and measuring it would count its keys.
        if not isinstance(citations, list):
            raise Exception("the citations reply was not a list")
        # Galaxy writes an error entry only when its toolbox can't resolve the id; a DOI that
        # won't resolve comes back as a placeholder bibtex instead. The show just resolved the
        # same id the same way, so this is a race -- a toolbox reload, or another worker that
        # hasn't loaded the tool -- and the whole answer is missing, not one citation.
        refused = [c for c in citations if isinstance(c, dict) and c.get("format") == "error"]
        if refused:
            # Galaxy's sentence ends in a full stop and format_error adds ". Context:".
            raise Exception(str(refused[0].get("error")).removesuffix("."))

        return GalaxyResult(
            data={
                "tool_name": tool_info.get("name", tool_id),
                "tool_version": tool_info.get("version", "unknown"),
                "citations": citations,
            },
            success=True,
            message=f"Retrieved {len(citations)} citations for tool '{tool_id}'",
            count=len(citations),
        )
    except Exception as e:
        raise ValueError(format_error("Get tool citations", e, {"tool_id": tool_id})) from e


def _reported_tool_version(result: Any) -> str | None:
    """The version that ran, when every job Galaxy returned names the same one.

    POST /api/tools serialises each job with Job.to_dict(view="collection"), and
    tool_version is one of that view's visible keys (v26.1.1 model/__init__.py), so
    the reply says what ran. Asking for a version does not: the toolbox returns the
    newest installed version when the requested one is not there.

    Every job has to say it. One job that names no version, or two that name
    different ones, leaves the submission's provenance unknown -- and so does a
    reply with no jobs in it. There is no partly-known version to report, so the
    answer is None and the caller says nothing.
    """
    if not isinstance(result, dict):
        return None
    jobs = result.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        return None
    versions = set()
    for job in jobs:
        version = job.get("tool_version") if isinstance(job, dict) else None
        if not isinstance(version, str) or not version:
            return None
        versions.add(version)
    if len(versions) == 1:
        return versions.pop()
    return None


@mcp.tool(tags={"tools", "write", "core"})
def run_tool(
    history_id: str, tool_id: str, inputs: dict[str, Any], tool_version: str | None = None
) -> GalaxyResult:
    """
    Run a Galaxy tool on datasets in a history.

    RECOMMENDED WORKFLOW:
    1. Create or select a history: create_history() or get_histories()
    2. Upload data: upload_file() or upload_file_from_url()
    3. Get tool parameters: get_tool_details(tool_id, io_details=True)
    4. Call this function with properly formatted inputs
    5. Monitor job: get_job_details() or check history contents

    Args:
        history_id: Galaxy history ID (a 16-character hex string).
                    Get from create_history() or get_histories().
        tool_id: Tool identifier. Common formats:
                 - Simple built-in: "cat1", "Cut1", "upload1"
                 - Toolshed: "toolshed.g2.bx.psu.edu/repos/iuc/fastqc/fastqc/0.73"
        inputs: Tool input parameters. Dataset inputs use this format:
                {"input_name": {"src": "hda", "id": "dataset_id"}}
                To run the tool once per element of a collection, map it over the
                collection:
                {"input_name": {"batch": true, "values": [{"src": "hdca", "id": "collection_id"}]}}
                To map over the sub-collections of a nested collection instead, add
                "map_over_type" next to "src" and "id", e.g. "map_over_type": "paired"
                for each pair of a list:paired.
                A parameter inside a section, conditional or repeat is one flat key
                joined with "|", e.g. "reference_source|ref_file", not nested objects.
        tool_version: Ask Galaxy for a specific version of the tool rather than
                      whichever one it would pick. It is a request, not a guarantee:
                      Galaxy falls back to an installed version when the one asked
                      for is not there. Omit it and Galaxy chooses, which is the
                      default and almost always what you want. Versions come from
                      get_tool_details(tool_id).

    Returns:
        GalaxyResult with:
        - data.jobs: List of job objects with state and IDs. Each carries the
          tool_version that actually ran, which is the only place the version is
          known -- asking for one does not make it so.
        - data.outputs: List of output datasets created
        - data.output_collections: List of output collections (if any)

    Example - Running FastQC:
        >>> run_tool(
        ...     history_id="abc123def456",
        ...     tool_id="fastqc",
        ...     inputs={"input_file": {"src": "hda", "id": "dataset123"}}
        ... )
        GalaxyResult(
            data={
                "jobs": [{"id": "job789", "state": "queued"}],
                "outputs": [{"id": "output456", "name": "FastQC on data 1"}]
            },
            message="Started tool 'fastqc' in history 'abc123def456'"
        )

    Example - Tool with multiple inputs:
        >>> run_tool(
        ...     history_id="abc123",
        ...     tool_id="bwa_mem",
        ...     inputs={
        ...         "fastq_input|fastq_input1": {"src": "hda", "id": "reads1"},
        ...         "reference_source|ref_file": {"src": "hda", "id": "genome"},
        ...         "analysis_type|analysis_type_selector": "simple"
        ...     }
        ... )

    NEXT STEPS:
    - Check job status: get_job_details(output_dataset_id)
    - A failed job's logs: get_job_logs(job_id)
    - View outputs: get_history_contents(history_id)
    - Download results: download_dataset(output_id)

    ERROR HANDLING:
    - "Tool not found": Verify tool_id with search_tools_by_name()
    - "Invalid input": Check input format with get_tool_details(io_details=True)
    - "Dataset not found": Verify dataset_id exists in the history

    INPUT PREFLIGHT:
    Supplied datasets and collections are checked against the tool's schema before
    submitting. Passing a collection where a parameter takes one dataset is refused
    with the fix, rather than sent on for Galaxy to reject.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    unchecked = _preflight_tool_inputs(gi, tool_id, inputs, tool_version=tool_version)

    try:
        credentials_context = None
        with contextlib.suppress(Exception):
            credentials_context = _get_tool_credentials_context(gi, tool_id)

        used_credentials = credentials_context is not None
        if tool_version is None:
            result = gi.tools.run_tool(
                history_id, tool_id, inputs, credentials_context=credentials_context
            )
        else:
            # bioblend's run_tool has no tool_version, so for that one case the payload
            # it would have built is built here and posted the same way -- its own _post
            # is a one-line call to make_post_request, which is public and is the method
            # the thread-safety wrapper covers. Galaxy reads tool_version out of the
            # payload in services/tools.py _create, so this is the supported route and
            # not a query-string trick. test_the_payload_is_bioblends_plus_the_version
            # captures what bioblend sends and holds these two together.
            payload: dict[str, Any] = {
                "history_id": history_id,
                "tool_id": tool_id,
                "input_format": "legacy",
                "inputs": inputs,
                "tool_version": tool_version,
            }
            if credentials_context is not None:
                payload["credentials_context"] = credentials_context
            result = gi.make_post_request(f"{gi.url}/tools", payload=payload)
        cred_msg = " (with credentials)" if used_credentials else ""
        version_msg = ""
        if tool_version is not None:
            # Only the job knows. Galaxy's toolbox hands back the newest installed
            # version when the requested one is missing, so repeating the request
            # back as if it were the answer is how a caller ends up recording a run
            # at a version that never ran.
            ran = _reported_tool_version(result)
            if ran is None:
                version_msg = f" at an unreported version ({tool_version} requested)"
            elif ran == tool_version:
                version_msg = f" at version {ran}"
            else:
                version_msg = f" at version {ran} (not the {tool_version} requested)"
        unchecked_msg = f" (inputs not pre-checked: {unchecked})" if unchecked else ""
        return GalaxyResult(
            data=result,
            success=True,
            message=(
                f"Started tool '{tool_id}'{version_msg} in history "
                f"'{history_id}'{cred_msg}{unchecked_msg}"
            ),
        )
    except Exception as e:
        if _is_credential_related_error(e):
            raise ValueError(
                _format_run_tool_credential_error(
                    e,
                    history_id=history_id,
                    tool_id=tool_id,
                    used_credentials=used_credentials if "used_credentials" in locals() else False,
                )
            ) from e
        if is_input_related_error(e):
            raise ValueError(
                _format_tool_input_error(
                    e,
                    gi=gi,
                    tool_id=tool_id,
                    history_id=history_id,
                    inputs=inputs,
                    tool_version=tool_version,
                )
            ) from e
        raise ValueError(
            format_error(
                "Run tool", e, {"history_id": history_id, "tool_id": tool_id, "inputs": inputs}
            )
        ) from e


def _slim_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """The four fields an agent needs to pick a tool and then call get_tool_details."""
    return {
        "id": tool.get("id", ""),
        "name": tool.get("name", ""),
        "description": tool.get("description", ""),
        "versions": tool.get("versions", []),
    }


def _is_panel_tool(entry: Any) -> bool:
    """Tool panel entries are sections, labels or tools; only the tools are runnable."""
    if not isinstance(entry, dict) or "elems" in entry:
        return False
    return entry.get("model_class") != "ToolSectionLabel"


def _summarize_panel_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Describe one top-level panel entry without listing the tools inside it.

    Returns None for a divider label, which is neither a section to open nor a
    tool to run.
    """
    if "elems" in entry:
        elems = entry["elems"] if isinstance(entry["elems"], list) else []
        return {
            "id": entry.get("id", ""),
            "name": entry.get("name", ""),
            "type": "section",
            "tool_count": sum(1 for elem in elems if _is_panel_tool(elem)),
        }
    if not _is_panel_tool(entry):
        return None
    return {
        "id": entry.get("id", ""),
        "name": entry.get("name", ""),
        "type": "tool",
        "description": entry.get("description", ""),
    }


@mcp.tool(tags={"tools", "read", "extended"})
def get_tool_panel(
    section_id: str | None = None, limit: int = 100, offset: int = 0
) -> GalaxyResult:
    """
    Browse the Galaxy tool panel (toolbox) one level at a time.

    The whole panel is megabytes on a production server, so it is never returned
    whole. Called with no arguments this lists the top-level entries - each section
    with the number of tools in it, plus any tools that sit outside a section.
    Pass section_id to list the tools in one section.

    Args:
        section_id: Panel section to open, from a previous summary call. Omit to
                    list the sections themselves.
        limit: Maximum entries to return per page (default 100, max 500). A page is
               also cut short when it would not fit the output budget.
        offset: Skip this many entries (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult whose data is
        - without section_id: {"entries": [{id, name, type, tool_count|description}]}
        - with section_id: {"section_id", "section_name", "tools": [{id, name,
          description, versions}]}
        plus count for this page and pagination carrying the total.

    NEXT STEPS:
    - Open a section: get_tool_panel(section_id="fastq_manipulation")
    - Full parameters for one tool: get_tool_details(tool_id)
    - Search across every section instead of browsing: search_tools_by_name(query)
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["get_tool_panel"])
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    # Only the call is wrapped: a "section not found" ValueError raised below should
    # reach the agent as itself, not re-labelled as a Galaxy failure.
    try:
        tool_panel = gi.tools.get_tool_panel()
    except Exception as e:
        raise ValueError(format_error("Get tool panel", e, {"section_id": section_id})) from e

    if section_id is None:
        summaries = [
            summary
            for entry in tool_panel
            if isinstance(entry, dict) and (summary := _summarize_panel_entry(entry)) is not None
        ]
        return _budgeted_page(
            summaries,
            limit=limit,
            offset=offset,
            noun="entries",
            build=lambda page, pagination: GalaxyResult(
                data={"entries": page},
                success=True,
                message=(
                    f"Retrieved {len(page)} of {len(summaries)} tool panel entries; "
                    "pass section_id to list a section's tools"
                ),
                count=len(page),
                pagination=pagination,
            ),
        )

    section = next(
        (
            entry
            for entry in tool_panel
            if isinstance(entry, dict) and entry.get("id") == section_id and "elems" in entry
        ),
        None,
    )
    if section is None:
        raise ValueError(
            f"Tool panel section '{section_id}' not found. "
            "Call get_tool_panel() with no arguments to list the available section ids."
        )

    elems = section["elems"] if isinstance(section["elems"], list) else []
    tools = [_slim_tool(elem) for elem in elems if _is_panel_tool(elem)]
    return _budgeted_page(
        tools,
        limit=limit,
        offset=offset,
        noun="tools",
        build=lambda page, pagination: GalaxyResult(
            data={
                "section_id": section_id,
                "section_name": section.get("name", ""),
                "tools": page,
            },
            success=True,
            message=f"Retrieved {len(page)} of {len(tools)} tools in section '{section_id}'",
            count=len(page),
            pagination=pagination,
        ),
    )


@mcp.tool(tags={"histories", "write", "core"})
def create_history(history_name: str) -> GalaxyResult:
    """
    Create a new history to organize datasets and analyses.

    A history is the primary workspace in Galaxy. Create a new history for each
    distinct project or analysis to keep your work organized.

    RECOMMENDED WORKFLOW:
    1. Create a history with a descriptive name
    2. Upload your input data: upload_file() or upload_file_from_url()
    3. Run tools on the data: run_tool()
    4. View results: get_history_contents()

    Args:
        history_name: Descriptive name for the history.
                      Best practices:
                      - Include project/sample name: "RNA-seq Sample A"
                      - Include date if relevant: "ChIP-seq 2024-01"
                      - Be specific: "BWA alignment of patient_001"

    Returns:
        GalaxyResult with:
        - data.id: The history ID (use this for subsequent operations)
        - data.name: The history name
        - data.create_time: When the history was created

    Example:
        >>> create_history("RNA-seq Analysis - Sample A")
        GalaxyResult(
            data={"id": "abc123def456", "name": "RNA-seq Analysis - Sample A", ...},
            message="Created history 'RNA-seq Analysis - Sample A'"
        )

    NEXT STEPS:
    - Upload data: upload_file(file_path, history_id)
    - Upload from URL: upload_file_from_url(url, history_id)
    - Run a tool: run_tool(history_id, tool_id, inputs)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    history = gi.histories.create_history(history_name)
    return GalaxyResult(
        data=history,
        success=True,
        message=f"Created history '{history_name}'",
    )


@mcp.tool(tags={"histories", "write", "core"})
def update_history(
    history_id: str,
    name: str | None = None,
    annotation: str | None = None,
    tags: list[str] | None = None,
    deleted: bool | None = None,
    published: bool | None = None,
) -> GalaxyResult:
    """
    Update an existing Galaxy history's metadata.

    Any combination of name, annotation, tags, deleted, and published can be updated
    in a single call. Fields left as None are not modified.

    Args:
        history_id: The ID of the history to update. Obtain this from get_histories()
                    or list_history_ids().
        name: New name for the history (optional).
        annotation: New annotation/description text for the history (optional).
        tags: New list of tags for the history (optional). Replaces any existing tags.
        deleted: If True, soft-delete the history; if False, restore a deleted history
                 (optional).
        published: If True, publish the history (make it public); if False, unpublish
                   (optional).

    Returns:
        GalaxyResult with:
        - data: The updated history object, including the new metadata.
        - message: Confirmation message listing which fields were updated.

    Example:
        >>> update_history("abc123def456", name="RNA-seq Analysis - Final")
        GalaxyResult(
            data={"id": "abc123def456", "name": "RNA-seq Analysis - Final", ...},
            message="Updated history abc123def456 (name)"
        )
        >>> update_history("abc123def456", annotation="QC'd and ready", tags=["rnaseq", "final"])
        GalaxyResult(
            data={...},
            message="Updated history abc123def456 (annotation, tags)"
        )

    NEXT STEPS:
    - View updated history: get_history_details(history_id)
    - List all histories: get_histories()
    """
    updates: dict[str, Any] = {
        "name": name,
        "annotation": annotation,
        "tags": tags,
        "deleted": deleted,
        "published": published,
    }
    updates = {k: v for k, v in updates.items() if v is not None}
    if not updates:
        raise ValueError(
            "No fields provided to update. Pass at least one of: "
            "name, annotation, tags, deleted, published."
        )

    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    try:
        updated = gi.histories.update_history(history_id, **updates)
        return GalaxyResult(
            data=updated,
            success=True,
            message=f"Updated history {history_id} ({', '.join(updates.keys())})",
        )
    except Exception as e:
        raise ValueError(format_error("Update history", e)) from e


@mcp.tool(tags={"connection", "read", "core"})
def get_server_info() -> GalaxyResult:
    """
    Get Galaxy server information including version, URL, and configuration details

    Also reports which tools this server is too old to run, in `unsupported_tools`,
    and whether its version could be read at all, in `version_known` -- an empty
    `unsupported_tools` means nothing is ruled out only when `version_known` is true.

    Returns:
        GalaxyResult with server information in data field
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    url = state["url"] or normalized_galaxy_url

    try:
        # Get server configuration info
        config_info = gi.config.get_config()

        # Through the same lookup the version guard reads, never a probe of its own: two
        # probes can reach two answers, and then this reports a set of refusals that will
        # not happen -- or stays quiet about ones that will.
        # Refreshed rather than read: reporting the server is this tool's whole job, so it
        # asks every time, and what it learns is what every later guard compares against.
        report = _galaxy_version_report(state, refresh=True)

        # Build comprehensive server info response
        server_info = {
            "url": url,
            "version": report.payload,
            "version_known": report.version is not None,
            "unsupported_tools": unsupported_tools(report.version),
            "config": {
                "brand": config_info.get("brand", "Galaxy"),
                "logo_url": config_info.get("logo_url"),
                "welcome_url": config_info.get("welcome_url"),
                "support_url": config_info.get("support_url"),
                "citation_url": config_info.get("citation_url"),
                "terms_url": config_info.get("terms_url"),
                "allow_user_creation": config_info.get("allow_user_creation"),
                "allow_user_deletion": config_info.get("allow_user_deletion"),
                "enable_quotas": config_info.get("enable_quotas"),
                "ftp_upload_site": config_info.get("ftp_upload_site"),
                "wiki_url": config_info.get("wiki_url"),
                "screencasts_url": config_info.get("screencasts_url"),
                "library_import_dir": config_info.get("library_import_dir"),
                "user_library_import_dir": config_info.get("user_library_import_dir"),
                "allow_library_path_paste": config_info.get("allow_library_path_paste"),
                "enable_unique_workflow_defaults": config_info.get(
                    "enable_unique_workflow_defaults"
                ),
            },
        }

        return GalaxyResult(
            data=server_info,
            success=True,
            message=f"Retrieved server info for {url}",
        )
    except Exception as e:
        raise ValueError(f"Failed to get server information: {str(e)}") from e


@mcp.tool(tags={"user", "read", "core"})
def get_user() -> GalaxyResult:
    """
    Get current user information

    Returns:
        GalaxyResult with current user details in data field
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        user_info = gi.users.get_current_user()
        return GalaxyResult(
            data=user_info,
            success=True,
            message=f"Retrieved user info for '{user_info.get('username', 'unknown')}'",
        )
    except Exception as e:
        raise ValueError(f"Failed to get user: {str(e)}") from e


@mcp.tool(tags={"histories", "read", "core"})
def get_histories(
    limit: int | None = None, offset: int = 0, name: str | None = None
) -> GalaxyResult:
    """
    Get list of user's histories with optional pagination and filtering.

    Histories are Galaxy's primary organizational unit - each contains datasets,
    collections, and records of analyses. Most operations require a history_id.

    RECOMMENDED WORKFLOW:
    1. Call get_histories() to see existing histories
    2. Either use an existing history_id or create_history() for new work
    3. Upload data or run tools in the selected history

    Args:
        limit: Maximum histories to return. Default None returns all.
               Use with offset for pagination on large history lists.
        offset: Skip this many histories (for pagination). Default 0.
        name: Return only histories with exactly this name. The match is exact and
              case-sensitive, not a substring: name="RNA" does not match
              "RNA-seq analysis".

    Returns:
        GalaxyResult with:
        - data: List of history objects with id, name, update_time, etc.
        - count: Number of histories returned
        - pagination: PaginationInfo when limit is specified

    Example - Get all histories:
        >>> get_histories()
        GalaxyResult(
            data=[
                {"id": "abc123", "name": "RNA-seq Analysis", "update_time": "2024-01-15"},
                {"id": "def456", "name": "ChIP-seq Data", "update_time": "2024-01-10"}
            ],
            count=2
        )

    Example - Paginated with filter:
        >>> get_histories(limit=10, offset=0, name="RNA")
        GalaxyResult(
            data=[...],
            pagination=PaginationInfo(total_items=25, has_next=True, next_offset=10)
        )

    NEXT STEPS:
    - View history contents: get_history_contents(history_id)
    - Get history details: get_history_details(history_id)
    - Create new history: create_history("Analysis Name")
    - Upload data: upload_file(file_path, history_id)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Filter first, then window. bioblend applies `name` client-side, AFTER Galaxy
        # has already cut the window -- `[h for h in histories if h["name"] == name]`
        # at the end of HistoryClient._get_histories -- so a name and a limit in the
        # same call filter a page that was chosen before the filter ran: page one of
        # name="B" over [A, B] came back empty while claiming there was more, and page
        # two counted two matches where one history matched. Fetching the matches and
        # windowing them here is also one request rather than two, because the count
        # this tool has to report was already an unpaged fetch of the same thing.
        matching = gi.histories.get_histories(name=name) or []

        # If pagination is used, describe the window
        if limit is not None:
            # A falsy limit means "no window" to bioblend (`if limit:`), which is why
            # limit=0 has always returned everything; it now says so, reporting the
            # page it actually returned instead of a window nothing could fit in.
            page_size = limit or max(len(matching), 1)
            # The same helper every other listing uses, so one sentence describes a
            # page whichever tool returned it, and the navigation arithmetic cannot
            # disagree from one tool to the next. The numbers are the ones the
            # hand-written block computed, because the page is now a slice of the set
            # it reports a total for.
            page, pagination = _paginate(matching, limit=page_size, offset=offset, noun="histories")

            return GalaxyResult(
                data=page,
                success=True,
                message=f"Retrieved {len(page)} of {len(matching)} histories",
                count=len(page),
                pagination=pagination,
            )
        else:
            # No window to describe, but an offset still skips. bioblend handed this
            # branch's offset to Galaxy and the caller got the rest of the list back,
            # so fetching unpaged has to do the skipping here or the argument stops
            # meaning anything. Still no pagination block, as before. A negative
            # offset is left alone rather than read as "count back from the end",
            # which is what a bare slice would quietly turn it into.
            rest = matching[offset:] if offset > 0 else matching
            return GalaxyResult(
                data=rest,
                success=True,
                message=f"Retrieved {len(rest)} histories",
                count=len(rest),
            )
    except Exception as e:
        raise ValueError(
            f"Failed to get histories: {str(e)}. "
            "Check your connection to Galaxy and that you have "
            "permission to view histories."
        )


@mcp.tool(tags={"histories", "read", "core"})
def list_history_ids(limit: int = 100, offset: int = 0) -> GalaxyResult:
    """
    Get a simplified, paginated list of history IDs and names for easy reference

    Args:
        limit: Maximum histories to return per page (default 100, max 500). A page
               is also cut short when it would not fit the output budget.
        offset: Skip this many histories (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult with a list of {id, name} dictionaries in data, the page size
        in count, and the account's history total in pagination.total_items
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["list_history_ids"])
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Galaxy pages this index server-side, but it returns no total, and this tool
        # has to report one. Asking for the window and then asking again unpaged just
        # to count costs more than the single unpaged fetch it already did, so slice
        # here instead: one call, an exact total, and no window that can disagree
        # with the count taken beside it.
        histories = gi.histories.get_histories()
        simplified = [{"id": h["id"], "name": h.get("name", "Unnamed")} for h in histories or []]
        return _budgeted_page(
            simplified,
            limit=limit,
            offset=offset,
            noun="histories",
            build=lambda page, pagination: GalaxyResult(
                data=page,
                success=True,
                message=(
                    "No histories found"
                    if not simplified
                    else f"Found {len(page)} of {len(simplified)} histories"
                ),
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(f"Failed to list history IDs: {str(e)}") from e


@mcp.tool(tags={"histories", "read", "core"})
def get_history_details(history_id: str) -> GalaxyResult:
    """
    Get history metadata and summary count ONLY - does not return actual datasets

    This function provides quick access to history information without loading all datasets.
    For the actual datasets/contents, use get_history_contents() which supports
    pagination and ordering.

    Args:
        history_id: Galaxy history ID - a hexadecimal hash string identifying the history
                   (a 16-character hex string)

    Returns:
        GalaxyResult with history metadata and contents summary in data field

        To get actual datasets: Use get_history_contents(history_id, limit=N,
                                         order="create_time-dsc")
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        logger.info(f"Getting details for history ID: {history_id}")

        # Get history details
        history_info = gi.histories.show_history(history_id, contents=False)
        logger.info(f"Successfully retrieved history info: {history_info.get('name', 'Unknown')}")

        # Get total count by calling without limit
        all_contents = gi.histories.show_history(history_id, contents=True)
        total_items = len(all_contents) if all_contents else 0

        return GalaxyResult(
            data={
                "history": history_info,
                "contents_summary": {
                    "total_items": total_items,
                    "note": "This is just a count. To get actual datasets, use "
                    "get_history_contents(history_id, limit=25, order='create_time-dsc') "
                    "for newest datasets first.",
                },
            },
            success=True,
            message=f"Retrieved details for history '{history_info.get('name', history_id)}'",
            count=total_items,
        )
    except Exception as e:
        logger.error(f"Failed to get history details for ID '{history_id}': {str(e)}")
        # The tool's own sentence, kept because it says something the generic hint cannot:
        # which id was not found, and that this argument is a string rather than a history
        # object -- passing the repr of one is the mistake that brings people here.
        if _is_not_found(e):
            raise ValueError(
                f"History ID '{history_id}' not found. Make sure to pass a valid history ID string."
            ) from e
        raise ValueError(format_error("Get history details", e, {"history_id": history_id})) from e


# The orders get_history_contents takes: each key Galaxy sorts the contents of one history
# by, ascending or descending (managers/history_contents.py, parse_order_by), less
# history_id, which is the same for every row here. Galaxy's own parser reads a bare key as
# descending, so the direction is always spelled out.
ContentsOrder = Literal[
    "hid-asc",
    "hid-dsc",
    "create_time-asc",
    "create_time-dsc",
    "update_time-asc",
    "update_time-dsc",
    "name-asc",
    "name-dsc",
    "extension-asc",
    "extension-dsc",
    "size-asc",
    "size-dsc",
]
CONTENTS_ORDERS: tuple[str, ...] = typing.get_args(ContentsOrder)

# Galaxy's contents index with the matching count beside the page.
_CONTENTS_WITH_STATS = "application/vnd.galaxy.history.contents.stats+json"


def _content_row(item: Any) -> Any:
    """A history item as a caller reads it: what Galaxy sent, less ``dataset_id``.

    ``id`` is what every dataset-taking tool accepts. ``dataset_id`` names a different
    object -- the Dataset under the history item -- in the same encoded id space, so passed
    where ``id`` belongs it resolves rather than failing, to an unrelated item in an
    unrelated history. No tool here takes it.

    ``history_content_type`` is filled in when Galaxy did not say, so a dataset can be told
    from a collection whichever serializer answered.
    """
    if not isinstance(item, dict):
        return item
    row = {key: value for key, value in item.items() if key != "dataset_id"}
    if "history_content_type" not in row:
        is_collection = row.get("collection_type") or row.get("type") == "collection"
        row["history_content_type"] = "dataset_collection" if is_collection else "dataset"
    return row


@mcp.tool(tags={"histories", "read", "core"})
def get_history_contents(
    history_id: str,
    limit: int = 100,
    offset: int = 0,
    deleted: bool = False,
    visible: bool = True,
    order: ContentsOrder = "hid-asc",
) -> GalaxyResult:
    """
    Get paginated contents (datasets and collections) from a specific history with ordering support

    Args:
        history_id: Galaxy history ID - a hexadecimal hash string identifying the history
                   (a 16-character hex string)
        limit: Maximum number of items to return per page (default: 100). A page too large
               for the output budget is cut short; pagination says where the next one starts.
        offset: Number of items to skip from the beginning (default: 0, for pagination)
        deleted: Include deleted datasets in results (default: False)
        visible: Include only visible datasets (default: True, set False to include hidden)
        order: Sort order for results: hid, create_time, update_time, name, extension
              or size, followed by '-asc' or '-dsc'. 'hid-asc' (default) is oldest
              first.

    Returns:
        GalaxyResult with paginated dataset/collection list in data field and pagination metadata.
        Each item includes a 'history_content_type' field: 'dataset' or 'dataset_collection'.
        An item's 'id' is what dataset-taking tools accept.
    """
    # Like every other listing here: limit=0 asked for a page of nothing and got a walk
    # that reported more to come and never advanced, and a negative offset is a window
    # nothing can describe.
    _validate_pagination(limit, offset)
    if order not in CONTENTS_ORDERS:
        raise ValueError(f"order must be one of {', '.join(CONTENTS_ORDERS)} (got {order!r})")
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        logger.info(
            f"Getting contents for history ID: {history_id} "
            f"(limit={limit}, offset={offset}, order={order})"
        )
        # Galaxy filters, sorts and windows, and counts what matched in the same request,
        # so a history of thousands is read a page at a time and the total is still real.
        # v=dev is the index that honours all of it; the filters are ORM filters, which
        # the stats media type requires (api/history_contents.py).
        filters = []
        if not deleted:
            filters.append(("deleted", "False"))
        if visible:
            filters.append(("visible", "True"))
        params: dict[str, Any] = {
            "v": "dev",
            "limit": limit,
            "offset": offset,
            # Galaxy sorts by exactly the keys it is given (build_order_by splits on
            # commas), so a sort on a key many rows share, like name, needs hid behind
            # it or the same item can land on two pages.
            "order": order if order.startswith("hid-") else f"{order},hid-asc",
            "q": [field for field, _ in filters],
            "qv": [value for _, value in filters],
        }
        # make_get_request sends bioblend's own headers and takes no others, so the
        # request goes out with a copy of them, read under the lock that guards them.
        with _gi_lock:
            headers = {**gi.json_headers, "Accept": _CONTENTS_WITH_STATS}
        # The request carries the API key, so a redirect is refused rather than followed:
        # the key must never travel to wherever a Location header points.
        response = requests.get(
            f"{gi.url}/histories/{history_id}/contents",
            params=params,
            headers=headers,
            timeout=gi.timeout,
            verify=gi.verify,
            allow_redirects=False,
        )
        if 300 <= response.status_code < 400:
            raise ValueError(
                f"Galaxy answered the contents request with HTTP {response.status_code} "
                "(redirects are not followed)"
            )
        response.raise_for_status()
        body = response.json()
        window = [_content_row(item) for item in body.get("contents") or []]
        total = (body.get("stats") or {}).get("total_matches", offset + len(window))
        logger.info(f"Retrieved {len(window)} of {total} items (offset {offset})")

        return _budgeted_window(
            window,
            total_items=total,
            limit=limit,
            offset=offset,
            noun="items",
            build=lambda page, pagination: GalaxyResult(
                data={"history_id": history_id, "contents": page},
                success=True,
                message=f"Retrieved {len(page)} items from history",
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        logger.error(f"Failed to get history contents for ID '{history_id}': {str(e)}")
        if _is_not_found(e):
            raise ValueError(
                f"History ID '{history_id}' not found. Make sure to pass a valid history ID string."
            ) from e
        raise ValueError(format_error("Get history contents", e, {"history_id": history_id})) from e


def _job_details_failed(dataset_id: str, error: Exception) -> str:
    """What to tell the caller when the job behind a dataset could not be read.

    Every failure here is described from the exception that actually failed, never from a
    ValueError quoting one: a sentence wrapping another carries no status, and the text
    left over for the fallback search has a dataset id in it -- which is how the id
    `401aaaaaaaaaaaaa` came to be reported as a rejected API key.

    A 404 keeps the tool's own sentence, because a 404 from the jobs API is as likely to be
    a permission problem as a missing dataset, and the generic hint would send the caller
    looking for the wrong one. Any other status goes through format_error, which reads it
    off this exception like the rest of the server.

    A failure carrying no status field of either spelling never reached HTTP at all --
    bioblend and requests both always carry one -- so it is one of ours: a dataset record
    that is not a mapping, a key that is not there. There is no status to diagnose and none
    is claimed.
    """
    if _is_not_found(error):
        return (
            f"Dataset ID '{dataset_id}' not found or job not accessible. "
            "Make sure the dataset exists and you have permission to view it."
        )
    if _http_status(error) is _NO_STATUS_FIELD:
        return f"Failed to get job information for dataset '{dataset_id}': {error}"
    return format_error("Get job details", error, {"dataset_id": dataset_id})


def _job_lookup_failed(job_id: str, error: Exception, action: str = "Get job details") -> str:
    """What to tell the caller when a job asked for by its own id could not be read.

    A 400 is answered the same way as a 404. Galaxy refuses an id it cannot decode with a
    400 rather than looking anything up, and a caller holding a job id -- an agent asking
    whether a run it started still exists -- gets the same answer either way: there is no
    job by that id to read. Both surfaces report it as not found so that caller can act
    on one kind of failure rather than two.

    Everything else reads as `_job_details_failed` does: a status goes through
    format_error under ``action`` -- the one place the two reads by id word a failure
    differently -- and a failure carrying no status field never reached HTTP at all.
    """
    if _http_status(error) in (400, 404):
        return (
            f"Job ID '{job_id}' not found or not accessible. "
            "Make sure the job exists and you have permission to view it."
        )
    if _http_status(error) is _NO_STATUS_FIELD:
        return f"Failed to get job information for job '{job_id}': {error}"
    return format_error(action, error, {"job_id": job_id})


# The log fields Galaxy adds to a job read with ?full=true, in the order they are answered.
_JOB_LOG_FIELDS = ("tool_stdout", "tool_stderr", "job_stdout", "job_stderr", "stdout", "stderr")
# get_job_logs' default budget per field, in UTF-8 bytes.
JOB_LOG_BYTES = 4096
# A lone surrogate, which json.loads lets through from a "\ud800" escape and which str.encode
# refuses. The other surface's TextEncoder writes U+FFFD for one, so the same is done here.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _log_ends(text: str, budget: int) -> str:
    """Both ends of a log, cut on line boundaries, with a line saying what was left out.

    The cause of a failure is usually at the end and the context at the start, and a
    one-ended read loses one of them. Measured in UTF-8 bytes: ``budget`` is the most of
    the field's own bytes kept (the omitted line is not charged against it), and 0 means
    uncut. Each half is cut back to its last (or forward to its first) newline; a half with
    no newline is cut on a character boundary instead, never inside a multi-byte character,
    which is what lets both decodes below be strict. The TypeScript op's ``logEnds`` is
    this function byte for byte, so change both.
    """
    if budget == 0:
        return text
    data = _LONE_SURROGATE.sub("\ufffd", text).encode("utf-8")
    if len(data) <= budget:
        return text
    half = budget // 2
    front = data[:half]
    cut = front.rfind(b"\n")
    if cut >= 0:
        head = front[:cut]
    else:
        # The byte after the cut is a continuation byte only if the cut is inside a
        # character; walk back to that character's lead byte and leave it out.
        end = half
        while end > 0 and (data[end] & 0xC0) == 0x80:
            end -= 1
        head = data[:end]
    back = data[len(data) - half :]
    newline = back.find(b"\n")
    if newline >= 0:
        tail = back[newline + 1 :]
    else:
        start = len(data) - half
        while start < len(data) and (data[start] & 0xC0) == 0x80:
            start += 1
        tail = data[start:]
    dropped = len(data) - len(head) - len(tail)
    return (
        f"{head.decode('utf-8')}\n"
        f"[... {dropped} of {len(data)} bytes omitted ...]\n"
        f"{tail.decode('utf-8')}"
    )


_ENCODED_ID_HEX = re.compile(r"[0-9a-fA-F]+")


def _is_encoded_id(value: str) -> bool:
    """Whether ``value`` has the shape of a Galaxy encoded id: hex digits and nothing else.

    Galaxy refuses anything else with a 400 before it looks anything up, which the reads
    by id already report as not found -- so the check changes no answer. What it changes
    is the request. An id travels as one path segment, and requests (like the fetch API
    on the other surface) renormalizes a value such as ``.`` or ``../histories`` into a
    different path, ``/api/jobs/`` or ``/api/histories``, which answers 200 with a list
    that is then not the record asked for. Refused here, nothing of the kind is sent. The
    TypeScript ops check the same shape, so both surfaces refuse the same strings.
    """
    return _ENCODED_ID_HEX.fullmatch(value) is not None


def _not_a_galaxy_id(noun: str, value: str, listing: str) -> str:
    """The refusal for an id that cannot be one. Quoted by the TypeScript ops; change both."""
    return (
        f"{noun} ID '{value}' not found: that is not a Galaxy id. Galaxy's ids are hex "
        f"strings, as {listing} reports them. Nothing was sent to Galaxy."
    )


def _is_this_record(payload: Any, record_id: str) -> bool:
    """Whether a 200 answered for the record asked for, and not merely with a 200.

    Galaxy writes its ids in lowercase hex and decodes either case, so a caller's uppercase
    spelling of the same id is the same record.
    """
    if not isinstance(payload, dict):
        return False
    answered = payload.get("id")
    return isinstance(answered, str) and answered.lower() == record_id.lower()


def _not_that_record(noun: str, value: str) -> str:
    """The refusal of a 200 whose body is not the record asked for. Quoted by the TypeScript ops."""
    return (
        f"Galaxy answered the read of {noun} '{value}' with something that is not that "
        f"{noun}'s record (no matching id), so it was not returned."
    )


@mcp.tool(tags={"jobs", "read", "core"})
def get_job_details(
    dataset_id: str | None = None,
    history_id: str | None = None,
    job_id: str | None = None,
) -> GalaxyResult:
    """
    Get a job's record, by its own id or by a dataset it created.

    The record carries the job's state, exit code, tool id and version, create and update
    times, params, inputs and outputs. It does not carry the job's stdout or stderr: a
    failed job's logs are one get_job_logs call away. Exactly one of dataset_id and job_id
    is required.

    Args:
        dataset_id: Galaxy dataset ID whose creating job to look up - a hexadecimal hash
                   string (a 16-character hex string). Give this or job_id, not both
        history_id: Galaxy history ID containing the dataset - optional for performance optimization
                   (a 16-character hex string); only used with dataset_id
        job_id: Galaxy job ID to look up directly (a 16-character hex string). Give this or
               dataset_id, not both

    Returns:
        GalaxyResult with job metadata, tool information, dataset ID, and job ID in data field
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    base_url = state["url"] or normalized_galaxy_url or ""
    api_key = state["api_key"]
    if not base_url or not api_key:
        raise ValueError("Galaxy connection is missing URL or API key information.")

    # Refused before anything is asked of Galaxy, so neither sentence carries a status.
    if dataset_id and job_id:
        raise ValueError(
            "get_job_details takes a dataset_id or a job_id, not both "
            f"(got dataset_id '{dataset_id}' and job_id '{job_id}')."
        )
    if not dataset_id and not job_id:
        raise ValueError("get_job_details needs a dataset_id or a job_id; neither was given.")

    headers = {"x-api-key": api_key}

    if job_id:
        if not _is_encoded_id(job_id):
            raise ValueError(_not_a_galaxy_id("Job", job_id, "list_jobs()"))
        url = f"{base_url}api/jobs/{job_id}"
        try:
            response = requests.get(url, headers=headers, timeout=30, allow_redirects=False)
            response.raise_for_status()
            job_info = response.json()
        except Exception as e:
            raise ValueError(_job_lookup_failed(job_id, e)) from e
        # A 200 is not the answer; a 200 for this job is. The caller holding the id is
        # asking whether that job exists, and a reply about anything else -- a listing, a
        # redirect's target -- must not be handed back as it.
        if not _is_this_record(job_info, job_id):
            raise ValueError(_not_that_record("job", job_id))
        return GalaxyResult(
            data={"job": job_info, "dataset_id": None, "job_id": job_id},
            success=True,
            message=f"Retrieved job details for job '{job_id}'",
        )

    assert dataset_id is not None  # one of the two, as refused above

    # Two lookups and a read, each answering for its own failure while that failure is
    # still in hand. One handler around all three could only see whatever the first one
    # wrapped, and a wrapper carries no status.
    provenance_error: Exception | None = None
    if history_id:
        try:
            provenance = gi.histories.show_dataset_provenance(
                history_id=history_id, dataset_id=dataset_id
            )

            # Extract job ID from provenance
            job_id = provenance.get("job_id")
        except Exception as exc:
            provenance_error = exc

    if not job_id:
        # If provenance fails, try getting dataset details which might contain job info
        try:
            dataset_details = gi.datasets.show_dataset(dataset_id)
            job_id = dataset_details.get("creating_job")
        except Exception as dataset_error:
            # The provenance failure when there was one -- that is the lookup the caller
            # asked for. Either way it is the original exception, not a paraphrase of it.
            source = provenance_error or dataset_error
            raise ValueError(_job_details_failed(dataset_id, source)) from source

    if not job_id:
        if provenance_error is not None:
            # The fallback answered, and answered that it knows of no job. That says nothing
            # about why provenance failed, and provenance is the lookup the caller asked
            # for -- so the failure still in hand is the one to report. Telling them the
            # dataset was not made by a job would bury a 500, a permission problem or a
            # request that never completed under a sentence about something else.
            raise ValueError(
                _job_details_failed(dataset_id, provenance_error)
            ) from provenance_error
        # The dataset is there and nothing says a job made it. Nothing failed over HTTP, so
        # there is no status here to read and none is guessed at from the text.
        raise ValueError(
            f"No job information found for dataset '{dataset_id}'. "
            "The dataset may not have been created by a job."
        )

    # Get job details using the Galaxy API directly
    # (Bioblend doesn't have a direct method for this)
    url = f"{base_url}api/jobs/{job_id}"
    try:
        response = requests.get(url, headers=headers, timeout=30, allow_redirects=False)
        response.raise_for_status()
        job_info = response.json()
    except Exception as e:
        raise ValueError(_job_details_failed(dataset_id, e)) from e

    return GalaxyResult(
        data={"job": job_info, "dataset_id": dataset_id, "job_id": job_id},
        success=True,
        message=f"Retrieved job details for dataset '{dataset_id}'",
    )


@mcp.tool(tags={"jobs", "read", "core"})
def get_job_logs(job_id: str, log_bytes: int = JOB_LOG_BYTES) -> GalaxyResult:
    """
    Read a job's logs: the stdout and stderr Galaxy keeps for it, each cut to a byte budget.

    One GET /api/jobs/{job_id}?full=true, answered with only the six log fields the full
    record adds -- tool_stdout, tool_stderr, job_stdout, job_stderr, stdout, stderr -- and
    nothing the plain get_job_details read already has. The four tool_* and job_* fields are
    null until the job has written them, and are then left out rather than returned empty;
    stdout and stderr are the older combined form of those pairs, which Galaxy always answers
    as a string, so a job that has not run reads as an empty stdout and stderr, and on a
    current Galaxy the same text can appear under two names. A log longer than log_bytes
    keeps its first and last half, cut on line boundaries, with one line in the middle saying
    how many of how many bytes were omitted, so a cut field carries at most log_bytes of the
    log plus that line; the cause of a failure is usually at the end and the context at the
    start, and a one-ended read loses one of them.

    Args:
        job_id: Galaxy job ID (a 16-character hex string), as run_tool, list_jobs or
               get_job_details report it
        log_bytes: Budget per log field in UTF-8 bytes (default 4096). 0 returns every log
                  uncut, however long; a negative value is refused
    Returns:
        GalaxyResult with the present log fields in data, keyed by their Galaxy names
    """
    state = ensure_connected()
    base_url = state["url"] or normalized_galaxy_url or ""
    api_key = state["api_key"]
    if not base_url or not api_key:
        raise ValueError("Galaxy connection is missing URL or API key information.")

    # Refused before anything is sent, and worded whole, as the other reads by id do.
    if log_bytes < 0:
        raise ValueError(f"log_bytes must be 0 or greater (got {log_bytes})")
    if not _is_encoded_id(job_id):
        raise ValueError(_not_a_galaxy_id("Job", job_id, "list_jobs()"))

    url = f"{base_url}api/jobs/{job_id}"
    try:
        response = requests.get(
            url,
            headers={"x-api-key": api_key},
            params={"full": "true"},
            timeout=30,
            allow_redirects=False,
        )
        response.raise_for_status()
        job_info = response.json()
    except Exception as e:
        raise ValueError(_job_lookup_failed(job_id, e, action="Get job logs")) from e
    # The same check get_job_details makes: a 200 for this job, not merely a 200, and the
    # clamp never runs over a body that is not this job's.
    if not _is_this_record(job_info, job_id):
        raise ValueError(_not_that_record("job", job_id))

    # Only a string is a log. A missing key, a null (what Galaxy serialises for the tool_*
    # and job_* fields before the job has run) or anything else is left out, never answered
    # as "" -- an empty string is kept, because that is Galaxy saying the stream was empty,
    # and stdout and stderr are always a string over there, empty before the job has run.
    logs = {
        field: _log_ends(job_info[field], log_bytes)
        for field in _JOB_LOG_FIELDS
        if isinstance(job_info.get(field), str)
    }
    return GalaxyResult(data=logs, success=True, message=f"Retrieved job logs for job '{job_id}'")


# Appended to a 400 from the job index. Quoted by the TypeScript op, so change both.
_LIST_JOBS_BAD_FILTER = (
    "Galaxy could not read one of the filters: history_id has to be an encoded id, the "
    "dates ISO 8601, and state, order_by and view values Galaxy knows. A well-formed id of "
    "a history that does not exist is not refused this way -- it answers with an empty page"
)


@mcp.tool(tags={"jobs", "read", "extended"})
def list_jobs(
    history_id: str | None = None,
    state: str | None = None,
    date_range_min: str | None = None,
    date_range_max: str | None = None,
    order_by: str = "update_time",
    view: str = "collection",
    limit: int = 100,
    offset: int = 0,
) -> GalaxyResult:
    """List jobs, optionally narrowed to one history, one state and a time window.

    What an agent reconciling its own record of a history against Galaxy reads: the
    jobs updated since a time, in one history, newest first, a page at a time. Galaxy
    windows this index itself and reports no total, so the answer carries a count and
    no pagination block: a page shorter than limit is the last one, and the next page
    starts at offset + limit.

    Galaxy filters this index by history_id without looking the history up, so a
    well-formed id of a history that does not exist answers with an empty page -- the
    same answer as a history with no jobs, not a 404. A reconcile that has to tell the
    two apart confirms the history with get_history_details first. A history the user
    cannot read is refused with a 403, and an id Galaxy cannot decode with a 400.

    Args:
        history_id: Only jobs in this history (an encoded history id). Leave it unset
                   for jobs from any history the user can see. The id of a history
                   that does not exist is not an error here: it answers with an empty
                   page.
        state: Only jobs in this state -- 'new', 'queued', 'running', 'ok', 'error',
              'paused', 'deleted' and the rest of Galaxy's job states. A
              comma-separated list matches any of them.
        date_range_min: Only jobs updated at or after this time, as an ISO 8601 date or
                       datetime such as '2026-01-01' or '2026-01-01T12:00:00'.
        date_range_max: Only jobs updated at or before this time, in the same format.
        order_by: Sort by 'update_time' (default) or 'create_time', newest first.
        view: 'collection' (default) returns one small summary per job -- id, state,
             tool_id, exit_code, create_time, update_time -- which is what a listing
             wants. 'admin_job_list' adds runner and handler detail and needs an
             admin key.
        limit: Most jobs to return in one page (default 100). Galaxy puts no upper
              cap on this, so this tool does not either; keep it to what fits the
              output budget.
        offset: Skip this many jobs (default 0). Page by raising it by limit until a
               page comes back shorter than limit.

    Returns:
        GalaxyResult with the job summaries in data and their number in count.
        pagination is None because the index reports no total.

    NEXT STEPS:
    - One job's parameters and outputs: get_job_details(dataset_id)
    - A failed job's logs: get_job_logs(job_id)
    - The datasets those jobs made: get_history_contents(history_id)
    """
    conn = ensure_connected()
    gi: GalaxyInstance = conn["gi"]
    _validate_pagination(limit, offset)

    # The window is always sent; a filter only when it says something, which is how
    # bioblend's get_jobs builds the same request -- a blank history_id sent as "" would
    # reach Galaxy's encoded-id validator and fail the listing over a value nobody meant.
    # Same client call as get_jobs underneath, so the request, retries and failure
    # wording are bioblend's; this takes the direct route because get_jobs has no view.
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if history_id:
        params["history_id"] = history_id
    if state:
        params["state"] = state
    if date_range_min:
        params["date_range_min"] = date_range_min
    if date_range_max:
        params["date_range_max"] = date_range_max
    params["order_by"] = order_by
    params["view"] = view

    try:
        jobs = gi.jobs._get(params=params)
        _refuse_error_body("List jobs", jobs)
        return GalaxyResult(
            data=jobs,
            success=True,
            message=f"Retrieved {len(jobs)} jobs",
            count=len(jobs),
        )
    except ValueError:
        # Already the refusal above, which says more than the wrapper below would.
        raise
    except Exception as e:
        base = format_error("List jobs", e, {"history_id": history_id})
        # The hint table has no 400 row, and this index's 400 is one of the filters Galaxy
        # could not read -- most often a history_id that is not an encoded id. Said here so
        # a caller does not take it for the missing-history answer, which is an empty page.
        if _http_status(e) == 400:
            raise ValueError(f"{base}. {_LIST_JOBS_BAD_FILTER}") from e
        raise ValueError(base) from e


@mcp.tool(tags={"datasets", "read", "core"})
def get_dataset_details(
    dataset_id: str, include_preview: bool = True, preview_lines: int = 10
) -> GalaxyResult:
    """
    Get detailed information about a specific dataset, optionally including a content preview

    Args:
        dataset_id: Galaxy dataset ID - a hexadecimal hash string identifying the dataset
                   (a 16-character hex string)
        include_preview: Whether to include a preview of the dataset content showing first N lines
                        (default: True, only works for datasets in 'ok' state)
        preview_lines: Number of lines to include in the content preview (default: 10)

    Returns:
        GalaxyResult with dataset metadata (name, size, state, extension) and optional
        content preview in data field.

        data.preview is Galaxy's own text peek -- up to about 1 MB of text read from
        the start of the dataset, never the dataset itself -- sliced to preview_lines
        lines. It carries:
        - lines: those lines, or None when Galaxy has no text preview for the
          datatype (it previews text datatypes only)
        - preview_lines: how many lines that came to
        - truncated: our line slice dropped some of the text Galaxy sent
        - content_truncated_by_galaxy: Galaxy's own truncated flag, verbatim. Galaxy
          sets it from the stored byte size while reading up to 1,000,000 decoded
          characters, and those two disagree in both directions: compressed text can
          be clipped with the flag false, and uncompressed multibyte text can come
          back whole with the flag true. Read it as what Galaxy said, not as a
          statement about how much of the dataset this is.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Get dataset details using bioblend
        dataset_info = gi.datasets.show_dataset(dataset_id)

        result_data: dict[str, Any] = {"dataset": dataset_info, "dataset_id": dataset_id}

        # Add content preview if requested and dataset is in 'ok' state
        if include_preview and dataset_info.get("state") == "ok":
            try:
                # Galaxy's own preview route, which reads about a megabyte of text
                # (hda_manager.text_data_truncated, MAX_PEEK_SIZE) rather than the
                # dataset. Ten lines used to cost a download of the whole file.
                # bioblend has no wrapper for it, and make_get_request is the public
                # method the thread-safety wrapper covers, so the request goes out
                # that way rather than through the client's private _get.
                response = gi.make_get_request(
                    f"{gi.url}/datasets/{dataset_id}/get_content_as_text"
                )
                response.raise_for_status()
                body = response.json()
                content_str = body.get("item_data")
                # Galaxy's flag, passed through as it stands and described as no more
                # than that. It comes from the stored byte size while the read takes up
                # to 1,000,000 decoded characters through a decompressing reader
                # (managers/hdas.py text_data_truncated), so the two disagree both
                # ways: bgzipped text can be clipped with the flag false, and
                # uncompressed multibyte text can be complete with it true. Nothing
                # here can tell which, so nothing here says what the peek covers.
                cut_by_galaxy = bool(body.get("truncated"))

                if content_str is None:
                    # text_data returns nothing for a datatype that is not text, and
                    # for a file that is not where Galaxy expects it.
                    result_data["preview"] = {
                        "lines": None,
                        "error": "No text preview: Galaxy previews text datatypes only",
                        "content_truncated_by_galaxy": cut_by_galaxy,
                    }
                else:
                    lines = content_str.split("\n")
                    preview = "\n".join(lines[:preview_lines])

                    # No total_lines: it only ever meant something while the whole
                    # file was downloaded, and counting the lines of a peek reads as a
                    # count of the dataset.
                    result_data["preview"] = {
                        "lines": preview,
                        "preview_lines": min(preview_lines, len(lines)),
                        "truncated": len(lines) > preview_lines,
                        "content_truncated_by_galaxy": cut_by_galaxy,
                    }

            except Exception as preview_error:
                logger.warning(f"Could not get preview for dataset {dataset_id}: {preview_error}")
                result_data["preview"] = {
                    "error": f"Preview unavailable: {str(preview_error)}",
                    "lines": None,
                }

        return GalaxyResult(
            data=result_data,
            success=True,
            message=f"Retrieved details for dataset '{dataset_info.get('name', dataset_id)}'",
        )

    except Exception as e:
        # If show_dataset failed, check if this might be a collection ID
        # by attempting to retrieve it as a collection
        try:
            collection_info = gi.dataset_collections.show_dataset_collection(
                dataset_id, instance_type="history"
            )
            # If we successfully retrieved it as a collection, that's the issue
            raise ValueError(
                f"The ID '{dataset_id}' is a dataset collection, not a dataset. "
                f"Collection name: '{collection_info.get('name', 'Unknown')}'. "
                "Use get_collection_details(collection_id) to inspect dataset "
                "collections and their members."
            ) from e
        except ValueError:
            # Re-raise the ValueError we just created above
            raise
        except Exception:
            # Not a collection either (show_dataset_collection failed),
            # so fall through to re-raise the original dataset error
            pass

        # Original error - not a collection
        if _is_not_found(e):
            raise ValueError(
                f"Dataset ID '{dataset_id}' not found. "
                "Make sure the dataset exists and you have permission to view it."
            ) from e
        raise ValueError(format_error("Get dataset details", e, {"dataset_id": dataset_id})) from e


@mcp.tool(tags={"datasets", "read", "extended"})
def get_collection_details(collection_id: str, max_elements: int = 100) -> GalaxyResult:
    """
    Get detailed information about a dataset collection and its members

    Dataset collections group multiple datasets together (e.g., paired-end reads,
    sample lists). This tool shows the collection structure and member datasets.

    Args:
        collection_id: Galaxy dataset collection ID - a hexadecimal hash string
                      (e.g., 'a1b2c3d4e5f6g7h8', typically 16 characters)
        max_elements: Maximum number of collection elements to return (default: 100)
                     Set lower for large collections to avoid overwhelming output

    Returns:
        GalaxyResult with collection metadata and elements in data field.
        Use get_dataset_details(dataset_id) to get full details for individual datasets.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Get collection details using bioblend
        collection_info = gi.dataset_collections.show_dataset_collection(
            collection_id, instance_type="history"
        )

        # Extract and normalize collection metadata
        collection_metadata = {
            "id": collection_info.get("id"),
            "name": collection_info.get("name"),
            "collection_type": collection_info.get("collection_type"),
            "element_count": collection_info.get("element_count", 0),
            "populated": collection_info.get("populated", True),
            # Galaxy calls the collection's state populated_state, and a dataset's
            # extension file_ext; the envelope keeps its own names.
            "state": collection_info.get("populated_state", "unknown"),
        }

        # Extract and normalize elements
        raw_elements = collection_info.get("elements", [])
        total_element_count = len(raw_elements)

        # Limit elements to max_elements
        elements_to_return = raw_elements[:max_elements]
        elements_truncated = total_element_count > max_elements

        normalized_elements = []
        for idx, element in enumerate(elements_to_return):
            element_obj = element.get("object", {})
            normalized_element = {
                "element_index": idx,
                "element_identifier": element.get("element_identifier", ""),
                "element_type": element.get("element_type", ""),
                "object_id": element_obj.get("id", ""),
                "name": element_obj.get("name", ""),
                "state": element_obj.get("state", ""),
                "extension": element_obj.get("file_ext", ""),
                "file_size": element_obj.get("file_size"),
            }
            normalized_elements.append(normalized_element)

        return GalaxyResult(
            data={
                "collection_id": collection_id,
                "history_content_type": "dataset_collection",
                "collection": collection_metadata,
                "elements": normalized_elements,
                "elements_truncated": elements_truncated,
                "note": (
                    "Use get_dataset_details(object_id) to get full details "
                    "for individual datasets in this collection."
                ),
            },
            success=True,
            message=f"Retrieved collection '{collection_metadata.get('name', collection_id)}'",
            count=len(normalized_elements),
        )

    except Exception as e:
        if _is_not_found(e):
            raise ValueError(
                f"Collection ID '{collection_id}' not found. "
                "Make sure the collection exists and you have permission to view it."
            ) from e
        raise ValueError(
            format_error("Get collection details", e, {"collection_id": collection_id})
        ) from e


_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_PROXY_OFFLOAD_HEADERS = ("X-Accel-Redirect", "X-Sendfile")
# Read once at import: os.umask can only be read by setting it, which races other threads.
_UMASK = os.umask(0)
os.umask(_UMASK)


def _download_target(file_path: str) -> str:
    """Resolve where a download lands, refusing what open() would have refused.

    The bytes go to a temporary file that replaces the target only once complete, so
    the checks open() used to make implicitly are made here, before anything is fetched.
    Symlinks are followed, as open() did: the link keeps pointing at the new content.
    """
    if file_path.endswith(("/", os.sep)):
        raise IsADirectoryError(f"'{file_path}' ends in a separator, so it names a directory.")
    target = os.path.realpath(file_path)
    if os.path.islink(target):
        # realpath gives up on a loop (or too many hops) and hands back a link.
        raise OSError(f"'{file_path}' is a symlink that does not resolve (a loop?).")
    if os.path.isdir(target):
        raise IsADirectoryError(f"'{file_path}' is a directory, not a file path.")
    if os.path.exists(target) and not os.path.isfile(target):
        # A device, FIFO or socket: open() would write into it, but the replace would
        # swap the node itself for a regular file.
        raise OSError(f"'{file_path}' exists and is not a regular file.")
    if os.path.exists(target) and not os.access(target, os.W_OK):
        raise PermissionError(f"'{file_path}' exists and is not writable.")
    directory = os.path.dirname(target)
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"The directory for '{file_path}' does not exist.")
    if not os.access(directory, os.W_OK | os.X_OK):
        # The temporary file is created beside the target, so the directory must be writable
        # even when the file itself is.
        raise PermissionError(f"The directory for '{file_path}' is not writable.")
    return target


def _display_failure(response: requests.Response) -> str:
    status = response.status_code
    message = f"Galaxy answered the display request with HTTP {status}"
    if 300 <= status < 400:
        message += " (redirects are not followed)"
    if "json" in response.headers.get("Content-Type", ""):
        try:
            body = response.json()
        except ValueError:
            body = None
        err_msg = body.get("err_msg") if isinstance(body, dict) else None
        if isinstance(err_msg, str) and err_msg:
            message += f": {err_msg[:500]}"
    return message


def _stream_to_file(response: requests.Response, target: str) -> int:
    """Write the body beside target and move it into place only once it is complete.

    On any failure only the temporary file is removed; whatever was at target is untouched.
    """
    fd, temporary = tempfile.mkstemp(
        dir=os.path.dirname(target), prefix=".galaxy-mcp-download-", suffix=".part"
    )
    written = 0
    try:
        with os.fdopen(fd, "wb") as fp:
            for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_SIZE):
                if chunk:
                    fp.write(chunk)
                    written += len(chunk)
        # mkstemp creates 0600; give the file the mode open() would have.
        mode = stat.S_IMODE(os.stat(target).st_mode) if os.path.exists(target) else 0o666 & ~_UMASK
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return written


def _fetch_dataset_display(
    gi: GalaxyInstance, dataset_id: str, ext: str, file_path: str | None
) -> int:
    """GET the dataset's /display endpoint and return its size, saving it to file_path if given.

    Not bioblend's download_dataset: that goes through download_url, which on Galaxy 26.2+ is
    the /download route and answers with a 302 -- to the display endpoint, or to a presigned
    object-store URL. GETs never follow redirects (see client.py), and /display never
    redirects, so anything but a 200 here is a failure rather than content.
    """
    target = _download_target(file_path) if file_path else None
    # Streamed in both modes: the in-memory mode only reports the size, so there is no
    # reason to hold the whole body (and the client lock) while it is read.
    response = gi.make_get_request(
        f"{gi.url}/datasets/{quote(dataset_id, safe='')}/display",
        params={"to_ext": ext},
        stream=True,
    )
    try:
        if response.status_code != 200:
            raise requests.HTTPError(_display_failure(response), response=response)
        offload = next((h for h in _PROXY_OFFLOAD_HEADERS if h in response.headers), None)
        if offload:
            raise requests.HTTPError(
                f"Galaxy handed this dataset to its web proxy to serve ({offload}), so the "
                "address this server connects to answered with no content. Connect through "
                "the proxy -- Galaxy's public URL -- instead of the application port.",
                response=response,
            )
        if target is None:
            return sum(
                len(chunk) for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_SIZE)
            )
        return _stream_to_file(response, target)
    finally:
        response.close()


@mcp.tool(tags={"datasets", "read", "core"})
def download_dataset(
    dataset_id: str,
    file_path: str | None = None,
    use_default_filename: bool = True,
    require_ok_state: bool = True,
) -> GalaxyResult:
    """
    Download a dataset from Galaxy to the local filesystem or memory

    Args:
        dataset_id: Galaxy dataset ID - a hexadecimal hash string identifying the dataset
                   (a 16-character hex string)
        file_path: Local filesystem path where to save the downloaded file
                  (e.g., '/path/to/data.txt', requires write access to filesystem)
                  If not provided, downloads to memory instead
        use_default_filename: Deprecated - use file_path for specific locations
                             (default: True, ignored when file_path not provided)
        require_ok_state: Only allow download if dataset processing state is 'ok'
                         (default: True, set False to download datasets in other states)

    Returns:
        GalaxyResult with download information in data field:
        - file_path: Path where file was saved (None if downloaded to memory)
        - suggested_filename: Recommended filename based on dataset name
        - content_available: Whether content was successfully downloaded
        - file_size: Size of downloaded content in bytes
        - dataset_info: Dataset metadata (name, extension, state, genome build)

    IMPORTANT FOR LLMs: If you don't have filesystem write access (common in sandboxed
    environments), omit the file_path parameter to download content to memory. Only
    specify file_path if you can actually write files to the local filesystem.
    """
    if file_path:
        require_local_files(
            "download_dataset(file_path=...)",
            "Omit file_path to receive the content in the response instead.",
        )
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Get dataset info first to check state and get metadata
        dataset_info = gi.datasets.show_dataset(dataset_id)

        # Check dataset state if required
        if require_ok_state and dataset_info.get("state") != "ok":
            raise ValueError(
                f"Dataset '{dataset_id}' is in state '{dataset_info.get('state')}', not 'ok'. "
                "Set require_ok_state=False to download anyway."
            )

        if not require_ok_state:
            # bioblend's download waited for a terminal state before fetching; keep that.
            dataset_info = gi.datasets.wait_for_dataset(dataset_id, check=False)

        file_size = _fetch_dataset_display(
            gi, dataset_id, dataset_info.get("file_ext") or "dat", file_path
        )
        download_path = file_path or None
        if not file_path:
            filename = dataset_info.get("name", f"dataset_{dataset_id}")
            extension = dataset_info.get("extension", "")
            if extension and not filename.endswith(f".{extension}"):
                filename = f"{filename}.{extension}"

        return GalaxyResult(
            data={
                "dataset_id": dataset_id,
                "file_path": download_path,
                "suggested_filename": filename if not file_path else None,
                "content_available": True,
                "file_size": file_size,  # Keep consistent with existing API
                "note": (
                    "Content downloaded to memory. Use file_path parameter to save to a location."
                    if not file_path
                    else "File saved to specified path."
                ),
                "dataset_info": {
                    "name": dataset_info.get("name"),
                    "extension": dataset_info.get("extension"),
                    "state": dataset_info.get("state"),
                    "genome_build": dataset_info.get("genome_build"),
                    "file_size": dataset_info.get("file_size"),
                },
            },
            success=True,
            message=f"Downloaded dataset '{dataset_id}'",
        )

    except Exception as e:
        if "404" in str(e):
            raise ValueError(
                f"Dataset ID '{dataset_id}' not found. "
                "Make sure the dataset exists and you have permission to view it."
            ) from e
        raise ValueError(f"Failed to download dataset '{dataset_id}': {str(e)}") from e


@mcp.tool(tags={"datasets", "write", "core"})
def upload_file(path: str, history_id: str | None = None) -> GalaxyResult:
    """
    Upload a local file to Galaxy for analysis.

    Galaxy automatically detects the file type (FASTQ, BAM, BED, etc.) and
    indexes the file appropriately. Large files are uploaded efficiently.

    RECOMMENDED WORKFLOW:
    1. Create a history: create_history("My Analysis")
    2. Upload your data files with this function
    3. Wait for upload to complete (check dataset state)
    4. Run tools on the uploaded data: run_tool()

    Args:
        path: Local file path to upload. Supports common bioinformatics formats:
              - Sequences: .fastq, .fasta, .fa, .fq, .fastq.gz
              - Alignments: .bam, .sam, .cram
              - Annotations: .bed, .gff, .gtf, .vcf
              - Tabular: .csv, .tsv, .txt
        history_id: Target history ID. If None, uses the most recent history.
                    Recommend always specifying for clarity.

    Returns:
        GalaxyResult with:
        - data.outputs: List of created datasets with IDs
        - data.jobs: Upload job information

    Example:
        >>> upload_file("/data/reads.fastq.gz", "abc123def456")
        GalaxyResult(
            data={
                "outputs": [{"id": "dataset789", "name": "reads.fastq.gz", "state": "queued"}],
                "jobs": [{"id": "job123", "state": "ok"}]
            },
            message="Uploaded file '/data/reads.fastq.gz'"
        )

    NEXT STEPS:
    - Wait for upload: Dataset state changes from "queued" -> "running" -> "ok"
    - Check status: get_history_contents(history_id) or get_dataset_details(dataset_id)
    - Run analysis: run_tool(history_id, tool_id, {"input": {"src": "hda", "id": dataset_id}})

    ERROR HANDLING:
    - "File not found": Check path exists and is readable
    - "Permission denied": Ensure file has read permissions
    - "Quota exceeded": User's Galaxy storage quota may be full
    """
    require_local_files(
        "upload_file",
        "Use upload_file_from_url to load data the Galaxy server can fetch itself.",
    )
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        if not os.path.exists(path):
            abs_path = os.path.abspath(path)
            raise ValueError(
                f"File not found: '{path}' (absolute: '{abs_path}'). "
                "Check that the file exists and you have read permissions."
            )

        if gi.config.get_version()["version_major"] >= "22.01":
            # Our own tus upload rather than bioblend's: tusclient follows redirects with the
            # key attached and dials whatever host Galaxy's Location names.
            session_id = upload_via_tus(gi.base_url, gi.key, path)
            # BioBlend accepts None for history_id and uses the most recently used history
            result = gi.tools.post_to_fetch(path, history_id, session_id)  # type: ignore[arg-type]
        else:
            # Pre-tus Galaxy: bioblend's multipart POST, which does not follow redirects.
            result = gi.tools.upload_file(path, history_id=history_id)  # type: ignore[arg-type]
        return GalaxyResult(
            data=result,
            success=True,
            message=f"Uploaded file '{path}'",
        )
    except Exception as e:
        msg = f"Failed to upload file: {str(e)}"
        status = getattr(e, "status_code", None)
        if status in (401, 403):
            msg += f" ({_STATUS_HINTS[status]})"
        raise ValueError(msg) from e


@mcp.tool(tags={"datasets", "write", "core"})
def upload_file_from_url(
    url: str,
    history_id: str | None = None,
    file_type: str = "auto",
    dbkey: str = "?",
    file_name: str | None = None,
) -> GalaxyResult:
    """
    Upload a file from a URL to Galaxy

    Args:
        url: URL of the file to upload (e.g., 'https://example.com/data.fasta')
        history_id: Galaxy history ID where to upload the file - optional, uses current history
                   (a 16-character hex string)
        file_type: Galaxy file format name (default: 'auto' for auto-detection)
                  Common types: 'fasta', 'fastq', 'bam', 'vcf', 'bed', 'tabular', etc.
        dbkey: Database key/genome build (default: '?', e.g., 'hg38', 'mm10', 'dm6')
        file_name: Optional name for the uploaded file in Galaxy (inferred from URL if not provided)

    Returns:
        GalaxyResult with upload status and information about the created dataset(s) in data field
    """
    state = ensure_connected()

    try:
        gi: GalaxyInstance = state["gi"]
        # Prepare kwargs for put_url
        kwargs = {
            "file_type": file_type,
            "dbkey": dbkey,
        }
        if file_name:
            kwargs["file_name"] = file_name
        result = gi.tools.put_url(url, history_id=history_id, **kwargs)  # type: ignore[arg-type]
        return GalaxyResult(
            data=result,
            success=True,
            message=f"Uploaded file from URL '{url}'",
        )
    except Exception as e:
        raise ValueError(
            format_error(
                "Upload file from URL",
                e,
                {
                    "url": url,
                    "history_id": history_id,
                    "file_type": file_type,
                    "dbkey": dbkey,
                    "file_name": file_name,
                },
            )
        ) from e


# Job states that will not change again, read off JobState (lib/galaxy/schema/states.py): the
# model's finished_states (terminal_states and deleting) plus failed and skipped (a
# conditional step that did not run). Every other state counts as still moving -- stopped
# too, since a stopped job's outputs are still collected and it ends ok or in error.
_JOB_SETTLED_STATES = frozenset({"ok", "skipped", "error", "failed", "deleting", "deleted"})
_JOB_FAILED_STATES = frozenset({"error", "failed"})
# A job someone deleted (Job.mark_deleted): cancelled, not failed.
_JOB_CANCELLED_STATES = frozenset({"deleting", "deleted"})
_SCHEDULING_DONE = frozenset({"scheduled", "cancelled", "failed", "completed"})


def _job_tally(job_states: dict[str, int]) -> tuple[int, int, int, int]:
    """How many jobs failed, are paused, are still moving (any state that is not settled,
    paused aside) and were cancelled. get_run_status adds a tool run's jobs up with the same
    tally."""
    failed = sum(n for s, n in job_states.items() if n and s in _JOB_FAILED_STATES)
    paused = job_states.get("paused", 0)
    active = sum(
        n for s, n in job_states.items() if n and s != "paused" and s not in _JOB_SETTLED_STATES
    )
    cancelled = sum(n for s, n in job_states.items() if n and s in _JOB_CANCELLED_STATES)
    return failed, paused, active, cancelled


def _invocation_outcome(state: str | None, job_states: dict[str, int]) -> str | None:
    """What an invocation amounts to once its jobs are counted.

    Galaxy's `state` describes scheduling: 26.x says `completed` for a run whose jobs
    failed. `failing` while a job (or the scheduling itself) failed and other jobs still
    move, `failed` once all settled with a failure, `cancelled` for a stop someone asked
    for (of the invocation, or of its jobs), `completed` when jobs came back ok, and
    Galaxy's own state otherwise.

    A paused job does not move until someone resumes it. Galaxy pauses the jobs downstream
    of a failed one, so a failure with paused jobs behind it is `failed`; paused jobs
    without a failure leave Galaxy's own state.
    """
    failed, paused, active, cancelled = _job_tally(job_states)
    if (state or "") not in _SCHEDULING_DONE or active:
        if failed or state == "failed":
            return "failing"
        # Galaxy completes an invocation whose stopped job still runs: it is scheduled.
        return "scheduled" if state == "completed" else state
    if state == "cancelled":
        return "cancelled"
    if failed or state == "failed":
        return "failed"
    if cancelled:
        return "cancelled"
    if paused:
        return state
    return "completed" if job_states.get("ok") else state


def _job_states(gi: GalaxyInstance, invocation_id: str) -> dict[str, int] | None:
    """How many of an invocation's jobs are in each state, or None when the summary cannot
    be read: the invocation is still worth answering with, but not with an outcome guessed
    from no jobs."""
    try:
        summary = gi.invocations.get_invocation_summary(invocation_id)
    except Exception:
        return None
    states = summary.get("states") if isinstance(summary, dict) else None
    if not isinstance(states, dict):
        return None
    return {s: n for s, n in states.items() if isinstance(s, str) and isinstance(n, int)}


def _with_outcome(invocation: Any, job_states: dict[str, int] | None) -> Any:
    """The invocation with its jobs' states and the outcome they give it; as Galaxy sent it
    when there are no job states to read an outcome from."""
    if job_states is None or not isinstance(invocation, dict):
        return invocation
    outcome = _invocation_outcome(invocation.get("state"), job_states)
    return {**invocation, "job_states": job_states, "outcome": outcome}


# What a run's jobs and steps add up to. Shared word for word with the TypeScript op
# (get-run-status.ts in galaxy-ops), so both surfaces say the same thing about the same run.
_RUN_STATE_SENTENCES = {
    "accepted": "Galaxy accepted the run and is preparing its jobs.",
    "queued": "Waiting for jobs to start or for remaining steps to be scheduled.",
    "running": "The run is in progress. Check it again later for its latest state.",
    "failing": (
        "Part of the run failed while other jobs are still running. Inspect what failed with "
        "get_job_details and get_job_logs, and check the run again for the rest."
    ),
    "paused": (
        "Jobs are paused, usually because an input failed. They will not run until someone "
        "resumes them in Galaxy; inspect their inputs with get_job_details."
    ),
    "completed": "Every job completed successfully. Read the outputs to review the results.",
    "failed": (
        "Galaxy reported a failed job or step. Inspect the failed jobs with get_job_details and "
        "get_job_logs before considering a new run."
    ),
    "cancelled": "The run was cancelled, or its jobs were deleted.",
    "empty": "No jobs ran. This is not evidence of a successful analysis.",
    # Only a run with sub-workflows, and no failure seen, on a Galaxy whose jobs summary leaves
    # their jobs out: from 26.0 on it counts them (invocation_job_source_iter).
    "unknown": (
        "Galaxy before 26.0 leaves sub-workflow jobs out of a run's job counts, and this Galaxy "
        "is older or its version could not be read, so this run's state is unknown; check each "
        "sub-workflow's invocation with get_invocations."
    ),
}
_RUN_MAX_OUTPUTS = 50
# Galaxy's WarningReason values (schema/invocation.py): messages that are not why a run stopped.
_RUN_WARNING_REASONS = frozenset({"workflow_output_not_found"})
_RUN_MAX_JOBS_ASKED = 100
_LOOKS_LIKE_HID = re.compile(r"#?\d{1,6}")
# Said after a failed read that is not "no such run": the state is unconfirmed, and a second
# submission would run the analysis twice.
_RUN_UNCONFIRMED = (
    "The run's state is unconfirmed; check it again with get_run_status, and do not submit "
    "it again."
)


def _state_read(
    read: Callable[[], Any], action: str, unconfirmed: str, refusals: dict[int, str]
) -> Any:
    """One read a run's or a wait's state is taken from: its answer, the refusal `refusals`
    gives a failure's status (an id Galaxy cannot decode or does not have), or format_error's
    sentence and `unconfirmed` for any other failure -- a 200 that carries Galaxy's error body
    among them (see _refuse_error_body)."""
    try:
        answer = read()
    except Exception as e:
        refusal = refusals.get(_http_status(e))
        if refusal:
            raise ValueError(refusal) from None
        raise ValueError(f"{format_error(action, e)}. {unconfirmed}") from e
    try:
        _refuse_error_body(action, answer)
    except ValueError as e:
        raise ValueError(f"{e}. {unconfirmed}") from None
    return answer


def _run_read(read: Callable[[], Any], not_found: str | None = None) -> Any:
    """One read get_run_status makes; `not_found` refuses a 400 or a 404."""
    refusals = {400: not_found, 404: not_found} if not_found else {}
    return _state_read(read, "Get run status", _RUN_UNCONFIRMED, refusals)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _record(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _run_outputs(*groups: tuple[Any, str]) -> list[dict[str, str]] | None:
    """Output name to {id, src} maps, as a job and an invocation give them: each once, the
    first _RUN_MAX_OUTPUTS. Each keeps the src Galaxy gives it (an ldda for a library), else
    its group's."""
    listed: list[dict[str, str]] = []
    seen: set[str] = set()
    for value, group_src in groups:
        # In the step order both servers agree on, so both keep the same first outputs.
        for name, ref in steps_in_order(_record(value)):
            output_id = _text(_record(ref).get("id"))
            src = _text(_record(ref).get("src")) or group_src
            if output_id and f"{src}:{output_id}" not in seen:
                seen.add(f"{src}:{output_id}")
                listed.append({"name": name, "id": output_id, "src": src})
    return listed[:_RUN_MAX_OUTPUTS] or None


def _count_jobs(states: dict[str, Any]) -> dict[str, int]:
    counts = {"completed": 0, "failed": 0, "running": 0, "queued": 0, "other": 0, "total": 0}
    for job_state, count in states.items():
        counts["total"] += count
        if job_state == "ok":
            counts["completed"] += count
        elif job_state in _JOB_FAILED_STATES:
            counts["failed"] += count
        elif job_state in ("running", "finishing"):
            counts["running"] += count
        elif job_state in ("new", "resubmitted", "upload", "waiting", "queued"):
            counts["queued"] += count
        else:
            counts["other"] += count
    return counts


def _run_message(run: dict[str, Any]) -> str:
    """The state's sentence; a completed run with jobs that did not run says how many."""
    skipped = (run.get("job_counts") or {}).get("other", 0)
    if run["state"] == "completed" and skipped:
        return (
            f"Every job that ran completed successfully; {skipped} were skipped and did not run. "
            "Read the outputs to review the results."
        )
    return _RUN_STATE_SENTENCES[run["state"]]


def _jobs_state(states: dict[str, int], counts: dict[str, int], populated: bool) -> str:
    """One word for a set of jobs. `populated` is whether every job the run will have exists.
    Failed, paused and still moving are counted as get_invocations counts them (_job_tally).
    """
    failed, paused, active, cancelled = _job_tally(states)
    if failed:
        return "failing" if active else "failed"
    if active:
        return "queued" if active == counts["queued"] else "running"
    # A job deleted while the run is still scheduling does not end the run.
    if cancelled and populated:
        return "cancelled"
    if paused:
        return "paused"
    if not populated:
        return "queued" if counts["total"] else "accepted"
    return "completed" if counts["completed"] else "empty"


def _job_failure(job: dict[str, Any]) -> str | None:
    """Why a failed job failed, from its exit code: the job's record (without full) has no
    messages, and its logs are get_job_logs'."""
    exit_code = job.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
        return f"A job exited with code {exit_code}."
    return None


def _new_run(kind: str, run_id: str | None) -> dict[str, Any]:
    return {
        "kind": kind,
        "id": run_id,
        "name": "Tool run" if kind == "tool" else "Workflow run",
        "state": "unknown",
        "history_id": None,
        "job_counts": None,
        "job_ids": None,
        "outputs": None,
        "reason": None,
    }


def _read_jobs(gi: GalaxyInstance, run: dict[str, Any], job_ids: list[str]) -> None:
    """Fill a tool run in from the jobs run_tool answered with, each counted once. Galaxy
    decodes an id in either case and answers in lowercase, so ids are read in lowercase."""
    job_ids = list(dict.fromkeys(job_id.lower() for job_id in job_ids))

    def read(job_id: str) -> dict[str, Any]:
        job = _run_read(
            lambda: gi.jobs.show_job(job_id),
            f"Galaxy has no job with id '{job_id}'. Pass the ids of the jobs run_tool answered "
            "with (its data.jobs).",
        )
        if not _is_this_record(job, job_id):
            raise ValueError(f"{_not_that_record('job', job_id)} {_RUN_UNCONFIRMED}")
        return job

    # In turn: every request this client makes holds one lock (_gi_lock).
    jobs = [read(job_id) for job_id in job_ids]
    states: dict[str, int] = {}
    reason = None
    for job in jobs:
        job_state = _text(job.get("state")) or "unknown"
        states[job_state] = states.get(job_state, 0) + 1
        if job_state in ("error", "failed") and reason is None:
            reason = _job_failure(job)
    run["job_counts"] = _count_jobs(states)
    run["state"] = _jobs_state(states, run["job_counts"], populated=True)
    # Every one, so checking again with them checks the whole run.
    run["job_ids"] = job_ids or None
    groups: list[tuple[Any, str]] = []
    for job in jobs:
        groups += [(job.get("outputs"), "hda"), (job.get("output_collections"), "hdca")]
    run["outputs"] = _run_outputs(*groups)
    if run["state"] in ("failed", "failing") and reason:
        run["reason"] = reason
    first = jobs[0] if jobs else {}
    run["history_id"] = _text(first.get("history_id"))
    tool_id = _text(first.get("tool_id"))
    if tool_id:
        # Only the label: a tool that will not give its name leaves the state as read.
        run["name"] = _run_name(lambda: gi.tools.show_tool(tool_id)) or run["name"]


def _run_name(read: Callable[[], Any]) -> str | None:
    """A run's label, or None when Galaxy will not give it: the name only labels the run."""
    try:
        return _text(_record(read()).get("name"))
    except Exception:
        return None


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _jobs_summary(gi: GalaxyInstance, invocation_id: str) -> dict[str, Any]:
    """An invocation's jobs summary, refused unless it is that invocation's and every count
    in it is a whole number: a state is never read off anything else."""
    summary = _run_read(partial(gi.invocations.get_invocation_summary, invocation_id))
    states = _record(summary).get("states")
    if (
        not _is_this_record(summary, invocation_id)
        or not isinstance(states, dict)
        or not all(_is_count(n) for n in states.values())
    ):
        raise ValueError(
            f"Galaxy answered the read of the jobs summary of invocation '{invocation_id}' with "
            "something that is not that summary (no matching id, or job counts that are not "
            f"whole numbers), so no state was read from it. {_RUN_UNCONFIRMED}"
        )
    return cast(dict[str, Any], summary)


def _counts_subworkflow_jobs(connection: dict[str, Any], invocation: dict[str, Any]) -> bool:
    """Whether the jobs summary counts every job of this invocation: always without
    sub-workflows, and from Galaxy 26.0 with them. A Galaxy that will not say its version is
    taken to be older."""
    if not any(
        _record(step).get("subworkflow_invocation_id") for step in _list(invocation.get("steps"))
    ):
        return True
    version = _connected_galaxy_version(connection)
    return version is not None and satisfies(version, ">=26.0")


def _read_invocation(connection: dict[str, Any], run: dict[str, Any], invocation_id: str) -> None:
    """Fill a workflow run in from its invocation, read through `connection` alone: a
    reconnect while it reads must not answer the version of another Galaxy."""
    gi: GalaxyInstance = connection["gi"]
    not_found = (
        f"Galaxy has no workflow invocation with id '{invocation_id}'. Pass the invocation id "
        "invoke_workflow answered with, or a tool run's job ids as job_ids -- not a history or "
        "dataset id."
    )
    invocation = _run_read(lambda: gi.invocations.show_invocation(invocation_id), not_found)
    if not _is_this_record(invocation, invocation_id):
        raise ValueError(f"{_not_that_record('invocation', invocation_id)} {_RUN_UNCONFIRMED}")
    workflow_id = _text(invocation.get("workflow_id"))
    if workflow_id:
        # An invocation's workflow_id names the Workflow version, not the StoredWorkflow.
        run["name"] = (
            _run_name(lambda: gi.workflows.show_workflow(workflow_id, instance=True)) or run["name"]
        )
    _read_invocation_state(connection, run, invocation_id, invocation, read_again=True)


def _read_invocation_state(
    connection: dict[str, Any],
    run: dict[str, Any],
    invocation_id: str,
    invocation: dict[str, Any],
    read_again: bool,
) -> None:
    """Fill a workflow run's state in from one read of its invocation; `read_again` allows
    one more read, decided the same way, when the jobs summary cannot tell a cancel from a
    failure."""
    gi: GalaxyInstance = connection["gi"]
    state = invocation.get("state")
    run["history_id"] = _text(invocation.get("history_id"))
    run["outputs"] = _run_outputs(
        (invocation.get("outputs"), "hda"), (invocation.get("output_collections"), "hdca")
    )
    if state in ("cancelled", "failed"):
        run["state"] = state
        messages = [_record(m) for m in _list(invocation.get("messages"))]
        # Galaxy files warnings among the messages; only a failure or a cancellation says why.
        messages = [m for m in messages if m.get("reason") not in _RUN_WARNING_REASONS]
        reasons = []
        for message in messages[:3]:
            reason = _text(message.get("reason"))
            parts = [reason.replace("_", " ") if reason else None, _text(message.get("details"))]
            if any(parts):
                reasons.append(": ".join(part for part in parts if part))
        run["reason"] = "; ".join(reasons)[:800] or None
        # A failed invocation can still have jobs running: read on, so it is failing until
        # they settle, as get_invocations has it.
        if state == "cancelled":
            return
    # The invocation was just read, so a failure here is no reason to call it missing.
    summary = _jobs_summary(gi, invocation_id)
    states: dict[str, int] = summary["states"]
    populated_state = summary.get("populated_state")
    run["job_counts"] = _count_jobs(states)
    # 'scheduled' and a populated_state of 'ok' say every step was expanded into jobs, not
    # that those jobs succeeded. A populated_state of 'failed' says no more will be.
    populated = (
        state in ("scheduled", "completed") and populated_state == "ok"
    ) or populated_state == "failed"
    # A failure is the one get_invocations reports for the same invocation, failing while
    # other jobs still move; anything else is read off the jobs, since that outcome can pass
    # on Galaxy's own "completed". A step that failed to expand into jobs fails it the same
    # way -- but the summary says 'failed' for a cancelled invocation too, and the invocation
    # can be cancelled after it was read, so not while a cancellation shows.
    failed_jobs, _, _, cancelled_jobs = _job_tally(states)
    if (
        read_again
        and populated_state == "failed"
        and state not in ("failed", "cancelling")
        and not (failed_jobs or cancelled_jobs)
    ):
        # Nothing shows why: a cancel at a workflow pause deletes no job, as only unfinished
        # ones are. The invocation, read again, says which it was, and is the one answered.
        again = _run_read(lambda: gi.invocations.show_invocation(invocation_id))
        if not _is_this_record(again, invocation_id):
            raise ValueError(f"{_not_that_record('invocation', invocation_id)} {_RUN_UNCONFIRMED}")
        run["job_counts"] = run["reason"] = None
        _read_invocation_state(connection, run, invocation_id, again, read_again=False)
        return
    cancelling = state == "cancelling" or cancelled_jobs > 0
    scheduling = "failed" if populated_state == "failed" and not cancelling else state
    outcome = _invocation_outcome(scheduling, states)
    if not _counts_subworkflow_jobs(connection, invocation):
        # A failure seen stands; with sub-workflow jobs uncounted, some may still run.
        run["state"] = "failing" if outcome in ("failing", "failed") else "unknown"
        return
    if outcome in ("failing", "failed"):
        run["state"] = outcome
    else:
        run["state"] = _jobs_state(states, run["job_counts"], populated)
    # A failure already seen stands while the cancellation goes through.
    if state == "cancelling" and run["state"] != "failing":
        run["state"] = "running"
        run["reason"] = (
            "Cancellation was requested; Galaxy has not yet confirmed that the run stopped."
        )


def _check_id(value: str, reported_by: str, hid_hint: str | None = None) -> None:
    """Refuse, before anything is sent, a value that cannot be a Galaxy id: a history item
    number (hid), when `hid_hint` says what to pass instead, or anything but hex."""
    if hid_hint and _LOOKS_LIKE_HID.fullmatch(value.strip()):
        raise ValueError(
            f"'{value}' looks like a history item number (hid), {hid_hint} Nothing was sent to "
            "Galaxy."
        )
    if not _is_encoded_id(value):
        raise ValueError(
            f"'{value}' is not a Galaxy id: Galaxy's ids are hex strings, as {reported_by}. "
            "Nothing was sent to Galaxy."
        )


@mcp.tool(tags={"jobs", "read", "core"})
def get_run_status(
    invocation_id: str | None = None,
    job_ids: list[str] | None = None,
) -> GalaxyResult:
    """
    Check how a run you started is going: one read of its state, never a new submission.

    Pass the run as run_tool or invoke_workflow answered with it: job_ids for a tool run
    (the ids in run_tool's data.jobs), or invocation_id for a workflow run (its id from
    invoke_workflow). Give one of the two.

    The answer adds the run's jobs up to one state: accepted, queued, running, failing (a
    job failed while others still run), paused (jobs wait on a failed input until resumed),
    completed, failed, cancelled, empty (no jobs ran, which is not a success) or unknown. It counts
    the jobs by state and lists the outputs by name: a tool run's datasets (hda) and
    collections (hdca), or a workflow's labelled outputs. Pass dataset (hda) ids to
    wait_for_datasets; for a collection, call get_run_status again for the same run until
    it settles. A failed run carries Galaxy's reason when its records give one;
    get_job_logs has the logs.

    Args:
        invocation_id: The workflow invocation id invoke_workflow answered with
        job_ids: The ids of the jobs run_tool answered with, at most 100

    Returns:
        GalaxyResult with data.kind, id, name, state, history_id, job_counts,
        job_ids (each once), outputs (the first 50) and reason (why it failed, or null)
    """
    if invocation_id is not None and job_ids is not None:
        raise ValueError(
            "get_run_status takes an invocation_id or job_ids, not both. Nothing was sent to "
            "Galaxy."
        )
    if not invocation_id and not job_ids:
        raise ValueError(
            "get_run_status needs an invocation_id (the id invoke_workflow answered with) or "
            "job_ids (the ids of the jobs run_tool answered with); neither was given."
        )
    if job_ids is not None and len(job_ids) > _RUN_MAX_JOBS_ASKED:
        raise ValueError(
            f"get_run_status reads at most {_RUN_MAX_JOBS_ASKED} jobs at once; "
            f"{len(job_ids)} were given. Nothing was sent to Galaxy."
        )
    handles = job_ids if job_ids is not None else [cast(str, invocation_id)]
    for handle in handles:
        _check_id(
            handle,
            "invoke_workflow and run_tool report them",
            "not a run. Pass the invocation id invoke_workflow answered with, or the ids of the "
            "jobs run_tool answered with as job_ids.",
        )
    connection = ensure_connected()

    run = _new_run("tool" if job_ids is not None else "workflow", invocation_id)
    if job_ids is not None:
        _read_jobs(connection["gi"], run, job_ids)
    else:
        _read_invocation(connection, run, cast(str, invocation_id))
    return GalaxyResult(
        data=run,
        success=True,
        message=_run_message(run),
    )


# Dataset states that are still on their way to an answer, and those that will not get there
# without somebody acting. Shared word for word with wait-for-datasets.ts.
# Dataset.terminal_states in Galaxy's model, as terminal-states.ts has them.
_DATASET_TERMINAL_STATES = frozenset(
    {"ok", "empty", "error", "deferred", "discarded", "failed_metadata"}
)
_WAIT_FAILED = frozenset({"error", "failed_metadata", "paused", "discarded"})


def _wait_pending(state: str) -> bool:
    """A dataset is still on its way to an answer until it reaches a terminal state, or is
    paused -- which it stays until somebody acts, as do the failed ones."""
    return state != "paused" and state not in _DATASET_TERMINAL_STATES


_WAIT_POLL_SECONDS = 3
_WAIT_PAGE = 1000
_WAIT_LISTED = 50
_WAIT_MAX_IDS = 200
_WAIT_KEYS = ("id", "hid", "name", "state", "deleted", "accessible")
# Ids per contents request: 50 ids of 32 hex digits keep the request line well under the
# 8 kB a proxy commonly allows (usegalaxy.eu answers 414 beyond it).
_IDS_PER_READ = 50
_WAIT_UNCONFIRMED = "Their states are unconfirmed; call wait_for_datasets again."


class _WaitOutOfTimeError(Exception):
    """The wait's deadline came before a read could be sent."""


def _wait_get(
    gi: GalaxyInstance,
    history_id: str,
    params: dict[str, Any],
    deadline: float,
    refusals: dict[int, str],
) -> Any:
    """One GET of a history's contents (see _state_read), in a worker thread, failing as
    bioblend's _get does. Only the copy of bioblend's headers is made under the lock that
    guards them (_gi_lock), so a read still out holds no lock; the request times out at the
    wait's `deadline` (time.monotonic), and nothing is sent once the wait is over or
    cancelled. The lock is waited on only until the deadline, so a call that holds it
    leaves no thread of the wait behind."""
    if not _gi_lock.acquire(timeout=max(deadline - time.monotonic(), 0)):
        raise _WaitOutOfTimeError
    try:
        headers = dict(gi.json_headers)
    finally:
        _gi_lock.release()
    anyio.from_thread.check_cancelled()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _WaitOutOfTimeError

    def read() -> Any:
        # The request carries the API key, so a redirect is refused rather than followed.
        try:
            r = requests.get(
                f"{gi.url}/histories/{history_id}/contents",
                params=params,
                headers=headers,
                timeout=remaining,
                verify=gi.verify,
                allow_redirects=False,
            )
        except requests.exceptions.ConnectionError as e:
            raise bioblend.ConnectionError(f"{e}, 0 attempts left", body="") from e
        if r.status_code != 200:
            msg = f"GET: error {r.status_code}: {r.content!r}"
        elif not r.content:
            msg = "GET: empty response"
        else:
            try:
                return r.json()
            except ValueError:
                msg = f"GET: invalid JSON : {r.content!r}"
        raise bioblend.ConnectionError(
            f"{msg}, 0 attempts left", body=r.text, status_code=r.status_code
        )

    return _state_read(read, "Wait for datasets", _WAIT_UNCONFIRMED, refusals)


async def _wait_rows(
    gi: GalaxyInstance,
    history_id: str,
    params: dict[str, Any],
    deadline: float,
    refusals: dict[int, str],
) -> list[Any]:
    """One read of a history's contents (_wait_get), made in a worker thread: its rows,
    refused unless they are a list. A wait cancelled while the read is out leaves it behind,
    unread."""
    rows = await anyio.to_thread.run_sync(
        partial(_wait_get, gi, history_id, params, deadline, refusals),
        abandon_on_cancel=True,
    )
    if not isinstance(rows, list):
        raise ValueError(
            f"Galaxy answered the read of the datasets of history '{history_id}' with something "
            f"that is not a list of them, so no state was read from it. {_WAIT_UNCONFIRMED}"
        )
    return rows


async def _read_history_datasets(
    gi: GalaxyInstance, history_id: str, ids: list[str], deadline: float, refusals: dict[int, str]
) -> list[Any]:
    """A history's datasets with these ids, whatever the history's size, in one request per
    _IDS_PER_READ ids. An id that is not in the history does not come back; one Galaxy cannot
    decode fails the read with a 400. wait-for-datasets.ts's readNamed is the same read."""
    rows: list[Any] = []
    for start in range(0, len(ids), _IDS_PER_READ):
        batch = ids[start : start + _IDS_PER_READ]
        params = {
            "v": "dev",
            "q": ["type_id-in"],
            "qv": [",".join(f"dataset-{dataset_id}" for dataset_id in batch)],
            "keys": ",".join(_WAIT_KEYS),
        }
        rows += await _wait_rows(gi, history_id, params, deadline, refusals)
    return rows


def _lowest_hid(page: list[Any]) -> int | None:
    """The lowest hid on a page, leaving out the -1 Galaxy answers for a dataset with no hid
    (HDASerializer), which no later page would hold."""
    hids = [_record(row).get("hid") for row in page]
    return min(
        (hid for hid in hids if isinstance(hid, int) and not isinstance(hid, bool) and hid != -1),
        default=None,
    )


async def _wait_read_history(
    gi: GalaxyInstance, history_id: str, deadline: float, refusals: dict[int, str]
) -> list[Any]:
    """Every page of the history's datasets, newest first.

    Paged by hid, not by offset: each page after the first asks for the hids at or below the
    lowest one the last page held, so a dataset deleted or added between two pages moves
    nothing over the boundary. A dataset at the boundary comes back twice and is kept once.
    wait-for-datasets.ts's readHistory is the same read.
    """
    rows: list[Any] = []
    seen: set[str] = set()
    below: int | None = None
    while True:
        q, qv = ["deleted", "history_content_type"], ["false", "dataset"]
        if below is not None:
            q, qv = [*q, "hid-le"], [*qv, str(below)]
        params = {
            "v": "dev",
            "order": "hid-dsc",
            "limit": _WAIT_PAGE,
            "keys": ",".join(_WAIT_KEYS),
            "q": q,
            "qv": qv,
        }
        page = await _wait_rows(gi, history_id, params, deadline, refusals)
        for row in page:
            row_id = _record(row).get("id")
            if isinstance(row_id, str):
                if row_id in seen:
                    continue
                seen.add(row_id)
            rows.append(row)
        if len(page) < _WAIT_PAGE:
            return rows
        lowest = _lowest_hid(page)
        # A full page with no hid to go on, or all at the hid it started from, cannot be
        # followed: the rest of the history would be skipped or read forever.
        if lowest is None or lowest == below:
            raise ValueError(
                f"Galaxy answered the datasets of history '{history_id}' in pages that cannot "
                f"be followed by hid, so no state was read from them. {_WAIT_UNCONFIRMED}"
            )
        below = lowest


async def _wait_read(
    gi: GalaxyInstance, history_id: str, ids: list[str] | None, deadline: float
) -> list[dict[str, Any]]:
    """Without ids, the history's non-deleted datasets, newest first, page by page: the one
    read that has to find what is processing. With ids, those datasets alone. Each as
    {id, hid?, name?, state}.

    A dataset the caller cannot access is left out, as a deleted one is: Galaxy's
    inaccessible view still gives its state, but nobody can use what it holds. Only an
    explicit `accessible: true` counts as access, as show_datasets has it."""
    no_history = f"Galaxy has no history with id '{history_id}'. Take the id from get_histories."
    if ids is None:
        rows = await _wait_read_history(
            gi, history_id, deadline, {400: no_history, 404: no_history}
        )
    else:
        not_decodable = (
            f"Galaxy could not decode history_id '{history_id}' or one of dataset_ids. Take the "
            "history's id from get_histories and each dataset's id from get_history_contents."
        )
        rows = await _read_history_datasets(
            gi, history_id, ids, deadline, {400: not_decodable, 404: no_history}
        )
    datasets = []
    for value in rows:
        value = _record(value)
        if (
            not isinstance(value.get("id"), str)
            or value.get("deleted") is True
            or value.get("accessible") is not True
        ):
            continue
        item: dict[str, Any] = {"id": value["id"]}
        hid = value.get("hid")
        if isinstance(hid, int) and not isinstance(hid, bool):
            item["hid"] = hid
        if isinstance(value.get("name"), str):
            item["name"] = value["name"]
        item["state"] = value["state"] if isinstance(value.get("state"), str) else "unknown"
        datasets.append(item)
    return datasets


def _wait_summary(datasets: list[dict[str, Any]], wanted: list[str], waited: int) -> dict[str, Any]:
    by_id = {dataset["id"]: dataset for dataset in datasets}
    chosen = [by_id[dataset_id] for dataset_id in wanted if dataset_id in by_id]
    processing = [d for d in chosen if _wait_pending(d["state"])]
    failed = [d for d in chosen if d["state"] in _WAIT_FAILED]
    # Galaxy counts an empty dataset as finished; a deferred one has no data yet.
    empty = [d for d in chosen if d["state"] == "empty"]
    deferred = [d for d in chosen if d["state"] == "deferred"]
    return {
        "done": not processing,
        "ready": sum(1 for d in chosen if d["state"] == "ok"),
        "processing": len(processing),
        "failed": len(failed),
        "empty": len(empty),
        "deferred": len(deferred),
        "missing": [dataset_id for dataset_id in wanted if dataset_id not in by_id],
        "waited_seconds": waited,
        "items": (failed + processing + deferred + empty)[:_WAIT_LISTED],
    }


def _wait_message(summary: dict[str, Any], everything: bool) -> str:
    missing = ""
    if summary["missing"]:
        missing = (
            f" {len(summary['missing'])} requested id(s) were not found in this history, or are "
            "not accessible to you."
        )
    if not summary["done"]:
        return (
            f"{summary['processing']} dataset(s) still processing after "
            f"{summary['waited_seconds']}s.{missing} Call wait_for_datasets again to keep "
            "waiting, and continue the user's request when they are ready; do not ask the user "
            "to watch them."
        )
    notes = ""
    if summary["empty"]:
        notes += f" {summary['empty']} dataset(s) finished but are empty."
    if summary["deferred"]:
        notes += f" {summary['deferred']} dataset(s) are deferred and not ready."
    if notes:
        listed = len(summary["items"])
        shown = summary["failed"] + summary["processing"] + summary["deferred"] + summary["empty"]
        notes += (
            " Their states are in items."
            if listed == shown
            else f" Their states are in items, the first {listed} of {shown}."
        )
    if summary["failed"]:
        return (
            f"Nothing is still processing, but {summary['failed']} dataset(s) failed, are paused "
            f"or were discarded.{notes}{missing} Inspect them with get_job_details before "
            "continuing."
        )
    if notes:
        return f"Nothing is still processing.{notes}{missing}"
    if everything:
        return f"Nothing that was processing when this call began is still processing.{missing}"
    if missing:
        return f"{summary['ready']} dataset(s) are ready.{missing}"
    return f"All {summary['ready']} dataset(s) are ready."


@mcp.tool(tags={"datasets", "read", "core"})
async def wait_for_datasets(
    history_id: str,
    dataset_ids: list[str] | None = None,
    timeout_seconds: int = 30,
) -> GalaxyResult:
    """
    Wait up to about timeout_seconds (at most 45) for a history's uploads or job outputs to
    finish. It then reports their states. Use it after starting uploads or jobs: call it
    again while data.done is false, and continue with the next step as soon as the inputs
    are ready, instead of asking the user to watch. Reads only; never changes Galaxy.

    Without dataset_ids it waits for the datasets that were still processing when the call
    began, so datasets added meanwhile do not extend the wait.

    Args:
        history_id: Encoded id of the history that holds the datasets
        dataset_ids: Encoded dataset (hda) ids to wait for, at most 200; not collection
            ids -- for a collection, call get_run_status for the run that writes it. Omit
            to wait for every dataset in the history that is still
            processing.
        timeout_seconds: About how long to wait in this call, 1-45 seconds; default 30

    Returns:
        GalaxyResult with data.done (nothing is still processing), ready, processing, failed
        (datasets in error, failed_metadata, paused or discarded), empty (finished with no
        data), deferred (not ready: no data fetched yet), missing (requested ids not among the
        history's non-deleted datasets you can access), waited_seconds and items (the
        datasets that are not ready, at most 50, as id, hid, name and state)
    """
    if isinstance(timeout_seconds, bool) or not 1 <= timeout_seconds <= 45:
        raise ValueError(
            f"timeout_seconds must be 1 to 45; {timeout_seconds} was given. Nothing was sent to "
            "Galaxy."
        )
    if dataset_ids is not None and not 1 <= len(dataset_ids) <= _WAIT_MAX_IDS:
        raise ValueError(
            f"dataset_ids takes 1 to {_WAIT_MAX_IDS} ids; {len(dataset_ids)} were given. Omit it "
            "to wait for every dataset still processing. Nothing was sent to Galaxy."
        )
    _check_id(history_id, "get_histories reports them")
    for dataset_id in dataset_ids or []:
        _check_id(
            dataset_id,
            "get_history_contents reports them",
            "not a dataset id. Pass each dataset's id as get_history_contents reports it.",
        )
    # One Galaxy for the whole wait, even if the session reconnects while it sleeps.
    gi: GalaxyInstance = ensure_connected()["gi"]

    started = time.monotonic()
    # Galaxy decodes an id in either case and answers in lowercase: each id once, as answered.
    wanted = None if dataset_ids is None else list(dict.fromkeys(i.lower() for i in dataset_ids))
    summary = None
    timed_out = False
    # A read still out at the timeout is left behind: the last complete one stands.
    with anyio.move_on_after(timeout_seconds) as waiting:
        while True:
            try:
                datasets = await _wait_read(gi, history_id, wanted, started + timeout_seconds)
            except _WaitOutOfTimeError:
                timed_out = True
                break
            if wanted is None:
                wanted = [d["id"] for d in datasets if _wait_pending(d["state"])]
            elapsed = time.monotonic() - started
            summary = _wait_summary(datasets, wanted, math.floor(elapsed + 0.5))
            if summary["done"] or elapsed + _WAIT_POLL_SECONDS > timeout_seconds:
                break
            await anyio.sleep(_WAIT_POLL_SECONDS)
    if summary is None:
        raise ValueError(
            f"Galaxy did not answer for every dataset within {timeout_seconds}s. "
            f"{_WAIT_UNCONFIRMED}"
        )
    if waiting.cancelled_caught or timed_out:
        summary["waited_seconds"] = timeout_seconds
    return GalaxyResult(
        data=summary,
        success=True,
        message=_wait_message(summary, everything=dataset_ids is None),
    )


@mcp.tool(tags={"workflows", "read", "extended"})
def get_invocations(
    invocation_id: str | None = None,
    workflow_id: str | None = None,
    history_id: str | None = None,
    limit: int | None = None,
    view: str = "collection",
    step_details: bool = False,
    offset: int = 0,
    sort_by: str | None = None,
    sort_desc: bool | None = None,
    include_terminal: bool = True,
) -> GalaxyResult:
    """
    View workflow invocations in Galaxy

    Args:
        invocation_id: Specific workflow invocation ID to view - a hexadecimal hash string
                      (a 16-character hex string, optional)
        workflow_id: Filter invocations by workflow ID - a hexadecimal hash string
                    (a 16-character hex string, optional)
        history_id: Filter invocations by history ID - a hexadecimal hash string
                   (a 16-character hex string, optional)
        limit: Maximum number of invocations to return, at most 100 -- Galaxy's
               invocation index serves no larger page, so page with offset to see
               more. Leave it unset and none is sent, so Galaxy applies its own
               default of 20 -- not "no limit".
        view: Level of detail to return - 'element' for detailed or 'collection' for summary
             (default: 'collection')
        step_details: Include details on individual workflow steps -- each step's
                     jobs. Applies to one invocation by id, and to a listing when
                     view is 'element' (default: False)
        offset: Number of invocations to skip before the page starts, for walking a
                listing longer than one page of limit (default: 0)
        sort_by: Order the listing by 'create_time' or 'update_time'. Left unset,
                 Galaxy's own order applies, which is newest first (optional)
        sort_desc: With sort_by, True orders newest first and False oldest first.
                   Left unset, Galaxy's own direction applies (optional)
        include_terminal: Whether invocations that have finished -- scheduled,
                          failed or cancelled -- are listed. False keeps only the
                          ones still in flight (default: True)

    Galaxy's `state` describes scheduling only -- it says completed for a run whose
    jobs failed. One invocation by id also carries `job_states`, how many of its jobs
    are in each state, and `outcome` (failing, failed, cancelled, completed, or Galaxy's
    state while that is all the jobs say) for what the run amounted to; both are left
    out when Galaxy's jobs summary cannot be read. Get an invocation by id to learn its
    outcome.

    Returns:
        GalaxyResult with workflow invocation information in data field
    """
    if invocation_id:
        # Not an id, not a request: see _is_encoded_id for what a stray "." would turn into.
        if not _is_encoded_id(invocation_id):
            raise ValueError(_not_a_galaxy_id("Invocation", invocation_id, "get_invocations()"))
    else:
        # Galaxy answers a limit above 100 with a 400 validation error. Refused here
        # instead, before anything is sent and in the same words the other windowed
        # listings use, which name the cap and the offset to page past it.
        if limit is not None:
            _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["get_invocations"])
        elif offset < 0:
            raise ValueError(f"offset must be 0 or greater (got {offset})")

    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # If invocation_id is provided, get details of a specific invocation
        if invocation_id:
            if step_details:
                # show_invocation takes no step_details, and without it Galaxy answers
                # with every step's jobs list empty. Same client call underneath, so
                # the request, retries and failure wording match show_invocation's.
                invocation = gi.invocations._get(
                    url=gi.invocations._make_url(invocation_id),
                    params={"step_details": "true"},
                )
            else:
                invocation = gi.invocations.show_invocation(invocation_id)
            _refuse_error_body("Get workflow invocations", invocation)
            # The same check get_job_details makes: the reply has to be this invocation's
            # record, not merely a 200 from somewhere under /api/invocations.
            if not _is_this_record(invocation, invocation_id):
                raise ValueError(_not_that_record("invocation", invocation_id))
            return GalaxyResult(
                data=_with_outcome(invocation, _job_states(gi, invocation_id)),
                success=True,
                message=f"Retrieved invocation '{invocation_id}'",
            )

        # Otherwise get a list of invocations with optional filters. bioblend's
        # get_invocations builds this same request but takes no sort parameters, so
        # the params are assembled here the way it assembles them -- a blank filter is
        # no filter, limit and offset only when asked for -- and sent through the same
        # client call, so retries and failure wording are unchanged.
        params: dict[str, Any] = {
            "include_terminal": include_terminal,
            "view": view,
            "step_details": step_details,
        }
        if workflow_id:
            params["workflow_id"] = workflow_id
        if history_id:
            params["history_id"] = history_id
        if limit is not None:
            params["limit"] = limit
        if offset:
            params["offset"] = offset
        if sort_by:
            params["sort_by"] = sort_by
        if sort_desc is not None:
            params["sort_desc"] = sort_desc
        invocations = gi.invocations._get(params=params)
        _refuse_error_body("Get workflow invocations", invocations)
        return GalaxyResult(
            data=invocations,
            success=True,
            message=f"Retrieved {len(invocations)} workflow invocations",
            count=len(invocations),
        )
    except ValueError:
        # Already the refusal above, which says more than the wrapper below would.
        raise
    except Exception as e:
        raise ValueError(f"Failed to get workflow invocations: {str(e)}") from e


@lru_cache(maxsize=1)
def get_manifest_json() -> list[dict[str, Any]]:
    response = requests.get("https://iwc.galaxyproject.org/workflow_manifest.json")
    response.raise_for_status()
    manifest = response.json()
    return manifest


def _fetch_iwc_workflows() -> GalaxyResult:
    """Fetch all workflows from IWC manifest.

    Shared helper called by get_iwc_workflows and other IWC functions.
    Extracted to avoid relying on fastmcp's FunctionTool.fn attribute,
    which is unavailable in fastmcp >= 3.0.0 (decorator_mode="function").
    """
    manifest = get_manifest_json()
    all_workflows = []
    for entry in manifest:
        if "workflows" in entry:
            all_workflows.extend(entry["workflows"])

    return GalaxyResult(
        data=all_workflows,
        success=True,
        message=f"Retrieved {len(all_workflows)} workflows from IWC",
        count=len(all_workflows),
    )


@mcp.tool(tags={"iwc", "read", "niche"})
def get_iwc_workflows(limit: int = 20, offset: int = 0) -> GalaxyResult:
    """
    List workflows published by the IWC (Intergalactic Workflow Commission).

    Returns one page of workflow summaries - the same shape search_iwc_workflows
    returns - not the raw manifest entries. A single raw entry carries the whole
    workflow definition: median ~50 KB, largest ~500 KB, so even one of them can
    overflow an MCP client's output limit. Use get_iwc_workflow_details(trs_id) for
    the full record.

    Args:
        limit: Maximum workflows to return per page (default 20, max 100). A page
               is also cut short when it would not fit the output budget.
        offset: Skip this many workflows (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult with this page of workflow summaries in data (trsID, name,
        description, tags, readme_summary, step_count, authors, categories,
        license, tools_used), the page size in count, and the IWC total in
        pagination.total_items

    NEXT STEPS:
    - Narrow the list: search_iwc_workflows(query) or recommend_iwc_workflows(intent)
    - Full record for one: get_iwc_workflow_details(trs_id)
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["get_iwc_workflows"])

    try:
        all_workflows = _fetch_iwc_workflows().data
        return _budgeted_page(
            all_workflows,
            limit=limit,
            offset=offset,
            noun="workflows",
            project=_enrich_workflow_result,
            build=lambda summaries, pagination: GalaxyResult(
                data=summaries,
                success=True,
                message=(f"Retrieved {len(summaries)} of {len(all_workflows)} workflows from IWC"),
                count=len(summaries),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(f"Failed to fetch IWC workflows: {str(e)}") from e


def _extract_tool_names_from_steps(steps: dict) -> list[str]:
    """Extract unique tool names from workflow steps, first use first.

    The order the steps are walked in is the order the names come out in, and a
    JSON object has no order the two servers agree on, so it is stated rather than
    inherited: steps are visited by numeric key ascending for keys that are
    non-negative integers written canonically (no leading zeros, no sign), then the
    remaining keys in the order they arrived.
    """
    tool_names = []
    seen = set()

    for _, step_data in steps_in_order(steps):
        if not isinstance(step_data, dict):
            continue

        # Get tool_id from step
        tool_id = step_data.get("tool_id")
        if tool_id:
            # Extract the base tool name (handle toolshed format)
            # e.g., "toolshed.g2.bx.psu.edu/repos/iuc/fastqc/fastqc/0.73" -> "fastqc"
            parts = tool_id.split("/")
            # Toolshed format - get the tool name (second to last part usually)
            tool_name = parts[-2] if len(parts) > 1 else tool_id

            if tool_name and tool_name not in seen:
                tool_names.append(tool_name)
                seen.add(tool_name)

    return tool_names


def _enrich_workflow_result(workflow: dict[str, Any], include_full_readme: bool = False) -> dict:
    """Enrich a workflow entry with additional metadata."""
    definition = workflow.get("definition", {})

    # Basic fields
    result = {
        "trsID": workflow.get("trsID", ""),
        "name": definition.get("name", ""),
        "description": definition.get("annotation", ""),
        "tags": definition.get("tags", []),
    }

    # Readme
    readme = workflow.get("readme", "")
    if include_full_readme:
        result["readme"] = readme
    result["readme_summary"] = _clean_readme_summary(readme)

    # Step count
    steps = definition.get("steps", {})
    result["step_count"] = len(steps) if isinstance(steps, dict) else 0

    # Authors
    creators = definition.get("creator", [])
    if isinstance(creators, list):
        result["authors"] = [
            {"name": c.get("name", ""), "orcid": c.get("identifier", "")}
            for c in creators
            if isinstance(c, dict)
        ]
    else:
        result["authors"] = []

    # Categories (from manifest entry, not definition)
    result["categories"] = workflow.get("categories", [])

    # License
    result["license"] = definition.get("license", "")

    # Tool names from steps
    if isinstance(steps, dict):
        result["tools_used"] = _extract_tool_names_from_steps(steps)
    else:
        result["tools_used"] = []

    return result


@mcp.tool(tags={"iwc", "read", "niche"})
def search_iwc_workflows(query: str, limit: int = 20, offset: int = 0) -> GalaxyResult:
    """
    Search for workflows in the IWC (Intergalactic Workflow Commission) manifest.

    IWC hosts curated, best-practice workflows for common bioinformatics analyses.
    This function searches across workflow names, descriptions, tags, and readmes.
    Results are paginated: pagination.total_items is how many workflows matched,
    pagination.next_offset is where the next page starts.

    RECOMMENDED WORKFLOW:
    1. Search for workflows matching your analysis need
    2. Review the results - check step_count for complexity, readme_summary for details
    3. Call get_iwc_workflow_details(trs_id) for full information
    4. Import with import_workflow_from_iwc(trs_id)
    5. Run with invoke_workflow()

    Args:
        query: Search query (case-insensitive). Matches against:
               - Workflow name (e.g., "RNA-seq")
               - Description/annotation
               - Tags (e.g., "assembly", "transcriptomics")
        limit: Maximum workflows to return per page (default 20, max 100). A broad
               query matches most of the 123-workflow corpus, which is ~184 KB
               unpaged and more than an MCP client will pass through intact.
        offset: Skip this many matches (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult with this page of matching workflows in data field.
        Each workflow includes:
        - trsID: Unique identifier for importing
        - name: Human-readable workflow name
        - description: Brief annotation
        - tags: Category tags
        - readme_summary: First 300 chars of documentation
        - step_count: Number of workflow steps (complexity indicator)
        - authors: List of {name, orcid} for creators
        - categories: High-level category classifications
        - tools_used: List of tool names used in the workflow

    Example:
        >>> search_iwc_workflows("rna-seq")
        GalaxyResult(
            data=[{
                "trsID": "#workflow/github.com/iwc-workflows/rnaseq-pe/main",
                "name": "RNA-Seq PE",
                "description": "Paired-end RNA-seq analysis",
                "tags": ["transcriptomics", "RNAseq"],
                "readme_summary": "This workflow performs standard RNA-seq...",
                "step_count": 15,
                "authors": [{"name": "IWC", "orcid": ""}],
                "categories": ["Transcriptomics"],
                "tools_used": ["fastqc", "hisat2", "featurecounts"]
            }],
            count=5,
            message="Found 5 IWC workflows matching 'rna-seq', returning 5"
        )

    NEXT STEPS:
    - Get full details: get_iwc_workflow_details(trs_id)
    - Import to Galaxy: import_workflow_from_iwc(trs_id)
    - For semantic search: recommend_iwc_workflows("I have RNA-seq data...")
    - For the next page: search_iwc_workflows(query, offset=pagination.next_offset)
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["search_iwc_workflows"])

    try:
        # Get the full manifest
        iwc_result = _fetch_iwc_workflows()
        manifest = iwc_result.data

        # Filter workflows based on the search query
        matches = []
        query_lower = query.lower()

        for workflow in manifest:
            # Check if query matches name, description or tags (case-insensitive)
            definition = workflow.get("definition", {})
            name = definition.get("name", "")
            description = definition.get("annotation", "")
            tags = definition.get("tags", [])
            readme = workflow.get("readme", "")

            # Lowercase for matching
            name_lower = name.lower()
            description_lower = description.lower()
            tags_lower = [tag.lower() for tag in tags]
            readme_lower = readme.lower()

            if (
                query_lower in name_lower
                or query_lower in description_lower
                or (tags_lower and any(query_lower in tag for tag in tags_lower))
                or query_lower in readme_lower
            ):
                matches.append(workflow)

        # The manifest is a single static JSON document, so the window is applied
        # here; enriching only the page keeps the per-match work off the other pages.
        return _budgeted_page(
            matches,
            limit=limit,
            offset=offset,
            noun="workflows",
            project=_enrich_workflow_result,
            build=lambda results, pagination: GalaxyResult(
                data=results,
                success=True,
                message=(
                    f"Found {len(matches)} IWC workflows matching '{query}', "
                    f"returning {len(results)}"
                ),
                count=len(results),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(f"Failed to search IWC workflows: {str(e)}") from e


@mcp.tool(tags={"iwc", "read", "niche"})
def get_iwc_workflow_details(trs_id: str) -> GalaxyResult:
    """
    Get comprehensive details about a specific IWC workflow before importing.

    Use this to examine a workflow's full documentation, inputs, and complexity
    before deciding to import it into your Galaxy instance.

    RECOMMENDED WORKFLOW:
    1. Search workflows with search_iwc_workflows() or recommend_iwc_workflows()
    2. Call this function with the trsID to get full details
    3. Review the readme and inputs to ensure it fits your needs
    4. Import with import_workflow_from_iwc(trs_id)

    Args:
        trs_id: The TRS (Tool Registry Service) ID from search results.
                Format: "#workflow/github.com/iwc-workflows/<name>/<branch>"
                Example: "#workflow/github.com/iwc-workflows/rnaseq-pe/main"

    Returns:
        GalaxyResult with comprehensive workflow information:
        - trsID: Unique identifier
        - name: Human-readable name
        - description: Brief annotation
        - readme: Full markdown documentation (the real docs!)
        - tags: Category tags
        - categories: High-level classifications
        - authors: List of {name, orcid} for creators
        - license: License identifier (e.g., "MIT")
        - step_count: Total number of workflow steps
        - tools_used: List of tool names used in the workflow
        - inputs: List of workflow input definitions
        - outputs: List of workflow output definitions
        - updated: Last update timestamp (if available)

    Example:
        >>> get_iwc_workflow_details("#workflow/github.com/iwc-workflows/rnaseq-pe/main")
        GalaxyResult(
            data={
                "trsID": "#workflow/github.com/iwc-workflows/rnaseq-pe/main",
                "name": "RNA-Seq PE",
                "readme": "# RNA-Seq Paired-End Workflow\\n\\nThis workflow...",
                "step_count": 15,
                "tools_used": ["fastqc", "hisat2", "featurecounts", "deseq2"],
                "inputs": [
                    {"name": "PE reads", "type": "data_collection_input"},
                    {"name": "Reference genome", "type": "data_input"}
                ],
                ...
            },
            message="Retrieved details for workflow 'RNA-Seq PE'"
        )

    NEXT STEPS:
    - Import workflow: import_workflow_from_iwc(trs_id)
    - After import, run with: invoke_workflow(workflow_id, inputs)

    ERROR HANDLING:
    - "Workflow not found": Check trsID spelling, use search_iwc_workflows() first
    """
    try:
        # Get the full manifest
        iwc_result = _fetch_iwc_workflows()
        manifest = iwc_result.data

        # Find the specified workflow
        workflow = None
        for wf in manifest:
            if wf.get("trsID") == trs_id:
                workflow = wf
                break

        if not workflow:
            raise ValueError(
                f"Workflow with trsID '{trs_id}' not found in IWC manifest. "
                "Check the trsID format and use search_iwc_workflows() to find valid IDs."
            )

        # Get enriched result with full readme
        result = _enrich_workflow_result(workflow, include_full_readme=True)

        # Add inputs and outputs from definition
        definition = workflow.get("definition", {})
        steps = definition.get("steps", {})

        # Extract inputs (steps with type input or without tool_id)
        inputs = []
        outputs = []

        # Stated order rather than the dict's own, for the reason spelled out on
        # steps_in_order: the two servers' objects do not agree on one.
        for step_id, step_data in steps_in_order(steps):
            if not isinstance(step_data, dict):
                continue

            step_type = step_data.get("type", "")

            # Input steps
            if step_type in ("data_input", "data_collection_input", "parameter_input"):
                inputs.append(
                    {
                        "name": step_data.get("label", f"Input {step_id}"),
                        "type": step_type,
                        "annotation": step_data.get("annotation", ""),
                    }
                )

            # Collect outputs from workflow outputs
            workflow_outputs = step_data.get("workflow_outputs", [])
            for wo in workflow_outputs:
                if isinstance(wo, dict):
                    outputs.append(
                        {
                            "name": wo.get("label", wo.get("output_name", "")),
                            "step": step_data.get("label", f"Step {step_id}"),
                        }
                    )

        result["inputs"] = inputs
        result["outputs"] = outputs

        # Add updated timestamp if available
        result["updated"] = workflow.get("updated", "")

        return GalaxyResult(
            data=result,
            success=True,
            message=f"Retrieved details for workflow '{result['name']}'",
        )
    except Exception as e:
        raise ValueError(f"Failed to get IWC workflow details: {str(e)}") from e


def _tokenize_for_search(text: str) -> list[str]:
    """Tokenize text for BM25 search, filtering stop words."""
    import re

    stop_words = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "have",
        "want",
        "data",
        "this",
        "that",
        "are",
        "was",
        "will",
    }
    return [
        word.lower()
        for word in re.findall(r"\b[a-zA-Z]{2,}\b", text)
        if word.lower() not in stop_words
    ]


@mcp.tool(tags={"iwc", "read", "niche"})
def recommend_iwc_workflows(intent: str, limit: int = 5) -> GalaxyResult:
    """
    Semantic search for IWC workflows based on natural language description.

    Use this when you have a general analysis goal and want to find the best
    matching workflows. Uses BM25 ranking to search across names, descriptions,
    readmes, tags, and tool names.

    RECOMMENDED WORKFLOW:
    1. Describe your analysis goal in natural language
    2. Review ranked recommendations with match explanations
    3. Get details for promising workflows: get_iwc_workflow_details(trs_id)
    4. Import the best match: import_workflow_from_iwc(trs_id)

    Args:
        intent: Natural language description of your analysis goal.
                Examples:
                - "I have paired-end RNA-seq data and want differential expression"
                - "Assemble a bacterial genome from nanopore reads"
                - "Variant calling from whole exome sequencing data"
                - "Quality control for Illumina sequencing data"
        limit: Maximum number of recommendations to return (default 5, max 25)

    Returns:
        GalaxyResult with ranked workflow recommendations. Each includes:
        - All fields from search_iwc_workflows
        - match_score: BM25 relevance score (higher is better)

    Example:
        >>> recommend_iwc_workflows("differential expression from RNA-seq", limit=3)
        GalaxyResult(
            data=[{
                "trsID": "#workflow/github.com/iwc-workflows/rnaseq-pe/main",
                "name": "RNA-Seq PE",
                "description": "Paired-end RNA-seq differential expression",
                "match_score": 12.5,
                "readme_summary": "...",
                "step_count": 15,
                ...
            }],
            count=3,
            message="Found 3 workflows matching your intent"
        )

    NEXT STEPS:
    - Get full details: get_iwc_workflow_details(trs_id)
    - Import top choice: import_workflow_from_iwc(trs_id)

    TIP: Be specific in your intent. "RNA-seq" will match many workflows,
    but "differential expression RNA-seq human samples" will rank better.
    """
    # Without this a negative limit silently drops results via Python's slice rules.
    _validate_pagination(
        limit, 0, max_limit=MAX_PAGE_SIZE["recommend_iwc_workflows"], pageable=False
    )

    try:
        from rank_bm25 import BM25Okapi

        # Get the full manifest
        iwc_result = _fetch_iwc_workflows()
        manifest = iwc_result.data

        if not manifest:
            return GalaxyResult(
                data=[],
                success=True,
                message="No workflows in IWC manifest",
                count=0,
            )

        # Build corpus from workflow text
        corpus: list[list[str]] = []
        for workflow in manifest:
            definition = workflow.get("definition", {})
            steps = definition.get("steps", {})

            # Combine all searchable text
            text_parts = [
                definition.get("name", ""),
                definition.get("name", ""),  # Weight name higher by including twice
                definition.get("annotation", ""),
                " ".join(definition.get("tags", [])),
                workflow.get("readme", ""),
                " ".join(_extract_tool_names_from_steps(steps)),
            ]
            doc_text = " ".join(text_parts)
            corpus.append(_tokenize_for_search(doc_text))

        # Build BM25 index
        bm25 = BM25Okapi(corpus)

        # Tokenize query and get scores
        query_tokens = _tokenize_for_search(intent)
        if not query_tokens:
            return GalaxyResult(
                data=[],
                success=True,
                message="No searchable terms in query",
                count=0,
            )

        scores = bm25.get_scores(query_tokens)

        # Pair workflows with scores and filter zero scores
        scored_workflows = [
            (workflow, score)
            for workflow, score in zip(manifest, scores, strict=False)
            if score > 0
        ]

        # Sort by score descending and take top N
        scored_workflows.sort(key=lambda x: x[1], reverse=True)

        def with_score(scored: tuple[dict[str, Any], float]) -> dict[str, Any]:
            workflow, score = scored
            enriched = _enrich_workflow_result(workflow)
            enriched["match_score"] = round(score, 2)
            return enriched

        wanted = min(limit, len(scored_workflows))
        # No pagination block, because there is no offset to page with: a ranking that
        # will not fit is cut from the bottom, and the message says so without claiming
        # the dropped entries scored lower -- ties are common with short queries.
        return _budgeted_page(
            scored_workflows,
            limit=limit,
            offset=0,
            noun="workflows",
            project=with_score,
            build=lambda results, _pagination: GalaxyResult(
                data=results,
                success=True,
                message=(
                    f"Found {len(results)} workflows matching your intent"
                    + (
                        "; additional matches were dropped to fit the output budget"
                        if len(results) < wanted
                        else ""
                    )
                ),
                count=len(results),
            ),
        )
    except Exception as e:
        raise ValueError(f"Failed to recommend IWC workflows: {str(e)}") from e


@mcp.tool(tags={"iwc", "write", "niche"})
def import_workflow_from_iwc(trs_id: str) -> GalaxyResult:
    """
    Import a workflow from IWC to the user's Galaxy instance

    Args:
        trs_id: TRS ID of the workflow in the IWC manifest

    Returns:
        GalaxyResult with imported workflow information in data field
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # Get the workflow manifest
        iwc_result = _fetch_iwc_workflows()
        manifest = iwc_result.data

        # Find the specified workflow
        workflow = None
        for wf in manifest:
            if wf.get("trsID") == trs_id:
                workflow = wf
                break

        if not workflow:
            raise ValueError(
                f"Workflow with trsID '{trs_id}' not found in IWC manifest. "
                "Check the trsID format and that it exists in the IWC. "
                "You can search workflows using search_iwc_workflows() first."
            )

        # Extract the workflow definition
        workflow_definition = workflow.get("definition")
        if not workflow_definition:
            raise ValueError(
                f"No definition found for workflow with trsID '{trs_id}'. "
                "The workflow exists but has no valid definition. "
                "This may be a problem with the IWC manifest."
            )

        # Import the workflow into Galaxy
        imported_workflow = gi.make_post_request(
            f"{gi.url}/workflows", payload={"workflow": workflow_definition}
        )
        return GalaxyResult(
            data=imported_workflow,
            success=True,
            message=f"Successfully imported workflow '{trs_id}'",
        )
    except Exception as e:
        raise ValueError(f"Failed to import workflow from IWC: {str(e)}") from e


def _missing_tools(workflow: Any, found: list[str] | None = None) -> list[str]:
    """The tools a workflow's export marks as not installed, its subworkflows included.

    Galaxy's export gives each step ``errors: module.get_errors()``, and a tool step has
    one only when no version of its tool is installed (ToolModule.get_errors).
    """
    found = [] if found is None else found
    steps = workflow.get("steps") if isinstance(workflow, dict) else None
    for step in steps.values() if isinstance(steps, dict) else []:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool_id") or step.get("tool_uuid")
        if step.get("type") == "tool" and step.get("errors") and tool and tool not in found:
            found.append(tool)
        _missing_tools(step.get("subworkflow"), found)
    return found


@mcp.tool(tags={"workflows", "write", "extended"})
def import_workflow(definition: dict[str, Any] | str, fill_defaults: bool = False) -> GalaxyResult:
    """
    Import a workflow from its definition into the user's Galaxy instance. The stored
    workflow takes the name the definition gives it, and it stays private. Each call creates
    a new stored workflow, so a retry makes a duplicate; an embedded GalaxyUserTool step also
    becomes a new user-defined tool each time, unless its tool_uuid names one the user
    already has. Galaxy imports a workflow whose tools it does not have; missing_tools in the
    result names them, and invoking the workflow fails until they are installed.

    Args:
        definition: The workflow as Galaxy's native .ga dict or a Format2 (gxformat2) dict, the
            same as a JSON object string, or Format2 YAML text (class: GalaxyWorkflow).
            Embedded user-defined tools are created if the user is allowed to.
        fill_defaults: Have Galaxy fill each tool parameter the definition leaves unset with
            its default while storing it, so the stored workflow carries complete tool state.
            Galaxy 26.2 and later fill them at run time anyway; an older Galaxy runs the
            workflow without it only with allow_tool_state_corrections on invoke_workflow.

    Returns:
        GalaxyResult with Galaxy's record of the imported workflow in data, plus missing_tools:
        the ids of the tools it uses that this Galaxy does not have, or null if they could
        not be checked.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    workflow: dict[str, Any] | None = None
    if isinstance(definition, str) and "GalaxyWorkflow" in definition:
        try:
            json.loads(definition)
        except json.JSONDecodeError:
            # Galaxy's own rule for workflow text (api/workflows.py, __api_import_from_archive):
            # not JSON and naming GalaxyWorkflow is Format2 YAML, which it converts itself.
            workflow = {"yaml_content": definition}
    if workflow is None:
        workflow = _coerce_optional_json_dict(definition, "definition")
    if not workflow:
        raise ValueError("definition must be a workflow object (a .ga or Format2 dict)")

    try:
        imported = gi.make_post_request(
            f"{gi.url}/workflows", payload={"workflow": workflow, "fill_defaults": fill_defaults}
        )
    except Exception as e:
        raise ValueError(f"Failed to import workflow: {str(e)}") from e

    # Galaxy stores a workflow whose tools it lacks and leaves them out of its answer
    # (managers/workflows.py, missing_tool_tups), so they are read back off the export.
    # The workflow is stored by now: a failure here must not read as a failed import.
    missing: list[str] | None
    try:
        # style=ga: a plain export follows the admin's default_workflow_export_format,
        # and a Format2 one carries no step errors to read.
        response = gi.make_get_request(
            f"{gi.url}/workflows/{imported['id']}/download", params={"style": "ga"}
        )
        response.raise_for_status()
        exported = response.json()
        missing = _missing_tools(exported) if "a_galaxy_workflow" in exported else None
    except Exception:  # noqa: BLE001
        missing = None
    name = imported.get("name")
    if missing is None:
        message = f"Imported workflow '{name}'; its tools could not be checked"
    elif missing:
        message = (
            f"Imported workflow '{name}', but this Galaxy does not have {len(missing)} of its "
            f"tools ({', '.join(missing)}); invoking it fails until they are installed"
        )
    else:
        message = f"Imported workflow '{name}'"
    return GalaxyResult(data={**imported, "missing_tools": missing}, success=True, message=message)


def _as_hids(values: list[int | str] | None, field: str) -> list[int]:
    """History item numbers as integers, refusing anything that is not one.

    Galaxy reads ``dataset_ids`` and ``dataset_collection_ids`` of its extraction form with
    ``int()`` (workflow/extract.py): they are hids. An encoded id passed there is the likely
    mistake, and Galaxy would answer it with a parse failure rather than an explanation.
    """
    hids: list[int] = []
    for value in values or []:
        number: int | None = None
        if isinstance(value, bool):
            number = None
        elif isinstance(value, int):
            number = value
        elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
            number = int(value.strip())
        if number is None or number < 1:
            raise ValueError(
                f"{field} must be history item numbers (hid, a positive integer such as 3), "
                f"got {json.dumps(value, ensure_ascii=False)}. get_history_contents lists "
                "each item's hid. Nothing was sent to Galaxy."
            )
        hids.append(number)
    return hids


@mcp.tool(tags={"workflows", "write", "extended"})
def extract_workflow_from_history(
    history_id: str,
    workflow_name: str,
    job_ids: list[str] | None = None,
    dataset_hids: list[int | str] | None = None,
    collection_hids: list[int | str] | None = None,
) -> GalaxyResult:
    """
    Turn jobs already run in a history into a stored workflow, so the same chain of tools
    can be invoked on other inputs instead of being re-run sample by sample.

    Each listed job and each listed input becomes one step; a job's outputs feed the later
    listed jobs that read them.

    The steps are made in this order: the datasets in dataset_hids as listed, then the
    collections in collection_hids, then the jobs. Galaxy names every dataset input "Input
    Dataset" and every collection input "Input Dataset Collection", so with several inputs
    that order is all that says which of the workflow's input slots came from which hid.

    Args:
        history_id: Encoded id of the history to extract from
        workflow_name: Name for the new stored workflow
        job_ids: Encoded ids of the jobs that become tool steps, in the order to extract
                 them; get_job_details and list_jobs report them. A job not from
                 history_id is refused. Without any, the workflow has no tool steps.
        dataset_hids: History item numbers (the hid get_history_contents lists, not encoded
                      ids) of the datasets that become the workflow's dataset inputs -- the
                      ones the jobs read that another run would replace. A dataset a listed
                      job reads that is neither here nor produced by a listed job is left as
                      an unconnected step input. Galaxy does not check these: a hid that is
                      not in the history still becomes an input step.
        collection_hids: History item numbers (hid) of the dataset collections that become
                         the workflow's collection inputs; a hid that is not a collection is
                         refused by Galaxy.

    Returns:
        GalaxyResult whose data carries the new workflow's workflow_id and name,
        steps_requested, what was named, and Galaxy's record under workflow.
    """
    # Checked before connecting, the way the other server checks before sending: Galaxy
    # would accept an extraction that names nothing and store a workflow with no steps.
    name = workflow_name.strip()
    if name == "":
        raise ValueError("workflow_name must not be empty. Nothing was sent to Galaxy.")
    jobs = list(job_ids or [])
    if any(job.strip() == "" for job in jobs):
        raise ValueError(
            "job_ids must be encoded job ids; one of them is empty. Nothing was sent to Galaxy."
        )
    datasets = _as_hids(dataset_hids, "dataset_hids")
    collections = _as_hids(collection_hids, "collection_hids")
    if not jobs and not datasets and not collections:
        raise ValueError(
            "Nothing to extract: name at least one job (job_ids) or one input "
            "(dataset_hids, collection_hids). Galaxy would otherwise store a workflow with "
            "no steps. Nothing was sent to Galaxy."
        )

    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # POST /api/workflows with from_history_id. bioblend's dataset_hids and
        # dataset_collection_hids go out as Galaxy's dataset_ids and dataset_collection_ids,
        # which are hids despite the name; job_ids are encoded ids Galaxy decodes itself.
        workflow = gi.workflows.extract_workflow_from_history(
            history_id,
            name,
            job_ids=jobs,
            dataset_hids=datasets,  # type: ignore[arg-type]
            dataset_collection_hids=collections,  # type: ignore[arg-type]
        )
        workflow_id = str(workflow["id"])
        recorded_name = workflow.get("name")
        recorded_name = recorded_name if isinstance(recorded_name, str) else None
        return GalaxyResult(
            data={
                "workflow_id": workflow_id,
                "name": recorded_name,
                "steps_requested": {
                    "tool_steps": len(jobs),
                    "dataset_inputs": len(datasets),
                    "collection_inputs": len(collections),
                },
                "history_id": history_id,
                "job_ids": jobs,
                "dataset_hids": datasets,
                "collection_hids": collections,
                "workflow": workflow,
            },
            success=True,
            message=(
                f"Extracted workflow '{recorded_name or workflow_id}' (id {workflow_id}) from "
                f"history {history_id}: {len(jobs)} tool step(s) from the listed jobs, "
                f"{len(datasets)} dataset input(s) and {len(collections)} collection input(s)."
            ),
        )
    except Exception as e:
        raise ValueError(
            format_error(
                "Extract workflow from history",
                e,
                {"history_id": history_id, "workflow_name": workflow_name},
            )
        ) from e


@mcp.tool(tags={"workflows", "read", "extended"})
def list_workflows(
    name: str | None = None,
    published: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> GalaxyResult:
    """
    List workflows available in the Galaxy instance, one page at a time

    Args:
        name: Filter workflows by name (optional)
        published: Include published workflows (default: False, shows only user workflows)
        limit: Maximum workflows to return per page (default 50, max 200). A page
               is also cut short when it would not fit the output budget.
        offset: Skip this many workflows (default 0). Pass pagination.next_offset
                to walk to the following page.

    Returns:
        GalaxyResult with this page of workflows in data, the page size in count,
        and the total matching the filters in pagination.total_items

    NEXT STEPS:
    - Details for one: get_workflow_details(workflow_id)
    - Inputs it needs: get_workflow_input_template(workflow_id)
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["list_workflows"])
    state = ensure_connected()

    try:
        gi: GalaxyInstance = state["gi"]
        workflows = gi.workflows.get_workflows(name=name, published=published)
        # bioblend's get_workflows takes no limit/offset and filters name client-side,
        # so the window is applied here too.
        return _budgeted_page(
            workflows,
            limit=limit,
            offset=offset,
            noun="workflows",
            build=lambda page, pagination: GalaxyResult(
                data=page,
                success=True,
                message=f"Found {len(workflows)} workflows, returning {len(page)}",
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(
            format_error("List workflows", e, {"name": name, "published": published})
        ) from e


@mcp.tool(tags={"workflows", "read", "extended"})
def get_workflow_details(workflow_id: str, version: int | None = None) -> GalaxyResult:
    """
    Get detailed information about a specific workflow

    Args:
        workflow_id: ID of the workflow to get details for - a hexadecimal hash string
        version: Specific version of the workflow (optional, uses latest if not specified)

    Returns:
        GalaxyResult with workflow information including steps, inputs, and parameters in data field
    """
    state = ensure_connected()

    try:
        gi: GalaxyInstance = state["gi"]
        workflow = gi.workflows.show_workflow(workflow_id=workflow_id, version=version)
        return GalaxyResult(
            data=workflow,
            success=True,
            message=f"Retrieved details for workflow '{workflow.get('name', workflow_id)}'",
        )
    except Exception as e:
        raise ValueError(
            format_error(
                "Get workflow details", e, {"workflow_id": workflow_id, "version": version}
            )
        ) from e


def _resolve_workflow_slots(
    gi: GalaxyInstance,
    workflow_id: str,
    history_id: str | None = None,
    version: int | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, Any] | None]:
    """Resolve a workflow's input slots. Primary: style=run (webapp's source),
    behind our normalizer. Fallback: the .ga export. Returns
    (slots, provenance, run_model) -- run_model is the parsed style=run dict when
    that path was used, else None. ``version`` pins both reads to one stored
    version (0 is the oldest); None is the latest.
    """
    # instance=false: workflow_id here is a StoredWorkflow id (what show_workflow /
    # list_workflows hand back). instance=true reinterprets it as a Workflow-version
    # id and silently resolves a *different* workflow, so we'd template/validate the
    # wrong inputs.
    params = "style=run&instance=false"
    if history_id:
        params += f"&history_id={history_id}"
    if version is not None:
        params += f"&version={version}"
    try:
        resp = gi.make_get_request(f"{gi.url}/workflows/{workflow_id}/download?{params}")
        if resp.status_code == 200:
            run_model = resp.json()
            slots = normalize_run_model(run_model)
            if slots:
                return slots, "style=run", run_model
    except Exception as e:  # noqa: BLE001 -- fall back on any style=run failure
        logger.info("style=run unavailable for %s (%s); falling back to .ga", workflow_id, e)
    definition = gi.workflows.export_workflow_dict(workflow_id, version=version)
    return normalize_ga_steps(definition), "ga-fallback", None


@mcp.tool(tags={"workflows", "read", "extended"})
def get_workflow_input_template(
    workflow_id: str,
    history_id: str | None = None,
    verbose: bool = False,
    version: int | None = None,
) -> GalaxyResult:
    """Return a ready-to-fill template plus a run guide for a workflow.

    Call this before invoke_workflow. Each slot lists its label, expected source
    (hda/hdca), accepted datatypes, collection type, and -- for parameters --
    selectable `options` as [{label, value}]. On the `style=run` path these are
    Galaxy-resolved: reference-genome dbkeys come from the server regardless of
    history, and passing `history_id` additionally surfaces that history's
    compatible datasets as candidates. The legacy .ga fallback carries only the
    static restrictions baked into the workflow -- no server- or history-resolved
    values -- see `guide.notes`. `guide` carries a short description and provenance.
    Fill `inputs_template` (keyed by step_index) and invoke with
    `inputs_by="step_index|step_uuid"`. Pass `verbose=True` for the full readme
    and uncapped option lists. `warnings` flags legacy patterns. `version` pins
    every read to one stored version, counted the way get_workflow_details counts
    them (0 is the oldest); left out, the latest is templated. A version Galaxy
    does not have is Galaxy's own 400. A negative one is refused before anything
    is sent, because Galaxy would quietly serve some other version for it.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]
    if version is not None and version < 0:
        raise ValueError(
            f"version must be 0 or greater (got {version}); 0 is the oldest stored "
            "version and get_workflow_details counts up from there"
        )
    try:
        # Three independent best-effort reads of the same workflow: the run model
        # (_resolve_workflow_slots), the .ga export (legacy warnings), and
        # show_workflow (guide docs). All three are pinned to `version` when one is
        # given, so the slots of one version never meet the docs of another.
        slots, provenance, run_model = _resolve_workflow_slots(
            gi, workflow_id, history_id, version=version
        )
        try:
            definition = gi.workflows.export_workflow_dict(workflow_id, version=version)
            warnings = find_legacy_warnings(definition)
        except Exception:  # noqa: BLE001 -- warnings are best-effort
            warnings = []
        try:
            workflow_show = gi.workflows.show_workflow(workflow_id=workflow_id, version=version)
        except Exception:  # noqa: BLE001 -- guide docs are best-effort
            workflow_show = {}
        guide = build_guide(workflow_show, run_model, verbose)
        template = build_workflow_input_template(
            slots, warnings=warnings, guide=guide, verbose=verbose
        )
        return GalaxyResult(
            data=template,
            success=True,
            message=(
                f"Built an input template for workflow '{workflow_id}' "
                f"({len(slots)} slot(s), source: {provenance}). Fill inputs_template "
                f"and invoke with inputs_by='step_index|step_uuid'."
            ),
            count=len(slots),
        )
    except Exception as e:
        # The version joins the context only when one was asked for, so a call that
        # never named one fails in exactly the words it did before the parameter existed.
        context: dict[str, Any] = {"workflow_id": workflow_id}
        if version is not None:
            context["version"] = version
        raise ValueError(format_error("Get workflow input template", e, context)) from e


def _enrich_supplied_inputs(gi: GalaxyInstance, inputs: dict[str, Any]) -> dict[str, Any]:
    """Resolve each supplied {id,src} to the metadata validate_inputs needs."""
    enriched: dict[str, Any] = {}
    for key, value in (inputs or {}).items():
        if not (isinstance(value, dict) and "src" in value):
            enriched[key] = value
            continue
        entry = dict(value)
        try:
            if value["src"] == "hda":
                entry["ext"] = gi.datasets.show_dataset(value["id"]).get("extension")
            elif value["src"] == "hdca":
                coll = gi.dataset_collections.show_dataset_collection(value["id"])
                entry["collection_type"] = coll.get("collection_type")
                entry["element_extensions"] = sorted(
                    {
                        e.get("object", {}).get("extension")
                        for e in coll.get("elements", [])
                        if e.get("object", {}).get("extension")
                    }
                )
        except Exception:  # noqa: BLE001 -- unknown metadata -> validator stays permissive
            pass
        enriched[key] = entry
    return enriched


def _coerce_optional_json_dict(
    value: dict[str, Any] | str | None, name: str
) -> dict[str, Any] | None:
    """Coerce an optional dict argument that may arrive as a JSON string.

    Agents and some MCP clients pass nested arguments as a JSON string rather
    than a real object. Accept that at the call boundary so downstream code sees
    a dict: a blank string becomes None, a JSON object becomes a dict, and
    anything else (invalid JSON, or JSON that isn't an object) raises a clear,
    field-named error instead of failing obscurely deeper in.
    """
    if value is None or isinstance(value, dict):
        return value
    if not value.strip():
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"{name} must be a JSON object string or a dict, but got invalid JSON: {e}"
        ) from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"{name} must be a JSON object (a mapping), but the string parsed to "
            f"{type(parsed).__name__}."
        )
    return parsed


@mcp.tool(tags={"workflows", "write", "extended"})
def invoke_workflow(
    workflow_id: str,
    inputs: dict[str, Any] | str | None = None,
    params: dict[str, Any] | str | None = None,
    history_id: str | None = None,
    history_name: str | None = None,
    inputs_by: str = "step_index",
    parameters_normalized: bool = False,
    allow_tool_state_corrections: bool = False,
    version: int | None = None,
) -> GalaxyResult:
    """
    Invoke (run) a workflow with specified inputs and parameters

    Args:
        workflow_id: ID of the workflow to invoke - a hexadecimal hash string
        inputs: Mapping of workflow inputs to datasets. Format:
               {'step_index': {'id': 'dataset_id', 'src': 'hda'}} where src can be:
               - 'hda' for HistoryDatasetAssociation
               - 'hdca' for HistoryDatasetCollectionAssociation
               - 'ldda' for LibraryDatasetDatasetAssociation
               - 'ld' for LibraryDataset
        params: Tool parameter overrides as a nested dictionary
        history_id: ID of history to store workflow outputs (optional)
        history_name: Name for new history to create (ignored if history_id provided)
        inputs_by: How to identify workflow inputs - 'step_index', 'step_uuid', 'name', or
                  'step_index|step_uuid' (recommended; matches get_workflow_input_template)
        parameters_normalized: Whether parameters are already in normalized format
        allow_tool_state_corrections: Let Galaxy fill in or correct tool state it would
            otherwise refuse with "Workflow step has upgrade messages". Galaxy 26.2 and later
            give a parameter that is only left unset its default without this flag; it is
            still needed on an older Galaxy, and for a step whose tool version changed or
            whose stored value Galaxy has to replace
        version: Which stored version of the workflow to run (optional; the latest when
                omitted). Versions are numbered from 0, oldest first -- the number
                get_workflow_details reports as `version` and accepts back. Galaxy
                refuses a number past the newest with "Version does not exist". Must be
                0 or greater.

    Returns:
        GalaxyResult with workflow invocation information including invocation ID in data field
    """
    # Galaxy indexes its version list with this number, so a negative one would
    # silently run a version counted from the newest end rather than fail.
    if version is not None and version < 0:
        raise ValueError(
            f"version must be 0 or greater (got {version}); 0 is the oldest stored "
            "version and get_workflow_details counts up from there"
        )
    state = ensure_connected()

    inputs = _coerce_optional_json_dict(inputs, "inputs")
    params = _coerce_optional_json_dict(params, "params")

    try:
        gi: GalaxyInstance = state["gi"]

        # Preflight: validate supplied inputs against the workflow's slots.
        if inputs:
            try:
                slots, _prov, _run = _resolve_workflow_slots(gi, workflow_id, history_id, version)
                mapping = _get_datatypes_mapping(gi)
                supplied = _enrich_supplied_inputs(gi, inputs)
                verdict = validate_inputs(slots, supplied, mapping)
            except Exception:  # noqa: BLE001 -- never let preflight failure block a valid run
                verdict = {"rejects": [], "warnings": []}
            if verdict["rejects"]:
                template = build_workflow_input_template(slots, warnings=verdict["warnings"])
                lines = [
                    f"  - step {r['step_index']} ({r.get('label', '?')}): {r['reason']}"
                    for r in verdict["rejects"]
                ]
                retry_hint = (
                    "\n\nExpected input slots"
                    " (fill and retry with inputs_by='step_index|step_uuid'):\n"
                )
                raise WorkflowInputValidationError(
                    "Workflow inputs failed validation; not submitting:\n"
                    + "\n".join(lines)
                    + retry_hint
                    + json.dumps(template["slots"], indent=2, default=str)
                )

        resolved_inputs_by = cast(
            Literal["step_index|step_uuid", "step_index", "step_id", "step_uuid", "name"],
            inputs_by,
        )
        invocation = gi.workflows.invoke_workflow(
            workflow_id=workflow_id,
            inputs=inputs,
            params=params,
            history_id=history_id,
            history_name=history_name,
            inputs_by=resolved_inputs_by,
            parameters_normalized=parameters_normalized,
            allow_tool_state_corrections=allow_tool_state_corrections,
            version=version,
        )
        return GalaxyResult(
            data=invocation,
            success=True,
            message=f"Invoked workflow '{workflow_id}'",
        )
    except WorkflowInputValidationError:
        raise
    except Exception as e:
        hint = ""
        with contextlib.suppress(Exception):
            slots, _, _ = _resolve_workflow_slots(gi, workflow_id, history_id, version)
            hint = "\n\nWorkflow input slots:\n" + json.dumps(
                build_workflow_input_template(slots)["slots"], indent=2, default=str
            )
        # The version joins the context only when one was asked for, so an unpinned run
        # fails in exactly the words it did before the parameter existed.
        context: dict[str, Any] = {
            "workflow_id": workflow_id,
            "history_id": history_id,
            "history_name": history_name,
            "inputs_by": inputs_by,
        }
        if version is not None:
            context["version"] = version
        raise ValueError(format_error("Invoke workflow", e, context) + hint) from e


@mcp.tool(tags={"workflows", "write", "extended"})
def cancel_workflow_invocation(invocation_id: str) -> GalaxyResult:
    """
    Cancel a running workflow invocation

    Args:
        invocation_id: ID of the workflow invocation to cancel - a hexadecimal hash string

    Returns:
        GalaxyResult with cancellation status and updated invocation information in data field
    """
    state = ensure_connected()

    try:
        gi: GalaxyInstance = state["gi"]
        result = gi.invocations.cancel_invocation(invocation_id)
        return GalaxyResult(
            data={"cancelled": True, "invocation": result},
            success=True,
            message=f"Cancelled workflow invocation '{invocation_id}'",
        )
    except Exception as e:
        raise ValueError(
            format_error("Cancel workflow invocation", e, {"invocation_id": invocation_id})
        ) from e


@mcp.tool(tags={"tools", "write", "extended"})
def create_user_tool(representation: dict[str, Any]) -> GalaxyResult:
    """Create a user-defined tool in Galaxy from a YAML tool definition.

    User-defined tools are lightweight, containerized tools that can be created
    without admin privileges. They are stored in the database, scoped to the
    creating user, and can be embedded in workflows (importing the workflow
    automatically creates the tool for the importing user).

    Args:
        representation: The tool definition as a dictionary matching the
            GalaxyUserTool schema. Required fields:
            - class: "GalaxyUserTool" (exactly this string)
            - id: tool identifier (lowercase, no spaces, 3-255 chars)
            - version: version string (e.g. "0.1.0")
            - name: display name shown in Galaxy tool menu
            - container: container image as a STRING, NOT a dict (a common
              mistake). Prefer a real biocontainer over a bare image -- a bare
              image like "python:3.12-slim" ships no third-party libraries (it
              cannot `import pandas`). If the recommend_biocontainer tool is
              available it resolves a verified image for you; otherwise use a
              known-good biocontainer tag.
            - shell_command: the command to execute, with $(inputs.name.path)
              for data inputs and $(inputs.name) for parameter inputs
            - inputs: list of input dicts, each with "name" and "type"
              (type can be: "data", "integer", "float", "text", "boolean")
            - outputs: list of output dicts, each with "name", "type": "data",
              "format" (e.g. "tabular", "vcf", "bed"), and "from_work_dir"

    Returns:
        GalaxyResult with the created tool's id, uuid, tool_id, and active status.

    Example:
        >>> create_user_tool({
        ...     "class": "GalaxyUserTool",
        ...     "id": "my_filter",
        ...     "version": "0.1.0",
        ...     "name": "My Filter",
        ...     "description": "Filter rows by threshold",
        ...     "container": "python:3.12-slim",
        ...     "shell_command": "python3 -c 'import sys; ...'",
        ...     "inputs": [{"name": "input1", "type": "data", "format": "tabular"}],
        ...     "outputs": [
        ...         {"name": "output1", "type": "data",
        ...          "format": "tabular", "from_work_dir": "out.tsv"}
        ...     ]
        ... })

    NEXT STEPS:
    - Run the tool: run_user_tool(history_id, tool_uuid, inputs)
    - List your tools: list_user_tools()
    - Delete a tool: delete_user_tool(uuid)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    for field in ("class", "id", "version", "name", "shell_command", "container"):
        if field not in representation:
            raise ValueError(f"representation is missing required field: '{field}'")
    if representation["class"] != "GalaxyUserTool":
        raise ValueError(f"class must be 'GalaxyUserTool', got '{representation['class']}'")
    if not isinstance(representation["container"], str):
        raise ValueError(
            f"container must be a string (e.g. 'python:3.12-slim'), "
            f"got {type(representation['container']).__name__}: {representation['container']}"
        )

    try:
        payload = {"src": "representation", "representation": representation}
        url = f"{gi.url}/unprivileged_tools"
        response = gi.make_post_request(url, payload=payload)
        return GalaxyResult(
            data=response,
            success=True,
            message=(
                f"Created user-defined tool "
                f"'{representation.get('name', representation.get('id', 'unknown'))}'"
            ),
        )
    except Exception as e:
        raise ValueError(
            format_error("Create user tool", e, {"tool_id": representation.get("id")})
        ) from e


def _shape_biocontainer_recommendation(
    recommendation: Any, verified: "bool | None"
) -> dict[str, Any]:
    """Shape a mulled ``ContainerRecommendation`` into the MCP response dict.

    Kept separate from the network resolution so it can be unit-tested offline
    with a duck-typed recommendation, without needing galaxy-tool-util installed.
    """
    return {
        "image": recommendation.image,
        "found": recommendation.found,
        "match_quality": recommendation.match_quality.value,
        "source": recommendation.source.value,
        "notes": list(recommendation.notes),
        "verified": verified,
    }


def _container_recommender_available() -> bool:
    """Whether the optional container-recommend extra is installed.

    Registration is conditional on this: a tool the server advertises but can
    never run is worse than one that simply isn't there, because an agent will
    plan around it and only discover the gap mid-task.
    """
    try:
        return importlib.util.find_spec("galaxy.tool_util.deps.mulled.recommend") is not None
    except (ImportError, AttributeError, ValueError):
        # find_spec imports the parent packages, so a missing (or broken) `galaxy`
        # raises rather than returning None.
        return False


def recommend_biocontainer(packages: list[str]) -> GalaxyResult:
    """Resolve a verified quay.io/biocontainers image for a set of conda packages.

    Use this to pick the ``container`` for create_user_tool instead of guessing an
    image. The result is verified against quay.io rather than hallucinated, which
    avoids the most common user-defined-tool failure: inventing a tag, or using a
    bare image (e.g. "python:3.12-slim") that doesn't ship the libraries the tool
    imports.

    Args:
        packages: The conda packages the tool wraps, each as "name" or
            "name=version" (e.g. ["samtools=1.17", "bwa"]). Use canonical conda
            names you would `conda install` (e.g. "pandas", "r-ggplot2",
            "samtools"). A single package yields a single-package image; several
            yield a mulled-v2 image.

    Returns:
        GalaxyResult whose data contains:
        - image: the resolved quay.io/biocontainers/... reference, or null if none.
        - found: whether an image was resolved.
        - match_quality: "exact_version" | "name_only" | "not_found" (name_only means
          the package names matched but no exact-version combination was established
          -- either the pinned version has no built tag, or no version was pinned --
          so the newest built tag was used).
        - source, notes: provenance and any explanatory notes.
        - verified: true if the exact tag is built on quay.io, false if positively
          absent, null if it could not be checked (non-biocontainer ref or a
          transient network error).

    NEXT STEPS:
    - If match_quality is "exact_version" and verified is not false, pass data["image"]
      as the "container" when calling create_user_tool.
    - If match_quality is "name_only", the version you asked for wasn't among the built
      tags (or you didn't pin one) and the newest tag was substituted -- show the user
      which image you got before using it.
    - If image is null, or verified is false, don't guess a tag: tell the user no
      built image was found for those packages and ask how to proceed.

    Requires the optional `container-recommend` extra (galaxy-tool-util>=26.1, which is
    where the mulled-recommend module lives) -- e.g.
    `uvx --from 'galaxy-mcp[container-recommend]' galaxy-mcp`.
    """
    # Validate/parse the request BEFORE touching the optional dependency, so an
    # empty or malformed package list is reported as such on a stock install --
    # not masked by the missing-dependency error.
    parsed: list[tuple[str, str | None]] = []
    for pkg in packages:
        name, _, version = pkg.partition("=")
        name = name.strip()
        if not name:
            raise ValueError(f"invalid package entry {pkg!r}: expected 'name' or 'name=version'")
        parsed.append((name, version.strip() or None))
    if not parsed:
        raise ValueError("packages must contain at least one conda package name")

    try:
        from galaxy.tool_util.deps.mulled.recommend import (
            PackageSpec,
            biocontainer_tag_built,
            recommend_container,
        )
    except ImportError as e:
        # A broken transitive import inside an installed galaxy-tool-util is a
        # different problem from the extra being absent -- don't tell the user to
        # reinstall something they already have.
        if not _container_recommender_available():
            raise ValueError(
                "recommend_biocontainer needs the optional container-recommend extra "
                "(galaxy-tool-util>=26.1, which ships the mulled-recommend module). Reinstall "
                "with the extra -- e.g. uvx --from 'galaxy-mcp[container-recommend]' galaxy-mcp -- "
                "or pick the container by hand from "
                "https://quay.io/repository/biocontainers/<package>?tab=tags"
            ) from e
        raise ValueError(format_error("Recommend biocontainer", e, {"packages": packages})) from e

    specs = [PackageSpec(name, version) for name, version in parsed]

    try:
        recommendation = recommend_container(specs)
        verified = biocontainer_tag_built(recommendation.image) if recommendation.image else None
        data = _shape_biocontainer_recommendation(recommendation, verified)
        message = (
            f"Resolved {data['image']} ({data['match_quality']})"
            if data["image"]
            else "No biocontainer found for the requested packages"
        )
        return GalaxyResult(data=data, success=True, message=message)
    except Exception as e:
        raise ValueError(format_error("Recommend biocontainer", e, {"packages": packages})) from e


# Advertise recommend_biocontainer only when it can actually run. A tool the server
# lists but always fails is worse than an absent one: an agent plans around it and
# only finds the gap mid-task. Without the extra, the skill's fallbacks (the
# mulled-recommend CLI, or reading quay.io tags by hand) still apply. Registering
# here rather than decorating the def keeps the module-level name the plain
# function either way, which is what the tests bind to.
if _container_recommender_available():
    mcp.tool(tags={"tools", "read", "extended"})(recommend_biocontainer)
else:
    logger.debug(
        "recommend_biocontainer not registered: install the 'container-recommend' extra "
        "(galaxy-tool-util>=26.1) to enable verified container resolution."
    )


@mcp.tool(tags={"tools", "read", "extended"})
def list_user_tools(active: bool = True, limit: int = 25, offset: int = 0) -> GalaxyResult:
    """List user-defined tools belonging to the current user, one page at a time.

    Args:
        active: If True (default), only show active tools. Set False to include deactivated tools.
        limit: Maximum tools to return per page (default 25, max 100). Each entry
            carries the tool's full representation, so a page is often cut short to
            fit the output budget; walk pagination.next_offset for the rest.
        offset: Skip this many tools (default 0). Pass pagination.next_offset to
            walk to the following page.

    Returns:
        GalaxyResult with this page of user tools (id, uuid, tool_id, name, active
        status, representation) in data, the page size in count, and the total in
        pagination.total_items.
    """
    _validate_pagination(limit, offset, max_limit=MAX_PAGE_SIZE["list_user_tools"])
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        url = f"{gi.url}/unprivileged_tools?active={str(active).lower()}"
        response = gi.make_get_request(url)
        # Every other raw request in this file checks the status; this one did not, and a
        # Galaxy that answered 500 got as far as slicing an error dict as a page -- which
        # reported the failure as "List user tools failed: slice(0, 25, None)".
        response.raise_for_status()
        tools = response.json()
        # The unprivileged_tools index takes no limit/offset, so slice here.
        return _budgeted_page(
            tools,
            limit=limit,
            offset=offset,
            noun="user tools",
            build=lambda page, pagination: GalaxyResult(
                data=page,
                success=True,
                message=f"Found {len(tools)} user-defined tool(s), returning {len(page)}",
                count=len(page),
                pagination=pagination,
            ),
        )
    except Exception as e:
        raise ValueError(format_error("List user tools", e)) from e


_USER_TOOL_UUID_HEX = re.compile(r"[0-9a-fA-F]{32}")


def _is_user_tool_uuid(value: str) -> bool:
    """Whether Galaxy's own uuid check (``uuid.UUID(value)``) would accept ``value``.

    Galaxy 26.0+ validates the path value with ``uuid.UUID`` and answers a 400 "Invalid UUID
    format" for anything it refuses (older Galaxies bound it straight to the UUID column and
    answered a 500 from the database driver). Neither is a 404, so the check is repeated here
    and a malformed value reads as not found. The spellings ``uuid.UUID`` accepts all compare
    on the same 32 hex digits, so the hyphenated form list_user_tools() reports, the bare
    32-digit form, the braced form and ``urn:uuid:`` all find the same tool. The TypeScript op
    normalizes the same way, so both surfaces refuse the same strings.
    """
    hex_digits = value.replace("urn:", "").replace("uuid:", "").strip("{}").replace("-", "")
    return _USER_TOOL_UUID_HEX.fullmatch(hex_digits) is not None


@mcp.tool(tags={"tools", "read", "extended"})
def get_user_tool(uuid: str) -> GalaxyResult:
    """Get one user-defined tool by its UUID, with its full representation.

    One request to Galaxy's single-tool endpoint, so a caller holding a UUID from
    list_user_tools() or create_user_tool() reads that tool's definition back without
    paging through the whole list. A value that is not a UUID is refused as not found
    before anything is sent.

    Args:
        uuid: The tool's UUID as list_user_tools() reports it (32 hex digits in
            8-4-4-4-12 groups). The bare 32-digit, braced and urn:uuid: spellings
            name the same tool and are accepted too.

    Returns:
        GalaxyResult with the tool record (id, uuid, tool_id, active status,
        representation) in data.
    """
    if not _is_user_tool_uuid(uuid):
        raise ValueError(
            f"No user-defined tool found with UUID '{uuid}': that is not a UUID. A user tool's "
            "UUID is 32 hex digits, as list_user_tools() reports it (hyphenated, bare, braced "
            "or urn:uuid: spellings all name the same tool). Nothing was sent to Galaxy."
        )
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        url = f"{gi.url}/unprivileged_tools/{uuid}"
        response = gi.make_get_request(url)
        # A raw request, like the rest of this API: the status is checked here, so a 404 is
        # reported as one rather than read as a tool record.
        response.raise_for_status()
        tool_info = response.json()
        return GalaxyResult(
            data=tool_info,
            success=True,
            message=(
                f"Retrieved user-defined tool '{tool_info.get('tool_id') or uuid}' (UUID: {uuid})"
            ),
        )
    except Exception as e:
        raise ValueError(format_error("Get user tool", e, {"uuid": uuid})) from e


@mcp.tool(tags={"tools", "write", "extended"})
def delete_user_tool(uuid: str) -> GalaxyResult:
    """Deactivate a user-defined tool. Deactivated tools are not loaded into the toolbox.

    Args:
        uuid: The UUID of the tool to deactivate. Get this from list_user_tools().

    Returns:
        GalaxyResult confirming deactivation.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        url = f"{gi.url}/unprivileged_tools/{uuid}"
        # The status is the only thing this request answers with that matters. Without this
        # check a 404 or a 403 was reported as "Deactivated user-defined tool '<uuid>'":
        # `deactivated: True` for a tool that is still there, which is the one answer a
        # caller cannot recover from. bioblend's own _delete raises on a non-2xx; this
        # calls make_delete_request directly, so the check has to be here.
        response = gi.make_delete_request(url)
        response.raise_for_status()
        return GalaxyResult(
            data={"uuid": uuid, "deactivated": True},
            success=True,
            message=f"Deactivated user-defined tool '{uuid}'",
        )
    except Exception as e:
        raise ValueError(format_error("Delete user tool", e, {"uuid": uuid})) from e


@mcp.tool(tags={"tools", "write", "extended"})
def run_user_tool(history_id: str, tool_uuid: str, inputs: dict[str, Any]) -> GalaxyResult:
    """Run a user-defined tool via the standard Galaxy tools API.

    Submits the UDT with POST /api/tools carrying the tool UUID. This
    synchronous endpoint runs user-defined tools on every Galaxy that
    supports them and needs no Celery -- unlike the newer POST /api/jobs
    tool-request path, which is Celery-only and 500s for UDTs on 26.0.
    It returns the job and output dataset handles immediately; the job
    then runs asynchronously on the cluster (poll it for state).

    Args:
        history_id: Galaxy history ID where outputs will be placed.
        tool_uuid: The UUID of the user-defined tool (from create_user_tool or list_user_tools).
        inputs: Tool input parameters. Dataset inputs use:
                {"input_name": {"src": "hda", "id": "dataset_id"}}
                Scalar parameters use direct values:
                {"param_name": value}

    Returns:
        GalaxyResult with job info and output dataset IDs.

    INPUT PREFLIGHT:
    Supplied datasets and collections are checked against the tool's own definition
    before submitting. Passing a collection where a parameter takes one dataset is
    refused with the fix, rather than sent on for Galaxy to reject.

    Example:
        >>> run_user_tool(
        ...     history_id="abc123",
        ...     tool_uuid="61d15277-a911-45ef-aa66-5385146578cc",
        ...     inputs={
        ...         "scorer_output": {"src": "hda", "id": "<dataset_id>"},
        ...         "top_tracks_per_variant": 5
        ...     }
        ... )
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    tool_id: str | None = None
    representation: dict[str, Any] = {}
    try:
        url = f"{gi.url}/unprivileged_tools/{tool_uuid}"
        response = gi.make_get_request(url)
        # Same omission as list_user_tools had: an error body read as a tool record answers
        # "No user-defined tool found with UUID ..." for a lookup that never succeeded.
        response.raise_for_status()
        tool_info = response.json()
        tool_id = tool_info.get("tool_id")
        if not tool_id:
            raise ValueError(f"No user-defined tool found with UUID '{tool_uuid}'")
        representation = tool_info.get("representation") or {}
        tool_version = representation.get("version", "0.1.0")
        unchecked = _preflight_tool_inputs(gi, tool_id, inputs, schema=representation)

        # POST /api/tools resolves the UDT by uuid and runs it synchronously.
        # tool_id and tool_uuid are mutually exclusive here -- send only the uuid.
        payload = {
            "history_id": history_id,
            "tool_uuid": tool_uuid,
            "tool_version": tool_version,
            "inputs": inputs,
            "input_format": "legacy",
        }
        tools_url = f"{gi.url}/tools"
        result = gi.make_post_request(tools_url, payload=payload)

        unchecked_msg = f" (inputs not pre-checked: {unchecked})" if unchecked else ""
        return GalaxyResult(
            data=result,
            success=True,
            message=(
                f"Started user tool '{tool_id}' (UUID: {tool_uuid}) "
                f"in history '{history_id}'{unchecked_msg}"
            ),
        )
    except ToolInputValidationError:
        raise
    except Exception as e:
        if tool_id and is_input_related_error(e):
            raise ValueError(
                _format_tool_input_error(
                    e,
                    gi=gi,
                    tool_id=tool_id,
                    history_id=history_id,
                    inputs=inputs,
                    action="Run user tool",
                    schema=representation or None,
                    shape_hint=USER_TOOL_SHAPE_HINT,
                )
            ) from e
        raise ValueError(
            format_error("Run user tool", e, {"history_id": history_id, "tool_uuid": tool_uuid})
        ) from e


# ==================== Pages (notebooks and reports) ====================
#
# A Galaxy "Page" is the notebook/report. A page attached to a history is a
# "Notebook"; a standalone page is a "Report". Content is Galaxy-flavored
# markdown with directives referencing ENCODED ids (e.g.
# history_dataset_display(history_dataset_id=<encoded-dataset-id>)). bioblend hands
# back encoded ids already, so -- unlike the in-Galaxy MCP -- there is no
# encode/decode dance: content_editor is read, edited, and POSTed back as-is.


def _strip_rendered(page: dict[str, Any], include_rendered: bool) -> dict[str, Any]:
    """Drop the large expanded-render ``content``, keeping editable ``content_editor``.

    Mirrors the in-Galaxy MCP behavior: callers edit and POST back
    content_editor; the rendered content is only worth its size when explicitly
    requested.
    """
    if not include_rendered:
        page.pop("content", None)
    return page


def _content_hash(page: dict[str, Any]) -> str:
    """The hash Galaxy's page assistant uses over the editable source, so a caller can tell
    whether a page changed. Galaxy neither returns nor checks it: it is computed here from the
    page as Galaxy sent it.

    The source is ``content_editor``, or ``content`` for an HTML page, which Galaxy fills on
    the markdown path only. The hash is ``_djb2_hash`` in lib/galaxy/agents/page_assistant.py:
    djb2 over code points, eight hex digits. (Galaxy's client spells it over UTF-16 code units,
    which differs only for characters outside the Basic Multilingual Plane.)
    """
    h = 5381
    for c in page.get("content_editor") or page.get("content") or "":
        h = ((h * 33) + ord(c)) & 0xFFFFFFFF
    return format(h, "08x")


# Galaxy's heading rule, client/src/components/PageEditor/sectionDiffUtils.ts.
_HEADING = re.compile(r"^#{1,6}\s")

# The directive arguments Galaxy decodes as encoded ids (lib/galaxy/managers/markdown_util.py),
# and where it reads directives: fenced galaxy blocks and ``${galaxy ...}`` embeds.
_ID_ARGUMENT = re.compile(
    r"\b(history_id|workflow_id|history_dataset_id|history_dataset_collection_id|job_id"
    r"|implicit_collection_jobs_id|invocation_id)\s*=\s*[\"']?([^\s,)\"']+)"
)
# An encoded id: Galaxy's cipher works in 8-byte blocks, so hex in runs of sixteen.
_ENCODED_ID = re.compile(r"^(?:[0-9a-f]{16})+$")
_DIRECTIVES = re.compile(r"^```[ \t]*galaxy[^\n]*\n[\s\S]*?^```|\$\{galaxy\s[^}]*\}", re.MULTILINE)


def _markdown_sections(content: str) -> list[tuple[str, str]]:
    """Markdown split at headings as Galaxy's page editor splits it (``markdownSections``).

    The text before the first heading is a section whose heading is "", and each section's
    text includes its heading line.
    """
    if not content:
        return []
    sections: list[tuple[str, str]] = []
    heading = ""
    current: list[str] = []
    for i, line in enumerate(content.split("\n")):
        if _HEADING.match(line) and i > 0:
            sections.append((heading, "\n".join(current)))
            heading, current = line, [line]
        elif _HEADING.match(line):
            heading, current = line, [line]
        else:
            current.append(line)
    if current:
        sections.append((heading, "\n".join(current)))
    return sections


def _apply_section_edit(original: str, heading: str, section: str) -> str:
    """Replace the section under ``heading``, appending it when absent (``applySectionEdit``)."""
    parts = [section if h == heading else text for h, text in _markdown_sections(original)]
    if not any(h == heading for h, _ in _markdown_sections(original)):
        parts.append(section)
    return "\n".join(parts)


def _malformed_object_ids(content: str | None) -> list[str]:
    """Directive arguments naming a Galaxy object by something that is not its encoded id."""
    found: list[str] = []
    for directive in _DIRECTIVES.finditer(content or ""):
        for name, value in _ID_ARGUMENT.findall(directive.group()):
            if not _ENCODED_ID.match(value):
                found.append(f"{name}={value}")
    return found


def _with_editable_content(revision: dict[str, Any]) -> dict[str, Any]:
    """Give a revision one field to edit whatever the server sent, and say which it was.

    Galaxy only started returning ``content_editor`` on a revision after 26.1 -- through
    26.1.1 the revision response model lists title, content and content_format and nothing
    else -- and on that server ``content`` is the same document with its embeds expanded
    for export. Falling back to it beats handing a caller nothing, but doing so silently
    would leave them unable to tell an editable body from an expanded one, so
    ``content_editor_source`` reports where the text came from rather than leaving it to be
    guessed from the server's version. Empty counts as missing: content_editor defaults to
    the empty string and Galaxy fills it on the markdown path only, so an HTML revision
    arrives with an empty one and its body in ``content``. Copies rather than handing back
    the dict it was given.
    """
    revision = dict(revision)
    if revision.get("content_editor"):
        revision["content_editor_source"] = "server"
    elif revision.get("content") is not None:
        revision["content_editor"] = revision["content"]
        revision["content_editor_source"] = "content"
    else:
        revision["content_editor"] = None
        revision["content_editor_source"] = "none"
    return revision


@mcp.tool(tags={"pages", "read", "extended"})
@requires_galaxy(">=26.1")
def list_pages(
    history_id: str | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
    show_published: bool = False,
    show_shared: bool = False,
) -> GalaxyResult:
    """List Galaxy pages (markdown documents) viewable by the user.

    The history is what needs the newer server, and the whole tool is refused
    rather than only a filtered call: an older one has no history_id query
    parameter and no history_id on a page, so it would answer with every page
    the user can see and no way to tell a notebook from a report.

    A page attached to a history is a "Galaxy Notebook"; a standalone page is
    a "Report". Pass history_id to list only that history's notebooks.

    Args:
        history_id: Encoded history id. When set, returns only notebooks
            attached to that history.
        search: Freetext filter over title/content.
        limit: Max pages to return (default 100).
        offset: Pagination offset.
        show_published: Also include pages published by other users (default False).
        show_shared: Also include pages shared with the user (default False).

    Returns:
        GalaxyResult with the page summaries (encoded id, title, history_id,
        latest_revision_id) in data, count, and pagination whose total_items is
        the server's total_matches.

    NEXT STEPS:
    - Read one: get_page(page_id)
    - Create a notebook: create_page(history_id=...)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # REST index defaults (show_own and show_published both True) are wrong
        # for an agent, so set every visibility flag explicitly.
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "show_own": "true",
            "show_published": str(show_published).lower(),
            "show_shared": str(show_shared).lower(),
        }
        if history_id is not None:
            params["history_id"] = history_id
        if search is not None:
            params["search"] = search

        response = gi.make_get_request(f"{gi.url}/pages", params=params)
        response.raise_for_status()
        pages = response.json()
        # total_matches is a response header, not part of the JSON body.
        total_matches = int(response.headers.get("total_matches", len(pages)))

        # The same helper every other listing uses. This one windows server-side and
        # reads its total from a header, which the helper already has a line for: a
        # total it was handed cannot be smaller than the rows in hand, and an empty
        # page past the end must not inflate it. What the hand-built block it replaces
        # did differently was advance by the limit asked for rather than by what came
        # back, and send no helper text at all.
        pagination = _pagination_info(
            total_items=total_matches,
            returned_items=len(pages),
            limit=limit,
            offset=offset,
            noun="pages",
        )

        return GalaxyResult(
            data=pages,
            count=len(pages),
            pagination=pagination,
            success=True,
            message=f"Retrieved {len(pages)} pages",
        )
    except Exception as e:
        raise ValueError(format_error("List pages", e, {"history_id": history_id})) from e


@mcp.tool(tags={"pages", "read", "extended"})
def get_page(page_id: str, include_rendered: bool = False) -> GalaxyResult:
    """Get a page and the content of its latest revision.

    Returns `content_editor`: the editable Galaxy-flavored markdown, with
    ENCODED ids in directives (e.g. `history_dataset_id=<encoded-dataset-id>`).
    This is the form to edit and pass back to update_page. Also returns
    `content_hash`, the hash Galaxy's page assistant uses over that source: read the
    page again and compare it to tell whether anyone changed the page since.

    Args:
        page_id: Encoded id of the page (from list_pages / create_page).
        include_rendered: When True, also return `content` -- the
            embed-expanded render form (inlined dataset previews). Can be
            large; omit unless you need the rendered output.

    Returns:
        GalaxyResult with page details including `content_editor`, `content_hash`,
        metadata, and `edit_source` of the latest revision in data.

    NEXT STEPS:
    - Edit it: update_page(page_id, content=...)
    - See history: list_page_revisions(page_id)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        response = gi.make_get_request(f"{gi.url}/pages/{page_id}")
        response.raise_for_status()
        raw = response.json()
        # Hashed before the render is dropped: an HTML page's source is in `content`.
        content_hash = _content_hash(raw)
        page = _strip_rendered(raw, include_rendered)
        page["content_hash"] = content_hash
        return GalaxyResult(
            data=page,
            success=True,
            message=f"Retrieved page '{page_id}'",
        )
    except Exception as e:
        raise ValueError(format_error("Get page", e, {"page_id": page_id})) from e


@mcp.tool(tags={"pages", "write", "extended"})
@requires_galaxy(">=26.1")
def create_page(
    history_id: str | None = None,
    title: str | None = None,
    content: str | None = None,
    annotation: str | None = None,
    slug: str | None = None,
) -> GalaxyResult:
    """Create a markdown page (Galaxy Notebook or Report).

    Attaching a page to a history is what needs the newer server, and the whole
    tool is refused rather than only that call: an older one has no history_id
    on the create payload, and answers with a summary carrying no editable
    content whichever kind you asked for.

    Pass history_id to create a history-attached notebook (title auto-fills
    from the history if omitted). Omit history_id to create a standalone
    report -- reports REQUIRE both a title and a unique slug
    (lowercase/digits/hyphens).

    Content is Galaxy-flavored markdown. To embed a dataset, use a directive
    with the ENCODED dataset id, e.g.
    `history_dataset_display(history_dataset_id=<encoded-dataset-id>)` or
    `history_dataset_collection_display(history_dataset_collection_id=...)`.
    Get encoded ids from get_history_contents / get_dataset_details.

    Args:
        history_id: Encoded history id to attach the page to (notebook).
        title: Page title.
        content: Initial markdown content.
        annotation: Optional annotation attached to the page.
        slug: URL slug (required for standalone reports).

    Returns:
        GalaxyResult with the created page details including encoded id and
        content_editor in data.

    NEXT STEPS:
    - Edit it: update_page(page_id, content=...)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        # REST defaults content_format to html; the page tools speak markdown.
        payload: dict[str, Any] = {"content_format": "markdown"}
        if history_id is not None:
            payload["history_id"] = history_id
        if title is not None:
            payload["title"] = title
        if content is not None:
            payload["content"] = content
        if annotation is not None:
            payload["annotation"] = annotation
        if slug is not None:
            payload["slug"] = slug

        page = _strip_rendered(
            gi.make_post_request(f"{gi.url}/pages", payload=payload),
            include_rendered=False,
        )
        return GalaxyResult(
            data=page,
            success=True,
            message=f"Created page '{page.get('id', '')}'",
        )
    except Exception as e:
        raise ValueError(format_error("Create page", e, {"history_id": history_id})) from e


@mcp.tool(tags={"pages", "write", "extended"})
@requires_galaxy(">=26.1")
def update_page(
    page_id: str,
    content: str | None = None,
    title: str | None = None,
    section_heading: str | None = None,
    section_content: str | None = None,
    expect_hash: str | None = None,
) -> GalaxyResult:
    """Update a page, creating a new revision when content changes.

    Replace one section instead of the whole page by passing section_heading
    (the exact heading line, e.g. '## Methods') with section_content (its new
    text, heading line included); a heading the page lacks is appended, and every
    section with that heading line is replaced, as Galaxy's page editor does.
    Markdown pages only. Pass the
    content_hash get_page returned as expect_hash and the write is refused if the
    page changed since you read it. That check is a read followed by the write, not
    one atomic request: it catches a page that moved before this call, not a write
    that lands between the two.

    Content is Galaxy-flavored markdown using ENCODED ids in directives
    (e.g. `history_dataset_id=<encoded-dataset-id>`) -- never raw integer ids or
    HIDs. Get encoded ids from get_history_contents / get_dataset_details.
    Edits made through this tool are recorded with edit_source="agent". This does
    not change the page's content_format, so editing a page originally authored
    as HTML with markdown content can mislabel it.

    Args:
        page_id: Encoded id of the page.
        content: New markdown content. Omit to leave content unchanged.
        title: New title. Omit to leave unchanged.
        section_heading: The exact heading line of the section to replace (markdown
            pages only; every section with that heading line is replaced). "" is the
            text before the first heading.
        section_content: That section's new text, heading line included.
        expect_hash: content_hash from when the page was read; refused if it changed
            (a read then the write, not atomic).

    Returns:
        GalaxyResult with the updated page details including content_editor and its new
        content_hash in data.

    NEXT STEPS:
    - Inspect revisions: list_page_revisions(page_id)
    - Roll back: revert_page_revision(page_id, revision_id)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    section = section_heading is not None or section_content is not None
    if section and (section_heading is None or section_content is None):
        raise ValueError(
            "section_heading and section_content go together: give both to replace one section."
        )
    # Galaxy's page editor keys a section by its one heading line, so a heading that spans
    # lines or starts indented would match nothing and be appended as a new section.
    if section_heading is not None and ("\n" in section_heading or "\r" in section_heading):
        raise ValueError(
            "section_heading is one heading line, e.g. '## Methods': it cannot span lines. "
            "The section's text goes in section_content."
        )
    if section_heading is not None and section_heading[:1] in (" ", "\t"):
        raise ValueError(
            "section_heading cannot start with whitespace: an indented line is not a heading "
            "in Galaxy's page editor, so no section would match it."
        )
    if section and content is not None:
        raise ValueError("Give either content or a section to replace, not both.")
    malformed = _malformed_object_ids(section_content if section else content)
    if malformed:
        raise ValueError(
            "These directive arguments name a Galaxy object by something that is not its "
            f"encoded id: {', '.join(malformed)}. Galaxy refuses them with a 400 when the page "
            "is stored. Use the encoded id a tool returned, e.g. from get_history_contents."
        )

    # A section edit and an expected hash both need the page as it is now. Galaxy's PUT has
    # no precondition of its own, so this read and the write are two requests, and a writer
    # that lands between them is not seen.
    if section_heading is not None or expect_hash is not None:
        try:
            response = gi.make_get_request(f"{gi.url}/pages/{page_id}")
            response.raise_for_status()
            current = response.json()
        except Exception as e:
            raise ValueError(format_error("Update page", e, {"page_id": page_id})) from e
        actual = _content_hash(current)
        if expect_hash is not None and expect_hash != actual:
            raise ValueError(
                f"Page '{page_id}' changed since it was read: its content_hash is now {actual}, "
                f"not {expect_hash}. Read it again with get_page and make the edit against what "
                "is there now."
            )
        if section_heading is not None:
            if current.get("content_format") != "markdown":
                raise ValueError(
                    f"Page '{page_id}' is authored as {current.get('content_format')}; a "
                    "section can be replaced only in a markdown page. Send the whole content "
                    "instead."
                )
            content = _apply_section_edit(
                current.get("content_editor") or current.get("content") or "",
                section_heading,
                section_content or "",
            )

    try:
        # edit_source attributes the revision to the agent, not a human user.
        payload: dict[str, Any] = {"edit_source": "agent"}
        if content is not None:
            payload["content"] = content
        if title is not None:
            payload["title"] = title

        written = gi.make_put_request(f"{gi.url}/pages/{page_id}", payload=payload)
        content_hash = _content_hash(written)
        page = _strip_rendered(written, include_rendered=False)
        page["content_hash"] = content_hash
        return GalaxyResult(
            data=page,
            success=True,
            message=f"Updated page '{page_id}'",
        )
    except Exception as e:
        raise ValueError(format_error("Update page", e, {"page_id": page_id})) from e


@mcp.tool(tags={"pages", "read", "extended"})
@requires_galaxy(">=26.1")
def list_page_revisions(page_id: str, sort_desc: bool = False) -> GalaxyResult:
    """List the revision history of a page.

    Each revision carries an `edit_source` ("user", "agent", or "restore")
    recording who made the edit.

    Args:
        page_id: Encoded id of the page.
        sort_desc: Newest-first when True (default oldest-first).

    Returns:
        GalaxyResult with the revisions (encoded id, page_id, edit_source,
        timestamps) in data and count.

    NEXT STEPS:
    - Read a revision: get_page_revision(page_id, revision_id)
    - Roll back: revert_page_revision(page_id, revision_id)
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        response = gi.make_get_request(
            f"{gi.url}/pages/{page_id}/revisions",
            params={"sort_desc": str(sort_desc).lower()},
        )
        response.raise_for_status()
        revisions = response.json()
        return GalaxyResult(
            data=revisions,
            count=len(revisions),
            success=True,
            message=f"Retrieved {len(revisions)} revisions for page '{page_id}'",
        )
    except Exception as e:
        raise ValueError(format_error("List page revisions", e, {"page_id": page_id})) from e


@mcp.tool(tags={"pages", "read", "extended"})
@requires_galaxy(">=26.1")
def get_page_revision(page_id: str, revision_id: str) -> GalaxyResult:
    """Get the content of a single page revision.

    Edit `content_editor` and pass it to update_page; `content` is the same
    document with its embeds expanded for export, not the editable form. Galaxy
    only began sending content_editor on a revision after 26.1, so check
    `content_editor_source`: "content" means the server sent none and the
    editable text you are being handed is that expanded form -- editing it and
    saving it bakes the expansion into the page.

    Args:
        page_id: Encoded id of the page.
        revision_id: Encoded id of the revision (from list_page_revisions).

    Returns:
        GalaxyResult with the revision details including `content_editor`,
        `content_editor_source`, `edit_source`, and timestamps in data.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        response = gi.make_get_request(f"{gi.url}/pages/{page_id}/revisions/{revision_id}")
        response.raise_for_status()
        return GalaxyResult(
            data=_with_editable_content(response.json()),
            success=True,
            message=f"Retrieved revision '{revision_id}' of page '{page_id}'",
        )
    except Exception as e:
        raise ValueError(
            format_error("Get page revision", e, {"page_id": page_id, "revision_id": revision_id})
        ) from e


@mcp.tool(tags={"pages", "write", "extended"})
@requires_galaxy(">=26.1")
def revert_page_revision(page_id: str, revision_id: str) -> GalaxyResult:
    """Roll a page back to an earlier revision.

    Creates a NEW revision from the target revision's content, recorded with
    edit_source="restore" (the history is append-only -- nothing is deleted).
    The new revision comes back the way get_page_revision returns one, with
    `content_editor` and the `content_editor_source` that says where it came from.

    Args:
        page_id: Encoded id of the page.
        revision_id: Encoded id of the revision to restore.

    Returns:
        GalaxyResult with the new restored revision's details in data.
    """
    state = ensure_connected()
    gi: GalaxyInstance = state["gi"]

    try:
        revision = gi.make_post_request(f"{gi.url}/pages/{page_id}/revisions/{revision_id}/revert")
        return GalaxyResult(
            data=_with_editable_content(revision),
            success=True,
            message=f"Reverted page '{page_id}' to revision '{revision_id}'",
        )
    except Exception as e:
        raise ValueError(
            format_error(
                "Revert page revision", e, {"page_id": page_id, "revision_id": revision_id}
            )
        ) from e


def run_http_server(
    *,
    host: str | None = None,
    port: int | None = None,
    transport: str | None = None,
    path: str | None = None,
    allow_unauthenticated: bool = False,
) -> None:
    """Run the MCP server over HTTP-based transport."""
    resolved_host = host or os.environ.get("GALAXY_MCP_HOST") or DEFAULT_HTTP_HOST
    check_http_startup(
        resolved_host,
        auth_enabled=auth_provider is not None,
        allow_unauthenticated=allow_unauthenticated or env_flag(ALLOW_UNAUTHENTICATED_ENV),
    )
    if not auth_provider and not is_loopback_host(resolved_host):
        logger.warning(
            "Serving HTTP on %s without authentication%s.",
            resolved_host,
            "; every caller acts with the GALAXY_API_KEY from this environment"
            if galaxy_state.get("api_key")
            else "",
        )
    resolved_port = port if port is not None else int(os.environ.get("GALAXY_MCP_PORT", "8000"))
    resolved_transport = (
        transport or os.environ.get("GALAXY_MCP_TRANSPORT") or "streamable-http"
    ).lower()
    if resolved_transport not in {"streamable-http", "sse"}:
        raise ValueError(
            f"Unsupported transport '{resolved_transport}'. Choose 'streamable-http' or 'sse'."
        )
    # Type-safe cast after validation
    http_transport = cast(Literal["streamable-http", "sse"], resolved_transport)
    mark_serving_http()

    resolved_path = path or os.environ.get("GALAXY_MCP_HTTP_PATH")
    if resolved_path is None and resolved_transport == "streamable-http":
        resolved_path = "/"
    if resolved_path is not None and not resolved_path.startswith("/"):
        resolved_path = f"/{resolved_path}"

    logger.info(
        "Starting Galaxy MCP server over %s at %s:%s%s",
        http_transport,
        resolved_host,
        resolved_port,
        resolved_path or "",
    )
    mcp.run(
        transport=http_transport,
        host=resolved_host,
        port=resolved_port,
        path=resolved_path,
    )


if __name__ == "__main__":
    selected_transport = os.environ.get("GALAXY_MCP_TRANSPORT", "stdio").lower()
    if selected_transport in {"streamable-http", "sse"}:
        run_http_server(transport=selected_transport)
    else:
        mcp.run(transport="stdio")
