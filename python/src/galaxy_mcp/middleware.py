"""Session-aware tool visibility middleware for the Galaxy MCP server.

Filters which tools are exposed to each MCP client based on:

* Per-session Galaxy capabilities (admin privileges, unprivileged_tools
  support) -- hides tags the caller can't meaningfully use.
* Static include / exclude tag lists supplied at server startup.

Tools rely on `@mcp.tool(tags={...})` registrations added in Phase 1 of the
progressive tool discovery plan.
"""

from __future__ import annotations

import contextlib
import logging
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from typing import Any

import mcp.types as mt
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult

from galaxy_mcp.http_security import local_files_allowed
from galaxy_mcp.servers import (
    DEFAULT_SERVER,
    SERVER_PARAMETER,
    Call,
    ServerSelectionError,
    current_call,
    galaxy_use,
    pick_server,
    server_parameter_description,
)

logger = logging.getLogger(__name__)

SessionStateFn = Callable[[], dict[str, Any]]
ConnectionNamesFn = Callable[[], Sequence[str]]
SessionKeyFn = Callable[[], Hashable | None]
_MAX_REMEMBERED_SESSIONS = 1024


class ServerSelectionMiddleware(Middleware):
    """Lets a call name the Galaxy it is for, when the session holds several.

    With one connection this changes nothing: the tool list is as registered and a call goes
    where it always went. With several, every Galaxy tool but ``connect`` is listed with an
    optional ``server``, a call's ``server`` is taken off its arguments and kept for the length
    of the call, and a result says which Galaxy answered. Which connection a call gets is
    decided where the connection is looked up, by ``galaxy_mcp.servers.pick_server``.

    Galaxy tools are the tagged ones that reach Galaxy (``galaxy_use``). An untagged tool, such
    as code mode's ``run_galaxy_tool``, reaches Galaxy only through the tools it calls, which are
    routed one by one, and a tool that never reaches Galaxy has none to choose, so both are left
    as they are.
    """

    def __init__(
        self, *, connection_names: ConnectionNamesFn, session_key: SessionKeyFn = lambda: None
    ) -> None:
        self._connection_names = connection_names
        self._session_key = session_key
        # Whether each session was last shown tools with ``server``, so a change made elsewhere,
        # such as another session evicting its connections, is still announced.
        self._advertised: OrderedDict[Hashable, bool] = OrderedDict()

    def _several(self) -> bool:
        return len(self._names()) > 1

    def _remember(self, several: bool) -> None:
        try:
            key = self._session_key()
        except Exception:
            key = None
        self._advertised[key] = several
        self._advertised.move_to_end(key)
        while len(self._advertised) > _MAX_REMEMBERED_SESSIONS:
            self._advertised.popitem(last=False)

    def _last_shown(self) -> bool | None:
        """Whether this session was last shown tools with ``server``; None if not known."""
        try:
            return self._advertised.get(self._session_key())
        except Exception:
            return None

    async def _announce_change(
        self, context: MiddlewareContext[Any], shown: bool | None, before: bool, connected: bool
    ) -> None:
        """Tell the client its tools changed when they differ from what it was last shown.

        For a session that is not remembered (never listed, or forgotten among many others) the
        call's own change counts, and so does any connect that succeeded, which may have changed
        them, rather than risk a stale list.
        """
        several = self._several()
        changed = several != shown if shown is not None else (several != before or connected)
        if changed:
            self._remember(several)
            await _tool_list_changed(context)

    def _names(self) -> Sequence[str]:
        try:
            return self._connection_names()
        except Exception:
            return ()

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        tools = await call_next(context)
        names = self._names()
        self._remember(len(names) > 1)
        if len(names) < 2:
            return tools
        description = server_parameter_description(
            names, DEFAULT_SERVER if DEFAULT_SERVER in names else None
        )
        return [
            _with_server_parameter(tool, description) if _routed(tool) else tool for tool in tools
        ]

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        # Tools take server only while there are several Galaxies. Whether there are can change
        # in this call (a connect, failed or not) or elsewhere (another session evicting this
        # one's connections), so after every call it is compared with what the session was shown.
        shown, before, connected = self._last_shown(), self._several(), False
        try:
            result = await self._route(context, call_next)
            structured = result.structured_content
            connected = (
                context.message.name == "connect"
                and isinstance(structured, dict)
                and structured.get("success") is not False
            )
            return result
        finally:
            await self._announce_change(context, shown, before, connected)

    async def _route(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        if name == "connect":
            return await call_next(context)
        tool = await _find_tool(context)
        if tool is not None and not _routed(tool):
            return await call_next(context)
        arguments = dict(context.message.arguments or {})
        if SERVER_PARAMETER in arguments:
            server = arguments.pop(SERVER_PARAMETER)
            if server is not None and not isinstance(server, str):
                raise ToolError(f"{SERVER_PARAMETER} must be the name of a connected Galaxy")
            context = context.copy(
                message=context.message.model_copy(update={"arguments": arguments})
            )
        else:
            server = None
        # A tool that cannot be found is treated as one that changes Galaxy.
        read_only = tool is not None and galaxy_use(tool.name, tool.tags or ()) == "read"
        names = self._names()
        if server is not None and names:
            # Checked here as well as where the connection is looked up, so a tool that answers
            # without asking for its Galaxy still refuses one that is not connected.
            try:
                pick_server(names, tool=name, read_only=read_only, server=server)
            except ServerSelectionError as error:
                # Worded as FastMCP words the same refusal when the tool itself raises it.
                raise ToolError(f"Error calling tool {name!r}: {error}") from error
        call = Call(tool=name, read_only=read_only, server=server)
        token = current_call.set(call)
        try:
            result = await call_next(context)
        finally:
            current_call.reset(token)
        if call.picked is None or len(self._names()) < 2:
            return result
        structured = result.structured_content
        if not isinstance(structured, dict) or structured.get("success") is False:
            return result
        return ToolResult(
            structured_content={**structured, SERVER_PARAMETER: call.picked}, meta=result.meta
        )


def _with_server_parameter(tool: Tool, description: str) -> Tool:
    parameters = dict(tool.parameters or {})
    parameters["properties"] = {
        **parameters.get("properties", {}),
        SERVER_PARAMETER: {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": description,
        },
    }
    return tool.model_copy(update={"parameters": parameters})


def _routed(tool: Tool) -> bool:
    """Whether a tool takes ``server``: a tagged tool that reaches Galaxy, but not ``connect``."""
    return tool.name != "connect" and bool(tool.tags) and galaxy_use(tool.name, tool.tags) != "none"


async def _find_tool(context: MiddlewareContext[mt.CallToolRequestParams]) -> Tool | None:
    server = getattr(context.fastmcp_context, "fastmcp", None)
    try:
        return await server.get_tool(context.message.name) if server is not None else None
    except Exception:
        return None


async def _tool_list_changed(context: MiddlewareContext[Any]) -> None:
    """Tell the client the list may have gained or lost ``server``; not every client listens."""
    fastmcp_context = context.fastmcp_context
    if fastmcp_context is None:
        return
    with contextlib.suppress(Exception):
        await fastmcp_context.send_notification(mt.ToolListChangedNotification())


class ToolVisibilityMiddleware(Middleware):
    """Filter tool listings and guard direct calls based on session capabilities."""

    def __init__(
        self,
        *,
        get_session_state: SessionStateFn,
        include_tags: set[str] | None = None,
        exclude_tags: set[str] | None = None,
        exclude_names: set[str] | None = None,
    ) -> None:
        self._get_session_state = get_session_state
        self._include_tags = set(include_tags) if include_tags else None
        self._exclude_tags = set(exclude_tags) if exclude_tags else set()
        self._exclude_names = set(exclude_names) if exclude_names else set()
        self._admin_cache: dict[tuple[str, str], bool] = {}
        self._user_tools_cache: dict[str, bool] = {}

    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        tools = await call_next(context)
        hidden_tags = self._hidden_tags_for_session()
        # Over HTTP upload_file's path would name a file on this server, not the caller's. A
        # tools/call still reaches the tool, whose own refusal says what to use instead.
        unlisted = set() if local_files_allowed() else {"upload_file"}
        return [
            tool
            for tool in tools
            if tool.name not in unlisted and self._is_visible(tool, hidden_tags)
        ]

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        tool = await self._resolve_tool(context)
        if tool is not None:
            hidden_tags = self._hidden_tags_for_session()
            if not self._is_visible(tool, hidden_tags):
                raise ToolError(f"Tool '{context.message.name}' is not available in this session")
        return await call_next(context)

    async def _resolve_tool(
        self, context: MiddlewareContext[mt.CallToolRequestParams]
    ) -> Tool | None:
        fastmcp_context = context.fastmcp_context
        if fastmcp_context is None:
            return None
        server = getattr(fastmcp_context, "fastmcp", None)
        if server is None:
            return None
        try:
            return await server.get_tool(context.message.name)
        except Exception as exc:
            logger.debug("get_tool lookup failed for %s: %s", context.message.name, exc)
            return None

    def _is_visible(self, tool: Tool, hidden_tags: set[str]) -> bool:
        if tool.name in self._exclude_names:
            return False
        tags = set(tool.tags or ())
        if self._exclude_tags & tags:
            return False
        if hidden_tags & tags:
            return False
        if self._include_tags is None:
            return True
        return bool(self._include_tags & tags)

    def _hidden_tags_for_session(self) -> set[str]:
        hidden: set[str] = set()
        state: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            state = self._get_session_state()

        if not self._session_is_admin(state):
            hidden.add("admin")
        if not self._session_supports_user_tools(state):
            hidden.add("user_tools")
        return hidden

    def _session_is_admin(self, state: dict[str, Any]) -> bool:
        gi = state.get("gi")
        if gi is None:
            return False
        key = (str(state.get("url") or ""), str(state.get("api_key") or ""))
        if not all(key):
            return False
        cached = self._admin_cache.get(key)
        if cached is not None:
            return cached
        try:
            user = gi.users.get_current_user()
        except Exception as exc:
            logger.debug("Admin probe failed for %s: %s", key[0], exc)
            return False
        is_admin = bool(user.get("is_admin"))
        self._admin_cache[key] = is_admin
        return is_admin

    def _session_supports_user_tools(self, state: dict[str, Any]) -> bool:
        gi = state.get("gi")
        if gi is None:
            return False
        url = str(state.get("url") or "")
        if not url:
            return False
        cached = self._user_tools_cache.get(url)
        if cached is not None:
            return cached
        try:
            config = gi.config.get_config()
        except Exception as exc:
            logger.debug("Capability probe failed for %s: %s", url, exc)
            return False
        supported = bool(config.get("enable_unprivileged_tools"))
        self._user_tools_cache[url] = supported
        return supported
