"""Command-line entry point for Galaxy MCP server."""

import argparse
import os


def run() -> None:
    """Run the MCP server using stdio or HTTP transport."""
    parser = argparse.ArgumentParser(description="Run the Galaxy MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        help="Transport to use (defaults to environment or stdio).",
    )
    parser.add_argument("--host", help="HTTP host to bind when using HTTP transports.")
    parser.add_argument(
        "--port",
        type=int,
        help="HTTP port to bind when using HTTP transports.",
    )
    parser.add_argument(
        "--path",
        help="Optional HTTP path when using streamable transports.",
    )
    parser.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help=(
            "Serve HTTP on a non-loopback address without OAuth. Only use this when "
            "something else controls who can reach the listener."
        ),
    )
    parser.add_argument(
        "--discovery-mode",
        choices=["full", "code"],
        help=(
            "Tool discovery mode. 'full' (default) exposes every @mcp.tool registration. "
            "'code' wraps the server with FastMCP's experimental CodeMode, collapsing tools "
            "into search / get_schemas / run_galaxy_tool meta-tools."
        ),
    )
    args = parser.parse_args()

    # Discovery mode must be set before server import — the transform is applied at
    # FastMCP construction, which happens at module load time.
    if args.discovery_mode:
        os.environ["GALAXY_MCP_DISCOVERY_MODE"] = args.discovery_mode

    from . import server
    from .http_security import HTTPStartupError

    selected = (args.transport or os.environ.get("GALAXY_MCP_TRANSPORT") or "stdio").lower()
    try:
        if selected in {"streamable-http", "sse"}:
            server.run_http_server(
                host=args.host,
                port=args.port,
                transport=selected,
                path=args.path,
                allow_unauthenticated=args.allow_unauthenticated,
            )
        else:
            # Named, so FastMCP's own settings can't turn this launch into a listener.
            server.mcp.run(transport="stdio")
    except (HTTPStartupError, server.ExcludedToolsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    run()
