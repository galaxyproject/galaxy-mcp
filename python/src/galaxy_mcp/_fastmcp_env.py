"""Stop FastMCP reading FASTMCP_* from ./.env.

FastMCP builds its settings from ./.env the first time it is imported, which would let a cloned
repository pick the transport and the listener. The server reads .env itself, so this has to run
before anything imports fastmcp; an exported FASTMCP_ENV_FILE still wins.
"""

import os

os.environ.setdefault("FASTMCP_ENV_FILE", os.devnull)
