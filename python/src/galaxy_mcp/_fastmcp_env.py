"""Stop FastMCP reading FASTMCP_* from ./.env.

FastMCP builds its settings from ./.env the first time it is imported, which would let a cloned
repository pick the transport and the listener. The server reads .env itself, so this has to run
before anything imports fastmcp; an exported FASTMCP_ENV_FILE still wins.
"""

import os
import sys

# Too late when something (the fastmcp CLI, a host) imported fastmcp first: it has already read
# ./.env, and the startup warning must not call those settings skipped.
FASTMCP_READ_DOTENV = "fastmcp" in sys.modules and "FASTMCP_ENV_FILE" not in os.environ

os.environ.setdefault("FASTMCP_ENV_FILE", os.devnull)
