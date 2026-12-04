"""Galaxy MCP - Model Context Protocol server for Galaxy bioinformatics platform."""

__version__ = "1.13.0.dev0"
__author__ = "Dannon Baker"
__email__ = "dannon.baker@gmail.com"

from . import _fastmcp_env  # noqa: F401  (before .server imports fastmcp)
from .server import *
