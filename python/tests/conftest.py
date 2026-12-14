"""
Pytest configuration and fixtures for Galaxy MCP server tests
"""

import asyncio
import os
from unittest.mock import Mock, patch

import pytest
from bioblend.galaxy import GalaxyInstance

from tests.live.options import add_live_options, deselect_unrequested_live, snapshot_live_env


def pytest_addoption(parser):
    add_live_options(parser)


def pytest_configure(config):
    snapshot_live_env(config)


def pytest_collection_modifyitems(config, items):
    deselect_unrequested_live(config, items)


@pytest.fixture
def mock_galaxy_instance():
    """Mock GalaxyInstance for tests"""
    mock_gi = Mock(spec=GalaxyInstance)
    # A real GalaxyInstance sets url in __init__ rather than on the class, so
    # Mock(spec=GalaxyInstance) does not have one. The routes that build their own
    # URL -- the dataset text preview among them -- read it.
    mock_gi.url = "http://localhost:8080/api"
    mock_gi.base_url = "http://localhost:8080"
    mock_gi.key = "test_key"
    # The routes that make their own requests send bioblend's headers with them.
    mock_gi.json_headers = {"Content-Type": "application/json", "x-api-key": "test_key"}
    mock_gi.timeout = None
    mock_gi.verify = True

    # Mock histories
    mock_histories = Mock()
    mock_histories.get_histories.return_value = [
        {"id": "test_history_1", "name": "Test History 1"},
        {"id": "test_history_2", "name": "Test History 2"},
    ]
    mock_histories.show_history.return_value = {
        "id": "test_history_1",
        "name": "Test History 1",
        "state": "ok",
    }
    mock_gi.histories = mock_histories

    # Mock tools
    mock_tools = Mock()
    mock_tools.get_tools.return_value = [
        {"id": "tool1", "name": "Test Tool 1"},
        {"id": "tool2", "name": "Test Tool 2"},
    ]
    mock_tools.get_tool_tests.return_value = []
    mock_gi.tools = mock_tools

    # Mock workflows
    mock_workflows = Mock()
    mock_workflows.get_workflows.return_value = [{"id": "workflow1", "name": "Test Workflow 1"}]
    mock_gi.workflows = mock_workflows

    # Mock invocations
    mock_invocations = Mock()
    mock_invocations.get_invocations.return_value = []
    mock_invocations.show_invocation.return_value = {
        "id": "inv1",
        "state": "ok",
        "workflow_id": "workflow1",
    }
    mock_gi.invocations = mock_invocations

    # Mock datasets
    mock_datasets = Mock()
    mock_datasets.show_dataset.return_value = {"id": "dataset1", "name": "test.txt"}
    mock_datasets.download_dataset.return_value = b"test content"
    mock_gi.datasets = mock_datasets

    # Mock config
    mock_config = Mock()
    mock_config.get_config.return_value = {
        "brand": "Galaxy",
        "logo_url": None,
        "welcome_url": None,
        "support_url": None,
        "citation_url": None,
        "terms_url": None,
        "allow_user_creation": True,
        "allow_user_deletion": False,
        "enable_quotas": True,
        "ftp_upload_site": None,
        "wiki_url": None,
        "screencasts_url": None,
        "library_import_dir": None,
        "user_library_import_dir": None,
        "allow_library_path_paste": False,
        "enable_unique_workflow_defaults": False,
    }
    mock_config.get_version.return_value = {
        "version_major": "23.1",
        "version_minor": "1",
        "extra": {},
    }
    mock_gi.config = mock_config

    # Mock users
    mock_users = Mock()
    mock_users.get_current_user.return_value = {
        "id": "user1",
        "email": "test@example.com",
        "username": "testuser",
    }
    mock_users.get_credentials_for_tool.return_value = None
    mock_gi.users = mock_users

    return mock_gi


@pytest.fixture(autouse=True)
def _no_ambient_dotenv(monkeypatch):
    """Keep a .env above the checkout (find_dotenv searches every parent) out of the tests.

    Tests that exercise .env handling put one in a temporary directory and read it for real.
    """
    from galaxy_mcp import server

    monkeypatch.setattr(server, "startup_dotenv", server._Dotenv())
    monkeypatch.setattr(
        server, "startup_credentials", server._ConfiguredCredentials(None, None, None)
    )
    monkeypatch.setattr(server, "_read_dotenv", server._Dotenv)


@pytest.fixture(autouse=True)
def _reset_galaxy_state():
    """Reset galaxy state for each test"""
    from galaxy_mcp import http_security
    from galaxy_mcp.server import (
        _DATATYPES_MAPPING_CACHE,
        _RUN_NAMES,
        _TOOL_SCHEMA_CACHE,
        _named_connections,
        _session_connections,
        galaxy_state,
        get_manifest_json,
    )
    from galaxy_mcp.version import TOOL_REQUIREMENTS, clear_version_cache

    # Clear lru_cache to prevent test pollution
    get_manifest_json.cache_clear()
    # run_http_server marks the process as serving HTTP for good; tests that call it
    # must not leave every later test looking like an HTTP caller.
    http_security._serving_http = False

    # Clear schema caches to prevent cross-test pollution
    _TOOL_SCHEMA_CACHE.clear()
    _DATATYPES_MAPPING_CACHE.clear()
    _RUN_NAMES.clear()
    # The version cache outlives a connection on purpose, so a test that wants a
    # particular server version has to start from nothing remembered.
    clear_version_cache()

    # A test that declares a requirement of its own must not leave it on the registry the
    # manifest and unsupported_tools are built from.
    declared = TOOL_REQUIREMENTS.copy()

    # Save original state
    original_state = galaxy_state.copy()
    original_session_connections = _session_connections.copy()

    # Clear state
    galaxy_state.clear()
    galaxy_state.update({"url": None, "api_key": None, "gi": None, "connected": False})
    _session_connections.clear()
    _named_connections.clear()

    yield

    # Restore original state
    galaxy_state.clear()
    galaxy_state.update(original_state)
    _session_connections.clear()
    _session_connections.update(original_session_connections)
    _named_connections.clear()
    TOOL_REQUIREMENTS.clear()
    TOOL_REQUIREMENTS.update(declared)


@pytest.fixture
def _test_env():
    """Set up test environment variables"""
    original_env = os.environ.copy()

    # Clear Galaxy env variables first
    os.environ.pop("GALAXY_URL", None)
    os.environ.pop("GALAXY_API_KEY", None)

    # Set test values
    os.environ["GALAXY_URL"] = "https://test.galaxy.com"
    os.environ["GALAXY_API_KEY"] = "test_api_key"

    yield

    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mcp_server_instance(mock_galaxy_instance, _test_env):
    """Create MCP server instance with mocked Galaxy"""
    # Import and reset galaxy state
    from galaxy_mcp.server import galaxy_state

    # Save original state
    original_state = galaxy_state.copy()

    try:
        with patch("galaxy_mcp.server.GalaxyInstance", return_value=mock_galaxy_instance):
            # Initialize galaxy state
            galaxy_state["gi"] = mock_galaxy_instance
            galaxy_state["connected"] = True
            galaxy_state["url"] = os.environ["GALAXY_URL"]
            galaxy_state["api_key"] = os.environ["GALAXY_API_KEY"]

            from galaxy_mcp.server import mcp

            yield mcp
    finally:
        # Restore original state
        galaxy_state.clear()
        galaxy_state.update(original_state)


@pytest.fixture
def event_loop():
    """Create event loop for async tests"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class MockMCPContext:
    """Mock MCP context for testing tools"""

    def __init__(self, session_data=None):
        self.session_data = session_data or {}
        self.request_id = "test-request-123"
