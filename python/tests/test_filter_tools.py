"""Tests for search_tools_by_keywords: one Galaxy search per keyword, merged."""

from unittest.mock import MagicMock, Mock, patch

import pytest

from .test_helpers import galaxy_state, search_tools_by_keywords_fn

LISTING = [
    {"id": "csv_tool", "name": "CSV Parser", "description": "Parse CSV files", "versions": ["1.1"]},
    {
        "id": "tabular_tool",
        "name": "Tabular Processor",
        "description": "Process tabular data",
        "versions": ["2.0"],
    },
    {"id": "csv2tab", "name": "Convert", "description": "csv to tabular", "versions": ["1.0"]},
    {"id": "fasta_tool", "name": "FASTA Reader", "description": "Read FASTA", "versions": ["1.0"]},
]


def ids(result):
    return [tool["id"] for tool in result.data]


@pytest.fixture
def gi():
    mock_gi = MagicMock()
    mock_gi.url = "https://galaxy.example/api"
    mock_gi.tools.get_tools.return_value = LISTING
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_gi}):
        yield mock_gi


def galaxy_finds(gi, answers):
    """Make GET /api/tools?q=<keyword> answer ``answers[keyword]``."""

    def get(url, params):
        response = Mock()
        response.json.return_value = answers.get(params["q"], [])
        return response

    gi.make_get_request.side_effect = get


class TestSearchToolsByKeywords:
    def test_one_galaxy_search_per_keyword_and_no_detail_requests(self, gi):
        galaxy_finds(gi, {"csv": ["csv_tool"], "fasta": ["fasta_tool"]})

        result = search_tools_by_keywords_fn(["csv", "fasta"])

        assert ids(result) == ["csv_tool", "fasta_tool"]
        assert [c.kwargs["params"]["q"] for c in gi.make_get_request.call_args_list] == [
            "csv",
            "fasta",
        ]
        gi.tools.show_tool.assert_not_called()

    def test_each_tool_once_those_holding_more_keywords_first(self, gi):
        galaxy_finds(gi, {"csv": ["csv_tool", "csv2tab"], "tabular": ["tabular_tool", "csv2tab"]})

        result = search_tools_by_keywords_fn(["csv", "tabular"])

        assert ids(result) == ["csv2tab", "csv_tool", "tabular_tool"]
        assert result.data[0] == {
            "id": "csv2tab",
            "name": "Convert",
            "description": "csv to tabular",
            "versions": ["1.0"],
        }

    def test_a_failing_galaxy_search_leaves_the_listing(self, gi):
        gi.make_get_request.side_effect = RuntimeError("index unavailable")

        assert ids(search_tools_by_keywords_fn(["fasta"])) == ["fasta_tool"]

    def test_a_keyword_galaxy_finds_nothing_for_is_matched_in_the_listing(self, gi):
        # Galaxy answers [] when its search index has not been built yet.
        galaxy_finds(gi, {"csv": ["csv_tool"], "fasta": []})

        assert ids(search_tools_by_keywords_fn(["csv", "fasta"])) == ["csv_tool", "fasta_tool"]

    def test_blank_keywords_are_skipped(self, gi):
        galaxy_finds(gi, {"csv": ["csv_tool"]})

        assert ids(search_tools_by_keywords_fn(["csv", "  "])) == ["csv_tool"]
        assert gi.make_get_request.call_count == 1

    def test_not_connected(self):
        with patch.dict(galaxy_state, {"connected": False, "gi": None}):
            with pytest.raises(Exception):
                search_tools_by_keywords_fn(["csv"])

    def test_listing_error(self, gi):
        gi.tools.get_tools.side_effect = Exception("listing unavailable")

        with pytest.raises(ValueError, match="Failed to search tools by keywords"):
            search_tools_by_keywords_fn(["csv"])
