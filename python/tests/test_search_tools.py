"""search_tools_by_name: where its candidates come from and the order they are returned in."""

from unittest.mock import Mock, patch

import pytest

from galaxy_mcp.server import _rank_tools, galaxy_state

from .test_helpers import search_tools_fn

GUID = "toolshed.g2.bx.psu.edu/repos/bgruening/text_processing/tp_head_tool"


def tool(tool_id, name="", description="", version=None, versions=None, section=""):
    row = {"id": tool_id, "name": name, "description": description}
    if version is not None:
        row["version"] = version
        row["versions"] = versions or [version]
    if section:
        row["panel_section_name"] = section
    return row


def ids(rows):
    return [row["id"] for row in rows]


def galaxy_answers(mock_gi, found=None, error=None):
    """Make GET /api/tools?q= answer ``found``, or raise ``error``."""
    response = Mock()
    if error is not None:
        response.raise_for_status.side_effect = error
    response.json.return_value = found if found is not None else []
    mock_gi.make_get_request.return_value = response


class TestRankTools:
    def test_galaxy_order_one_row_per_tool_the_newest_version(self):
        listing = [
            tool(f"{GUID}/1.1.0", "Select first", "lines", "1.1.0", ["1.1.0", "9.3"]),
            tool("cat1", "Concatenate"),
            tool(f"{GUID}/9.3", "Select first", "lines", "9.3", ["1.1.0", "9.3"]),
        ]
        found = ["cat1", f"{GUID}/1.1.0", f"{GUID}/9.3"]
        assert ids(_rank_tools("first lines", listing, found)) == ["cat1", f"{GUID}/9.3"]

    def test_only_what_galaxy_returned(self):
        listing = [
            tool("tp_head_tool", "Select first", "of a dataset"),
            tool("cat1", "Concatenate"),
        ]
        assert ids(_rank_tools("select first", listing, ["cat1"])) == ["cat1"]

    def test_ids_galaxy_search_returns_that_are_not_listed_are_dropped(self):
        listing = [tool("cat1", "Concatenate")]
        assert ids(_rank_tools("concatenate", listing, ["gone1", "cat1"])) == ["cat1"]

    @pytest.mark.parametrize("query", ["Filter1", "FILTER1", " filter1 "])
    def test_the_tool_whose_id_is_the_query_comes_first(self, query):
        listing = [tool("filter_tabular", "Filter Tabular"), tool("Filter1", "Filter")]
        assert ids(_rank_tools(query, listing, ["filter_tabular", "Filter1"])) == [
            "Filter1",
            "filter_tabular",
        ]

    def test_a_short_or_unversioned_id_names_the_newest_version(self):
        listing = [
            tool(f"{GUID}/1.1.0", "Select first", "", "1.1.0", ["1.1.0", "9.3"]),
            tool(f"{GUID}/9.3", "Select first", "", "9.3", ["1.1.0", "9.3"]),
            tool("cat1", "Concatenate"),
        ]
        for query in ("tp_head_tool", GUID):
            assert ids(_rank_tools(query, listing, ["cat1"])) == [f"{GUID}/9.3", "cat1"]

    def test_a_full_versioned_id_names_that_version(self):
        listing = [
            tool(f"{GUID}/1.1.0", "Select first", "", "1.1.0", ["1.1.0", "9.3"]),
            tool(f"{GUID}/9.3", "Select first", "", "9.3", ["1.1.0", "9.3"]),
            tool("cat1", "Concatenate"),
        ]
        ranked = _rank_tools(f"{GUID}/1.1.0", listing, ["cat1", f"{GUID}/9.3"])
        assert ids(ranked) == [f"{GUID}/1.1.0", "cat1"]

    def test_a_hidden_tool_found_by_id_comes_first(self):
        hidden = tool("sort1", "Sort")
        assert ids(_rank_tools("sort1", [tool("cat1", "Concatenate")], ["cat1"], [hidden])) == [
            "sort1",
            "cat1",
        ]

    def test_without_galaxy_the_listing_is_matched_in_its_order(self):
        listing = [
            tool("count1", "Count", "occurrences of each record"),
            tool("cat1", "Concatenate", "count occurrences, then join"),
            tool("grep1", "Select", "matching lines, and count them"),
        ]
        # The substring match first, then the tool holding every word.
        assert ids(_rank_tools("count occurrences", listing, [])) == ["cat1", "count1"]
        # Galaxy answering only tools the listing does not hold counts as no answer.
        assert ids(_rank_tools("count occurrences", listing, ["gone1"])) == ["cat1", "count1"]

    def test_every_substring_match_is_still_returned(self):
        listing = [tool(f"t{i}", f"Matchable {i}", "x") for i in range(30)]
        assert len(_rank_tools("atchab", listing, [])) == 30

    def test_rows_without_an_id_are_skipped(self):
        listing = [{"name": "Concatenate"}, tool("cat1", "Concatenate")]
        assert ids(_rank_tools("concatenate", listing, [])) == ["cat1"]
        assert ids(_rank_tools("concatenate", listing, ["cat1"])) == ["cat1"]


@pytest.fixture
def connected(mock_galaxy_instance):
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        yield mock_galaxy_instance


class TestSearchToolsByName:
    def test_asks_galaxy_search_with_the_query(self, connected):
        connected.tools.get_tools.return_value = [tool("tp_head_tool", "Select first")]
        galaxy_answers(connected, ["tp_head_tool"])

        result = search_tools_fn("first lines of a file")

        assert ids(result.data) == ["tp_head_tool"]
        connected.make_get_request.assert_called_once_with(
            f"{connected.url}/tools", params={"q": "first lines of a file"}
        )

    def test_an_empty_query_is_not_sent_to_galaxy_search(self, connected):
        connected.tools.get_tools.return_value = [tool("cat1", "Concatenate")]
        galaxy_answers(connected, ["cat1"])

        assert ids(search_tools_fn("  ").data) == ["cat1"]
        connected.make_get_request.assert_not_called()

    def test_a_failing_galaxy_search_leaves_the_listing(self, connected):
        connected.tools.get_tools.return_value = [tool("cat1", "Concatenate")]
        galaxy_answers(connected, error=RuntimeError("index unavailable"))

        assert ids(search_tools_fn("concatenate").data) == ["cat1"]

    def test_hidden_tool_found_by_id_capitalised(self, connected):
        connected.tools.get_tools.return_value = [tool("cat1", "Concatenate")]
        galaxy_answers(connected, [])
        connected.tools.show_tool.side_effect = lambda tool_id: (
            {"id": "sort1", "name": "Sort", "hidden": True, "inputs": [], "help": "..."}
            if tool_id == "sort1"
            else (_ for _ in ()).throw(RuntimeError("404"))
        )

        result = search_tools_fn("Sort1")

        assert result.data == [{"id": "sort1", "name": "Sort", "hidden": True}]
        assert [c.args[0] for c in connected.tools.show_tool.call_args_list] == ["Sort1", "sort1"]

    @pytest.mark.parametrize("query", ["sort", "sort rows", "cat1"])
    def test_no_lookup_for_words_or_listed_ids(self, connected, query):
        connected.tools.get_tools.return_value = [tool("cat1", "Concatenate")]
        galaxy_answers(connected, [])

        search_tools_fn(query)

        connected.tools.show_tool.assert_not_called()
