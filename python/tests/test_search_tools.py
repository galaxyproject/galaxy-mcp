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
    def test_one_row_per_tool_the_newest_version(self):
        listing = [
            tool(f"{GUID}/1.1.0", "Select first", "lines", "1.1.0", ["1.1.0", "9.3"]),
            tool(f"{GUID}/9.3", "Select first", "lines", "9.3", ["1.1.0", "9.3"]),
        ]
        assert ids(_rank_tools("select first", listing, [])) == [f"{GUID}/9.3"]

    def test_galaxy_search_adds_tools_no_field_holds(self):
        listing = [
            tool("tp_head_tool", "Select first", "of a dataset"),
            tool("cat1", "Concatenate"),
        ]
        assert ids(_rank_tools("print the top of a file", listing, ["tp_head_tool"])) == [
            "tp_head_tool"
        ]

    def test_versioned_ids_from_galaxy_search_find_the_listed_tool(self):
        listing = [tool(f"{GUID}/9.3", "Select first", "", "9.3")]
        assert ids(_rank_tools("head", listing, [f"{GUID}/1.1.0"])) == [f"{GUID}/9.3"]

    def test_ids_galaxy_search_returns_that_are_not_listed_are_dropped(self):
        assert _rank_tools("anything", [tool("cat1", "Concatenate")], ["gone1"]) == []

    def test_id_then_name_then_containing_then_words(self):
        listing = [
            tool("filter_tabular", "Filter Tabular", "rows"),
            tool("vcffilter", "VCFfilter", "by filter rules"),
            tool("Filter1", "Filter", "data on any column"),
            tool("bamtools", "BAM tools", "filter reads"),
        ]
        ranked = ids(_rank_tools("filter", listing, ["bamtools", "vcffilter"]))
        assert ranked[0] == "Filter1"  # the name is the query
        assert set(ranked[1:3]) == {"filter_tabular", "vcffilter"}  # name holds it
        assert ranked[3] == "bamtools"  # description only
        assert ids(_rank_tools("FILTER1", listing, []))[0] == "Filter1"  # the ID, case ignored

    def test_a_query_word_in_the_name_outranks_one_in_the_description(self):
        listing = [
            tool("a", "Join two datasets", "side by side using a column"),
            tool("b", "Column join", "on a shared key"),
        ]
        assert ids(_rank_tools("column join", listing, [])) == ["b", "a"]

    def test_long_query_needs_all_but_one_word(self):
        listing = [
            tool("xlsx2tsv", "Excel to tabular", "converts xlsx"),
            tool("other", "Excel viewer", ""),
        ]
        ranked = ids(_rank_tools("convert excel xlsx sheet", listing, []))
        assert ranked == ["xlsx2tsv"]

    def test_stopwords_do_not_count(self):
        listing = [tool("cat1", "Concatenate", "datasets tail-to-head")]
        assert _rank_tools("the data of a file", listing, []) == []

    def test_galaxy_order_breaks_ties(self):
        listing = [tool("one", "Sort A"), tool("two", "Sort B")]
        assert ids(_rank_tools("sort", listing, ["two", "one"])) == ["two", "one"]

    def test_every_substring_match_is_still_returned(self):
        listing = [tool(f"t{i}", f"Matchable {i}", "x") for i in range(30)]
        assert len(_rank_tools("atchab", listing, [])) == 30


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
