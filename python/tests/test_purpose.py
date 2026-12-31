"""Purpose notes: run_tool's, run_user_tool's and create_history's purpose, and update_purpose."""

from unittest.mock import patch

import pytest

from .test_helpers import (
    create_history_fn,
    galaxy_state,
    run_tool_fn,
    run_user_tool_fn,
    update_purpose_fn,
)

NOTE = "AI assistant: Check read quality before trimming"


def _connected(gi):
    return patch.dict(galaxy_state, {"connected": True, "gi": gi})


# A FastQC run mapped over a one-sample list: two datasets and the two collections that
# gather them. FastQC has no collection output of its own.
MAPPED_FASTQC = {
    "jobs": [{"id": "j1"}],
    "outputs": [{"id": "d1"}, {"id": "d2"}, {"id": "d1"}],
    "output_collections": [],
    "implicit_collections": [{"id": "c1"}, {"id": "c2"}],
}


def _kept(ids):
    return [{"id": item_id, "annotation": NOTE} for item_id in ids]


class TestRunToolPurpose:
    def test_before_27_only_the_datasets_keep_the_purpose(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = MAPPED_FASTQC
        mock_galaxy_instance.url = "https://galaxy.test/api"
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1", "d2"])
        # Galaxy before 27.0 drops a collection's annotation and reports nothing changed.
        mock_galaxy_instance.histories.update_dataset_collection.return_value = {}
        with _connected(mock_galaxy_instance):
            result = run_tool_fn(
                "h1", "fastqc", {}, purpose="  Check read quality before trimming "
            )
        mock_galaxy_instance.make_put_request.assert_called_once_with(
            "https://galaxy.test/api/histories/h1/contents",
            payload={
                "items": [
                    {"history_content_type": "dataset", "id": "d1"},
                    {"history_content_type": "dataset", "id": "d2"},
                ],
                "annotation": NOTE,
            },
            params={"keys": "id,annotation"},
        )
        calls = mock_galaxy_instance.histories.update_dataset_collection.call_args_list
        assert [c.args for c in calls] == [("h1", "c1"), ("h1", "c2")]
        assert result.message.endswith(". Purpose saved on 2 output(s).")

    def test_from_27_the_collections_keep_it_too(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = MAPPED_FASTQC
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1", "d2"])
        mock_galaxy_instance.histories.update_dataset_collection.return_value = {"annotation": NOTE}
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose="Check read quality before trimming")
        assert result.message.endswith(". Purpose saved on 4 output(s).")

    def test_one_request_reaches_every_dataset(self, mock_galaxy_instance):
        outputs = [{"id": f"d{n}"} for n in range(150)]
        mock_galaxy_instance.tools.run_tool.return_value = {"outputs": outputs}
        mock_galaxy_instance.make_put_request.return_value = _kept(o["id"] for o in outputs)
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose="Check read quality before trimming")
        assert mock_galaxy_instance.make_put_request.call_count == 1
        assert "Purpose saved on 150 output(s)." in result.message

    def test_a_purpose_that_fails_does_not_fail_the_run(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = {"outputs": [{"id": "d1"}]}
        mock_galaxy_instance.make_put_request.side_effect = RuntimeError("403")
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose="QC")
        assert result.success is True
        assert result.message.endswith(". The purpose could not be saved on the outputs.")

    def test_counts_each_requested_dataset_once(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = {"outputs": [{"id": "d1"}]}
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1", "d1", "d9"])
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose="Check read quality before trimming")
        assert result.message.endswith(". Purpose saved on 1 output(s).")

    def test_a_malformed_collection_list_does_not_fail_the_run(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = {
            "outputs": [{"id": "d1"}],
            "output_collections": True,
            "implicit_collections": "c1",
        }
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1"])
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose="Check read quality before trimming")
        assert result.success is True
        assert result.message.endswith(". Purpose saved on 1 output(s).")
        mock_galaxy_instance.histories.update_dataset_collection.assert_not_called()

    def test_without_a_purpose_nothing_is_annotated(self, mock_galaxy_instance):
        mock_galaxy_instance.tools.run_tool.return_value = {"outputs": [{"id": "d1"}]}
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {})
        mock_galaxy_instance.make_put_request.assert_not_called()
        assert "urpose" not in result.message

    @pytest.mark.parametrize("purpose", ["", "   "])
    def test_an_empty_purpose_means_none(self, mock_galaxy_instance, purpose):
        mock_galaxy_instance.tools.run_tool.return_value = {"outputs": [{"id": "d1"}]}
        with _connected(mock_galaxy_instance):
            result = run_tool_fn("h1", "fastqc", {}, purpose=purpose)
        mock_galaxy_instance.make_put_request.assert_not_called()
        assert "urpose" not in result.message

    @pytest.mark.parametrize(
        "purpose", ["two\nlines", "tab\there", "two\u2028lines", "two\u2029paragraphs", "x" * 301]
    )
    def test_refuses_a_purpose_that_is_not_one_short_paragraph(self, mock_galaxy_instance, purpose):
        with _connected(mock_galaxy_instance), pytest.raises(ValueError) as err:
            run_tool_fn("h1", "fastqc", {}, purpose=purpose)
        assert str(err.value) == (
            "purpose must be one paragraph of 1 to 300 characters, without line breaks or "
            "control characters. Nothing was sent to Galaxy."
        )
        mock_galaxy_instance.tools.run_tool.assert_not_called()


class TestRunUserToolPurpose:
    def test_saves_the_purpose_on_the_outputs(self, mock_galaxy_instance):
        mock_galaxy_instance.url = "https://galaxy.test/api"
        mock_galaxy_instance.make_get_request.return_value.json.return_value = {
            "tool_id": "row_filter",
            "representation": {"version": "1.0"},
        }
        mock_galaxy_instance.make_post_request.return_value = {
            "outputs": [{"id": "d1"}],
            "jobs": [{"id": "j1"}],
        }
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1"])
        with _connected(mock_galaxy_instance):
            result = run_user_tool_fn(
                "h1",
                "61d15277-a911-45ef-aa66-5385146578cc",
                {},
                purpose="Check read quality before trimming",
            )
        mock_galaxy_instance.make_put_request.assert_called_once_with(
            "https://galaxy.test/api/histories/h1/contents",
            payload={
                "items": [{"history_content_type": "dataset", "id": "d1"}],
                "annotation": NOTE,
            },
            params={"keys": "id,annotation"},
        )
        assert result.message.endswith(". Purpose saved on 1 output(s).")


class TestCreateHistoryPurpose:
    def test_writes_the_annotation_after_creating(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_history.return_value = {
            "id": "h9",
            "name": "A",
            "annotation": None,
        }
        mock_galaxy_instance.histories.update_history.return_value = {
            "id": "h9",
            "name": "A",
            "annotation": "AI assistant: RNA-seq of sample A",
        }
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose="RNA-seq of sample A")
        mock_galaxy_instance.histories.update_history.assert_called_once_with(
            "h9", annotation="AI assistant: RNA-seq of sample A"
        )
        assert result.data["annotation"] == "AI assistant: RNA-seq of sample A"
        assert result.message == "Created history 'A'. Purpose saved as its annotation."

    def test_a_failed_annotation_keeps_the_history(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_history.return_value = {"id": "h9", "name": "A"}
        mock_galaxy_instance.histories.update_history.side_effect = RuntimeError("500")
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose="RNA-seq of sample A")
        assert result.success is True
        assert result.data["id"] == "h9"
        assert result.message == (
            "Created history 'A'. The purpose could not be saved as its annotation."
        )

    def test_counts_as_saved_only_when_galaxy_answers_with_it(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_history.return_value = {"id": "h9", "name": "A"}
        mock_galaxy_instance.histories.update_history.return_value = {
            "id": "h9",
            "annotation": None,
        }
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose="RNA-seq of sample A")
        assert result.data["annotation"] is None
        assert result.message == (
            "Created history 'A'. The purpose could not be saved as its annotation."
        )

    def test_a_reply_that_is_not_a_history_is_not_merged(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_history.return_value = {"id": "h9", "name": "A"}
        mock_galaxy_instance.histories.update_history.return_value = "ok"
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose="RNA-seq of sample A")
        assert result.data == {"id": "h9", "name": "A"}
        assert result.message == (
            "Created history 'A'. The purpose could not be saved as its annotation."
        )

    def test_a_history_without_an_id_is_kept_and_the_purpose_unsaved(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_history.return_value = {"name": "A"}
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose="RNA-seq of sample A")
        mock_galaxy_instance.histories.update_history.assert_not_called()
        assert result.success is True
        assert result.message == (
            "Created history 'A'. The purpose could not be saved as its annotation."
        )

    @pytest.mark.parametrize("purpose", [None, "", "  "])
    def test_without_a_purpose_the_message_is_unchanged(self, mock_galaxy_instance, purpose):
        mock_galaxy_instance.histories.create_history.return_value = {"id": "h9", "name": "A"}
        with _connected(mock_galaxy_instance):
            result = create_history_fn("A", purpose=purpose)
        mock_galaxy_instance.histories.update_history.assert_not_called()
        assert result.message == "Created history 'A'"


class TestUpdatePurpose:
    def test_leaves_a_note_a_person_wrote(self, mock_galaxy_instance):
        mock_galaxy_instance.make_get_request.return_value.json.return_value = [
            {"id": "d1", "annotation": None},
            {"id": "d2", "annotation": "Rerun this one"},
            {"id": "d3", "annotation": "AI assistant: Trim reads"},
        ]
        mock_galaxy_instance.make_put_request.return_value = _kept(["d1", "d3"])
        with _connected(mock_galaxy_instance):
            result = update_purpose_fn(
                "h1", "Check read quality before trimming", ["d1", "d2", "d3"]
            )
        assert mock_galaxy_instance.make_put_request.call_args.kwargs["payload"] == {
            "items": [
                {"history_content_type": "dataset", "id": "d1"},
                {"history_content_type": "dataset", "id": "d3"},
            ],
            "annotation": NOTE,
        }
        assert result.data == {"updated": ["d1", "d3"], "kept": ["d2"], "missing": []}
        assert (
            result.message == 'Updated 2 note(s). Left 1 that did not start with "AI assistant: ".'
        )

    def test_a_persons_history_note_is_not_replaced(self, mock_galaxy_instance):
        mock_galaxy_instance.make_get_request.return_value.json.return_value = {
            "id": "h1",
            "annotation": "My thesis data",
        }
        with _connected(mock_galaxy_instance):
            result = update_purpose_fn("h1", "RNA-seq of sample A")
        mock_galaxy_instance.make_put_request.assert_not_called()
        assert result.data == {"updated": [], "kept": ["h1"], "missing": []}

    def test_the_history_id_stays_one_path_segment(self, mock_galaxy_instance):
        mock_galaxy_instance.url = "https://galaxy.test/api"
        mock_galaxy_instance.make_get_request.return_value.json.return_value = {
            "id": "w1",
            "annotation": "My workflow",
        }
        with _connected(mock_galaxy_instance):
            update_purpose_fn("../workflows/w1", "RNA-seq of sample A")
        assert mock_galaxy_instance.make_get_request.call_args.args == (
            "https://galaxy.test/api/histories/..%2Fworkflows%2Fw1",
        )

    def test_counts_only_the_notes_galaxys_reply_shows(self, mock_galaxy_instance):
        mock_galaxy_instance.make_get_request.return_value.json.return_value = [
            {"id": "d1", "annotation": None},
            {"id": "d2", "annotation": None},
        ]
        mock_galaxy_instance.make_put_request.return_value = [
            *_kept(["d1"]),
            {"id": "d2", "annotation": None},
        ]
        with _connected(mock_galaxy_instance):
            result = update_purpose_fn("h1", "Check read quality before trimming", ["d1", "d2"])
        assert mock_galaxy_instance.make_put_request.call_args.kwargs["params"] == {
            "keys": "id,annotation"
        }
        assert result.data == {"updated": ["d1"], "kept": [], "missing": []}
        assert result.message == "Updated 1 note(s). Galaxy's reply did not show the note on 1."

    @pytest.mark.parametrize(("annotation", "updated"), [(NOTE, ["h1"]), (None, [])])
    def test_the_history_counts_when_galaxys_reply_shows_its_note(
        self, mock_galaxy_instance, annotation, updated
    ):
        mock_galaxy_instance.make_get_request.return_value.json.return_value = {
            "id": "h1",
            "annotation": None,
        }
        mock_galaxy_instance.make_put_request.return_value = {"id": "h1", "annotation": annotation}
        with _connected(mock_galaxy_instance):
            result = update_purpose_fn("h1", "Check read quality before trimming")
        assert mock_galaxy_instance.make_put_request.call_args.kwargs["params"] == {
            "keys": "id,annotation"
        }
        assert result.data == {"updated": updated, "kept": [], "missing": []}

    def test_reads_many_datasets_twenty_ids_at_a_time(self, mock_galaxy_instance):
        named = [f"d{n}" for n in range(45)]
        mock_galaxy_instance.make_get_request.return_value.json.side_effect = [
            [{"id": item_id, "annotation": None} for item_id in named[start : start + 20]]
            for start in (0, 20, 40)
        ]
        mock_galaxy_instance.make_put_request.return_value = _kept(named)
        with _connected(mock_galaxy_instance):
            result = update_purpose_fn("h1", "Check read quality before trimming", named)
        reads = [
            call.kwargs["params"] for call in mock_galaxy_instance.make_get_request.call_args_list
        ]
        assert [read["limit"] for read in reads] == [20, 20, 5]
        assert reads[2]["qv"] == [",".join(f"dataset-{item_id}" for item_id in named[40:])]
        assert result.data == {"updated": named, "kept": [], "missing": []}

    def test_an_empty_dataset_list_is_refused(self, mock_galaxy_instance):
        with (
            _connected(mock_galaxy_instance),
            pytest.raises(ValueError, match="dataset_ids must name at least one dataset"),
        ):
            update_purpose_fn("h1", "RNA-seq of sample A", [])
        mock_galaxy_instance.make_get_request.assert_not_called()
        mock_galaxy_instance.make_put_request.assert_not_called()
