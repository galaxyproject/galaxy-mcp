"""create_collection: datasets already in a history grouped into a new collection."""

from unittest.mock import patch

import bioblend
import pytest

from .test_helpers import create_collection_fn, galaxy_state

CREATED = {
    "id": "c0000001",
    "hid": 7,
    "name": "Samples",
    "collection_type": "list:paired",
    "element_count": 2,
    "history_id": "h0001",
}


def _create(gi, *args, **kwargs):
    with patch.dict(galaxy_state, {"connected": True, "gi": gi}):
        return create_collection_fn(*args, **kwargs)


class TestCreateCollection:
    def test_a_list_names_one_dataset_per_element(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_dataset_collection.return_value = {
            **CREATED,
            "name": "Reads",
            "collection_type": "list",
        }
        result = _create(
            mock_galaxy_instance,
            "h0001",
            " Reads ",
            "list",
            [{"name": "s1", "dataset": "d1"}, {"name": "s2", "dataset": "d2"}],
        )
        mock_galaxy_instance.histories.create_dataset_collection.assert_called_once_with(
            "h0001",
            {
                "name": "Reads",
                "collection_type": "list",
                "element_identifiers": [
                    {"name": "s1", "src": "hda", "id": "d1"},
                    {"name": "s2", "src": "hda", "id": "d2"},
                ],
            },
            copy_elements=True,
        )
        assert result.success is True
        assert result.data == {
            "id": "c0000001",
            "hid": 7,
            "name": "Reads",
            "collection_type": "list",
            "element_count": 2,
            "history_id": "h0001",
        }

    def test_a_list_paired_nests_a_pair_per_sample(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_dataset_collection.return_value = CREATED
        _create(
            mock_galaxy_instance,
            "h0001",
            "Samples",
            "list:paired",
            [
                {"name": "s1", "forward": "f1", "reverse": "r1"},
                {"name": "s2", "forward": "f2", "reverse": "r2"},
            ],
        )
        description = mock_galaxy_instance.histories.create_dataset_collection.call_args[0][1]
        assert description["element_identifiers"][1] == {
            "name": "s2",
            "src": "new_collection",
            "collection_type": "paired",
            "element_identifiers": [
                {"name": "forward", "src": "hda", "id": "f2"},
                {"name": "reverse", "src": "hda", "id": "r2"},
            ],
        }

    def test_a_paired_collection_is_one_pair(self, mock_galaxy_instance):
        mock_galaxy_instance.histories.create_dataset_collection.return_value = {
            **CREATED,
            "collection_type": "paired",
        }
        _create(mock_galaxy_instance, "h0001", "Pair", "paired", [{"forward": "f", "reverse": "r"}])
        description = mock_galaxy_instance.histories.create_dataset_collection.call_args[0][1]
        assert description["element_identifiers"] == [
            {"name": "forward", "src": "hda", "id": "f"},
            {"name": "reverse", "src": "hda", "id": "r"},
        ]

    @pytest.mark.parametrize(
        ("name", "collection_type", "elements", "sentence"),
        [
            (" ", "list", [{"name": "a", "dataset": "d"}], "name must not be empty."),
            ("x", "list", [], "elements must name at least one element."),
            ("x", "list", [{"name": "a", "file": "d"}], "got 'file'."),
            ("x", "list", [{"name": "a", "dataset": " "}], "must not be empty."),
            ("x", "list", [{"dataset": "d"}], "Every element of a list collection needs a name."),
            (
                "x",
                "list",
                [{"name": "a", "dataset": "d"}, {"name": "a", "dataset": "e"}],
                "Element names must be unique.",
            ),
            ("x", "list", [{"name": "a", "forward": "f"}], "Each list element takes a name"),
            (
                "x",
                "paired",
                [{"forward": "f", "reverse": "r"}, {"forward": "g", "reverse": "s"}],
                "A paired collection takes exactly one element",
            ),
            (
                "x",
                "paired",
                [{"name": "s1", "forward": "f", "reverse": "r"}],
                "and no name.",
            ),
            (
                "x",
                "list:paired",
                [{"name": "a", "forward": "f"}],
                "Each list:paired element takes a name, forward and reverse.",
            ),
        ],
    )
    def test_refuses_before_sending(
        self, mock_galaxy_instance, name, collection_type, elements, sentence
    ):
        with pytest.raises(ValueError, match="Nothing was sent to Galaxy") as refused:
            _create(mock_galaxy_instance, "h0001", name, collection_type, elements)
        assert sentence in str(refused.value)
        mock_galaxy_instance.histories.create_dataset_collection.assert_not_called()

    @pytest.mark.parametrize("history_id", ["", " "])
    def test_refuses_an_empty_history_id_before_sending(self, mock_galaxy_instance, history_id):
        with pytest.raises(
            ValueError, match="^history_id must not be empty. Nothing was sent to Galaxy.$"
        ):
            _create(mock_galaxy_instance, history_id, "x", "list", [{"name": "a", "dataset": "d"}])
        mock_galaxy_instance.histories.create_dataset_collection.assert_not_called()

    def test_refuses_more_than_the_cap(self, mock_galaxy_instance):
        elements = [{"name": f"s{i}", "dataset": f"d{i}"} for i in range(501)]
        with pytest.raises(ValueError, match="at most 500 elements in one call; got 501"):
            _create(mock_galaxy_instance, "h0001", "x", "list", elements)

    def test_galaxys_refusal_is_worded_by_format_error(self, mock_galaxy_instance):
        body = '{"err_msg": "HistoryDatasetAssociation not found", "err_code": 404001}'
        mock_galaxy_instance.histories.create_dataset_collection.side_effect = (
            bioblend.ConnectionError(
                f"Unexpected HTTP status code: 404: {body}", body=body, status_code=404
            )
        )
        with pytest.raises(
            ValueError, match="Create collection failed: .*HistoryDatasetAssociation not found"
        ):
            _create(mock_galaxy_instance, "h0001", "x", "list", [{"name": "a", "dataset": "d9"}])
