"""
Test workflow-related operations
"""

import inspect
import re
from unittest.mock import Mock, patch

import pytest
from bioblend.galaxy import GalaxyInstance

from galaxy_mcp.server import (
    _DATATYPES_MAPPING_CACHE,
    _coerce_optional_json_dict,
    _get_datatypes_mapping,
    _invocation_outcome,
    _resolve_workflow_slots,
    galaxy_state,
)

from .test_helpers import (
    cancel_workflow_invocation_fn,
    extract_workflow_from_history_fn,
    get_invocations_fn,
    get_iwc_workflows_fn,
    get_workflow_details_fn,
    get_workflow_input_template_fn,
    import_workflow_fn,
    import_workflow_from_iwc_fn,
    invoke_workflow_fn,
    list_workflows_fn,
    search_iwc_workflows_fn,
)


class TestGetInvocationsRefusesAnErrorBody:
    """Galaxy can answer 200 with {err_msg, err_code} instead of the thing asked for.

    bioblend hands that dict straight back, so the list path used to measure it with
    len() and report the error as a success: success=True, the error itself as the
    data, and a count of however many keys that error dict happened to have.

    Any reply carrying err_msg is refused, not only the two-key shape.
    """

    ERROR_BODY = {"err_msg": "Invocation not accessible", "err_code": 403002}

    def test_a_200_error_body_is_refused_not_counted(self, mock_galaxy_instance):
        mock_galaxy_instance.invocations._get.return_value = self.ERROR_BODY

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError) as exc:
                get_invocations_fn()

        message = str(exc.value)
        assert "Invocation not accessible" in message
        assert "err_code=403002" in message

    def test_the_same_body_from_the_single_invocation_path(self, mock_galaxy_instance):
        mock_galaxy_instance.invocations.show_invocation.return_value = self.ERROR_BODY

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="Invocation not accessible"):
                get_invocations_fn(invocation_id="a1b2c3d4e5f6789a")

    def test_step_details_reaches_galaxy_for_one_invocation(self, mock_galaxy_instance):
        """show_invocation can't send step_details, and without it every step's jobs are empty."""
        mock_galaxy_instance.invocations._make_url.return_value = "URL/1e1d0c0b0a090807"
        mock_galaxy_instance.invocations._get.return_value = {"id": "1e1d0c0b0a090807", "steps": []}

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn(invocation_id="1e1d0c0b0a090807", step_details=True)

        mock_galaxy_instance.invocations._make_url.assert_called_once_with("1e1d0c0b0a090807")
        mock_galaxy_instance.invocations._get.assert_called_once_with(
            url="URL/1e1d0c0b0a090807", params={"step_details": "true"}
        )
        mock_galaxy_instance.invocations.show_invocation.assert_not_called()
        assert result.data == {"id": "1e1d0c0b0a090807", "steps": []}

    def test_one_invocation_without_step_details_is_the_plain_show(self, mock_galaxy_instance):
        mock_galaxy_instance.invocations.show_invocation.return_value = {"id": "1e1d0c0b0a090807"}

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            get_invocations_fn(invocation_id="1e1d0c0b0a090807")

        mock_galaxy_instance.invocations.show_invocation.assert_called_once_with("1e1d0c0b0a090807")
        mock_galaxy_instance.invocations._get.assert_not_called()

    def test_err_msg_on_its_own_is_enough(self, mock_galaxy_instance):
        """err_code is not always there, and the message is the part worth raising."""
        mock_galaxy_instance.invocations._get.return_value = {
            "err_msg": "History is not accessible"
        }

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="History is not accessible"):
                get_invocations_fn()

    def test_an_ordinary_list_is_untouched(self, mock_galaxy_instance):
        invocations = [{"id": "inv1", "state": "scheduled"}, {"id": "inv2", "state": "new"}]
        mock_galaxy_instance.invocations._get.return_value = invocations

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn()

        assert result.success is True
        assert result.count == 2
        # A listing comes back as Galaxy sent it; the jobs are read for one invocation by id only.
        assert result.data == invocations

    def test_a_dict_that_is_not_an_error_is_untouched(self, mock_galaxy_instance):
        """Only the err_msg shape is refused, not every dict."""
        mock_galaxy_instance.invocations.show_invocation.return_value = {
            "id": "a1b2c3d4e5f6789a",
            "state": "scheduled",
        }

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn(invocation_id="a1b2c3d4e5f6789a")

        assert result.success is True
        assert result.data["state"] == "scheduled"

    def test_the_limit_default_is_galaxys_not_unlimited(self, mock_galaxy_instance):
        """No limit is sent, so Galaxy's index applies its own default of 20."""
        mock_galaxy_instance.invocations._get.return_value = []

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            get_invocations_fn()

        assert "limit" not in mock_galaxy_instance.invocations._get.call_args.kwargs["params"]
        assert "default of 20" in (get_invocations_fn.__doc__ or "")


class TestGetInvocationsListing:
    """The listing window: the request bioblend would build, plus the parameters it lacks."""

    def _list(self, mock_galaxy_instance, **kwargs):
        mock_galaxy_instance.invocations._get.return_value = []
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn(**kwargs)
        return result, mock_galaxy_instance.invocations._get.call_args.kwargs["params"]

    def test_the_default_request_is_bioblends(self, mock_galaxy_instance):
        """Nothing new is sent until it is asked for, so the default listing is unchanged."""
        _, params = self._list(mock_galaxy_instance)

        assert params == {"include_terminal": True, "view": "collection", "step_details": False}

    def test_blank_filters_are_no_filters(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, workflow_id="", history_id="")

        assert "workflow_id" not in params
        assert "history_id" not in params

    def test_offset_pages_past_the_first_window(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, limit=100, offset=100)

        assert params["limit"] == 100
        assert params["offset"] == 100

    def test_a_zero_offset_is_not_sent(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, limit=5, offset=0)

        assert "offset" not in params

    def test_sort_reaches_galaxy_only_when_asked(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, sort_by="create_time", sort_desc=False)

        assert params["sort_by"] == "create_time"
        assert params["sort_desc"] is False

        _, params = self._list(mock_galaxy_instance)
        assert "sort_by" not in params
        assert "sort_desc" not in params

    def test_include_terminal_false_keeps_the_in_flight_ones(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, include_terminal=False)

        assert params["include_terminal"] is False

    def test_a_limit_above_galaxys_cap_is_refused_before_anything_is_sent(
        self, mock_galaxy_instance
    ):
        """Galaxy answers 400 above 100; the refusal names the cap and the way past it."""
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match=r"limit must be at most 100 \(got 101\)") as exc:
                get_invocations_fn(limit=101)

        assert "use offset" in str(exc.value)
        mock_galaxy_instance.invocations._get.assert_not_called()

    def test_the_cap_itself_is_allowed(self, mock_galaxy_instance):
        _, params = self._list(mock_galaxy_instance, limit=100)

        assert params["limit"] == 100

    def test_a_negative_offset_is_refused_with_or_without_a_limit(self, mock_galaxy_instance):
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="offset must be 0 or greater"):
                get_invocations_fn(offset=-1)
            with pytest.raises(ValueError, match="offset must be 0 or greater"):
                get_invocations_fn(limit=5, offset=-1)

        mock_galaxy_instance.invocations._get.assert_not_called()

    def test_the_cap_does_not_apply_to_a_lookup_by_id(self, mock_galaxy_instance):
        """limit is ignored with an id, so an over-cap value there is not a refusal."""
        mock_galaxy_instance.invocations.show_invocation.return_value = {"id": "1e1d0c0b0a090807"}

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn(invocation_id="1e1d0c0b0a090807", limit=500)

        assert result.data == {"id": "1e1d0c0b0a090807"}

    @pytest.mark.parametrize("value", [".", "../histories", "not-an-id", "inv1"])
    def test_a_value_that_is_not_an_id_is_refused_before_anything_is_sent(
        self, mock_galaxy_instance, value
    ):
        """An id travels as one path segment, and requests folds "." and ".." into the path.

        Galaxy would answer "not-an-id" with a 400 anyway; "." would never reach it as an
        id at all, but as GET /api/invocations/, which is the listing.
        """
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="not a Galaxy id") as exc:
                get_invocations_fn(invocation_id=value)

        assert str(exc.value).endswith("Nothing was sent to Galaxy.")
        mock_galaxy_instance.invocations.show_invocation.assert_not_called()
        mock_galaxy_instance.invocations._get.assert_not_called()

    @pytest.mark.parametrize(
        "answer",
        [{"id": "ffffffffffffffff", "state": "ok"}, [{"id": "1e1d0c0b0a090807"}], {"state": "ok"}],
    )
    def test_a_200_that_is_not_this_invocations_record_is_refused(
        self, mock_galaxy_instance, answer
    ):
        mock_galaxy_instance.invocations.show_invocation.return_value = answer

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="not that invocation's record"):
                get_invocations_fn(invocation_id="1e1d0c0b0a090807")

    def test_the_ids_case_is_not_held_against_the_caller(self, mock_galaxy_instance):
        """Galaxy decodes either case and writes lowercase, so the two spell one record."""
        mock_galaxy_instance.invocations.show_invocation.return_value = {"id": "1e1d0c0b0a090807"}

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn(invocation_id="1E1D0C0B0A090807")

        assert result.success is True


class TestWorkflowOperations:
    """Test workflow operations"""

    def test_get_iwc_workflows_fn(self):
        """Test getting IWC workflows"""
        mock_manifest = [
            {
                "workflows": [
                    {"trsID": "workflow1", "definition": {"name": "Test Workflow 1"}},
                    {"trsID": "workflow2", "definition": {"name": "Test Workflow 2"}},
                ]
            }
        ]

        with patch("galaxy_mcp.server.get_manifest_json", return_value=mock_manifest):
            result = get_iwc_workflows_fn()

            assert result.success is True
            assert result.count == 2
            assert len(result.data) == 2
            # Summaries, not raw manifest entries -- a raw entry is ~50 KB of definition.
            assert result.data[0]["trsID"] == "workflow1"
            assert result.data[0]["name"] == "Test Workflow 1"
            assert "definition" not in result.data[0]

    def test_search_iwc_workflows_fn(self):
        """Test searching IWC workflows"""
        # Mock the manifest data that get_manifest_json returns
        mock_manifest = [
            {
                "workflows": [
                    {
                        "trsID": "workflow-rna-seq",
                        "definition": {
                            "name": "RNA-seq Analysis",
                            "annotation": "Analysis pipeline for RNA sequencing",
                            "tags": ["rna", "transcriptomics"],
                        },
                    },
                    {
                        "trsID": "workflow-dna-variant",
                        "definition": {
                            "name": "DNA Variant Calling",
                            "annotation": "Pipeline for calling variants from DNA sequencing",
                            "tags": ["dna", "variants"],
                        },
                    },
                ]
            }
        ]

        with patch("galaxy_mcp.server.get_manifest_json", return_value=mock_manifest):
            result = search_iwc_workflows_fn("rna")

            assert result.success is True
            assert result.count == 1
            # New API returns simplified structure with name at top level
            assert "RNA-seq" in result.data[0]["name"]
            assert result.data[0]["trsID"] == "workflow-rna-seq"

    def test_import_workflow_from_iwc_fn(self, mock_galaxy_instance):
        """Test importing workflow from IWC"""
        # Mock the manifest data that get_manifest_json returns
        mock_manifest = [
            {
                "workflows": [
                    {"trsID": "test-workflow", "definition": {"name": "Test Workflow", "steps": []}}
                ]
            }
        ]

        with patch("galaxy_mcp.server.get_manifest_json", return_value=mock_manifest):
            with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
                mock_galaxy_instance.make_post_request.return_value = {
                    "id": "imported_workflow_1",
                    "name": "Test Workflow",
                }

                result = import_workflow_from_iwc_fn("test-workflow")

                assert result.success is True
                assert result.data["id"] == "imported_workflow_1"
                assert result.data["name"] == "Test Workflow"

    def test_get_invocations_fn(self, mock_galaxy_instance):
        """Test getting workflow invocations"""
        mock_galaxy_instance.invocations._get.return_value = [
            {"id": "invocation_1", "state": "scheduled"},
            {"id": "invocation_2", "state": "running"},
        ]

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_invocations_fn()

            assert result.success is True
            assert result.count == 2
            assert len(result.data) == 2
            assert result.data[0]["id"] == "invocation_1"

    def test_workflow_operations_not_connected(self):
        """Test workflow operations fail when not connected"""
        with patch.dict(galaxy_state, {"connected": False}):
            with pytest.raises(Exception):
                get_invocations_fn()

            # IWC operations don't require connection
            # But import_workflow_from_iwc does require connection
            with pytest.raises(Exception):
                import_workflow_from_iwc_fn("test-workflow")

            # New workflow operations should fail when not connected
            with pytest.raises(Exception):
                list_workflows_fn()

            with pytest.raises(Exception):
                get_workflow_details_fn("test-workflow-id")

            with pytest.raises(Exception):
                invoke_workflow_fn("test-workflow-id")

            with pytest.raises(Exception):
                cancel_workflow_invocation_fn("test-invocation-id")

    def test_list_workflows_fn(self, mock_galaxy_instance):
        """Test listing workflows"""
        mock_workflows = [
            {
                "id": "workflow1",
                "name": "Test Workflow 1",
                "published": False,
                "owner": "test_user",
                "version": 1,
            },
            {
                "id": "workflow2",
                "name": "RNA-seq Analysis",
                "published": True,
                "owner": "admin_user",
                "version": 2,
            },
        ]

        mock_galaxy_instance.workflows.get_workflows.return_value = mock_workflows

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            # Test getting all workflows
            result = list_workflows_fn()

            assert result.success is True
            assert result.count == 2
            assert len(result.data) == 2
            assert result.data[0]["id"] == "workflow1"
            assert result.data[1]["name"] == "RNA-seq Analysis"

            # Verify function was called with correct parameters
            mock_galaxy_instance.workflows.get_workflows.assert_called_with(
                name=None, published=False
            )

    def test_list_workflows_fn_with_filters(self, mock_galaxy_instance):
        """Test listing workflows with filters"""
        mock_workflows = [
            {
                "id": "workflow1",
                "name": "RNA-seq Analysis",
                "published": True,
                "owner": "admin_user",
            }
        ]

        mock_galaxy_instance.workflows.get_workflows.return_value = mock_workflows

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = list_workflows_fn(name="RNA-seq", published=True)

            assert result.success is True
            assert result.count == 1
            assert len(result.data) == 1

            # Verify function was called with filters
            mock_galaxy_instance.workflows.get_workflows.assert_called_with(
                name="RNA-seq", published=True
            )

    def test_list_workflows_fn_takes_no_workflow_id(self, mock_galaxy_instance):
        """The parameter is gone because it could never have worked.

        bioblend's get_workflows has raised for any non-None workflow_id since 1.1.1 --
        it tells the caller to use show_workflow instead -- so passing one through this
        tool only ever produced that error. get_workflow_details is the way to one
        workflow, and the docstring already said so.
        """
        params = inspect.signature(list_workflows_fn).parameters
        assert "workflow_id" not in params
        assert set(params) == {"name", "published", "limit", "offset"}

        with pytest.raises(TypeError):
            list_workflows_fn(workflow_id="wf1")  # type: ignore[call-arg]

    def test_bioblend_still_refuses_a_workflow_id(self, mock_galaxy_instance):
        """Pins the reason above: if bioblend ever takes it again, this fails."""
        real = GalaxyInstance(url="http://galaxy.invalid", key="notakey")
        with pytest.raises(ValueError, match="workflow_id parameter has been removed"):
            real.workflows.get_workflows(workflow_id="wf1")

    def test_get_workflow_details_fn(self, mock_galaxy_instance):
        """Test getting workflow details"""
        mock_workflow = {
            "id": "workflow1",
            "name": "Test Workflow",
            "version": 1,
            "steps": {
                "0": {"tool_id": "upload1", "type": "data_input", "annotation": "Input file"},
                "1": {"tool_id": "fastqc", "type": "tool", "annotation": "Quality control"},
            },
            "inputs": {"0": {"label": "Input Dataset", "uuid": "abc123"}},
        }

        mock_galaxy_instance.workflows.show_workflow.return_value = mock_workflow

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_workflow_details_fn("workflow1")

            assert result.success is True
            assert result.data["id"] == "workflow1"
            assert result.data["name"] == "Test Workflow"
            assert "steps" in result.data
            assert "inputs" in result.data

            # Verify function was called correctly
            mock_galaxy_instance.workflows.show_workflow.assert_called_with(
                workflow_id="workflow1", version=None
            )

    def test_get_workflow_details_fn_with_version(self, mock_galaxy_instance):
        """Test getting workflow details with specific version"""
        mock_workflow = {"id": "workflow1", "name": "Test Workflow", "version": 2}

        mock_galaxy_instance.workflows.show_workflow.return_value = mock_workflow

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = get_workflow_details_fn("workflow1", version=2)

            assert result.success is True
            assert result.data["version"] == 2

            # Verify version parameter was passed
            mock_galaxy_instance.workflows.show_workflow.assert_called_with(
                workflow_id="workflow1", version=2
            )

    def test_invoke_workflow_fn(self, mock_galaxy_instance):
        """Test invoking a workflow"""
        mock_invocation = {
            "id": "invocation123",
            "state": "scheduled",
            "workflow_id": "workflow1",
            "history_id": "history1",
            "steps": [],
        }

        mock_galaxy_instance.workflows.invoke_workflow.return_value = mock_invocation

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            inputs = {"0": {"id": "dataset123", "src": "hda"}}
            params = {"1": {"param1": "value1"}}

            result = invoke_workflow_fn(
                workflow_id="workflow1", inputs=inputs, params=params, history_id="history1"
            )

            assert result.success is True
            assert result.data["id"] == "invocation123"
            assert result.data["state"] == "scheduled"

            # Verify function was called with correct parameters
            mock_galaxy_instance.workflows.invoke_workflow.assert_called_with(
                workflow_id="workflow1",
                inputs=inputs,
                params=params,
                history_id="history1",
                history_name=None,
                inputs_by="step_index",
                parameters_normalized=False,
                allow_tool_state_corrections=False,
                version=None,
            )

    def test_invoke_workflow_fn_with_history_name(self, mock_galaxy_instance):
        """Test invoking workflow with new history name"""
        mock_invocation = {
            "id": "invocation456",
            "state": "scheduled",
            "workflow_id": "workflow1",
            "history_id": "new_history123",
        }

        mock_galaxy_instance.workflows.invoke_workflow.return_value = mock_invocation

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = invoke_workflow_fn(
                workflow_id="workflow1", history_name="RNA-seq Analysis Results", inputs_by="name"
            )

            assert result.success is True
            assert result.data["history_id"] == "new_history123"

            # Verify function was called with history_name
            mock_galaxy_instance.workflows.invoke_workflow.assert_called_with(
                workflow_id="workflow1",
                inputs=None,
                params=None,
                history_id=None,
                history_name="RNA-seq Analysis Results",
                inputs_by="name",
                parameters_normalized=False,
                allow_tool_state_corrections=False,
                version=None,
            )

    def test_invoke_workflow_fn_passes_version_through(self, mock_galaxy_instance):
        """A caller can run the stored version a user approved, not whatever is latest."""
        mock_galaxy_instance.workflows.invoke_workflow.return_value = {"id": "inv1"}

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            invoke_workflow_fn(workflow_id="workflow1", history_id="h1", version=0)

        assert mock_galaxy_instance.workflows.invoke_workflow.call_args.kwargs["version"] == 0

    def test_invoke_workflow_fn_refuses_a_negative_version(self, mock_galaxy_instance):
        """Galaxy would read -1 as a list index from the newest end and run that."""
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match=r"version must be 0 or greater \(got -1\)"):
                invoke_workflow_fn(workflow_id="workflow1", version=-1)

        mock_galaxy_instance.workflows.invoke_workflow.assert_not_called()

    def test_invoke_failure_hint_lists_the_asked_for_versions_slots(self, mock_galaxy_instance):
        """After a pinned run fails, the slot hint is that version's, not the latest's."""
        mock_galaxy_instance.url = "https://g/api"

        def run_model(url, **_kwargs):
            label = "old reads" if "version=2" in url else "latest reads"
            resp = Mock()
            resp.status_code = 200
            resp.json.return_value = {
                "steps": [
                    {
                        "step_type": "data_input",
                        "step_index": 0,
                        "step_label": label,
                        "inputs": [{"extensions": ["fastqsanger"], "optional": False}],
                    }
                ]
            }
            return resp

        mock_galaxy_instance.make_get_request.side_effect = run_model
        mock_galaxy_instance.workflows.invoke_workflow.side_effect = Exception("refused")

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError) as excinfo:
                invoke_workflow_fn(workflow_id="workflow1", history_id="h1", version=2)

        hint = str(excinfo.value).split("Workflow input slots:", 1)[1]
        assert "old reads" in hint
        assert "latest reads" not in hint

    def test_cancel_workflow_invocation_fn(self, mock_galaxy_instance):
        """Test cancelling a workflow invocation"""
        mock_cancelled_invocation = {
            "id": "invocation123",
            "state": "cancelled",
            "workflow_id": "workflow1",
        }

        mock_galaxy_instance.invocations.cancel_invocation.return_value = mock_cancelled_invocation

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = cancel_workflow_invocation_fn("invocation123")

            assert result.success is True
            assert result.data["cancelled"] is True
            assert result.data["invocation"]["state"] == "cancelled"

            # Verify function was called correctly
            mock_galaxy_instance.invocations.cancel_invocation.assert_called_with("invocation123")

    def test_workflow_operations_error_handling(self, mock_galaxy_instance):
        """Test error handling in workflow operations"""
        # Test list_workflows error
        mock_galaxy_instance.workflows.get_workflows.side_effect = Exception("API Error")

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="List workflows failed"):
                list_workflows_fn()

        # Test get_workflow_details error
        mock_galaxy_instance.workflows.show_workflow.side_effect = Exception("Workflow not found")

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="Get workflow details failed"):
                get_workflow_details_fn("invalid_id")

        # Test invoke_workflow error
        mock_galaxy_instance.workflows.invoke_workflow.side_effect = Exception("Invalid inputs")

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="Invoke workflow failed"):
                invoke_workflow_fn("workflow1")

        # Test cancel_workflow_invocation error
        mock_galaxy_instance.invocations.cancel_invocation.side_effect = Exception(
            "Invocation not found"
        )

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="Cancel workflow invocation failed"):
                cancel_workflow_invocation_fn("invalid_invocation")


# ---------------------------------------------------------------------------
# Task 8: cached datatypes-mapping fetch
# ---------------------------------------------------------------------------


def test_get_datatypes_mapping_caches_per_base_url():
    _DATATYPES_MAPPING_CACHE.clear()
    gi = Mock()
    gi.base_url = "https://g.example"
    gi.url = "https://g.example/api"
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = {
        "datatypes_mapping": {"ext_to_class_name": {"bam": "B"}, "class_to_classes": {}}
    }
    gi.make_get_request.return_value = resp
    m1 = _get_datatypes_mapping(gi)
    _ = _get_datatypes_mapping(gi)
    assert m1["ext_to_class_name"]["bam"] == "B"
    assert gi.make_get_request.call_count == 1  # second call served from cache
    # gi.url is already the API root; a doubled /api/api here 404s and the mapping
    # silently degrades to empty, so pin the exact URL.
    assert (
        gi.make_get_request.call_args.args[0]
        == "https://g.example/api/datatypes/types_and_mapping?upload_only=false"
    )


# ---------------------------------------------------------------------------
# Task 9: slot resolver
# ---------------------------------------------------------------------------


def test_resolve_slots_uses_style_run_when_ok():
    gi = Mock()
    gi.url = "https://g/api"
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = {
        "steps": [
            {
                "step_type": "data_input",
                "step_index": 0,
                "step_label": "barcodes",
                "inputs": [{"extensions": ["tabular"], "optional": False}],
            }
        ]
    }
    gi.make_get_request.return_value = resp
    slots, provenance, run_model = _resolve_workflow_slots(gi, "wfid")
    assert provenance == "style=run"
    assert run_model is not None
    assert slots[0]["accepted_formats"] == ["tabular"]
    assert slots[0]["label"] == "barcodes"


def test_resolve_slots_falls_back_to_ga_on_missing_tools_500():
    gi = Mock()
    gi.url = "https://g/api"
    run_resp = Mock()
    run_resp.status_code = 500
    run_resp.text = "missing tools"
    gi.make_get_request.return_value = run_resp
    gi.workflows.export_workflow_dict.return_value = {
        "steps": {
            "0": {
                "type": "data_input",
                "label": "barcodes",
                "uuid": "u0",
                "tool_state": '{"format": ["tabular"]}',
            }
        }
    }
    slots, provenance, run_model = _resolve_workflow_slots(gi, "wfid")
    assert provenance == "ga-fallback"
    assert run_model is None
    assert slots[0]["accepted_formats"] == ["tabular"]


def test_resolve_slots_requests_instance_false():
    # Guard the instance flag: workflow_id is a StoredWorkflow id, so the download
    # must use instance=false -- instance=true silently resolves a different workflow.
    gi = Mock()
    gi.url = "https://g/api"
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = {
        "steps": [
            {
                "step_type": "data_input",
                "step_index": 0,
                "step_label": "in",
                "inputs": [{"extensions": ["tabular"], "optional": False}],
            }
        ]
    }
    gi.make_get_request.return_value = resp
    _resolve_workflow_slots(gi, "wfid", history_id="h1")
    url = gi.make_get_request.call_args.args[0]
    assert "instance=false" in url
    assert "instance=true" not in url
    # gi.url is already the API root -- a doubled /api/api 404s and this path
    # quietly falls back to the .ga export instead of erroring.
    assert url.startswith("https://g/api/workflows/wfid/download?")


# ---------------------------------------------------------------------------
# Task 10: get_workflow_input_template MCP tool
# ---------------------------------------------------------------------------


def test_get_workflow_input_template_tool(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    run_resp = Mock()
    run_resp.status_code = 200
    run_resp.json.return_value = {
        "steps": [
            {
                "step_type": "data_input",
                "step_index": 0,
                "step_label": "barcodes",
                "inputs": [{"extensions": ["tabular"], "optional": False}],
            }
        ]
    }
    mock_galaxy_instance.make_get_request.return_value = run_resp
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.return_value = {
        "version": 1,
        "annotation": "",
        "readme": "",
        "help": "",
    }
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid")
    assert result.success is True
    assert result.data["inputs_by"] == "step_index|step_uuid"
    assert result.data["inputs_template"]["0"] == {"src": "hda", "id": "<dataset_id>"}
    assert result.data["slots"][0]["label"] == "barcodes"


# ---------------------------------------------------------------------------
# Task 11: invoke_workflow preflight + enrich-on-failure
# ---------------------------------------------------------------------------

_TINY_DT = {
    "datatypes_mapping": {
        "ext_to_class_name": {
            "bam": "galaxy.datatypes.binary.Bam",
            "tabular": "galaxy.datatypes.tabular.Tabular",
        },
        "class_to_classes": {
            "galaxy.datatypes.binary.Bam": {"galaxy.datatypes.binary.Bam": True},
            "galaxy.datatypes.tabular.Tabular": {"galaxy.datatypes.tabular.Tabular": True},
        },
    }
}


def _run_resp_barcodes_tabular():
    r = Mock()
    r.status_code = 200
    r.json.return_value = {
        "steps": [
            {
                "step_type": "data_input",
                "step_index": 0,
                "step_label": "barcodes",
                "inputs": [{"extensions": ["tabular"], "optional": False}],
            }
        ]
    }
    return r


def _make_get_dispatch(run_resp):
    dt = Mock()
    dt.status_code = 200
    dt.json.return_value = _TINY_DT

    def _dispatch(url, *args, **kwargs):
        return dt if "types_and_mapping" in url else run_resp

    return _dispatch


def test_invoke_rejects_wrong_datatype_before_submitting(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.base_url = "https://g"
    mock_galaxy_instance.make_get_request.side_effect = _make_get_dispatch(
        _run_resp_barcodes_tabular()
    )
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.datasets.show_dataset.return_value = {"id": "d1", "extension": "bam"}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        with pytest.raises(ValueError) as exc:
            invoke_workflow_fn("wfid", inputs={"0": {"src": "hda", "id": "d1"}}, history_id="h1")
    assert "bam" in str(exc.value).lower()
    mock_galaxy_instance.workflows.invoke_workflow.assert_not_called()


def test_invoke_proceeds_for_valid_datatype(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.base_url = "https://g"
    mock_galaxy_instance.make_get_request.side_effect = _make_get_dispatch(
        _run_resp_barcodes_tabular()
    )
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.datasets.show_dataset.return_value = {"id": "d1", "extension": "tabular"}
    mock_galaxy_instance.workflows.invoke_workflow.return_value = {"id": "inv1", "state": "new"}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = invoke_workflow_fn(
            "wfid", inputs={"0": {"src": "hda", "id": "d1"}}, history_id="h1"
        )
    assert result.success is True
    mock_galaxy_instance.workflows.invoke_workflow.assert_called_once()


def test_invoke_reject_message_is_clean_single_slot_dump(mock_galaxy_instance):
    """Rejected invoke should produce a clean, single slot dump -- not double-wrapped."""
    _DATATYPES_MAPPING_CACHE.clear()
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.base_url = "https://g"
    mock_galaxy_instance.make_get_request.side_effect = _make_get_dispatch(
        _run_resp_barcodes_tabular()
    )
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.datasets.show_dataset.return_value = {"id": "d1", "extension": "bam"}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        with pytest.raises(ValueError) as exc:
            invoke_workflow_fn("wfid", inputs={"0": {"src": "hda", "id": "d1"}}, history_id="h1")

    msg = str(exc.value)
    # Must mention the offending type
    assert "bam" in msg.lower()
    # The preflight's own slot header appears exactly once
    assert msg.count("Expected input slots") == 1, (
        f"'Expected input slots' should appear exactly once, got:\n{msg}"
    )
    # The generic outer-handler hint must NOT appear -- that means no double-wrap
    assert "Workflow input slots:" not in msg, (
        f"'Workflow input slots:' (outer hint) must not appear in reject message, got:\n{msg}"
    )


def test_invoke_reject_resolves_slots_only_once(mock_galaxy_instance):
    """The 'download' endpoint (slot resolution) must be called only once on a reject."""
    _DATATYPES_MAPPING_CACHE.clear()
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.base_url = "https://g"
    mock_galaxy_instance.make_get_request.side_effect = _make_get_dispatch(
        _run_resp_barcodes_tabular()
    )
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.datasets.show_dataset.return_value = {"id": "d1", "extension": "bam"}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        with pytest.raises(ValueError):
            invoke_workflow_fn("wfid", inputs={"0": {"src": "hda", "id": "d1"}}, history_id="h1")

    download_calls = [
        c for c in mock_galaxy_instance.make_get_request.call_args_list if "download" in c.args[0]
    ]
    assert len(download_calls) == 1, (
        f"Expected 1 'download' call (slot resolution), got {len(download_calls)}"
    )


# ---------------------------------------------------------------------------
# Task 5 (run-guide): _resolve_workflow_slots returns the raw run model
# ---------------------------------------------------------------------------


def test_resolve_slots_returns_run_model_on_style_run():
    gi = Mock()
    gi.url = "https://g/api"
    resp = Mock()
    resp.status_code = 200
    resp.json.return_value = {
        "has_upgrade_messages": False,
        "steps": [
            {
                "step_type": "data_input",
                "step_index": 0,
                "step_label": "in",
                "inputs": [{"extensions": ["tabular"], "optional": False}],
            }
        ],
    }
    gi.make_get_request.return_value = resp
    slots, provenance, run_model = _resolve_workflow_slots(gi, "wfid")
    assert provenance == "style=run"
    assert run_model is not None
    assert run_model["has_upgrade_messages"] is False


def test_resolve_slots_run_model_none_on_ga_fallback():
    gi = Mock()
    gi.url = "https://g/api"
    bad = Mock()
    bad.status_code = 500
    bad.text = "x"
    gi.make_get_request.return_value = bad
    gi.workflows.export_workflow_dict.return_value = {
        "steps": {"0": {"type": "data_input", "label": "in", "tool_state": "{}"}}
    }
    slots, provenance, run_model = _resolve_workflow_slots(gi, "wfid")
    assert provenance == "ga-fallback"
    assert run_model is None


# ---------------------------------------------------------------------------
# Task 6 (run-guide): get_workflow_input_template gains verbose, the guide, and options
# ---------------------------------------------------------------------------


def _wf_show():
    return {
        "version": 7,
        "annotation": "RNA-seq PE",
        "readme": "# RNA-Seq\n\nTrim, align, quantify. " * 30,
        "help": "",
        "source_metadata": {
            "trs_tool_id": "#workflow/.../rnaseq-pe/main",
            "trs_url": "https://dockstore/x",
        },
    }


def _run_resp_with_param():
    r = Mock()
    r.status_code = 200
    r.json.return_value = {
        "has_upgrade_messages": False,
        "step_version_changes": [],
        "steps": [
            {
                "step_type": "parameter_input",
                "step_index": 0,
                "step_label": "Strandedness",
                "inputs": [
                    {
                        "options": [
                            ["stranded - forward", "stranded - forward", False],
                            ["unstranded", "unstranded", False],
                        ]
                    }
                ],
            }
        ],
    }
    return r


def test_template_includes_guide_and_options(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.make_get_request.return_value = _run_resp_with_param()
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.return_value = _wf_show()
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid", history_id="h1")
    assert result.success is True
    g = result.data["guide"]
    assert g["summary"]
    assert len(g["summary"]) <= 300
    assert g["provenance"]["source"]["trs_id"] == "#workflow/.../rnaseq-pe/main"
    assert g["provenance"]["freshness"]["has_upgrade_messages"] is False
    strand = next(s for s in result.data["slots"] if s["label"] == "Strandedness")
    assert {o["value"] for o in strand["options"]} == {"stranded - forward", "unstranded"}


def test_template_verbose_returns_full_readme(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.make_get_request.return_value = _run_resp_with_param()
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.return_value = _wf_show()
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid", history_id="h1", verbose=True)
    assert len(result.data["guide"]["summary"]) > 300


def test_template_returns_when_show_workflow_fails(mock_galaxy_instance):
    # show_workflow is best-effort: if it raises, the tool still returns a template
    # (with a degraded guide), and options still come from the run model.
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.make_get_request.return_value = _run_resp_with_param()
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.side_effect = Exception("boom")
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid", history_id="h1")
    assert result.success is True
    assert "guide" in result.data
    assert result.data["guide"]["provenance"]["version"] is None
    strand = next(s for s in result.data["slots"] if s["label"] == "Strandedness")
    assert strand["options"]


# ---------------------------------------------------------------------------
# get_workflow_input_template at a stored version
# ---------------------------------------------------------------------------


def test_template_version_reaches_every_read(mock_galaxy_instance):
    # One version for all three reads: the run model's query, the .ga export the
    # warnings come from, and the show_workflow the guide is built on.
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.make_get_request.return_value = _run_resp_with_param()
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.return_value = {**_wf_show(), "version": 0}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid", version=0)
    assert result.success is True
    url = mock_galaxy_instance.make_get_request.call_args[0][0]
    assert "version=0" in url
    assert "style=run" in url
    mock_galaxy_instance.workflows.export_workflow_dict.assert_called_once_with("wfid", version=0)
    mock_galaxy_instance.workflows.show_workflow.assert_called_once_with(
        workflow_id="wfid", version=0
    )
    assert result.data["guide"]["provenance"]["version"] == 0


def test_template_without_version_sends_none(mock_galaxy_instance):
    # Left out, nothing about a version reaches Galaxy: the run-model URL has no
    # version key and the two bioblend reads are asked for the latest.
    mock_galaxy_instance.url = "https://g/api"
    mock_galaxy_instance.make_get_request.return_value = _run_resp_with_param()
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {"steps": {}}
    mock_galaxy_instance.workflows.show_workflow.return_value = _wf_show()
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        get_workflow_input_template_fn("wfid")
    url = mock_galaxy_instance.make_get_request.call_args[0][0]
    assert "version" not in url
    mock_galaxy_instance.workflows.export_workflow_dict.assert_called_once_with(
        "wfid", version=None
    )
    mock_galaxy_instance.workflows.show_workflow.assert_called_once_with(
        workflow_id="wfid", version=None
    )


def test_template_version_fallback_export_is_pinned_too(mock_galaxy_instance):
    # When style=run yields nothing, the .ga fallback is the same version -- a
    # template must never be the old version's docs over the latest version's slots.
    mock_galaxy_instance.url = "https://g/api"
    empty = Mock()
    empty.status_code = 200
    empty.json.return_value = {"steps": {}}
    mock_galaxy_instance.make_get_request.return_value = empty
    mock_galaxy_instance.workflows.export_workflow_dict.return_value = {
        "steps": {"0": {"type": "data_input", "label": "Old input", "tool_state": "{}"}}
    }
    mock_galaxy_instance.workflows.show_workflow.return_value = _wf_show()
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        result = get_workflow_input_template_fn("wfid", version=2)
    assert "source: ga-fallback" in result.message
    assert result.data["slots"][0]["label"] == "Old input"
    for call in mock_galaxy_instance.workflows.export_workflow_dict.call_args_list:
        assert call == (("wfid",), {"version": 2})


def test_template_negative_version_is_refused_before_any_request(mock_galaxy_instance):
    mock_galaxy_instance.url = "https://g/api"
    with (
        patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}),
        pytest.raises(ValueError, match=r"version must be 0 or greater \(got -1\)"),
    ):
        get_workflow_input_template_fn("wfid", version=-1)
    mock_galaxy_instance.make_get_request.assert_not_called()
    mock_galaxy_instance.workflows.export_workflow_dict.assert_not_called()
    mock_galaxy_instance.workflows.show_workflow.assert_not_called()


def test_template_version_is_named_in_the_failure_context(mock_galaxy_instance):
    # Galaxy's answer to a version it does not have is a 400 on both reads, and the
    # context names the version that was asked for -- but only then, so an unpinned
    # call fails in exactly the words it always did.
    mock_galaxy_instance.url = "https://g/api"
    bad = Mock()
    bad.status_code = 400
    mock_galaxy_instance.make_get_request.return_value = bad
    mock_galaxy_instance.workflows.export_workflow_dict.side_effect = Exception(
        "GET: error 400: Version does not exist"
    )
    with (
        patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}),
        pytest.raises(ValueError, match=r"Context: workflow_id=wfid, version=9$"),
    ):
        get_workflow_input_template_fn("wfid", version=9)
    with (
        patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}),
        pytest.raises(ValueError, match=r"Context: workflow_id=wfid$"),
    ):
        get_workflow_input_template_fn("wfid")


class TestCoerceOptionalJsonDict:
    """invoke_workflow accepts JSON-string inputs/params; coercion guards the edges."""

    def test_json_object_string_becomes_dict(self):
        assert _coerce_optional_json_dict('{"0": {"id": "abc", "src": "hda"}}', "inputs") == {
            "0": {"id": "abc", "src": "hda"}
        }

    def test_dict_passes_through_unchanged(self):
        d = {"0": {"id": "abc", "src": "hda"}}
        assert _coerce_optional_json_dict(d, "inputs") is d

    def test_none_and_blank_become_none(self):
        assert _coerce_optional_json_dict(None, "inputs") is None
        assert _coerce_optional_json_dict("", "params") is None
        assert _coerce_optional_json_dict("   ", "params") is None

    def test_non_dict_json_raises_named_error(self):
        for bad in ("[]", "true", "123"):
            with pytest.raises(ValueError, match="params must be a JSON object"):
                _coerce_optional_json_dict(bad, "params")

    def test_invalid_json_raises_named_error(self):
        with pytest.raises(ValueError, match="inputs must be a JSON object"):
            _coerce_optional_json_dict("{not valid json", "inputs")


class TestInvocationJobStates:
    """get_invocations by id reads the invocation's jobs; Galaxy's state is scheduling only."""

    def test_one_invocation_carries_its_jobs_states(self, mock_galaxy_instance):
        mock_galaxy_instance.invocations.show_invocation.return_value = {
            "id": "1e1d0c0b0a090807",
            "state": "completed",
        }
        mock_galaxy_instance.invocations.get_invocation_summary.return_value = {
            "id": "1e1d0c0b0a090807",
            "states": {"ok": 3, "error": 1},
        }
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            data = get_invocations_fn(invocation_id="1e1d0c0b0a090807").data
        assert data == {
            "id": "1e1d0c0b0a090807",
            "state": "completed",
            "job_states": {"ok": 3, "error": 1},
            "outcome": "failed",
        }

    def test_an_unreadable_summary_leaves_the_invocation_as_sent(self, mock_galaxy_instance):
        mock_galaxy_instance.invocations.show_invocation.return_value = {
            "id": "1e1d0c0b0a090807",
            "state": "completed",
        }
        mock_galaxy_instance.invocations.get_invocation_summary.side_effect = RuntimeError("500")
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            data = get_invocations_fn(invocation_id="1e1d0c0b0a090807").data
        assert data == {"id": "1e1d0c0b0a090807", "state": "completed"}

    def test_a_listing_sends_no_request_per_row(self, mock_galaxy_instance):
        listed = [{"id": f"i{n}", "state": "scheduled"} for n in range(25)]
        mock_galaxy_instance.invocations._get.return_value = listed
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            assert get_invocations_fn().data == listed
        mock_galaxy_instance.invocations.get_invocation_summary.assert_not_called()


class TestInvocationOutcome:
    """What an invocation amounts to once its jobs are counted."""

    @pytest.mark.parametrize(
        ("state", "job_states", "outcome"),
        [
            ("completed", {"ok": 3, "error": 1}, "failed"),
            ("scheduled", {"error": 1, "running": 2}, "failing"),
            ("failed", {"running": 1}, "failing"),
            ("failed", {"ok": 1}, "failed"),
            ("scheduled", {"ok": 2, "error": 1, "paused": 3}, "failed"),
            ("scheduled", {"ok": 2, "paused": 1}, "scheduled"),
            ("scheduled", {"ok": 2, "skipped": 1}, "completed"),
            ("cancelled", {"ok": 1}, "cancelled"),
            ("cancelling", {"deleted": 2}, "cancelling"),
            ("scheduled", {"ok": 1, "deleted": 1}, "cancelled"),
            ("scheduled", {"ok": 1, "deleting": 1}, "scheduled"),
            ("scheduled", {"error": 1, "deleted": 1}, "failed"),
            # A job stopped before it was queued stays stopped: the run is not still moving.
            ("scheduled", {"ok": 1, "stopped": 1}, "completed"),
        ],
    )
    def test_outcome(self, state, job_states, outcome):
        assert _invocation_outcome(state, job_states) == outcome


NOT_INSTALLED = "Tool is not installed"


class TestImportWorkflow:
    @staticmethod
    def _galaxy(gi, export=None, export_error=None):
        gi.make_post_request.return_value = {"id": "w1", "name": "wf"}
        if export_error:
            gi.make_get_request.side_effect = export_error
        else:
            gi.make_get_request.return_value = Mock(
                raise_for_status=Mock(),
                json=Mock(return_value=export or {"a_galaxy_workflow": "true", "steps": {}}),
            )

    def test_posts_the_definition_to_api_workflows(self, mock_galaxy_instance):
        definition = {"class": "GalaxyWorkflow", "label": "wf", "inputs": {}, "steps": {}}
        self._galaxy(mock_galaxy_instance)
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = import_workflow_fn(definition, fill_defaults=True)
        mock_galaxy_instance.make_post_request.assert_called_once_with(
            "http://localhost:8080/api/workflows",
            payload={"workflow": definition, "fill_defaults": True},
        )
        mock_galaxy_instance.make_get_request.assert_called_once_with(
            "http://localhost:8080/api/workflows/w1/download", params={"style": "ga"}
        )
        assert result.success is True
        assert result.data == {"id": "w1", "name": "wf", "missing_tools": []}
        assert result.message == "Imported workflow 'wf'"

    def test_accepts_a_json_string(self, mock_galaxy_instance):
        self._galaxy(mock_galaxy_instance)
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            import_workflow_fn(
                '{"a_galaxy_workflow": "true", "name": "GalaxyWorkflow", "steps": {}}'
            )
        assert mock_galaxy_instance.make_post_request.call_args.kwargs["payload"] == {
            "workflow": {"a_galaxy_workflow": "true", "name": "GalaxyWorkflow", "steps": {}},
            "fill_defaults": False,
        }

    def test_hands_format2_yaml_to_galaxy_to_convert(self, mock_galaxy_instance):
        text = "class: GalaxyWorkflow\ninputs:\n  reads: data\nsteps: {}\n"
        self._galaxy(mock_galaxy_instance)
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            import_workflow_fn(text)
        assert mock_galaxy_instance.make_post_request.call_args.kwargs["payload"] == {
            "workflow": {"yaml_content": text},
            "fill_defaults": False,
        }

    @pytest.mark.parametrize("bad", ["not json", "[1, 2]", "", {}, '["GalaxyWorkflow"]'])
    def test_rejects_a_definition_that_is_not_an_object(self, mock_galaxy_instance, bad):
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="definition"):
                import_workflow_fn(bad)
        mock_galaxy_instance.make_post_request.assert_not_called()

    def test_names_the_tools_this_galaxy_does_not_have(self, mock_galaxy_instance):
        export = {
            "a_galaxy_workflow": "true",
            "steps": {
                "0": {"type": "data_input", "errors": None},
                "1": {"type": "tool", "tool_id": "cat1", "errors": None},
                "2": {"type": "tool", "tool_id": "gone/1.0", "errors": NOT_INSTALLED},
                "3": {
                    "type": "subworkflow",
                    "subworkflow": {
                        "steps": {
                            "0": {"type": "tool", "tool_id": "nested", "errors": NOT_INSTALLED},
                            "1": {"type": "tool", "tool_id": "gone/1.0", "errors": NOT_INSTALLED},
                        }
                    },
                },
            },
        }
        self._galaxy(mock_galaxy_instance, export=export)
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = import_workflow_fn({"name": "wf", "steps": {}})
        assert result.data["missing_tools"] == ["gone/1.0", "nested"]
        assert result.message == (
            "Imported workflow 'wf', but this Galaxy does not have 2 of its tools "
            "(gone/1.0, nested); invoking it fails until they are installed"
        )

    def test_a_failed_check_is_not_a_failed_import(self, mock_galaxy_instance):
        self._galaxy(mock_galaxy_instance, export_error=Exception("500"))
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = import_workflow_fn({"name": "wf", "steps": {}})
        assert result.success is True
        assert result.data["missing_tools"] is None
        assert result.message == "Imported workflow 'wf'; its tools could not be checked"

    def test_an_export_that_is_not_native_is_not_checked(self, mock_galaxy_instance):
        self._galaxy(mock_galaxy_instance, export={"class": "GalaxyWorkflow", "steps": {}})
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = import_workflow_fn({"name": "wf", "steps": {}})
        assert result.data["missing_tools"] is None

    def test_wraps_a_galaxy_refusal(self, mock_galaxy_instance):
        mock_galaxy_instance.make_post_request.side_effect = Exception("400: bad step")
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="Failed to import workflow: 400: bad step"):
                import_workflow_fn({"steps": {}})
        mock_galaxy_instance.make_get_request.assert_not_called()


def test_invoke_passes_allow_tool_state_corrections(mock_galaxy_instance):
    mock_galaxy_instance.workflows.invoke_workflow.return_value = {"id": "inv1"}
    with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
        invoke_workflow_fn(workflow_id="w1", allow_tool_state_corrections=True)
    assert (
        mock_galaxy_instance.workflows.invoke_workflow.call_args.kwargs[
            "allow_tool_state_corrections"
        ]
        is True
    )


class TestExtractWorkflowFromHistory:
    """POST /api/workflows with from_history_id, through bioblend.

    Galaxy's form (webapps/galaxy/api/workflows.py, create) decodes job_ids itself and
    hands dataset_ids / dataset_collection_ids to workflow/extract.py, which reads them
    with int(): they are hids, which is what bioblend's parameter names say.
    """

    STORED = {
        "model_class": "StoredWorkflow",
        "id": "wf42",
        "latest_workflow_id": "lw7",
        "name": "Per-sample QC",
        "published": False,
        "deleted": False,
        "url": "/api/workflows/wf42",
    }

    def test_extracts_with_jobs_and_hids(self, mock_galaxy_instance):
        mock_galaxy_instance.workflows.extract_workflow_from_history.return_value = self.STORED

        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            result = extract_workflow_from_history_fn(
                "h1",
                " Per-sample QC ",
                job_ids=["j1", "j2"],
                dataset_hids=[3, "4"],
                collection_hids=["12"],
            )

        mock_galaxy_instance.workflows.extract_workflow_from_history.assert_called_once_with(
            "h1",
            "Per-sample QC",
            job_ids=["j1", "j2"],
            dataset_hids=[3, 4],
            dataset_collection_hids=[12],
        )
        assert result.success is True
        assert result.data["workflow_id"] == "wf42"
        assert result.data["name"] == "Per-sample QC"
        assert result.data["steps_requested"] == {
            "tool_steps": 2,
            "dataset_inputs": 2,
            "collection_inputs": 1,
        }
        assert result.data["history_id"] == "h1"
        assert result.data["job_ids"] == ["j1", "j2"]
        assert result.data["dataset_hids"] == [3, 4]
        assert result.data["collection_hids"] == [12]
        assert result.data["workflow"] == self.STORED
        assert result.message == (
            "Extracted workflow 'Per-sample QC' (id wf42) from history h1: 2 tool step(s) "
            "from the listed jobs, 2 dataset input(s) and 1 collection input(s)."
        )

    @pytest.mark.parametrize(
        ("kwargs", "sentence"),
        [
            ({}, "Nothing to extract"),
            ({"job_ids": []}, "Nothing to extract"),
            ({"job_ids": ["j1", " "]}, "job_ids must be encoded job ids"),
            (
                {"dataset_hids": ["f2db41e1fa331b3e"]},
                "dataset_hids must be history item numbers (hid, a positive integer such as 3), "
                'got "f2db41e1fa331b3e"',
            ),
            ({"collection_hids": [0]}, "collection_hids must be history item numbers"),
            ({"dataset_hids": [True]}, "dataset_hids must be history item numbers"),
        ],
    )
    def test_refuses_before_anything_is_sent(self, mock_galaxy_instance, kwargs, sentence):
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match=re.escape(sentence)) as refused:
                extract_workflow_from_history_fn("h1", "QC", **kwargs)
        assert str(refused.value).endswith("Nothing was sent to Galaxy.")
        mock_galaxy_instance.workflows.extract_workflow_from_history.assert_not_called()

    def test_refuses_an_empty_name(self, mock_galaxy_instance):
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError, match="workflow_name must not be empty"):
                extract_workflow_from_history_fn("h1", "  ", job_ids=["j1"])
        mock_galaxy_instance.workflows.extract_workflow_from_history.assert_not_called()

    def test_words_galaxys_refusal_with_the_history_and_the_name(self, mock_galaxy_instance):
        mock_galaxy_instance.workflows.extract_workflow_from_history.side_effect = Exception(
            "hid 12 does not appear to be a collection"
        )
        with patch.dict(galaxy_state, {"connected": True, "gi": mock_galaxy_instance}):
            with pytest.raises(ValueError) as failed:
                extract_workflow_from_history_fn("h1", "QC", job_ids=["j1"], collection_hids=[12])
        assert str(failed.value) == (
            "Extract workflow from history failed: hid 12 does not appear to be a collection. "
            "Context: history_id=h1, workflow_name=QC"
        )
