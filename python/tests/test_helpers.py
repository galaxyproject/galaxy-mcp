"""Test helpers for FastMCP functions.

FastMCP 2.x wraps @mcp.tool() functions in FunctionTool objects; FastMCP 3.x
returns plain functions.  The get_function() helper and _fn aliases below let
tests work with either version.
"""

# Import all the wrapped functions from server
from galaxy_mcp.server import (
    GalaxyResult,
    PaginationInfo,
    cancel_workflow_invocation,
    connect,
    create_collection,
    create_history,
    create_page,
    create_user_tool,
    delete_user_tool,
    download_dataset,
    ensure_connected,
    extract_workflow_from_history,
    finish_file_upload,
    galaxy_state,
    get_collection_details,
    get_dataset_details,
    get_galaxy_connections,
    get_histories,
    get_history_contents,
    get_history_details,
    get_invocations,
    get_iwc_workflow_details,
    get_iwc_workflows,
    get_job_details,
    get_job_logs,
    get_page,
    get_page_revision,
    get_server_info,
    get_tool_citations,
    get_tool_details,
    get_tool_input_template,
    get_tool_panel,
    get_tool_run_examples,
    get_user,
    get_user_tool,
    get_workflow_details,
    get_workflow_input_template,
    import_workflow,
    import_workflow_from_iwc,
    invoke_workflow,
    list_history_ids,
    list_jobs,
    list_page_revisions,
    list_pages,
    list_user_tools,
    list_workflows,
    recommend_biocontainer,
    recommend_iwc_workflows,
    revert_page_revision,
    run_tool,
    run_user_tool,
    search_iwc_workflows,
    search_tools_by_keywords,
    search_tools_by_name,
    start_file_upload,
    update_history,
    update_page,
    upload_file,
    upload_file_from_url,
)


def get_function(tool_or_function):
    """Extract the underlying function from a FastMCP FunctionTool if needed."""
    if hasattr(tool_or_function, "fn"):
        return tool_or_function.fn
    return tool_or_function


# Create function aliases for testing
cancel_workflow_invocation_fn = get_function(cancel_workflow_invocation)
connect_fn = get_function(connect)
create_history_fn = get_function(create_history)
download_dataset_fn = get_function(download_dataset)
search_tools_by_keywords_fn = get_function(search_tools_by_keywords)
get_collection_details_fn = get_function(get_collection_details)
get_galaxy_connections_fn = get_function(get_galaxy_connections)
get_dataset_details_fn = get_function(get_dataset_details)
get_histories_fn = get_function(get_histories)
get_history_contents_fn = get_function(get_history_contents)
get_history_details_fn = get_function(get_history_details)
get_invocations_fn = get_function(get_invocations)
get_iwc_workflow_details_fn = get_function(get_iwc_workflow_details)
get_iwc_workflows_fn = get_function(get_iwc_workflows)
get_job_details_fn = get_function(get_job_details)
get_job_logs_fn = get_function(get_job_logs)
get_server_info_fn = get_function(get_server_info)
get_tool_citations_fn = get_function(get_tool_citations)
get_tool_details_fn = get_function(get_tool_details)
get_tool_input_template_fn = get_function(get_tool_input_template)
get_tool_run_examples_fn = get_function(get_tool_run_examples)
get_tool_panel_fn = get_function(get_tool_panel)
get_user_fn = get_function(get_user)
get_workflow_details_fn = get_function(get_workflow_details)
get_workflow_input_template_fn = get_function(get_workflow_input_template)
import_workflow_fn = get_function(import_workflow)
import_workflow_from_iwc_fn = get_function(import_workflow_from_iwc)
invoke_workflow_fn = get_function(invoke_workflow)
list_history_ids_fn = get_function(list_history_ids)
list_jobs_fn = get_function(list_jobs)
list_page_revisions_fn = get_function(list_page_revisions)
list_pages_fn = get_function(list_pages)
list_workflows_fn = get_function(list_workflows)
create_page_fn = get_function(create_page)
get_page_fn = get_function(get_page)
get_page_revision_fn = get_function(get_page_revision)
recommend_iwc_workflows_fn = get_function(recommend_iwc_workflows)
revert_page_revision_fn = get_function(revert_page_revision)
run_tool_fn = get_function(run_tool)
create_user_tool_fn = get_function(create_user_tool)
create_collection_fn = get_function(create_collection)
recommend_biocontainer_fn = get_function(recommend_biocontainer)
delete_user_tool_fn = get_function(delete_user_tool)
extract_workflow_from_history_fn = get_function(extract_workflow_from_history)
start_file_upload_fn = get_function(start_file_upload)
finish_file_upload_fn = get_function(finish_file_upload)
get_user_tool_fn = get_function(get_user_tool)
list_user_tools_fn = get_function(list_user_tools)
run_user_tool_fn = get_function(run_user_tool)
search_iwc_workflows_fn = get_function(search_iwc_workflows)
search_tools_fn = get_function(search_tools_by_name)
update_history_fn = get_function(update_history)
update_page_fn = get_function(update_page)
upload_file_fn = get_function(upload_file)
upload_file_from_url_fn = get_function(upload_file_from_url)

# Re-export non-wrapped items
__all__ = [
    "GalaxyResult",
    "PaginationInfo",
    "cancel_workflow_invocation_fn",
    "connect_fn",
    "create_history_fn",
    "download_dataset_fn",
    "search_tools_by_keywords_fn",
    "get_collection_details_fn",
    "get_dataset_details_fn",
    "get_histories_fn",
    "get_galaxy_connections_fn",
    "get_history_contents_fn",
    "get_history_details_fn",
    "get_invocations_fn",
    "get_iwc_workflow_details_fn",
    "get_iwc_workflows_fn",
    "get_job_details_fn",
    "get_job_logs_fn",
    "get_server_info_fn",
    "get_tool_citations_fn",
    "get_tool_details_fn",
    "get_tool_input_template_fn",
    "get_tool_run_examples_fn",
    "get_tool_panel_fn",
    "get_user_fn",
    "get_workflow_details_fn",
    "get_workflow_input_template_fn",
    "import_workflow_fn",
    "import_workflow_from_iwc_fn",
    "invoke_workflow_fn",
    "list_history_ids_fn",
    "list_jobs_fn",
    "list_page_revisions_fn",
    "list_pages_fn",
    "list_workflows_fn",
    "create_page_fn",
    "get_page_fn",
    "get_page_revision_fn",
    "recommend_iwc_workflows_fn",
    "revert_page_revision_fn",
    "run_tool_fn",
    "create_user_tool_fn",
    "create_collection_fn",
    "recommend_biocontainer_fn",
    "delete_user_tool_fn",
    "extract_workflow_from_history_fn",
    "start_file_upload_fn",
    "finish_file_upload_fn",
    "get_user_tool_fn",
    "list_user_tools_fn",
    "run_user_tool_fn",
    "search_iwc_workflows_fn",
    "search_tools_fn",
    "update_history_fn",
    "update_page_fn",
    "upload_file_fn",
    "upload_file_from_url_fn",
    "galaxy_state",
    "ensure_connected",
]
