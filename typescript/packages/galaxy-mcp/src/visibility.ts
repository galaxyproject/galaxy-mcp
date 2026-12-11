/**
 * Each tool's tags, as the Python server tags it: a family, read or write, and a tier
 * (core, extended or niche). They let a deployment show or hide tools in groups; the
 * show_* card tools take their read's tags. See the test that holds this table to the
 * Python server's.
 */
export const TOOL_TAGS: Record<string, readonly [family: string, access: "read" | "write", tier: "core" | "extended" | "niche"]> = {
  get_galaxy_connections: ["connection", "read", "core"],
  get_server_info: ["connection", "read", "core"],
  get_user: ["user", "read", "core"],
  create_history: ["histories", "write", "core"],
  get_histories: ["histories", "read", "core"],
  get_history_contents: ["histories", "read", "core"],
  get_history_details: ["histories", "read", "core"],
  list_history_ids: ["histories", "read", "core"],
  update_history: ["histories", "write", "core"],
  show_histories: ["histories", "read", "core"],
  show_history: ["histories", "read", "core"],
  download_dataset: ["datasets", "read", "core"],
  get_collection_details: ["datasets", "read", "extended"],
  get_dataset_details: ["datasets", "read", "core"],
  show_datasets: ["datasets", "read", "core"],
  upload_file: ["datasets", "write", "core"],
  upload_file_from_url: ["datasets", "write", "core"],
  get_job_details: ["jobs", "read", "core"],
  get_job_logs: ["jobs", "read", "core"],
  list_jobs: ["jobs", "read", "extended"],
  create_user_tool: ["tools", "write", "extended"],
  delete_user_tool: ["tools", "write", "extended"],
  get_tool_citations: ["tools", "read", "extended"],
  get_tool_details: ["tools", "read", "extended"],
  get_tool_input_template: ["tools", "read", "extended"],
  get_tool_panel: ["tools", "read", "extended"],
  get_tool_run_examples: ["tools", "read", "extended"],
  get_user_tool: ["tools", "read", "extended"],
  list_user_tools: ["tools", "read", "extended"],
  recommend_biocontainer: ["tools", "read", "extended"],
  run_tool: ["tools", "write", "core"],
  run_user_tool: ["tools", "write", "extended"],
  search_tools_by_keywords: ["tools", "read", "extended"],
  search_tools_by_name: ["tools", "read", "extended"],
  cancel_workflow_invocation: ["workflows", "write", "extended"],
  extract_workflow_from_history: ["workflows", "write", "extended"],
  get_invocations: ["workflows", "read", "extended"],
  get_workflow_details: ["workflows", "read", "extended"],
  get_workflow_input_template: ["workflows", "read", "extended"],
  import_workflow: ["workflows", "write", "extended"],
  invoke_workflow: ["workflows", "write", "extended"],
  list_workflows: ["workflows", "read", "extended"],
  get_iwc_workflow_details: ["iwc", "read", "niche"],
  get_iwc_workflows: ["iwc", "read", "niche"],
  import_workflow_from_iwc: ["iwc", "write", "niche"],
  recommend_iwc_workflows: ["iwc", "read", "niche"],
  search_iwc_workflows: ["iwc", "read", "niche"],
  create_page: ["pages", "write", "extended"],
  get_page: ["pages", "read", "extended"],
  get_page_revision: ["pages", "read", "extended"],
  list_page_revisions: ["pages", "read", "extended"],
  list_pages: ["pages", "read", "extended"],
  revert_page_revision: ["pages", "write", "extended"],
  update_page: ["pages", "write", "extended"],
};


export const INCLUDE_TAGS_ENV = "GALAXY_MCP_INCLUDE_TAGS";
export const EXCLUDE_TAGS_ENV = "GALAXY_MCP_EXCLUDE_TAGS";

/** Which tools a deployment hides. A hidden tool is not registered, so it can be neither listed nor called. */
export interface ToolFilter {
  /** Keep only the tools carrying one of these tags. Unset or empty keeps every tool. */
  includeTags?: readonly string[];
  /** Then drop every tool carrying one of these tags. */
  excludeTags?: readonly string[];
}

/** A comma-separated list, as the Python server reads its tag variables. Unset or blank is none. */
export function readList(value: string | undefined): string[] | undefined {
  const items = (value ?? "").split(",").map((item) => item.trim()).filter(Boolean);
  return items.length > 0 ? items : undefined;
}

/** The filter the environment asks for. */
export function toolFilterFromEnv(env: Record<string, string | undefined>): ToolFilter {
  return { includeTags: readList(env[INCLUDE_TAGS_ENV]), excludeTags: readList(env[EXCLUDE_TAGS_ENV]) };
}

/** The tools a filter hides, out of every tool this server can serve. */
export function hiddenTools({ includeTags, excludeTags }: ToolFilter): Set<string> {
  const hidden = new Set<string>();
  for (const [name, tags] of Object.entries(TOOL_TAGS)) {
    const has = (wanted: readonly string[] | undefined) => (wanted ?? []).some((tag) => (tags as readonly string[]).includes(tag));
    if (has(excludeTags) || (includeTags?.length && !has(includeTags))) hidden.add(name);
  }
  return hidden;
}
