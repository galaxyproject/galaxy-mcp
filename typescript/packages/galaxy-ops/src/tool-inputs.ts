/**
 * Pure helpers for diagnosing and scaffolding Galaxy tool inputs.
 *
 * No network, no Galaxy client, no global state. Faithful port of
 * python/src/galaxy_mcp/tool_inputs.py -- the Python is
 * authoritative for key formats and placeholder literals.
 */

const MAX_OPTIONS = 25;

/** Galaxy options are [label, value, selected] triples. Extract just the value. */
function optionValues(p: Record<string, unknown>): unknown[] {
  const options = (p["options"] as unknown[] | null | undefined) ?? [];
  return (options as unknown[]).slice(0, MAX_OPTIONS).map((o) =>
    Array.isArray(o) && o.length > 1 ? o[1] : o,
  );
}

function optionsTruncated(p: Record<string, unknown>): boolean {
  const options = (p["options"] as unknown[] | null | undefined) ?? [];
  return options.length > MAX_OPTIONS;
}

/** A group_tag's flags are the XML's own text. */
const flag = (p: Record<string, unknown>, name: string) =>
  String(p[name]).toLowerCase() === "true";

function numberOf(value: unknown): unknown {
  const text = typeof value === "string" ? value.trim() : "";
  return /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(text) ? Number(text) : value;
}

/**
 * A param's default in the shape both POST /api/jobs and POST /api/tools take.
 *
 * io_details gives it as Galaxy's web form has it, which /api/jobs refuses in places:
 * a number as text, several columns as "1,2", "" for no column, color or directory,
 * and, before Galaxy 26.2, one choice of several without its list and the one choice
 * of a tree inside a list.
 */
function declaredDefault(p: Record<string, unknown>): unknown {
  const ptype = p["type"] as string;
  let value = p["value"];
  // Galaxy reports the first build of its list here, not the param's default: none.
  if (ptype === "genomebuild" && flag(p, "optional")) return null;
  if (value == null || (value === "" && !["text", "select", "hidden"].includes(ptype))) return null;
  if (flag(p, "multiple") && !Array.isArray(value)) {
    value = ptype === "data_column" ? String(value).split(",") : [value];
  } else if (!flag(p, "multiple") && Array.isArray(value)) {
    value = value[0] ?? null;
  }
  if (!["integer", "float", "data_column"].includes(ptype)) return value;
  return Array.isArray(value) ? value.map(numberOf) : numberOf(value);
}

/**
 * Without a default, null leaves an optional param unset; a required one gets a
 * placeholder Galaxy refuses for a choice, number or column, rather than a setting
 * nobody chose.
 */
function defaultOrPlaceholder(p: Record<string, unknown>): unknown {
  const ptype = p["type"] as string | undefined;
  const value = declaredDefault(p);
  if (value != null) return value;
  if (flag(p, "optional")) return null;
  if (ptype === "data") return { src: "hda", id: "<dataset_id>" };
  if (ptype === "data_collection") return { src: "hdca", id: "<collection_id>" };
  // Not the caller's to choose; /api/jobs refuses null here.
  if (ptype === "hidden") return "";
  const text = ptype === "select" ? "<choice>" : "<value>";
  return flag(p, "multiple") ? [text] : text;
}

/**
 * A boolean selector's value is true/false, while its cases are named after its
 * truevalue and falsevalue (Conditional.get_current_case).
 */
function defaultCase(
  testParam: Record<string, unknown>,
  cases: Record<string, unknown>[],
): Record<string, unknown> | undefined {
  const value =
    testParam["type"] === "boolean"
      ? testParam[testParam["value"] ? "truevalue" : "falsevalue"]
      : testParam["value"];
  return cases.find((c) => c["value"] === value);
}

function fillParam(p: Record<string, unknown>, prefix: string, out: Record<string, unknown>): void {
  const name = p["name"] as string | undefined;
  if (name == null) return;
  const key = `${prefix}${name}`;
  const ptype = p["type"] as string | undefined;

  if (ptype === "repeat") {
    const children = (p["inputs"] as Record<string, unknown>[] | undefined) ?? [];
    // Only what the tool starts with: another instance, filled with defaults, would look like a
    // choice someone made. /api/jobs refuses a list shorter than min, and does not add up to default.
    const count = Math.max(Number(p["min"] ?? 0), Number(p["default"] ?? 0));
    for (let i = 0; i < count; i++) {
      for (const child of children) fillParam(child, `${key}_${i}|`, out);
    }
  } else if (ptype === "section") {
    const children = (p["inputs"] as Record<string, unknown>[] | undefined) ?? [];
    for (const child of children) fillParam(child, `${key}|`, out);
  } else if (ptype === "conditional") {
    const tp = (p["test_param"] as Record<string, unknown> | undefined) ?? {};
    const tpName = tp["name"] as string | undefined;
    const cases = (p["cases"] as Record<string, unknown>[] | undefined) ?? [];
    const shown = defaultCase(tp, cases) ?? cases[0];
    if (tpName) out[`${key}|${tpName}`] = defaultOrPlaceholder(tp);
    const children = (shown?.["inputs"] as Record<string, unknown>[] | undefined) ?? [];
    for (const child of children) fillParam(child, `${key}|`, out);
  } else {
    out[key] = defaultOrPlaceholder(p);
  }
}

/**
 * Build a ready-to-fill flattened `inputs` skeleton from a tool's `inputs` array.
 *
 * Params -> the default the tool declares, in the shape both POST /api/jobs and POST
 * /api/tools take, else null when optional and a placeholder when required
 * (`{"src": "hda", "id": "<dataset_id>"}`, `<choice>`, `<value>`), conditionals -> the
 * selector + the default (else the first) case's params, repeats -> the `name_0|...`,
 * `name_1|...` instances the tool starts with, often none, sections -> `name|...`.
 */
export function buildInputTemplate(inputs: unknown[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const p of inputs) {
    if (p != null && typeof p === "object") {
      fillParam(p as Record<string, unknown>, "", out);
    }
  }
  return out;
}

function summarizeParam(p: Record<string, unknown>): Record<string, unknown> {
  const ptype = (p["type"] as string | undefined) ?? (p["model_class"] as string | undefined);
  const out: Record<string, unknown> = { name: p["name"], type: ptype };
  if (p["optional"] != null) out["optional"] = p["optional"];

  if (ptype === "repeat") {
    out["repeat_key_hint"] = `${p["name"]}_0|<param>`;
    const children = (p["inputs"] as Record<string, unknown>[] | undefined) ?? [];
    out["children"] = children.map(summarizeParam);
  } else if (ptype === "section") {
    out["section_key_hint"] = `${p["name"]}|<param>`;
    const children = (p["inputs"] as Record<string, unknown>[] | undefined) ?? [];
    out["children"] = children.map(summarizeParam);
  } else if (ptype === "conditional") {
    const tp = (p["test_param"] as Record<string, unknown> | undefined) ?? {};
    const selector: Record<string, unknown> = {
      name: tp["name"],
      type: tp["type"],
      choices: optionValues(tp),
      key_hint: `${p["name"]}|${tp["name"]}`,
    };
    if (optionsTruncated(tp)) selector["choices_truncated"] = true;
    out["selector"] = selector;
    const cases = (p["cases"] as Record<string, unknown>[] | undefined) ?? [];
    out["cases"] = cases.map((c) => ({
      when: c["value"],
      params: ((c["inputs"] as Record<string, unknown>[] | undefined) ?? []).map(summarizeParam),
    }));
  } else if (ptype === "select") {
    out["choices"] = optionValues(p);
    if (optionsTruncated(p)) out["choices_truncated"] = true;
  }

  return out;
}

/**
 * Compact a tool's io_details `inputs` array into a model-friendly parameter list.
 *
 * Preserves the nesting that matters for building flattened input keys
 * (repeats -> `name_0|param`, conditionals -> `name|selector`, sections ->
 * `name|param`) without the full Galaxy schema noise.
 */
export function summarizeToolInputs(inputs: unknown[]): unknown[] {
  return inputs
    .filter((p): p is Record<string, unknown> => p != null && typeof p === "object")
    .map(summarizeParam);
}
