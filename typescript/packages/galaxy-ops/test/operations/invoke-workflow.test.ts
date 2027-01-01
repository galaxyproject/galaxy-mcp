import { describe, it, expect } from "vitest";
import { z } from "zod";
import { invokeWorkflowOp, invokeWorkflow, getDatatypesMapping } from "../../src/operations/invoke-workflow";
import { validateInputs, subtypeSatisfies } from "../../src/workflow-inputs";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import { GalaxyValidationError } from "../../src/errors";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/** Minimal style=run model with one data input step. */
const RUN_MODEL = {
  steps: {
    "0": {
      step_type: "data_input",
      step_index: 0,
      step_label: "Input reads",
      uuid: "uuid-0",
      inputs: [{ extensions: ["fastq"], acceptable_extensions: ["fastq", "fastq.gz"], optional: false }],
    },
  },
};

/** A minimal invocation response */
const INVOCATION_RESPONSE = { id: "inv42", state: "scheduled", model_class: "WorkflowInvocation" };

/** Datatypes mapping fixture: bed -> TabularData, tabular -> TabularData (bed satisfies tabular) */
const DATATYPES_MAPPING = {
  ext_to_class_name: {
    fastq: "FastqSanger",
    "fastq.gz": "FastqSanger",
    bed: "Bed",
    vcf: "Vcf",
  },
  class_to_classes: {
    FastqSanger: { FastqSanger: true, NucleotideSequence: true },
    Bed: { Bed: true, Tabular: true },
    Vcf: { Vcf: true },
  },
};

const DATATYPES_COMBINED = { datatypes: ["fastq", "bed"], datatypes_mapping: DATATYPES_MAPPING };

// ---------------------------------------------------------------------------
// Helper: build a mock client covering the full preflight + invoke flow
// ---------------------------------------------------------------------------

function buildPreflightClient({
  datasetExt = "fastq",
  postSpy,
}: {
  datasetExt?: string;
  postSpy?: (path: string, init?: any) => void;
} = {}) {
  return mockClient({
    GET: (path: string, init?: any) => {
      if (path === "/api/workflows/{workflow_id}/download") {
        return { data: RUN_MODEL, response: { status: 200 } };
      }
      if (path === "/api/datatypes/types_and_mapping") {
        return { data: DATATYPES_COMBINED, response: { status: 200 } };
      }
      if (path === "/api/datasets/{dataset_id}") {
        return { data: { extension: datasetExt }, response: { status: 200 } };
      }
      return { error: "unexpected GET", response: { status: 500 } };
    },
    POST: (path: string, init?: any) => {
      postSpy?.(path, init);
      if (path === "/api/workflows/{workflow_id}/invocations") {
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      }
      return { error: "unexpected POST", response: { status: 500 } };
    },
  });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("invoke_workflow op", () => {
  it("has the correct name, domain, and readOnly=false", () => {
    expect(invokeWorkflowOp.name).toBe("invoke_workflow");
    expect(invokeWorkflowOp.domain).toBe("workflows");
    expect(invokeWorkflowOp.readOnly).toBe(false);
  });

  // (a) no inputs -> skips preflight, POSTs directly
  it("skips preflight when no inputs supplied (no datasets or mapping GETs fired)", async () => {
    let datasetsGetCalled = false;
    let mappingGetCalled = false;
    let downloadGetCalled = false;
    const client = mockClient({
      GET: (path: string) => {
        if (path === "/api/datatypes/types_and_mapping") mappingGetCalled = true;
        if (path === "/api/datasets/{dataset_id}") datasetsGetCalled = true;
        if (path === "/api/workflows/{workflow_id}/download") downloadGetCalled = true;
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      },
      POST: () => ({ data: INVOCATION_RESPONSE, response: { status: 200 } }),
    });
    const out = await invokeWorkflow({ workflowId: "wf1" }, ctxWith(client));
    expect(out).toMatchObject({ id: "inv42" });
    expect(datasetsGetCalled).toBe(false);
    expect(mappingGetCalled).toBe(false);
    expect(downloadGetCalled).toBe(false);
  });

  // (b) valid inputs -> enrich + validate pass -> POST with correct body shape
  it("runs preflight when inputs provided and POSTs with correct body shape", async () => {
    let capturedBody: any = null;
    let capturedPath = "";
    const client = buildPreflightClient({
      datasetExt: "fastq",
      postSpy: (path, init) => {
        capturedPath = path;
        capturedBody = init?.body;
      },
    });
    const out = await invokeWorkflow(
      {
        workflowId: "wf1",
        historyId: "h99",
        inputs: { "0": { src: "hda", id: "ds1" } },
        inputsBy: "step_index|step_uuid",
      },
      ctxWith(client),
    );
    expect(out).toMatchObject({ id: "inv42" });
    expect(capturedPath).toBe("/api/workflows/{workflow_id}/invocations");
    // The original inputs (without the enriched ext field) are passed to POST
    expect(capturedBody.inputs).toEqual({ "0": { src: "hda", id: "ds1" } });
    expect(capturedBody.history).toBe("hist_id=h99");
    expect(capturedBody.inputs_by).toBe("step_index|step_uuid");
  });

  // (c) rejecting input -> throws, NO POST fired
  it("throws a validation error and does NOT POST when inputs fail validation", async () => {
    let postCalled = false;
    const client = buildPreflightClient({
      datasetExt: "vcf", // fastq slot won't accept vcf
      postSpy: () => {
        postCalled = true;
      },
    });
    await expect(
      invokeWorkflow(
        {
          workflowId: "wf1",
          inputs: { "0": { src: "hda", id: "ds_bad" } },
        },
        ctxWith(client),
      ),
    ).rejects.toBeInstanceOf(GalaxyValidationError);
    expect(postCalled).toBe(false);
  });

  // (d) history by name (no historyId) -> `history` = the name
  it("sets history to the name string when historyName is given without historyId", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    await invokeWorkflow({ workflowId: "wf1", historyName: "My new history" }, ctxWith(client));
    expect(capturedBody.history).toBe("My new history");
  });

  it("omits history field when neither historyId nor historyName given", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    await invokeWorkflow({ workflowId: "wf1" }, ctxWith(client));
    expect("history" in capturedBody).toBe(false);
  });

  it("project message names the workflow and leaves the invocation to data", () => {
    // The other server's sentence says nothing about what came back, which is why it
    // reads the same for one invocation and for the list a batch expands to. The ids
    // are in data either way.
    const input = {
      workflowId: "wf42",
      inputsBy: "step_index",
      parametersNormalized: false,
      allowToolStateCorrections: false,
    };
    const one = invokeWorkflowOp.project!({ id: "inv1", state: "scheduled" }, input);
    expect(one.message).toBe("Invoked workflow 'wf42'");
    const none = invokeWorkflowOp.project!({}, input);
    expect(none.message).toBe("Invoked workflow 'wf42'");
  });

  // (e) HDCA enrichment -- collection show GET fires, enriched metadata drives validation
  describe("HDCA enrichment integration", () => {
    /** Workflow with a collection input slot (list:fastq). */
    const COLLECTION_WORKFLOW = {
      steps: {
        "0": {
          step_type: "data_collection_input",
          step_index: 0,
          step_label: "Input collection",
          uuid: "uuid-coll",
          inputs: [
            {
              extensions: ["fastq"],
              acceptable_extensions: ["fastq", "fastq.gz"],
              optional: false,
              collection_type: "list",
            },
          ],
        },
      },
    };

    function buildHdcaClient({
      collectionType = "list",
      elementExtensions = ["fastq"],
      postSpy,
      hdcaGetSpy,
    }: {
      collectionType?: string;
      elementExtensions?: string[];
      postSpy?: (path: string, init?: any) => void;
      hdcaGetSpy?: (path: string, init?: any) => void;
    } = {}) {
      return mockClient({
        GET: (path: string, init?: any) => {
          if (path === "/api/workflows/{workflow_id}/download") {
            return { data: COLLECTION_WORKFLOW, response: { status: 200 } };
          }
          if (path === "/api/datatypes/types_and_mapping") {
            return { data: DATATYPES_COMBINED, response: { status: 200 } };
          }
          if (path === "/api/dataset_collections/{hdca_id}") {
            hdcaGetSpy?.(path, init);
            const elements = elementExtensions.map((ext) => ({ object: { extension: ext } }));
            return {
              data: { collection_type: collectionType, elements },
              response: { status: 200 },
            };
          }
          return { error: "unexpected GET", response: { status: 500 } };
        },
        POST: (path: string, init?: any) => {
          postSpy?.(path, init);
          if (path === "/api/workflows/{workflow_id}/invocations") {
            return { data: INVOCATION_RESPONSE, response: { status: 200 } };
          }
          return { error: "unexpected POST", response: { status: 500 } };
        },
      });
    }

    it("fires the collection show GET via legacyGet path-param substitution", async () => {
      let hdcaGetPath: string | undefined;
      let hdcaGetInit: any;
      const client = buildHdcaClient({
        collectionType: "list",
        elementExtensions: ["fastq"],
        hdcaGetSpy: (path, init) => {
          hdcaGetPath = path;
          hdcaGetInit = init;
        },
      });
      await invokeWorkflow(
        { workflowId: "wf1", inputs: { "0": { src: "hdca", id: "coll1" } } },
        ctxWith(client),
      );
      expect(hdcaGetPath).toBe("/api/dataset_collections/{hdca_id}");
      expect(hdcaGetInit?.params?.path?.hdca_id).toBe("coll1");
    });

    it("type-mismatched collection (wrong collection_type) -> throws, no POST", async () => {
      let postCalled = false;
      // Slot expects collection_type "list"; supply "paired" to trigger a mismatch.
      // We also give a non-list collection_type in the enriched response so validation
      // can detect it via the collection_type field.
      const client = buildHdcaClient({
        collectionType: "paired",
        elementExtensions: ["fastq"],
        postSpy: () => { postCalled = true; },
      });
      await expect(
        invokeWorkflow(
          { workflowId: "wf1", inputs: { "0": { src: "hdca", id: "coll_bad" } } },
          ctxWith(client),
        ),
      ).rejects.toBeInstanceOf(GalaxyValidationError);
      expect(postCalled).toBe(false);
    });

    it("compatible collection (matching collection_type) -> POST proceeds", async () => {
      let postCalled = false;
      const client = buildHdcaClient({
        collectionType: "list",
        elementExtensions: ["fastq"],
        postSpy: () => { postCalled = true; },
      });
      await invokeWorkflow(
        { workflowId: "wf1", inputs: { "0": { src: "hdca", id: "coll_good" } } },
        ctxWith(client),
      );
      expect(postCalled).toBe(true);
    });
  });

  it("preflight failure (slot resolve error) falls through to invoke, not abort", async () => {
    // If the slot resolution throws, we still POST
    let postCalled = false;
    const client = mockClient({
      GET: (path: string) => {
        if (path === "/api/workflows/{workflow_id}/download") {
          return { error: "not found", response: { status: 404 } };
        }
        return { error: "unexpected", response: { status: 500 } };
      },
      POST: () => {
        postCalled = true;
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      },
    });
    // Providing inputs triggers the preflight, but slot resolution fails -> falls through
    const out = await invokeWorkflow(
      { workflowId: "wf1", inputs: { "0": { src: "hda", id: "ds1" } } },
      ctxWith(client),
    );
    expect(out).toMatchObject({ id: "inv42" });
    expect(postCalled).toBe(true);
  });
});

describe("a stored workflow version", () => {
  function recordingClient() {
    const gets: any[] = [];
    const posts: any[] = [];
    const client = mockClient({
      GET: (path: string, init?: any) => {
        gets.push({ path, query: init?.params?.query });
        if (path === "/api/workflows/{workflow_id}/download") {
          return { data: RUN_MODEL, response: { status: 200 } };
        }
        if (path === "/api/datatypes/types_and_mapping") {
          return { data: DATATYPES_COMBINED, response: { status: 200 } };
        }
        return { data: { extension: "fastq" }, response: { status: 200 } };
      },
      POST: (_path: string, init?: any) => {
        posts.push(init?.body);
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      },
    });
    return { client, gets, posts };
  }

  it("is sent in the POST body only when one is asked for", async () => {
    const { client, posts } = recordingClient();
    await invokeWorkflow({ workflowId: "wf1", version: 0 }, ctxWith(client));
    await invokeWorkflow({ workflowId: "wf1" }, ctxWith(client));
    await invokeWorkflow({ workflowId: "wf1", version: null }, ctxWith(client));
    expect(posts[0].version).toBe(0);
    expect("version" in posts[1]).toBe(false);
    expect("version" in posts[2]).toBe(false);
  });

  it("is the version the preflight reads slots from", async () => {
    const { client, gets } = recordingClient();
    await invokeWorkflow(
      { workflowId: "wf1", version: 2, inputs: { "0": { src: "hda", id: "ds1" } } },
      ctxWith(client),
    );
    const download = gets.find((g) => g.path === "/api/workflows/{workflow_id}/download");
    expect(download.query).toMatchObject({ version: 2 });
  });

  // The negative refusal is get_workflow_input_template's, word for word; a fraction
  // only reaches run() from a caller that skipped the schema, and says what it is.
  it.each([
    [
      -1,
      "version must be 0 or greater (got -1); 0 is the oldest stored version and " +
        "get_workflow_details counts up from there",
    ],
    [1.5, "version must be a whole number (got 1.5)"],
  ])("refuses %s before anything is sent", async (version, message) => {
    const { client, gets, posts } = recordingClient();
    await expect(invokeWorkflow({ workflowId: "wf1", version }, ctxWith(client))).rejects.toThrow(
      new GalaxyValidationError(message),
    );
    expect(gets).toEqual([]);
    expect(posts).toEqual([]);
  });

  it("is refused by the schema when it is not a whole number", () => {
    const schema = z.object(invokeWorkflowOp.input);
    expect(schema.safeParse({ workflowId: "wf1", version: 1.5 }).success).toBe(false);
    expect(schema.safeParse({ workflowId: "wf1", version: "two" }).success).toBe(false);
    expect(schema.safeParse({ workflowId: "wf1", version: 3 }).success).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// validateInputs unit tests (golden: valid -> no rejects; type mismatch -> reject)
// ---------------------------------------------------------------------------

describe("a batch invocation, which Galaxy answers with a list", () => {
  it("hands back every invocation rather than the first of them", async () => {
    // Galaxy expands a batch run into one invocation per element. Answering with
    // data[0] loses the rest of them, and the other server passes the list through.
    const made = [
      { id: "inv42", state: "new", model_class: "WorkflowInvocation" },
      { id: "inv43", state: "new", model_class: "WorkflowInvocation" },
    ];
    const client = mockClient({
      POST: () => ({ data: made, response: { status: 200 } }),
    });
    const out = await invokeWorkflow({ workflowId: "wf1" }, ctxWith(client));
    expect(out).toEqual(made);
    expect(invokeWorkflowOp.project?.(out, { workflowId: "wf1" } as never)?.message).toBe(
      "Invoked workflow 'wf1'",
    );
  });
});

describe("validateInputs", () => {
  const DATA_SLOT = {
    step_index: 0,
    step_uuid: "uuid-0",
    label: "Input reads",
    input_type: "data",
    src: "hda",
    accepted_formats: ["fastq"],
    acceptable_extensions: [] as string[],
    collection_type: null,
    parameter_type: null,
    optional: false,
    options: [],
  };

  const EMPTY_MAPPING = { ext_to_class_name: {}, class_to_classes: {} };

  it("returns no rejects for a valid hda input with matching ext", () => {
    const report = validateInputs(
      [DATA_SLOT],
      { "0": { src: "hda", id: "ds1", ext: "fastq" } },
      EMPTY_MAPPING,
    );
    expect(report.rejects).toHaveLength(0);
  });

  it("rejects when a data slot receives an hdca reference", () => {
    const report = validateInputs(
      [DATA_SLOT],
      { "0": { src: "hdca", id: "col1" } },
      EMPTY_MAPPING,
    );
    expect(report.rejects).toHaveLength(1);
    expect(report.rejects[0].step_index).toBe(0);
    expect(report.rejects[0].reason).toContain("hda");
  });

  it("rejects when datatype does not satisfy accepted formats (provable mismatch)", () => {
    // fastq slot, vcf supplied, and vcf's class ancestry doesn't include FastqSanger
    const mapping = {
      ext_to_class_name: { fastq: "FastqSanger", vcf: "Vcf" },
      class_to_classes: { FastqSanger: { FastqSanger: true }, Vcf: { Vcf: true } },
    };
    const report = validateInputs(
      [DATA_SLOT],
      { "0": { src: "hda", id: "ds1", ext: "vcf" } },
      mapping,
    );
    expect(report.rejects).toHaveLength(1);
    expect(report.rejects[0].reason).toContain("vcf");
    expect(report.rejects[0].reason).toContain("fastq");
  });

  it("warns but does not reject when ext is missing and slot has accepted_formats", () => {
    const report = validateInputs(
      [DATA_SLOT],
      { "0": { src: "hda", id: "ds1" } }, // no ext
      EMPTY_MAPPING,
    );
    expect(report.rejects).toHaveLength(0);
    expect(report.warnings.some((w) => w.message.includes("datatype"))).toBe(true);
  });

  it("rejects a parameter slot that receives a dataset reference", () => {
    const paramSlot = { ...DATA_SLOT, step_index: 1, input_type: "parameter", src: null };
    const report = validateInputs(
      [paramSlot],
      { "1": { src: "hda", id: "ds1" } },
      EMPTY_MAPPING,
    );
    expect(report.rejects).toHaveLength(1);
    expect(report.rejects[0].reason).toContain("scalar");
  });

  it("warns on a required slot that is not supplied", () => {
    const report = validateInputs([DATA_SLOT], {}, EMPTY_MAPPING);
    expect(report.rejects).toHaveLength(0);
    expect(report.warnings.some((w) => w.message.includes("Required"))).toBe(true);
  });

  it("does not warn on a missing optional slot", () => {
    const optSlot = { ...DATA_SLOT, optional: true };
    const report = validateInputs([optSlot], {}, EMPTY_MAPPING);
    expect(report.rejects).toHaveLength(0);
    expect(report.warnings.filter((w) => w.message.includes("Required"))).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// subtypeSatisfies unit tests
// ---------------------------------------------------------------------------

describe("subtypeSatisfies", () => {
  const MAPPING = {
    ext_to_class_name: { bed: "Bed", tabular: "Tabular", fastq: "FastqSanger", vcf: "Vcf" },
    class_to_classes: {
      Bed: { Bed: true, Tabular: true, Data: true },
      Tabular: { Tabular: true, Data: true },
      FastqSanger: { FastqSanger: true },
      Vcf: { Vcf: true },
    },
  };

  it("accepts any datatype when acceptedExts is empty", () => {
    expect(subtypeSatisfies("vcf", [], MAPPING)).toBe(true);
  });

  it("bed satisfies tabular (subtype relationship)", () => {
    expect(subtypeSatisfies("bed", ["tabular"], MAPPING)).toBe(true);
  });

  it("fastq does not satisfy tabular", () => {
    expect(subtypeSatisfies("fastq", ["tabular"], MAPPING)).toBe(false);
  });

  it("unknown supplied ext is treated permissively", () => {
    expect(subtypeSatisfies("unknown_ext", ["tabular"], MAPPING)).toBe(true);
  });

  it("unknown accepted ext is treated permissively", () => {
    expect(subtypeSatisfies("vcf", ["unknown_format"], MAPPING)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// getDatatypesMapping unit tests
// ---------------------------------------------------------------------------

describe("getDatatypesMapping", () => {
  it("returns the inner datatypes_mapping from the response", async () => {
    const client = mockClient({
      GET: () => ({ data: DATATYPES_COMBINED, response: { status: 200 } }),
    });
    const mapping = await getDatatypesMapping(ctxWith(client));
    expect(mapping.ext_to_class_name).toEqual(DATATYPES_MAPPING.ext_to_class_name);
    expect(mapping.class_to_classes).toEqual(DATATYPES_MAPPING.class_to_classes);
  });

  it("returns an empty mapping when the GET fails", async () => {
    const client = mockClient({
      GET: () => ({ error: "fail", response: { status: 500 } }),
    });
    const mapping = await getDatatypesMapping(ctxWith(client));
    expect(mapping.ext_to_class_name).toEqual({});
    expect(mapping.class_to_classes).toEqual({});
  });
});

// ---------------------------------------------------------------------------
// inputs/params supplied as JSON strings (what several MCP clients send)
// ---------------------------------------------------------------------------

describe("invoke_workflow JSON-string arguments", () => {
  it("parses a JSON object string for inputs and POSTs the parsed object", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      datasetExt: "fastq",
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    const out = await invokeWorkflow(
      { workflowId: "wf1", inputs: '{"0": {"src": "hda", "id": "ds1"}}' },
      ctxWith(client),
    );
    expect(out).toMatchObject({ id: "inv42" });
    expect(capturedBody.inputs).toEqual({ "0": { src: "hda", id: "ds1" } });
  });

  it("parses a JSON object string for params into the parameters body field", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    await invokeWorkflow(
      { workflowId: "wf1", params: '{"1": {"seed": 42}}' },
      ctxWith(client),
    );
    expect(capturedBody.parameters).toEqual({ "1": { seed: 42 } });
  });

  it("validates string inputs before submitting, exactly as it does object inputs", async () => {
    let postCalled = false;
    const client = buildPreflightClient({
      datasetExt: "vcf", // the fastq slot will not accept vcf
      postSpy: () => {
        postCalled = true;
      },
    });
    await expect(
      invokeWorkflow(
        { workflowId: "wf1", inputs: '{"0": {"src": "hda", "id": "ds_bad"}}' },
        ctxWith(client),
      ),
    ).rejects.toBeInstanceOf(GalaxyValidationError);
    expect(postCalled).toBe(false);
  });

  it("treats a blank string as no inputs: no preflight, empty maps in the body", async () => {
    let capturedBody: any = null;
    let preflightFired = false;
    const client = mockClient({
      GET: () => {
        preflightFired = true;
        return { data: RUN_MODEL, response: { status: 200 } };
      },
      POST: (_path: string, init?: any) => {
        capturedBody = init?.body;
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      },
    });
    await invokeWorkflow({ workflowId: "wf1", inputs: "   ", params: "" }, ctxWith(client));
    expect(preflightFired).toBe(false);
    expect(capturedBody.inputs).toEqual({});
    expect(capturedBody.parameters).toEqual({});
  });

  it("names the field and does not submit when the string is not valid JSON", async () => {
    let postCalled = false;
    const client = buildPreflightClient({
      postSpy: () => {
        postCalled = true;
      },
    });
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: "{not json" }, ctxWith(client)),
    ).rejects.toThrow(/^inputs must be a JSON object string or an object, but got invalid JSON:/);
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: "{not json" }, ctxWith(client)),
    ).rejects.toBeInstanceOf(GalaxyValidationError);
    expect(postCalled).toBe(false);
  });

  it("names the field and what it got when the string parses to something other than an object", async () => {
    const client = buildPreflightClient({});
    await expect(
      invokeWorkflow({ workflowId: "wf1", params: "[1, 2]" }, ctxWith(client)),
    ).rejects.toThrow(/^params must be a JSON object \(a mapping\), but the string parsed to an array\./);
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: "42" }, ctxWith(client)),
    ).rejects.toThrow(/parsed to a number\./);
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: "null" }, ctxWith(client)),
    ).rejects.toThrow(/parsed to null\./);
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: "true" }, ctxWith(client)),
    ).rejects.toThrow(/parsed to a boolean\./);
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: '"just a string"' }, ctxWith(client)),
    ).rejects.toThrow(/parsed to a string\./);
  });

  it("rejects a non-object, non-string argument from a direct caller", async () => {
    let postCalled = false;
    const client = buildPreflightClient({
      postSpy: () => {
        postCalled = true;
      },
    });
    await expect(
      invokeWorkflow({ workflowId: "wf1", inputs: [1, 2] as any }, ctxWith(client)),
    ).rejects.toThrow(/^inputs must be a JSON object \(a mapping\) or a JSON object string, but got an array\./);
    await expect(
      invokeWorkflow({ workflowId: "wf1", params: 42 as any }, ctxWith(client)),
    ).rejects.toThrow(/^params must be a JSON object \(a mapping\) or a JSON object string, but got a number\./);
    expect(postCalled).toBe(false);
  });

  it("reads an explicit null as not supplied on every argument that takes one", async () => {
    let capturedBody: any = null;
    let preflightFired = false;
    const client = mockClient({
      GET: () => {
        preflightFired = true;
        return { data: RUN_MODEL, response: { status: 200 } };
      },
      POST: (_path: string, init?: any) => {
        capturedBody = init?.body;
        return { data: INVOCATION_RESPONSE, response: { status: 200 } };
      },
    });
    const schema = z.object(invokeWorkflowOp.input);
    const parsed = schema.parse({
      workflowId: "wf1",
      inputs: null,
      params: null,
      historyId: null,
      historyName: null,
    });
    await invokeWorkflow(parsed, ctxWith(client));
    expect(preflightFired).toBe(false);
    expect(capturedBody.inputs).toEqual({});
    expect(capturedBody.parameters).toEqual({});
    expect(capturedBody).not.toHaveProperty("history");
  });

  it("still refuses null where the other surface refuses it", () => {
    const schema = z.object(invokeWorkflowOp.input);
    // inputs_by and parameters_normalized are plain defaulted parameters there, with no null branch.
    expect(() => schema.parse({ workflowId: "wf1", inputsBy: null })).toThrow();
    expect(() => schema.parse({ workflowId: "wf1", parametersNormalized: null })).toThrow();
  });

  it("advertises both shapes, and the defaults it applies", () => {
    const schema = z.object(invokeWorkflowOp.input);
    expect(schema.parse({ workflowId: "wf1" })).toMatchObject({
      inputsBy: "step_index",
      parametersNormalized: false,
    });
    expect(schema.parse({ workflowId: "wf1", inputs: '{"0": 1}' }).inputs).toBe('{"0": 1}');
    expect(schema.parse({ workflowId: "wf1", inputs: { "0": 1 } }).inputs).toEqual({ "0": 1 });
    expect(() => schema.parse({ workflowId: "wf1", inputs: 42 })).toThrow();
  });

  it("applies the same inputs_by default when run() is called directly", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    await invokeWorkflow({ workflowId: "wf1" }, ctxWith(client));
    expect(capturedBody.inputs_by).toBe("step_index");
    expect(capturedBody.parameters_normalized).toBe(false);
    expect(capturedBody.allow_tool_state_corrections).toBe(false);
  });

  it("passes allow_tool_state_corrections when asked", async () => {
    let capturedBody: any = null;
    const client = buildPreflightClient({
      postSpy: (_path, init) => {
        capturedBody = init?.body;
      },
    });
    await invokeWorkflow({ workflowId: "wf1", allowToolStateCorrections: true }, ctxWith(client));
    expect(capturedBody.allow_tool_state_corrections).toBe(true);
  });
});
