import { describe, it, expect } from "vitest";
import { z } from "zod";
import {
  getInvocationsOp,
  getInvocations,
  type InvocationSummary,
} from "../../src/operations/get-invocations";
import { invocationOutcome } from "../../src/invocation-outcome";
import { mockClient } from "../util/mock-client";
import { DEFAULT_POLL } from "../../src/context";
import { GalaxyAuthError, GalaxyConnectionError, GalaxyNotFoundError, GalaxyValidationError } from "../../src/errors";
import type { GalaxyContext } from "../../src/context";

const ctxWith = (client: any): GalaxyContext => ({ client, poll: DEFAULT_POLL });

/** What /api/invocations returns per entry in the default 'collection' view. */
const summary = (id: string) => ({
  id,
  model_class: "WorkflowInvocation",
  workflow_id: "wf1",
  history_id: "hist1",
  state: "scheduled",
  create_time: "2026-09-17T10:00:00.000000",
  update_time: "2026-09-17T10:05:00.000000",
  uuid: `0000-${id}`,
});

const page = (n: number, from = 0) => Array.from({ length: n }, (_, k) => summary(`inv${from + k + 1}`));

/**
 * These tests are about the request get_invocations makes; the jobs it reads for one
 * invocation are the subject of their own tests below, so their requests are answered and
 * left out here.
 */
const withoutRollup = (handlers: Parameters<typeof mockClient>[0]) => ({
  ...handlers,
  GET: (path: string, init: any) =>
    path.endsWith("/jobs_summary")
      ? { data: { states: {} }, response: { status: 200 } }
      : handlers.GET!(path, init),
});

const asList = (result: unknown): InvocationSummary[] => result as InvocationSummary[];

// By id, the id has to look like one -- hex, as Galaxy writes them -- and the reply has to
// carry it back.
const INV = "1e1d0c0b0a090807";

describe("get_invocations", () => {
  it("has parity name and returns the invocation", async () => {
    expect(getInvocationsOp.name).toBe("get_invocations");
    const client = mockClient(withoutRollup({
      GET: (path, init) => {
        expect(path).toBe("/api/invocations/{invocation_id}");
        expect(init.params.path.invocation_id).toBe(INV);
        return { data: { id: INV, state: "scheduled", steps: [] }, response: { status: 200 } };
      },
    }));
    const inv = await getInvocations({ invocationId: INV }, ctxWith(client));
    expect((inv as any).id).toBe(INV);
  });

  it("takes the id and leaves the filters alone when both are given", async () => {
    const seen: string[] = [];
    const client = mockClient(withoutRollup({
      GET: (path, init) => {
        seen.push(path);
        expect(init.params.path.invocation_id).toBe(INV);
        return { data: { id: INV, state: "ok" }, response: { status: 200 } };
      },
    }));
    const inv = await getInvocations(
      { invocationId: INV, workflowId: "wf1", historyId: "hist1", limit: 2, view: "element" },
      ctxWith(client),
    );
    expect(seen).toEqual(["/api/invocations/{invocation_id}"]);
    expect(Array.isArray(inv)).toBe(false);
    expect((inv as any).id).toBe(INV);
  });

  it("lists when the id is an empty string, the way a falsy id does on the other surface", async () => {
    let path = "";
    const client = mockClient(withoutRollup({
      GET: (p) => {
        path = p;
        return { data: page(1), response: { status: 200 } };
      },
    }));
    expect(asList(await getInvocations({ invocationId: "" }, ctxWith(client)))).toHaveLength(1);
    expect(path).toBe("/api/invocations");
  });

  it("asks for one invocation's step details only when told to", async () => {
    const seen: any[] = [];
    const client = mockClient(withoutRollup({
      GET: (path, init) => {
        seen.push({ path, params: init.params });
        return { data: { id: INV, steps: [] }, response: { status: 200 } };
      },
    }));
    await getInvocations({ invocationId: INV, stepDetails: true }, ctxWith(client));
    await getInvocations({ invocationId: INV }, ctxWith(client));
    expect(seen[0]).toEqual({
      path: "/api/invocations/{invocation_id}",
      params: { path: { invocation_id: INV }, query: { step_details: true } },
    });
    expect(seen[1]).toEqual({
      path: "/api/invocations/{invocation_id}",
      params: { path: { invocation_id: INV } },
    });
  });

  it("throws GalaxyNotFoundError on 404", async () => {
    const client = mockClient({ GET: () => ({ error: {}, response: { status: 404 } }) });
    await expect(getInvocations({ invocationId: "0000000000000404" }, ctxWith(client))).rejects.toBeInstanceOf(
      GalaxyNotFoundError,
    );
  });

  it("lists every invocation when no id and no filters are given", async () => {
    let seen: any;
    const client = mockClient(withoutRollup({
      GET: (path, init) => {
        seen = { path, query: init.params.query };
        return { data: page(3), response: { status: 200 } };
      },
    }));
    const result = asList(await getInvocations({}, ctxWith(client)));
    expect(seen.path).toBe("/api/invocations");
    expect(seen.query).toEqual({
      workflow_id: null,
      history_id: null,
      limit: null,
      view: "collection",
      step_details: false,
      include_terminal: true,
      offset: null,
      sort_by: null,
      sort_desc: undefined,
    });
    expect(result.map((i: any) => i.id)).toEqual(["inv1", "inv2", "inv3"]);
  });

  it("passes the filters, the limit and the detail level through to the index", async () => {
    let query: any;
    const client = mockClient(withoutRollup({
      GET: (_path, init) => {
        query = init.params.query;
        return { data: page(1), response: { status: 200 } };
      },
    }));
    await getInvocations(
      { workflowId: "wf1", historyId: "hist1", view: "element", stepDetails: true, limit: 5 },
      ctxWith(client),
    );
    expect(query).toMatchObject({
      workflow_id: "wf1",
      history_id: "hist1",
      view: "element",
      step_details: true,
      limit: 5,
    });
  });

  it("hands back the page the index sent, without a bound of its own", async () => {
    const client = mockClient(withoutRollup({ GET: () => ({ data: page(9), response: { status: 200 } }) }));
    const result = asList(await getInvocations({ limit: 4 }, ctxWith(client)));
    expect(result).toHaveLength(9);
  });

  it("returns a short page whole", async () => {
    const client = mockClient(withoutRollup({ GET: () => ({ data: page(2), response: { status: 200 } }) }));
    expect(asList(await getInvocations({ limit: 5 }, ctxWith(client)))).toHaveLength(2);
  });

  it("advertises the defaults it applies, and declares no limit of its own", () => {
    const schema = z.object(getInvocationsOp.input);
    expect(schema.parse({})).toEqual({
      view: "collection",
      stepDetails: false,
      offset: 0,
      includeTerminal: true,
    });
    expect(() => schema.parse({ limit: 2.5 })).toThrow();
    expect(() => schema.parse({ offset: 2.5 })).toThrow();
    expect(() => schema.parse({ offset: "5" })).toThrow();
  });

  it("pages past the first window with offset, sent only when it is not zero", async () => {
    const queries: any[] = [];
    const client = mockClient({
      GET: (_path, init) => {
        queries.push(init.params.query);
        return { data: page(2, 5), response: { status: 200 } };
      },
    });
    const second = asList(await getInvocations({ limit: 5, offset: 5 }, ctxWith(client)));
    await getInvocations({ limit: 5, offset: 0 }, ctxWith(client));
    expect(queries[0]).toMatchObject({ limit: 5, offset: 5 });
    expect(queries[1].offset).toBeNull();
    expect(second.map((i: any) => i.id)).toEqual(["inv6", "inv7"]);
  });

  it("sends the sort only when asked, and the direction only alongside it", async () => {
    const queries: any[] = [];
    const client = mockClient({
      GET: (_path, init) => {
        queries.push(init.params.query);
        return { data: page(1), response: { status: 200 } };
      },
    });
    await getInvocations({ sortBy: "create_time", sortDesc: false }, ctxWith(client));
    await getInvocations({ sortBy: "update_time" }, ctxWith(client));
    await getInvocations({ sortBy: null, sortDesc: null }, ctxWith(client));
    expect(queries[0]).toMatchObject({ sort_by: "create_time", sort_desc: false });
    expect(queries[1]).toMatchObject({ sort_by: "update_time", sort_desc: undefined });
    expect(queries[2]).toMatchObject({ sort_by: null, sort_desc: undefined });
  });

  it("lets a caller leave the finished ones out", async () => {
    let query: any;
    const client = mockClient({
      GET: (_path, init) => {
        query = init.params.query;
        return { data: page(1), response: { status: 200 } };
      },
    });
    await getInvocations({ includeTerminal: false }, ctxWith(client));
    expect(query.include_terminal).toBe(false);
  });

  it("refuses a limit above Galaxy's cap before sending anything, naming the cap", async () => {
    let sent = 0;
    const client = mockClient({
      GET: () => {
        sent += 1;
        return { data: page(1), response: { status: 200 } };
      },
    });
    await expect(getInvocations({ limit: 101 }, ctxWith(client))).rejects.toThrow(
      "limit must be at most 100 (got 101); request 100 or fewer and use offset to page through the rest",
    );
    await expect(getInvocations({ limit: 101 }, ctxWith(client))).rejects.toBeInstanceOf(GalaxyValidationError);
    await expect(getInvocations({ limit: 0 }, ctxWith(client))).rejects.toThrow(/at least 1/);
    await expect(getInvocations({ offset: -1 }, ctxWith(client))).rejects.toThrow(/offset must be 0 or greater/);
    await expect(getInvocations({ limit: 5, offset: -1 }, ctxWith(client))).rejects.toThrow(
      /offset must be 0 or greater/,
    );
    expect(sent).toBe(0);
    // The cap itself is a page Galaxy serves.
    expect(asList(await getInvocations({ limit: 100 }, ctxWith(client)))).toHaveLength(1);
  });

  it("ignores the cap on a lookup by id, where limit means nothing", async () => {
    const client = mockClient({
      GET: () => ({ data: { id: INV, state: "ok" }, response: { status: 200 } }),
    });
    const inv = await getInvocations({ invocationId: INV, limit: 500 }, ctxWith(client));
    expect((inv as any).id).toBe(INV);
  });

  it("reads a 400 on a lookup by id as not-found, the way a 404 is", async () => {
    const client = mockClient({
      GET: () => ({
        error: { err_msg: "Malformed id ( x ) specified, unable to decode.", err_code: 400009 },
        response: { status: 400 },
      }),
    });
    const failure = await getInvocations({ invocationId: "0000000000000404" }, ctxWith(client)).catch((e) => e);
    expect(failure).toBeInstanceOf(GalaxyNotFoundError);
    expect(failure.kind).toBe("not_found");
    // The reply's facts still travel with it, so the sentence is worded from them.
    expect(failure.http?.status).toBe(400);

    // On the listing a 400 stays what it is: a rejected request, not a missing record.
    await expect(getInvocations({ workflowId: "x" }, ctxWith(client))).rejects.not.toBeInstanceOf(
      GalaxyNotFoundError,
    );
  });

  it.each([".", "../histories", "not-an-id", "inv1"])(
    "refuses %j as an invocation id before any request",
    async (value) => {
      // "." survives encoding and the fetch API folds it into the path: /api/invocations/,
      // which is the listing, answered 200 with a list. Galaxy would answer "not-an-id" with
      // a 400, which reads as not found anyway; the refusal just happens before the request.
      let calls = 0;
      const client = mockClient({
        GET: () => {
          calls++;
          return { data: page(1), response: { status: 200 } };
        },
      });
      const failure = await getInvocations({ invocationId: value }, ctxWith(client)).catch((e) => e);
      expect(failure).toBeInstanceOf(GalaxyNotFoundError);
      expect(failure.message).toBe(
        `Invocation ID '${value}' not found: that is not a Galaxy id. Galaxy's ids are hex ` +
          "strings, as get_invocations() reports them. Nothing was sent to Galaxy.",
      );
      expect(failure.http).toBeUndefined();
      expect(calls).toBe(0);
    },
  );

  it.each([
    [{ id: "ffffffffffffffff", state: "ok" }],
    [page(1)],
    [{ state: "ok" }],
  ])("refuses a 200 that is not this invocation's record: %j", async (answer) => {
    // A 200 is not the answer; a 200 for this id is -- the check Loom's verifyGalaxyRun makes.
    const client = mockClient({ GET: () => ({ data: answer, response: { status: 200 } }) });
    const failure = await getInvocations({ invocationId: INV }, ctxWith(client)).catch((e) => e);
    expect(failure).toBeInstanceOf(GalaxyConnectionError);
    expect(failure.message).toBe(
      `Galaxy answered the read of invocation '${INV}' with something that is not that ` +
        "invocation's record (no matching id), so it was not returned.",
    );
  });

  it("refuses an error body under a 200 on the single path, before the record check", async () => {
    // server.py reads this reply through _refuse_error_body first, so the sentence is the
    // err_msg one and not the record one.
    const client = mockClient({
      GET: () => ({
        data: { err_msg: "Invocation not accessible", err_code: 403002 },
        response: { status: 200 },
      }),
    });
    const failure = await getInvocations({ invocationId: INV }, ctxWith(client)).catch((e) => e);
    expect(failure).toBeInstanceOf(GalaxyConnectionError);
    expect(failure.message).toContain("Invocation not accessible");
    expect(failure.message).toContain("err_code=403002");
  });

  it("does not hold the id's case against the caller", async () => {
    const client = mockClient({ GET: () => ({ data: { id: INV }, response: { status: 200 } }) });
    const inv = await getInvocations({ invocationId: INV.toUpperCase() }, ctxWith(client));
    expect((inv as any).id).toBe(INV);
  });

  it("still refuses null where the other surface refuses it, for the new parameters too", () => {
    const schema = z.object(getInvocationsOp.input);
    expect(() => schema.parse({ offset: null })).toThrow();
    expect(() => schema.parse({ includeTerminal: null })).toThrow();
    expect(schema.parse({ sortBy: null }).sortBy).toBeNull();
    expect(schema.parse({ sortDesc: null }).sortDesc).toBeNull();
  });

  it("wants a real number for limit, like every other listing", () => {
    const schema = z.object(getInvocationsOp.input);
    // Coercion would take all three of these: "" and true become numbers Python would refuse,
    // and a one-element array becomes its element.
    expect(() => schema.parse({ limit: "" })).toThrow();
    expect(() => schema.parse({ limit: "5" })).toThrow();
    expect(() => schema.parse({ limit: [1] })).toThrow();
    expect(() => schema.parse({ limit: true })).toThrow();
    expect(schema.parse({ limit: 5 }).limit).toBe(5);
    expect(schema.parse({ limit: null }).limit).toBeNull();
  });

  it("reads an explicit null as not supplied, the way the other surface reads None", async () => {
    let query: any;
    const client = mockClient(withoutRollup({
      GET: (_path, init) => {
        query = init.params.query;
        return { data: page(1), response: { status: 200 } };
      },
    }));
    const schema = z.object(getInvocationsOp.input);
    const parsed = schema.parse({ invocationId: null, workflowId: null, historyId: null, limit: null });
    // The coercion is the trap: Number(null) is 0, and Galaxy rejects limit=0.
    expect(parsed.limit).toBeNull();
    await getInvocations(parsed, ctxWith(client));
    expect(query).toEqual({
      workflow_id: null,
      history_id: null,
      limit: null,
      view: "collection",
      step_details: false,
      include_terminal: true,
      offset: null,
      sort_by: null,
      sort_desc: undefined,
    });
  });

  it("treats a blank filter as no filter, the way the other surface's truthiness check does", async () => {
    let query: any;
    const client = mockClient(withoutRollup({
      GET: (_path, init) => {
        query = init.params.query;
        return { data: page(1), response: { status: 200 } };
      },
    }));
    await getInvocations({ workflowId: "", historyId: "" }, ctxWith(client));
    // Sent as "", Galaxy's encoded-id validator rejects the listing outright.
    expect(query.workflow_id).toBeNull();
    expect(query.history_id).toBeNull();
  });

  it("still refuses null where the other surface refuses it", () => {
    const schema = z.object(getInvocationsOp.input);
    // view and step_details are plain defaulted parameters there, with no null branch.
    expect(() => schema.parse({ view: null })).toThrow();
    expect(() => schema.parse({ stepDetails: null })).toThrow();
  });

  it("does not promise an unlimited listing, because omitting limit does not buy one", () => {
    // Galaxy's index applies its own default when the parameter is absent, so a description
    // saying "no limit" would send an agent off with an incomplete inventory.
    const described = getInvocationsOp.input.limit.description ?? "";
    expect(described).not.toMatch(/no limit/i);
    expect(described).toMatch(/Galaxy's own index default/);
  });

  it("returns an empty listing as an empty list", async () => {
    const client = mockClient(withoutRollup({ GET: () => ({ data: [], response: { status: 200 } }) }));
    expect(asList(await getInvocations({ limit: 5 }, ctxWith(client)))).toEqual([]);
  });

  it("raises the index's own error rather than reporting it as an empty list", async () => {
    const client = mockClient(withoutRollup({
      GET: () => ({ data: { err_msg: "History is not accessible" }, response: { status: 200 } }),
    }));
    await expect(getInvocations({}, ctxWith(client))).rejects.toThrow(/History is not accessible/);
  });

  it("says so when the index answers with something that is not a list at all", async () => {
    const client = mockClient(withoutRollup({ GET: () => ({ data: { anything: 1 }, response: { status: 200 } }) }));
    await expect(getInvocations({}, ctxWith(client))).rejects.toThrow(/did not return a list/);
  });

  it("classifies a failure on the listing path, not just on the detail path", async () => {
    const forbidden = mockClient(withoutRollup({ GET: () => ({ error: {}, response: { status: 403 } }) }));
    await expect(getInvocations({}, ctxWith(forbidden))).rejects.toBeInstanceOf(GalaxyAuthError);

    const broken = mockClient(withoutRollup({ GET: () => ({ error: { err_msg: "boom" }, response: { status: 500 } }) }));
    await expect(getInvocations({ workflowId: "wf1" }, ctxWith(broken))).rejects.toThrow(/boom/);
  });

  it("counts the list and reports the state for a single invocation", () => {
    const listMeta = getInvocationsOp.project!(page(2) as any, {} as any);
    expect(listMeta.message).toBe("Retrieved 2 workflow invocations");
    expect(listMeta.count).toBe(2);
    // Galaxy windows this index itself and reports no total, so there is no
    // window to describe -- the Python tool sends no pagination here either,
    // with or without a limit.
    expect(listMeta.pagination).toBeUndefined();

    // One row and the plural stays, because the other server writes it either way.
    const oneMeta = getInvocationsOp.project!(page(1) as any, { limit: 5 } as any);
    expect(oneMeta.message).toBe("Retrieved 1 workflow invocations");
    expect(oneMeta.count).toBe(1);
    expect(oneMeta.pagination).toBeUndefined();

    const detailMeta = getInvocationsOp.project!(
      { id: "inv1", state: "ok" } as any,
      { invocationId: "inv1" } as any,
    );
    expect(detailMeta.message).toBe("Retrieved invocation 'inv1'");
    expect(detailMeta.count).toBeUndefined();
    expect(detailMeta.pagination).toBeUndefined();
  });
});

describe("get_invocations job states", () => {
  it("adds the jobs' states to one invocation by id", async () => {
    const client = mockClient({
      GET: (path: string) =>
        path.endsWith("/jobs_summary")
          ? { data: { id: INV, states: { ok: 3, error: 1 } }, response: { status: 200 } }
          : { data: { id: INV, state: "completed" }, response: { status: 200 } },
    });
    const out = await getInvocations({ invocationId: INV }, ctxWith(client));
    expect(out).toEqual({
      id: INV,
      state: "completed",
      job_states: { ok: 3, error: 1 },
      outcome: "failed",
    });
  });

  it("leaves the invocation as sent when the summary cannot be read", async () => {
    const client = mockClient({
      GET: (path: string) => {
        if (path.endsWith("/jobs_summary")) throw new Error("500");
        return { data: { id: INV, state: "completed" }, response: { status: 200 } };
      },
    });
    const out = await getInvocations({ invocationId: INV }, ctxWith(client));
    expect(out).toEqual({ id: INV, state: "completed" });
  });

  it("sends no request per row for a listing", async () => {
    const asked: string[] = [];
    const listed = Array.from({ length: 25 }, (_, n) => ({ id: `i${n}`, state: "scheduled" }));
    const client = mockClient({
      GET: (path: string) => {
        asked.push(path);
        return { data: listed, response: { status: 200 } };
      },
    });
    expect(await getInvocations({}, ctxWith(client))).toEqual(listed);
    expect(asked).toEqual(["/api/invocations"]);
  });
});

describe("get_invocations outcome", () => {
  it.each([
    ["completed", { ok: 3, error: 1 }, "failed"],
    ["scheduled", { error: 1, running: 2 }, "failing"],
    ["failed", { running: 1 }, "failing"],
    ["failed", { ok: 1 }, "failed"],
    ["scheduled", { ok: 2, error: 1, paused: 3 }, "failed"],
    ["scheduled", { ok: 2, paused: 1 }, "scheduled"],
    ["scheduled", { ok: 2, skipped: 1 }, "completed"],
    ["cancelled", { ok: 1 }, "cancelled"],
    ["cancelling", { deleted: 2 }, "cancelling"],
    ["scheduled", { ok: 1, deleted: 1 }, "cancelled"],
    ["scheduled", { ok: 1, deleting: 1 }, "scheduled"],
    ["scheduled", { error: 1, deleted: 1 }, "failed"],
    // A job stopped before it was queued stays stopped: the run is not still moving.
    ["scheduled", { ok: 1, stopped: 1 }, "completed"],
  ])("calls %s with jobs %o %s", (state, jobStates, outcome) => {
    expect(invocationOutcome(state, jobStates)).toBe(outcome);
  });
});
