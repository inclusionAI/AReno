import assert from "node:assert/strict";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import activate from "../scripts/rsi-goal.mjs";

function session(t, enabled = true) {
  const dir = mkdtempSync(join(tmpdir(), "areno-goal-"));
  const agent = mkdtempSync(join(dir, "agent-"));
  t.after(() => rmSync(dir, { recursive: true }));
  const log = join(dir, "eval-results.jsonl");
  writeFileSync(join(agent, "prefix.txt"), "Instructions\n");
  Object.assign(process.env, {
    PI_CODING_AGENT_DIR: agent, ARENO_EVAL_LOG: log, ARENO_RSI_GOAL: enabled ? "1" : "0",
    ARENO_TRAIN_URL: "http://127.0.0.1:1234", ARENO_TRAIN_TOKEN: "test",
  });
  const live = { pid: 1, model: "local", version: 0, checkpoint: null };
  t.mock.method(globalThis, "fetch", async (url, { headers }) => {
    assert.equal(url, process.env.ARENO_TRAIN_URL + "/train/status");
    assert.equal(headers.Authorization, "Bearer test");
    return { ok: true, json: () => ({ ...live }) };
  });
  const hooks = {};
  const ctx = { cwd: dir, hasUI: true, ui: { setStatus() {}, notify() {} }, isIdle: () => true };
  const sent = [];
  let pending;
  activate({
    on: (name, fn) => { hooks[name] = fn; },
    registerCommand: (name, { handler }) => { hooks[name] = handler; },
    registerTool: ({ name, execute }) => { hooks[name] = execute; },
    sendMessage: (message, options) => sent.push({ message, options }),
    sendUserMessage: text => { pending = hooks.input({ text }, ctx); },
  });
  return {
    hooks, live, sent, dir,
    input: text => hooks.input({ text }, ctx),
    command: text => { hooks.goal(text, ctx); return pending; },
    state: () => JSON.parse(readFileSync(join(dir, "goal.json"), "utf8")),
    check: (outcome = "completed") => hooks.agent_before_settle({ entries: [], outcome }, ctx),
    tool: (action, args) => hooks.rsi_goal("id", { action, reason: "evidence", ...args }, null, null, ctx),
    score(version, score, overrides) {
      const row = { pid: live.pid, model: live.model, suite: "fixed", version, score, count: 4, ...overrides };
      appendFileSync(log, JSON.stringify(row) + "\n");
    },
  };
}

test("Pi sets the criteria once. The live score and version override an early claim", async t => {
  const s = session(t);
  assert.equal((await s.input("/skill:train learn")).text, "/skill:train Instructions\nlearn");
  await s.tool("plan", { training: true, target: 0.75 });
  await assert.rejects(s.tool("plan", { training: true, target: 0 }));
  assert.match((await s.check()).entries[0].content, /areno-serve-train/);
  s.score(0, 0.25);
  s.score(1, 0.5);
  Object.assign(s.live, { version: 1, checkpoint: "adapter-1" });
  await s.tool("complete", { version: 1 });
  assert.equal((await s.check()).continue, true);
  assert.equal(s.state().plan.target, 0.75);
  s.live.version = 2;
  s.score(2, 0.75);
  await s.tool("complete", { version: 1 });
  assert.equal((await s.check()).continue, true);
  await s.tool("complete", { version: 2 });
  assert.equal(await s.check(), undefined);
  assert.equal(s.state().status, "reached");
  assert.equal(s.state().score, 0.75);
  assert.equal(await s.input("follow-up"), undefined);
});

test("continue after tool progress without requiring any particular files or measurements", async t => {
  const s = session(t);
  await s.input("train directly");
  const plan = await s.tool("plan", { training: true });
  assert.match(plan.content[0].text, /measure v0/);
  assert.match((await s.check()).entries[0].content, /areno-serve-train/);
  s.hooks.tool_execution_end({ toolName: "write", isError: false });
  assert.equal((await s.check()).continue, true);
  s.hooks.tool_execution_end({ toolName: "bash", isError: false });
  assert.equal((await s.check()).continue, true);
  s.live.version = 3;
  await s.tool("complete", { version: 3 });
  await s.check();
  assert.equal(s.state().status, "reached");
  assert.equal(s.state().score, undefined);
});

test("preparation alone needs neither a server measurement nor an evaluation log", async t => {
  const s = session(t);
  globalThis.fetch.mock.mockImplementation(async () => { throw Error("offline"); });
  await s.input("prepare data");
  await s.tool("plan", { training: false });
  await s.tool("complete");
  assert.equal(await s.check(), undefined);
  assert.equal(s.state().status, "reached");
});

test("free-form goals use the plan, never numbers extracted from the prompt", async t => {
  const s = session(t);
  assert.equal(await s.input("Instructions\nCompare with the previous score 99%"), undefined);
  await s.tool("plan", { training: true });
  assert.equal(s.state().plan.target, undefined);
  s.score(0, 0.5);
  await s.tool("complete", { version: 0 });
  assert.match((await s.check()).entries[0].content, /areno-serve-train/);
  s.score(1, 0.5);
  Object.assign(s.live, { version: 1, checkpoint: "adapter" });
  await s.tool("complete", { version: 1 });
  await s.check();
  assert.equal(s.state().status, "reached");
});

test("a late plan still uses the version live at the start of this goal", async t => {
  const s = session(t);
  s.score(0, 0.1);
  s.live.version = 1;
  s.score(1, 0.2);
  await s.input("train once");
  Object.assign(s.live, { version: 2, checkpoint: "adapter-2" });
  s.score(2, 0.3);
  await s.tool("plan", { training: true });
  await s.tool("complete", { version: 2 });
  await s.check();
  assert.equal(s.state().status, "reached");
  assert.equal(s.state().startVersion, 1);
});

test("only an explicit target needs a current score, regardless of earlier suites and gaps", async t => {
  const s = session(t);
  s.live.version = 5;
  s.score(5, 99, { suite: "old goal" });
  await s.input("evaluate the current version against a minimum of 12 points");
  await s.tool("plan", { training: false, target: 12 });
  s.score(0, 0);
  s.score(5, 23, { model: "other" });
  s.score(5, 19, { pid: 2 });
  s.score(5, null);
  await s.tool("complete");
  assert.match((await s.check()).entries[0].content, /areno-serve-eval/);
  s.score(5, 15, { suite: "different" });
  s.score(5, -1, { suite: "new" });
  await s.tool("complete");
  assert.match((await s.check()).entries[0].content, /below 12/);
  s.score(5, 12, { suite: "new" });
  appendFileSync(join(s.dir, "eval-results.jsonl"), "not JSON\n");
  await s.tool("complete");
  assert.equal(await s.check(), undefined);
  assert.equal(s.state().status, "reached");
  assert.equal(s.state().score, 12);
});

test("pause, interruption, stalled work and blockers respect user control", async t => {
  const s = session(t);
  await s.input("learn");
  s.command("pause");
  assert.equal(await s.check(), undefined);
  s.command("resume");
  assert.equal(s.sent[0].options.triggerTurn, true);
  assert.equal((await s.check()).continue, true);
  assert.equal(await s.check(), undefined);
  assert.equal(s.state().status, "paused");
  s.command("resume");
  await s.tool("blocked");
  assert.equal(s.state().status, "paused");
  s.command("resume");
  await s.check("error");
  assert.equal(s.state().status, "paused");
  s.command("resume");
  s.hooks.agent_settled({ aborted: true }, { hasUI: true, ui: { setStatus() {} } });
  assert.equal(s.state().status, "paused");
  await s.command("explain a concept");
  await s.tool("plan", { training: false });
  await s.tool("complete");
  await s.check();
  assert.equal(s.state().status, "reached");
});

test("opt-out only prefixes the first message", async t => {
  const s = session(t, false);
  assert.equal((await s.input("abc")).text, "Instructions\nabc");
  assert.equal(await s.input("follow-up"), undefined);
  assert.deepEqual(Object.keys(s.hooks), ["input"]);
});
