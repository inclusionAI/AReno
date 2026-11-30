import test from "node:test";
import assert from "node:assert/strict";
import { goalCompletion, parseGoalCommand } from "./agent-goals.js";

test("goal suggestions include subcommands and can stop a running response", () => {
  assert.deepEqual(goalCompletion("/", 1, false).items.map(({ name }) => name),
    ["/goal", "/goal stop", "/goal resume", "/goal edit"]);
  assert.deepEqual(goalCompletion("/goal ", 6, true).items.map(({ name }) => name), ["/goal stop"]);
  assert.equal(goalCompletion("/goal RE", 8, false).items[0].name, "/goal resume");
  assert.equal(goalCompletion("Run /goal", 9, false), null);
});

test("goal commands distinguish resume, stop, edit and a new objective", () => {
  assert.deepEqual(parseGoalCommand("/goal"), { action: "draft" });
  assert.deepEqual(parseGoalCommand(" /goal  STOP "), { action: "stop" });
  assert.deepEqual(parseGoalCommand("/goal resume"), { action: "resume" });
  assert.deepEqual(parseGoalCommand("/goal edit"), { action: "edit" });
  assert.deepEqual(parseGoalCommand("/goal edit stop"), { action: "edit", text: "stop" });
  assert.deepEqual(parseGoalCommand("/goal edit first\nsecond"), { action: "edit", text: "first\nsecond" });
  assert.deepEqual(parseGoalCommand("/goal stop the training job"), { action: "set", text: "stop the training job" });
  assert.equal(parseGoalCommand("/goals"), null);
});
