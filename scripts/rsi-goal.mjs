// Loaded explicitly by areno-rsi, including when Pi's extension discovery is off.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

async function liveStatus() {
  const { ARENO_TRAIN_URL: url, ARENO_TRAIN_TOKEN: token } = process.env;
  const response = await fetch(url + "/train/status", {
    headers: { Authorization: "Bearer " + token }, redirect: "error",
  });
  if (!response.ok) throw Error("Cannot verify the live model");
  return response.json();
}

function readScores(path, live) {
  const scores = new Map();
  if (existsSync(path)) {
    let suite;
    for (const line of readFileSync(path, "utf8").split("\n")) {
      if (!line.trim()) continue;
      const row = JSON.parse(line);
      suite ??= row.suite;
      if (row.pid !== live.pid || row.model !== live.model || !suite || row.suite !== suite ||
          !Number.isInteger(row.version) || row.version < 0 || row.version > live.version ||
          !Number.isFinite(row.score) || row.score < 0 || row.score > 1 || !(row.count > 0)) {
        throw Error("Invalid evaluation or different server, model or held-out suite");
      }
      scores.set(row.version, row.score);
    }
  }
  for (let v = 0; v < live.version; v++) {
    if (!scores.has(v)) throw Error("Missing evaluation for earlier version v" + v);
  }
  return scores;
}

export default function (pi) {
  const { PI_CODING_AGENT_DIR: agent, ARENO_EVAL_LOG: log } = process.env;
  const prefix = readFileSync(join(agent, "prefix.txt"), "utf8");
  const enabled = process.env.ARENO_RSI_GOAL === "1";
  let first = true;
  let goal;
  let lastCheck;

  function report(ctx, status, reason) {
    if (status === "paused") delete goal.claim;
    Object.assign(goal, { status, reason });
    writeFileSync(join(dirname(log), "goal.json"), JSON.stringify(goal, null, 2) + "\n");
    const line = "RSI goal " + status + " · " + reason;
    if (ctx.hasUI) ctx.ui.setStatus("rsi-goal", line);
    else console.error(line);
  }

  pi.on("input", async ({ text }, ctx) => {
    if (!first) {
      if (goal?.status === "active") report(ctx, "paused", "New user input");
      return;
    }
    first = false;
    const skill = text.match(/^\/skill:\S+\s?/)?.[0] ?? "";
    const body = text.slice(skill.length);
    const request = body.startsWith(prefix) ? body.slice(prefix.length) : body;
    if (enabled) {
      goal = { request };
      lastCheck = undefined;
      // An agent may run tools before it gets around to declaring its plan.
      // Pin the baseline at user input, including for a new /goal mid-session.
      try {
        const { pid, version } = await liveStatus();
        goal.pid = pid;
        goal.startVersion = version;
      } catch {
        report(ctx, "paused", "Cannot reach the live server. Start a new goal when available.");
        return { action: "handled" };
      }
      report(ctx, "active", "Waiting for acceptance criteria");
    }
    if (!body.startsWith(prefix)) {
      return { action: "transform", text: (skill ? skill.trimEnd() + " " : "") + prefix + request };
    }
  });
  if (!enabled) return;

  // Pi interprets the user's request once. The extension never parses prose
  // or lets a later completion claim change the agreed criteria.
  pi.registerTool({
    name: "rsi_goal",
    label: "RSI goal",
    description: "Plan the user's goal once, submit evidence when complete, or report a blocker.",
    parameters: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["plan", "complete", "blocked"] },
        reason: { type: "string", minLength: 1, description: "Acceptance criteria, completion evidence or blocker" },
        training: { type: "boolean", description: "Required for plan. Does the request ask to train?" },
        target: { type: "number", minimum: 0, maximum: 1, description: "Optional minimum held-out score for plan" },
        version: { type: "integer", minimum: 0, description: "Evaluated version for training completion" },
      },
      required: ["action", "reason"],
    },
    async execute(_id, args, _signal, _update, ctx) {
      if (goal?.status !== "active") throw Error("No active goal");
      if (args.action === "blocked") {
        report(ctx, "paused", args.reason);
      } else if (args.action === "plan") {
        if (goal.plan) throw Error("Keep the original plan");
        if (typeof args.training !== "boolean") throw Error("Specify whether training is requested");
        goal.plan = { criteria: args.reason, training: args.training, target: args.target };
        report(ctx, "active", args.reason);
      } else {
        if (!goal.plan) throw Error("Call rsi_goal with action plan first");
        goal.claim = { evidence: args.reason, version: args.version };
      }
      const text = args.action === "complete" ? "Evidence submitted for verification. Report your results." : goal.reason;
      return { content: [{ type: "text", text }], details: {} };
    },
  });

  pi.registerCommand("goal", {
    description: "Show the RSI goal, pause or resume it, or start a new goal",
    handler(args, ctx) {
      const command = args.trim();
      if (!command || command === "status") {
        ctx.ui.notify(goal ? goal.request + "\n" + goal.status + " · " + goal.reason : "No RSI goal yet", "info");
      } else if (command === "pause") {
        if (goal?.status === "active") report(ctx, "paused", "Paused by user");
      } else if (!ctx.isIdle()) {
        ctx.ui.notify("Stop the current turn first", "warning");
      } else if (command === "resume") {
        if (goal?.status !== "paused" || goal.startVersion === undefined) return;
        lastCheck = undefined;
        report(ctx, "active", "Resuming");
        pi.sendMessage({
          customType: "rsi-goal", display: true,
          content: "Resume the goal. Check the live version and scores first.\n" + goal.request,
        }, { triggerTurn: true });
      } else {
        first = true;
        pi.sendUserMessage(command);
      }
    },
  });

  pi.on("agent_settled", ({ aborted }, ctx) => {
    if (aborted && goal?.status === "active") report(ctx, "paused", "Interrupted");
  });

  pi.on("agent_before_settle", async (event, ctx) => {
    if (goal?.status !== "active") return;
    if (event.outcome !== "completed") return report(ctx, "paused", "Turn failed or interrupted");
    let live, scores;
    try {
      live = await liveStatus();
      if (goal.status !== "active") return;
      if (live.pid !== goal.pid || live.version < goal.startVersion) throw Error("Server changed");
      scores = readScores(log, live);
    } catch {
      return report(ctx, "paused", "Cannot verify server or evaluation history");
    }
    const { version, checkpoint } = live;
    const { plan, claim } = goal;
    const baseline = scores.get(goal.startVersion);
    const score = scores.get(version);
    Object.assign(goal, { version, baseline, score });
    let next;
    if (!plan) {
      next = "Use rsi_goal with action plan to record the user's criteria first.";
    } else if (!plan.training && version !== goal.startVersion) {
      return report(ctx, "paused", "Weights changed during a non-training task");
    } else if ((plan.training || plan.target !== undefined) && score === undefined) {
      next = "Use areno-serve-eval on the current version. Prepare the dataset if needed. Do not train before evaluation succeeds.";
    } else if (plan.target !== undefined && score < plan.target) {
      next = "The measured score is below " + plan.target + ". Review weak categories and continue within the plan.";
    } else if (plan.training && version === goal.startVersion && plan.target === undefined) {
      next = "Only the baseline is available. Use areno-serve-train and evaluate the update.";
    } else if (plan.training && !checkpoint) {
      next = "Use areno-serve-save with --expected-version " + version + " and report the checkpoint.";
    } else if (!claim || (plan.training && claim.version !== version)) {
      next = "Verify all criteria, then call rsi_goal with action complete, evidence and the evaluated version.";
    } else {
      return report(ctx, "reached", claim.evidence);
    }
    delete goal.claim;
    const reason = "v" + version + " score " + (score ?? "missing") + " · " + next;
    const check = JSON.stringify([Boolean(plan), version, score, Boolean(checkpoint)]);
    if (lastCheck === check) return report(ctx, "paused", "No progress. " + reason);
    lastCheck = check;
    report(ctx, "active", reason);
    const content = [
      "Continue the original goal.\n" + goal.request, plan?.criteria, reason,
      "Respect the user's constraints. If blocked or out of budget, use rsi_goal with action blocked.",
    ].join("\n");
    return {
      entries: [...event.entries, { type: "custom_message", customType: "rsi-goal", content, display: true }],
      continue: true,
    };
  });
}
