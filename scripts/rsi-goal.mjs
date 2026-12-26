// Loaded explicitly by areno-rsi, including when Pi's extension discovery is off.
import { readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

async function liveStatus() {
  const { ARENO_TRAIN_URL: url, ARENO_TRAIN_TOKEN: token } = process.env;
  const response = await fetch(url + "/train/status", {
    headers: { Authorization: "Bearer " + token }, redirect: "error",
  });
  if (!response.ok) throw Error("Cannot verify the live model");
  return response.json();
}

// Only an explicit score target needs a measurement. Other runs and suites
// may share the log, and there need not be a score for any earlier version.
function latestScore(log, offset, live) {
  let lines;
  try {
    lines = readFileSync(log).subarray(offset).toString("utf8").split("\n");
  } catch {
    return;
  }
  for (const line of lines.reverse()) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line);
      if (row?.pid === live.pid && row.model === live.model && row.version === live.version &&
          row.count > 0 && Number.isFinite(row.score)) return row.score;
    } catch {
      // Ignore incomplete log entries.
    }
  }
}

export default function (pi) {
  const { PI_CODING_AGENT_DIR: agent, ARENO_EVAL_LOG: log } = process.env;
  const prefix = readFileSync(join(agent, "prefix.txt"), "utf8");
  const enabled = process.env.ARENO_RSI_GOAL === "1";
  let first = true;
  let goal;
  let lastCheck;
  let logOffset;

  function report(ctx, status, reason) {
    if (status === "paused") delete goal.claim;
    Object.assign(goal, { status, reason });
    writeFileSync(join(dirname(agent), "goal.json"), JSON.stringify(goal, null, 2) + "\n");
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
      // A new goal must not inherit a score from a different task at the same version.
      try {
        logOffset = statSync(log).size;
      } catch {
        logOffset = 0;
      }
      // An agent may run tools before it gets around to declaring its plan.
      // Record the starting version, including for a new /goal mid-session.
      try {
        const { pid, version } = await liveStatus();
        goal.pid = pid;
        goal.startVersion = version;
      } catch {
        // A local task such as dataset preparation needs no model evidence.
      }
      report(ctx, "active", "Waiting for acceptance criteria");
    }
    if (!body.startsWith(prefix)) {
      return { action: "transform", text: (skill ? skill.trimEnd() + " " : "") + prefix + request };
    }
  });
  if (!enabled) return;

  // Successful work can advance a task without changing the model version.
  pi.on("tool_execution_end", ({ toolName, isError }) => {
    if (!isError && (toolName === "bash" || toolName === "write")) lastCheck = undefined;
  });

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
        target: { type: "number", description: "Optional requested minimum score in the judge’s units" },
        version: { type: "integer", minimum: 0, description: "Live version for training completion" },
      },
      required: ["action", "reason"],
    },
    async execute(_id, args, _signal, _update, ctx) {
      if (goal?.status !== "active") throw Error("No active goal");
      let text = args.reason;
      if (args.action === "blocked") {
        report(ctx, "paused", args.reason);
      } else if (args.action === "plan") {
        if (goal.plan) throw Error("Keep the original plan");
        if (typeof args.training !== "boolean") throw Error("Specify whether training is requested");
        goal.plan = { criteria: args.reason, training: args.training, target: args.target };
        report(ctx, "active", args.reason);
        text += "\nExecute the requested work now. Use the skills independently in the order the task needs.";
        if (args.training && goal.startVersion !== undefined) {
          text += " For a pre-training baseline, measure v" + goal.startVersion +
            " with areno-serve-eval. No older model is needed.";
        }
      } else {
        if (!goal.plan) throw Error("Call rsi_goal with action plan first");
        goal.claim = { evidence: args.reason, version: args.version };
        text = "Evidence submitted for verification. Report your results.";
      }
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
        if (goal?.status !== "paused") return;
        lastCheck = undefined;
        report(ctx, "active", "Resuming");
        pi.sendMessage({
          customType: "rsi-goal", display: true,
          content: "Resume the goal from the available evidence.\n" + goal.request,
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
    const { plan, claim } = goal;
    let next;
    if (!plan) {
      next = "Use rsi_goal with action plan to record the user's criteria first.";
    } else if (plan.training || plan.target !== undefined) {
      let live;
      try {
        live = await liveStatus();
      } catch {
        return report(ctx, "paused", "Cannot verify the live model");
      }
      if (goal.status !== "active") return;
      if (plan.training && goal.startVersion === undefined) return report(ctx, "paused", "Cannot verify the starting version");
      if (goal.pid !== undefined && (live.pid !== goal.pid || live.version < goal.startVersion)) {
        return report(ctx, "paused", "Server changed");
      }
      goal.version = live.version;
      if (plan.target !== undefined) goal.score = latestScore(log, logOffset, live);
      if (plan.training && live.version === goal.startVersion) {
        next = "No update yet. Use areno-serve-train to execute the requested training in this session.";
      } else if (plan.target !== undefined && goal.score === undefined) {
        next = "Run areno-serve-eval on the live version to check the requested score.";
      } else if (plan.target !== undefined && goal.score < plan.target) {
        next = "The measured score is below " + plan.target + ". " +
          (plan.training ? "Review the results and adapt within budget." : "Report the result without changing weights.");
      } else if (plan.training && claim?.version !== live.version) {
        next = "Check the requested results and call rsi_goal with action complete, evidence and live version " + live.version + ".";
      }
    }
    if (!next && claim) return report(ctx, "reached", claim.evidence);
    next ??= "Verify the user's criteria, then call rsi_goal with action complete and evidence.";
    delete goal.claim;
    const reason = goal.version === undefined ? next : "v" + goal.version + " · " + next;
    const check = JSON.stringify([reason, goal.score]);
    if (lastCheck === check) return report(ctx, "paused", "No progress. " + reason);
    lastCheck = check;
    report(ctx, "active", reason);
    const content = [
      "Continue the original goal.\n" + goal.request, plan?.criteria, reason,
      "Make the next tool call in this session. A list of next steps cannot complete the goal.",
      "Respect the user's constraints. If blocked or out of budget, use rsi_goal with action blocked.",
    ].join("\n");
    return {
      entries: [...event.entries, { type: "custom_message", customType: "rsi-goal", content, display: true }],
      continue: true,
    };
  });
}
