const commands = [
  { id: "/goal", name: "/goal", description: "Set a goal for this chat." },
  { id: "/goal stop", name: "/goal stop", description: "Pause the current goal." },
  { id: "/goal resume", name: "/goal resume", description: "Continue the paused goal." },
  { id: "/goal edit", name: "/goal edit", description: "Edit the saved goal." },
];

export function goalCompletion(value, caret, running) {
  const match = /^(\s*)(\/[a-z]*(?:[ \t]+[a-z]*)?)$/i.exec(value.slice(0, caret));
  if (!match) return null;
  const query = match[2].toLowerCase().replace(/[ \t]+/g, " ");
  const items = commands.filter(({ name }) => name.startsWith(query) && (!running || name === "/goal stop"));
  if (!items.length) return null;
  const suffix = /^[a-z]*/i.exec(value.slice(caret))[0];
  return { start: match[1].length, end: caret + suffix.length, items, slash: true };
}

export function parseGoalCommand(prompt) {
  const match = /^\/goal(?:\s+([\s\S]*))?$/i.exec(prompt.trim());
  if (!match) return null;
  const text = match[1]?.trim() || "";
  switch (text.toLowerCase()) {
    case "": return { action: "draft" };
    case "stop": return { action: "stop" };
    case "resume": return { action: "resume" };
    case "edit": return { action: "edit" };
    default: {
      const edited = /^edit\s+([\s\S]+)$/i.exec(text);
      return edited ? { action: "edit", text: edited[1] } : { action: "set", text };
    }
  }
}
