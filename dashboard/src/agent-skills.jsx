import React, { useId, useRef, useState } from "react";
import { goalCompletion, parseGoalCommand } from "./agent-goals";

export function AgentSkillLibrary({
  skills, loaded, shellAvailable, shellMode, onShell, onToggle, onRun, onInspect, onCreate, disabled,
}) {
  const [filter, setFilter] = useState("");
  const query = filter.trim().toLowerCase();
  const visible = skills.filter((skill) =>
    (skill.name + " " + skill.description).toLowerCase().includes(query),
  );
  return (
    <section className="panel agentSkillsPanel" aria-label="Skills">
      <div className="panelHeader">
        <div><h2>Skills</h2><p>{loaded.length} loaded in this chat</p></div>
        <button className="secondaryButton" onClick={onCreate} disabled={disabled}>New skill</button>
      </div>
      <label className="agentShellAccess">
        <span>Local shell</span>
        <select aria-label="Shell authorization mode" value={shellMode} disabled={!shellAvailable || disabled}
          onChange={(event) => onShell(event.target.value)}>
          {!shellAvailable && <option value="off">Unavailable</option>}
          <option value="ask">Ask before running</option>
          <option value="auto">Run without confirmation</option>
        </select>
      </label>
      <input className="agentSkillSearch" aria-label="Filter skills" placeholder="Filter skills"
        value={filter} onChange={(event) => setFilter(event.target.value)} />
      <ul className="agentSkillList">
        {visible.map((skill) => {
          const active = loaded.includes(skill.id);
          return (
            <li key={skill.id}>
              <div className="agentSkillTitle">
                <button className="agentSkillName" onClick={() => onInspect(skill.id)}>{skill.name}</button>
                <span>{skill.source === "repo" ? "Repository" : "Custom"}</span>
              </div>
              {skill.description && <p title={skill.description}>{skill.description}</p>}
              <div className="agentSkillActions">
                <button className="secondaryButton" disabled={disabled} aria-pressed={active}
                  onClick={() => onToggle(skill.id)}>{active ? "Unload" : "Load"}</button>
                <button className="secondaryButton" disabled={disabled} onClick={() => onRun(skill.id)}>Run</button>
              </div>
            </li>
          );
        })}
        {!visible.length && <li className="agentSkillEmpty">No matching skills.</li>}
      </ul>
    </section>
  );
}

function completionAt(value, caret, skills, running) {
  if (value.trimStart().startsWith("/")) {
    const command = goalCompletion(value, caret, running);
    if (command) return command;
  }
  if (running) return null;
  const before = value.slice(0, caret);
  const match = /(?:^|\s)(\$[a-zA-Z0-9/-]*)$/.exec(before);
  if (!match) return null;
  const token = match[1];
  const start = caret - token.length;
  const query = token.slice(1).toLowerCase();
  const items = skills.filter(({ id, name }) => id.includes(query) || name.includes(query));
  if (!items.length) return null;
  const remaining = /^[a-zA-Z0-9/-]*/.exec(value.slice(caret))[0].length;
  return { start, end: caret + remaining, items, slash: false };
}

export function AgentComposerInput({ value, onChange, onSubmit, onLoad, skills, placeholder, running }) {
  const [cursor, setCursor] = useState(null);
  const [highlighted, setHighlighted] = useState(0);
  const [dismissed, setDismissed] = useState(false);
  const input = useRef(null);
  const menu = useRef(null);
  const listId = useId();
  const completion = !dismissed ? completionAt(value, cursor ?? value.length, skills, running) : null;
  const selected = completion ? Math.min(highlighted, completion.items.length - 1) : 0;

  function choose(item) {
    const duplicate = !completion.slash && skills.some((skill) => skill.name === item.name && skill.id !== item.id);
    const token = completion.slash ? item.name : "$" + (duplicate ? item.id : item.name);
    const end = completion.end;
    const suffix = value.slice(end);
    const space = !/^\s/.test(suffix) && (!completion.slash || item.id === "/goal") ? " " : "";
    const caret = completion.start + token.length + space.length;
    if (!completion.slash) onLoad(item.id);
    onChange(value.slice(0, completion.start) + token + space + suffix);
    setCursor(caret);
    setDismissed(true);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(caret, caret);
    });
  }

  function keyDown(event) {
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    const goalAction = completion?.slash && event.key === "Enter" && parseGoalCommand(value)?.action;
    if (completion && !["stop", "resume", "edit"].includes(goalAction)) {
      if (event.key === "Escape") {
        event.preventDefault();
        setDismissed(true);
        return;
      }
      if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        const n = completion.items.length;
        const next = (selected + (event.key === "ArrowDown" ? 1 : -1) + n) % n;
        setHighlighted(next);
        menu.current?.children[next]?.scrollIntoView({ block: "nearest" });
        return;
      }
      if (event.key === "Tab" || (event.key === "Enter" && !event.shiftKey)) {
        event.preventDefault();
        choose(completion.items[selected]);
        return;
      }
    }
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      onSubmit();
    }
  }

  return (
    <div className="chatInputField agentComposerInput">
      {completion && (
        <ul className="agentCompletionMenu" id={listId} ref={menu} role="listbox"
          aria-label={completion.slash ? "Commands" : "Skills"}>
          {completion.items.map((item, i) => (
            <li key={item.id} id={listId + "-" + i} role="option" aria-selected={i === selected}
              onMouseDown={(event) => event.preventDefault()} onClick={() => choose(item)}>
              <strong>{completion.slash ? item.name : "$" + item.name}</strong>
              {item.description && <span>{item.description}</span>}
            </li>
          ))}
        </ul>
      )}
      <textarea ref={input} aria-label="Message the operations agent"
        aria-autocomplete="list" aria-controls={completion ? listId : undefined}
        aria-activedescendant={completion ? listId + "-" + selected : undefined}
        placeholder={placeholder} value={value}
        onBlur={() => setDismissed(true)}
        onSelect={(event) => setCursor(event.currentTarget.selectionStart)}
        onClick={() => { setDismissed(false); setHighlighted(0); }}
        onChange={(event) => {
          setCursor(event.target.selectionStart);
          setHighlighted(0);
          setDismissed(false);
          onChange(event.target.value);
        }}
        onKeyDown={keyDown} />
    </div>
  );
}
