"""Who's at the table and what each of them is fed: a team file (YAML or JSON).

  defaults:                     # applies to everyone unless they override it
    model: claude-opus-5-5
    effort: medium
  agents:
    - name: Ada
      append: "You have the box; the others don't."   # added to the end of the default system prompt
    - name: Ben
      sees_box: false                                  # no box picture, no look_at_box
      tools: [look_at_table, look_at_puzzle, inspect, take, place, say, wait]
    - name: Cleo
      model: claude-haiku-5-5
      effort: low
      prompt_file: prompts/cleo.txt                    # replaces the default system prompt

Custom prompts (`prompt` or `prompt_file`) can use {name}, {others}, {rows}, {cols}, {n}, and {default}
(the default prompt, to wrap it rather than replace it). `python run.py --team FILE --print-prompt`
shows exactly what every agent would be fed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class AgentSpec:
    name: str
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    prompt: str | None = None  # replaces the default system prompt
    prompt_file: str | None = None  # same, read from a file (relative to the team file)
    append: str | None = None  # added to the end of the system prompt
    sees_box: bool = True  # the box picture in the first message, and look_at_box
    tools: list[str] | None = None  # only these tools (default: every tool the game allows)


KEYS = {f.name for f in fields(AgentSpec)}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def load_team(path: str | Path) -> list[AgentSpec]:
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if isinstance(data, list):
        data = {"agents": data}
    if not isinstance(data, dict) or not isinstance(data.get("agents"), list) or not data["agents"]:
        raise ValueError(f"{path}: expected a list of agents (under `agents:`)")
    defaults = data.get("defaults") or {}
    specs = []
    for i, raw in enumerate(data["agents"]):
        entry = {**defaults, **(raw if isinstance(raw, dict) else {"name": raw})}
        unknown = set(entry) - KEYS
        if unknown:
            raise ValueError(f"{path}: agent {i + 1} has unknown setting(s) {sorted(unknown)}; known: {sorted(KEYS)}")
        if not entry.get("name"):
            raise ValueError(f"{path}: agent {i + 1} has no name")
        if entry.get("prompt") and entry.get("prompt_file"):
            raise ValueError(f"{path}: {entry['name']} has both prompt and prompt_file")
        if entry.get("prompt_file"):
            entry["prompt"] = (path.parent / entry.pop("prompt_file")).read_text()
        if entry.get("effort", "medium") not in EFFORTS:
            raise ValueError(f"{path}: {entry['name']}: effort must be one of {EFFORTS}")
        specs.append(AgentSpec(**{k: v for k, v in entry.items() if k != "prompt_file"}))
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: agent names must be unique, got {names}")
    return specs
