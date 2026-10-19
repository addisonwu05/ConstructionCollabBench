"""Team files: what each agent is fed (prompt, tools, box, model, effort)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ccb.agents import ClaudeAgent
from ccb.prompts import prompt_for, tools_for
from ccb.puzzle import Puzzle
from ccb.team import load_team
from ccb.world import World

REPO = Path(__file__).resolve().parents[1]
PEOPLE = ["Ada", "Ben", "Cleo"]


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_yaml_team_with_defaults_and_prompt_files(tmp_path):
    write(tmp_path, "cleo.txt", "You are {name}, sitting with {others}. Puzzle {rows}x{cols} ({n}). Keep {braces} as is.\n---\n{default}")
    team = write(tmp_path, "team.yaml", """
defaults: {model: claude-sonnet-5-5, effort: high}
agents:
  - name: Ada
    append: "Lead the team, {name}."
  - name: Ben
    sees_box: false
    tools: [look_at_table, place, say, wait]
  - name: Cleo
    model: claude-haiku-5-5
    effort: low
    prompt_file: cleo.txt
""")
    ada, ben, cleo = load_team(team)
    assert (ada.model, ada.effort, ben.model, cleo.model, cleo.effort) == ("claude-sonnet-5-5", "high", "claude-sonnet-5-5", "claude-haiku-5-5", "low")
    w = World(Puzzle.generate("landscape", 3, 3, 40, seed=0), PEOPLE, no_box={"Ben"})
    a = prompt_for("Ada", w, ada.prompt, ada.append, ada.sees_box)
    assert a.endswith("Lead the team, Ada.") and "The picture on the box is in your first message" in a
    b = prompt_for("Ben", w, ben.prompt, ben.append, ben.sees_box)
    assert "You haven't seen the picture on the box" in b and "check against the picture" not in b and "at the box" not in b
    c = prompt_for("Cleo", w, cleo.prompt, cleo.append, cleo.sees_box)
    assert c.startswith("You are Cleo, sitting with Ada and Ben. Puzzle 3x3 (9). Keep {braces} as is.")
    assert "There are no turns" in c, "{default} pulls in the default prompt"
    assert [t["name"] for t in tools_for(w, "Ben", ben.tools, ben.sees_box)] == ["look_at_table", "place", "say", "wait"]
    assert "look_at_box" not in [t["name"] for t in tools_for(w, "Ben", None, False)]
    assert not w.act("Ben", "look_at_box", {}, 0.0)[0] and w.act("Ada", "look_at_box", {}, 0.0)[0]


def test_a_blind_agent_gets_no_box_picture():
    w = World(Puzzle.generate("landscape", 3, 3, 40, seed=0), PEOPLE, no_box={"Ben"})
    ben = ClaudeAgent("Ben", w, client=None, sees_box=False)
    ada = ClaudeAgent("Ada", w, client=None)
    assert ben.box_cover is None and ada.box_cover is not None


@pytest.mark.parametrize(
    "text,error",
    [
        ('agents: [{name: Ada, temprature: 1}]', "unknown setting"),
        ('agents: [{name: Ada}, {name: Ada}]', "unique"),
        ('agents: [{name: Ada, effort: extreme}]', "effort"),
        ('agents: []', "list of agents"),
        ('agents: [{model: claude-opus-5-5}]', "no name"),
    ],
)
def test_team_file_mistakes_fail_loudly(tmp_path, text, error):
    with pytest.raises(ValueError, match=error):
        load_team(write(tmp_path, "t.yaml", text))


def test_json_team_and_unknown_tools(tmp_path):
    (ada,) = load_team(write(tmp_path, "t.json", json.dumps([{"name": "Ada", "tools": ["place", "teleport"]}])))
    w = World(Puzzle.generate("landscape", 2, 2, 40, seed=0), ["Ada"])
    with pytest.raises(ValueError, match="teleport"):
        tools_for(w, "Ada", ada.tools)


def test_print_prompt_shows_what_each_agent_is_fed():
    out = subprocess.run(
        [sys.executable, "run.py", "--team", "teams/director_builders.yaml", "--rows", "3", "--cols", "3", "--print-prompt"],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert "Ben: claude-opus-5-5, effort medium, does NOT see the box" in out.stdout
    assert out.stdout.count("SYSTEM PROMPT:") == 3 and out.stdout.count("FIRST MESSAGE:") == 3


def test_parallel_runs_never_share_a_directory(tmp_path):
    sys.path.insert(0, str(REPO))
    from run import make_run_dir, parse_durations

    dirs = {make_run_dir(str(tmp_path), "x", 0) for _ in range(5)}
    assert len(dirs) == 5 and all(d.is_dir() for d in dirs)
    assert parse_durations(["take=1+0.5", "place=3"]) == {"take": (1.0, 0.5), "place": (3.0, None)}
    with pytest.raises(SystemExit):
        parse_durations(["teleport=1"])
