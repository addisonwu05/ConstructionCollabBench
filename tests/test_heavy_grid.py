"""The weighted experiment's launcher, runs/heavy_grid.py: plans by default, resumes, and needs --go for anything real.
Only scripted crews run here: nothing can reach an API."""

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMALL = ["--models", "claude", "--designs", "castle", "--sizes", "36", "--levels", "25"]


def grid(*flags, check=True):
    return subprocess.run([sys.executable, str(ROOT / "runs" / "heavy_grid.py"), *flags], capture_output=True, text=True, check=check, cwd=ROOT)


def test_by_default_it_only_prints_the_plan(tmp_path):
    out = tmp_path / "heavy"
    text = grid("--out", str(out)).stdout
    assert "claude (claude-opus-5-5): 90 runs, 0 done, 90 to do; at most $4,500" in text and "argon (gemini-4-argon): 90 runs" in text
    assert "Nothing started" in text and "--heavy 25" in text and "--model claude-opus-5-5" in text
    assert "1800 s at 36 bricks" in text and "no call cap" in text, "every limit that can end a run is named"
    assert not out.exists(), "nothing was started or written"


def test_the_pilot_is_ten_runs_with_its_lower_cap(tmp_path):
    text = grid("--pilot", "--models", "argon", "--out", str(tmp_path / "x")).stdout
    assert "10 runs, 0 done, 10 to do; at most $150 at $15 a run" in text


def test_levels_can_include_no_weights(tmp_path):
    text = grid("--levels", "0,25,50", "--models", "claude", "--out", str(tmp_path / "x")).stdout
    assert "135 runs" in text


def test_real_runs_need_a_frozen_copy_and_scripted_ones_their_own_folder(tmp_path):
    r = grid("--go", "--code", str(tmp_path / "missing"), "--out", str(tmp_path / "x"), check=False)
    assert r.returncode and "--freeze first" in r.stderr
    r = grid("--scripted", check=False)
    assert r.returncode and "its own --out" in r.stderr
    assert grid("--models", "bogus", "--out", str(tmp_path / "x"), check=False).returncode


def test_freezing_copies_the_code_once(tmp_path):
    code = tmp_path / "frozen"
    assert "Froze the code" in grid("--freeze", "--code", str(code), "--out", str(tmp_path / "x")).stdout
    assert (code / "ccb" / "brickweights.py").exists() and (code / "run.py").exists() and (code / ".env").is_symlink()
    assert not list(code.rglob("__pycache__"))
    assert "stays as it is" in grid("--freeze", "--code", str(code), "--out", str(tmp_path / "x"), check=False).stderr


def test_scripted_runs_go_all_the_way_and_resume(tmp_path):
    out = str(tmp_path / "heavy")
    first = grid("--scripted", "--out", out, *SMALL, "--teams", "4").stdout
    assert "1 runs to do" in first and "complete" in first and "finished: 0 runs still missing" in first
    again = grid("--scripted", "--out", out, *SMALL, "--teams", "4").stdout
    assert "0 runs to do" in again, "a finished run is never repeated"
    more = grid("--scripted", "--out", out, *SMALL, "--teams", "4,8").stdout
    assert "1 runs to do" in more, "only what's missing"
    shown = grid("--status", "--out", out, *SMALL, "--teams", "4,8").stdout
    assert "claude: 2/2 done, 0 going, 0 not started" in shown and "of $5,000" in shown and "36 bricks, level 25, team  4: 1 done, 1 solved" in shown
    table = grid("--results", "--out", out, *SMALL, "--teams", "4,8").stdout
    assert "castle" not in table.splitlines()[0] and "results.csv" in table
    rows = list(csv.DictReader(open(f"{out}/results.csv")))
    assert {(r["design"], r["bricks"], r["level"], r["team"], r["complete"]) for r in rows} == {("castle", "36", "25", "4", "True"), ("castle", "36", "25", "8", "True")}
    assert all(int(r["help_calls"]) > 0 and int(r["crew_lifts"]) > 0 for r in rows)


def test_a_silent_team_and_an_impossible_one_run_too(tmp_path):
    """The pilot's two odd runs, on the plain path."""
    out = str(tmp_path / "heavy")
    text = grid("--scripted", "--pilot", "--models", "claude", "--max-agents", "20", "--out", out, check=False).stdout
    assert "10 runs to do" in text
    rows = list(csv.DictReader(open(f"{out}/results.csv"))) if "results.csv" in grid("--results", "--out", out, "--pilot", "--models", "claude").stdout else []
    assert len(rows) == 10
    pair = next(r for r in rows if r["team"] == "2")
    silent = next(r for r in rows if r["comms"] == "none")
    assert pair["complete"] == "False" and pair["stop"] == "time_limit", "two can't lift what takes three"
    assert silent["complete"] == "True" and int(silent["help_calls"]) > 0, "help needs no words"


def test_the_budget_is_a_hard_stop(tmp_path):
    out = str(tmp_path / "heavy")
    r = grid("--scripted", "--budget", "49", "--out", out, *SMALL, "--teams", "4", check=False)
    assert r.returncode == 1 and "NOT STARTING" in r.stdout and "would pass the $49 budget" in r.stdout and "1 held back by the budget" in r.stdout
    assert not (tmp_path / "heavy" / "claude").exists(), "nothing ran"


def test_flash_is_on_the_menu(tmp_path):
    text = grid("--models", "flash", "--out", str(tmp_path / "x")).stdout
    assert "flash (gemini-3.8-flash): 90 runs" in text and "$5,000 a model" in text


def test_kimi_goes_through_bedrock(tmp_path):
    text = grid("--models", "kimi", "--out", str(tmp_path / "x")).stdout
    assert "kimi (global.moonshotai.kimi-k3): 90 runs" in text and "--model global.moonshotai.kimi-k3" in text


def test_only_so_many_runs_go_at_once(tmp_path):
    out = str(tmp_path / "heavy")
    text = grid("--scripted", "--max-runs", "1", "--out", out, *SMALL, "--teams", "4,8").stdout
    assert "at most 1 runs" in text and "finished: 0 runs still missing" in text
    lines = [line.split(" ", 2)[2].split("Job(")[0] for line in text.splitlines() if " start " in line or " done " in line]
    assert lines == ["start ", "done  ", "start ", "done  "], "one after the other"
