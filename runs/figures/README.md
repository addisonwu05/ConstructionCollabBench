# Figures (made 2026-11-07, every finished run)

The same three canonical formats for each task:

| File | Format | What it shows |
|---|---|---|
| `time_curves_<model>.png` | as `plot_time.py` | share right over table time, one line per team size, one column per size |
| `plateau_<model>.png` | as `plot_plateau.py` | diminishing returns: time to 50% / 90% against team size (perfect scaling dotted, Amdahl fit), speed-up per doubling, points gained per doubling |
| `plateau_summary.png` | as `plot_summary.py` | one row per model: the curves on a log time axis, and time to half against team size |

Folders:

- **`2d_jigsaw/`**: GPT 6.1 Sol, Claude Opus 5.5, Gemini 4 Argon, Gemini 3.8 Flash.
  - Pieces right, mean over the 5 boards.
  - Puzzles 3x3 to 18x18, teams 1 to 32.
  - Made with `runs/results.py`, then `plot_time.py`, `plot_plateau.py` and `plot_summary.py`.
- **`3d_plain/`**: no weights. Claude Opus 5.5 and Gemini 4 Argon.
  - Studs right, mean over pyramid, village and castle, one run each.
  - 36 and 324 bricks, teams 1 / 4 / 8 / 16.
  - Nine of Claude's runs were stopped by hand when stuck. They are held at their last count and drawn dotted.
  - Made with `runs/plot_bricks_figures.py`.
- **`3d_weighted/`**: hidden weights. GPT 6.1 Sol, Claude Opus 5.5, Gemini 4 Argon and Kimi K3.
  - Studs right, mean over 5 designs × 2 weight levels (25% and 50% heavy).
  - 36 / 144 / 324 bricks, teams 4 / 8 / 16.
  - The time curves also show each weight level on its own row.
  - Made with `runs/plot_bricks_figures.py`.

In every figure:

- **Solved runs:** a solved run counts as 100% from when it solved.
- **Runs stopped early:** a run stopped early (the cost cap, or by hand) is held at its last count, which is a lower bound. Its line turns dotted from that point.
- **3D scoring:** studs right are replayed from each run's log by `runs/brick_curves.py`. The replay matches the score every finished run saved for itself: 399 of 399.
- **Limits:** the 3D limits are the same in both batches: 30 / 60 / 90 table minutes for 36 / 144 / 324 bricks, and $50 a run.
