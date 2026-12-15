"""Figures for the paper (paper/figs/*.pdf), following the lab figure guide: vector PDF, Arial at about caption size,
round ticks, sharp bars, faint dashed grids, tight crop. Curves are cached in runs/figures/paper_cache.pkl.

usage: python3 runs/paper_figs.py [fig1 fig2 ...]     (default: all)
"""
import csv, glob, json, os, pickle, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs"))
from key_numbers import jig_curve, brick_curve, reach, LIMIT2D, LIMIT3D, NAME, keep3d, DROP_DESIGNS  # noqa: E402

OUT = ROOT / "paper/figs"
CACHE = ROOT / "runs/figures/paper_cache.pkl"
TEXTW, COLW = 6.875, 3.25  # CVPR text and column widths (inches)
C = {"gpt": "#1b76d2", "claude": "#dc8969", "argon": "#483e8c", "flash": "#8c8c8c", "kimi": "#2e8b57"}
LABEL = {"gpt": "GPT 6.1 Sol", "claude": "Claude Opus 5.5", "argon": "Gemini 4 Argon", "flash": "Gemini 3.8 Flash", "kimi": "Kimi K3"}
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def grid(ax):
    """No grid lines in any figure (the user's rule)."""
    ax.grid(False)


TMP = Path("/private/tmp/claude-501/-Users-addisonwu-Desktop-ConstructionCollabBench/04d843fd-087b-4877-91ee-eee3e111922e/scratchpad/figs_tmp")


def save(fig, name, **kw):
    """Write to local scratch first, then copy into the paper (the Desktop is synced and writes can stall)."""
    import shutil
    OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    fig.savefig(TMP / f"{name}.pdf", bbox_inches=None if kw.get("fixed") else "tight", pad_inches=kw.get("pad", 0.02), dpi=kw.get("dpi", 300))
    plt.close(fig)
    shutil.copyfile(TMP / f"{name}.pdf", OUT / f"{name}.pdf")
    print("wrote", OUT / f"{name}.pdf")


def cache():
    """Curves for every run; 3D runs of dropped designs (the forest) are left out here, so every figure skips them."""
    d = _cache_all()
    d["bricks"] = [b for b in d["bricks"] if b["design"] not in DROP_DESIGNS]
    return d


def _cache_all():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in NAME]
    jobs = []
    for m in ("gpt", "claude", "argon", "kimi"):
        jobs += [("plain", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/plain/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
        jobs += [("weighted", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/heavy/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
    with Pool(6) as pool:
        jy = pool.map(jig_curve, rows, chunksize=8)
        bc = pool.map(brick_curve, jobs, chunksize=4)
    jig = defaultdict(list)
    for r, y in zip(rows, jy):
        jig[(NAME[r["model"]], int(r["size"]), int(r["agents"]))].append(y.astype(np.float32))
    for b, (t, _) in zip(bc, jobs):
        b["task"] = t
        b["y"] = b["y"].astype(np.float32)
    data = {"jig": dict(jig), "jig_rows": [{k: r[k] for k in ("model", "size", "agents", "board", "complete", "table_time_s")} for r in rows], "bricks": bc}
    CACHE.write_bytes(pickle.dumps(data))
    return data


# ---------------- Figure 1: the game ----------------
def _tiles_canvas(tiles, size, bg, seed=1, cols=4):
    """Brick tiles or puzzle pieces laid out loosely on a plain canvas."""
    W, H = size
    canvas = Image.new("RGBA", (W, H), bg + (255,))
    rng = np.random.default_rng(seed)
    rows = int(np.ceil(len(tiles) / cols))
    cw, ch = W / cols, H / rows
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        t = t.convert("RGBA")
        k = min(cw / t.width, ch / t.height) * 0.82
        t = t.resize((max(1, int(t.width * k)), max(1, int(t.height * k))), Image.LANCZOS)
        x = int(c * cw + (cw - t.width) / 2 + rng.uniform(-0.06, 0.06) * cw)
        y = int(r * ch + (ch - t.height) / 2 + rng.uniform(-0.06, 0.06) * ch)
        canvas.alpha_composite(t, (max(0, x), max(0, y)))
    return canvas.convert("RGB")


def fig1():
    sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
    from ccb.puzzle import Puzzle
    from ccb.bricks import Model
    from ccb.brickdraw import draw_scene, brick_tile, BACKGROUND
    bg = tuple(BACKGROUND[:3])
    # 2D: the landscape jigsaw at 36 pieces (6x6), a size the benchmark uses
    pz = Puzzle.generate("landscape", rows=6, cols=6, cell=220, seed=0, knobs="subtle")
    goal2 = pz.image.convert("RGB")
    rng = np.random.default_rng(3)
    ids = sorted(pz.pieces)
    pile_ids = list(rng.choice(ids, 12, replace=False))
    pile2 = _tiles_canvas([pz.piece_image(pid, int(rng.integers(4)), 1.0) for pid in pile_ids], (1200, 900), bg, cols=4)
    placed = {}
    for (r, c), pid in pz.home_piece.items():
        if r in (0, 5) or c == 0 or (r <= 2 and c <= 3):
            placed[(r, c)] = (pid, 0)
    build2 = pz.board_image(placed).convert("RGB")
    # 3D: the 144-brick castle
    B = ROOT / "runs/heavy/gpt/20261106-004306/runs/20261106-005113_bricks-heavy50-castle-144_s0"
    import json as _json
    m = Model.from_json(_json.loads((B / "model.json").read_text()))
    goal3 = draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, 1400)
    low = {b: p for b, p in m.poses.items() if p.z < 2}
    build3 = draw_scene(m.studs, m.bricks, low, m.colors, "front", m.layers, 1400)
    kinds, seen = [], set()
    for b in sorted(m.bricks, key=lambda b: (-m.bricks[b].w * m.bricks[b].l, b)):
        k = m.bricks[b]
        key = (k.w, k.l, k.color)
        if key not in seen:
            seen.add(key); kinds.append(brick_tile(k.w, k.l, m.colors[k.color] if isinstance(m.colors, dict) and k.color in m.colors else k.color, 40.0, (2, 6)))
        if len(kinds) == 12:
            break
    pile3 = _tiles_canvas(kinds, (1200, 900), bg, cols=4)

    fig = plt.figure(figsize=(TEXTW, 2.55))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.18], hspace=0.10, wspace=0.07, left=0.06, right=0.995, top=0.90, bottom=0.02)

    def show(cell, im):
        ax = fig.add_subplot(cell)
        ax.imshow(np.asarray(im), interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color("black")
        ax.set_aspect("auto")
        return ax

    def fit(im, aspect):
        """Pad an image to a common aspect ratio (w/h) on the background colour, centred."""
        im = im.convert("RGB")
        w, h = im.size
        if w / h > aspect:
            nh = int(w / aspect); out = Image.new("RGB", (w, nh), bg); out.paste(im, (0, (nh - h) // 2))
        else:
            nw = int(h * aspect); out = Image.new("RGB", (nw, h), bg); out.paste(im, ((nw - w) // 2, 0))
        return out

    A = 4 / 3
    for j, im in enumerate([goal2, pile2, build2]):
        show(gs[0, j], fit(im, A))
    for j, im in enumerate([goal3, pile3, build3]):
        show(gs[1, j], fit(im, A))
    for j, t in enumerate(["Box picture (the goal)", "On the table", "Build in progress"]):
        fig.text((gs[0, j].get_position(fig).x0 + gs[0, j].get_position(fig).x1) / 2, 0.925, t, ha="center", va="bottom", fontsize=8)
    for i, t in enumerate(["2D jigsaw", "3D bricks"]):
        pos = gs[i, 0].get_position(fig)
        fig.text(0.035, (pos.y0 + pos.y1) / 2, t, rotation=90, ha="center", va="center", fontsize=8)
    ax = fig.add_subplot(gs[:, 3])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color("black")
    ax.set_facecolor((bg[0] / 255, bg[1] / 255, bg[2] / 255))
    pos = gs[0, 3].get_position(fig)
    fig.text((pos.x0 + pos.x1) / 2, 0.925, "Weighted 3D: a team log", ha="center", va="bottom", fontsize=8)
    lines = [("0:35", "Eli", "Ada and Ben, help me\nfor a minute?"),
             ("0:37", "Jun", "help(Hana)"),
             ("0:37", "Eli", "place(brick 1): It won't\nbudge: brick 1 is too\nheavy for you alone."),
             ("0:39", "Mia", "fine with Hana placing.\nI'll stand by as a lifter."),
             ("0:40", "Pia", "let one person do the\nplacing at a time, layer by\nlayer (brown base first),\nand others stand by with\n'help' for heavy bricks")]
    y = 0.955
    for t, who, what in lines:
        ax.text(0.04, y, t, transform=ax.transAxes, fontsize=6.7, va="top", ha="left", color="#555555")
        ax.text(0.20, y, who, transform=ax.transAxes, fontsize=6.7, va="top", ha="left")
        ax.text(0.34, y, what, transform=ax.transAxes, fontsize=6.7, va="top", ha="left", linespacing=1.2)
        y -= 0.05 + 0.058 * (what.count("\n") + 1)
    save(fig, "fig1_game", dpi=600, pad=0.01)


# ---------------- Figure 2: headline scaling ----------------
def fig2():
    d = cache()
    jig = d["jig"]
    t50 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.5) for k, v in jig.items()}
    teams = [1, 2, 4, 8, 12, 16, 32]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.15), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})
    # (a) speedup over one agent, 144-piece jigsaw
    a1.plot([1, 32], [1, 32], ls=(0, (4, 3)), lw=0.9, color="black", label="Linear scaling")
    for m in ("gpt", "argon", "claude"):
        t1 = t50[(m, 12, 1)]
        ns = [n for n in teams if t50.get((m, 12, n))]
        a1.plot(ns, [t1 / t50[(m, 12, n)] for n in ns], marker="o", ms=3.2, lw=1.4, color=C[m], label=LABEL[m])
    a1.set_xscale("log", base=2); a1.set_yscale("log", base=2)
    a1.set_xticks(teams); a1.set_xticklabels([str(n) for n in teams])
    a1.set_yticks([1, 2, 4, 8, 16, 32]); a1.set_yticklabels(["1$\\times$", "2$\\times$", "4$\\times$", "8$\\times$", "16$\\times$", "32$\\times$"])
    a1.set_xlabel("Team size (agents)"); a1.set_ylabel("Speedup over one agent")
    a1.set_title("(a) Speedup to place half of a 144-piece jigsaw")
    grid(a1); a1.legend(frameon=False, loc="upper left", handlelength=1.8)
    # (b) speedup per doubling, all models and sizes 36 to 324
    dbl = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    pts = []
    for i, (x, y) in enumerate(dbl):
        vals = [(m, t50[(m, s, x)] / t50[(m, s, y)]) for m in ("gpt", "claude", "argon") for s in (6, 12, 18)
                if t50.get((m, s, x)) and t50.get((m, s, y))]
        pts.append(vals)
    med = [np.median([v for _, v in vals]) for vals in pts]
    xs = np.arange(len(dbl))
    a2.bar(xs, med, width=0.6, color="#483e8c", edgecolor="black", linewidth=0.5, zorder=2)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(pts):
        for m, v in vals:
            a2.scatter(i + rng.uniform(-0.18, 0.18), v, s=7, color="white", edgecolor=C[m], linewidth=0.8, zorder=3)
    for i, v in enumerate(med):
        a2.text(i, 0.86, f"{v:.2f}$\\times$", ha="center", va="bottom", fontsize=7, color="white")
    a2.axhline(2, ls=(0, (4, 3)), lw=0.9, color="black")
    a2.text(len(dbl) - 0.55, 2.03, "Perfect (2$\\times$)", ha="right", va="bottom", fontsize=7)
    a2.set_xticks(xs); a2.set_xticklabels([f"{x}$\\to${y}" for x, y in dbl])
    a2.set_ylim(0.8, 2.4); a2.set_yticks([1.0, 1.5, 2.0]); a2.set_yticklabels(["1.0$\\times$", "1.5$\\times$", "2.0$\\times$"])
    a2.set_xlabel("Doubling the team"); a2.set_ylabel("Speedup from doubling")
    a2.set_title("(b) Speedup per doubling, jigsaws of 36 to 324 pieces")
    grid(a2)
    save(fig, "fig2_scaling")


FIGS = {"fig1": fig1, "fig2": fig2}



# ---------------- Table 2: overall results ----------------
def table2():
    d = cache()
    rows = d["jig_rows"]
    side = {36: 6, 144: 12, 324: 18}
    out = []
    for m in ("gpt", "claude", "argon", "kimi"):
        cells = []
        for task in ("jigsaw", "plain", "weighted"):
            for s in (36, 144, 324):
                if task == "jigsaw":
                    rs = [r for r in rows if NAME[r["model"]] == m and int(r["size"]) == side[s] and r["agents"] in ("4", "8", "16")]
                    ys = [y for n in (4, 8, 16) for y in d["jig"].get((m, side[s], n), [])]
                    if not rs:
                        cells.append("--"); continue
                    sol = 100 * np.mean([r["complete"] == "True" for r in rs]); fin = 100 * np.mean([y[-1] for y in ys])
                else:
                    g = [b for b in d["bricks"] if b["task"] == task and b["model"] == m and b["size"] == s]
                    if not g:
                        cells.append("--"); continue
                    sol = 100 * np.mean([b["solved"] for b in g]); fin = 100 * np.mean([b["final"] for b in g])
                cells.append(f"{sol:.0f} / {fin:.0f}")
        out.append((m, cells))
    for m, cells in out:
        print(LABEL[m], "&", " & ".join(cells), "\\\\")


# ---------------- Figure 3: scaling and heavy bricks ----------------
def fig3():
    d = cache()
    jig, B = d["jig"], d["bricks"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 1.8), gridspec_kw={"wspace": 0.28})
    teams = [1, 2, 4, 8, 12, 16, 32]
    for m in ("gpt", "claude", "argon"):
        ns = [n for n in teams if (m, 18, n) in jig]
        a1.plot(ns, [100 * np.mean(jig[(m, 18, n)], axis=0)[-1] for n in ns], marker="o", ms=3, lw=1.3, color=C[m], label=LABEL[m])
    a1.set_xscale("log", base=2); a1.set_xticks([1, 2, 4, 8, 16, 32]); a1.set_xticklabels(["1", "2", "4", "8", "16", "32"]); a1.minorticks_off()
    a1.set_ylim(0, 100); a1.set_yticks([0, 25, 50, 75, 100])
    a1.set_xlabel("Team size (agents)"); a1.set_ylabel("Correct pieces at the end (%)")
    a1.set_title("(a) 324-piece puzzle"); grid(a1)
    a1.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=6.3, handlelength=1.3, borderaxespad=0.1, labelspacing=0.25)
    # (b) speedup over 4 agents at 8 and 16 agents, plain vs weighted: mean over designs (bold) and the range across
    #     designs (band); per design, the mean over sizes of T(4)/T(n) on the pooled GPT/Claude/Argon curves
    designs = [x for x in ("pyramid", "tower", "castle", "forest", "village") if x not in DROP_DESIGNS]
    T3 = [4, 8, 16]
    for task, col, lab in (("plain", "#1b76d2", "Plain"), ("weighted", "#dc8969", "Weighted")):
        per = []
        for dsg in designs:
            row = [1.0]
            for n in (8, 16):
                vals = []
                for size in (36, 144, 324):
                    t = [reach(np.mean([b["y"] for b in B if b["task"] == task and b["model"] in ("gpt", "claude", "argon") and b["design"] == dsg and b["size"] == size and b["team"] == k], axis=0), LIMIT3D[size], 0.5) for k in (4, n)]
                    if t[0] and t[1]:
                        vals.append(t[0] / t[1])
                row.append(float(np.mean(vals)))
            per.append(row)
        per = np.array(per)
        a2.plot(T3, per.mean(0), marker="o", ms=3.6, lw=1.8, color=col, label=lab)
        a2.text(16 * 1.06, per.mean(0)[-1], f"{per.mean(0)[-1]:.2f}$\\times$", va="center", ha="left", fontsize=7, color=col)
        print(task, "mean", per.mean(0).round(2), "min", per.min(0).round(2), "max", per.max(0).round(2))
    a2.set_xscale("log", base=2)
    a2.set_xticks(T3); a2.set_xticklabels(["4", "8", "16"]); a2.minorticks_off(); a2.set_xlim(3.6, 20)
    a2.set_yticks([1.0, 1.5, 2.0]); a2.set_yticklabels(["1$\\times$", "1.5$\\times$", "2$\\times$"]); a2.set_ylim(0.95, 2.1)
    a2.set_xlabel("Team size (agents)"); a2.set_ylabel("Speedup over 4 agents"); a2.set_title("(b) 3D structure speedup"); grid(a2)
    a2.legend(frameon=False, loc="upper left", fontsize=6.3, handlelength=1.4, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "fig3_scaling3d")


FIGS.update({"table2": table2, "fig3": fig3})


# ---------------- Figure 4: talk and model habits ----------------
TASKC = {"jigsaw": "#483e8c", "plain": "#1b76d2", "weighted": "#dc8969"}
TASKL = {"jigsaw": "Puzzles", "plain": "Plain 3D structures", "weighted": "Weighted 3D structures"}



def logo_ticks(ax, models, y=-0.09, size_in=0.13):
    """Model logos in place of x tick labels (runs/figures/logos/*.png; the Kimi icon is LobeHub's Kimi mark)."""
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    files = {"gpt": "openai", "claude": "claude", "argon": "gemini", "kimi": "kimi"}
    ax.set_xticks(range(len(models))); ax.set_xticklabels([""] * len(models)); ax.tick_params(axis="x", length=0)
    for i, m in enumerate(models):
        im = Image.open(ROOT / f"runs/figures/logos/{files[m]}.png").convert("RGBA")
        im.thumbnail((96, 96), Image.LANCZOS)
        bg = Image.new("RGBA", im.size, (255, 255, 255, 0)); bg.alpha_composite(im)
        zoom = size_in * ax.figure.dpi / max(im.size)
        ab = AnnotationBbox(OffsetImage(np.asarray(bg), zoom=zoom), (i, y), xycoords=("data", "axes fraction"), frameon=False, box_alignment=(0.5, 1.0))
        ax.add_artist(ab)


def fig4():
    import json as _json
    D = _json.loads((ROOT / "runs/behavior/page_data.json").read_text())
    rows = list(csv.DictReader(open(ROOT / "runs/behavior/games.csv")))
    wpm = {}
    for t in ("jigsaw", "plain", "weighted"):
        w = m_ = 0.0
        for r in rows:
            if r["task"] != t or r["model"] == "kimi":
                continue
            am = float(r["minutes"]) * int(r["team"])
            w += float(r["words_per_agent_min"]) * am; m_ += float(r["msgs_per_agent_min"]) * am
        wpm[t] = w / m_
    fig, axs = plt.subplots(2, 2, figsize=(TEXTW, 2.25), gridspec_kw={"wspace": 0.18, "hspace": 0.7})
    axs = axs.ravel()  # two rows: (a) words, (b) time helping / (c) notes, (d) questions answered
    a = axs[0]
    ts = ["jigsaw", "plain", "weighted"]
    a.bar(range(3), [wpm[t] for t in ts], 0.62, color=[TASKC[t] for t in ts], edgecolor="black", linewidth=0.5)
    for i, t in enumerate(ts):
        a.text(i, wpm[t] + 0.8, f"{wpm[t]:.0f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(range(3)); a.set_xticklabels(["Puzzles", "Plain 3D", "Weighted 3D"], fontsize=7)
    a.set_ylim(0, 40); a.set_yticks([0, 10, 20, 30, 40]); a.set_title("(a) Words per message", fontsize=8.5)
    a = axs[1]
    ms = ["gpt", "claude", "argon", "kimi"]
    v = [D["standby"][m] for m in ms]
    a.bar(range(4), v, 0.62, color="#5b5b5b", edgecolor="black", linewidth=0.5)
    for i, x in enumerate(v):
        a.text(i, x + 1, f"{x:.0f}", ha="center", va="bottom", fontsize=7)
    logo_ticks(a, ms, y=-0.1, size_in=0.15)
    a.set_ylim(0, 60); a.set_yticks([0, 20, 40, 60]); a.set_title("(b) Time helping (%)", fontsize=8.5)
    for a, key, title, ylim, ticks in ((axs[2], "notes", "(c) Notes per run", 14, [0, 5, 10]),
                                      (axs[3], "answered", "(d) Questions answered (%)", 100, [0, 50, 100])):
        w = 0.26
        for j, t in enumerate(ts):
            xs = [i + (j - 1) * w for i in range(4)]
            vals = [D[key][m][t] if D[key][m].get(t) is not None else np.nan for m in ms]
            a.bar(xs, vals, w, color=TASKC[t], edgecolor="black", linewidth=0.4, label=TASKL[t])
        logo_ticks(a, ms, y=-0.1, size_in=0.15)
        a.set_ylim(0, ylim); a.set_yticks(ticks); a.set_title(title, fontsize=8.5)
    h, l = axs[3].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.52, -0.02), ncol=3, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.6)
    save(fig, "fig4_behavior")


# ---------------- Figure 5: what teams say ----------------
def fig5():
    import textwrap
    boxes = [
        ("#e3eefa", "Stopping with time left", "Plain 3D, Claude Opus 5.5, 144 bricks, 16 agents; the run ended 69% correct",
         [("18:59", "Pia", "agreed, I compared the front view with the box too and see no visible difference. Call it done.")]),
        ("#efe9f6", "Several agents claiming the same work", "Plain 3D, Claude Opus 5.5, 324 bricks, 16 agents",
         [("4:27", "Mia", "Back wall now has 5 people claiming it. Oona is already fixing it, so: Oona only. Fay, Hana, Gus, Ned and I stay off.")]),
        ("#f8ebe5", "Stating the rule, then lifting alone again", "Weighted 3D, Gemini 4 Argon, 144 bricks, 4 agents",
         [("0:53", "Ben", "place(brick 4): too heavy for you alone"),
          ("1:19", "Ben", "Bricks over 4 studs (like 2 and 4) need two people!"),
          ("2:21", "Ben", "place(brick 4): too heavy for you alone")]),
        ("#e6f2ea", "Planning on the whiteboard", "Weighted 3D, Kimi K3, 324 bricks, 8 agents (note shortened)",
         [("29:48", "Dev", "FINAL spec (count-verified ...). Trunk 3x3 brown: lime 5 layers, red 4. Ada LIME B18:G23 -> D20; Ben RED Q18:V23 -> S20; ... Gus+Hana rove as lifters.")]),
    ]
    fig = plt.figure(figsize=(TEXTW, 1.95))
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.04, left=0.002, right=0.998, top=0.995, bottom=0.005)
    for k, (col, title, ctx, lines) in enumerate(boxes):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_facecolor(col)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color("black")
        ax.text(0.02, 0.93, title, fontsize=7.6, va="top", ha="left")
        ax.text(0.02, 0.76, ctx, fontsize=6.4, va="top", ha="left", color="#333333")
        y = 0.56
        for t, who, what in lines:
            wrapped = textwrap.fill(what, 60)
            ax.text(0.02, y, t, fontsize=6.6, va="top", ha="left", color="#333333")
            ax.text(0.10, y, who + ":", fontsize=6.6, va="top", ha="left")
            ax.text(0.17, y, wrapped, fontsize=6.6, va="top", ha="left", linespacing=1.2)
            y -= 0.13 * (wrapped.count("\n") + 1) + 0.04
    save(fig, "fig5_quotes", pad=0.01)


FIGS.update({"fig4": fig4, "fig5": fig5})


# ---------------- progress over time by team size (324-piece jigsaw) ----------------
def jig_pooled(d, sizes=(3, 6, 12, 18)):
    """Mean progress curve per model and team over all puzzle sizes (9 to 324 pieces), with time as a share of each
    size's limit (every curve is sampled on the same grid of fractions of its limit, so they average point by point)."""
    out = {}
    for m in ("gpt", "claude", "argon", "kimi"):
        for n in (1, 2, 4, 8, 16, 32):
            if all((m, s, n) in d["jig"] for s in sizes):
                out[(m, n)] = np.mean([np.mean(d["jig"][(m, s, n)], axis=0) for s in sizes], axis=0)
    return out


def fig_progress():
    """Progress on jigsaws: mean correctness over time by team size for each model (all four), averaged over puzzle
    sizes. Same four-panel layout as fig_jig_by_size, which sits under it in the paper."""
    P = jig_pooled(cache())
    teams = [1, 2, 4, 8, 16, 32]
    ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
    models = ("gpt", "claude", "argon", "kimi")
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 1.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.38, top=0.86, wspace=0.12)  # same panels as fig_jig_by_size
    for a, m in zip(axs, models):
        for n, col in zip(teams, ramp):
            if (m, n) in P:
                y = 100 * P[(m, n)]
                a.plot(np.linspace(0, 100, len(y)), y, color=col, lw=1.4, label=f"{n}")
        a.set_title(LABEL[m]); a.set_xlim(0, 100); a.set_xticks([0, 25, 50, 75, 100]); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
    fig.text(0.53, 0.2, "Time (% of the limit)", ha="center", fontsize=8)  # one shared x label, as in fig_jig_by_size
    axs[0].set_ylabel("Correct pieces (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, [f"{x} agent" if x == "1" else f"{x} agents" for x in l], loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=6, frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.4)
    save(fig, "fig_progress", fixed=True)
    print("final % by team:", {m: [round(100 * float(P[(m, n)][-1])) for n in teams if (m, n) in P] for m in models})

# ---------------- crowding on the jigsaw ----------------
def fig_crowding():
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in ("gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon")]
    teams = [1, 2, 4, 8, 16, 32]
    stats = {}
    for size in (12, 18):
        for n in teams:
            g = [r for r in rows if int(r["size"]) == size and int(r["agents"]) == n]
            placed = fails = am = 0.0
            for r in g:
                sm = json.load(open(ROOT / r["dir"] / "summary.json"))
                t = sm["team"]
                placed += t.get("pieces_placed", 0); fails += sum(v for k, v in t.items() if k.startswith("failed_"))
                am += float(sm["time_s"]) / 60 * n
            stats[(size, n)] = (placed / am, fails / max(1, placed))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 1.75), gridspec_kw={"wspace": 0.25})
    for size, col, lab in ((12, "#1b76d2", "144 pieces"), (18, "#483e8c", "324 pieces")):
        a1.plot(teams, [stats[(size, n)][0] for n in teams], marker="o", ms=2.8, lw=1.3, color=col, label=lab)
        a2.plot(teams, [stats[(size, n)][1] for n in teams], marker="o", ms=2.8, lw=1.3, color=col, label=lab)
    for a in (a1, a2):
        a.set_xscale("log", base=2); a.set_xticks(teams); a.set_xticklabels([str(n) for n in teams]); a.minorticks_off(); a.set_xlabel("Team size")
    a1.set_ylim(0, 2.0); a1.set_yticks([0, 1, 2]); a1.set_title("(a) Pieces placed per agent per minute", fontsize=8)
    a2.set_ylim(0, 16); a2.set_yticks([0, 5, 10, 15]); a2.set_title("(b) Failed attempts per placed piece", fontsize=8)
    a1.legend(frameon=False, fontsize=6.2, loc="upper right", handlelength=1.2)
    save(fig, "fig_crowding")
    print({k: (round(v[0], 2), round(v[1], 1)) for k, v in stats.items()})


# ---------------- the cost of heavy bricks ----------------
def fig_weights():
    """How much heavy bricks slow teams down: for each matched build (same model, design, size and team), the time to reach
    50% correctness with heavy bricks divided by the time without, split into 25% and 50% heavy bricks; bars are
    medians over matched builds, by team size (a) and by build size (b). 1x (dashed) = no slowdown."""
    d = cache()
    B = [b for b in d["bricks"] if b["model"] in ("gpt", "claude", "argon")]
    plain = {(b["model"], b["design"], b["size"], b["team"]): reach(b["y"], LIMIT3D[b["size"]], 0.5) for b in B if b["task"] == "plain"}
    pairs = []
    for b in B:
        if b["task"] != "weighted":
            continue
        tp = plain.get((b["model"], b["design"], b["size"], b["team"])); tw = reach(b["y"], LIMIT3D[b["size"]], 0.5)
        if tp and tw:
            pairs.append((b["level"], b["size"], b["team"], tw / tp))
    med = lambda sel: float(np.median([r for L, s_, t, r in pairs if sel(L, s_, t)]))
    levels = ((25, "#e8a080", "25% heavy bricks"), (50, "#b5482a", "50% heavy bricks"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 1.4), gridspec_kw={"wspace": 0.18})
    for a, groups, key, title, xlab in ((a1, (4, 8, 16), 2, "(a) By team size", "Team size (agents)"),
                                        (a2, (36, 144, 324), 1, "(b) By build size", "Build size (bricks)")):
        xs = np.arange(3)
        for L, col, lab in levels:
            v = [med(lambda L_, s_, t, g=g: L_ == L and (t if key == 2 else s_) == g) for g in groups]
            a.plot(xs, v, marker="o", ms=5, lw=1.8, color=col, label=lab, zorder=3)
            for x, y in zip(xs, v):  # 50% labels above the dots, 25% labels below
                a.text(x, y + 0.06 if L == 50 else y - 0.06, f"{y:.1f}$\\times$", ha="center", va="bottom" if L == 50 else "top", fontsize=7, color=col)
        a.set_xticks(xs); a.set_xticklabels([str(g) for g in groups]); a.set_xlim(-0.3, 2.45)
        a.set_ylim(0.7, 2.1); a.set_yticks([1, 1.5, 2]); a.set_yticklabels(["1$\\times$", "1.5$\\times$", "2$\\times$"])
        a.set_title(title, fontsize=8.5); a.set_xlabel(xlab)
    a1.set_ylabel("Time to 50% correct,\nvs. no heavy bricks", fontsize=7.5)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.52, -0.1), ncol=2, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.6)
    save(fig, "fig_weights")
    for L in (25, 50):
        print(L, "by team", [round(med(lambda L_, s_, t, n=n: L_ == L and t == n), 2) for n in (4, 8, 16)],
              "by size", [round(med(lambda L_, s_, t, z=z: L_ == L and s_ == z), 2) for z in (36, 144, 324)])


FIGS.update({"fig_progress": fig_progress, "fig_crowding": fig_crowding, "fig_weights": fig_weights})


# ---------------- gallery of designs and pictures ----------------
def fig_gallery():
    """Top: the five jigsaw pictures. Bottom: the 3D designs at 324 bricks (four: the forest is left out), centred
    under the pictures."""
    sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
    from ccb.bricks import Model
    from ccb.brickdraw import draw_scene, BACKGROUND
    from ccb.images import make_image
    bg = np.array(BACKGROUND[:3])

    def white(im):
        a = np.asarray(im.convert("RGB")).astype(int)
        a[np.abs(a - bg).sum(axis=2) <= 10] = 255
        im = Image.fromarray(a.astype(np.uint8))
        arr = np.asarray(im)
        ys, xs = np.where((arr < 250).any(axis=2))
        return im.crop((xs.min() - 8, ys.min() - 8, xs.max() + 8, ys.max() + 8))

    def pad(im, aspect):
        w, h = im.size
        if w / h > aspect:
            nh = int(w / aspect); out = Image.new("RGB", (w, nh), (255, 255, 255)); out.paste(im, (0, nh - h))
        else:
            nw = int(h * aspect); out = Image.new("RGB", (nw, h), (255, 255, 255)); out.paste(im, ((nw - w) // 2, 0))
        return out

    pics = [("landscape", "Landscape"), ("abstract", "Abstract"), ("tokyo", "City photo"), ("camo", "Camouflage"), ("splats", "Splats")]  # most to least colour autocorrelation (runs/image_difficulty.py): easiest to hardest
    pimgs = [make_image(src, 800, 800, 0).convert("RGB") for src, _ in pics]
    designs = [x for x in ("village", "castle", "pyramid", "tower") if x not in DROP_DESIGNS]  # most to least parallelizable (perimeter per layer)
    rend = []
    from PIL import ImageDraw
    text = ImageDraw.ImageDraw.text
    ImageDraw.ImageDraw.text = lambda self, *a, **k: None  # no plate letters, numbers or "front" in the figure
    try:
        for dsg in designs:
            run = next(ROOT.glob(f"runs/plain/gpt/*/runs/*bricks-{dsg}-324_s0*"))
            m = Model.from_json(json.loads((Path(os.path.realpath(run)) / "model.json").read_text()))
            rend.append(pad(white(draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, 1200)), 1.25))
    finally:
        ImageDraw.ImageDraw.text = text
    fig = plt.figure(figsize=(TEXTW, 3.05))
    rows = (  # the four designs span the same width as the five pictures, so they are drawn larger
        (fig.add_gridspec(1, len(pics), wspace=0.10, left=0.0, right=1.0, top=0.99, bottom=0.555), pimgs, [n for _, n in pics], True),
        (fig.add_gridspec(1, len(designs), wspace=0.04, left=0.0, right=1.0, top=0.495, bottom=0.05), rend, [d.capitalize() for d in designs], False))
    for gs, ims, names, border in rows:
        for k, (im, name) in enumerate(zip(ims, names)):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(np.asarray(im), interpolation="lanczos")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(border); sp.set_linewidth(0.6); sp.set_color("black")
            ax.text(0.5, -0.04, name, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    save(fig, "fig_gallery", dpi=600, pad=0.01)


# ---------------- time to half by team size, per jigsaw size ----------------
def fig_time_by_size():
    """Time to reach 50% correctness by team size, one panel per model like the progress figure above it, from the
    size-averaged jigsaw curves (time as a share of the limit); dashed line: linear scaling from one agent."""
    P = jig_pooled(cache())
    teams = [1, 2, 4, 8, 16, 32]
    fig, axs = plt.subplots(1, 3, figsize=(TEXTW, 1.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.38, top=0.86, wspace=0.12)  # same panels as fig_progress
    for a, m in zip(axs, ("gpt", "claude", "argon")):
        pts = []
        for n in teams:
            if (m, n) in P:
                y = P[(m, n)]; i = int(np.argmax(y >= 0.5))
                if y[i] >= 0.5:
                    pts.append((n, 100 * i / (len(y) - 1)))
        n0, t0 = pts[0]
        a.plot([n0, 32], [t0, t0 * n0 / 32], ls=(0, (3, 3)), lw=0.9, color="black", label="Linear scaling")
        a.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1.5, color=C[m], label="Measured")
        a.set_xscale("log", base=2); a.set_yscale("log")
        a.set_xticks(teams); a.set_xticklabels([str(n) for n in teams]); a.minorticks_off()
        a.set_title(LABEL[m])
    axs[0].set_yticks([1, 3, 10, 30, 100]); axs[0].set_yticklabels(["1", "3", "10", "30", "100"]); axs[0].set_ylim(1.0, 110)
    axs[1].set_xlabel("Team size (agents)")  # one shared x label, under the middle panel
    axs[0].set_ylabel("Time to 50% (% of limit)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#333333", marker="o", ms=3, lw=1.5), Line2D([], [], color="black", ls=(0, (3, 3)), lw=0.9)]
    fig.legend(handles, ["Measured", "Linear scaling"], loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=2, frameon=False, fontsize=6.6, handlelength=1.8, columnspacing=1.6)
    save(fig, "fig_time_by_size", fixed=True)


FIGS.update({"fig_gallery": fig_gallery, "fig_time_by_size": fig_time_by_size})


# ---------------- appendix: progress curves for every setting ----------------
RAMP = {1: "#c6dbef", 2: "#9ecae1", 4: "#6baed6", 8: "#3182bd", 12: "#2171b5", 16: "#08519c", 32: "#08306b"}


def fig_app_jigsaw():
    d = cache()
    jig = d["jig"]
    models = ["gpt", "claude", "argon"]
    sizes = [(3, "9 pieces"), (6, "36 pieces"), (12, "144 pieces"), (18, "324 pieces")]
    fig, axs = plt.subplots(3, 4, figsize=(TEXTW, 4.3), sharey=True, gridspec_kw={"hspace": 0.35, "wspace": 0.18})
    for i, m in enumerate(models):
        for j, (size, lab) in enumerate(sizes):
            a = axs[i, j]
            T = LIMIT2D[size] / 60
            for n in (1, 2, 4, 8, 12, 16, 32):
                if (m, size, n) in jig:
                    y = 100 * np.mean(jig[(m, size, n)], axis=0)
                    a.plot(np.linspace(0, T, len(y)), y, color=RAMP[n], lw=1.1, label=str(n))
            a.set_xlim(0, T); a.set_ylim(0, 102); a.set_yticks([0, 50, 100])
            a.set_xticks([0, T / 2, T]); a.set_xticklabels([f"{0}", f"{T / 2:.0f}", f"{T:.0f}"])
            if i == 0:
                a.set_title(lab, fontsize=8)
            if i == len(models) - 1:
                a.set_xlabel("Time (minutes)", fontsize=7)
            if j == 0:
                a.set_ylabel(f"{LABEL[m]}\nCorrect (%)", fontsize=7)
    axs[0, 3].legend(title="Agents", frameon=False, fontsize=6.2, title_fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.2, labelspacing=0.2)
    save(fig, "app_jigsaw")


def fig_app_3d():
    d = cache()
    B = d["bricks"]
    models = ["gpt", "claude", "argon", "kimi"]
    cols = [(t, s) for t in ("plain", "weighted") for s in (36, 144, 324)]
    fig, axs = plt.subplots(4, 6, figsize=(TEXTW, 5.0), sharey=True, gridspec_kw={"hspace": 0.35, "wspace": 0.22})
    for i, m in enumerate(models):
        for j, (task, size) in enumerate(cols):
            a = axs[i, j]
            T = LIMIT3D[size] / 60
            for n in (4, 8, 16):
                g = [b["y"] for b in B if b["model"] == m and b["task"] == task and b["size"] == size and b["team"] == n]
                if g:
                    y = 100 * np.mean(g, axis=0)
                    a.plot(np.linspace(0, T, len(y)), y, color=RAMP[n], lw=1.1, label=str(n))
            a.set_xlim(0, T); a.set_ylim(0, 102); a.set_yticks([0, 50, 100])
            a.set_xticks([T / 2, T]); a.set_xticklabels([f"{T / 2:.0f}", f"{T:.0f}"])
            if i == 0:
                a.set_title(f"{'Plain' if task == 'plain' else 'Weighted'}, {size}", fontsize=7.5)
            if i == 3:
                a.set_xlabel("Minutes", fontsize=7)
            if j == 0:
                a.set_ylabel(f"{LABEL[m]}\nCorrect (%)", fontsize=6.8)
    axs[0, 5].legend(title="Agents", frameon=False, fontsize=6.2, title_fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.05), handlelength=1.2, labelspacing=0.2)
    save(fig, "app_3d")


FIGS.update({"app_jigsaw": fig_app_jigsaw, "app_3d": fig_app_3d})


# ---------------- what unsolved runs leave behind ----------------
def fig_endstate(h=1.35):
    """Shares of the target that are correct, wrong or empty when an unsolved run ends (from findings_extra.py,
    section 2 of runs/figures/findings_extra.txt), plus the share of pieces or bricks never placed."""
    import re
    txt = (ROOT / "runs/figures/findings_extra.txt").read_text()
    f = lambda pat: float(re.search(pat, txt).group(1))
    rows = []
    for task in ("plain", "weighted"):
        line = re.search(rf"3D {task}, GPT\+Claude\+Argon.*", txt).group(0)
        g = lambda k: float(re.search(k + r" ([\d.]+)%", line).group(1))
        rows.append((("Plain structures" if task == "plain" else "Weighted structures"), g("studs right"), g("filled with the wrong colour"), g("left empty"), g("bricks never placed")))
    line = re.search(r"2D jigsaw, GPT\+Claude\+Argon.*", txt).group(0)
    g = lambda k: float(re.search(k + r" ([\d.]+)%", line).group(1))
    rows.insert(0, ("Puzzles", g("pieces right"), g("placed in the wrong cell") + g("right cell but turned wrong"), g("not placed"), g("not placed")))
    fig, ax = plt.subplots(figsize=(COLW, h))
    ys = np.arange(len(rows))[::-1]
    segs = (("Correct", "#1b76d2", "white"), ("Wrong place or color", "#C44E52", "white"), ("Empty", "white", "black"))
    for y, (lab, right, wrong, empty, never) in zip(ys, rows):
        left = 0
        for (name, col, tc), v in zip(segs, (right, wrong, empty)):
            ax.barh(y, v, left=left, height=0.6, color=col, edgecolor="black", linewidth=0.5, label=name if y == ys[0] else None)
            if v >= 9:
                ax.text(left + v / 2, y, f"{int(v + 0.5)}%", ha="center", va="center", fontsize=7, color=tc)
            left += v
        ax.text(115, y, f"{int(never + 0.5)}%", ha="center", va="center", fontsize=7.5)
    ax.text(115, ys[0] + 0.45, "Never\nplaced", ha="center", va="bottom", fontsize=7)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Share of the target at the end of unsolved runs")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=7, handlelength=1.1, columnspacing=1.0, borderaxespad=0.2)
    ax.set_clip_on(False)
    save(fig, "fig_endstate")
    print(rows)


FIGS["fig_endstate"] = fig_endstate


# ---------------- what makes a build hard: puzzles and structures ----------------
def fig_difficulty():
    """(a) Puzzles: final correctness at 144 and 324 pieces (GPT, Claude, Argon pooled) against spatial colour
    autocorrelation (Moran's I of piece mean colours; runs/image_difficulty.py). (b) Structures: speedup from 4 to 16
    agents in plain structures against perimeter per layer (runs/design_parallelism.py). Models pooled."""
    imd = json.loads((ROOT / "runs/figures/image_difficulty.json").read_text())
    par = json.loads((ROOT / "runs/figures/design_parallelism.json").read_text())
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in ("gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon") and int(r["size"]) in (12, 18)]
    pics = [("landscape", "Landscape"), ("abstract", "Abstract"), ("tokyo", "City photo"), ("camo", "Camouflage"), ("splats", "Splats")]
    px = [np.mean([imd[f"{k}|{n}"]["moran"] for n in (12, 18)]) for k, _ in pics]
    py = [100 * np.mean([float(r["pieces_correct"]) / float(r["pieces_total"]) for r in rows if r["board"] == k]) for k, _ in pics]
    d = cache()
    B = [b for b in d["bricks"] if b["model"] in ("gpt", "claude", "argon") and b["task"] == "plain"]
    designs = ["tower", "pyramid", "castle", "village"]
    sx, sy = [], []
    for dsg in designs:
        v = []
        for size in (36, 144, 324):
            t = [reach(np.mean([b["y"] for b in B if b["design"] == dsg and b["size"] == size and b["team"] == n], axis=0), LIMIT3D[size], 0.5) for n in (4, 16)]
            if t[0] and t[1]:
                v.append(t[0] / t[1])
        sx.append(np.mean([par[f"{dsg}|{size}"]["workface"] for size in (36, 144, 324)])); sy.append(float(np.mean(v)))
    # (b) small puzzles (9 and 36 pieces), which teams nearly always solve: time to solve relative to the average picture
    #     for the same model, size and team (unsolved runs at the time limit), median over those cells
    allr = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in ("gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon") and int(r["size"]) in (3, 6)]
    cells = {}
    for r in allr:
        t = float(r["time_to_solve_s"]) if r["complete"] == "True" else LIMIT2D[int(r["size"])]
        cells.setdefault((r["model"], r["size"], r["agents"]), {})[r["board"]] = t
    ty = [float(np.median([c[k] / np.mean(list(c.values())) for c in cells.values() if len(c) == 5])) for k, _ in pics]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 1.5), gridspec_kw={"wspace": 0.28})
    a3 = None
    for a, xs, ys, names, col in ((a1, px, py, [n for _, n in pics], "#483e8c"), (a2, sx, sy, [d_.capitalize() for d_ in designs], "#1b76d2")):
        k, c0 = np.polyfit(xs, ys, 1)
        xr = np.linspace(min(xs), max(xs), 50)
        a.plot(xr, k * xr + c0, ls=(0, (3, 3)), lw=0.8, color="#777777", zorder=1)
        a.scatter(xs, ys, s=26, color=col, zorder=3)
        for x, y, nm in zip(xs, ys, names):
            left = nm == "Abstract" or (a is a3 and nm == "City photo")  # keep labels clear of nearby points
            if a is a1 and nm == "Splats":  # right next to camouflage: label above the dot
                a.annotate(nm, (x, y), xytext=(-2, 5), textcoords="offset points", fontsize=7, ha="left", va="bottom")
                continue
            a.annotate(nm, (x, y), xytext=(-5 if left else 5, -2), textcoords="offset points", fontsize=7, ha="right" if left else "left", va="top")
        r = np.corrcoef(xs, ys)[0, 1]
        print(names, [round(x, 2) for x in xs], [round(y, 2) for y in ys], "r", round(r, 2))
    a1.set_xlabel("Spatial color autocorrelation"); a1.set_ylabel("Correct pieces (%)"); a1.set_title("(a) Puzzles")
    a1.set_xlim(0.38, 0.95); a1.set_ylim(40, 100)
    a2.set_xlabel("Perimeter per layer"); a2.set_ylabel("Speedup"); a2.set_title("(b) 3D structures")
    a2.set_xlim(18, 95); a2.set_ylim(0.5, 1.8); a2.set_yticks([0.5, 1.0, 1.5]); a2.set_yticklabels(["0.5$\\times$", "1$\\times$", "1.5$\\times$"])
    save(fig, "fig_difficulty")


FIGS["fig_difficulty"] = fig_difficulty


# ---------------- supplement: structure progress over time, plain vs weighted ----------------
def fig_progress3d():
    """Mean share of correct studs over the time limit, plain vs weighted structures (GPT, Claude, Argon; all sizes and
    teams). Formerly panel (c) of the main-text structure scaling figure."""
    B = cache()["bricks"]
    fig, a3 = plt.subplots(figsize=(COLW, 1.9))
    # (c) progress over the time limit, plain vs weighted (GPT+Claude+Argon, all sizes and teams)
    for task, col, lab in (("plain", "#1b76d2", "Plain"), ("weighted", "#dc8969", "Weighted")):
        g = [b["y"] for b in B if b["task"] == task and b["model"] in ("gpt", "claude", "argon")]
        y = 100 * np.mean(g, axis=0)
        a3.plot(np.linspace(0, 100, len(y)), y, color=col, lw=1.5, label=lab)
    a3.set_xlim(0, 100); a3.set_ylim(0, 100); a3.set_xticks([0, 25, 50, 75, 100]); a3.set_yticks([0, 25, 50, 75, 100])
    a3.set_xlabel("Time (% of the limit)"); a3.set_ylabel("Correct studs (%)")
    grid(a3)
    a3.legend(frameon=False, loc="lower right", fontsize=6.5, handlelength=1.4)
    save(fig, "app_progress3d")


FIGS["app_progress3d"] = fig_progress3d


# ---------------- repeated solo lifts of known-heavy bricks ----------------
def fig_retries():
    """Failed heavy lifts that were an agent trying alone again on a brick kind it had already failed to lift alone,
    after seeing that failure (runs/behavior_page_data.py, retry_split["same_after"]; weighted structures, forest
    excluded). Shares are of all failed heavy lifts of each model."""
    D = json.loads((ROOT / "runs/behavior/page_data.json").read_text())["retry_split"]
    ms = ["gpt", "claude", "argon", "kimi"]
    same = [100 * D[m]["same_after"] / D[m]["fails"] for m in ms]
    fig, a = plt.subplots(figsize=(COLW, 1.35))
    xs = np.arange(len(ms))
    a.bar(xs, same, 0.58, color="#C44E52", edgecolor="black", linewidth=0.5)
    for x, v in zip(xs, same):
        a.text(x, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    a.set_ylim(0, 27); a.set_yticks([0, 10, 20]); a.set_ylabel("Failed heavy lifts (%)")
    logo_ticks(a, ms, y=-0.09, size_in=0.14)
    save(fig, "fig_retries")


FIGS["fig_retries"] = fig_retries


# ---------------- jigsaw trends by puzzle size ----------------
def fig_jig_by_size():
    """Figure 3 split by puzzle size: mean correctness over time (minutes) for each team size, averaged over all four
    models (GPT, Claude, Argon, Kimi), one panel per puzzle size."""
    d = cache()
    teams = [1, 2, 4, 8, 16, 32]
    ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 1.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.38, top=0.86, wspace=0.12)
    for a, sz in zip(axs, (3, 6, 12, 18)):
        T = LIMIT2D[sz] / 60
        for n, col in zip(teams, ramp):
            y = 100 * np.mean([np.mean(d["jig"][(m, sz, n)], axis=0) for m in ("gpt", "claude", "argon", "kimi")], axis=0)
            a.plot(np.linspace(0, T, len(y)), y, color=col, lw=1.3, label=f"{n} agent" if n == 1 else f"{n} agents")
        a.set_xlim(0, T); a.set_xticks([0, T / 2, T]); a.set_xticklabels([f"{x:g}" for x in (0, T / 2, T)])
        a.set_ylim(0, 100); a.set_yticks([0, 50, 100]); a.set_title(f"{sz * sz} pieces", fontsize=8.5)
    axs[0].set_ylabel("Correct pieces (%)")
    fig.text(0.53, 0.2, "Time (min)", ha="center", fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=6, frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.4)
    save(fig, "fig_jig_by_size", fixed=True)


FIGS["fig_jig_by_size"] = fig_jig_by_size


# ---------------- team scaling by task size (Figure 7 split by size) ----------------
def fig_scaling_by_size():
    """Figure 7 split by size. Top: final correctness by team size on each puzzle size, per model. Bottom: speedup over
    4 agents (time to 50% correct) on each 3D structure size, plain vs weighted; per design T(4)/T(n) on the pooled
    GPT/Claude/Argon curves, then the mean over designs."""
    import matplotlib.gridspec as gridspec
    d = cache(); jig, B = d["jig"], d["bricks"]
    designs = [x for x in ("pyramid", "tower", "castle", "forest", "village") if x not in DROP_DESIGNS]
    fig = plt.figure(figsize=(TEXTW, 2.3))
    top = gridspec.GridSpec(1, 4, left=0.095, right=0.99, top=0.82, bottom=0.62, wspace=0.32)
    bot = gridspec.GridSpec(1, 3, left=0.095, right=0.99, top=0.43, bottom=0.21, wspace=0.28)
    teams = [1, 2, 4, 8, 12, 16, 32]
    for j, sz in enumerate((3, 6, 12, 18)):
        a = fig.add_subplot(top[0, j])
        for m in ("gpt", "claude", "argon"):
            ns = [n for n in teams if (m, sz, n) in jig]
            a.plot(ns, [100 * np.mean(jig[(m, sz, n)], axis=0)[-1] for n in ns], marker="o", ms=2.4, lw=1.2, color=C[m], label=LABEL[m])
        a.set_xscale("log", base=2); a.set_xticks([1, 4, 16, 32]); a.set_xticklabels(["1", "4", "16", "32"], fontsize=6.5); a.minorticks_off()
        a.set_ylim(0, 105); a.set_yticks([0, 50, 100]); a.set_title(f"{sz * sz} pieces", fontsize=8.5)
        if j == 0:
            a.set_ylabel("Correct pieces\nat the end (%)", fontsize=7.5)
            h1, l1 = a.get_legend_handles_labels()
    T3 = [4, 8, 16]
    for j, size in enumerate((36, 144, 324)):
        a = fig.add_subplot(bot[0, j])
        ends = {}
        for task, col, lab in (("plain", "#1b76d2", "Plain"), ("weighted", "#dc8969", "Weighted")):
            per = []
            for dsg in designs:
                pool = lambda k: np.mean([b["y"] for b in B if b["task"] == task and b["model"] in ("gpt", "claude", "argon") and b["design"] == dsg and b["size"] == size and b["team"] == k], axis=0)
                t4 = reach(pool(4), LIMIT3D[size], 0.5)
                row = [1.0]
                for n in (8, 16):
                    tn = reach(pool(n), LIMIT3D[size], 0.5)
                    row.append(t4 / tn if (t4 and tn) else np.nan)
                per.append(row)
            y = np.nanmean(np.array(per), axis=0)
            a.plot(T3, y, marker="o", ms=3, lw=1.5, color=col, label=lab)
            ends[task] = y[-1]
        gap = ends["weighted"] - ends["plain"]
        nudge = max(0.0, (0.5 - abs(gap)) / 2)  # keep the two end labels apart when the lines end close together
        for task, col in (("plain", "#1b76d2"), ("weighted", "#dc8969")):
            yy = ends[task] + (nudge if (task == "weighted") == (gap >= 0) else -nudge)
            a.text(16 * 1.08, yy, f"{ends[task]:.2f}$\\times$", va="center", ha="left", fontsize=6.8, color=col)
            print(size, task, y.round(2))
        a.set_xscale("log", base=2); a.set_xticks(T3); a.set_xticklabels(["4", "8", "16"]); a.minorticks_off(); a.set_xlim(3.6, 24)
        a.set_ylim(0.6, 2.4); a.set_yticks([1, 1.5, 2]); a.set_yticklabels(["1$\\times$", "1.5$\\times$", "2$\\times$"])
        a.set_title(f"{size} bricks", fontsize=8.5)
        if j == 1:
            a.set_xlabel("Team size (agents)", fontsize=7)
        if j == 0:
            a.set_ylabel("Speedup over\n4 agents", fontsize=7.5)
            h2, l2 = a.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3, frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.6)
    fig.legend(h2, ["Plain 3D structures", "Weighted 3D structures"], loc="lower center", bbox_to_anchor=(0.53, -0.03), ncol=2, frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.6)
    save(fig, "fig_scaling_by_size", fixed=True)


FIGS["fig_scaling_by_size"] = fig_scaling_by_size


# ---------------- supplement: the puzzles and 3D structures themselves ----------------
APP_PICS = [("landscape", "Landscape"), ("abstract", "Abstract"), ("tokyo", "City photo"), ("camo", "Camouflage"), ("splats", "Splats")]
APP_DESIGNS = ["village", "castle", "pyramid", "tower"]  # most to least parallelizable, as in the gallery figure


def _jig_run(size, board, agents=None):
    """A GPT run of this puzzle from results.csv (every model and team starts from the same seed-0 puzzle)."""
    for r in csv.DictReader(open(ROOT / "runs/results.csv")):
        if r["model"] == "gpt-6.1-sol" and int(r["size"]) == size and r["board"] == board and (agents is None or int(r["agents"]) == agents):
            return Path(os.path.realpath(ROOT / r["dir"]))


def _assembled(pz):
    """The finished puzzle with every piece's cut drawn as a dark line, from the puzzle saved with the run."""
    from scipy import ndimage
    T, m = pz.cell, pz.margin
    H, W = pz.rows * T, pz.cols * T
    lab = np.zeros((H + 2 * m, W + 2 * m), dtype=np.int32)
    for k, (pid, p) in enumerate(sorted(pz.pieces.items()), 1):
        r, c = p.home
        a = np.asarray(pz.piece_rgba(pid, 0))[..., 3] > 127  # the piece's cut, knobs included
        lab[r * T:r * T + a.shape[0], c * T:c * T + a.shape[1]][a] = k
    S = 1800  # every size is drawn at 1800 px, so the cut lines come out equally thick
    lab = np.asarray(Image.fromarray(lab[m:m + H, m:m + W]).resize((S, S), Image.Resampling.NEAREST))
    edge = np.zeros(lab.shape, bool)
    dv, dh = lab[:-1] != lab[1:], lab[:, :-1] != lab[:, 1:]
    edge[:-1] |= dv; edge[1:] |= dv; edge[:, :-1] |= dh; edge[:, 1:] |= dh
    edge = ndimage.binary_dilation(edge, iterations=2)
    rgb = np.asarray(pz.image.convert("RGB").resize((S, S), Image.Resampling.LANCZOS)).astype(float)
    rgb[edge] *= 0.2
    return Image.fromarray(rgb.astype(np.uint8))


def fig_app_puzzles():
    """Supplement: the five pictures cut into 9, 36, 144 and 324 pieces, each assembled with its pieces' cuts drawn in."""
    sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
    from ccb.puzzle import Puzzle
    sizes = (3, 6, 12, 18)
    fig = plt.figure(figsize=(TEXTW, 5.75))
    gs = fig.add_gridspec(len(sizes), len(APP_PICS), left=0.045, right=1.0, top=0.965, bottom=0.0, wspace=0.06, hspace=0.06)
    for i, sz in enumerate(sizes):
        for j, (board, name) in enumerate(APP_PICS):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(np.asarray(_assembled(Puzzle.load(_jig_run(sz, board)))), interpolation="lanczos")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.6); sp.set_color("black")
            if i == 0:
                ax.set_title(name, fontsize=8, pad=3)
            if j == 0:
                ax.set_ylabel(f"{sz * sz} pieces", fontsize=8, labelpad=3)
    save(fig, "app_puzzles", dpi=600, pad=0.01)


def _white_crop(im, bg, pad=8):
    a = np.asarray(im.convert("RGB")).astype(int)
    a[np.abs(a - bg).sum(axis=2) <= 10] = 255
    im = Image.fromarray(a.astype(np.uint8))
    ys, xs = np.where((np.asarray(im) < 250).any(axis=2))
    return im.crop((xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad))


def _pad_to(im, aspect):
    w, h = im.size
    if w / h > aspect:
        nh = int(w / aspect); out = Image.new("RGB", (w, nh), (255, 255, 255)); out.paste(im, (0, (nh - h) // 2))
    else:
        nw = int(h * aspect); out = Image.new("RGB", (nw, h), (255, 255, 255)); out.paste(im, ((nw - w) // 2, 0))
    return out


def fig_app_structures():
    """Supplement: the four 3D designs at 36, 144 and 324 bricks, from the front, rendered from the target model of a run."""
    sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
    from ccb.bricks import Model
    from ccb.brickdraw import draw_scene, BACKGROUND
    from PIL import ImageDraw
    bg = np.array(BACKGROUND[:3])
    sizes = (36, 144, 324)
    fig = plt.figure(figsize=(TEXTW, 4.0))
    gs = fig.add_gridspec(len(sizes), len(APP_DESIGNS), left=0.045, right=1.0, top=0.95, bottom=0.0, wspace=0.03, hspace=0.04)
    text = ImageDraw.ImageDraw.text
    ImageDraw.ImageDraw.text = lambda self, *a, **k: None  # no stud letters or numbers in this figure
    try:
        for i, size in enumerate(sizes):
            for j, dsg in enumerate(APP_DESIGNS):
                run = Path(os.path.realpath(next(ROOT.glob(f"runs/plain/gpt/*/runs/*bricks-{dsg}-{size}_s0*"))))
                m = Model.from_json(json.loads((run / "model.json").read_text()))
                im = _pad_to(_white_crop(draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, 1200), bg), 1.3)
                ax = fig.add_subplot(gs[i, j])
                ax.imshow(np.asarray(im), interpolation="lanczos")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if i == 0:
                    ax.set_title(dsg.capitalize(), fontsize=8, pad=3)
                if j == 0:
                    ax.set_ylabel(f"{size} bricks", fontsize=8, labelpad=3)
    finally:
        ImageDraw.ImageDraw.text = text
    save(fig, "app_structures", dpi=600, pad=0.01)


def fig_app_views():
    """Supplement: what the agents are shown at the start, as saved in two runs. Puzzle (36 pieces, 4 agents): the box
    and the first of the two pictures of the common pile. 3D structure (144-brick pyramid, about 25% heavy, 4 agents):
    the box (front, back, above) and the common pile, one brick of each kind with its id."""
    jig = ROOT / "runs/main6/gpt/20261011-213219/runs/20261011-213221_landscape_s0-2"
    b3d = Path(os.path.realpath(ROOT / "runs/heavy/gpt/20261106-004306/runs/20261106-004914_bricks-heavy25-pyramid-144_s0"))
    ims = {k: np.asarray(Image.open(p).convert("RGB")) for k, p in
           {"box": jig / "box.png", "pile": jig / "frames/00001.jpg", "box3d": b3d / "box.png", "pile3d": b3d / "frames/00001.jpg"}.items()}
    asp = {k: v.shape[1] / v.shape[0] for k, v in ims.items()}
    fig = plt.figure(figsize=(TEXTW, 5.2))
    h1 = 0.30  # row heights as shares of the figure; widths follow each picture's aspect ratio
    W, H = TEXTW, 5.2
    def put(key, x, y, h, title):
        w = h * H * asp[key] / W
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(ims[key], interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5); sp.set_color("#999999")
        ax.set_title(title, fontsize=7.5, pad=3)
        return w
    total = (asp["box"] + asp["pile"]) * h1 * H / W + 0.02
    x0 = (1 - total) / 2
    w = put("box", x0, 0.66, h1, "(a) Puzzle box, 36 pieces")
    put("pile", x0 + w + 0.02, 0.66, h1, "(b) Common pile at the start (first of two pictures)")
    h2 = 0.31
    put("box3d", (1 - h2 * H * asp["box3d"] / W) / 2, 0.27, h2, "(c) 3D structure box: front, back, and above (144-brick pyramid)")
    h3 = 0.17
    put("pile3d", (1 - h3 * H * asp["pile3d"] / W) / 2, 0.035, h3, "(d) Common pile of bricks at the start: one brick of each kind, with its id")
    save(fig, "app_views", dpi=600, pad=0.01)


FIGS.update({"app_puzzles": fig_app_puzzles, "app_structures": fig_app_structures, "app_views": fig_app_views})


if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
