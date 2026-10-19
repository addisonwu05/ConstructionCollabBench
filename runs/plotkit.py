"""Helpers shared by the runs/ plot scripts: readable ticks on log axes, and point labels that don't cover each other."""
import math

from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

SPOTS = ((5, 4, "left", "bottom"), (5, -4, "left", "top"), (-5, 4, "right", "bottom"), (-5, -4, "right", "top"),
         (7, 0, "left", "center"), (-7, 0, "right", "center"), (0, 7, "center", "bottom"), (0, -7, "center", "top"))


def tidy_log(ax):
    """Plain-number ticks on an axes' log axes, only as many as fit: 1-2-5 when an axis spans about a decade, 1-3 up to
    two and a half, whole decades beyond. Minor ticks keep the grid but get no labels (those collide)."""
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        if axis.get_scale() != "log":
            continue
        decades = math.log10(max(lo, hi) / min(lo, hi))
        subs = (1.0, 2.0, 5.0) if decades < 1.3 else (1.0, 3.0) if decades < 2.6 else (1.0,)
        axis.set_major_locator(LogLocator(10, subs=subs))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def merge_close(items, tol=0.04):
    """Points sitting on top of each other (within tol in log space) share one label: "8, 12, 16"."""
    out = []
    for x, y, text in items:
        for m in out:
            if abs(math.log(x / m[0])) < tol and abs(math.log(y / m[1])) < tol:
                m[2] += ", " + text
                break
        else:
            out.append([x, y, text])
    return out


def place_labels(ax, items, points=(), fontsize=8, color="#222"):
    """Label points (x, y, text[, colour]) in order. Each label goes in the first spot around its point that covers no earlier
    label, stays inside the axes and covers no other marker (points: every (x, y) plotted there), else the spot that
    does best on those, in that order; when every spot covers a label, the text joins that label instead. Call once the
    layout is final (after tight_layout): it measures the labels on the page."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    frame = ax.get_window_extent(r)
    half = 4.5 * fig.dpi / 72  # half a marker's width, in pixels
    marks = [ax.transData.transform((x, y)) for x, y in points]
    placed = []  # [annotation, box]

    def put(x, y, text, spot, col=None):
        dx, dy, ha, va = spot
        a = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=fontsize, color=col or color)
        return a, a.get_window_extent(r)

    for x, y, text, *col in items:
        col = col[0] if col else None
        ox, oy = ax.transData.transform((x, y))
        options = []
        for k, spot in enumerate(SPOTS):
            a, box = put(x, y, text, spot)
            a.remove()
            hits = [p for p in placed if box.overlaps(p[1])]
            spill = max(0, frame.x0 - box.x0) + max(0, box.x1 - frame.x1) + max(0, frame.y0 - box.y0) + max(0, box.y1 - frame.y1)
            covered = sum(1 for mx, my in marks if (abs(mx - ox) > 1 or abs(my - oy) > 1)
                          and box.x0 < mx + half and mx - half < box.x1 and box.y0 < my + half and my - half < box.y1)
            options.append((bool(hits), spill > 0, covered, spill, k, hits, spot))
        blocked, *_, hits, spot = min(options, key=lambda o: o[:5])
        if blocked:  # every spot covers a label: join it
            a = hits[0][0]
            a.set_text(a.get_text() + ", " + text)
            hits[0][1] = a.get_window_extent(r)
        else:
            placed.append(list(put(x, y, text, spot, col)))
