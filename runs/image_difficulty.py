"""How hard each jigsaw picture is, from the picture alone (2026-11-10), compared with team results at 144 and 324
pieces (GPT, Claude, Argon, all team sizes). Measures, on the n x n grid of pieces (n = 12, 18), in Lab colour:
  entropy      Shannon colour entropy (8 levels per channel)
  moran        Moran's I of piece mean colour with rook neighbours: does a piece's colour tell you where it goes?
  lookalike    mean grid distance (in pieces, / n) from each piece to its most similar piece (4x4 thumbnails)
  buddies      share of piece edges whose best-matching edge (prediction-based dissimilarity, Pomeranz et al. 2011)
               belongs to the true neighbour
usage: python3 runs/image_difficulty.py -> runs/figures/image_difficulty.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
from ccb.images import make_image  # noqa: E402
from skimage.color import rgb2lab  # noqa: E402

PICS = ("landscape", "abstract", "tokyo", "camo", "splats")
S = 720


def measures(src, n):
    rgb = np.asarray(make_image(src, S, S, 0).convert("RGB")).astype(float) / 255
    lab = rgb2lab(rgb)
    c = S // n
    pieces = lab[: n * c, : n * c].reshape(n, c, n, c, 3).transpose(0, 2, 1, 3, 4)  # n, n, c, c, 3
    q = (rgb * 7.999).astype(int); idx = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    p = np.bincount(idx.ravel(), minlength=512) / idx.size; p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    mean = pieces.mean(axis=(2, 3)).reshape(n * n, 3)
    z = mean - mean.mean(0)
    num = W = 0.0
    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0)):
                if i + di < n and j + dj < n:
                    num += 2 * z[i * n + j] @ z[(i + di) * n + j + dj]; W += 2
    moran = float((n * n / W) * num / (z * z).sum())
    th = np.stack([np.asarray(Image.fromarray((rgb[i * c:(i + 1) * c, j * c:(j + 1) * c] * 255).astype(np.uint8)).resize((4, 4), Image.BILINEAR), float).ravel()
                   for i in range(n) for j in range(n)])
    d = ((th[:, None] - th[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    nn = d.argmin(1)
    pos = np.array([(k // n, k % n) for k in range(n * n)], float)
    lookalike = float(np.linalg.norm(pos - pos[nn], axis=1).mean() / n)
    # prediction-based edge dissimilarity: right edges of i vs left edges of j, and bottom of i vs top of j
    P = pieces.reshape(n * n, c, c, 3)
    right_pred = 2 * P[:, :, -1] - P[:, :, -2]; left = P[:, :, 0]
    bottom_pred = 2 * P[:, -1] - P[:, -2]; top = P[:, 0]
    hits = tot = 0
    for pred, other, (di, dj) in ((right_pred, left, (0, 1)), (bottom_pred, top, (1, 0))):
        D = ((pred[:, None] - other[None]) ** 2).sum(axis=(2, 3)); np.fill_diagonal(D, np.inf)
        best = D.argmin(1)
        for k in range(n * n):
            i, j = divmod(k, n)
            if i + di < n and j + dj < n:
                tot += 1; hits += best[k] == (i + di) * n + j + dj
    return dict(entropy=entropy, moran=moran, lookalike=lookalike, buddies=hits / tot)


def results():
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in ("gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon") and int(r["size"]) in (12, 18)]
    out = {}
    for src in PICS:
        for n in (12, 18):
            g = [r for r in rows if r["board"] == src and int(r["size"]) == n]
            out[(src, n)] = (100 * np.mean([float(r["pieces_correct"]) / float(r["pieces_total"]) for r in g]), 100 * np.mean([r["complete"] == "True" for r in g]))
    return out


if __name__ == "__main__":
    from scipy.stats import spearmanr, pearsonr
    M = {(src, n): measures(src, n) for src in PICS for n in (12, 18)}
    R = results()
    print(f"{'picture':10} {'n':>3} {'entropy':>7} {'moran':>6} {'lookal':>6} {'buddies':>7} | {'correct%':>8} {'solved%':>7}")
    for k, v in M.items():
        print(f"{k[0]:10} {k[1]:3} {v['entropy']:7.2f} {v['moran']:6.2f} {v['lookalike']:6.3f} {v['buddies']:7.2f} | {R[k][0]:8.0f} {R[k][1]:7.0f}")
    print("\nper picture (mean of 144 and 324):")
    for src in PICS:
        print(f"  {src:10} " + "  ".join(f"{m} {np.mean([M[(src, n)][m] for n in (12, 18)]):.3f}" for m in ("entropy", "moran", "lookalike", "buddies")) + f"  | correct {np.mean([R[(src, n)][0] for n in (12, 18)]):.0f}%")
    for m in ("entropy", "moran", "lookalike", "buddies"):
        xs = [M[k][m] for k in M]; ys = [R[k][0] for k in M]
        xp = [np.mean([M[(s, n)][m] for n in (12, 18)]) for s in PICS]; yp = [np.mean([R[(s, n)][0] for n in (12, 18)]) for s in PICS]
        print(f"  {m:9} vs correct: 10 cells spearman {spearmanr(xs, ys).correlation:+.2f} pearson {pearsonr(xs, ys)[0]:+.2f} | 5 pictures spearman {spearmanr(xp, yp).correlation:+.2f} pearson {pearsonr(xp, yp)[0]:+.2f}")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in M.items()}, open(ROOT / "runs/figures/image_difficulty.json", "w"), indent=1)
