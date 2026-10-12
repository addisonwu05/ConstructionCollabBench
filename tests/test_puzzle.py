import itertools

import numpy as np
import pytest

from ccb.images import GENERATORS
from ccb.puzzle import OPPOSITE, Puzzle, interlocks


@pytest.fixture(scope="module", params=sorted(GENERATORS))
def puzzle(request):
    return Puzzle.generate(request.param, rows=4, cols=5, cell=60, seed=7)


def test_every_cut_is_one_tab_and_one_slot(puzzle):
    uses = {}
    for p in puzzle.pieces.values():
        for e in p.edges:
            if e is not None:
                uses.setdefault(e[1], []).append(e[0])
    assert set(uses) == set(puzzle.cuts)
    assert all(sorted(kinds) == ["slot", "tab"] for kinds in uses.values())


def test_flat_edges_exactly_on_the_border(puzzle):
    for p in puzzle.pieces.values():
        r, c = p.home
        border = [r == 0, c == puzzle.cols - 1, r == puzzle.rows - 1, c == 0]
        assert [e is None for e in p.edges] == border


def test_only_true_neighbours_lock_and_only_the_right_way_round(puzzle):
    """Brute force: for any two pieces at any rotations, side i of a meets side OPPOSITE[i] of b."""
    pieces = list(puzzle.pieces.values())
    for a, b in itertools.permutations(pieces, 2):
        for ra, rb in itertools.product(range(4), repeat=2):
            ea, eb = puzzle.edges(a.id, ra), puzzle.edges(b.id, rb)
            for side in range(4):
                if interlocks(ea[side], eb[OPPOSITE[side]]):
                    assert ra == rb, "neighbours only lock with the same orientation"
                    # undo the shared rotation: b must sit on the matching side of a in the solution
                    true_side = (side - ra) % 4
                    dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][true_side]
                    assert b.home == (a.home[0] + dr, a.home[1] + dc)


def test_pieces_tile_the_picture_exactly(puzzle):
    """Assembled at home, the cut-out pieces cover every pixel exactly once and reproduce the picture."""
    T, m = puzzle.cell, puzzle.margin
    H, W = puzzle.image.height, puzzle.image.width
    cover = np.zeros((H + 2 * m, W + 2 * m), dtype=int)
    canvas = np.zeros((H + 2 * m, W + 2 * m, 3), dtype=int)
    for p in puzzle.pieces.values():
        rgba = np.asarray(puzzle.piece_rgba(p.id, 0))
        r, c = p.home
        sl = (slice(r * T, r * T + T + 2 * m), slice(c * T, c * T + T + 2 * m))
        mask = rgba[..., 3] > 0
        cover[sl] += mask
        canvas[sl][mask] = rgba[..., :3][mask]
    inner = cover[m:-m, m:-m]
    assert (inner == 1).all(), "every pixel belongs to exactly one piece"
    assert cover.sum() == H * W, "nothing sticks out past the outer border"
    picture = np.asarray(puzzle.image).astype(int)
    outline = np.abs(canvas[m:-m, m:-m] - picture).max(axis=2) > 0  # only the drawn outlines differ
    assert outline.mean() < 0.15


def test_nothing_leaks_outside_a_piece(puzzle):
    for pid in list(puzzle.pieces)[:5]:
        rgba = np.asarray(puzzle.piece_image(pid, 1))
        assert (rgba[rgba[..., 3] == 0][:, :3] == 0).all()


def test_rotation_of_image_matches_rotation_of_edges(puzzle):
    """Rotating the picture of a piece clockwise moves its knobs the way rotate_edges says."""
    pid = next(p.id for p in puzzle.pieces.values() if None not in p.edges)  # an interior piece
    base = np.asarray(puzzle.piece_rgba(pid, 0))
    for rot in range(4):
        assert np.array_equal(np.asarray(puzzle.piece_rgba(pid, rot)), np.rot90(base, -rot))
        # a tab shows as opaque pixels just outside the cell edge on that side
        alpha = np.asarray(puzzle.piece_rgba(pid, rot))[..., 3] > 0
        m, T = puzzle.margin, puzzle.cell
        probes = {0: alpha[m - 3, m:m + T], 1: alpha[m:m + T, m + T + 2], 2: alpha[m + T + 2, m:m + T], 3: alpha[m:m + T, m - 3]}
        for side, edge in enumerate(puzzle.edges(pid, rot)):
            assert probes[side].any() == (edge is not None and edge[0] == "tab")


def test_save_and_load_round_trip(puzzle, tmp_path):
    puzzle.save(tmp_path)
    again = Puzzle.load(tmp_path)
    assert again.pieces == puzzle.pieces and again.cuts == puzzle.cuts
    pid = next(iter(puzzle.pieces))
    assert np.array_equal(np.asarray(again.piece_rgba(pid, 2)), np.asarray(puzzle.piece_rgba(pid, 2)))


def test_generation_is_seeded():
    a, b = Puzzle.generate("abstract", 3, 3, 40, seed=1), Puzzle.generate("abstract", 3, 3, 40, seed=1)
    assert a.pieces == b.pieces and np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert Puzzle.generate("abstract", 3, 3, 40, seed=2).pieces != a.pieces


def test_image_file_source(tmp_path):
    from PIL import Image

    Image.new("RGB", (300, 200), (10, 200, 30)).save(tmp_path / "photo.png")
    p = Puzzle.generate(str(tmp_path / "photo.png"), 2, 3, 50, seed=0)
    assert p.image.size == (150, 100)
    with pytest.raises(ValueError):
        Puzzle.generate(str(tmp_path / "missing.png"), 2, 2, 50)
