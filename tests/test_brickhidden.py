from ccb.brickhidden import brick_shows, hidden_bricks
from ccb.bricks import Brick, Pose, generate


def _block(n: int = 6):
    """A solid block of 1x1 bricks, three studs square and two high, in the middle of an n-stud plate."""
    bricks, poses = {}, {}
    for z in range(2):
        for x in range(3):
            for y in range(3):
                b = f"B{len(bricks) + 1}"
                bricks[b], poses[b] = Brick(b, 1, 1, "red"), Pose(x + 1, y + 1, z, 0)
    return bricks, poses


def test_a_brick_walled_in_on_every_side_shows_in_no_view_and_the_rest_do():
    bricks, poses = _block()
    middle = next(b for b, p in poses.items() if (p.x, p.y, p.z) == (2, 2, 0))
    for view in ("front", "right", "back", "left", "top"):
        shows = brick_shows(6, bricks, poses, view)
        assert shows[middle] == 0
    tops = brick_shows(6, bricks, poses, "top")
    assert all(tops[b] > 0.5 for b, p in poses.items() if p.z == 1), "from above, every top shows"


def test_the_check_runs_on_a_real_model():
    m = generate(None, 0, design="castle", bricks=36)
    hidden = hidden_bricks(m)
    assert set(hidden) <= set(m.bricks)
