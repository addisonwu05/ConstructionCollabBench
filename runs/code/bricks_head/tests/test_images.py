"""The picture generators: sizes, the same board at every cut, and photos read the way viewers show them."""

import numpy as np
import pytest
from PIL import Image

from ccb.images import BOARDS, GENERATORS, load_picture, make_image


@pytest.mark.parametrize("name", list(GENERATORS))
def test_every_generator_makes_the_size_asked_for(name):
    img = make_image(name, 230, 170, 4)
    assert img.size == (230, 170) and img.mode == "RGB"


@pytest.mark.parametrize("name", BOARDS)
def test_a_board_is_the_same_picture_however_finely_it_is_cut(name):
    small = np.asarray(make_image(name, 300, 300, 2), dtype=float)
    big = np.asarray(make_image(name, 1000, 1000, 2).resize((300, 300), Image.Resampling.LANCZOS), dtype=float)
    assert np.abs(small - big).mean() < 25


def test_drawn_boards_differ_by_seed():
    for name in [b for b in BOARDS if b in GENERATORS]:
        assert np.abs(np.asarray(make_image(name, 200, 200, 0), float) - np.asarray(make_image(name, 200, 200, 1), float)).mean() > 5


def test_photos_are_read_as_a_viewer_shows_them(tmp_path):
    # EXIF says "rotate 90": a wide photo that should come out tall
    wide = Image.new("RGB", (40, 20), (200, 30, 30))
    exif = wide.getexif()
    exif[0x0112] = 6
    wide.save(tmp_path / "turned.jpg", exif=exif.tobytes())
    assert load_picture(tmp_path / "turned.jpg").size == (20, 40)
    # 16-bit greyscale: not blown out to white
    deep = Image.fromarray((np.full((10, 10), 32768)).astype(np.uint16))
    deep.save(tmp_path / "deep.png")
    assert 100 < np.asarray(load_picture(tmp_path / "deep.png")).mean() < 160
    # transparent background: white, not black
    clear = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    clear.save(tmp_path / "clear.png")
    assert np.asarray(load_picture(tmp_path / "clear.png")).mean() > 250
