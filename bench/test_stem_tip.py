"""Check a detached slur near a plain stem on a shared notehead."""
import numpy as np
import pytest

from scorereader.symbols import _ends_free


def _sample(up=False):
    ink = np.zeros((200, 200), dtype=np.uint8)
    ink[40:101, 99:102] = 1
    for x in range(122, 141):
        y = 94 + (x - 122) // 3
        ink[y:y + 2, x] = 1
    if up:
        ink = np.flipud(ink)
    stem = dict(x=100, end=99 if up else 100, direction='up' if up else 'down', marks=[])
    return dict(ink=ink, space=20.0), stem


@pytest.mark.parametrize('up', [True, False])
def test_slur_stays_behind_the_stem_tip(up):
    layers, stem = _sample(up)
    assert _ends_free(layers, stem)
    # A separate flag or beam on this stem still counts.
    assert not _ends_free(layers, dict(stem, marks=[{'beam': True}]))


@pytest.mark.parametrize('up', [True, False])
def test_keep_ink_at_the_tip(up):
    layers, stem = _sample(up)
    y = stem['end']
    for span in (slice(58, 90), slice(117, 130), slice(100, 140)):
        ink = layers['ink'].copy()
        ink[y - 1:y + 2, span] = 1
        assert not _ends_free(dict(layers, ink=ink), stem)
    assert _ends_free(dict(layers, ink=np.zeros_like(ink)), stem)


def test_keep_flag_fragments_in_the_gap():
    layers, stem = _sample()
    layers['ink'][95:97, 114:116] = 1
    assert not _ends_free(layers, stem)
