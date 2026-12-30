"""Keep the horizontal strokes of sharps out of the note size estimate."""
from unittest.mock import patch

from scorereader import symbols


def _mark(x, y, width, height):
    return {'cx': x, 'cy': y, 'x0': x, 'x1': x + width - 1, 'y0': y, 'y1': y + height - 1}


def _size(notes=8, signs=6, *, clef='G', gaps=0, width=31, shift=0):
    staff = {'rows': [80, 100, 120, 140, 160], 'space': 20}
    sharp = []
    samples = [_mark(480 + 50 * i, 100, 27, 26) for i in range(notes)]
    for i in range(signs):
        x, y = 100 + 34 * i, 80 + 10 * (i % 3)
        sharp.append({'x0': x - 5, 'x1': x + 5, 'top': y - 26, 'bottom': y + 26})
        samples.extend(_mark(x + shift, y + dy, width, 15) for dy in (-10, 10))
    row = {'key': signs, 'clef': 'G', 'key_clef': clef, 'gaps': gaps,
           'chains': {(clef, 'sharp'): (sharp, 0.)}}
    with patch('scorereader.starts.read_start', return_value=row):
        return symbols.head_size(samples, 20, layers={'staves': [staff]})


def test_more_crossbars_than_noteheads():
    assert _size() == (27, 26)
    assert _size(width=30) == (27, 26)


def test_need_enough_notes_and_a_confirmed_key():
    for options in ({'notes': 7}, {'clef': 'F'}, {'gaps': 1}, {'shift': 12}):
        assert _size(**options) == (31, 15)


def test_preserve_the_estimate_for_a_tie_or_an_ordinary_note_shape():
    assert _size(notes=12) == (29, 20.5)
    assert _size(width=25) == (25, 15)
