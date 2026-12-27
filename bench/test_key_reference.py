"""Check independent key signatures on the printed staff."""
from collections import Counter

from bench.key_reference import _signatures


def _read(signs, *, heads=(), clefs=()):
    counts = Counter()
    labels = _signatures(signs, clefs or [(20, 115, 20, 'G4', 'Maestro')], heads, counts)
    assert sum(abs(label['fifths']) for label in labels) + sum(counts.values()) == len(signs)
    return labels


def _sign(mark, x, step, *, y=100, anchor=115, clef='G4'):
    pitch = (step, 4, clef, anchor) if step else None
    return (mark, x, y, 20, pitch)


def test_count_the_signature_once_after_a_repeated_clef():
    clefs = [(20, 115, 20, 'G4', 'Maestro')] * 2
    flat = _sign('flat', 34, 'B', y=110)
    label, = _read([_sign('flat', 39, 'E', y=102.5), flat], clefs=clefs)
    assert label['fifths'] == -2
    assert label['center'] == 110
    assert label['signs'] == [['flat', 34, 110], ['flat', 39, 102.5]]


def test_keep_the_key_on_each_staff():
    clefs = [(20, 115, 20, 'G4', 'Maestro'), (20, 200, 20, 'F3', 'Maestro')]
    signs = [_sign('sharp', 33, 'F'), _sign('sharp', 39, 'C', y=107.5),
             _sign('flat', 33, 'B', y=210, anchor=200, clef='F3')]
    labels = _read(signs, clefs=clefs)
    assert [(l['center'], l['fifths']) for l in labels] == [(110, 2), (205, -1)]


def test_do_not_complete_an_uncertain_key():
    start = _sign('sharp', 33, 'F')
    for sign in [_sign('sharp', 38, None), _sign('natural', 38, 'C'), _sign('sharp', 38, 'A')]:
        assert not _read([start, sign])
    assert not _read([start], heads=[(30, 107, 20)])
    assert not _read([_sign('flat', 73, 'B')])
    assert not _read([_sign('natural', 35, 'F')])


def test_keep_a_later_key_change_separate():
    start = _sign('flat', 33, 'B')
    labels = _read([start, _sign('sharp', 108, 'F')])
    assert [label['fifths'] for label in labels] == [-1]
