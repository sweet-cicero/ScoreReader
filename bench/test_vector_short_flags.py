"""Check the origin of flags on short Encore stems."""
from bench.audit_markings import check_exports, check_split
from scorereader import vector


def _score(direction, offset=1, short=True):
    staff = dict(x0=40, x1=260, lines=[80, 86, 92, 98, 104], gap=6)
    signs = []

    def sign(kind, x, y):
        signs.append(dict(kind=kind, x=x, y=y, size=24, wide=7))

    step = 6 if direction == 'down' else -6
    other = 'up' if direction == 'down' else 'down'
    for x in (80, 110, 150, 180):
        y = 92 + step
        sign('head black', x, y)
        for i in (0, 1, 1.5 if short else 2.5):
            sign('stem ' + direction, x, y + i * step)
        if x < 150:
            sign('flag ' + direction + ' 1', x, y - offset * step)
        # The other voice has two heads and one flag.
        y = 92 - step / 2
        sign('head black', x, y)
        sign('head black', x, y - step)
        for i in (0, 1, 2, 3, 3.5):
            sign('stem ' + other, x, y - i * step)
        if x < 150:
            sign('flag ' + other + ' 1', x, y - step)
    sign('dynamic f', 147, 65)
    return vector._read([staff], signs, [], [], [], [], '')


def test_short_stem_and_opposite_chord():
    for direction in ('down', 'up'):
        score = _score(direction)
        notes = score['parts'][0][0]['notes']
        assert [n['length'] for n in notes if n['x'] < 130] == [0.5] * 6
        assert score['dynamics'][0]['onset'] == 1
        assert not check_exports(score['parts'], score['names'], score['musicxml'])
        assert not check_split(score['parts'], score['names'])


def test_offset_flag_requires_the_matching_stem_end():
    for offset, short in [(0.5, True), (1, False)]:
        heads = _score('down', offset, short)['heads']
        assert [h['tails']['down'] for h in heads if 'down' in h['tails']] == [0] * 4
