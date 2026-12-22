"""Check dot placement between voices on adjacent staff lines."""
from fractions import Fraction

from bench.audit_markings import check_exports, check_split
from scorereader import vector


def _score(*, flagged=False, both=False):
    staff = dict(x0=40, x1=260, lines=[80, 86, 92, 98, 104], gap=6)
    lines, signs = [], []

    def sign(kind, x, y):
        signs.append(dict(kind=kind, x=x, y=y, size=24, wide=7))

    for x in (80, 120, 160, 200):
        sign('head black', x, 92)
        lines.append(dict(x=x + 7, top=71, bottom=92))
        if flagged:
            sign('flag up 1', x + 7, 71)
    sign('head black' if flagged else 'head half', 80, 98)
    lines.append(dict(x=80, top=98, bottom=119))
    sign('dot', 90, 95)
    if both:
        sign('dot', 90, 89)
    sign('dynamic f', 197, 65)
    return vector._read([staff], signs, [], lines, [], [], '')


def test_dot_belongs_to_the_held_voice():
    for flagged, unit in [(False, 1), (True, Fraction(1, 2))]:
        score = _score(flagged=flagged)
        parts = score['parts']
        notes = parts[0][0]['notes']
        assert sorted(n['length'] for n in notes) == [unit, unit, unit, unit, unit * 3]
        assert score['dynamics'][0]['onset'] == unit * 3
        assert not check_exports(parts, score['names'], score['musicxml'])
        assert not check_split(parts, score['names'])


def test_one_dot_between_equal_notes_before_an_upper_attack():
    for kind, length in [('head half', 2), ('head whole', 4)]:
        for separate in (False, True):
            staff = dict(x0=40, x1=260, lines=[80, 86, 92, 98, 104], gap=6)
            signs, lines = [], []

            def sign(name, x, y):
                signs.append(dict(kind=name, x=x, y=y, size=24, wide=7))

            for x in (80, 165):
                for y in (92, 98):
                    sign(kind, x, y)
                if length == 2:
                    lines.extend([dict(x=x + 7, top=71, bottom=92), dict(x=x, top=98, bottom=119)])
            sign('dot', 90, 95)
            if separate:
                sign('dot', 90, 89)
            sign('head black' if length == 2 else 'head half', 120, 89)
            lines.append(dict(x=127, top=68, bottom=89))
            sign('dynamic f', 165, 65)
            score = vector._read([staff], signs, [], lines, [], [], '')
            parts = score['parts']
            first = [n for n in parts[0][0]['notes'] if n['onset'] == 0]
            expected = length * Fraction(3, 2)
            assert sorted(n['length'] for n in first) == [expected if separate else length, expected]
            assert score['dynamics'][0]['onset'] == (2 * length if separate else expected)
            assert not check_exports(parts, score['names'], score['musicxml'])
            assert not check_split(parts, score['names'])


def test_separate_dots_keep_both_voices_dotted():
    heads = _score(both=True)['heads']
    assert sum(bool(h.get('dot')) for h in heads) == 2


def test_dot_on_a_shared_head_requires_a_matching_attack():
    head = dict(dot=True)
    short = dict(head=head, length=Fraction(3, 4), voice=1)
    long = dict(head=head, length=Fraction(3, 2), voice=2)
    eighth = dict(head={}, length=Fraction(1, 2), voice=1)
    chord = [dict(head={}, length=Fraction(1, 2), voice=v) for v in (1, 2)]
    bar = [[short, long], [eighth], [eighth.copy()], chord]
    vector._shared_dot([bar[:-1]])
    assert short['length'] == Fraction(3, 4)
    vector._shared_dot([bar])
    assert short['length'] == Fraction(1, 2)
    assert long['length'] == Fraction(3, 2)


def _paired_flags(down):
    staff = dict(x0=40, x1=260, lines=[80, 86, 92, 98, 104], gap=6)
    signs = []

    def sign(kind, x, y):
        signs.append(dict(kind=kind, x=x, y=y, size=24, wide=7))

    for x in (80, 120, 160):
        for y, direction, step in [(92, 'up', -6), (98, 'down', 6)]:
            sign('head black', x, y)
            for k in range(3):
                sign('stem ' + direction, x, y + k * step)
            if x == 80:
                sign('dot', x + 10, y - 3)
            if x == 120 and (down or direction == 'up'):
                sign('flag ' + direction + ' 1', x, 92)
    sign('dynamic f', 157, 65)
    return vector._read([staff], signs, [], [], [], [], '')


def test_paired_flags_at_one_head_after_dotted_chord():
    score = _paired_flags(down=True)
    notes = score['parts'][0][0]['notes']
    for voice in (1, 2):
        assert [n['length'] for n in notes if n['voice'] == voice] == [1.5, 0.5, 1]
    assert score['dynamics'][0]['onset'] == 2
    assert not check_exports(score['parts'], score['names'], score['musicxml'])


def test_one_flag_stays_with_its_own_stem():
    heads = [h for h in _paired_flags(down=False)['heads'] if h['x0'] == 120]
    assert sorted((direction, count) for h in heads for direction, count in h['tails'].items()) == [
        ('down', 0), ('up', 1)]
