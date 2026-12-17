"""Check one note and two quarter rests under a printed triplet bracket."""

from fractions import Fraction

from bench.audit_markings import check_exports
from scorereader import music, reader, rests


def _triplet(pitch_x=80, side='down', heads=0):
    staff = dict(rows=[120, 140, 160, 180, 200], space=20, x0=0, x1=400)
    note = dict(x=pitch_x, place=-3, voice=1, length=Fraction(1), stem_x=pitch_x + 8,
                head=dict(stems=[dict(direction='up', x=pitch_x + 8, end=120)]))
    pauses = [dict(x=x, x0=x-8, x1=x+8, staff=0, kind='quarter', length=Fraction(1), middle=0)
              for x in (140, 200)]
    pauses.append(dict(staff=0, x=260, x0=250, x1=270, length=Fraction(2), kind='block', middle=0, sits=True))
    bracket = dict(x0=68, x1=214, y=95, points=side, heads=heads)
    plans = {0: [[[note]]]}
    for _ in range(2):
        rests.triplet_rests([staff], plans, [bracket], pauses)
    measures, _ = reader._insert_shared_rests(staff, plans[0], [], pauses, 20, 4)
    bar, = music.build_staff(staff, [], [], 'G', 0, 20, measures=measures)
    return bar


def test_triplet_rests_complete_a_four_beat_bar():
    bar = _triplet()
    assert [n.get('rest', False) for n in bar] == [False, True, True, True]
    assert [n['length'] for n in bar] == [Fraction(2, 3)] * 3 + [2]
    assert not check_exports([[dict(clef='G', key=0, notes=bar, time=(4, 4, None))]], {})


def test_ignore_another_bracket_or_an_unaligned_rest():
    for bar in (_triplet(side='up'), _triplet(heads=3), _triplet(pitch_x=118)):
        assert [n['length'] for n in bar] == [1, 1, 1, 2]


def test_split_voice_keeps_the_triplet_rests():
    parts = [[dict(clef='G', key=0, notes=_triplet(), time=(4, 4, None))]]
    split, names = music.explode_voices(parts)
    bar = split[0][0]
    assert [(r['onset'], r['length']) for r in bar['rests']] == [
        (Fraction(2, 3), Fraction(2, 3)), (Fraction(4, 3), Fraction(2, 3)), (2, 2)]
    assert not check_exports(split, names)
