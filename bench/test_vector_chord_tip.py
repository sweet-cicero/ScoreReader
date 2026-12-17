"""Check hairpin tips at chords with one shared stem."""
from scorereader.dynamics import attach


def _rise(tip, chord=True):
    staff = dict(x0=20, x1=280, lines=[100, 110, 120, 130, 140], system=0, number=0, barlines=[180])
    notes = [dict(x=70, onset=0, length=2, voice=1), dict(x=110, onset=2, length=1, voice=1),
             dict(x=140, onset=3, length=1, voice=1, midi=48)]
    if chord:
        notes.append(dict(notes[-1], midi=55))
    bars = [dict(notes=notes), dict(notes=[dict(x=200, onset=0, length=1, voice=1)])]
    wedge = dict(mark='crescendo', x=78, x2=tip, y=73)
    level = dict(mark='mf', x=170, y=80)
    rise, dynamic = attach([staff], {0: bars}, [wedge, level])
    assert (dynamic['bar'], dynamic['onset']) == (1, 0)
    return rise['end_bar'], rise['end_onset']


def test_chord_on_the_tip_precedes_the_next_dynamic():
    assert _rise(139) == (0, 3)
    assert _rise(140) == (0, 3)


def test_wedge_past_the_chord_reaches_the_next_dynamic():
    assert _rise(157) == (1, 0)
    assert _rise(140, chord=False) == (1, 0)
