"""Check a sustained taper against the rhythm of a second choir."""
from bench.test_vector_tips import _bar
from scorereader.dynamics import attach


def test_fade_to_piano_before_the_release_of_a_dotted_half():
    staves = [dict(rows=[100 + 120 * i + 10 * n for n in range(5)], x0=10, x1=400,
                   system=0, number=i, barlines=[10, 240, 400]) for i in range(6)]
    bars = {}
    marks = []
    for i in range(3):
        bar = _bar((80, 0, 3, 1))
        bar['rests'] = [dict(x=200, onset=3, length=1, voice=1)]
        bars[i] = [bar, _bar((270, 0, 4, 1))]
        marks.append(dict(x=60, x2=146, y=80 + 120 * i, mark='diminuendo', staff=i))
        marks.append(dict(x=173, y=80 + 120 * i, mark='p', staff=i))
    for i in range(3, 6):
        bars[i] = [_bar((80, 0, 2, 1), (152, 2, 2, 1)), _bar((270, 0, 4, 1))]
    for system, beat in [(1, 3), (0, 2)]:
        staves[-1]['system'] = system
        events = attach(staves, bars, marks)
        assert len(events) == 6
        assert all(m.get('end_onset', m['onset']) == beat for m in events)


def test_taper_below_the_second_eighth_after_fortissimo():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140], barlines=[10, 172, 290, 400])
    first = _bar((80, 0, 2, 1), (80, 0, 0.5, 2), (113, 0.5, 0.5, 2))
    bars = [first, _bar((200, 0, 4, 1), (260, 3.5, 0.5, 2)), _bar((310, 0, 1, 1))]
    marks = [dict(x=80, y=165, mark='ff'), dict(x=113, x2=261, y=166, mark='diminuendo'),
             dict(x=310, y=165, mark='p')]
    _, taper, _ = attach([staff], {0: bars}, marks)
    assert (taper['onset'], taper['voice'], taper['end_bar'], taper['end_onset']) == (0.5, 1, 2, 0)
    marks[1]['x'] = 102
    _, taper, _ = attach([staff], {0: bars}, marks)
    assert taper['onset'] == 0
