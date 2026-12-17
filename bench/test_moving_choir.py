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
