"""Check paired swells when one voice moves under a sustained note."""
from bench.test_vector_tips import _bar, _staves
from scorereader.dynamics import attach


def _peak(peer=True, fall=True, same_system=True, sustain=True):
    staves = _staves(2)
    if not same_system:
        staves[1].update(system=1, number=0)
    for staff in staves:
        staff.update(lines=[(y - 100) / 2 + 100 for y in staff['lines']], gap=5)
    first = [(100, 0, 1, 2), (130, 1, 1, 2)]
    final = [(x, t, d, v) for x, t, d in ((160, 2, 2), (210, 4, 1)) for v in (1, 2)]
    bars = {0: [_bar((100, 0, 1, 1), (130, 1, 1, 1), *first, *final)],
            1: [_bar((100, 0, 2 if sustain else 1, 1), *first, *final)]}
    marks = [dict(mark='crescendo', x=108, x2=143, y=197, staff=1)]
    if peer:
        marks.append(dict(mark='crescendo', x=116, x2=151, y=87, staff=0))
    if fall:
        marks.append(dict(mark='diminuendo', x=168, x2=202, y=197, staff=1))
    return next(m for m in attach(staves, bars, marks) if m['staff'] == 1 and m['mark'] == 'crescendo')


def test_full_bar_swell_before_the_final_quarter():
    staves = _staves(1)
    staves[0]['barlines'] = [20, 150, 285]
    bar = _bar((42, 0, 3, 1), (124, 3, 1, 1))
    bars = {0: [bar, _bar((177, 0, 4, 1))]}

    def peak(left, right, end=145):
        marks = [dict(mark='crescendo', x=25, x2=left, y=80, staff=0),
                 dict(mark='diminuendo', x=right, x2=end, y=80, staff=0)]
        a, b = attach(staves, bars, marks)
        if (a['end_onset'], b['onset']) == (2, 2):
            assert (b['end_bar'], b['end_onset']) == (0, 4)
        return a['end_onset'], b['onset']

    assert peak(80, 94) == (2, 2)
    assert peak(118, 129) == (3, 3)
    assert peak(80, 94, 123) != (2, 2)
    bar['notes'].extend(_bar((42, 0, 1, 2), (78, 1, 3, 2))['notes'])
    assert peak(80, 94) != (2, 2)


def test_parallel_rises_share_the_peak_at_the_next_chord():
    event = _peak()
    assert (event['voice'], event['onset'], event['end_onset']) == (1, 0, 2)


def test_keep_the_moving_note_without_a_shared_peak():
    for args in [dict(peer=False), dict(fall=False), dict(same_system=False), dict(sustain=False)]:
        assert _peak(**args)['end_onset'] == 1
