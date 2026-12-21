"""Check the printed rests above and below sustained piano notes."""

from fractions import Fraction

import cv2
import numpy as np

from scorereader import music, reader, rests


def _note(x, place, voice, beats):
    return dict(x=x, place=place, voice=voice, length=Fraction(beats), head={}, stem_x=None)


def _entry(held, voice=1, *, stroke=True, seen=None):
    ink = np.zeros((400, 500), np.uint8)
    staff = dict(x0=30, x1=460, space=20, rows=[100, 120, 140, 160, 180])
    if stroke:
        cv2.circle(ink, (96, 72), 5, 1, -1)
        cv2.line(ink, (96, 76), (107, 72), 1, 3)
        cv2.line(ink, (107, 72), (100, 98), 1, 3)
    else:
        cv2.line(ink, (100, 72), (100, 98), 1, 3)
    layers = dict(ink=ink, staves=[staff, staff])
    first = [_note(100, -4, voice, held), _note(100, -2, voice, held)]
    bar = [first] + [[_note(x, 2, 1, 0.5)] for x in range(145, 455, 45)]
    plan = [bar]
    seen = [] if seen is None else seen
    for _ in range(2):
        rests.piano_entries(layers, {0: plan}, [(0, 1)], seen)
    if not seen:
        return seen, first
    measures, unused = reader._insert_shared_rests(staff, plan, [], seen, 20, 4)
    assert not unused
    built, = music.build_staff(staff, [], [], 'G', 0, 20, measures=measures)
    return seen, built


def test_eighth_rest_over_a_whole_chord_or_dotted_half_chord():
    for beats, voice in ((4, 1), (3, 2)):
        seen, built = _entry(beats, voice)
        assert [r['kind'] for r in seen] == ['eighth']
        assert [(n['onset'], n['length']) for n in built if n['voice'] == 2] == [(0, beats)] * 2
        assert [(n['onset'], n['length']) for n in built if n['voice'] == 1] == [(i / 2, 0.5) for i in range(8)]


def test_no_eighth_rest_for_a_straight_stroke():
    seen, first = _entry(4, stroke=False)
    assert not seen
    assert all(n['voice'] == 1 for n in first)


def test_use_a_printed_half_rest_above_a_whole_chord():
    rest = dict(staff=0, x=99, x0=90, x1=108, middle=-2.5, kind='block', length=Fraction(2), sits=True)
    seen, built = _entry(4, seen=[rest])
    assert seen == [rest]
    assert [(n['onset'], n['length']) for n in built if n.get('rest')] == [(0, 2)]
    assert min(n['onset'] for n in built if n['voice'] == 1 and not n.get('rest')) == 2


def _lower(stroke=True, closing=-3):
    ink = np.zeros((400, 500), np.uint8)
    staff = dict(x0=30, x1=460, space=20, rows=[100, 120, 140, 160, 180])
    if stroke:
        cv2.circle(ink, (96, 190), 5, 1, -1)
        cv2.line(ink, (96, 194), (107, 190), 1, 3)
        cv2.line(ink, (107, 190), (100, 216), 1, 3)
    layers = dict(ink=ink, staves=[staff, staff])
    bar = [[_note(100, -1, 1, 6)]]
    bar.extend([_note(150 + i * 50, -2 - i, 2, 0.5)] for i in range(3))
    bar.append([_note(300, closing, 1, 4)])
    seen = []
    for _ in range(2):
        rests.piano_entries(layers, {0: [bar]}, [(0, 1)], seen)
    if not seen:
        return seen, bar[-1][0]['voice']
    measures, unused = reader._insert_shared_rests(staff, [bar], [], seen, 20, 6)
    assert not unused
    built, = music.build_staff(staff, [], [], 'G', 0, 20, measures=measures)
    return seen, built


def test_eighth_rest_below_a_dotted_whole_note():
    seen, built = _lower()
    assert [r['kind'] for r in seen] == ['eighth']
    assert [(n['onset'], n['length']) for n in built if n['voice'] == 1] == [(0, 6)]
    assert [(n['onset'], n['length']) for n in built if n['voice'] == 2] == [
        (0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 4)]


def test_keep_the_last_note_without_a_rest_or_with_a_higher_pitch():
    assert _lower(stroke=False) == ([], 1)
    assert _lower(closing=1) == ([], 1)
