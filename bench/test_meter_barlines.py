"""Check inferred barlines before the reader removes time signatures from the notes."""
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import meter
from scorereader.meter import _has_system_barline


def test_aligned_stems_in_one_choir_do_not_set_the_meter_for_both_choirs():
    for count, stems in ((10, 4), (8, 3)):
        coverage = np.zeros((count, 60))
        coverage[:stems, 30] = 1.0
        assert not _has_system_barline(coverage, 30, 3, 0.90)


def test_barline_can_shift_and_have_gaps_on_some_staves():
    for count in (2, 3, 4, 8, 10):
        coverage = np.zeros((count, 60))
        for staff in range(max(2, (count + 1) // 2)):
            coverage[staff, 28 + staff] = 0.92
        assert _has_system_barline(coverage, 30, 3, 0.92)
        assert not _has_system_barline(coverage, 30, 3, 0.94)
        assert not _has_system_barline(coverage, 45, 3, 0.92)


def test_remove_only_the_digit_stroke_after_a_separate_barline():
    from scorereader.meter import remove_digit_barlines
    sign = dict(x0=125, x1=160, paired_mid=True, parsed_conf=0.98, meter_x=104)
    bars = {0: [100, 145, 200], 1: [145, 200], 2: [100, 145, 200], 3: [100, 125, 160]}
    times = {0: [sign], 1: [sign], 2: [dict(sign, parsed_conf=0.42)], 3: [sign]}
    remove_digit_barlines([dict(space=20)] * 4, times, bars)
    assert bars == {0: [100, 200], 1: [145, 200], 2: [100, 145, 200], 3: [100, 125, 160]}


def test_aligned_flagged_notes_beside_a_barline():
    # The left stem and the flag of an eighth note can fill the height of the staff.
    staff = dict(rows=[40, 60, 80, 100, 120], space=20, x0=5, x1=250, system=0)
    other = dict(staff, rows=[180, 200, 220, 240, 260])
    sign = dict(x0=100, x1=122)
    ink = np.zeros((300, 260), np.uint8)
    for y in (40, 180):
        cv2.ellipse(ink, (111, y + 10), (11, 8), -25, 0, 360, 1, -1)
        cv2.line(ink, (102, y + 10), (102, y + 79), 1, 3)
        cv2.ellipse(ink, (102, y + 53), (16, 24), 0, -80, 80, 1, 2)
    layers = dict(ink=ink, staves=[staff, other])
    with (patch.object(meter, 'time_signs', return_value=[sign]),
          patch.object(meter, '_oversized_time_signs', return_value=[]),
          patch.object(meter, 'bold_commons', return_value=[]),
          patch.object(meter, '_add_paired_post_bar_time_signs'),
          patch.object(meter, '_add_shared_time_signs')):
        result = meter.mid_signs(layers, [40, 40], {0: [74], 1: [74]})
        assert result == {0: [], 1: []}
        # Put the stem on the right side of two stacked fours.
        ink.fill(0)
        for y in (40, 80, 180, 220):
            cv2.line(ink, (118, y), (118, y + 39), 1, 4)
            cv2.line(ink, (117, y), (100, y + 26), 1, 3)
            cv2.line(ink, (100, y + 26), (122, y + 26), 1, 3)
        result = meter.mid_signs(layers, [40, 40], {0: [74], 1: [74]})
        assert result == {0: [sign], 1: [sign]}


def test_aligned_stems_after_a_meter_change():
    current = dict(x0=110, x1=215, parsed_meter=(4, 4, None), parsed_conf=0.99)
    stems = dict(x0=311, x1=330, meter_x=321, paired_mid=True, parsed_meter=(4, 4, None), parsed_conf=0.77)
    assert meter._without_stem_meters([current, stems], [100, 260], 20) == [current]
    assert meter._without_stem_meters([current, stems], [100, 310], 20) == [current, stems]
    for other in (dict(stems, parsed_conf=0.97), dict(stems, x1=345), dict(stems, parsed_meter=(3, 4, None))):
        assert meter._without_stem_meters([current, other], [100, 260], 20) == [current, other]


def test_stacked_whole_notes_do_not_set_a_new_meter():
    ink = np.zeros((510, 590), np.uint8)
    staves = []
    for top in (80, 320):
        staves.append(dict(system=0, x0=20, x1=550, space=20, thick=2, rows=[top + n * 20 for n in range(5)]))
        cv2.line(ink, (280, top), (280, top + 80), 1, 2)
        for y in (top + 10, top + 80):
            cv2.ellipse(ink, (320, y), (13, 9), 0, 0, 360, 1, 4)
    layers = dict(space=20, ink=ink, lines=np.zeros_like(ink), staves=staves)
    kept = {0: [], 1: []}
    with patch('scorereader.headnet.weights', return_value=True), \
            patch('scorereader.classify.load_time_weights', return_value=True), \
            patch.object(meter, '_digit_scores', return_value={'6': 0.92, '8': 0.88}):
        meter._add_paired_post_bar_time_signs(layers, [100, 100], {0: [280], 1: [280]}, kept)
    assert kept == {0: [], 1: []}


def _paired_change(second_line=True, confidence=0.9):
    ink = np.zeros((450, 520), np.uint8)
    staves = []
    for top, x in ((60, 190), (280, 192)):
        staves.append(dict(system=0, x0=20, x1=510, space=20, thick=5, rows=[top + n * 20 for n in range(5)]))
        if top == 60 or second_line:
            ink[top:top + 81, x - 3:x + 3] = 1
        for y in (top, top + 40):
            cv2.line(ink, (x + 30, y + 1), (x + 8, y + 24), 1, 4)
            cv2.line(ink, (x + 8, y + 24), (x + 30, y + 24), 1, 4)
            cv2.line(ink, (x + 30, y + 1), (x + 30, y + 38), 1, 4)
    layers = dict(space=20, ink=ink, lines=np.zeros_like(ink), staves=staves)
    bars = {0: [400], 1: [401]}
    kept = {0: [], 1: []}
    with patch('scorereader.headnet.weights', return_value=True), \
            patch('scorereader.classify.load_time_weights', return_value=True), \
            patch.object(meter, '_digit_scores', return_value={'4': confidence}):
        meter._add_paired_post_bar_time_signs(layers, [100, 100], bars, kept)
    return bars, kept


def test_matching_meters_restore_the_preceding_barlines():
    bars, kept = _paired_change()
    for i in (0, 1):
        assert len(bars[i]) == 2 and abs(bars[i][0] - 190) <= 4
        assert bars[i][1] == 400 + i
        assert kept[i][0]['parsed_meter'] == (4, 4, None)


def test_meter_needs_two_strokes_and_clear_digits_to_restore_a_barline():
    assert _paired_change(second_line=False)[0] == {0: [400], 1: [401]}
    assert _paired_change(confidence=0.5)[0] == {0: [400], 1: [401]}


def test_first_measure_can_have_no_printed_barline():
    from scorereader.reader import _bar_span

    assert _bar_span([], 0, 350) == (0, 350)
    assert _bar_span([], 0) == (0, float('inf'))


def test_do_not_take_the_last_barline_as_the_start_of_the_first_measure():
    from scorereader.reader import _bar_span

    lines = [120, 240]
    assert _bar_span(lines, 0, 350) == (0, 120)
    assert _bar_span(lines, 1, 350) == (120, 240)
    assert _bar_span(lines, 2, 350) == (240, 350)
