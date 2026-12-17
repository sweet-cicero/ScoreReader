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
