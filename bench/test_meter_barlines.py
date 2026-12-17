"""Check inferred barlines before the reader removes time signatures from the notes."""
import numpy as np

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
