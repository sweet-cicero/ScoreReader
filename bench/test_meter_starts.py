"""Check time signatures at the start of a system."""
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import meter


def _opening_meter(x, confidence):
    staves = [dict(space=16, x0=0, x1=600, thick=2, system=0, rows=[80 + i * 200 + n * 16 for n in range(5)])
              for i in range(5)]
    blank = np.zeros((1080, 600), np.uint8)
    layers = dict(staves=staves, ink=blank, lines=blank, space=16)
    sign = dict(x0=x, x1=x + 26, parsed_meter=(6, 4, None), parsed_conf=confidence)
    starts = [dict(clef='G', key=-3, x1=40, end=120) for _ in range(3)]
    starts += [dict(clef='F', key=-1, x1=40, end=80, time=sign) for _ in range(2)]
    with patch.object(meter, '_probe_sys0_meter', return_value=(4, 2, None)):
        return meter.page_meter(layers, starts, {}, [120] * 3 + [x + 26] * 2)[0]


def test_flats_on_bass_staves_overlap_the_key_of_the_upper_staves():
    assert _opening_meter(85, 0.52) is None


def test_keep_a_time_signature_after_the_key():
    assert _opening_meter(140, 0.52) == (6, 4, None)


def test_keep_a_clear_time_signature_even_if_key_lengths_differ():
    assert _opening_meter(85, 0.98) == (6, 4, None)


def _later_meter(second):
    blank = np.zeros((800, 600), np.uint8)
    staves = [dict(system=i // 2, rows=[60 + 180 * i + n * 16 for n in range(5)], space=16) for i in range(4)]
    layers = dict(staves=staves, ink=blank, lines=blank, space=16)
    opening = dict(x0=120, x1=145, parsed_meter=(4, 4, None), parsed_conf=0.98)
    change = dict(opening, parsed_meter=(2, 4, None))
    starts = [dict(time=sign) for sign in (opening, opening, change, second)]
    return meter.page_meter(layers, starts, {}, [145] * 4)[1]


def test_read_matching_meters_at_the_start_of_a_later_system():
    sign = dict(x0=121, x1=146, parsed_meter=(2, 4, None), parsed_conf=0.95)
    assert _later_meter(sign) == {2: [(120, (2, 4, None))], 3: [(121, (2, 4, None))]}


def test_require_a_matching_digit_pair_on_another_staff():
    assert _later_meter(None) == {}
    assert _later_meter(dict(x0=121, x1=146, parsed_meter=(4, 4, None), parsed_conf=0.95)) == {}
    assert _later_meter(dict(x0=121, x1=146, parsed_meter=(2, 4, None), parsed_conf=0.45)) == {}


def _whole_meter(offset=0, width=5, existing=None):
    ink = np.zeros((320, 320), np.uint8)
    staves = []
    for y, x in ((30, 103), (180, 103 + offset)):
        staves.append(dict(rows=[y + i * 20 for i in range(5)], space=20, thick=2, system=0))
        cv2.putText(ink, '2', (x - 13, y + 39), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 4)
        ink[y+45:y+80, x-2:x-2+width] = 1
    layers = dict(staves=staves, ink=ink, lines=np.zeros_like(ink))
    starts = [dict(clef='G', x1=50), dict(clef='F', x1=50, time=existing)]
    ends = [70, 70]
    meter.paired_whole_time(layers, starts, ends)
    return layers, starts, ends


def test_two_whole_beats_after_the_key():
    layers, starts, ends = _whole_meter()
    assert ends == [117, 117]
    assert meter.page_meter(layers, starts, {}, ends)[0] == (2, 1, None)


def test_whole_meter_requires_two_aligned_narrow_digits():
    assert _whole_meter(offset=20)[2] == [70, 70]
    assert _whole_meter(width=15)[2] == [70, 70]
    sign = dict(parsed_meter=(2, 2, None))
    _, starts, ends = _whole_meter(existing=sign)
    assert ends == [70, 70]
    assert starts[1]['time'] is sign
