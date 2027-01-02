"""Check time signatures at the start of a system."""
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import meter, starts
from scorereader.layers import staff_lines


def test_wide_handwritten_meter_before_a_change_of_time():
    ink = np.zeros((160, 480), np.uint8)
    staff = dict(rows=[30, 50, 70, 90, 110], space=20, thick=3)
    layers = dict(unfilled=ink)
    after = [dict(x0=320, x1=358, weak=True)]
    # Both digits of the first signature touch the long stroke on the right.
    cv2.line(ink, (105, 30), (105, 110), 1, 4)
    for y in (30, 50, 70, 90):
        cv2.line(ink, (58, y), (105, y), 1, 4)

    def check(first, second, bars):
        with patch.object(meter, 'read_meter', side_effect=[second, first]):
            return meter._wide_meter_pair(layers, staff, 30, bars, after)

    three = ((3, 4, None), 0.92)
    four = ((4, 4, None), 0.95)
    assert check(three, four, [10, 306]) == [dict(x0=56, x1=107), dict(x0=320, x1=358)]
    assert not check(three, four, [10, 210])
    assert not check(three, three, [306])
    assert not check(three, ((4, 4, None), 0.65), [306])
    assert not check(((3, 8, None), 0.95), four, [306])
    cv2.line(ink, (105, 10), (105, 30), 1, 4)
    assert not check(three, four, [306])


def test_five_with_a_closed_lower_loop():
    ink = np.zeros((48, 34), np.uint8)
    cv2.rectangle(ink, (1, 0), (27, 9), 1, -1)
    cv2.rectangle(ink, (1, 6), (6, 22), 1, -1)
    cv2.ellipse(ink, (16, 31), (13, 13), 0, 0, 360, 1, 7)
    assert meter._flat_top_five(ink)
    # A round upper loop closes the open corner.
    cv2.line(ink, (21, 5), (29, 22), 1, 7)
    assert not meter._flat_top_five(ink)


def test_one_quarter_time():
    staff = dict(space=20, rows=[10, 30, 50, 70, 90], thick=1)
    sign = dict(x0=10, x1=55)
    ink = np.zeros((105, 70), np.uint8)
    cv2.putText(ink, '4', (16, 86), cv2.FONT_HERSHEY_TRIPLEX, 1.5, 1, 3)
    cv2.line(ink, (24, 22), (35, 16), 1, 4)
    cv2.line(ink, (35, 15), (35, 46), 1, 7)

    def read(image):
        layers = dict(ink=image, number_ink=image, lines=np.zeros_like(image))
        return meter.read_meter(layers, staff, sign)[0]

    assert read(ink) == (1, 4, None)
    # A single stem lacks the upper stroke. A four has a crossbar below the middle.
    stem = ink.copy()
    stem[:50, :31] = 0
    assert read(stem) != (1, 4, None)
    cv2.line(ink, (24, 36), (42, 36), 1, 4)
    assert read(ink) != (1, 4, None)


def test_seven_touches_the_middle_staff_line():
    # A single row of ink from the staff line extends the foot of the seven.
    ink = np.zeros((40, 30), np.uint8)
    ink[:7, :] = 1
    cv2.line(ink, (27, 5), (10, 33), 1, 6)
    ink[30:, 7:16] = 1
    ink[-1, 7:25] = 1
    allowed = ('2', '7')
    assert '7' in meter._digit_scores(ink, allowed)
    # With white space under the digit, the extra ink belongs to the digit.
    separated = np.pad(ink, ((0, 2), (0, 0)))
    assert '7' not in meter._digit_scores(separated, allowed)
    ink[-2, 7:25] = 1
    assert '7' not in meter._digit_scores(ink, allowed)


def test_seven_quarter_and_eighth_signatures():
    staff = dict(space=20, rows=[10, 30, 50, 70, 90], thick=1)
    sign = dict(x0=10, x1=55)
    for bottom in (4, 8):
        ink = np.zeros((105, 70), np.uint8)
        cv2.line(ink, (17, 15), (45, 15), 1, 6)
        cv2.line(ink, (45, 15), (26, 46), 1, 6)
        cv2.putText(ink, str(bottom), (16, 86), cv2.FONT_HERSHEY_TRIPLEX, 1.5, 1, 3)
        layers = dict(ink=ink, number_ink=ink, lines=np.zeros_like(ink))
        assert meter.read_meter(layers, staff, sign)[0] == (7, bottom, None)
        # A wide foot makes a two, even when the top looks like a seven.
        cv2.line(ink, (17, 46), (45, 46), 1, 6)
        assert not meter._seven(ink[12:50, 14:49])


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


def _meter_after_flats(count):
    ink = np.zeros((240, 480), np.uint8)
    staff = dict(x0=40, x1=450, space=20, thick=3, rows=[80 + 20 * i for i in range(5)],
                 system=0, number=0, top=0, bottom=230)
    for y in staff['rows']:
        cv2.line(ink, (40, y), (450, y), 1, 2)
    for n, place in enumerate([-2, 1, -3][:count]):
        x, y = 80 + 20 * n, 120 - 10 * place
        cv2.line(ink, (x, y - 35), (x, y + 8), 1, 3)
        cv2.ellipse(ink, (x + 5, y), (5, 7), 35, 0, 360, 1, 3)
    for k, digit in enumerate('34'):
        cv2.putText(ink, digit, (178, 118 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.9, 1, 4)
    lines = staff_lines(ink, [staff])
    layers = dict(ink=ink, lines=lines, bare=ink & (1 - lines), staves=[staff], space=20, grey=255 - 255 * ink)
    with patch.object(starts.headnet, 'weights', return_value=None):
        return starts.read_start(layers, 0)


def test_meter_after_a_clipped_bass_clef():
    for count in (2, 3):
        row = _meter_after_flats(count)
        assert row['key'] == -count
        assert row['key_clef'] == 'F'
        assert row['end'] < row['time']['x0']


def test_one_flat_cannot_identify_a_meter_in_place_of_a_clef():
    row = _meter_after_flats(1)
    assert row['clef'] == 'F'
    assert row['key'] == 0
