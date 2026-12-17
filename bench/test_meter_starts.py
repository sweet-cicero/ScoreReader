"""Check time signatures at the start of a system."""
from unittest.mock import patch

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
