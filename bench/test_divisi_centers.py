"""Keep separate pitches for two filled noteheads with opposite stems."""
from scorereader import reader


def _heads():
    upper = dict(cx=100, cy=80, y0=69, y1=91, hollow=False, stems=[dict(direction='up')])
    lower = dict(cx=99, cy=102, y0=92, y1=113, hollow=False, stems=[dict(direction='down')])
    return upper, lower


def test_opposite_stems_on_separate_thirds():
    upper, lower = _heads()
    assert reader._distinct_filled_heads(upper, lower, 20)
    assert reader._distinct_filled_heads(lower, upper, 20)


def test_shared_head_and_split_ink():
    upper, lower = _heads()
    assert not reader._distinct_filled_heads(upper, dict(upper, stems=lower['stems']), 20)
    assert not reader._distinct_filled_heads(upper, dict(lower, y0=84), 20)
    assert not reader._distinct_filled_heads(upper, dict(lower, y1=98), 20)
    assert not reader._distinct_filled_heads(upper, dict(lower, hollow=True), 20)
    assert not reader._distinct_filled_heads(upper, dict(lower, stems=upper['stems']), 20)
