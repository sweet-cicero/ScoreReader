"""Check a tied quarter note before a printed rest."""

from fractions import Fraction

from scorereader import grammar


def _resolve(*, tied=True, confidence=0.99, same_pitch=True):
    first = dict(x=120, voice=1, place=0, length=Fraction(2), head=dict(hollow=True, tie_start=tied))
    last = dict(x=240, voice=1, place=0 if same_pitch else 1, length=Fraction(2), agreed=True,
                head=dict(hollow=True, hole=0, symnet=[confidence, 0.01, 0, 0],
                          notenet=dict(kind=[0.99, 0.01, 0, 0]), tie_stop=tied))
    plans = {0: [[[first], [last]], [[dict(first, x=450, length=Fraction(4))]]],
             1: [[[dict(first)], [dict(first, x=240)]]]}
    rest = dict(staff=0, x=310, middle=0.1, kind='quarter', length=Fraction(1), prob=0.99)
    grammar.solve_system_durations(plans, {0: [380], 1: [380]}, 20, [rest], meter=(4, 4, None))
    return last


def test_printed_rest_completes_the_bar():
    note = _resolve()
    assert note['length'] == 1
    assert not note['head']['hollow']


def test_keep_half_note_without_a_tie_or_clear_filled_head():
    assert _resolve(tied=False)['length'] == 2
    assert _resolve(same_pitch=False)['length'] == 2
    assert _resolve(confidence=0.4)['length'] == 2
