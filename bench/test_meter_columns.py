"""Check simultaneous notes after a change of meter."""
from fractions import Fraction
import io

from bench.test_abc_roundtrip import musicxml_to_parts, parse_abc
from scorereader.abc_export import to_abc
from scorereader.music import build_staff, musicxml, staff_columns


STAFF = dict(x0=0, x1=2000, rows=[40, 60, 80, 100, 120], space=20)
FOUR = (4, 4, None)


def _heads(start, offset=24):
    def head(x, place, stem, *, tails=0, dot=False, hollow=False):
        direction = 'up' if stem > 0 else 'down'
        x += start
        return dict(cx=x, cy=80 - 10 * place, x0=x - 20, x1=x + 20, place=place, hollow=hollow,
                    stems=[dict(direction=direction, x=x + stem)], tails={direction: tails}, dot=dot)

    return [head(60, 6, 16, dot=True), head(85, -1, -18, hollow=True), head(126, 5, 16, tails=1),
            head(194, 4, 17), head(194 + offset, 0, -20, hollow=True),
            head(279, 3, 16, tails=1), head(330, 4, 16, tails=1)]


def test_new_meter_aligns_the_lower_staff_with_the_upper_staff():
    parts = []
    for clef, offset in [('G', 2), ('F', 24)]:
        heads = _heads(400, offset)
        plan = staff_columns(STAFF, heads, [400], 20, meter_changes=[(404, FOUR)])
        notes, = build_staff(STAFF, heads, [400], clef, 0, 20, plan)
        parts.append([dict(notes=notes, clef=clef, key=0, time=FOUR)])
    expected = {1: [0, Fraction(3, 2), 2, 3, Fraction(7, 2)], 2: [0, 2]}
    for score in (parts, musicxml_to_parts(io.StringIO(musicxml(parts)))[0]):
        for bar, in score:
            assert max(n['onset'] + n['length'] for n in bar['notes']) == 4
            for voice, beats in expected.items():
                assert [n['onset'] for n in bar['notes'] if n['voice'] == voice] == beats
    voices = parse_abc(to_abc(parts))['voices']
    for staff in (1, 2):
        for voice, beats in expected.items():
            bar, = voices[f'P{staff}V{voice}']['bars']
            assert bar['duration'] == 4
            assert [ev['onset'] for ev in bar['pitched_events']] == beats


def test_meter_change_applies_across_empty_bars_and_stops_at_the_next_change():
    heads = _heads(0) + _heads(800) + _heads(1200) + _heads(1600)
    plan = staff_columns(STAFF, heads, [400, 800, 1200, 1600], 20, bar_beats=Fraction(6),
                         meter_changes=[(395, FOUR), (1605, (6, 4, None))])
    assert [len(bar) for bar in plan] == [6, 5, 5, 6]


def _melody(beats, *, separate=False, tied=False, different_tip=False, shorter=False):
    def head(x, place, direction):
        dx = 12 if direction == 'up' else -12
        stem = dict(x=x + dx, direction=direction, end=20 if dx > 0 else 175)
        return dict(cx=x, cy=80 - 10 * place, x0=x - 12, x1=x + 12, place=place,
                    hollow=False, stems=[stem], tails={}, dot=False)

    heads = [head(80, 1, 'down'), head(84 if separate else 80, -3, 'down'),
             head(170, 0, 'down'), head(260, -2, 'up')]
    heads[0]['tie_stop'] = tied
    if different_tip:
        heads[1]['stems'][0]['end'] += 40
    if shorter:
        heads[1]['tails']['down'] = 1
    plan = staff_columns(STAFF, heads, [320], 20, bar_beats=Fraction(beats))
    notes, = build_staff(STAFF, heads, [320], 'G', 0, 20, plan)
    return notes


def test_shared_stem_chord_uses_one_beat_before_a_change_of_stem_direction():
    parts = [[dict(notes=_melody(3), clef='G', key=0, time=(3, 4, None))]]
    for score in (parts, musicxml_to_parts(io.StringIO(musicxml(parts)))[0]):
        notes = score[0][0]['notes']
        assert [n['voice'] for n in notes] == [1, 1, 1, 1]
        assert [n['onset'] for n in notes] == [0, 0, 1, 2]
    voices = parse_abc(to_abc(parts))['voices']
    assert list(voices) == ['P1']
    bar, = voices['P1']['bars']
    assert [(ev['onset'], len(ev['notes'])) for ev in bar['pitched_events']] == [(0, 2), (1, 1), (2, 1)]


def test_keep_two_voices_for_a_long_bar_separate_stems_or_an_opening_tie():
    for notes in (_melody(2), _melody(3, separate=True), _melody(3, tied=True),
                  _melody(3, different_tip=True), _melody(3, shorter=True)):
        assert {n['voice'] for n in notes} == {1, 2}
