"""Check printed fermatas, ison cues, and voices that share one rhythm."""
from fractions import Fraction

from scorereader import markings, vector


def _event(x, pitch, stem, *, lyric=None, whole=False, breve=False, voice=1):
    return dict(x=x, place=pitch, stem_x=stem, voice=voice, length=8 if breve else 4 if whole else 1,
                head=dict(hollow=whole or breve, whole=whole or breve, breve=breve, lyric=lyric))


def test_one_syllable_for_two_whole_notes_in_unison():
    first = _event(80, -4, None, whole=True, lyric='man.')
    second = _event(91, -4, None, whole=True)
    plan = [[[first], [second]]]
    marks, = vector._drones(plan, [], 5)
    assert plan == [[[first]]]
    assert marks == [dict(second, x=first['x'])]
    second['head']['lyric'] = 'O'
    plan = [[[first], [second]]]
    assert vector._drones(plan, [], 5) == [[]]
    assert len(plan[0]) == 2


def test_octave_ison_below_the_opening_note():
    note = _event(80, -1, 83, lyric='O')
    high = _event(89, -2, None, breve=True)
    low = _event(89, -9, None, breve=True)
    following = _event(101, 0, 104, lyric='Ho-')
    plan = [[[note], [high, low], [following]]]
    assert vector._drones(plan, [], 5) == [[dict(low, x=80)]]
    assert plan == [[[note], [following]]]
    high['head']['lyric'] = 'word'
    plan = [[[note], [high, low], [following]]]
    vector._drones(plan, [], 5)
    assert high in plan[0][1]


def test_pair_of_holds_on_release_notes():
    def note(x, size, hollow=False):
        return dict(staff=0, cx=x, cy=100, small=size, hollow=hollow, stems=[{}], gap=6)

    heads = [note(80, 24, True), note(100, 16), note(114, 16)]
    holds = [dict(mark='fermata', x=x, y=y) for x, y in [(80, 116), (100, 80), (114, 80)]]
    assert vector._release_graces(heads, [[122]], {0: 24}, holds) == {id(h) for h in heads[1:]}
    assert not vector._release_graces(heads, [[122]], {0: 24}, holds[:-1])
    assert not vector._release_graces(heads, [[92, 122]], {0: 24}, holds)
    heads[2]['small'] = 24
    assert not vector._release_graces(heads, [[122]], {0: 24}, holds)


def test_held_rest_under_an_upper_ledger_note():
    notes = [dict(onset=0, length=1, voice=1, place=6, x=100), dict(onset=1, length=1, voice=2, place=4, x=125)]
    rests = vector._held_rests(notes, [], {101: Fraction(1)}, 6)
    assert rests == [dict(x=101, onset=0, voice=2, length=1)]
    mark = dict(mark='fermata', x=99.8, fermata_inverted=True)
    _, held = markings._target([dict(notes=notes, rests=rests)], mark, 'below', 6)
    assert held is rests[0]
    notes[1]['onset'] = 0
    assert not vector._held_rests(notes, [], {101: Fraction(1)}, 6)


def test_single_printed_hold_over_a_moving_voice():
    bars = [dict(notes=[dict(x=100, voice=1, onset=0, length=2),
                        dict(x=100, voice=2, onset=0, length=1),
                        dict(x=130, voice=2, onset=1, length=1)])]
    staff = dict(x0=20, x1=180, lines=[80, 86, 92, 98, 104], gap=6)
    top = dict(mark='fermata', x=130, y=70)
    bottom = dict(mark='fermata', x=130, y=116, fermata_inverted=True)
    single, = markings.attach([staff], {0: bars}, [top])
    assert single['voice'] == 2 and single['onset'] == 1
    pair = markings.attach([staff], {0: bars}, [top, bottom])
    assert [(m['voice'], m['onset']) for m in pair] == [(1, 0), (2, 1)]


def test_one_stem_per_chord():
    chord = [_event(80, 2, 77), _event(80, 4, 77)]
    bar = [chord, [_event(112, -2, None, whole=True)]]
    assert vector._single_rhythm(bar, [145], 6)
    assert not vector._single_rhythm(bar, [81], 6)
    assert not vector._single_rhythm(bar, [96], 6)
    assert not vector._single_rhythm(bar, [50], 6)
    assert vector._single_rhythm(bar, [50], 6, [70])
    chord[0]['head']['tie_stop'] = True
    assert not vector._single_rhythm(bar, [], 6)
    chord[0]['head']['tie_stop'] = False
    chord[1]['stem_x'] = 83
    assert not vector._single_rhythm(bar, [], 6)
