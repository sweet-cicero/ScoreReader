"""Check the voices of a piano line at a page break."""
from copy import deepcopy

import pytest

from bench.test_choir_voices import note
from scorereader import ties
from scorereader.choir_voices import normalize
from scorereader.hymn import _page_ties


def _pages(chord):
    pitches = [(2, 53, 1)]
    if chord:
        pitches.append((-2, 47, 2))
    heads = [dict(cx=140 + i, place=p, staff=7, resolved_alter=0, tie_out=True)
             for i, (p, _, _) in enumerate(pitches)]
    previous = [note(0, v, 4, place=p, midi=m, x=h['cx'], tie_start=True)
                for (p, m, v), h in zip(pitches, heads, strict=True)]
    first = [note(0, length=2, place=p, midi=m, tie_stop=True) for p, m, _ in pitches]
    first.append(note(2, length=2, place=1, midi=52))
    return heads, [dict(notes=previous)], [dict(notes=first)]


def _carry(heads, before):
    return ties.outgoing(heads, list(range(8)), [[] for _ in range(7)] + [before])


@pytest.mark.parametrize('chord', [False, True])
def test_continue_the_same_voice_after_an_incoming_tie(chord):
    heads, before, after = _pages(chord)
    bar = after[0]['notes']
    normalize([bar], 7, 8, [(6, 7)], _carry(heads, before))
    assert [n['voice'] for n in bar] == ([1, 2, 1] if chord else [1, 1])
    _page_ties(before, after)
    assert all(n['tie_start'] for n in before[0]['notes'])
    assert all(n['tie_stop'] for n in bar[:-1])


def test_omit_unconfirmed_or_ambiguous_voice_numbers():
    heads, before, _ = _pages(False)
    heads.append(dict(staff=7, place=-1, cx=173, tie_out=True))
    heads.append(dict(staff=7, place=0, cx=202))
    prior = before[0]['notes'][0]
    expected = [[7, 2, 0], [7, -1]]
    assert _carry(heads, before + [dict(notes=[])]) == expected
    assert _carry(heads, [dict(notes=[prior, dict(prior, voice=2)])]) == expected
    for change in [dict(tie_start=False), dict(x=212), dict(place=-3)]:
        assert _carry(heads, [dict(notes=[dict(prior, **change)])]) == expected


def test_keep_the_original_voices_without_a_clear_step_or_matching_ties():
    heads, before, after = _pages(True)
    carry = _carry(heads, before)
    for incoming in ([], [c[:3] for c in carry], carry[:1], [carry[0], *carry], [[6, *c[1:]] for c in carry]):
        bar = deepcopy(after[0]['notes'])
        normalize([bar], 7, 8, [(6, 7)], incoming)
        assert [n['voice'] for n in bar] == [2, 2, 2]
    for i, change in [(0, dict(midi=54)), (0, dict(tie_stop=False)), (1, dict(tie_start=True)),
                      (1, dict(length=1)), (1, dict(head=note(0, direction='up')['head'])),
                      (2, dict(rest=True)), (2, dict(tie_start=True)), (2, dict(onset=3)),
                      (2, dict(place=0)), (2, dict(slur_stop=True))]:
        bar = deepcopy(after[0]['notes'])
        bar[i].update(change)
        normalize([bar], 7, 8, [(6, 7)], carry)
        assert [n['voice'] for n in bar] == [2, 2, 2]
