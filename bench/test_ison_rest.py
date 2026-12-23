"""Check a quarter rest above a low sustained note."""
from fractions import Fraction

from scorereader import reader, rests
from scorereader.music import build_staff


def pickup():
    rest = dict(kind='quarter', x=65, x0=55, x1=75, top=16, bottom=76, length=Fraction(1))
    cols = []
    for x, pitch in [(60, -5), (144, -2), (218, 0), (282, -1)]:
        low = x == 60
        stem = dict(direction='up', x=x + (5 if low else 11), end=18)
        head = dict(cx=x, cy=96, hollow=low, stems=[stem], sign=-1 if pitch == 0 else None)
        cols.append([dict(x=x, voice=1, head=head, place=pitch, stem_x=stem['x'], length=Fraction(2 if low else 1))])
    return cols, rest


def test_melody_starts_after_the_rest():
    cols, rest = pickup()
    staff = dict(x0=0, x1=360)
    plan, leftover = reader._insert_shared_rests(staff, [cols], [], [rest], 20)
    assert not leftover
    bar, = build_staff(staff, [], [], 'G', 2, 20, plan)
    low, = [n for n in bar if n['voice'] == 2]
    assert low['onset'] == 0 and low['length'] == 4
    flat, = [n for n in bar if n.get('alter') == -1]
    assert flat['voice'] == 1 and flat['onset'] == 2


def test_short_pickup():
    cols, rest = pickup()
    cols = cols[:2]
    cols[0][0]['head']['stems'] = []
    assert rests.rest_above_ison(cols, rest, 20, None)
    assert cols[0][0]['length'] == 2
    assert cols[0][1]['rest'] and cols[0][1]['voice'] == 1


def test_keep_real_stems_and_separate_rests():
    for reason in ('other voice', 'real stem', 'separate rest', 'wrong meter'):
        cols, rest = pickup()
        if reason == 'other voice':
            cols[1][0]['voice'] = 2
        if reason == 'real stem':
            cols[0][0]['head']['stems'][0]['x'] = 71
        if reason == 'separate rest':
            rest['x'] = 36
        assert not rests.rest_above_ison(cols, rest, 20, 3 if reason == 'wrong meter' else 4)
        assert cols[0][0]['length'] == 2


def test_melody_note_at_the_right_of_a_diamond_has_its_own_stem():
    from scorereader.drone import _diamond_neighbor

    cue = dict(x=100)
    note = dict(cx=126, cy=80, stems=[dict(direction='up', x=144, end=31)])
    assert _diamond_neighbor(note, cue, 20)
    note['stems'][0].update(x=124, end=64)
    assert not _diamond_neighbor(note, cue, 20)


def test_diamond_and_flat_do_not_add_a_half_note():
    from scorereader.drone import separate_diamonds

    cue = dict(x=100, place=-2)
    note = dict(staff=0, cx=167, place=-1, hollow=False, sign=-1)
    for stem in [dict(direction='up', x=123, end=34), dict(direction='down', x=107, end=102)]:
        part = dict(staff=0, cx=122, cy=80, place=-1, hollow=True, stems=[stem])
        heads = [part, note]
        separate_diamonds([dict(space=20)], heads, {0: [dict(cue, x=40)]})
        assert heads == [part, note]
        separate_diamonds([dict(space=20)], heads, {0: [cue]})
        assert heads == [note]


def test_repeated_opening_cues_with_one_displaced_sharp():
    from scorereader.drone import opening_isons

    staves = [dict(space=20, x0=0) for _ in range(4)]
    letters = {i: [] for i in range(4)}
    letters[0].append(dict(x=490, place=-5))
    heads = []
    for i in range(4):
        cue = dict(staff=i, place=-5, hollow=True, cx=95, stems=[])
        if i == 2:
            cue['stems'] = [dict(direction='up', x=108)]
        heads.append(cue)
        heads.extend(dict(staff=i, place=-3, hollow=False, cx=x, stems=[dict(direction='up', x=x + 11)],
                          sign=1 if i == 2 else None) for x in [131, 204, 286])
    # A bar in the middle of the line prevents the reader from using it as evidence.
    assert not opening_isons(staves, heads, {1: [174]}, letters)
    lifted = opening_isons(staves, heads, {}, letters)
    assert len(lifted) == 4
    assert [mark['x'] for mark in letters[0]] == [131, 490]
    assert not letters[2][0]['head']['stems']
    assert heads[9]['sign'] == 1


def test_brackets_around_an_ison_do_not_make_a_natural():
    import numpy as np
    from scorereader.drone import bracketed_isons

    ink = np.zeros((180, 180), dtype=np.uint8)
    holes = np.zeros_like(ink)
    for y in (40, 130):
        holes[y - 4:y + 5, 53:68] = 1
        ink[y - 16:y + 17, 36:39] = 1
        ink[y - 16:y + 17, 80:83] = 1
    cue = dict(staff=1, cx=60, cy=130, x0=45, x1=75, y0=120, y1=140, hollow=True, place=-3,
               stems=[dict(direction='down')], tails={'down': 1})
    note = dict(staff=1, cx=100, cy=130, place=-3, hollow=False, tails={'up': 0}, sign=0)
    first = dict(cue, staff=0, cy=40, y0=30, y1=50)
    breves = [first, dict(first, place=-4), dict(first, place=-6)]
    layers = dict(bare=ink, holes=holes, space=20, staves=[dict(space=20)] * 2, ocr_breves=breves)
    letters = {0: [dict(x=60, place=-3)]}
    assert not bracketed_isons(layers, [cue, note], {1: [87]}, letters)
    ink[114:147, 36:39] = 0
    assert not bracketed_isons(layers, [cue, note], {}, letters)
    ink[114:147, 36:39] = 1
    first['place'] = -5
    assert not bracketed_isons(layers, [cue, note], {}, letters)
    assert note['sign'] == 0 and 1 not in letters
    first['place'] = -3
    assert bracketed_isons(layers, [cue, note], {}, letters) == [cue]
    assert note['sign'] is None
    assert letters[1][0]['place'] == -3 and letters[1][0]['x'] == 100
    assert not letters[1][0]['head']['stems']


def test_an_ison_letter_can_contain_a_false_open_head():
    from scorereader.drone import without_letter_heads

    glyph = dict(letter='D', x0=90, x1=130, y0=30, y1=58)
    letters = {i: [dict(head=glyph)] for i in (0, 1)}
    head = dict(staff=0, place=8, x0=100, x1=122, y0=36, y1=52, from_handdet=True, hollow=True, stems=[])
    heads = [head, dict(head, staff=1)]
    assert without_letter_heads(heads, letters) == []
    for change in (dict(ledgers=[48]), dict(x0=84), dict(stems=[dict(direction='down')]), dict(sign=0)):
        pair = [head, dict(heads[1], **change)]
        assert without_letter_heads(pair, letters) == pair


def test_low_openings_and_an_ison_change_before_a_written_unison():
    from scorereader.drone import opening_isons

    staves = [dict(space=20, x0=0) for _ in range(5)]
    heads = []
    for i in range(5):
        heads.append(dict(staff=i, place=-5 - i % 2, cx=120, hollow=True, stems=[]))
        heads.extend(dict(staff=i, place=-3, cx=x, hollow=False, stems=[dict(direction='up')])
                     for x in (180, 260, 340))
    cue = dict(staff=4, place=-5, cx=410, hollow=True, stems=[])
    unison = dict(staff=4, place=-5, cx=460, hollow=False, stems=[dict(direction='up'), dict(direction='down')])
    heads.extend([cue, unison])
    letters = {i: [] for i in range(5)}
    assert not opening_isons(staves, heads[:-2], {}, letters)
    assert not opening_isons(staves, heads, {4: [430]}, letters)
    assert not opening_isons(staves, heads[8:], {}, letters)
    assert not any(letters.values())
    heads[3]['stems'].append(dict(direction='down'))
    lifted = opening_isons(staves, heads, {}, letters)
    assert len(lifted) == 6 and lifted[-1] is cue
    assert letters[0][1] == dict(x=340, stop_ison=True)
    assert letters[1][0]['place'] == -6
    assert [m['x'] for m in letters[4]] == [180, 460]
    assert letters[4][1]['stop_ison']


def test_isolated_low_whole_note_stays_in_the_music():
    from scorereader.drone import opening_isons

    staves = [dict(space=20, x0=0) for _ in range(4)]
    letters = {0: [dict(x=290, place=-5)]}
    heads = [dict(staff=0, place=-5, hollow=True, cx=60, stems=[])]
    heads.extend(dict(staff=0, place=0, hollow=False, cx=x, stems=[dict(direction='up')]) for x in (94, 164, 225))
    assert not opening_isons(staves, heads, {}, letters)
    assert len(letters[0]) == 1


def test_printed_breves_below_the_melody_need_both_pairs_of_strokes():
    import numpy as np
    from scorereader.drone import _printed_breves

    ink = np.zeros((300, 320), np.uint8)
    layers = dict(staves=[dict(space=20)] * 2, bare=ink)
    heads = []
    for i, y in enumerate((80, 220)):
        heads.append(dict(staff=i, cx=100, cy=y, x0=82, x1=118, place=-6, hollow=True,
                          stems=[dict(direction='up')] if not i else []))
        heads.append(dict(staff=i, cx=154, cy=y - 20, place=-4, hollow=False, stems=[dict(direction='up')]))
        for x in (76, 83, 117, 124):
            ink[y - 14:y + 15, x] = 1
    cues = _printed_breves(layers, heads)
    assert [cues[i][0]['place'] for i in (0, 1)] == [-6, -6]
    ink[200:, 124] = 0
    assert not _printed_breves(layers, heads)
