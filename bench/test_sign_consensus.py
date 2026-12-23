"""Check the pitch, stem, and position of a repeated accidental."""

import numpy as np

from scorereader import sign_consensus


def _note(x, place, sign=None, length=64):
    return dict(staff=0, cx=x, cy=100 - 10 * place, place=place, hollow=False, sign=sign,
                stems=[dict(x=x + 12, direction='up', length=length)], tails={'up': 1})


def test_repeated_ledger_sharp():
    import cv2

    def read(case):
        ink = np.zeros((260, 480), np.uint8)
        notes = [_note(180, -6), _note(420, -6, 1)]
        for note in notes:
            note.update(ledgers=[160], tails={'down': 0})
            x = note['cx'] - 70
            if case == 'empty' and note is notes[0]:
                continue
            for shift in (-6, 6):
                cv2.line(ink, (x + shift - 6, 177), (x + shift + 6, 143), 1, 3)
                cv2.line(ink, (x - 17, 163 + shift), (x + 17, 157 + shift), 1, 3)
            if case == 'closed' and note is notes[0]:
                ink[153:168, x - 8:x + 8] = 1
        if case == 'flat':
            notes[0]['sign'] = -1
        if case == 'other pitch':
            notes[1]['place'] = -8
        sign_consensus._ledger_pairs(ink, dict(space=20), notes)
        return notes[0]['sign']

    assert read('sharp') == 1
    assert read('flat') == -1
    for case in ('empty', 'closed', 'other pitch'):
        assert read(case) is None, case


def test_pencil_natural_before_the_ledger_line():
    import cv2

    note = dict(_note(230, -6), ledgers=[160], tails={'down': 0})

    def read(kind):
        grey = np.full((300, 350), 255, np.uint8)
        cv2.line(grey, (186, 160), (265, 160), 0, 7)
        color = 12 if kind == 'ink' else 175
        cv2.line(grey, (140, 148), (135, 195), color, 4)
        cv2.line(grey, (160, 159), (155, 209), color, 4)
        for y in (174, 189):
            cv2.line(grey, (138, y), (158, y - 7), color, 5)
        if kind == 'sharp':
            cv2.line(grey, (160, 140), (155, 209), color, 5)
            cv2.line(grey, (140, 148), (135, 220), color, 5)
        if kind == 'gap':
            grey[167:177, 142:155] = 255
        return sign_consensus._pencil_natural(grey, note, 32)

    assert read('natural')
    assert not read('ink')
    assert not read('sharp')
    assert not read('gap')
    note['sign'] = 1
    assert not read('natural')


def _scene():
    bare = np.zeros((216, 360), np.uint8)
    bare[89:146, 235:241] = 1
    bare[89:146, 244:250] = 1
    bare[109:115, 229:256] = bare[126:132, 229:256] = 1
    staff = dict(rows=[60, 80, 100, 120, 140], space=20, x0=0)
    return dict(bare=bare, grey=255 - bare * 255, staves=[staff]), [_note(85, -2, 1), _note(280, -2)]


def _votes(layers, sites):
    votes = np.zeros((len(sites), 3, 3))
    for j, (_, x, y) in enumerate(sites):
        if abs(x - 243) < 2:
            votes[j, :, 0 if y > 110 else 2] = 0.98
    yield votes


def test_faint_sharps_on_the_same_pitch(monkeypatch):
    layers, _ = _scene()
    layers['_handwritten_page'] = True
    layers['staves'].append(dict(layers['staves'][0]))
    ink = layers['bare']
    ink[:] = 0
    first, second = _note(140, -3), _note(240, -3)
    rows = {0: [first, second], 1: [_note(125, -3, 1), _note(242, -3, 1)]}
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(0))
    for x in (110, 210):
        ink[116:137, x - 4:x - 2] = ink[116:137, x + 2:x + 4] = 1
        ink[121:123, x - 7:x + 7] = ink[130:132, x - 7:x + 7] = 1
        sign_consensus._faint_sharps(layers, rows)
        assert first['sign'] == second['sign'] == (None if x == 110 else 1)
    first['sign'] = second['sign'] = None
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(2))
    sign_consensus._faint_sharps(layers, rows)
    assert first['sign'] is second['sign'] is None
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(0))
    rows[1].pop()
    sign_consensus._faint_sharps(layers, rows)
    assert first['sign'] is second['sign'] is None


def test_matching_sharps_in_adjacent_parts(monkeypatch):
    layers, heads = _scene()
    staff = dict(layers['staves'][0], system=0)
    layers['staves'] = [staff, dict(staff, system=1)]
    heads.extend(dict(_note(x, 3, 1), staff=1) for x in (90, 275))
    monkeypatch.setattr(sign_consensus, '_votes', _votes)
    sign_consensus.parallel(layers, heads)
    assert heads[1]['sign'] is None
    layers['staves'][1]['system'] = 0
    heads[2]['place'] = 2
    sign_consensus.parallel(layers, heads)
    assert heads[1]['sign'] is None
    heads[2]['place'] = 3
    sign_consensus.parallel(layers, heads)
    assert heads[1]['sign'] == 1
    heads[1]['sign'] = 0
    sign_consensus.parallel(layers, heads)
    assert heads[1]['sign'] == 0


def test_matching_notes_without_a_local_sharp(monkeypatch):
    layers, heads = _scene()
    staff = dict(layers['staves'][0], system=0)
    layers['staves'] = [staff, staff]
    heads.extend(dict(_note(x, 3, 1), staff=1) for x in (90, 275))
    layers['bare'].fill(0)
    monkeypatch.setattr(sign_consensus, '_votes', lambda layers, sites: [np.zeros((len(sites), 3, 3))])
    sign_consensus.parallel(layers, heads)
    assert heads[1]['sign'] is None


def test_repeated_sharp_requires_ink_and_model_support(monkeypatch):
    layers, heads = _scene()
    monkeypatch.setattr(sign_consensus.classify, 'load_acc_weights', lambda: None)
    sign_consensus.recover(layers, heads)
    assert heads[-1]['sign'] is None
    monkeypatch.setattr(sign_consensus, '_votes', _votes)
    layers['bare'][:] = 0
    sign_consensus.recover(layers, heads)
    assert heads[-1]['sign'] is None


def test_short_stroke_on_sharp_does_not_add_a_beat(monkeypatch):
    monkeypatch.setattr(sign_consensus, '_votes', _votes)
    layers, heads = _scene()
    first, target = heads
    heads.extend([_note(243, -1, length=35), _note(190, -2)])
    sign_consensus.recover(layers, heads)
    assert [h['cx'] for h in heads] == [85, 280, 190]
    assert first['sign'] == target['sign'] == 1
    assert heads[-1]['sign'] is None


def test_adjacent_sharp_and_natural_have_separate_stems(monkeypatch):
    monkeypatch.setattr(sign_consensus, '_votes', _votes)
    layers, heads = _scene()
    lower = heads[1]
    upper = _note(280, 0)
    heads.append(upper)
    layers['bare'][120:190, 267:270] = 1
    sign_consensus.recover(layers, heads)
    assert (lower['sign'], upper['sign']) == (1, 0)
    assert lower['tails'] == {'down': 1}
    assert upper['tails'] == {'up': 1}


def test_nearby_marked_head_keeps_its_sign(monkeypatch):
    monkeypatch.setattr(sign_consensus, '_votes', _votes)
    layers, heads = _scene()
    heads.append(_note(245, -2, 1))
    sign_consensus.recover(layers, heads)
    assert [h['sign'] for h in heads] == [1, None, 1]


def test_sharp_moves_only_to_a_better_match_at_the_same_position(monkeypatch):
    def votes(layers, sites):
        scores = next(_votes(layers, sites))
        scores[:, :, 0] += scores[:, :, 2] * 0.35
        scores[:, :, 2] = 0
        yield scores

    monkeypatch.setattr(sign_consensus, '_votes', votes)
    layers, heads = _scene()
    heads.append(_note(280, 0, 1))
    sign_consensus.recover(layers, heads)
    assert [h['sign'] for h in heads] == [1, 1, None]


def test_flat_bowl_and_grace_note(monkeypatch):
    def flat(layers, sites):
        scores = np.zeros((len(sites), 3, 3))
        scores[:, :, 1] = 0.98
        yield scores

    monkeypatch.setattr(sign_consensus, '_votes', flat)
    layers, heads = _scene()
    ink = layers['bare']
    ink[:] = 0
    ink[88:128, 241:244] = ink[111:115, 241:256] = 1
    ink[113:121, 253:256] = ink[121:125, 244:253] = 1
    sign_consensus.isolated(layers, heads, {}, [dict(staff=0, cx=263)])
    assert heads[1]['sign'] is None
    sign_consensus.isolated(layers, heads, {}, [])
    assert heads[1]['sign'] == -1


def test_natural_stem_does_not_delay_the_next_note():
    layers, heads = _scene()
    note = heads[1]
    note.update(sign=0, stems=[dict(direction='down', x=259, length=28)], tails={'down': 0})
    layers['bare'][56:121, 291:294] = 1
    sign_consensus.isolated(layers, heads, {}, [])
    assert note['tails'] == {'up': 0}
    assert note['stems'][0]['direction'] == 'up'


def test_natural_above_the_wrong_space_requires_a_notehead():
    layers, heads = _scene()
    note = _note(280, 1)
    note.update(hollow=True, stems=[dict(direction='up', x=298, end=30)])
    staff = layers['staves'][0]
    assert not sign_consensus._shifted_head(layers['bare'], note, staff, heads, True)
    assert (note['place'], note['hollow']) == (1, True)
    layers['bare'][92:109, 278:297] = 1
    assert sign_consensus._shifted_head(layers['bare'], note, staff, heads, True)
    assert (note['place'], note['hollow']) == (0, False)


def _unanimous(sign):
    def vote(layers, sites):
        votes = np.zeros((len(sites), 3, 3))
        votes[:, :, sign] = 0.98
        yield votes
    return vote


def test_confirm_opening_sign_with_matching_naturals(monkeypatch):
    layers, _ = _scene()
    layers['bare'][88:112, 95:101] = 1
    layers['bare'][95:108, 95:111] = 1
    notes = [_note(130, 0), _note(200, 0, 0), _note(270, 1, 0)]
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(2))
    sign_consensus.repeated(layers, notes)
    assert notes[0]['sign'] is None
    notes.append(_note(340, 0, 0))
    sign_consensus.repeated(layers, notes)
    assert notes[0]['sign'] == 0


def test_flat_after_an_eighth_note_over_an_ison(monkeypatch):
    import cv2

    layers, _ = _scene()
    bare = layers['bare']
    bare[:] = 0
    notes = [_note(152, 0), _note(200, 1), _note(260, 0, -1), _note(320, 0, -1)]
    for h in notes[:2]:
        h['tails'] = {'up': 2}
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(1))
    cv2.ellipse(bare, (89, 149), (14, 7), 0, 0, 360, 1, 2)
    cv2.ellipse(bare, (84, 110), (10, 7), -35, 0, 360, 1, -1)
    cv2.line(bare, (93, 106), (93, 65), 1, 2)
    cv2.line(bare, (121, 93), (121, 107), 1, 2)
    cv2.ellipse(bare, (126, 103), (5, 4), -30, 0, 360, 1, 2)
    sign_consensus.repeated(layers, notes)
    assert notes[0]['sign'] == -1
    assert len(notes) == 5 and notes[-1]['place'] == -1
    assert notes[-1]['tails'] == {'up': 1}


def test_sharp_below_a_repeated_note_needs_a_down_stem(monkeypatch):
    layers, _ = _scene()
    bare = layers['bare']
    bare[:] = 0
    notes = [_note(84, 0), _note(83, -2, 1), _note(180, 0), _note(281, -2, 1)]
    notes[2]['tails']['up'] = 0
    monkeypatch.setattr(sign_consensus, '_votes', _unanimous(0))
    bare[112:128, 165:190] = 1
    sign_consensus.repeated(layers, notes)
    assert len(notes) == 4
    bare[137:182, 165:169] = 1
    sign_consensus.repeated(layers, notes)
    assert len(notes) == 5 and notes[-1]['sign'] == 1
    assert notes[-1]['place'] == -2 and notes[-1]['tails'] == {'down': 0}
