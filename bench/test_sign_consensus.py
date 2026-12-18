"""Check the pitch, stem, and position of a repeated accidental."""

import numpy as np

from scorereader import sign_consensus


def _note(x, place, sign=None, length=64):
    return dict(staff=0, cx=x, cy=100 - 10 * place, place=place, hollow=False, sign=sign,
                stems=[dict(x=x + 12, direction='up', length=length)], tails={'up': 1})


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
