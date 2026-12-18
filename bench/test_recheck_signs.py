"""Check the ink for accidentals before scan pitch calculation."""

from unittest.mock import patch

import numpy as np

from scorereader import scan_signs


def _flat():
    image = np.zeros((128, 224), np.uint8)
    staff = dict(rows=[24, 44, 64, 84, 104], space=20)
    layers = dict(grey=image, bare=image, staves=[staff])
    note = dict(staff=0, cx=160, cy=64, place=0, sign=-1, stems=[], hollow=True, crisp_page=True)
    return layers, note


def _model_scores(kind, columns):
    def classify(layers, points, weights):
        scores = np.zeros((len(points), 19))
        for i, (_, x, y) in enumerate(points):
            if x in columns and y == 64:
                scores[i, kind] = 0.99
        return scores
    return classify


def test_two_models_confirm_the_accidental():
    for kind, sign in [(9, 1), (10, -1), (11, 0)]:
        layers, note = _flat()
        with patch('scorereader.classify.load_hand_weights', return_value={}), \
                patch('scorereader.classify.load_weights', return_value={}), \
                patch('scorereader.classify.classify_points', side_effect=_model_scores(kind, [125, 130])):
            scan_signs.recover(layers, [note])
        assert note['sign'] == sign


def test_keep_flat_if_only_one_column_supports_the_sharp():
    layers, note = _flat()
    with patch('scorereader.classify.classify_points', side_effect=_model_scores(9, [125])):
        scan_signs.recover(layers, [note])
    assert note['sign'] == -1


def test_keep_flat_if_the_models_disagree():
    layers, note = _flat()
    hand, printed = object(), object()

    def classify(layers, points, weights):
        kind = 9 if weights is hand else 11
        return _model_scores(kind, [125, 130])(layers, points, weights)

    with patch('scorereader.classify.load_hand_weights', return_value=hand), \
            patch('scorereader.classify.load_weights', return_value=printed), \
            patch('scorereader.classify.classify_points', side_effect=classify):
        scan_signs.recover(layers, [note])
    assert note['sign'] == -1


def test_stem_of_previous_note_is_not_a_flat():
    layers, note = _flat()
    ink = layers['bare']
    ink[25:66, 109:113] = 1
    ink[60:68, 92:112] = 1
    with patch('scorereader.classify.load_hand_weights', return_value={}), \
            patch('scorereader.classify.load_weights', return_value={}), \
            patch('scorereader.classify.classify_points', side_effect=_model_scores(10, [])):
        scan_signs.recover(layers, [note])
    assert note['sign'] is None


def test_keep_the_bowl_of_a_flat_with_a_short_stem():
    layers, note = _flat()
    ink = layers['bare']
    ink[46:72, 108:112] = 1
    ink[58:72, 109:125] = 1
    ink[61:68, 112:122] = 0
    assert scan_signs._flat_ink(ink, note['cx'], note['cy'], 20)
    ink[46:72, 108:125] = 0
    assert not scan_signs._flat_ink(ink, note['cx'], note['cy'], 20)


def test_keep_a_closed_flat_well_before_a_chord():
    layers, note = _flat()
    ink = layers['bare']
    ink[34:77, 63:68] = 1
    ink[58:76, 64:83] = 1
    ink[62:71, 68:78] = 0
    assert scan_signs._flat_ink(ink, note['cx'], note['cy'], 20)
    # A loop high above the pitch can belong to the previous note.
    assert not scan_signs._flat_ink(ink, note['cx'], note['cy'] + 21, 20)
    # A separate stem at the same distance does not prove that the page has a flat.
    ink[58:76, 68:83] = 0
    assert not scan_signs._flat_ink(ink, note['cx'], note['cy'], 20)


def test_ledger_line_before_a_note_is_not_a_sharp():
    layers, note = _flat()
    note['sign'] = 1
    ink = layers['bare']
    ink[63:66, 115:170] = 1
    with patch('scorereader.classify.load_hand_weights', return_value={}), \
            patch('scorereader.classify.load_weights', return_value={}), \
            patch('scorereader.classify.classify_points', side_effect=_model_scores(9, [])):
        scan_signs.recover(layers, [note])
        assert note['sign'] is None
        note['sign'] = 1
        ink[44:85, 118:121] = 1
        ink[44:85, 128:131] = 1
        scan_signs.recover(layers, [note])
        assert note['sign'] == 1


def test_keep_a_displaced_sharp_if_the_model_finds_ink():
    layers, note = _flat()
    note['sign'] = 1
    with patch('scorereader.classify.classify_points', side_effect=_model_scores(9, [160])):
        assert not scan_signs._empty_sharp(layers, note, 20)


def test_breve_requires_two_pairs_of_strokes_and_no_separate_sign():
    layers, note = _flat()
    bare = layers['bare']
    for x in (136, 143, 177):
        bare[49:79, x:x + 2] = 1
    assert not scan_signs._plain_breve(bare, 160, 64, 20)
    bare[49:79, 184:186] = 1
    assert scan_signs._plain_breve(bare, 160, 64, 20)
    bare[43:85, 109:112] = 1
    bare[43:85, 118:121] = 1
    assert not scan_signs._plain_breve(bare, 160, 64, 20)


def test_joined_parentheses_require_both_ends_of_a_natural():
    layers, note = _flat()
    note['sign'] = 1
    ink = layers['bare']
    ink[39:74, 113:116] = 1
    ink[55:90, 125:128] = 1
    ink[55:59, 114:127] = 1
    ink[70:74, 114:127] = 1
    # The left parenthesis encloses a small area at the top of the natural.
    ink[46:56, 107:114] = 1
    ink[48:54, 109:113] = 0
    assert not scan_signs._joined_natural(ink, note, 20)
    ink[73:83, 127:135] = 1
    ink[75:81, 128:133] = 0
    scan_signs.recover(layers, [note])
    assert note['sign'] == 0
    assert note['parentheses']


def test_short_double_barline_before_a_note():
    layers, note = _flat()
    note['sign'] = 1
    bare = layers['bare']
    bare[64:104, 92:98] = 1
    bare[64:104, 103:109] = 1
    layers['staves'][0]['double_barlines'] = [100]
    scan_signs.recover(layers, [note])
    assert note['sign'] is None
    # A separate sharp after the barline changes the note.
    note['sign'] = 1
    bare[45:84, 117:120] = 1
    bare[45:84, 128:131] = 1
    bare[56:60, 114:135] = 1
    bare[67:71, 114:135] = 1
    scan_signs.recover(layers, [note])
    assert note['sign'] == 1


def test_handwritten_flat_with_a_narrow_opening_and_a_pointed_base():
    layers, note = _flat()
    note.update(sign=1, crisp_page=False)
    ink = layers['bare']
    ink[43:76, 123:127] = 1
    ink[55:71, 126:135] = 1
    ink[71:72, 126:132] = 1
    ink[72:75, 126:129] = 1
    for j, width in enumerate((1, 2, 3, 4, 3, 2, 1)):
        ink[60 + j, 127:127 + width] = 0
    scan_signs.recover(layers, [note])
    assert note['sign'] == -1
    # A second stroke below the opening excludes a flat.
    ink[66:85, 132:135] = 1
    assert not scan_signs._tapered_flat(ink, note, layers['staves'][0])


def test_short_flat_on_the_lower_half_note():
    layers, lower = _flat()
    lower.update(sign=None, crisp_page=False, stems=[{'direction': 'down'}])
    upper = dict(lower, place=2, cy=44, stems=[{'direction': 'up'}])
    ink = layers['bare']
    ink[44:71, 127:130] = 1
    ink[56:71, 129:138] = 1
    ink[59:68, 130:136] = 0
    scan_signs.recover(layers, [upper, lower])
    assert upper['sign'] is None
    assert lower['sign'] == -1


def test_open_flag_is_not_a_short_flat():
    layers, note = _flat()
    ink = layers['bare']
    ink[44:71, 127:130] = 1
    ink[56:59, 129:138] = 1
    ink[59:68, 136:138] = 1
    assert not scan_signs._small_flat(ink, note, 20)


def _natural_pair():
    bare = np.zeros((200, 324), np.uint8)
    staff = dict(rows=[120, 140, 160, 180, 200], space=20)
    note = dict(staff=0, cx=100, cy=70, x0=89, x1=111, y0=61, y1=79, place=9,
                sign=0, hollow=False, stems=[dict(direction='up', x=111, end=26)],
                tails={'up': 0}, ledgers=[80, 100], crisp_page=True)
    lower = dict(staff=0, cx=255, cy=180, place=-2, sign=None, hollow=False,
                 stems=[dict(direction='down', x=244, end=240)], tails={'down': 0}, crisp_page=True)
    for x in (100, 260):
        bare[26:71, x + 10:x + 13] = 1
        bare[61:80, x - 11:x + 12] = 1
        bare[78:82, x - 28:x + 18] = 1
        bare[98:102, x - 28:x + 18] = 1
        bare[45:81, x - 32:x - 28] = 1
        bare[58:100, x - 20:x - 16] = 1
        bare[58:64, x - 32:x - 16] = 1
    return dict(staves=[staff], bare=bare, grey=255 - bare * 255), [note, lower]


def test_repeated_quarter_with_a_natural_above_two_ledger_lines():
    layers, heads = _natural_pair()
    scan_signs.recover(layers, heads)
    assert len(heads) == 3
    added = heads[-1]
    assert (added['cx'], added['place'], added['sign']) == (260, 9, 0)
    assert added['paired_attack'] == heads[1]['cx']
    scan_signs.recover(layers, heads)
    assert len(heads) == 3


def test_require_the_natural_at_the_second_attack():
    layers, heads = _natural_pair()
    layers['bare'][45:78, 228:244] = 0
    layers['grey'] = 255 - layers['bare'] * 255
    scan_signs.recover(layers, heads)
    assert len(heads) == 2


def test_flat_belongs_to_the_lower_half_note_of_a_touching_pair():
    layers, note = _flat()
    note.update(cy=54, x0=145, x1=175, thin=True, stems=[dict(direction='up', x=175, end=0)])
    ink = layers['bare']
    ink[34:74, 144:176] = 1
    ink[38:51, 148:172] = 0
    ink[58:71, 148:172] = 0
    layers['ink'] = ink
    heads = [note]
    staff = layers['staves'][0]
    scan_signs._split_half_notes(layers, note, heads, staff)
    assert len(heads) == 1
    ink[70:101, 145:149] = 1
    scan_signs._split_half_notes(layers, note, heads, staff)
    assert len(heads) == 2
    assert (note['place'], note['sign'], note['tails']) == (0, -1, {'down': 0})
    assert (heads[1]['place'], heads[1]['sign'], heads[1]['tails']) == (2, None, {'up': 0})
