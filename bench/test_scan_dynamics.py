"""Check the positions of printed dynamic marks and the rejection of similar lyrics."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import drawn_check
from scorereader.layers import read_layers
from scorereader.scan_dynamics import detect

FONT = cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC


def test_short_diminuendo_tip_before_the_first_piano() -> None:
    from scorereader.dynamics import attach
    from scorereader.scan_dynamics import _leading_tip

    ink = np.zeros((190, 400), np.uint8)
    for y in (38, 58):
        cv2.line(ink, (60, y), (76, 48), 1, 3)
    tip = _leading_tip(ink, 110, 50, 20)
    assert tip and tip['x'] < 62 and tip['x2'] > 74
    assert _leading_tip(np.fliplr(ink).copy(), 366, 50, 20) is None
    assert _leading_tip(ink, 110, 75, 20) is None
    note = dict(x=102, onset=0, length=1, voice=1)
    rest = dict(x=176, onset=1, length=1, voice=1, rest=True)
    staff = dict(rows=[90, 110, 130, 150, 170], system=0, number=0, x0=20, x1=380)
    level = dict(mark='p', x=110, y=50, leading_tip=tip)
    bar = dict(notes=[note, rest])
    change, piano = attach([staff], {0: [bar]}, [level])
    assert change['mark'] == 'diminuendo' and change['continuation']
    assert 'onset' not in change and (change['end_bar'], change['end_onset']) == (0, 0)
    assert piano['mark'] == 'p' and piano['onset'] == 0
    assert [m['mark'] for m in bar['dynamics']] == ['p']
    for first, second in [(note, dict(rest, rest=False)), (dict(note, x=71), rest)]:
        found = attach([staff], {0: [dict(notes=[first, second])]}, [level])
        assert not any(m.get('continuation') for m in found)


def test_score() -> None:
    for marked in (False, True):
        page = drawn_check.draw()
        if marked:
            for x, text in ((297, 'p'), (650, 'mf'), (905, 'ff')):
                cv2.putText(page, text, (x, 470), FONT, 1.1, 0, 2, cv2.LINE_AA)
            for y in (446, 474):
                cv2.line(page, (370, 460), (610, y), 0, 2, cv2.LINE_AA)
        staves = drawn_check.find_staves(page)
        systems = drawn_check.find_systems(page, staves)
        clean, places = drawn_check.clean_page(page, staves, systems)
        layers = read_layers(clean, places)
        found = sorted(detect(layers, layers['staves']), key=lambda m: m['x'])
        assert [m['mark'] for m in found] == (['p', 'mf', 'ff'] if marked else []), found
        for mark in found:
            assert layers['staves'][0]['rows'][-1] < mark['y'] < layers['staves'][1]['rows'][0]


def test_text() -> None:
    positives = ('ff', 'mf', 'p', 'f', 'sfz', 'cresc.', 'decresc.', 'dim.', 'mp', 'pp',
                 'sf', 'fff', 'ppp', 'fp', 'sfp', 'rfz', 'sffz')
    negatives = ('of', 'af', 'praise', 'Praise', 'Holy', 'Father', 'Lord', 'rit.', 'Allegro', 'from', 'ten', 'F', 'P',
                 'Supplication', 'Troparia', 'comp', 'rup')
    staff = {'rows': [140, 160, 180, 200, 220], 'x0': 30, 'x1': 440}
    for text in positives + negatives:
        image = np.zeros((280, 500), np.uint8)
        cv2.putText(image, text, (62, 70), FONT, 1.1, 255, 2, cv2.LINE_AA)
        ink = (image > 108).astype(np.uint8)
        marks = detect({'ink': ink, 'space': 20}, [staff])
        assert [m['mark'] for m in marks] == ([text] if text in positives else []), (text, marks)
        if marks:
            x, y, w, h = cv2.boundingRect(ink)
            assert (marks[0]['x'], marks[0]['y']) == (x + w / 2, y + h / 2)


def test_faded_capitals_need_another_mf_and_both_letters() -> None:
    from scorereader.scan_dynamics import _faint_mf

    staff = dict(rows=[170, 194, 218, 242, 266], x0=10, x1=410)
    paths = [((105, 112), (109, 133)), ((102, 151), (100, 160)), ((116, 148), (132, 126)),
             ((144, 103), (145, 113)), ((146, 136), (146, 143)), ((171, 130), (200, 123)),
             ((175, 151), (174, 158))]
    for case in ('mf', 'no example', 'same staff', 'no diagonal', 'no foot', 'no bar', 'opposite slope'):
        grey = np.full((280, 430), 255, np.uint8)
        for i, (a, b) in enumerate(paths):
            if i == {'no diagonal': 2, 'no bar': 5, 'no foot': 6}.get(case):
                continue
            if case == 'opposite slope' and i == 2:
                a, b = (116, 126), (132, 148)
            cv2.line(grey, a, b, 246 if i == 6 else 160, 2)
        levels = [] if case == 'no example' else [(280, 136 if case == 'same staff' else 350, 118, 'mf')]
        matches = list(_faint_mf(grey, 24, [staff], levels))
        assert [m[3] for m in matches] == (['mf'] if case == 'mf' else []), case


def test_pencil() -> None:
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    for shade in (100, 195):
        grey = np.full((280, 500), 255, np.uint8)
        for path in ([(75, 38), (60, 30), (54, 35), (50, 52), (52, 88)], [(39, 62), (65, 59)]):
            cv2.polylines(grey, [np.int32(path)], False, shade, 4)
        ink = (grey < 150).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20, 'grey': grey}, [staff])
        assert [m['mark'] for m in found] == ['f'], found

    for text in ('of', 'most', 'the', 'des', 'do', 'for', 'dimly'):
        grey.fill(255)
        cv2.putText(grey, text, (62, 70), FONT, 1.4, 195, 3, cv2.LINE_AA)
        assert not detect({'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}, [staff]), text


def test_faded_letters() -> None:
    staff = {'rows': [160, 180, 200, 220, 240], 'x0': 0, 'x1': 610}
    grey = np.full((300, 630), 255, np.uint8)
    lines = [[(55, 110), (71, 91), (61, 110), (60, 119), (65, 133), (76, 146), (83, 145)],
             [(68, 103), (80, 90), (92, 87), (94, 95), (86, 107), (78, 110), (69, 109)]]
    cv2.polylines(grey, [np.int32(line) for line in lines], False, 241, 5)
    found = detect({'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}, [staff])
    assert [m['mark'] for m in found] == ['p'], found

    grey.fill(255)
    lines = [[(160, 147), (172, 96), (182, 128), (196, 92), (196, 149)],
             [(223, 148), (230, 95), (238, 87), (259, 80)], [(231, 108), (244, 109)]]
    cv2.polylines(grey, [np.int32(line) for line in lines], False, 165, 4)
    cv2.ellipse(grey, (220, 218), (174, 109), 0, 215, 320, 0, 5)
    found = detect({'ink': (grey < 100).astype(np.uint8), 'space': 20, 'grey': grey}, [staff])
    assert [m['mark'] for m in found] == ['mf'], found


def test_closed_lyric_letters() -> None:
    staff = {'rows': [35, 55, 75, 95, 115], 'x0': 0, 'x1': 380}
    paths = [[(50, 190), (51, 172), (56, 169), (63, 171), (67, 187), (73, 173), (80, 172),
              (83, 177), (85, 191)], [(108, 159), (109, 190)], [(97, 184), (121, 184)]]
    grey = np.full((240, 400), 255, np.uint8)
    cv2.polylines(grey, [np.int32(path) for path in paths], False, 185, 3)
    layers = {'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}
    assert [m['mark'] for m in detect(layers, [staff])] == ['mf']
    cv2.line(grey, (51, 188), (84, 188), 185, 3)
    cv2.ellipse(grey, (102, 177), (7, 7), 0, 0, 360, 185, 3)
    assert detect(layers, [staff]) == []


def test_pencil_contact() -> None:
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    grey = np.full((280, 500), 255, np.uint8)
    for path in ([(75, 38), (60, 30), (54, 35), (50, 52), (52, 88)], [(39, 62), (65, 59)]):
        cv2.polylines(grey, [np.int32(path)], False, 155, 5)
    cv2.line(grey, (70, 0), (70, 126), 35, 2)
    ink = (grey < 150).astype(np.uint8)
    found = detect({'ink': ink, 'space': 20, 'grey': grey}, [staff])
    assert [m['mark'] for m in found] == ['f'], found


def test_cursive_forte() -> None:
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    for text, stroke in (('f', 4), ('ff', 5)):
        ink = np.zeros((280, 500), np.uint8)
        path = np.int32([(92, 48), (88, 43), (80, 44), (70, 49), (69, 54), (73, 60),
                         (81, 64), (85, 69), (84, 76), (78, 81), (66, 81)])
        for i in range(len(text)):
            cv2.polylines(ink, [path + np.int32([22 * i, 0])], False, 1, stroke)
        cv2.line(ink, (60, 65), (99 + 22 * (len(text) - 1), 60), 1, stroke)
        cv2.line(ink, (60, 0), (60, 140), 1, 2)
        found = detect({'ink': ink, 'space': 20, 'grey': 255 - ink * 255}, [staff])
        assert [m['mark'] for m in found] == [text], found


def test_open_bowls() -> None:
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    ink = np.zeros((280, 500), np.uint8)
    path = np.int32([(0, 30), (7, 17), (11, 4), (7, 9), (6, 15), (14, 14), (21, 10), (21, 2)])
    for x, count in ((75, 2), (275, 3)):
        for i in range(count):
            cv2.polylines(ink, [path + np.int32([x + 24 * i, 40])], False, 1, 5)
    found = detect({'ink': ink, 'space': 20}, [staff])
    assert [m['mark'] for m in sorted(found, key=lambda m: m['x'])] == ['pp', 'ppp'], found


def test_script_piano() -> None:
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    paths = [[(31, 77), (49, 59), (68, 47), (75, 49), (73, 59), (60, 68), (55, 64)],
             [(49, 59), (49, 78), (54, 96)]]
    for stroke in (3, 5):
        grey = np.full((280, 500), 255, np.uint8)
        cv2.polylines(grey, [np.int32(path) for path in paths], False, 135, stroke)
        ink = (grey < 150).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20, 'grey': grey}, [staff])
        assert [m['mark'] for m in found] == ['p'], found


def test_pencil_over_print() -> None:
    staff = {'rows': [145, 165, 185, 205, 225], 'x0': 0, 'x1': 480}
    grey = np.full((300, 500), 255, np.uint8)
    cv2.putText(grey, 'Lord', (65, 131), FONT, 1.0, 0, 2)
    for line in staff['rows']:
        cv2.line(grey, (0, line), (480, line), 0, 2)
    paths = [[(70, 75), (74, 54), (83, 59), (87, 76), (102, 68), (112, 65), (110, 81)],
             [(123, 102), (127, 78), (134, 69), (146, 62), (155, 66), (156, 78), (146, 83), (131, 83)],
             [(233, 63), (226, 54), (220, 55), (213, 73), (214, 100)], [(199, 77), (232, 78)]]
    cv2.polylines(grey, [np.int32(path) for path in paths], False, 232, 6)
    found = detect({'ink': (grey < 100).astype(np.uint8), 'space': 20, 'grey': grey}, [staff])
    assert [mark['mark'] for mark in sorted(found, key=lambda mark: mark['x'])] == ['mp', 'f'], found


def test_detached_forte_above_the_staff() -> None:
    from scorereader.scan_dynamics import _faded_levels

    staff = {'rows': [180, 200, 220, 240, 260], 'x0': 5, 'x1': 460}
    for cross, neighbor in ((True, False), (False, False), (True, True)):
        gray = np.full((300, 480), 255, np.uint8)
        for row in staff['rows']:
            cv2.line(gray, (5, row), (460, row), 0, 1)
        cv2.polylines(gray, [np.int32([(101, 174), (103, 143), (99, 118)])], False, 40, 2)
        cv2.polylines(gray, [np.int32([(109, 127), (110, 118), (119, 113), (133, 110)])], False, 168, 2)
        if cross:
            for x in (106, 120, 133):
                cv2.line(gray, (x, 138), (x + 6, 138), 236, 2)
        if neighbor:
            cv2.line(gray, (89, 120), (89, 169), 52, 3)
        events = list(_faded_levels(gray, 20, [staff]))
        assert [name for _, _, _, name in events] == (['f'] if cross and not neighbor else []), events


def test_faint_capital_f() -> None:
    staff = {'rows': [153, 173, 193, 213, 233], 'x0': 0, 'x1': 450}
    paths = [[(82, 130), (83, 102), (85, 81)], [(73, 94), (121, 77)], [(82, 114), (116, 106)]]
    for crossbar in (False, True):
        grey = np.full((300, 480), 255, np.uint8)
        lines = paths if crossbar else paths[:2]
        cv2.polylines(grey, [np.int32(path) for path in lines], False, 230, 3)
        for y in staff['rows']:
            cv2.line(grey, (0, y), (450, y), 0, 2)
        found = detect({'ink': (grey < 100).astype(np.uint8), 'space': 20, 'grey': grey}, [staff])
        assert [mark['mark'] for mark in found] == (['f'] if crossbar else []), found


def test_repeated_modifier() -> None:
    from scorereader.expression import _repeated_modifier
    from scorereader.vector_dynamics import text_marks

    for first in ('poco', 'solo'):
        ink = np.zeros((60, 290), np.uint8)
        words = []
        for text, left, right in [(first, 5, 78), ('a', 88, 108), ('poco', 118, 191), ('cresc.', 201, 287)]:
            cv2.putText(ink, text, (left, 33), FONT, 0.8, 1, 2)
            words.append(dict(text=text, top=12, bottom=43, x0=left, x1=right))
        words[-1]['text'] = 'crese.'
        _repeated_modifier(ink, words)
        assert words[-1]['text'] == ('cresc.' if first == 'poco' else 'crese.')
        words[-1]['text'] = 'cresc.'
        words[0]['text'] = 'pocCo'
        _repeated_modifier(ink, words)
        changes, other = text_marks(words)
        assert len(changes) == 1, changes
        expected = 'poco a poco cresc.' if first == 'poco' else 'poco cresc.'
        assert changes[0]['text'] == expected, changes
        assert len(other) == (0 if first == 'poco' else 2), other


def test_short_words() -> None:
    from xml.etree import ElementTree

    from scorereader.abc_export import to_abc
    from scorereader.dynamics import attach
    from scorereader.music import musicxml

    family = Path('/usr/share/fonts/liberation/LiberationSerif-Italic.ttf')
    if not family.exists():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    staff = {'rows': [150, 170, 190, 210, 230], 'x0': 0, 'x1': 460}
    font = ImageFont.truetype(str(family), 44)
    for text in ('A tempo', 'lamp,', 'temp', 'demp', 'fied,'):
        image = Image.new('L', (480, 270))
        ImageDraw.Draw(image).text((65, 38), text, font=font, fill=255)
        ink = (np.asarray(image) > 110).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20, 'grey': 255 - np.asarray(image)}, [staff])
        assert not found, (text, found)
    for text, name in [('cres.', 'cresc.'), ('piu cres.', 'cresc.'), ('decres.', 'decresc.')]:
        image = Image.new('L', (480, 270))
        ImageDraw.Draw(image).text((65, 38), text, font=font, fill=255)
        found = detect({'ink': (np.asarray(image) > 110).astype(np.uint8), 'space': 20}, [staff])
        assert [(m['mark'], m.get('text')) for m in found] == [(name, text)], found
        note = dict(x=145, onset=0, length=4, voice=1, step='C', octave=4, midi=60, alter=0)
        parts = [[dict(clef='G', key=0, notes=[note])]]
        attached = attach([staff], {0: parts[0]}, found)
        assert [(m['onset'], m['placement']) for m in attached] == [(0, 'above')], attached
        xml = ElementTree.fromstring(musicxml(parts))
        assert [node.text for node in xml.findall('.//direction-type/words')] == [text]
        assert to_abc(parts).count(f'"^{text}"') == 1


def test_large_forte() -> None:
    staff = {'rows': [155, 175, 195, 215, 235], 'x0': 0, 'x1': 450}
    for paths in ([[(83, 113), (86, 59)], [(76, 71), (118, 49)], [(86, 83), (102, 86), (119, 81)]],
                  [[(116, 58), (114, 51), (106, 50), (94, 54), (88, 63), (90, 108)], [(74, 98), (109, 91)]]):
        grey = np.full((300, 480), 255, np.uint8)
        cv2.polylines(grey, [np.int32(path) for path in paths], False, 128, 4)
        found = detect({'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}, [staff])
        assert [mark['mark'] for mark in found] == ['f'], found


def test_handwritten_words() -> None:
    staff = {'rows': [130, 150, 170, 190, 210], 'x0': 0, 'x1': 450}
    for hyphen in (True, False):
        grey = np.full((300, 480), 255, np.uint8)
        paths = [[(107, 32), (100, 68), (108, 67)], [(102, 46), (91, 48), (85, 58), (86, 66), (99, 67)],
                 [(118, 46), (115, 66)], [(120, 37), (121, 37)]]
        if hyphen:
            paths.append([(127, 59), (155, 56)])
        else:
            paths.append([(126, 68), (130, 47), (136, 46), (140, 49), (140, 67), (144, 49), (153, 47), (156, 66)])
        cv2.polylines(grey, [np.int32(path) for path in paths], False, 73, 5)
        cv2.circle(grey, (165, 66), 3, 73, -1)
        found = detect({'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}, [staff])
        assert [mark['mark'] for mark in found] == ([] if hyphen else ['dim.']), found


def test_faint_print() -> None:
    staff = {'x0': 0, 'x1': 560, 'rows': [120, 140, 160, 180, 200]}
    for text in ('mf', 'mp', 'of', 'for', 'ders.', 'fil'):
        image = np.zeros((320, 590), np.uint8)
        cv2.putText(image, text, (63, 70), FONT, 1.6, 255, 3, cv2.LINE_AA)
        grey = 255 - (image * 0.32).astype(np.uint8)
        layers = {'ink': np.zeros_like(image), 'space': 20, 'grey': grey}
        found = detect(layers, [staff])
        expected = [text] if text in ('mf', 'mp') else []
        assert [m['mark'] for m in found] == expected, (text, found)


def test_margin_blot() -> None:
    staff = {'rows': [270, 298, 326, 354, 382], 'x0': 50, 'x1': 270}
    grey = np.full((420, 340), 255, np.uint8)
    # A speck beside a blot widens its ink box. Its outline can then resemble a pair of letters.
    cv2.fillPoly(grey, [np.int32([(223, 116), (295, 114), (258, 186), (191, 178), (198, 143)])], 75)
    cv2.circle(grey, (185, 156), 2, 180, -1)
    assert detect({'ink': (grey < 150).astype(np.uint8), 'space': 28, 'grey': grey}, [staff]) == []


def test_margin_forte() -> None:
    staff = {'rows': [100, 120, 140, 160, 180], 'x0': 20, 'x1': 300}
    for x, expected in ((345, ['f']), (410, [])):
        grey = np.full((270, 500), 255, np.uint8)
        cv2.polylines(grey, [np.int32([(x + 12, 65), (x + 2, 68), (x, 72), (x - 2, 108)])], False, 185, 2)
        cv2.line(grey, (x - 14, 94), (x + 17, 91), 185, 2)
        found = detect({'ink': np.zeros_like(grey), 'space': 20, 'grey': grey}, [staff])
        assert [m['mark'] for m in found] == expected, found


def test_repeated_dynamics() -> None:
    staff = {'rows': [120, 140, 160, 180, 200], 'x0': 0, 'x1': 640}
    for mark in ('p', 'mf', 'ff', 'pp'):
        image = np.zeros((290, 650), np.uint8)
        for x in (50, 250, 450):
            cv2.putText(image, mark, (x, 70), FONT, 1.4, 255, 2, cv2.LINE_AA)
        # A sloped line crosses only the last mark.
        cv2.line(image, (380, 75), (580, 59), 255, 1)
        ink = (image > 108).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20}, [staff])
        assert [m['mark'] for m in found] == [mark] * 3, found
        assert sorted(int(m['x'] // 200) for m in found) == [0, 1, 2]


def test_pp_with_a_missing_stem() -> None:
    staff = {'rows': [124, 144, 164, 184, 204], 'x0': 0, 'x1': 320}
    for height, width in ((11, 3), (12, 2)):
        ink = np.zeros((250, 320), np.uint8)
        for x in (70, 101):
            cv2.ellipse(ink, (x + 22, 63), (8, height), 25, 0, 360, 1, 6)
            cv2.line(ink, (x + 15, 54), (x + 4, 85), 1, 6)
            cv2.line(ink, (x - 2, 85), (x + 11, 85), 1, width)
            path = [(x, 58), (x + 6, 51), (x + 11, 51), (x + 15, 54)]
            cv2.polylines(ink, [np.int32(path)], False, 1, width)
        # The blot filter can remove the first stem with a large time signature.
        ink[73:, :97] = 0
        ink[:, :70] = 0
        found = detect({'ink': ink, 'space': 20}, [staff])
        assert [mark['mark'] for mark in found] == ['pp'], found


def test_obscured_repeat() -> None:
    upper = {'rows': [25, 45, 65, 85, 105], 'x0': 0, 'x1': 640}
    lower = {'rows': [240, 260, 280, 300, 320], 'x0': 0, 'x1': 640}
    short = {'rows': [143, 163, 183, 203, 223], 'x0': 340, 'x1': 490}
    for mark in ('p', 'pp'):
        image = np.zeros((350, 650), np.uint8)
        for x in (50, 450):
            cv2.putText(image, mark, (x, 190), FONT, 1.4, 255, 2, cv2.LINE_AA)
        if mark == 'p':
            cv2.line(image, (400, 190), (560, 205), 255, 1)
        else:
            cv2.rectangle(image, (421, 163), (458, 198), 255, -1)
        ink = (image > 108).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20}, [upper, short, lower])
        assert [m['mark'] for m in found] == [mark, mark], found
        repeat = max(found, key=lambda m: m['x'])
        assert repeat['x'] > 450 and repeat['staff'] == 2, repeat


def test_piano_on_line() -> None:
    staff = {'x0': 0, 'x1': 560, 'rows': [120, 140, 160, 180, 200]}
    for text in ('pp', 'ppp', 'up', 'pop', 'of'):
        image = np.zeros((290, 560), np.uint8)
        cv2.putText(image, text, (62, 115), FONT, 1.5, 255, 3, cv2.LINE_AA)
        for y in staff['rows']:
            cv2.line(image, (0, y), (555, y), 255, 2)
        ink = (image > 100).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20}, [staff])
        expected = [text] if text in ('pp', 'ppp') else []
        assert [m['mark'] for m in found] == expected, (text, found)


def test_small_abbreviations() -> None:
    staff = {'x0': 0, 'x1': 560, 'rows': [120, 140, 160, 180, 200]}
    for text, scale in (('dim.', 0.61), ('cresc.', 0.81), ('come.', 0.81), ('him.', 0.61),
                        ('dan.', 1.4), ('reserved.', 0.81), ('demons', 1.2), ('distress.', 1.3)):
        image = np.zeros((290, 560), np.uint8)
        cv2.putText(image, text, (62, 89), FONT, scale, 255, 1, cv2.LINE_AA)
        cv2.line(image, (68, 80), (68, 90), 255, 1)
        ink = (image > 100).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20}, [staff])
        expected = [text] if text in ('dim.', 'cresc.') else []
        assert [m['mark'] for m in found] == expected, (text, found)


def test_italic_lyric() -> None:
    staff = {'rows': [140, 160, 180, 200, 220], 'x0': 30, 'x1': 440}
    image = np.zeros((280, 500), np.uint8)
    cv2.putText(image, 'f', (60, 70), FONT, 1.1, 255, 2, cv2.LINE_AA)
    cv2.putText(image, 'or', (82, 70), FONT, 1.1, 255, 2, cv2.LINE_AA)
    ink = (image > 108).astype(np.uint8)
    assert detect({'ink': ink, 'space': 20}, [staff]) == []


def test_piano_descender() -> None:
    path = Path('/usr/share/fonts/liberation/LiberationSerif-BoldItalic.ttf')
    if not path.is_file():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    staff = {'rows': [145, 165, 185, 205, 225], 'x0': 20, 'x1': 440}
    font = ImageFont.truetype(str(path), 46)
    for text, expected in (('mor', []), ('mp', ['mp'])):
        image = Image.new('L', (480, 265))
        ImageDraw.Draw(image).text((70, 30), text, font=font, fill=255)
        found = detect({'ink': (np.asarray(image) > 128).astype(np.uint8), 'space': 20}, [staff])
        assert [m['mark'] for m in found] == expected, (text, found)


def test_ignore_a_notehead_and_stem_inside_a_printed_level() -> None:
    from scorereader.scan_dynamics import without_level_letters

    staff = dict(rows=[100, 120, 140, 160, 180], x0=30, x1=440)
    image = np.zeros((230, 500), np.uint8)
    cv2.putText(image, 'sfz', (62, 70), FONT, 1.1, 255, 2, cv2.LINE_AA)
    levels = detect(dict(ink=(image > 108).astype(np.uint8), space=20), [staff])
    assert [m['mark'] for m in levels] == ['sfz']
    head = dict(x0=80, y0=48, x1=92, y1=60, place=8, hollow=False, stems=[dict(x=81, end=69)])
    keep = [dict(head, x0=60), dict(head, y1=79), dict(head, stems=[dict(x=81, end=96)]),
            dict(head, stems=[dict(x=55, end=69)]), dict(head, hollow=True),
            dict(head, place=4), dict(head, stems=[])]
    assert without_level_letters([head, *keep], levels) == keep
    assert without_level_letters([head], [dict(mark='sfz', x=88, y=58)]) == [head]


def test_upper_loop_of_a_forte_letter_below_the_staff() -> None:
    from scorereader.scan_dynamics import without_level_letters

    stem = dict(direction='down', x=122, end=216)
    loop = dict(x0=129, x1=143, y0=170, y1=181, place=-5, hollow=False, stems=[stem])
    open_loop = dict(loop, hollow=True, place=-9, y0=173, y1=180)
    keep = [dict(loop, place=-4), dict(loop, y1=195), dict(loop, y0=189, y1=201),
            dict(loop, stems=[dict(stem, end=200)]), dict(loop, stems=[dict(stem, direction='up')]),
            dict(loop, stems=[stem, dict(stem, direction='up')]), dict(open_loop, y1=188)]
    for name in ('mf', 'ff', 'sfz'):
        level = dict(mark=name, level_box=(100, 170, 155, 220))
        assert without_level_letters([loop, open_loop, *keep], [level]) == keep
        other = dict(level, mark='pp')
        assert without_level_letters([loop, open_loop], [other]) == [loop, open_loop]


def test_letter_below_the_stem_of_a_printed_note() -> None:
    from scorereader.scan_dynamics import without_level_letters

    mark = dict(mark='sfz', x=86, y=182, level_box=(49, 157, 123, 207))
    down = dict(x=95, end=151, direction='down')
    note = dict(x0=95, x1=117, y0=76, y1=94, staff=0, place=1, hollow=False, stems=[down])
    letter = dict(x0=88, x1=100, y0=157, y1=168, staff=0, place=-7, hollow=False,
                  stems=[dict(x=98, end=80, direction='up')])
    assert without_level_letters([note, letter], [mark]) == [note]
    for other in (dict(note, staff=1), dict(note, stems=[dict(down, end=122)]),
                  dict(note, stems=[dict(down, direction='up')]), dict(note, stems=[dict(down, x=108)]),
                  dict(note, y1=79), dict(note, x0=101)):
        assert without_level_letters([other, letter], [mark]) == [other, letter]


def test_bold_forte_pair_does_not_add_a_half_note() -> None:
    from scorereader.symbols import without_f_marks

    def letter(x, slim):
        arm = np.zeros(44)
        arm[16:21] = 13
        return dict(x=x, y0=20, y1=63, width=8, slim=slim, xs=np.linspace(x + 5, x - 4, 44),
                    left=arm, right=arm)

    left, right = letter(60, True), letter(80, False)
    head = dict(cx=71, cy=27, place=8, hollow=True, stems=[dict(x=60, end=63)], ledgers=[38])

    def heads(*strokes):
        return without_f_marks(dict(space=20, strokes=strokes), [head])

    assert heads(left, right) == []
    assert heads(left) == [head]
    assert heads(left, dict(right, width=16)) == [head]
    assert heads(left, dict(right, y0=26, y1=69)) == [head]
    assert heads(dict(left, slim=False), right) == [head]
    assert heads(left, dict(right, xs=np.full(44, 80))) == [head]


def test_staff_contact() -> None:
    staff = {'rows': [140, 160, 180, 200, 220], 'x0': 30, 'x1': 440}
    for mark in ('ff', 'pp', 'mf'):
        ink = np.zeros((280, 500), np.uint8)
        cv2.putText(ink, mark, (65, 80), FONT, 1.5, 1, 3)
        _, top, _, height = cv2.boundingRect(ink)
        cv2.line(ink, (0, top + height), (480, top + height), 1, 2)
        found = detect({'ink': ink, 'space': 20}, [staff])
        assert [m['mark'] for m in found] == [mark], (mark, found)


def test_double_letters() -> None:
    staff = {'rows': [116, 142, 168, 194, 220], 'x0': 20, 'x1': 720}
    ink = np.zeros((260, 760), np.uint8)
    for x in (80, 107):
        cv2.polylines(ink, [np.int32([(x, 104), (x + 7, 109), (x + 16, 102), (x + 24, 74)])], False, 1, 7)
    for x in (355, 386):
        cv2.ellipse(ink, (x, 72), (11, 13), 18, 0, 360, 1, 6)
        cv2.line(ink, (x - 8, 60), (x - 22, 104), 1, 7)
        cv2.line(ink, (x - 29, 104), (x - 14, 104), 1, 7)
    cv2.rectangle(ink, (390, 84), (420, 92), 1, -1)
    found = detect({'ink': ink, 'space': 26}, [staff])
    assert [m['mark'] for m in sorted(found, key=lambda m: m['x'])] == ['ff', 'pp'], found


def test_upright_letters() -> None:
    staff = {'rows': [110, 134, 158, 182, 206], 'x0': 15, 'x1': 710}
    ink = np.zeros((260, 740), np.uint8)
    m = [[(0, 0), (4, 15), (4, 6), (11, 0), (17, 4), (20, 13), (22, 5), (30, 0), (36, 4), (40, 15)]]
    p = [[(0, 0), (4, 28)], [(1, 3), (12, 0), (20, 3), (21, 11), (13, 14), (4, 14)]]
    f = [[(14, 0), (6, 2), (2, 9), (2, 45)], [(-12, 30), (14, 29)]]
    for paths, x, y in ((m, 45, 70), (p, 95, 70), (m, 220, 67), (f, 280, 51), (f, 480, 50), (p, 635, 65)):
        for line in paths:
            cv2.polylines(ink, [np.int32(line) + (x, y)], False, 1, 6)
    found = detect({'ink': ink, 'space': 24}, [staff])
    assert [m['mark'] for m in sorted(found, key=lambda m: m['x'])] == ['mp', 'mf', 'f', 'p'], found


def test_opening_level() -> None:
    staff = {'rows': [610, 636, 662, 688, 714], 'x0': 20, 'x1': 1220}
    for complete in (False, True):
        grey = np.full((810, 1280), 255, np.uint8)
        paths = [[(88, 241), (104, 236)], [(113, 236), (120, 234), (122, 244), (113, 260)],
                 [(132, 236), (144, 230), (145, 245), (140, 258)],
                 [(158, 237), (174, 233), (182, 242), (177, 264)], [(205, 242), (181, 310)]]
        if complete:
            paths.extend([[(224, 228), (228, 222), (245, 230), (250, 242)],
                          [(222, 252), (234, 255), (242, 252)]])
        cv2.polylines(grey, [np.int32(path) for path in paths], False, 75, 3)
        found = detect(dict(ink=(grey < 140).astype(np.uint8), grey=grey, space=26), [staff])
        assert [m['mark'] for m in found] == (['mp'] if complete else []), found
        if complete:
            assert found[0]['opening'] and found[0]['staff'] == 0


def test_parentheses() -> None:
    # Use an independent font weight when the optional rendering tools are available.
    font_path = Path('/usr/share/fonts/liberation/LiberationMono-Regular.ttf')
    if not font_path.exists():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return
    font = ImageFont.truetype(str(font_path), 36)
    staff = {'rows': [110, 130, 150, 170, 190], 'x0': 0, 'x1': 400}
    for mark in ('p', 'f', 'mp', 'mf', 'pp', 'dim.', 'cresc.', 's', 'rit.', 'Rit', 'A', 'B', 'C', '7'):
        image = Image.new('L', (400, 280))
        ImageDraw.Draw(image).text((40, 35), f'({mark})', font=font, fill=255)
        ink = (np.asarray(image) > 110).astype(np.uint8)
        found = detect({'ink': ink, 'space': 20}, [staff])
        expected = [] if mark in ('s', 'rit.', 'Rit', 'A', 'B', 'C', '7') else [mark]
        assert [m['mark'] for m in found] == expected, (mark, found)
        if expected:
            if mark.endswith('.'):
                assert found[0]['text'] == f'({mark})'
            else:
                assert found[0]['parentheses']


if __name__ == '__main__':
    test_score()
    test_text()
    test_pencil()
    test_faded_letters()
    test_closed_lyric_letters()
    test_pencil_contact()
    test_cursive_forte()
    test_open_bowls()
    test_script_piano()
    test_pencil_over_print()
    test_detached_forte_above_the_staff()
    test_faint_capital_f()
    test_repeated_modifier()
    test_short_words()
    test_large_forte()
    test_handwritten_words()
    test_faint_print()
    test_margin_blot()
    test_margin_forte()
    test_repeated_dynamics()
    test_pp_with_a_missing_stem()
    test_obscured_repeat()
    test_piano_on_line()
    test_small_abbreviations()
    test_italic_lyric()
    test_piano_descender()
    test_staff_contact()
    test_double_letters()
    test_upright_letters()
    test_opening_level()
    test_parentheses()
