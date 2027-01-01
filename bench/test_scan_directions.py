"""Check isolated tempo words and their printed positions on a scanned page."""
import subprocess
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scorereader import expression, scan_directions
from scorereader.scan_directions import Word


def _staff(y):
    return dict(x0=10, x1=590, rows=list(range(y - 20, y + 21, 10)))


def _word(text, x=60, y=55, width=42):
    return Word(x, y, width, 14, 90, text)


class ScanDirectionsTest(unittest.TestCase):
    def setUp(self):
        self.grey = np.full((260, 600), 255, np.uint8)
        self.staves = [_staff(105), _staff(220)]

    def read(self, page, clear=(), existing=None):
        return scan_directions._combine(page, clear, self.staves, 10, self.grey, existing or [])

    def test_pitch_option_in_both_ocr_passes(self):
        text = 'Tone 5 (may be pitched in D minor, up a third)'
        words = [_word(t, 24 + 47 * i) for i, t in enumerate(text.split())]
        cue, = self.read(words, words)
        self.assertEqual((cue['mark'], cue['text'], cue['staff'], cue['target_x']), ('pitch-cue', text, 0, 10))
        self.assertFalse(self.read(words[:-1]))
        self.assertFalse(self.read(words, existing=[cue]))

    def test_printed_no_breath_under_a_broken_slur(self):
        from bench.audit_markings import check_exports, check_split
        from scorereader import markings

        staves = [dict(x0=20, x1=570, number=i, system=0, rows=list(range(y, y + 81, 20)))
                  for i, y in enumerate((40, 400))]
        grey = np.full((500, 600), 255, np.uint8)
        for y in (213, 290):
            cv2.polylines(grey, [np.array([(210, y+18), (210, y), (226, y+18), (226, y)])], False, 0, 2)
            cv2.rectangle(grey, (240, y), (255, y+18), 0, 2)
            cv2.line(grey, (240, y+9), (255, y+9), 0, 2)
            for x in (233, 262):
                cv2.circle(grey, (x, y+16), 2, 0, -1)
            for x, dy in zip(range(144, 330, 30), (15, 6, 1, 0, 1, 6, 15)):
                cv2.line(grey, (x-7, y-19+dy), (x+7, y-19+dy), 0, 2)
        layers = dict(ink=grey < 180, space=20, grey=grey)
        with patch('scorereader.ocr.program', return_value=None):
            cues = expression.scan(layers, staves, [])
        self.assertEqual([(m['staff'], m['mark'], m['text']) for m in cues],
                         [(0, 'no-breath', 'N.B.'), (1, 'no-breath', 'N.B.')])
        note = dict(step='C', octave=4, alter=0, midi=60, length=1)
        notes = [dict(note, x=x, voice=v, onset=t) for t, x in enumerate((160, 276)) for v in (1, 2)]
        bars = {i: [dict(notes=notes, key=0, clef='G', system=0)] for i in (0, 1)}
        marks = markings.attach(staves, bars, cues)
        self.assertEqual([(m['staff'], m['placement'], m['voice'], m['onset']) for m in marks],
                         [(0, 'below', 2, 0), (1, 'above', 1, 0)])
        self.assertEqual(check_exports(list(bars.values()), {}), {})
        self.assertEqual(check_split(list(bars.values()), {}), {})
        for start, end in ((110, 206), (231, 236), (245, 255), (260, 265)):
            partial = grey.copy()
            partial[:, start:end] = 255
            self.assertFalse(list(scan_directions.no_breaths(partial, staves)))
        staves[1]['system'] = 1
        self.assertFalse(list(scan_directions.no_breaths(grey, staves)))

    @patch('scorereader.ocr.available', return_value=True)
    def test_unison_before_an_indented_staff(self, _):
        from bench.audit_markings import check_exports, check_split
        from scorereader import markings

        raw = dict(left=208, space=14, lines=[[(208, y)] for y in range(100, 157, 14)])
        for i, x in enumerate(range(70, 148, 13)):
            self.grey[110 if i == 0 else 115:130, x:x + 10] = 0
        with patch('scorereader.ocr._line', return_value=[('Unison', 5, 102, 94)]):
            cue = scan_directions.margin_cue(self.grey, raw)
        self.assertEqual((cue['mark'], cue['text'], cue['target_x']), ('unison', 'Unison', 208))
        self.assertLess(cue['x'], 148)
        staff = dict(x0=208, x1=560, rows=list(range(100, 157, 14)))
        note = dict(step='C', octave=4, midi=60, alter=0, onset=0, length=2, voice=1, x=292)
        bars = [dict(notes=[note], key=0, clef='G')]
        mark, = markings.attach([staff], {0: bars}, [dict(cue, staff=0)])
        self.assertEqual((mark['onset'], mark['placement'], mark['x']), (0, 'above', cue['x']))
        self.assertEqual(check_exports([bars], {}), {})
        self.assertEqual(check_split([bars], {}), {})
        with patch('scorereader.ocr._line', return_value=[('Tenor', 5, 102, 95)]):
            self.assertIsNone(scan_directions.margin_cue(self.grey, raw))
        with patch('scorereader.ocr._line', return_value=[('Unison', 5, 102, 20)]):
            self.assertIsNone(scan_directions.margin_cue(self.grey, raw))
        self.grey[139:156, 70:79] = 0
        with patch('scorereader.ocr._line', return_value=[('Unison', 5, 102, 94)]):
            self.assertIsNone(scan_directions.margin_cue(self.grey, raw))

    @patch('scorereader.ocr.available', return_value=True)
    def test_response_in_the_left_margin_needs_a_colon(self, _):
        from bench.audit_markings import check_exports, check_split
        from scorereader import markings

        raw = dict(left=310, space=20, lines=[[(310, y)] for y in range(100, 181, 20)])
        staff = dict(x0=310, x1=560, rows=list(range(100, 181, 20)))
        for label, y in [('Choir', 60), ('People', 120)]:
            with self.subTest(label=label):
                page = self.grey.copy()
                for i in range(len(label)):
                    x = 54 + i * 19
                    top = y if i == 0 else y + 8
                    bottom = y + (43 if label == 'People' and i == 3 else 32)
                    page[top:bottom, x:x + 16] = 0
                page[y + 10:y + 15, x + 20:x + 25] = 0
                with patch('scorereader.ocr._line', return_value=[(label, 5, 110, 85)]):
                    self.assertIsNone(scan_directions.margin_cue(page, raw))
                    page[y + 27:y + 32, x + 20:x + 25] = 0
                    cue = scan_directions.margin_cue(page, raw)
                self.assertIsNotNone(cue)
                self.assertEqual((cue['mark'], cue['text'], cue['target_x']), (label.lower(), label + ':', 310))
                self.assertIsNone(expression.normalize(cue['text']))
                self.assertEqual(expression.normalize(cue['text'], direction=True), label.lower())
                note = dict(step='C', octave=4, midi=60, alter=0, onset=0, length=2, voice=1, x=378)
                bars = [dict(notes=[note], key=0, clef='G')]
                mark, = markings.attach([staff], {0: bars}, [dict(cue, staff=0)])
                self.assertEqual((mark['onset'], mark['text'], mark['x']), (0, cue['text'], cue['x']))
                self.assertEqual(check_exports([bars], {}), {})
                self.assertEqual(check_split([bars], {}), {})
                for word, confidence in [('Priest', 92), (label, 22), ('Unison', 93)]:
                    with patch('scorereader.ocr._line', return_value=[(word, 5, 110, confidence)]):
                        self.assertIsNone(scan_directions.margin_cue(page, raw))

    def test_paired_pitch_cues_need_the_slash_and_pitch_letter(self):
        image = np.full((250, 620), 255, np.uint8)
        staff = dict(left=10, right=609, space=25, lines=[[(10, 200), (609, 200)]])

        def pitch(x, y):
            cv2.line(image, (x, y), (x, y + 34), 0, 2)
            cv2.ellipse(image, (x, y + 8), (15, 8), 0, -90, 90, 0, 2)
            cv2.circle(image, (23 + x, y + 6), 2, 0, -1)
            cv2.line(image, (23 + x, y + 18), (23 + x, y + 34), 0, 2)
            cv2.putText(image, 'tch', (33 + x, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 0, 2)

        pitch(144, 126)
        cv2.putText(image, 'w', (240, 154), cv2.FONT_HERSHEY_SIMPLEX, .85, 0, 2)
        cv2.line(image, (276, 113), (264, 163), 0, 2)
        cv2.putText(image, 'Deacon', (284, 147), cv2.FONT_HERSHEY_SIMPLEX, 1.12, 0, 2)
        pitch(454, 102)
        cv2.putText(image, 'C', (478, 181), cv2.FONT_HERSHEY_SIMPLEX, 1.48, 0, 2)
        self.assertEqual(scan_directions.pitch_cues(image, staff), [])
        image[143:, 469:] = 255
        cv2.putText(image, 'D', (478, 181), cv2.FONT_HERSHEY_SIMPLEX, 1.48, 0, 2)
        cues = scan_directions.pitch_cues(image, staff)
        self.assertEqual([m['text'] for m in cues], ['Pitch w/Deacon', 'Pitch D'])
        # A cue from the original page has no text crop on the flat staff.
        expression._singer_cues(image, [], cues, [])
        for cue in cues:
            self.assertEqual(expression.normalize(cue['text'], direction=True), 'pitch-cue')
        self.assertIsNone(expression.normalize('Pitch D'))
        image[:, 262:281] = 255
        self.assertEqual(scan_directions.pitch_cues(image, staff), [])

    def test_a_section_number_restores_a_clipped_choir_cue(self):
        words = [_word('7.', 40, width=10), _word('CHOIR', 61), _word('TO', 108, width=20), _word('END', 136)]
        marks = self.read(words, words)
        self.assertEqual([m['text'] for m in marks], ['7. CHOIR TO END'])
        existing = [dict(mark='choir', text='CHOIR TO END', x=120, y=62, staff=0)]
        self.assertEqual(self.read(words, words, existing), [])
        self.assertEqual(existing[0]['text'], '7. CHOIR TO END')
        self.assertEqual(existing[0]['box'][0], 40)
        words[0] = words[0]._replace(confidence=15)
        self.assertEqual(self.read(words), [])

    def test_recitative_at_two_entries(self):
        words = [_word('Recitative', width=86), _word('Recitative', y=170, width=86)]
        marks = self.read(words, words)
        self.assertEqual([(m['mark'], m['staff']) for m in marks], [('recitative', 0), ('recitative', 1)])

    def test_pass_heading_starts_after_the_opening_response(self):
        words = [_word(t, x=150 + j * 50) for j, t in enumerate(('First', 'and', 'second', 'times'))]
        staff = _staff(100)
        staff['repeat_edges'] = [(145, 'repeat_forward')]
        record, = scan_directions._sung_counts(words, [staff], 10, [])
        self.assertEqual(record['text'], 'First and second times')
        self.assertEqual(record['target_x'], 145)
        self.assertTrue(record['before_note'])
        self.assertEqual(expression.normalize(record['text']), 'repeat')
        self.assertFalse(scan_directions._sung_counts(words, [staff], 10, [record]))

    def test_sing_twice_above_the_clef(self):
        words = [_word('Sing'), _word('Twice', x=110)]
        staff = _staff(100)
        record, = scan_directions._sung_counts(words, [staff], 10, [])
        self.assertEqual((record['text'], record['target_x']), ('Sing Twice', staff['x0']))
        self.assertEqual(expression.normalize(record['text']), 'repeat')
        self.assertFalse(scan_directions._sung_counts(words, [_staff(10)], 10, []))
        self.assertFalse(scan_directions._sung_counts(words[:1], [staff], 10, []))

    def test_tempo_after_a_count_that_touches_the_staff(self):
        line = [_word('SING'), _word('THREE', 110), _word('TIMES', 160)]
        for word in ('(Ouicklv)', '(Quicklv)'):
            pace = _word(word, 210)._replace(confidence=21)
            records = self.read([], line + [pace])
            self.assertEqual({m['text'] for m in records}, {'SING THREE TIMES', '(Quickly)'})
            self.assertEqual({m['target_x'] for m in records}, {10})
            self.assertFalse(self.read([], [pace]))

    def test_count_below_the_final_chord_keeps_a_separate_period(self):
        words = [_word('(3', 480, 145), _word('Times)', 530, 145)]
        mark, = self.read(words)
        self.assertEqual(mark['text'], '(3 Times)')
        self.grey[155:158, 573:576] = 0
        mark, = self.read(words, words)
        self.assertEqual(mark['text'], '(3 Times).')
        self.assertEqual(expression.normalize(mark['text']), 'repeat')
        self.assertEqual((mark['staff'], mark['target_x']), (0, 590))
        self.assertFalse(self.read([w._replace(x=w.x - 210) for w in words]))

    def test_slur_joins_the_last_letters_of_a_count(self):
        self.staves[0]['repeat_edges'] = [(200, 'repeat_forward')]
        line = [_word('Sing', 240), _word('twige', 292)._replace(confidence=0, h=18)]
        with patch('scorereader.ocr._line', return_value=[('twice', 3, 32, 82)]):
            repeat, = self.read(line)
        self.assertEqual((repeat['target_x'], repeat['text']), (200, 'Sing twice'))
        self.assertTrue(repeat['before_note'])
        with patch('scorereader.ocr._line', return_value=[('twilight', 3, 32, 95)]):
            self.assertFalse(self.read(line))

    def test_numbered_response_above_and_below_a_staff(self):
        for y, target in [(10, 10), (148, 590)]:
            text = 'Clergy: Repeat No. 1'
            words = [_word(t, 75 + j * 50, y) for j, t in enumerate(text.split())]
            repeat, = self.read(words, words)
            self.assertEqual((repeat['text'], repeat['staff'], repeat['target_x']), (text, 0, target))
            self.assertFalse(self.read(words[:-1]))

    def test_previous_page_title_on_two_lines(self):
        first = [_word(t, 340 + j * 50, 137) for j, t in enumerate(['(Repeat', '"Have', 'mercy'])]
        last = [_word(t, 300 + j * 50, 158) for j, t in enumerate(['on', 'me..."', 'on', 'previous', 'page)'])]
        repeat, = self.read(first + last)
        self.assertEqual(repeat['text'], '(Repeat “Have mercy on me...” on previous page)')
        self.assertEqual((repeat['staff'], repeat['target_x']), (0, 590))
        self.assertEqual(expression.normalize(repeat['text']), 'repeat')
        self.assertFalse(self.read(first))

    def test_complete_qualifiers(self):
        for phrase, name in [('[poco rit.]', 'ritardando'), ('[a tempo]', 'a-tempo'),
                             ('Tempo 1', 'tempo-primo'), ('Not quickly', 'not-quickly'),
                             ('(Sung quickly)', 'sung-quickly'), ('senza rit', 'senza-ritardando'),
                             ('Slowly if one priest and no deacon', 'slowly')]:
            with self.subTest(phrase=phrase):
                words = [_word(t, 30 + i * 50) for i, t in enumerate(phrase.split())]
                mark, = self.read(words, words)
                self.assertEqual((mark['mark'], mark['text'], mark['staff']), (name, phrase, 0))
                self.assertEqual(expression.normalize(mark['text']), name)

    def test_keep_different_staves_and_suppress_partial_copy(self):
        heading = dict(mark='vivace', x=227, y=59, text='Vivace e leggiero possibile', box=[64, 50, 390, 68])
        words = [_word('Vivace'), _word('pp', 25, 170, 26), _word('legato', 60, 170)]
        found = self.read(words, words, [heading])
        self.assertEqual([(m['staff'], m['text'], m['target_x']) for m in found], [(1, 'legato', 10)])

    def test_repeated_instructions_need_matching_ink(self):
        sample = np.full((14, 42), 255, np.uint8)
        cv2.putText(sample, 'legato', (0, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0)
        self.grey[55:69, 180:222] = sample
        self.grey[167:181, 190:232] = sample
        words = [_word('legato', 180)]
        found = self.read(words)
        self.assertEqual([(m['staff'], m['text']) for m in found], [(0, 'legato'), (1, 'legato')])
        self.assertEqual(self.read(words, existing=[found[1]]), found[:1])
        self.grey[167:181, 190:232] = 255
        self.assertEqual(self.read(words), found[:1])

    def test_do_not_turn_senza_rit_into_ritardando(self):
        partial = [_word('enza', 280), _word('ril', 326)]
        self.assertFalse(self.read(partial))
        other = [_word('senza', 268, 170), _word('il', 314, 170)]
        found, = self.read(partial + other)
        self.assertEqual((found['text'], found['mark']), ('senza rit', 'senza-ritardando'))
        self.assertFalse(self.read(partial + [_word('senza', 50, 170)]))

    def test_recover_period_and_colon_from_print(self):
        self.grey[65:68, 104:107] = 0
        self.assertEqual(self.read([_word('rit')])[0]['text'], 'rit.')
        self.grey[58:61, 104:107] = 0
        self.grey[66:68, 112:169] = 0
        mark, = self.read([_word('rit')])
        self.assertEqual(mark['text'], 'rit:')
        self.assertEqual(expression.normalize(mark['text']), 'ritardando')

    def test_opening_dynamic_over_a_rest(self):
        staff = dict(_staff(105), rest_x=[132])
        tempo = dict(text='Not quickly', mark='not-quickly', staff=0, box=[164, 50, 263, 67],
                     x=213, y=58, target_x=173)
        level = dict(mark='p', x=136, y=65)
        expression._tempo_targets([dict(staff, barlines=[150])], [tempo], [level])
        self.assertEqual(tempo['target_x'], 173)
        expression._tempo_targets([staff], [tempo], [level])
        self.assertEqual(tempo['target_x'], 136)

    def test_return_after_aligned_count(self):
        found = self.read([], [_word('TIMES', 250), _word('(Quickly)', 300)])
        self.assertEqual(found[0]['target_x'], 10)

    def test_reject_lyric_syllables_and_titles(self):
        self.assertEqual(self.read([_word('Spi-', 20), _word('rit', 110)]), [])
        for text in ('rit,', 'joyfully', 'FAST', 'quickly)', 'Quietly;', 'RIT', 'Slowly,', 'Psalms'):
            with self.subTest(text=text):
                self.assertEqual(self.read([_word(text)]), [])
        self.assertEqual(self.read([_word('Slowly'), _word('and', 107)]), [])

    def test_keep_staff_clipping_local(self):
        self.grey[105, 8:589] = 0
        clear = scan_directions._clear_staves(self.grey, self.staves, 10)
        self.assertEqual(clear[105, 100], 255)
        self.assertEqual(self.grey[105, 100], 0)

    @patch('subprocess.run')
    def test_retry_the_same_staff_image_after_a_timeout(self, run):
        self.grey[105, 8:589] = 0
        row = b'5\t1\t1\t1\t1\t1\t76\t71\t44\t14\t97.2\tTenderly\n'
        timeout = subprocess.TimeoutExpired('tesseract', 20)
        run.side_effect = [timeout, subprocess.CompletedProcess([], 0, stdout=row),
                           subprocess.CompletedProcess([], 0, stdout=b'')]
        mark, = scan_directions.read(self.grey, self.staves, 10, [], 'tesseract')
        self.assertEqual((mark['mark'], mark['text'], mark['x']), ('tenderly', 'Tenderly', 82))
        self.assertEqual(run.call_count, 3)
        first, retry, cleared = run.call_args_list
        self.assertNotEqual(first.kwargs['input'], cleared.kwargs['input'])
        self.assertEqual(first.kwargs['input'], retry.kwargs['input'])
        self.assertGreater(retry.kwargs['timeout'], first.kwargs['timeout'])
        run.reset_mock()
        run.side_effect = timeout
        self.assertEqual(scan_directions._words(self.grey, 'tesseract'), [])
        self.assertEqual(run.call_count, 2)

    @patch('subprocess.run')
    def test_tsv_coordinates_and_failed_ocr(self, run):
        row = b'5\t1\t1\t1\t1\t1\t76\t71\t42\t14\t91.2\tAllegro\n'
        run.side_effect = [subprocess.CompletedProcess([], 0, stdout=b'bad row\n' + row),
                           subprocess.TimeoutExpired('tesseract', 20), subprocess.TimeoutExpired('tesseract', 40)]
        mark, = scan_directions.read(self.grey, self.staves, 10, [], 'tesseract')
        self.assertEqual((mark['text'], mark['x'], mark['y']), ('Allegro', 81, 62))
        run.side_effect = FileNotFoundError()
        self.assertEqual(scan_directions.read(self.grey, self.staves, 10, [], 'tesseract'), [])
