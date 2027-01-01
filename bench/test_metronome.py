"""Check the beat, tempo, voice, and time of metronome marks."""
from io import StringIO
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from bench.audit_markings import check_exports
from bench.compare_markings import _has_assignment, compare
from bench.test_abc_roundtrip import _note, musicxml_to_parts
from scorereader import expression, markings, metronome
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


class MetronomeTest(unittest.TestCase):
    @staticmethod
    def _relations(*labels):
        return [[dict(notes=[_note(0, 1, 1, 'C', 4)], key=0, clef='G',
                      markings=[dict(mark='metronome', text=text, onset=0) for text in labels])]]

    def test_metric_modulation_musicxml(self):
        for text, first, second in [('♪ = ♪', 'eighth', 'eighth'), ('𝅗𝅥. = ♩.', 'half', 'quarter')]:
            parts = self._relations(text)
            root = ET.fromstring(musicxml(parts))
            symbol = root.find('.//metronome')
            source = StringIO(musicxml(parts, names={0: "Soprano"}))
            self.assertEqual(musicxml_to_parts(source)[2], {0: "Soprano"})
            self.assertEqual([b.text for b in symbol.findall('beat-unit')], [first, second])
            self.assertEqual(len(symbol.findall('beat-unit-dot')), text.count('.'))
            self.assertIsNone(symbol.find('per-minute'))
            self.assertIsNone(root.find('.//sound'))
            self.assertEqual(check_exports(parts, {}), {})

    def test_vector_metric_modulation(self):
        staves = [dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=70, bottom=80,
                      fontname='Maestro' if c in 'qe' else 'Times')
                 for i, c in enumerate('q = c. 80(e = e)', 20)]
        speed, relation = metronome.vector(chars, {'Maestro'}, staves)
        self.assertEqual((speed['text'], relation['text']), ('♩ = c. 80', '♪ = ♪'))
        self.assertEqual(speed['target_x'], relation['target_x'])
        self.assertEqual(metronome.vector([dict(c, fontname='Times') for c in chars], set(), staves), [])

    def test_metric_modulation_abc(self):
        for labels, field in [(('♪ = ♪',), '"^♪ = ♪"'),
                              (('♩ = c. 80', '♪ = ♪'), '"^♩ = c. 80 (♪ = ♪)"'),
                              (('♩ = 80', '♪ = ♪'), '[Q:1/4=80 " (♪ = ♪)"]')]:
            parts = self._relations(*labels)
            abc = to_abc(parts)
            self.assertEqual(abc.count('[Q:'), int(field.startswith('[Q:')))
            self.assertIn(field, abc)
            self.assertEqual(check_exports(parts, {}), {})

    def test_tempo_annotation_at_rest(self):
        parts = self._relations('♩ = c. 80', '♪ = ♪')
        bar = parts[0][0]
        bar['notes'] = []
        bar['rests'] = [dict(onset=0, length=1, voice=1, rest=True)]
        for mark in bar['markings']:
            mark['placement'] = 'below'
        self.assertIn('"_♩ = c. 80 (♪ = ♪)"z', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_scanned_eighth_note_relation(self):
        import numpy as np

        ink = np.zeros((200, 400), np.uint8)
        for x in (70, 150):
            ink[20:84, x + 19:x + 22] = 1
            ink[70:88, x:x + 22] = 1
            ink[31:39, x + 22:x + 33] = 1
            ink[34:62, x + 32:x + 36] = 1
        ink[69:72, 120:137] = 1
        ink[78:81, 120:137] = 1
        staves = [dict(x0=10, x1=390, rows=[120, 140, 160, 180, 200])]
        layers = dict(ink=ink, space=20)
        mark, = metronome.scan(layers, staves)
        self.assertEqual(mark['text'], '♪ = ♪')
        heads = [dict(cx=x, cy=79, place=8) for x in (80, 160)]
        self.assertEqual(metronome.without_beats(layers, heads), [])
        before = dict(notes=[_note(3, 1, 1, 'G', 4, x=79)])
        after = dict(time=(6, 8, None), notes=[_note(0, 1, 1, 'A', 4, x=302)])
        result, = markings.attach(staves, {0: [before, after]}, [mark])
        self.assertEqual((result['bar'], result['onset']), (1, 0))
        without_meter = dict(notes=after['notes'])
        result, = markings.attach(staves, {0: [before, without_meter]}, [mark])
        self.assertEqual((result['bar'], result['onset']), (1, 0))
        ink[:, 172:] = 0
        self.assertEqual(metronome.scan(layers, staves), [])

    def test_music_fonts_and_text(self):
        def glyph(text, x, font='Times', y=73):
            return dict(text=text, x0=x, x1=x + 5, top=y - 10, bottom=y, size=10, fontname=font)

        staves = [dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [glyph('=', 40), glyph('4', 49), glyph('3', 54)]
        beats = [('BravuraText', '\ueca5', '♩'), ('EngraverTextT', 'q', '♩'), ('Anonymous', '\uf068', '𝅗𝅥')]
        for font, code, label in beats:
            beat = [glyph(code, 28, font, 82), glyph('.', 34, font, 82)]
            result, = metronome.vector(beat + chars, {'Anonymous'}, staves)
            self.assertEqual(result['text'], label + '. = 43')
            self.assertEqual(result['staff'], 0)
        self.assertEqual(metronome.vector([glyph('q', 28)] + chars, set(), staves), [])
        self.assertEqual(metronome.vector(chars, set(), staves), [])

    def test_private_digit_codes(self):
        staves = [dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])]
        for raw, label in [('ò72-76', '♩ = 72-76'), ('h= 60-64', '𝅗𝅥 = 60-64')]:
            chars = [dict(text=chr(ord(c) + 0xf000), x0=i * 5, x1=i * 5 + 5, size=10, top=50, bottom=60,
                          fontname='F1') for i, c in enumerate(raw, 5)]
            mark, = metronome.vector(chars, {'F1'}, staves)
            self.assertEqual(mark['text'], label)

    def test_words_above_combined_tempo_glyph(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=chr(ord(c) + 0xf000), x0=i * 5, x1=i * 5 + 5, size=16, top=49, bottom=65,
                      fontname='F1') for i, c in enumerate('ò64-68', 26)]
        chars[0].update(size=22, top=48, bottom=70, y1=700, matrix=(1, 0, 0, 1, 0, 697))
        mark, = metronome.vector(chars, {'F1'}, staves)
        words = [dict(text='Quietly', x0=101, x1=133, top=30, bottom=40),
                 dict(text='flowing', x0=135, x1=168, top=30, bottom=40)]
        self.assertEqual(expression.without_markings(words, [mark]), words)

    def test_private_tempo_at_staff_edge(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=chr(ord(c) + 0xf000), x0=i * 5, x1=i * 5 + 5, size=10, top=95, bottom=105,
                      fontname='F1' if c.isdigit() else 'F2') for i, c in enumerate('q=88', 15)]
        mark, = metronome.vector(chars, {'F1'}, staves)
        self.assertEqual(mark['text'], '♩ = 88')
        self.assertLess(mark['y'], staves[0]['lines'][0])

    def test_tempo_after_instructions(self):
        staves = [dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 6, x1=i * 6 + 6, size=12, top=55, bottom=67, fontname='Times')
                 for i, c in enumerate('With motion (♩ = 92)', 15)]
        tempo, = metronome.vector(chars, set(), staves)
        notes = [_note(t, 1, 1, 'C', 4, x=90 + t * 40) for t in range(4)]
        record, = markings.attach(staves, {0: [dict(notes=notes)]}, [tempo])
        self.assertEqual(record['onset'], 0)
        self.assertGreater(record['x'], 162)
        numeric, = metronome.vector(chars[13:], set(), staves)
        self.assertEqual(numeric['target_x'], 168)

    def test_first_voice_for_shared_tempo(self):
        staves = [dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])]
        bar = dict(notes=[_note(0, 1, v, 'C', 4, x=x) for v, x in ((1, 100), (2, 99))])
        symbol = dict(mark='metronome', x=61, y=70, text='♩ = 76')
        record, = markings.attach(staves, {0: [bar]}, [symbol])
        self.assertEqual(record['voice'], 1)

    def test_embedded_font_baseline(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 6, x1=i * 6 + 6, size=16, top=92, bottom=108,
                      y1=700, matrix=(1, 0, 0, 1, 0, 710), fontname='EngraverTextT')
                 for i, c in enumerate('q=72', 6)]
        mark, = metronome.vector(chars, set(), staves)
        self.assertEqual(mark['y'], 78)
        self.assertEqual(mark['text'], '♩ = 72')

    def test_phrase_with_smaller_text_font(self):
        staves = [dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=6, top=78, bottom=84, fontname='Times')
                 for i, c in enumerate('Maestoso. h = 82', 16)]
        chars[10].update(size=17, top=79, bottom=96, fontname='Petrucci', y1=700, matrix=(1, 0, 0, 1, 0, 699))
        mark, = metronome.vector(chars, {'Petrucci'}, staves)
        self.assertEqual(mark['target_x'], 80)

    def test_scanned_tempo(self):
        import cv2
        import numpy as np

        staves = [dict(x0=10, x1=390, rows=[110, 130, 150, 170, 190])]
        ink = np.zeros((200, 400), np.uint8)
        cv2.ellipse(ink, (55, 59), (8, 6), -25, 0, 360, 1, -1)
        ink[20:60, 61:63] = 1
        ink[48:51, 80:98] = 1
        ink[56:59, 80:98] = 1
        ink[40:68, 108:125] = 1
        ink[40:68, 130:147] = 1
        self.assertEqual(metronome.beat_tops(ink, 20), [(47, 20)])
        self.assertEqual(metronome.beat_tops(ink[:48], 20), [])
        self.assertEqual(metronome.beat_tops(ink[:10], 20), [])
        layers = dict(ink=ink, space=20)
        with patch('scorereader.ocr._line', return_value=[('76', 2, 49, 95)]):
            mark, = metronome.scan(layers, staves)
            self.assertEqual(mark['text'], '♩ = 76')
            faded = ink.copy()
            faded[48:59, 80:98] = 0
            grey = 255 - ink * 255
            grey[ink != faded] = 155
            mark, = metronome.scan(dict(layers, ink=faded, grey=grey), staves)
            self.assertEqual(mark['text'], '♩ = 76')
            punctuation = ink.copy()
            punctuation[54:70, 155:163] = 1
            punctuation[40:48, 155:163] = 1
            mark, = metronome.scan(dict(layers, ink=punctuation), staves)
            self.assertEqual(mark['text'], '♩ = 76')
            shifted = np.pad(ink, ((0, 0), (130, 0)))
            for x in range(34, 119, 18):
                shifted[44:68, x:x + 12] = 1
            shifted_mark, = metronome.scan(dict(layers, ink=shifted), staves)
            self.assertEqual(shifted_mark['target_x'], 34)
            ink[57:61, 52:59] = 0
            ink[56:60, 69:73] = 1
            mark, = metronome.scan(layers, staves)
            self.assertEqual(mark['text'], '𝅗𝅥. = 76')
            ink[56:59, 80:98] = 0
            self.assertEqual(metronome.scan(layers, staves), [])

    def test_low_equals_sign_before_three_digits(self):
        # The round last digit extends one pixel above the other two.
        rects = [(18, 15, 16, 27, 225), (36, 15, 16, 27, 225), (52, 14, 22, 28, 330)]
        digits = metronome._digit_boxes(rects, 15, 40, 21)
        self.assertEqual(digits, [r[:4] for r in rects])
        for extra in [(52, 10, 22, 35, 330), (75, 14, 22, 28, 330)]:
            self.assertEqual(metronome._digit_boxes(rects[:2] + [extra], 15, 40, 21), digits[:2])

    def test_handwritten_one_before_two_digits_and_a_parenthesis(self):
        import numpy as np

        ink = np.zeros((260, 350), np.uint8)
        ink[20:99, 61:66] = 1
        ink[76:99, 32:66] = 1
        ink[57:62, 90:111] = 1
        ink[72:77, 90:111] = 1
        ink[47:94, 133:139] = 1
        ink[52:87, 153:173] = 1
        ink[52:86, 183:204] = 1
        ink[20:100, 205:230] = 1
        staff = dict(x0=10, x1=340, rows=[130, 160, 190, 220, 250])
        with patch('scorereader.ocr._line', side_effect=[[], [], [('|00', 12, 109, 64)]]):
            mark, = metronome.scan(dict(ink=ink, space=30), [staff])
            self.assertEqual(mark['text'], '♩ = 100')
            self.assertEqual(mark['box'][2], 204)
        ink[47:94, 133:149] = 1
        with patch('scorereader.ocr._line', return_value=[('|00', 12, 109, 64)]):
            self.assertEqual(metronome.scan(dict(ink=ink, space=30), [staff]), [])

    def test_short_stems_and_thick_equals_signs(self):
        import numpy as np

        ink = np.zeros((300, 370), np.uint8)
        staff = dict(x0=10, x1=360, rows=[150, 180, 210, 240, 270])
        ink[86:95, 121:142] = ink[98:107, 121:142] = 1
        ink[78:113, 159:187] = ink[78:113, 198:222] = 1
        ink[51:124, 223:245] = 1
        ink[46:111, 92:98] = ink[88:111, 42:98] = 1
        ink[93:105, 50:89] = 0
        with patch('scorereader.ocr._line', return_value=[('72', 12, 78, 90)]):
            mark, = metronome.scan(dict(ink=ink, space=30), [staff])
            self.assertEqual(mark['text'], '𝅗𝅥 = 72')
            self.assertEqual(mark['box'][2], 222)
            ink[:, :110] = 0
            ink[49:96, 88:98] = ink[96:114, 52:86] = 1
            mark, = metronome.scan(dict(ink=ink, space=30), [staff])
            self.assertEqual(mark['text'], '♩ = 72')
            ink[49:96, 88:98] = 0
            self.assertEqual(metronome.scan(dict(ink=ink, space=30), [staff]), [])

    def test_handwritten_quarter_with_a_separate_stem(self):
        import numpy as np

        ink = np.zeros((290, 350), np.uint8)
        ink[25:92, 70:81] = 1
        ink[93:121, 34:69] = 1
        ink[59:68, 116:139] = 1
        ink[72:80, 114:143] = 1
        ink[48:93, 166:176] = 1
        ink[45:93, 191:222] = 1
        ink[46:90, 236:270] = 1
        staff = dict(x0=10, x1=340, rows=[158, 189, 220, 251, 282])
        with patch('scorereader.ocr._line', return_value=[('120', 12, 99, 95)]):
            mark, = metronome.scan(dict(ink=ink, space=31), [staff])
            self.assertEqual(mark['text'], '♩ = 120')
            ink[25:92, 70:81] = 0
            self.assertEqual(metronome.scan(dict(ink=ink, space=31), [staff]), [])

    def test_long_thin_stem_on_a_quarter_note_before_the_speed(self):
        import numpy as np

        ink = np.zeros((235, 225), np.uint8)
        ink[13:99, 54:56] = 1
        ink[81:99, 30:56] = 1
        ink[80:83, 65:86] = 1
        ink[90:93, 65:86] = 1
        for x in (101, 125):
            ink[73:100, x:x + 21] = 1
        staff = dict(x0=8, x1=220, rows=[141, 161, 181, 201, 221])
        layers = dict(ink=ink, space=20)
        with patch('scorereader.ocr._line', return_value=[('80', 12, 82, 92)]):
            mark, = metronome.scan(layers, [staff])
            self.assertEqual((mark['text'], mark['staff']), ('♩ = 80', 0))
            ink[40, 46:56] = 1
            self.assertEqual(metronome.scan(layers, [staff]), [])

    def test_tall_half_note_at_the_rounded_staff_height(self):
        import numpy as np

        ink = np.zeros((196, 310), np.uint8)
        ink[8:86, 60:64] = 1
        ink[68:86, 41:64] = 1
        ink[72:82, 44:60] = 0
        ink[64:68, 76:99] = 1
        ink[73:77, 76:99] = 1
        for x in (112, 135, 178, 201):
            ink[54:86, x:x + 19] = 1
        ink[69:73, 158:173] = 1
        staff = dict(x0=10, x1=300, rows=[110, 130, 150, 170, 190])
        with patch('scorereader.ocr._line', side_effect=[[('76', 12, 60, 94)], [('88', 12, 60, 96)]]):
            mark, = metronome.scan(dict(ink=ink, space=19.45), [staff])
        self.assertEqual(mark['text'], '𝅗𝅥 = 76-88')
        ink[7, 60:64] = 1
        self.assertEqual(metronome.scan(dict(ink=ink, space=19.45), [staff]), [])

    def test_expression_before_a_tempo_range(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])
        words = [dict(text=text, x0=x, x1=x + width, top=68, bottom=80)
                 for text, x, width in [('More', 60, 30), ('fervently', 94, 54)]]
        mark, = expression.vector(words, [staff])
        self.assertEqual((mark['mark'], mark['text']), ('more-fervently', 'More fervently'))
        verse = [dict(words[0], text='Pray', x0=28, x1=56), *words]
        self.assertEqual(expression.vector(verse, [staff]), [])

    def test_tempo_range_with_touching_bars_and_a_short_dash(self):
        import numpy as np

        ink = np.zeros((250, 450), np.uint8)
        for x in [31, 58, 85]:
            ink[62:98, x:x + 20] = 1
        ink[20:98, 147:152] = 1
        ink[79:98, 133:152] = 1
        ink[74:93, 168:194] = 1
        ink[82:86, 170:194] = 0
        ink[60:98, 208:231] = 1
        ink[61:99, 235:255] = 1
        ink[79:89, 270:283] = 1
        ink[58:100, 298:320] = 1
        ink[60:98, 324:346] = 1
        staff = dict(x0=10, x1=440, rows=[148, 172, 196, 220, 244])
        with patch('scorereader.ocr._line', side_effect=[[('72', 12, 60, 96)], [('80', 12, 58, 95)]]):
            mark, = metronome.scan(dict(ink=ink, space=24), [staff])
            self.assertEqual((mark['text'], mark['target_x']), ('♩ = 72-80', 31))
            ink[82:86, 170:194] = 1
            self.assertEqual(metronome.scan(dict(ink=ink, space=24), [staff]), [])

    def test_handwritten_beat_in_parentheses_with_a_filled_equals_sign(self):
        import numpy as np

        ink = np.zeros((300, 400), np.uint8)
        ink[77:131, 61:74] = 1
        ink[45:107, 124:135] = 1
        ink[110:139, 94:124] = 1
        ink[94:112, 158:179] = 1
        ink[81:123, 187:198] = 1
        ink[83:122, 209:230] = 1
        ink[79:121, 234:253] = 1
        ink[79:127, 265:276] = 1
        staff = dict(x0=10, x1=390, rows=[160, 190, 220, 250, 280])
        with patch('scorereader.ocr._line', return_value=[('104', 12, 72, 91)]):
            mark, = metronome.scan(dict(ink=ink, space=30), [staff])
            self.assertEqual(mark['text'], '♩ = 104')
            ink[:, 260:] = 0
            self.assertEqual(metronome.scan(dict(ink=ink, space=30), [staff]), [])

    def test_range_dash_joined_to_last_digit_of_first_number(self):
        import numpy as np

        ink = np.zeros((240, 350), np.uint8)
        ink[25:96, 64:68] = 1
        ink[76:96, 46:68] = 1
        ink[81:91, 51:63] = 0
        ink[74:82, 82:106] = 1
        ink[84:91, 82:106] = 1
        for x in (120, 142, 164, 212, 234, 256):
            ink[62:96, x:x + 20] = 1
        ink[81:86, 184:211] = 1
        staff = dict(x0=10, x1=330, rows=[140, 160, 180, 200, 220])

        def read(crop):
            self.assertEqual(crop.shape, (34, 64))
            return '104' if crop[0, 0] else '112'

        ink[62, 212] = 0
        with patch('scorereader.metronome._speed', side_effect=read):
            mark, = metronome.scan(dict(ink=ink, space=19.8), [staff])
            self.assertEqual(mark['text'], '𝅗𝅥 = 104-112')

    def test_square_equals_sign_between_a_beat_and_a_speed(self):
        import numpy as np

        ink = np.zeros((220, 410), np.uint8)
        ink[21:72, 99:105] = 1
        ink[59:73, 80:105] = 1
        ink[46:62, 115:131] = 1
        ink[42:67, 139:145] = 1
        ink[42:67, 150:188] = 1
        staff = dict(x0=18, x1=390, rows=[105, 125, 145, 165, 185])

        def scan():
            with patch('scorereader.ocr._line', return_value=[('108', 2, 49, 95)]):
                return metronome.scan(dict(ink=ink, space=20), [staff])

        ink[53:56, 115:120] = 0
        ink[53:56, 126:131] = 0
        self.assertFalse(scan())
        ink[28:78, 63:70] = 1
        ink[27:77, 194:201] = 1
        mark, = scan()
        self.assertEqual(mark['text'], '♩ = 108')
        ink[46:62, 115:131] = 1
        self.assertFalse(scan())

    def test_detached_stem_and_joined_equals_sign(self):
        import numpy as np

        ink = np.zeros((200, 400), np.uint8)
        ink[20:41, 44:46] = 1
        ink[44:61, 26:46] = 1
        ink[48:57, 30:42] = 0
        ink[44:56, 53:73] = 1
        ink[34:61, 82:117] = 1
        self.assertEqual(metronome.beat_tops(ink, 21), [(26, 20)])
        layers = dict(ink=ink, grey=255 - ink * 255, space=21)
        staves = [dict(x0=10, x1=390, rows=[110, 130, 150, 170, 190])]
        with patch('scorereader.ocr._line', return_value=[('48', 2, 49, 95)]):
            mark, = metronome.scan(layers, staves)
            self.assertEqual(mark['text'], '𝅗𝅥 = 48')
        ink[20:41] = 0
        self.assertEqual(metronome.beat_tops(ink, 21), [])

    def test_two_masks_of_a_single_tempo(self):
        import numpy as np

        ink = np.zeros((200, 400), np.uint8)
        ink[18:55, 44:46] = 1
        ink[57:74, 26:46] = 1
        ink[60:71, 30:42] = 0
        ink[57:69, 53:73] = 1
        ink[62:64, 56:73] = 0
        ink[47:74, 82:117] = 1
        self.assertEqual(metronome.beat_tops(ink, 21), [(26, 18)])
        grey = 255 - ink * 255
        ink[:, :80] = 0
        layers = dict(ink=ink, grey=grey, space=21)
        staves = [dict(x0=10, x1=390, rows=[110, 130, 150, 170, 190])]
        with patch('scorereader.ocr._line', return_value=[('48', 2, 49, 95)]):
            mark, = metronome.scan(layers, staves)
            self.assertEqual(mark['text'], '𝅗𝅥 = 48')

    def test_tempo_beat_above_staff_is_no_note(self):
        import numpy as np

        ink = np.zeros((180, 400), np.uint8)
        ink[30:79, 44:46] = 1
        ink[67:79, 31:46] = 1
        ink[68:71, 50:65] = 1
        ink[73:76, 50:65] = 1
        layers = dict(ink=ink, space=24)
        beat = dict(cx=38, cy=73, place=6)
        note = dict(cx=149, cy=106, place=3)
        heads = [beat, note]
        self.assertEqual(metronome.without_beats(layers, heads), heads)
        ink[47:79, 75:97] = 1
        ink[47:79, 99:125] = 1
        self.assertEqual(metronome.without_beats(layers, heads), [note])
        beat['ledgers'] = [72]
        self.assertEqual(metronome.without_beats(layers, heads), heads)

    def test_scanned_limit_with_joined_beat(self):
        import numpy as np

        ink = np.zeros((250, 500), np.uint8)
        ink[30:85, 73:75] = 1
        ink[65:85, 50:75] = 1
        ink[68:82, 53:72] = 0
        words = [dict(text=word, x0=x, x1=x + width, top=30, bottom=87) for word, x, width in
                 [('Jno', 50, 88), ('faster', 150, 123), ('than', 290, 90), ('60', 393, 56)]]
        staff = dict(x0=20, x1=460, rows=[145, 165, 185, 205, 225])
        layers = dict(ink=ink, space=20)
        mark, = metronome.scan(layers, [staff], words)
        self.assertEqual(mark['text'], '𝅗𝅥 no faster than 60')
        ink[:] = 0
        self.assertEqual(metronome.scan(layers, [staff], words), [])

    def test_scanned_approximate_rate(self):
        import numpy as np

        ink = np.zeros((250, 400), np.uint8)
        ink[30:79, 44:46] = 1
        ink[67:79, 31:46] = 1
        ink[68:71, 50:65] = 1
        ink[73:76, 50:65] = 1
        ink[63:82, 75:91] = 1
        ink[66:79, 78:91] = 0
        ink[78:82, 94:98] = 1
        for x in (113, 134, 155):
            ink[54:82, x:x + 16] = 1
        staff = dict(x0=10, x1=350, rows=[130, 150, 170, 190, 210])
        with patch('scorereader.ocr._line', return_value=[('108', 2, 85, 90)]):
            mark, = metronome.scan(dict(ink=ink, space=20), [staff])
            self.assertEqual(mark['text'], '♩ = c. 108')
            # A damaged half note can have a gap that reaches the bottom of the head.
            ink[70:79, 34:42] = 0
            mark, = metronome.scan(dict(ink=ink, space=20), [staff])
            self.assertEqual(mark['text'], '𝅗𝅥 = c. 108')
            ink[70:79, 34:42] = 1
        ink[:, 94:] = 0
        ink[63:82, 94:112] = 1
        ink[78:82, 114:118] = 1
        ink[54:82, 133:149] = 1
        ink[54:82, 151:167] = 1
        ink[54:88, 170:181] = 1
        with patch('scorereader.ocr._line', return_value=[('44', 2, 50, 90)]):
            mark, = metronome.scan(dict(ink=ink, space=20), [staff])
            self.assertEqual(mark['text'], '♩ = ca. 44')

    def test_faded_equals_bar_and_two_joined_italic_digits(self):
        import numpy as np

        ink = np.zeros((200, 320), np.uint8)
        for x in (30, 49, 68, 87):
            ink[53:78, x:x + 13] = 1
        ink[40:78, 144:146] = 1
        ink[68:78, 134:146] = 1
        ink[70:74, 153:162] = 1
        ink[53:78, 166:181] = 1
        ink[53:78, 185:227] = 1
        staff = dict(x0=10, x1=300, rows=[110, 130, 150, 170, 190])

        def scan():
            return metronome.scan(dict(ink=ink, grey=255 - ink * 255, space=20), [staff])

        with patch('scorereader.ocr._line', return_value=[('150', 12, 97, 93)]):
            mark, = scan()
            self.assertEqual((mark['text'], mark['target_x']), ('♩ = 150', 30))
            ink[:, :110] = 0
            self.assertEqual(scan(), [])
            ink[63:65, 153:162] = 1
            ink[72:74, 153:162] = 0
            mark, = scan()
            self.assertEqual(mark['text'], '♩ = 150')

    def test_dark_strokes_separate_a_blurred_equals_sign(self):
        import numpy as np

        grey = np.full((170, 280), 255, np.uint8)
        grey[24:60, 41:43] = 32
        grey[50:60, 33:43] = 32
        grey[49:57, 50:63] = 116
        grey[49:51, 50:63] = 32
        grey[55:57, 50:63] = 32
        for x in (70, 86, 102):
            grey[36:60, x:x + 13] = 32
        staff = dict(x0=10, x1=250, rows=[80, 100, 120, 140, 160])

        def scan():
            ink = (grey < 160).astype(np.uint8)
            return metronome.scan(dict(ink=ink, grey=grey, space=20), [staff])

        with patch('scorereader.ocr._line', return_value=[('126', 2, 60, 93)]):
            mark, = scan()
            self.assertEqual(mark['text'], '♩ = 126')
            grey[55:57, 50:63] = 116
            self.assertEqual(scan(), [])

    def test_joined_digits(self):
        import numpy as np

        ink = np.zeros((170, 280), np.uint8)
        ink[30:58, 41:43] = 1
        ink[48:58, 33:43] = 1
        ink[48:50, 54:69] = 1
        ink[54:56, 54:69] = 1
        ink[40:69, 78:114] = 1
        staff = dict(x0=10, x1=240, rows=[80, 100, 120, 140, 160])
        with patch('scorereader.ocr._line', side_effect=[[('2', 2, 40, 68)], [('72', 2, 36, 80)]]):
            mark, = metronome.scan(dict(ink=ink, space=22), [staff])
            self.assertEqual(mark['text'], '♩ = 72')

    def test_tempo_change(self):
        staves = [dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])]
        bar = dict(notes=[_note(t, 1, 1, 'C', 4, x=x) for t, x in enumerate((60, 120, 180, 240))],
                   key=0, clef='G')
        symbols = [dict(mark='metronome', x=x, y=72, text=text)
                   for x, text in [(42, '♩ = 76'), (176, '𝅗𝅥. = 43'), (240, '♪ = 95')]]
        result = markings.attach(staves, {0: [bar]}, symbols)
        self.assertEqual([m['onset'] for m in result], [0, 2, 3])
        self.assertTrue(_has_assignment(result[0]))
        self.assertFalse(_has_assignment(dict(result[0], text=None)))
        self.assertEqual(compare(result, [dict(m, text='♩ = 99') for m in result])[0], result)
        parts = [[bar]]
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual([e.text for e in xml.findall('.//beat-unit')], ['quarter', 'half', 'eighth'])
        self.assertEqual([e.text for e in xml.findall('.//per-minute')], ['76', '43', '95'])
        self.assertEqual(len(xml.findall('.//metronome/beat-unit-dot')), 1)
        self.assertEqual([e.get('tempo') for e in xml.findall('.//sound')], ['76', '129', '47.5'])
        for field in ['[Q:1/4=76]', '[Q:3/4=43]', '[Q:1/8=95]']:
            self.assertIn(field, to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_range_without_playback_speed(self):
        mark = dict(mark='metronome', onset=0, text='♩ = 108–120')
        parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[mark], key=0, clef='G')]]
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual(xml.findtext('.//per-minute'), '108–120')
        self.assertIsNone(xml.find('.//sound'))
        self.assertIn('[Q:"♩ = 108–120"]', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_approximate_rate(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        for offset in (0, 0xf000):
            chars = [dict(text=chr(ord(c) + offset), x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81,
                          fontname='EngraverTextT') for i, c in enumerate('{q = c 108}', 11)]
            mark, = metronome.vector(chars, set(), staves)
            self.assertEqual(mark['text'], '♩ = c. 108')
        parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[dict(mark, onset=0)], key=0, clef='G')]]
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual(xml.findtext('.//per-minute'), 'c. 108')
        self.assertIsNone(xml.find('.//sound'))
        self.assertIn('"^♩ = c. 108"', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_music_font_equals_sign(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        for font in ('Petrucci', 'Maestro'):
            chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81, fontname=font)
                     for i, c in enumerate('h»ca. 44', 11)]
            self.assertEqual(metronome.vector([dict(c, fontname='Times') for c in chars], set(), staves), [])
            for char in chars[2:]:
                char.update(fontname='Times', top=62, bottom=72, y1=720, matrix=(1, 0, 0, 1, 0, 701))
            mark, = metronome.vector(chars, {font}, staves)
            self.assertEqual(mark['text'], '𝅗𝅥 = ca. 44')
            parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[dict(mark, onset=0)], key=0, clef='G')]]
            xml = ET.fromstring(musicxml(parts))
            self.assertEqual(xml.findtext('.//per-minute'), 'ca. 44')
            self.assertIsNone(xml.find('.//sound'))
            self.assertIn('"^𝅗𝅥 = ca. 44"', to_abc(parts))
            self.assertEqual(check_exports(parts, {}), {})

    def test_ritardando_before_a_new_tempo(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=16, top=65, bottom=81,
                      fontname='Times' if i < 28 else 'Petrucci')
                 for i, c in enumerate('rit.    q»60', 20)]
        mark, = metronome.vector(chars, {'Petrucci'}, staves)
        bar = dict(notes=[_note(0, 3, 1, 'C', 4, x=100), _note(3, 1, 1, 'D', 4, x=140)])
        result, = markings.attach(staves, {0: [bar]}, [mark])
        self.assertEqual(result['onset'], 3)

    def test_rate_with_a_limit(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81,
                      fontname='Petrucci' if i < 24 else 'Times')
                 for i, c in enumerate('q»60 or slower', 20)]
        mark, = metronome.vector(chars, {'Petrucci'}, staves)
        self.assertEqual(mark['text'], '♩ = 60 or slower')
        parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[dict(mark, onset=0)], key=0, clef='G')]]
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual(xml.findtext('.//per-minute'), '60 or slower')
        self.assertIsNone(xml.find('.//sound'))
        self.assertIn('[Q:"♩ = 60 or slower"]', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_tempo_before_expression_and_slur(self):
        marks = [dict(mark='lively', onset=0), dict(mark='metronome', onset=0, text='♩ = 110')]
        notes = [dict(_note(0, 1, 1, 'C', 4), slur_start=True), dict(_note(1, 1, 1, 'D', 4), slur_stop=True)]
        parts = [[dict(notes=notes, markings=marks, key=0, clef='G')]]
        self.assertIn('[Q:1/4=110]("^Lively"C', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_legacy_finale_equation(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        for font, raw, speed in [('Maestro', 'Ú¡¢º', '140'), ('Petrucci', 'Ú §º~¶º', '60~70')]:
            chars = [dict(text=c, x0=100 + i * 5, x1=105 + i * 5, size=16, top=65, bottom=81,
                          fontname=font) for i, c in enumerate(raw)]
            self.assertEqual(metronome.vector([dict(c, fontname='Times') for c in chars], set(), staves), [])
            mark, = metronome.vector(chars, {font}, staves)
            self.assertEqual(mark['text'], '♩ = ' + speed)
            parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[dict(mark, onset=0)], key=0, clef='G')]]
            xml = ET.fromstring(musicxml(parts))
            self.assertEqual(xml.findtext('.//per-minute'), speed)
            if '~' in speed:
                self.assertIsNone(xml.find('.//sound'))
                self.assertIn('[Q:"♩ = 60~70"]', to_abc(parts))
            else:
                self.assertIn('[Q:1/4=140]', to_abc(parts))
            self.assertEqual(check_exports(parts, {}), {})

    def test_private_maestro_equation(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])
        for raw, speed in [('\uf0f2\uf020\uf0c1\uf0a3\uf0a5', '138'),
                           ('\uf0f2\uf0bb\uf0bc', '90'), ('\uf0f2\uf0c1™\uf0bc', '120'),
                           ('q\uf0c8\uf0bb∞', '95')]:
            chars = [dict(text=c, x0=100 + i * 6, x1=106 + i * 6, size=16, top=65, bottom=81,
                          fontname='ABC+Maestro') for i, c in enumerate(raw)]
            mark, = metronome.vector(chars, {'ABC+Maestro'}, [staff])
            self.assertEqual(mark['text'], '♩ = ' + speed)
            self.assertEqual(metronome.vector([dict(c, fontname='Text') for c in chars], set(), [staff]), [])
            parts = self._relations(mark['text'])
            self.assertEqual(ET.fromstring(musicxml(parts)).findtext('.//per-minute'), speed)
            self.assertIn('[Q:1/4=' + speed + ']', to_abc(parts))

    def test_distant_tempo_heading(self):
        staff = dict(x0=72, x1=540, lines=[439, 444, 449, 454, 459])
        chars = [dict(text=c, x0=122 + i * 6, x1=128 + i * 6, size=20, top=160, bottom=180,
                      fontname='Maestro') for i, c in enumerate('Ú••')]
        mark, = metronome.vector(chars, {'Maestro'}, [staff])
        self.assertTrue(mark['opening'])
        bar = dict(notes=[_note(0, 1, 1, 'E', 4, x=106), _note(1, 1, 1, 'F', 4, x=124)])
        record, = markings.attach([staff], {0: [bar]}, [mark])
        self.assertEqual(record['onset'], 0)
        previous = dict(staff, lines=[50, 55, 60, 65, 70])
        self.assertEqual(metronome.vector(chars, {'Maestro'}, [previous, staff]), [])

    def test_separate_finale_symbols(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81, fontname='Maestro')
                 for i, c in enumerate('h»ª§©»¡ª™', 20)]
        pair = metronome.vector(chars, {'Maestro'}, staves)
        self.assertEqual([m['text'] for m in pair], ['𝅗𝅥 = 96', '♩ = 192'])
        self.assertEqual(pair[0]['target_x'], pair[1]['target_x'])
        self.assertEqual(metronome.vector([dict(c, fontname='Times') for c in chars], set(), staves), [])

    def test_engraver_baseline(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=65 + offset, bottom=75 + offset,
                      fontname='EngraverTextT' if offset else 'Optima', y1=530, matrix=(1, 0, 0, 1, 0, 520 + offset))
                 for i, (c, offset) in enumerate(zip('q=76', [12, 12, 0, 0]), 20)]
        mark, = metronome.vector(chars, set(), staves)
        self.assertEqual(mark['text'], '♩ = 76')

    def test_paired_tempo_equations(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81, fontname='Petrucci')
                 for i, c in enumerate('h»48 (q»96) hk»60', 20)]
        symbols = metronome.vector(chars, {'Petrucci'}, staves)
        self.assertEqual([s['text'] for s in symbols], ['𝅗𝅥 = 48', '♩ = 96', '𝅗𝅥. = 60'])
        bar = dict(notes=[_note(t, 1, 1, 'C', 4, x=100 + t * 30) for t in range(3)], key=0, clef='G')
        result = markings.attach(staves, {0: [bar]}, symbols + [symbols[0]])
        self.assertEqual([s['onset'] for s in result], [0, 0, 2])
        self.assertIn('[Q:1/2=48 " (♩ = 96)"]', to_abc([[bar]]))
        self.assertEqual(check_exports([[bar]], {}), {})

    def test_limit_after_beat(self):
        staves = [dict(x0=20, x1=400, lines=[100, 110, 120, 130, 140])]
        chars = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=71, bottom=81, fontname='Times')
                 for i, c in enumerate('Broad and majestic h no faster than 60', 11)]
        self.assertEqual(metronome.vector(chars, {'Petrucci'}, staves), [])
        chars[19]['fontname'] = 'Petrucci'
        mark, = metronome.vector(chars, {'Petrucci'}, staves)
        self.assertEqual(mark['text'], '𝅗𝅥 no faster than 60')
        self.assertEqual(mark['target_x'], 55)
        parts = [[dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[dict(mark, onset=0)], key=0, clef='G')]]
        xml = ET.fromstring(musicxml(parts))
        self.assertEqual(xml.findtext('.//per-minute'), 'no faster than 60')
        self.assertIsNone(xml.find('.//sound'))
        self.assertIn('[Q:"𝅗𝅥 no faster than 60"]', to_abc(parts))
        self.assertEqual(check_exports(parts, {}), {})

    def test_invalid_tempo(self):
        for text in ['♩ = 0', '♩ = 80]A', 'unknown = 90', '']:
            mark = dict(mark='metronome', onset=0, text=text)
            bar = dict(notes=[_note(0, 1, 1, 'C', 4)], markings=[mark], key=0, clef='G')
            for export in (musicxml, to_abc):
                with self.assertRaisesRegex(ValueError, 'metronome'):
                    export([[bar]])


if __name__ == '__main__':
    unittest.main()
