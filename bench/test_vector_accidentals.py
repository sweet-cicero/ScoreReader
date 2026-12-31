"""Check printed accidentals and their note positions in digital scores."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

from scorereader import vector
from scorereader.abc_export import to_abc
from bench.audit_markings import check_exports


def _sign(kind, x, y, width=6, size=20, **attrs):
    return dict(kind=kind, x=x, y=y, wide=width, size=size, **attrs)


def _page(signs, stems=()):
    staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
    return vector._read([staff], [_sign('clef G', 45, 115, 13), *signs], [], stems, [], [], 'Test')


class VectorAccidentalsTest(unittest.TestCase):
    def test_pitch_options_do_not_change_the_notes(self):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        words = [dict(text=t, x0=x, x1=x + 6, top=50, bottom=60)
                 for x, t in zip(range(50, 100, 10), ('Sing', 'either', 'B', 'or', 'B'))]
        signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign('head black', 130, 110),
                 _sign('flat', 76, 53, 2, 10), _sign('natural', 96, 53, 2, 10)]
        result = vector._read([staff], signs, [], [], [], words, 'Test')
        choice, = result['markings']
        self.assertEqual((choice['text'], choice['onset'], choice['placement']), ('Sing either B♭ or B♮', 0, 'above'))
        self.assertTrue(all(n['alter'] == 0 and 'accidental' not in n for n in result['notes']))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_diamond_ison_keeps_its_own_sign(self):
        chars = [dict(text=ch, fontname='Maestro', x0=x, x1=x + width, size=20, y0=0, bottom=122.5,
                      matrix=(1, 0, 0, 1, 0, 0)) for ch, x, width in [('O', 90, 6), ('#', 84, 5)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        result = _page([*signs, _sign('head black', 96, 120), _sign('head black', 135, 120)])
        cue, = [n for n in result['notes'] if n['ison']]
        self.assertEqual((cue['step'], cue['accidental'], cue['accidental_x']), ('D', 'sharp', 86.5))
        self.assertFalse(any('accidental' in n for n in result['notes'] if not n['ison']))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_optional_sharp_requires_a_consistent_pitch_and_printed_symbol(self):
        from scorereader.expression import optional_sharp

        rule = 'The use of C♯ where marked with ♯ is optional.'
        self.assertEqual(optional_sharp(rule), 'C')
        self.assertIsNone(optional_sharp('Change D♯. ' + rule))
        self.assertIsNone(optional_sharp('Sing C. ' + rule))
        self.assertIsNone(optional_sharp(rule.replace('with ♯', 'with an asterisk')))
        self.assertIsNone(optional_sharp(rule.replace('optional', 'required')))

    def test_bach_sharp_above_chord_preserves_both_pitches(self):
        char = dict(text='!', fontname='ABCDEF+Bach', x0=92, x1=97.04, size=15, y0=0, bottom=89,
                    matrix=(1, 0, 0, 1, 0, 0))
        signs, _, _ = vector._signs(SimpleNamespace(chars=[char, dict(char, x1=95), dict(char, fontname='Times')]))
        self.assertEqual(len(signs), 1)
        result = _page([_sign('head black', 92, 110), _sign('head black', 92, 115), *signs])
        self.assertEqual(sorted(n['midi'] for n in result['notes']), [67, 71])
        top, = [n for n in result['notes'] if n.get('accidental_marks')]
        self.assertEqual((top['step'], top['alter']), ('B', 0))
        self.assertIn('<accidental-mark placement="above">sharp</accidental-mark>', result['musicxml'])
        self.assertIn('"^B4 ♯"', to_abc(result['parts']))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_optional_sharp_names_the_lower_pitch_on_later_pages(self):
        from bench.audit_markings import check_split

        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [_sign('clef G', 45, 115, 13), _sign('sharp', 92, 90, 4, 16),
                 _sign('head black', 92, 110), _sign('head black', 92, 115)]
        stems = [dict(x=98, top=93, bottom=110), dict(x=92, top=115, bottom=132)]
        for lines, voice, label in [([], 1, '"^G4 ♯"'), (stems, 2, '"^♯"G')]:
            with self.subTest(voice=voice):
                result = vector._read([dict(staff)], [dict(s) for s in signs], [], lines, [], [], 'Test',
                                      optional_sharp='G')
                note, = [n for n in result['notes'] if n.get('accidental_marks')]
                self.assertEqual((note['step'], note['voice'], note['alter']), ('G', voice, 0))
                self.assertIn(label, to_abc(result['parts']))
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
                self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_optional_sharps_in_text_do_not_set_the_key(self):
        from scorereader import expression

        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=600)
        lines = ['*) In some harmonizations, a G♯ is sung here. The original chant melody does not have a G♯, however.',
                 'In this arrangement, the use of a G♯ in the places marked with ♯ is optional.']
        words, signs = [], []
        for row, text in enumerate(lines):
            x, y = 46, 141 + 11 * row
            for token in text.replace('♯', ' ♯ ').split():
                if token == '♯':
                    signs.append(_sign('editorial sharp', x - 2, y - 3, 3.36, 10))
                    x += 4
                else:
                    width = len(token) * 5
                    words.append(dict(text=token, x0=x, x1=x + width, top=y - 10, bottom=y, fontname='Times'))
                    x += width + 2
        signs.extend([_sign('clef G', 45, 115, 13), _sign('head black', 86, 110)])
        result = vector._read([staff], signs, [], [], [], words, 'Test')
        bar = result['parts'][0][0]
        self.assertEqual(bar['key'], 0)
        self.assertNotIn('accidental_marks', bar['notes'][0])
        note, = bar['markings']
        self.assertEqual((note['mark'], note['text'], note['placement']), ('performance-note', ' '.join(lines), 'below'))
        self.assertEqual(expression.normalize(note['text'], direction=True), note['mark'])
        self.assertEqual(expression.optional_sharp(note['text']), 'G')
        self.assertIsNone(expression.optional_sharp(note['text'].replace('G♯', 'A♯', 1)))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertIsNone(vector._pitch_footnote(words, signs[1:], [staff]))
        self.assertIsNone(vector._pitch_footnote(words, signs, [dict(staff, lines=[145, 150, 155, 160, 165])]))

    def test_editorial_sharp_between_staves(self):
        staves = [dict(gap=5, lines=[top + i * 5 for i in range(5)], x0=45, x1=200) for top in (100, 147.5)]
        signs = [_sign('clef G', 45, 115, 13), _sign('clef G', 45, 162.5, 13),
                 _sign('head black', 82, 110), _sign('head black', 85, 160), _sign('sharp', 83, 137.5, 4, 16)]
        result = vector._read(staves, signs, [], [], [], [], 'Test')
        self.assertEqual([(n['staff'], m['placement']) for n in result['notes'] for m in n.get('accidental_marks', ())],
                         [(1, 'above')])

    def test_ison_with_music_font_accidental(self):
        for kind, alter in [('sharp', 1), ('flat', -1), ('natural', 0)]:
            staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
            signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign(kind, 85, 90, 3, 15)]
            words = [dict(text='B', x0=78, x1=84.5, top=84, bottom=96, fontname='Helvetica')]
            result = vector._read([staff], signs, [], [], [], words, 'Test')
            note, = [n for n in result['notes'] if n['ison']]
            self.assertEqual((note['accidental'], note['alter'], note['ison_x']), (kind, alter, 83))
            self.assertFalse(any(n.get('accidental_marks') for n in result['notes']))

    def test_small_flat_above_a_beamed_note(self):
        char = dict(text='i', fontname='Maestro', x0=102, x1=105.12, size=20, y0=0, bottom=95,
                    matrix=(1, 0, 0, 1, 0, 0))
        signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
        result = _page([_sign('head black', 94, 110), _sign('head black', 106, 107.5), *signs])
        note, = [n for n in result['notes'] if n.get('accidental_marks')]
        self.assertEqual((note['step'], note['alter']), ('C', 0))
        self.assertNotIn('accidental', note)
        self.assertIn('<accidental-mark placement="above">flat</accidental-mark>', result['musicxml'])
        self.assertIn('"^♭"', to_abc(result['parts']))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_editorial_signs_above_a_chord_and_below_a_note(self):
        result = _page([
            _sign('sharp', 90, 88, 4, 16), _sign('head black', 90, 110), _sign('head black', 90, 115),
            _sign('flat', 120, 117.5, 4), _sign('head black', 126, 117.5),
            _sign('natural', 125, 127.5, 8, 16, parentheses=True),
        ])
        marked = [(n['place'], n['alter'], m['mark'], m['placement'], m['parentheses'])
                  for n in result['notes'] for m in n.get('accidental_marks', ())]
        self.assertEqual(marked, [(0, 0, 'sharp', 'above', False), (-3, -1, 'natural', 'below', True)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_prefix_and_editorial_sharp_on_same_note(self):
        result = _page([_sign('sharp', 80, 110, 4), _sign('head black', 86, 110),
                        _sign('sharp', 85, 90, 8, parentheses=True)])
        note, = result['notes']
        self.assertEqual((note['alter'], note['accidental']), (1, 'sharp'))
        self.assertTrue(note['accidental_marks'][0]['parentheses'])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_editorial_accidentals_keep_the_pitch(self):
        result = _page([_sign('head black', 90, 110), _sign('head black', 90, 115),
                        _sign('head black', 125, 110)])
        parts = result['parts']
        notes = parts[0][0]['notes']
        notes[0]['accidental_marks'] = [dict(mark='flat', placement='above')]
        notes[-1]['accidental_marks'] = [dict(mark='sharp', placement='below', parentheses=True)]
        xml = vector.musicxml(parts)
        self.assertIn('<accidental-mark placement="above">flat</accidental-mark>', xml)
        self.assertIn('<accidental-mark placement="below" parentheses="yes">sharp</accidental-mark>', xml)
        self.assertNotIn('<alter>', xml)
        self.assertIn('"_(♯)"', to_abc(parts))
        self.assertEqual(check_exports(parts, result['names'], xml), {})

    def test_accidentals_outside_clip(self):
        import pdfplumber.page
        from pdfminer.converter import PDFPageAggregator
        from pdfminer.pdfinterp import PDFResourceManager
        from pdfminer.pdftypes import PDFStream
        from pdfminer.psparser import LIT
        from pdfminer.utils import MATRIX_IDENTITY

        resources = PDFResourceManager()
        device = PDFPageAggregator(resources)
        device.begin_page(SimpleNamespace(mediabox=(0, 0, 500, 500)), MATRIX_IDENTITY)
        font = dict(Type=LIT('Font'), Subtype=LIT('Type1'), BaseFont=LIT('Helvetica'))
        stream = PDFStream({}, b'q 0 0 50 50 re W n BT /F 10 Tf 40 30 Td (#) Tj 0 150 Td (#) Tj ET Q '
                               b'BT /F 10 Tf 200 200 Td (b) Tj ET\n')
        stream.set_objid(1, 0)
        with vector._whole_spacing():
            reader = pdfplumber.page.PDFPageInterpreter(resources, device)
            reader.render_contents({'Font': {'F': font}}, [stream])
        self.assertEqual([char.get_text() for char in device.cur_item], ['#', 'b'])

    def test_unnamed_font_with_parenthesized_natural(self):
        char = dict(text='(cid:8)', fontname='F0', x0=70, x1=78.7, size=20, y0=0, bottom=110,
                    matrix=(1, 0, 0, 1, 0, 0))
        with patch.object(vector, '_font_glyph_maps', return_value={'F0': ({8: 'parenthesized natural'}, None)}):
            signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
        result = _page([*signs, _sign('head black', 81, 110)])
        self.assertIn('<accidental parentheses="yes">natural</accidental>', result['musicxml'])

    def test_raised_note_and_flat_use_font_descent(self):
        chars = [dict(text=ch, fontname='Maestro', x0=x, x1=x + 6, size=20, upright=True,
                      bottom=124, y0=0, matrix=(1, 0, 0, 1, 0, descent))
                 for ch, x, descent in [('œ', 64, 14), ('œ', 82, 14), ('b', 95, -6),
                                        ('œ', 102, -6), ('œ', 140, 14)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        self.assertEqual([s['y'] for s in signs], [110] * 5)
        result = _page(signs)
        note, = [n for n in result['notes'] if n.get('accidental')]
        self.assertEqual((note['x'], note['step'], note['accidental']), (105, 'B', 'flat'))

    def test_maestro_rest_and_flag_with_short_and_long_offsets(self):
        import struct

        # Use four synthetic glyphs. Only the two noteheads have known contours.
        for fmt in (0, 1):
            with self.subTest(fmt=fmt):
                ids = [75, 160, 161, 204]
                offsets = [sum(i < j for i in ids) * (4 if fmt else 2) for j in range(207)]
                tables = {
                    b'head': bytes(50) + struct.pack('>H', fmt),
                    b'maxp': bytes(4) + struct.pack('>H', 206),
                    b'loca': struct.pack('>207I' if fmt else '>207H', *offsets),
                    b'glyf': b'flagrestfullhalf',
                }
                size = 12 + 16 * len(tables)
                data = bytearray(struct.pack('>IH6x', 0, len(tables)))
                for tag, table in tables.items():
                    data.extend(struct.pack('>4s4xII', tag, size, len(table)))
                    size += len(table)
                data.extend(b''.join(tables.values()))
                stream = SimpleNamespace(get_data=lambda: bytes(data))
                font = dict(DescendantFonts=[dict(FontDescriptor=dict(FontFile2=stream))])
                for hits in (1, 2):
                    with patch.object(vector, 'GLYF_HASH_MAP') as symbols:
                        symbols.get.side_effect = [None, None, 'head black', 'head half' if hits == 2 else None]
                        glyphs = vector._ttf_glyf_map(font, is_type0=True)
                    if hits == 2:
                        self.assertEqual((glyphs[75], glyphs[160]), ('flag up 1', 'rest 1'))
                    else:
                        self.assertEqual(glyphs, {161: 'head black'})

    def test_incomplete_maestro_glyph_map(self):
        font = 'ABCDEF+Maestro'
        char = dict(text='A', fontname=font, x0=70, x1=78.72, size=20, y0=0, bottom=110,
                    matrix=(1, 0, 0, 1, 0, 0))
        with patch.object(vector, '_font_glyph_maps', return_value={font: ({78: 'natural'}, None)}):
            signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
        self.assertEqual([(s['kind'], s.get('parentheses')) for s in signs], [('flat', True)])

    def test_anonymous_maestro_sign_width(self):
        chars = [dict(text=ch, fontname='TTFont', x0=x, x1=x + width, size=20, y0=0, bottom=110,
                      matrix=(1, 0, 0, 1, 0, 0))
                 for x, ch, width in [(50, '&', 14.18), (70, 'a', 9.6), (81, 'œ', 6.38),
                                      (111, 'a', 5), (120, 'œ', 6.38), (130, '˙', 6.56)]
                 + [(150 + 10 * i, 'œ', 6.38) for i in range(15)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        self.assertEqual([(s['kind'], s['x']) for s in signs if s.get('parentheses')], [('sharp', 70)])

    def test_repeated_ison_flat_keeps_tie(self):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign('head black', 140, 110)]
        words = [dict(text='B♭', x0=x, x1=x + 12, top=72, bottom=82) for x in (76, 136)]
        result = vector._read([staff], signs, [], [dict(x=115, top=100, bottom=120)], [], words, 'Test')
        first, second = [n for n in result['notes'] if n['ison']]
        self.assertTrue(first['tie_start'] and second['tie_stop'])
        self.assertEqual((first['ison_x'], second['ison_x']), (82, 142))
        self.assertEqual(result['musicxml'].count('<accidental>flat</accidental>'), 2)

    def test_ison_with_smaller_flat(self):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign('head black', 140, 110)]
        words = [dict(text='b', x0=83, x1=88, top=91, bottom=99.4, fontname='Optima-Bold'),
                 dict(text='B', x0=76, x1=83, top=89, bottom=100, fontname='Optima-Bold')]
        result = vector._read([staff], signs, [], [], [], words, 'Test')
        cue, = [n for n in result['notes'] if n['ison']]
        self.assertEqual((cue['step'], cue['alter'], cue['accidental'], cue['ison_x']), ('B', -1, 'flat', 82))
        self.assertEqual(result['musicxml'].count('<accidental>flat</accidental>'), 1)

    def test_ison_beside_italic_instruction(self):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign('head black', 140, 110)]
        words = [dict(text=text, x0=x, x1=x + width, top=83, bottom=93, fontname=font)
                 for text, x, width, font in [('F#', 76, 12, 'Times-Bold'), ('(soft', 90, 14, 'Times-Italic'),
                                               ('chromatic)', 106, 27, 'Times-Italic'), ('B♭', 138, 12, 'Edwin-Bold')]]
        result = vector._read([staff], signs, [], [], [], words, 'Test')
        self.assertEqual([(n['step'], n['accidental']) for n in result['notes'] if n['ison']],
                         [('F', 'sharp'), ('B', 'flat')])

    def test_letter_ison_position(self):
        staff = dict(gap=5, lines=[100, 105, 110, 115, 120], x0=45, x1=200)
        signs = [_sign('clef G', 45, 115, 13), _sign('head black', 80, 110), _sign('head black', 140, 110)]
        words = [dict(text='F#', x0=76, x1=88, top=72, bottom=82)]
        result = vector._read([staff], signs, [], [dict(x=115, top=100, bottom=120)], [], words, 'Test')
        first, held = [n for n in result['notes'] if n['ison']]
        self.assertEqual((first['accidental'], first['ison_x'], first['ison_y']), ('sharp', 82, 77))
        self.assertNotIn('ison_y', held)
        self.assertNotIn('accidental', held)

    def test_arrow_signature(self):
        for y, step, fifths in [(110, 'B', -1), (112.5, 'A', 0)]:
            result = _page([
                _sign('flat', 62, y, 5, accidental='flat-up'), _sign('head black', 85, 110),
                _sign('head black', 110, 112.5), _sign('head black', 157, y),
            ], [dict(x=129, top=100, bottom=120)])
            for bar in result['parts'][0]:
                self.assertEqual((bar['key'], bar['key_accidentals']), (fifths, {step: 'flat-up'}))
            for note in result['notes']:
                self.assertEqual(note['alter'], -1 if note['step'] == step else 0)
                self.assertNotIn('accidental', note)
            xml = ElementTree.fromstring(result['musicxml'])
            self.assertEqual(xml.findtext('.//key-step'), step)
            self.assertEqual(xml.findtext('.//key-accidental'), 'flat-up')

    def test_an_arrow_does_not_change_a_second_pitch(self):
        for glyph, y, width, step in [('head black', 110, 5, 'B'), ('head breve', 115, 12, 'G')]:
            with self.subTest(glyph=glyph):
                result = _page([
                    _sign('head black', 61, 115),
                    _sign('flat', 85, 111.9 if y == 110 else 113.1, 5, accidental='flat-up'),
                    _sign('head black', 90, 112.5), _sign(glyph, 99, y, width), _sign('head black', 140, 115),
                ])
                self.assertEqual([(n['step'], n['accidental']) for n in result['notes'] if n.get('accidental')],
                                 [('A', 'flat-up')])
                self.assertTrue(all(n['alter'] == 0 for n in result['notes'] if n['step'] == step))
                self.assertEqual(result['musicxml'].count('<accidental>flat-up</accidental>'), 1)
                self.assertEqual(to_abc(result['parts']).count('♭↑'), 1)
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_offset_arrow_baseline(self):
        result = _page([
            _sign('flat', 80, 110.6, 5, accidental='flat-up'), _sign('head black', 89, 112.5),
            _sign('flat', 130, 110.6, 5, accidental='flat-up'),
            _sign('head black', 139, 112.5), _sign('head black', 139, 110),
        ])
        self.assertEqual([(h['cx'], h['place']) for h in result['heads'] if 'sign' in h], [(92, -1), (142, 0)])

    def test_petrucci_parentheses_on_an_arrow_accidental(self):
        def char(font, text, x, width, y):
            return dict(text=text, fontname=font, x0=x, x1=x + width, size=20, y0=0,
                        bottom=y, matrix=(1, 0, 0, 1, 0, 0))

        overlay = char('EngraverFontExtras', 'j', 84, 4.76, 110)
        for left, y, width, expected in [(80, 110, 11.94, True), (82.5, 110, 11.94, False),
                                         (80, 114, 11.94, False), (80, 110, 10, False)]:
            frame = char('Test+Petrucci', '}', left, width, y)
            signs, _, _ = vector._signs(SimpleNamespace(chars=[overlay, frame]))
            result = _page([*signs, _sign('head black', 94, 110)])
            xml = ElementTree.fromstring(result['musicxml'])
            self.assertEqual([(a.text, a.get('parentheses')) for a in xml.iter('accidental')],
                             [('flat-up', 'yes' if expected else None)])

    def test_arrows_and_overprinted_parentheses(self):
        chars = [dict(text=ch, fontname='EngraverFontExtras', x0=x, x1=x + width, size=20, y0=0,
                      bottom=110, matrix=(1, 0, 0, 1, 0, 0))
                 for ch, x, width in [('A', 80, 12), ('j', 84, 5), ('L', 110, 6), ('\uf06a', 138, 5)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        result = _page([*signs, *[_sign('head black', x, 110) for x in (94, 118, 145)]])
        self.assertEqual([(n['accidental'], n['alter']) for n in result['notes']],
                         [('flat-up', -1), ('sharp-down', 1), ('flat-up', -1)])
        xml = ElementTree.fromstring(result['musicxml'])
        self.assertEqual([(v.text, v.get('parentheses')) for v in xml.iter('accidental')],
                         [('flat-up', 'yes'), ('sharp-down', None), ('flat-up', None)])

    def test_melody_natural_before_ison(self):
        result = _page([
            _sign('sharp', 61, 100, 4), _sign('sharp', 67, 107.5, 4), _sign('head black', 80, 110),
            _sign('head black', 105, 125), _sign('natural', 92, 125, 4, paired_head=105),
            _sign('head half', 98, 125), _sign('head black', 130, 110), _sign('head black', 160, 110),
        ], [dict(x=111, top=107, bottom=125)])
        notes = [(n['x'], n.get('accidental'), n['alter']) for n in result['notes'] if n['step'] == 'C']
        self.assertEqual(sorted(notes), [(101, None, 1), (108, 'natural', 0)])

    def test_ison_natural_after_melody_head(self):
        result = _page([
            _sign('sharp', 61, 100, 4), _sign('sharp', 67, 107.5, 4), _sign('head black', 80, 110),
            _sign('head black', 98, 125), _sign('head half', 106, 125),
            _sign('natural', 92, 125, 4, paired_head=106),
            _sign('head black', 130, 110), _sign('head black', 160, 110),
        ], [dict(x=104, top=107, bottom=125)])
        notes = [(n['x'], n.get('accidental'), n['alter']) for n in result['notes'] if n['step'] == 'C']
        self.assertEqual(sorted(notes), [(101, None, 0), (109, 'natural', 0)])
        self.assertEqual(result['musicxml'].count('<accidental>natural</accidental>'), 1)

    def test_smufl_accidental_parentheses(self):
        chars = [dict(text=ch, fontname='Leland', x0=x, x1=x + width, size=20, y0=0, bottom=110,
                      matrix=(1, 0, 0, 1, 0, 0))
                 for ch, x, width in [('\ue26b', 78, 2), ('\ue262', 73, 4), ('\ue26a', 70, 2),
                                      ('\ue26a', 99, 2), ('\ue260', 102, 4)]]
        signs, _, _ = vector._signs(SimpleNamespace(chars=chars))
        self.assertEqual([s['kind'] for s in signs if s.get('parentheses')], ['sharp'])
        result = _page([*signs, _sign('head black', 82, 110), _sign('head black', 110, 110)])
        xml = ElementTree.fromstring(result['musicxml'])
        self.assertEqual([(v.text, v.get('parentheses')) for v in xml.iter('accidental')], [('sharp', 'yes'), ('flat', None)])

    def test_key_change_after_double_bar(self):
        result = _page([
            _sign('sharp', 61, 100, 4), _sign('head black', 83, 100),
            _sign('natural', 108, 100, 4), _sign('flat', 114, 110, 4), _sign('flat', 120, 102.5, 4),
            _sign('head black', 136, 102.5), _sign('natural', 148, 110, 4), _sign('head black', 154, 110),
            _sign('head black', 180, 110),
        ], [dict(x=x, top=100, bottom=120) for x in (100, 103, 166)])
        self.assertEqual([b['key'] for b in result['parts'][0]], [1, -2, -2])
        self.assertEqual([(n['step'], n['alter']) for n in result['notes']], [('F', 1), ('E', -1), ('B', 0), ('B', -1)])
        xml = ElementTree.fromstring(result['musicxml'])
        self.assertEqual([v.text for v in xml.iter('fifths')], ['1', '-2'])
        self.assertEqual([v.text for v in xml.iter('accidental')], ['natural'])
        self.assertIn('[K:Bb]', to_abc(result['parts']))

    def test_separate_signs_on_shared_head(self):
        result = _page([
            _sign('flat', 88, 112.5, 4), _sign('flat', 94, 112.5, 4), _sign('head black', 100, 112.5),
        ], [dict(x=100, top=112.5, bottom=128), dict(x=106, top=95, bottom=112.5)])
        self.assertEqual(sorted((n['accidental'], n['accidental_x']) for n in result['notes']),
                         [('flat', 90), ('flat', 96)])

    def test_two_stems_on_offset_copies_of_a_signed_unison(self):
        for kind in ('head black', 'head half'):
            with self.subTest(kind=kind):
                result = _page([
                    _sign('head black', 70, 110), _sign('sharp', 105, 115, 4),
                    _sign(kind, 111, 115), _sign(kind, 111.7, 115),
                ], [dict(x=111.35, top=115, bottom=131.5), dict(x=117.35, top=98, bottom=115)])
                signed = [(n['voice'], n['step'], n['alter']) for n in result['notes'] if n.get('accidental')]
                self.assertEqual(signed, [(1, 'G', 1), (2, 'G', 1)])
                self.assertEqual(result['musicxml'].count('<accidental>sharp</accidental>'), 2)
                self.assertEqual(to_abc(result['parts']).count('^G'), 2)
                self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_distinct_pitches_on_overlapping_heads(self):
        result = _page([
            _sign('head black', 100, 112.5), _sign('flat', 94, 112.5, 4, paired_head=100, paired_order=4),
            _sign('head black', 100, 112.5), _sign('natural', 88, 112.5, 4, paired_head=100, paired_order=2),
        ], [dict(x=100, top=112.5, bottom=128), dict(x=106, top=95, bottom=112.5)])
        self.assertEqual(sorted((n['voice'], n['accidental'], n['alter'], n['accidental_x']) for n in result['notes']),
                         [(1, 'natural', 0, 90), (2, 'flat', -1, 96)])

    def test_signs_on_two_adjacent_heads(self):
        result = _page([
            _sign('head half', 108, 110), _sign('natural', 88, 110, 4, paired_head=108),
            _sign('head half', 100, 110), _sign('sharp', 94, 110, 4, paired_head=100),
        ], [dict(x=100, top=110, bottom=128), dict(x=114, top=92, bottom=110)])
        self.assertEqual(sorted((n['x'], n['alter'], n['accidental_x']) for n in result['notes']),
                         [(103, 1, 96), (111, 0, 90)])

    def test_local_sharps_after_key(self):
        result = _page([
            _sign('sharp', 61, 100, 5), _sign('sharp', 73, 105, 5), _sign('sharp', 79, 97.5, 5),
            _sign('head half', 86, 105), _sign('head half', 86, 97.5), _sign('head black', 115, 107.5),
        ])
        self.assertEqual(result['keys'], [1])
        self.assertEqual(sorted((n['step'], n['alter']) for n in result['notes']), [('C', 0), ('D', 1), ('G', 1)])
        self.assertEqual(result['musicxml'].count('<accidental>sharp</accidental>'), 2)

    def test_first_natural_beside_displaced_head(self):
        result = _page([
            _sign('natural', 64, 112.5, 4), _sign('head whole', 65, 122.5, 8), _sign('head black', 70, 112.5),
        ])
        self.assertEqual(result['keys'], [0])
        self.assertEqual([n['step'] for n in result['notes'] if n.get('accidental') == 'natural'], ['A'])

    def test_compact_courtesy_flat(self):
        for font, text, width, flat in [
            ('ABCDEF+Maestro', '{', 7.26, True), ('Maestro', '\uf07b', 7.28, True),
            ('Maestro', '{', 2.52, False), ('Anastasia', '{', 2.52, False), ('Anastasia', '{', 7.28, False),
        ]:
            with self.subTest(font=font, text=text, width=width):
                char = dict(text=text, fontname=font, x0=94, x1=94 + width, size=20, y0=0, bottom=112.5,
                            matrix=(1, 0, 0, 1, 0, 0))
                signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
                self.assertEqual([s['kind'] for s in signs if s.get('parentheses')], ['flat'] if flat else [])
                if font == 'Anastasia' and width == 2.52:
                    self.assertEqual([s['kind'] for s in signs], ['repeat dot', 'repeat dot'])
                if flat:
                    result = _page([_sign('head black', 72, 110), *signs, _sign('head black', 104, 112.5)])
                    self.assertIn('<accidental parentheses="yes">flat</accidental>', result['musicxml'])
                    abc = to_abc(result['parts'])
                    self.assertIn('[r:()2]', abc)
                    self.assertIn('_A', abc)
                    self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_courtesy_glyphs_in_maestro_subsets(self):
        for font, text, width, expected in [
            ('Maestro', '“', 0.384, 'natural'), ('Maestro', '\u039c', 0.435, 'natural'),
            ('Maestro', '\uf8e5', 0.480, 'sharp'), ('Maestro', '“', 0.258, None),
            ('Anastasia', '“', 0.384, None), ('Bravura', '\uf5d6', 0.432, None),
            ('FinaleMaestro', '\uf5d5', 0.432, 'flat'), ('FinaleMaestro', '\uf5d6', 0.432, 'natural'),
            ('FinaleMaestro', '\uf5d7', 0.484, 'sharp'),
        ]:
            with self.subTest(font=font, text=text, width=width):
                char = dict(text=text, fontname='ABCDEF+' + font, x0=94, x1=94 + 20 * width, size=20,
                            y0=0, bottom=112.5, matrix=(1, 0, 0, 1, 0, 0))
                signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
                self.assertEqual([s['kind'] for s in signs if s.get('parentheses')], [expected] if expected else [])
                if expected:
                    result = _page([_sign('head black', 72, 110), *signs, _sign('head black', 106, 112.5)])
                    self.assertIn(f'<accidental parentheses="yes">{expected}</accidental>', result['musicxml'])
                    self.assertIn('[r:()2]', to_abc(result['parts']))
                    self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})

    def test_font_map_names_only_the_natural(self):
        for advance, enclosed in [(0.435, True), (0.663, True), (0.665, True), (0.198, False)]:
            char = dict(text='N', fontname='F0', x0=84, x1=84 + 20 * advance, size=20,
                        y0=0, bottom=110, matrix=(1, 0, 0, 1, 0, 0))
            with patch.object(vector, '_font_glyph_maps', return_value={'F0': ({78: 'natural'}, None)}):
                signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
            self.assertEqual(bool(signs[0].get('parentheses')), enclosed)

    def test_encore_parentheses_around_a_natural(self):
        chars = [dict(text=ch, fontname='Anastasia', x0=x, x1=x + width, size=20, y0=0,
                      bottom=y, matrix=(1, 0, 0, 1, 0, 0))
                 for ch, x, width, y in [('n', 90, 3.5, 110), ('(', 86.7, 3.3, 115), (')', 93.5, 3.3, 115)]]
        for group, expected in [(chars, True), (chars[:2], False), (chars[:2] + [dict(chars[2], bottom=110)], False)]:
            signs, _, _ = vector._signs(SimpleNamespace(chars=group))
            natural, = [s for s in signs if s['kind'] == 'natural']
            self.assertEqual(bool(natural.get('parentheses')), expected)
            result = _page([*signs, _sign('head black', 98, 110)])
            self.assertEqual('parentheses="yes"' in result['musicxml'], expected)
            self.assertEqual('[r:()1]' in to_abc(result['parts']), expected)

    def test_parentheses_by_font(self):
        for font, text, expected in [
            ('ABCDEF+Maestro', 'a', 'sharp'), ('Maestro', '[', 'sharp'), ('Maestro', 'A', 'flat'),
            ('Petrucci', 'a', 'sharp'), ('Petrucci', '\uf04e', 'natural'), ('EngraverFontSet', 'A', 'flat'),
            ('Anastasia', 'a', None), ('Times-Roman', 'A', None),
        ]:
            with self.subTest(font=font, text=text):
                char = dict(text=text, fontname=font, x0=70, x1=80, size=20, y0=0, bottom=110,
                            matrix=(1, 0, 0, 1, 0, 0))
                signs, _, _ = vector._signs(SimpleNamespace(chars=[char]))
                self.assertEqual([s['kind'] for s in signs if s.get('parentheses')], [expected] if expected else [])

    def test_wide_natural_in_chord(self):
        result = _page([
            _sign('flat', 61, 110, 4), _sign('natural', 71, 110, 13, parentheses=True),
            _sign('head black', 86, 107.5), _sign('head black', 91, 110), _sign('head black', 115, 110),
        ])
        self.assertEqual(result['keys'], [-1])
        self.assertEqual([(h['cx'], h['sign']) for h in result['heads'] if 'sign' in h], [(94, 0)])
        notes = [n for n in result['notes'] if n['step'] == 'B']
        self.assertEqual([(n['alter'], n.get('accidental')) for n in notes], [(0, 'natural'), (0, None)])
        xml = ElementTree.fromstring(result['musicxml'])
        self.assertEqual([a.text for a in xml.iter('accidental')], ['natural'])

    def test_grace_position_and_pitch(self):
        result = _page([
            _sign('head black', 80, 110), _sign('flat', 95, 107.5, 2.5, 12.34),
            _sign('head black', 99, 107.5, 4, 12.34), _sign('flag up 1', 103, 95, 4, 12.34),
            _sign('head black', 110, 110),
        ], [dict(x=103, top=95, bottom=107.5)])
        grace, = result['parts'][0][0]['graces']
        self.assertEqual((grace['staff'], grace['bar'], grace['place'], grace['x'], grace['y']), (0, 0, 1, 101, 107.5))
        self.assertEqual((grace['step'], grace['alter'], grace['accidental']), ('C', -1, 'flat'))
        self.assertEqual((grace['accidental_x'], grace['accidental_y']), (96.25, 107.5))
        xml = ElementTree.fromstring(result['musicxml'])
        self.assertEqual(xml.findtext('.//note[grace]/accidental'), 'flat')
        self.assertEqual(len(xml.findall('.//accidental')), 1)


if __name__ == '__main__':
    unittest.main()
