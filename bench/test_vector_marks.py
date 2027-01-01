"""Check musical symbols in digital scores and reject conflicting character codes."""
from types import SimpleNamespace
import unittest

from scorereader.vector_marks import detect, text_breaths


def _glyph(text, width, x=30, font='Maestro'):
    return dict(text=text, fontname=font, x0=x, x1=x + width * 20, size=20, y0=490,
                bottom=110, matrix=(20, 0, 0, 20, 0, 500))


def _read(chars, signs=None):
    return [m['mark'] for m in detect(SimpleNamespace(chars=chars), {'Maestro', 'Petrucci', 'Bravura'}, signs)]


class VectorMarksTest(unittest.TestCase):
    def test_melody_pointers_and_continuation_arrows(self):
        from scorereader.vector_marks import pointers

        staff = dict(lines=[120, 125, 130, 135, 140], x0=5, x1=220)
        top = [_glyph('*', .432, 60), _glyph('\uf02a', .432, 69)]
        lower = [dict(_glyph('\uf0e8', 1.065, 150 + i * 21.30, 'Wingdings'), bottom=180) for i in range(3)]
        # The writer can paint a sign twice or print the right sign slightly higher.
        top = [top[0], dict(top[1], bottom=109.6), top[0]]
        marks = pointers(top + lower, [staff], [])
        self.assertEqual([(m['mark'], m['text']) for m in marks],
                         [('performance-note', '❉❉'), ('proceed', '➔➔➔')])
        self.assertTrue(marks[1]['after_note'])
        self.assertEqual(marks[1]['staff'], 0)
        self.assertFalse(pointers([dict(top[0], fontname='Petrucci'), _glyph('*', .28),
                                   dict(lower[0], x0=10, x1=31.34)], [staff], []))

    def test_wave_above_a_note_and_in_a_tempo_range(self):
        head = dict(kind='head black', x=28, y=122, wide=6)
        for ch in ('~', '\uf07e'):
            wave = _glyph(ch, .28545)
            self.assertEqual(_read([wave], [head]), ['single-wave'])
            self.assertFalse(_read([wave], [dict(head, x=50)]))
            self.assertFalse(_read([_glyph('º', .2, 24), wave, _glyph('∞', .2, 36)], [head]))
            self.assertFalse(_read([dict(wave, fontname='Petrucci')], [head]))
            for digit in ('7', '\uf037', '\ue087'):
                self.assertNotIn('single-wave', _read([wave, _glyph(digit, .2, 36)], [head]))

    def test_separate_fermata_font(self):
        head = dict(kind='head half', x=30, y=110, wide=6)
        upper = _glyph('\uf055', .662, font='CIDFont+F2')
        lower = _glyph('\uf075', .664, x=75, font='CIDFont+F2')
        marks = detect(SimpleNamespace(chars=[upper, lower]), {'Petrucci'}, [head])
        self.assertEqual([(m['mark'], m['placement']) for m in marks],
                         [('fermata', 'above'), ('fermata', 'below')])
        self.assertTrue(marks[1]['fermata_inverted'])
        self.assertFalse(_read([upper]))
        self.assertFalse(_read([dict(upper, fontname='Wingdings'), dict(lower, x1=89)], [head]))

    def test_drawn_left_angle_below_the_last_note_of_a_phrase(self):
        head = dict(kind='head black', x=107, y=88, size=20, wide=6)
        accent = dict(kind='symbol accent', x=34, y=116, wide=8)
        top = dict(pts=[(114, 113), (106, 116)], stroke=True, linewidth=.8)
        bottom = dict(pts=[(106, 116.5), (114.5, 117.5)], stroke=True, linewidth=.8)

        def read(lines, signs):
            page = SimpleNamespace(lines=lines, chars=[])
            return [m for m in detect(page, set(), signs) if m['mark'] == 'left-angle']

        angle, = read([top, bottom], [head, accent])
        self.assertAlmostEqual(angle['x'], 110, delta=.5)
        self.assertAlmostEqual(angle['y'], 116, delta=1)
        self.assertFalse(read([top, bottom], [head]))
        self.assertFalse(read([top, bottom], [accent]))
        self.assertFalse(read([top, bottom], [head, dict(accent, y=130)]))
        self.assertFalse(read([top, dict(bottom, stroke=False)], [head, accent]))
        # A hairpin with arms of equal length has its own duration.
        self.assertFalse(read([top, dict(bottom, pts=[(106, 116), (114, 119)])], [head, accent]))
        long = [dict(top, pts=[(106, 116), (118, 113)]), dict(bottom, pts=[(106, 116), (119, 119)])]
        self.assertFalse(read(long, [dict(head, x=109, size=28), accent]))

    def test_breath_above_a_sustained_lower_voice(self):
        from scorereader.markings import attach

        staff = dict(x0=10, x1=210, lines=[100, 105, 110, 115, 120])
        for shift in (.12, 6):
            marks = detect(SimpleNamespace(chars=[_glyph('≤', .241)]), {'Maestro'})
            notes = [dict(x=20, voice=1, onset=0, length=1), dict(x=20 + shift, voice=2, onset=0, length=2),
                     dict(x=35, voice=1, onset=1, length=1)]
            item, = attach([staff], {0: [dict(notes=notes)]}, marks)
            self.assertEqual((item['voice'], item['onset']), (1, 0))
        head = dict(kind='head black', x=30, y=96, wide=6)
        self.assertEqual(_read([_glyph('≤', .241)], [head]), [])

    def test_meter_comma_above_the_music(self):
        def read(*chars, signs=()):
            return detect(SimpleNamespace(chars=list(chars)), {'FinaleMaestro', 'Bravura'}, signs)

        comma = _glyph('\ue096', .165, font='FinaleMaestro')
        clef = dict(kind='clef G', x=0, y=118, size=20)
        head = dict(kind='head black', x=13, y=120, wide=6)
        signs = [clef, head]
        mark, = read(comma, signs=signs)
        self.assertEqual(mark['mark'], 'breath-mark')
        self.assertAlmostEqual(mark['y'], 100.11)
        self.assertEqual(read(comma, signs=[clef]), [])
        self.assertEqual(read(comma, signs=[dict(clef, y=110), head]), [])
        self.assertEqual(read(dict(comma, fontname='Bravura'), signs=signs), [])
        self.assertEqual(read(dict(comma, x1=38), signs=signs), [])
        digit = _glyph('\ue083', .3, x=34, font='FinaleMaestro')
        self.assertEqual(read(comma, digit, signs=signs), [])

    def test_v_shaped_breath_mark(self):
        from bench.audit_markings import check_exports
        from bench.check_mark_exports import compare
        from bench.test_abc_roundtrip import parse_abc
        from scorereader.abc_export import to_abc
        from scorereader.markings import attach
        from scorereader.music import musicxml

        for font, text, width in [('Maestro', '≤', .2415), ('EngraverFontSet', '≤', .206),
                                  ('Anastasia', '≤', .229), ('Bravura', '\ue4d0', .26)]:
            sign, = detect(SimpleNamespace(chars=[_glyph(text, width, font=font)]), {font})
            self.assertEqual((sign['mark'], sign['shape']), ('breath-mark', 'upbow'))
        self.assertEqual(_read([_glyph('≤', .29), _glyph('≤', .241, font='Petrucci')]), [])
        marks = detect(SimpleNamespace(chars=[_glyph('≤', .241)]), {'Maestro'})
        notes = [dict(x=x, onset=i, midi=64, step='E', octave=4, alter=0, voice=1, length=1)
                 for i, x in enumerate([22, 35])]
        parts = [[dict(notes=notes, rests=[], key=0, clef='G')]]
        staff = dict(x0=10, x1=210, lines=[100, 105, 110, 115, 120])
        label, = attach([staff], {0: parts[0]}, marks)
        self.assertEqual((label['shape'], label['placement'], label['onset']), ('upbow', 'above', 0))
        xml, abc = musicxml(parts), to_abc(parts)
        self.assertIn('<breath-mark placement="above">upbow</breath-mark>', xml)
        self.assertIn('[r:"upbow1"] !breath!', abc)
        self.assertEqual(check_exports(parts, {}, xml), {})
        page = dict(parts=parts, notes=[dict(staff=0, bar=0) for _ in notes], part_notes=notes, musicxml=xml)
        parsed = parse_abc(abc, strict_meter=False)
        self.assertEqual(compare([label], page, parsed)[0]['both'], 1)
        plain = parse_abc(abc.replace('[r:"upbow1"]', ''), strict_meter=False)
        self.assertEqual(compare([label], page, plain)[1][0]['missing'], ['abc'])
        page['musicxml'] = xml.replace('>upbow<', '><')
        self.assertEqual(compare([label], page, parsed)[1][0]['missing'], ['xml'])

    def test_drawn_strong_accent(self):
        heads = [dict(kind='head black', x=24, y=111, wide=6, size=20)]
        arms = [dict(pts=[(x + offset, 94), (29 + offset, 89)], stroke=True)
                for offset in (0, .2, .4) for x in (26.5, 31.5)]
        page = SimpleNamespace(lines=arms, chars=[])
        mark, = detect(page, set(), heads)
        self.assertEqual((mark['mark'], mark['placement']), ('strong-accent', 'above'))
        self.assertEqual(detect(page, set(), []), [])
        self.assertEqual(detect(page, set(), [dict(heads[0], y=81)]), [])
        page.lines = arms[::2]
        self.assertEqual(detect(page, set(), heads), [])

    def test_strong_accent_and_horizontal_accent(self):
        from bench.audit_markings import check_exports
        from scorereader.abc_export import to_abc
        from scorereader.music import musicxml

        chars = [_glyph('Â', .264, font='Aloisen'), _glyph('Â', .5, 65, 'Aloisen'),
                 _glyph('>', .390, 90), _glyph('\ue4ac', .2, 108, 'Bravura')]
        marks = detect(SimpleNamespace(chars=chars), {'Aloisen', 'Maestro', 'Bravura'})
        self.assertEqual([m['mark'] for m in marks], ['strong-accent', 'accent', 'strong-accent'])
        self.assertAlmostEqual(marks[0]['y'], 95.83)
        self.assertEqual(marks[0]['placement'], 'above')
        inverted, = detect(SimpleNamespace(chars=[_glyph('\ue4ad', .2, 108, 'Bravura')]), {'Bravura'})
        self.assertEqual(inverted['placement'], 'below')
        self.assertNotIn('fermata_inverted', inverted)
        notes = [dict(onset=i, midi=64, step='E', octave=4, alter=0, voice=1, length=1,
                      articulations=['strong-accent'], mark_placement={'strong-accent': side})
                 for i, side in enumerate(('above', 'below'))]
        parts = [[dict(notes=notes, rests=[], key=0, clef='G')]]
        xml = musicxml(parts)
        self.assertIn('<strong-accent type="up" placement="above"/>', xml)
        self.assertIn('<strong-accent type="down" placement="below"/>', xml)
        self.assertEqual(to_abc(parts).count('!marcato!'), 2)
        self.assertEqual(check_exports(parts, {}, xml), {})

    def test_tempo_with_a_deep_font_descent(self):
        from scorereader import expression, vector

        char = dict(fontname='Arial,BoldItalic', size=10, text='rit.', x0=60, x1=73, top=85, bottom=95,
                    upright=True, doctop=85, matrix=(10, 0, 0, 10, 60, 710), y0=706)
        words, _ = vector.extract_decoded_pdf_words(SimpleNamespace(chars=[char]))
        mark, = expression.vector(words, [dict(x0=30, x1=240, lines=[100, 105, 110, 115, 120])])
        self.assertAlmostEqual(mark['y'], 87.7)
        self.assertEqual(mark['box'], [60, 85, 73, 95])

    def test_fermata_between_systems(self):
        from scorereader.markings import attach

        staves = [dict(x0=10, x1=300, rows=[y + i * 10 for i in range(5)]) for y in (50, 160)]
        bars = {i: [dict(notes=[dict(x=34, length=1, onset=0)])] for i in range(2)}
        sign = _glyph('u', .66)
        sign['bottom'] += 30
        marks = detect(SimpleNamespace(chars=[sign]), {'Maestro'})
        hold, = attach(staves, bars, marks)
        self.assertEqual((hold['placement'], hold['staff']), ('below', 0))

    def test_anonymous_noteworthy_font(self):
        from scorereader.vector import _signs

        page = SimpleNamespace(chars=[_glyph(ch, .4, x=i * 12, font='ABCDEF+TT1')
                                      for i, ch in enumerate('akkkkkkkkyIt\uf082')])
        signs, _, fonts = _signs(page)
        marks = detect(page, fonts, signs)
        self.assertEqual([m['mark'] for m in marks], ['fermata', 'breath-mark', 'fermata'])
        self.assertEqual([m['placement'] for m in marks if m['mark'] == 'fermata'], ['above', 'below'])

    def test_large_commas_above_the_staff(self):
        staff = dict(x0=10, x1=220, lines=[100, 105, 110, 115, 120])
        comma = dict(text=',', x0=50, x1=55, top=79, bottom=99, fontname='Times-Bold')
        marks = text_breaths([comma, dict(comma, x0=160, x1=165, top=84, bottom=104)], [staff])
        self.assertEqual([m['mark'] for m in marks], ['breath-mark', 'breath-mark'])
        for other in (dict(comma, top=89), dict(comma, top=119, bottom=139), dict(comma, text='us,')):
            self.assertEqual(text_breaths([other], [staff]), [])
        self.assertEqual(text_breaths([dict(comma, text='us', x0=25, x1=47), comma], [staff]), [])

    def test_legacy_widths(self):
        for text, width, mark in [('U', .66, 'fermata'), ('u', .66, 'fermata'), ('-', .29, 'tenuto'),
                                  ('>', .39, 'accent'), ('%', .57, 'segno'), ('\uf0de', .48, 'coda'),
                                  ('"', .45, 'caesura'), (',', .21, 'breath-mark')]:
            self.assertEqual(_read([_glyph(text, width)]), [mark])
        for text, width in [('>', .72), ('%', .71), ('%', .29), ('"', .72), (',', .33), ('-', .41)]:
            self.assertEqual(_read([_glyph(text, width)]), [])
        self.assertEqual(_read([_glyph(',', .68, font='Petrucci')]), ['fermata'])
        self.assertEqual(_read([_glyph(',', .21, font='Times-Roman')]), [])

    def test_smufl(self):
        codes = [0xE4A2, 0xE4A5, 0xE4C0, 0xE4D1, 0xE566, 0xE567, 0xE568, 0xE56C, 0xE56D, 0xE048]
        chars = [_glyph(chr(code), .5, x=10 * i, font='Bravura') for i, code in enumerate(codes)]
        self.assertEqual(_read(chars), ['staccato', 'tenuto', 'fermata', 'caesura', 'trill-mark',
                                        'turn', 'inverted-turn', 'inverted-mordent', 'mordent', 'coda'])
        self.assertEqual(_read([_glyph('\ue4b0', .4, font='Bravura')]), ['accent', 'staccato'])
        self.assertEqual(_read([_glyph('\ue589', .61, font='Bravura')]), ['tremblement'])

    def test_symbol_centers(self):
        for font, text, mark, y in [('NWC2STDA', '\uf079', 'fermata', 98.08),
                                    ('NWC2STDA', 't', 'fermata', 101.92),
                                    ('NWC2STDA', 'I', 'breath-mark', 101.06),
                                    ('Aloisen', '²', 'fermata', 96.46),
                                    ('Aloisen', '³', 'fermata', 103.54),
                                    ('Maestro', '"', 'caesura', 94.92),
                                    ('Maestro', '>', 'accent', 96.94),
                                    ('Bravura', '\ue4c1', 'fermata', 103.26)]:
            font = 'ABCDEF+' + font
            page = SimpleNamespace(chars=[_glyph(text, .40, font=font)])
            symbol, = detect(page, {font})
            self.assertEqual(symbol['mark'], mark)
            self.assertAlmostEqual(symbol['y'], y)

    def test_lyric_macrons_and_breve_heads(self):
        dash = _glyph('-', .29)
        vowel = dict(_glyph('e', .25, font='Times-Roman'), size=12, bottom=119)
        self.assertEqual(_read([dash, vowel]), [])
        self.assertEqual(_read([dash, dict(vowel, bottom=128)]), ['tenuto'])
        breve = dict(kind='head breve', x=29, y=101, wide=11)
        self.assertEqual(_read([dash], [breve]), [])
        self.assertEqual(_read([dash], [dict(breve, y=107)]), ['tenuto'])
        self.assertEqual(_read([dict(dash, size=40, x1=40)], [dict(breve, y=107, size=20)]), [])

    def test_dots_and_duplicate_glyphs(self):
        heads = [dict(kind='head black', x=28, y=110, wide=7)]
        dot = _glyph('.', .15)
        self.assertEqual(_read([dot, dot], heads), ['staccato'])
        heads.append(dict(kind='head black', x=21, y=100, wide=7))
        self.assertEqual(_read([dot], heads), [])
        heads[1] = dict(kind='head black', x=28, y=99, wide=7)
        self.assertEqual(_read([dot], heads), [])
        self.assertEqual(_read([_glyph('\ue1e7', .15, font='Bravura')], heads), [])

    def test_named_subset(self):
        marks = _read([], [dict(kind='symbol fermata', x=11, y=21, wide=4)])
        self.assertEqual(marks, ['fermata'])
        sign = dict(kind='symbol fermata-below', x=30, y=100, wide=8)
        self.assertEqual(_read([_glyph('>', .40)], [sign]), ['fermata'])

    def test_sonata_subset_names(self):
        from scorereader.vector import GLYPH_NAMES

        chars = [_glyph('(cid:8)', .417, x=50, font='Sonata'),
                 _glyph('(cid:9)', .182, x=70, font='Sonata')]
        signs = [dict(kind=GLYPH_NAMES[name], x=c['x0'], y=100, wide=c['x1'] - c['x0'])
                 for c, name in zip(chars, ['accent', 'pause'])]
        marks = detect(SimpleNamespace(chars=chars), {'Sonata'}, signs)
        self.assertEqual([m['mark'] for m in marks], ['accent', 'breath-mark'])

    def test_anonymous_music_subset(self):
        name = 'CIDFont+F9'
        chars = [_glyph('\uf02c', .185, x=30, font=name),
                 _glyph('\uf0cf', .291, x=50, font=name)]
        page = SimpleNamespace(chars=chars)
        symbol, = detect(page, {name})
        self.assertEqual(symbol['mark'], 'breath-mark')
        self.assertAlmostEqual(symbol['y'], 101.64)
        self.assertEqual(detect(page, set()), [])
        page.chars[1] = _glyph('\uf0cf', .55, x=50, font=name)
        self.assertEqual(detect(page, {name}), [])

    def test_metronome_range(self):
        for offset in (0, 0xF000):
            chars = [_glyph(chr(ord(c) + offset), .253, x=20 + i * 5.5) for i, c in enumerate('72-76')]
            self.assertEqual(_read(chars), [])
            self.assertEqual(_read(chars[:3]), ['tenuto'])

    def test_staccato_above_flags(self):
        dot = _glyph('.', .15)
        for dx, dy in [(2.36, 22.7), (1.67, 24)]:
            head = dict(kind='head black', x=28 - dx, y=100 + dy, wide=7)
            self.assertEqual(_read([dot], [head]), ['staccato'])
            self.assertEqual(_read([dot], [dict(head, x=23)]), [])


if __name__ == '__main__':
    unittest.main()
