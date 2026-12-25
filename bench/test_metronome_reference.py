"""Check independent PDF labels for metronome marks."""
import unittest

from bench.metronome_reference import tempo_marks


def _span(font, text, x, y=90, **kwargs):
    chars = []
    for c in text:
        chars.append((ord(c), 0, (x, y), (x, y - 8, x + 5, y + 2)))
        x += 5
    return dict(font=font, size=10, chars=chars, **kwargs)


class MetronomeReferenceTest(unittest.TestCase):
    def test_metric_modulation(self):
        relation, = tempo_marks([_span('Maestro', 'e', 3), _span('Times', '=', 10), _span('Maestro', 'e', 17)])
        self.assertEqual(relation['text'], '♪ = ♪')
        self.assertEqual(tempo_marks([_span('Times', 'e=e', 3)]), [])
        for text in ('w=w', '\uf077\uf03d\uf077'):
            self.assertEqual(tempo_marks([_span('Anastasia', text, 3)]), [])

    def test_split_fonts_and_overprint(self):
        beat = _span('Petrucci', 'h.', 8)
        number = _span('Times', '= 70–78', 19)
        result, = tempo_marks([number, beat, number])
        self.assertEqual((result['mark'], result['text']), ('metronome', '𝅗𝅥. = 70–78'))
        self.assertEqual(result['x'], 31)

    def test_smufl_and_private_range(self):
        first = _span('BravuraText', '\ueca5', 2)
        second = _span('CIDFont', '\uf0f2\uf038\uf030\uf02d\uf038\uf034', 12, y=55)
        labels = tempo_marks([first, _span('Text', '=90', 10), second])
        self.assertEqual([label['text'] for label in labels], ['♩ = 90', '♩ = 80-84'])

    def test_approximate_rate(self):
        mark, = tempo_marks([_span('EngraverTextT', '{q = c 108}', 8)])
        self.assertEqual(mark['text'], '♩ = c. 108')

    def test_music_font_equals_sign(self):
        beat = _span('Petrucci', 'h »', 8)
        rate = _span('Times', 'ca. 44', 24)
        mark, = tempo_marks([beat, rate])
        self.assertEqual(mark['text'], '𝅗𝅥 = ca. 44')
        mark, = tempo_marks([_span('Maestro', 'q»96', 8)])
        self.assertEqual(mark['text'], '♩ = 96')
        self.assertEqual(tempo_marks([_span('Times', 'q»96', 8)]), [])

    def test_note_dot_and_raised_digits(self):
        result, = tempo_marks([_span('Petrucci', 'qk»48', 5)])
        self.assertEqual(result['text'], '♩. = 48')
        result, = tempo_marks([_span('Maestro', 'q»', 5), _span('Maestro', '84', 16, y=87.5)])
        self.assertEqual(result['text'], '♩ = 84')

    def test_rate_with_a_limit(self):
        note = _span('Petrucci', 'q»60', 8)
        suffix = _span('Times', 'or slower', 31, y=93)
        mark, = tempo_marks([note, suffix])
        self.assertEqual(mark['text'], '♩ = 60 or slower')
        self.assertEqual(mark['x'], 42)

    def test_legacy_finale_equation(self):
        pair = tempo_marks([_span('Maestro', 'h»ª§©»¡ª™', 8)])
        self.assertEqual([m['text'] for m in pair], ['𝅗𝅥 = 96', '♩ = 192'])
        self.assertEqual(tempo_marks([_span('Times', '©»¡ª™', 8)]), [])
        for raw, speed in [('Ú¡¢º', '140'), ('Ú™£', '23'), ('Ú∞§', '56'), ('Ú¶•~ªº', '78~90')]:
            mark, = tempo_marks([_span('Maestro', raw, 8)])
            self.assertEqual(mark['text'], '♩ = ' + speed)
            self.assertEqual(tempo_marks([_span('Times', raw, 8)]), [])
        mark, = tempo_marks([_span('Petrucci', 'Ú', 8), _span('Times', '96', 16)])
        self.assertEqual(mark['text'], '♩ = 96')

    def test_private_maestro_numbers(self):
        mark, = tempo_marks([_span('Maestro', '\uf068\uf0c8\uf0c1™\uf0bc', 8)])
        self.assertEqual(mark['text'], '𝅗𝅥 = 120')
        for speed in ('138', '90', '72', '54', '66'):
            raw = ''.join(chr(0xf000 + code) for code in ('Ú ' + speed.translate(
                str.maketrans('0123456789', 'º¡™£¢∞§¶•ª'))).encode('mac_roman'))
            mark, = tempo_marks([_span('Maestro', raw, 8)])
            self.assertEqual(mark['text'], '♩ = ' + speed)
            self.assertEqual(tempo_marks([_span('Text', raw, 8)]), [])

    def test_limit_after_beat(self):
        note = _span('Petrucci', 'h', 8)
        rate = _span('Times', 'no faster than 60', 15)
        mark, = tempo_marks([rate, note])
        self.assertEqual(mark['text'], '𝅗𝅥 no faster than 60')
        self.assertEqual(tempo_marks([rate]), [])

    def test_ignore_text_and_hidden_tempo(self):
        text = _span('Times', 'q = 60', 10)
        hidden = _span('Petrucci', 'q', 8, opacity=0)
        unrelated = _span('Petrucci', 'q', 8, y=23)
        self.assertEqual(tempo_marks([text, hidden, unrelated]), [])


if __name__ == '__main__':
    unittest.main()
