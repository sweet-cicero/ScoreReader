"""Check the positions of headings in printed scores."""
import unittest

from scorereader.markings import align_headings, attach


def note(x, onset, voice=1, length=1, word=None):
    event = dict(x=x, onset=onset, voice=voice, length=length)
    if word:
        event['lyrics'] = [(1, word, 'single')]
    return event


def word(text, x, width, height=15):
    return dict(text=text, x0=x, x1=x + width, top=75 - height / 2, bottom=75 + height / 2)


class PrintedHeadingsTest(unittest.TestCase):
    def setUp(self):
        self.staff = dict(x0=0, x1=900, lines=[100, 110, 120, 130, 140], gap=10, barlines=[])
        self.bars = [dict(notes=[note(90, 0), note(140, 1), note(260, 2)])]

    def check(self, mark, x, expected, words=(), text=None):
        direction = dict(mark=mark, text=text or mark, staff=0, x=x + 14, y=75,
                         target_x=x, box=(x - 10, 67, x + 38, 83))
        align_headings([self.staff], {0: self.bars}, [direction], words)
        record, = attach([self.staff], {0: self.bars}, [direction])
        self.assertEqual((record['bar'], record['onset'], record['voice']), expected)
        self.assertEqual(record['x'], x + 14)

    def test_section_and_ison_before_tempo(self):
        self.check('fast', 260, (0, 0, 1), [word('Verse', 80, 105), word('3', 200, 20)])
        self.check('quicker', 180, (0, 0, 1), [word('Un.', 130, 30)])

    def test_verse_after_double_bar(self):
        self.staff['barlines'] = [300, 306]
        self.bars.append(dict(notes=[note(340, 0), note(450, 1)]))
        self.check('fast', 450, (1, 0, 1), [word('Stichos', 325, 100)])

    def test_parentheses_after_a_title_or_an_instruction(self):
        self.staff['barlines'] = [205]
        self.bars = [dict(notes=[note(90, 0), note(140, 1)]), dict(notes=[note(260, 0)])]
        for height, bar in [(22, 0), (15, 1)]:
            words = [word(t, x, 40, height) for t, x in [('It', 80), ('is', 130), ('meet', 180)]]
            self.check('brisk-quarters', 260, (bar, 0, 1), words, '(brisk quarters)')

    def test_later_change_and_heading_across_a_barline(self):
        self.staff['barlines'] = [290]
        self.bars.append(dict(notes=[note(320, 0), note(380, 1)]))
        self.check('slowly', 265, (1, 0, 1))
        self.check('slowly', 380, (1, 1, 1))
        self.check('slow', 140, (0, 1, 1))

    def test_repeat_with_tempo_before_next_barline(self):
        self.staff.update(barlines=[300, 430], repeat_edges=[(300, 'repeat_forward')])
        self.bars += [dict(notes=[note(335, 0), note(400, 1)]), dict(notes=[note(465, 0)])]
        self.check('smoothly', 400, (1, 0, 1))

    def test_slow_phrase_after_a_comma(self):
        self.bars = [dict(notes=[note(310, 0, word='sea,'), note(400, 1, word='that')])]
        self.check('slow', 350, (0, 1, 1))

    def test_first_syllable_on_two_notes(self):
        self.bars = [dict(notes=[note(310, 0, length=0.5, word='praise'), note(360, 0.5, length=0.5)])]
        self.check('slow', 360, (0, 0, 1))

    def test_shared_voice_and_separate_entry(self):
        self.bars = [dict(notes=[note(90, 0, 2), note(91, 0), note(250, 1, 2)])]
        self.check('andante', 90, (0, 0, 1))
        self.check('tutti', 90, (0, 0, 1))
        self.check('andante', 250, (0, 1, 2))

    def test_down_stems_on_the_opening_chord(self):
        self.bars = [dict(notes=[note(90, 0, 2), note(90, 0, 2)])]
        self.check('andante', 90, (0, 0, 1))
        self.assertEqual([n['voice'] for n in self.bars[0]['notes']], [2, 2])

    def test_scanned_tempo_above_shifted_chord_heads(self):
        staff = dict(x0=0, x1=500, rows=self.staff['lines'])
        notes = [note(91, 0), note(90, 0, 2)]
        for y, voice in [(75, 1), (165, 2)]:
            tempo = dict(mark='moderato', staff=0, x=104, y=y, target_x=90)
            record, = attach([staff], {0: [dict(notes=notes)]}, [tempo])
            self.assertEqual((record['onset'], record['voice']), (0, voice))
