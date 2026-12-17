"""Check dynamics between staves in choral scores."""
import unittest

from scorereader.dynamics import attach


class ChoralDynamicsTest(unittest.TestCase):
    def test_paired_levels_before_the_next_phrase(self):
        staves = [dict(x0=10, x1=400, lines=[y + 10 * n for n in range(5)], system=0, barlines=[230])
                  for y in (100, 230)]
        marks = [dict(x=200, y=y, mark='mp') for y in (80, 300)]

        def read(count):
            bars = {i: [dict(notes=[dict(x=165, onset=2, length=2)]),
                        dict(notes=[dict(x=252, onset=0, length=1)])] for i in range(2)}
            return [m['bar'] for m in attach(staves, bars, marks[:count])]

        self.assertEqual(read(1), [0])
        self.assertEqual(read(2), [1, 1])

    def test_one_voice_enters_after_a_rest(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10)
        for voice, y in ((1, 80), (2, 160)):
            notes = [dict(x=101, onset=0, length=2, voice=3 - voice),
                     dict(x=158, onset=1, length=1, voice=voice)]
            bar = dict(notes=notes, rests=[dict(x=100, onset=0, length=1, voice=voice)])
            mark, = attach([staff], {0: [bar]}, [dict(x=102, y=y, mark='f')])
            self.assertEqual((mark['onset'], mark['voice']), (1, voice))
            mark, = attach([staff], {0: [bar]}, [dict(x=70, y=y, mark='f')])
            self.assertEqual((mark['onset'], mark['voice']), (0, 3 - voice))

    def test_lower_entry_below_an_upper_rest(self):
        staff = dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140], gap=10)
        bar = dict(notes=[dict(x=100, onset=2, length=1, voice=1), dict(x=151, onset=3, length=1, voice=2)],
                   rests=[dict(x=150, onset=3, length=1, voice=1)])
        mark, = attach([staff], {0: [bar]}, [dict(mark='mf', x=119, y=160)])
        self.assertEqual((mark['onset'], mark['voice']), (3, 2))

    def owners(self, heights, parts, marks, rests=()):
        staves = [dict(x0=10, x1=400, lines=[y + 10 * n for n in range(-2, 3)],
                       system=i // parts, number=i % parts)
                  for i, y in enumerate(heights)]
        bars = {i: [dict(notes=[dict(x=100 + t * 50, onset=t, length=1, rest=i in rests)
                               for t in range(5)])] for i in range(len(staves))}
        result = attach(staves, bars, marks)
        return sorted((m['staff'], m['placement']) for m in result)

    def test_opening_level_between_two_parts(self):
        level = dict(mark='p', x=60, y=178)
        self.assertEqual(self.owners([100, 250], 2, [level]), [(0, 'below')])
        level['y'] = 172
        self.assertEqual(self.owners([100, 250], 2, [level], rests=(0,)), [(1, 'above')])

    def test_repeated_marks_above_each_voice(self):
        for direction in (dict(mark='pp'), dict(mark='crescendo', x2=205)):
            marks = [dict(direction, x=100, y=y) for y in (50, 140, 230, 315)]
            self.assertEqual(self.owners([100, 190, 280, 370], 4, marks),
                             [(i, 'above') for i in range(4)])

    def test_first_attack_in_a_new_system(self):
        mark = dict(mark='pp', x=100, y=302)
        self.assertEqual(self.owners([100, 230, 380, 510], 2, [mark]), [(2, 'above')])

    def test_wedge_above_the_next_system_or_below_the_bass(self):
        marks = [dict(mark='crescendo', x=100, x2=200, y=y) for y in (50, 290)]
        self.assertEqual(self.owners([100, 230, 360, 490], 2, marks), [(0, 'above'), (1, 'below')])
        marks[1]['mark'] = 'diminuendo'
        self.assertEqual(self.owners([100, 230, 360, 490], 2, marks), [(0, 'above'), (2, 'above')])

    def test_paired_levels_below_the_lyrics(self):
        marks = [dict(mark='mf', x=160, y=y) for y in (160, 290, 630, 760, 1060, 1190)]
        self.assertEqual(self.owners([100, 230, 360, 560, 690, 820, 1000, 1130, 1260], 3, marks),
                         [(i, 'below') for i in (0, 1, 3, 4, 6, 7)])
