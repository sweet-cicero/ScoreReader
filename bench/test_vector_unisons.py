"""Check offset whole notes in two voices."""
import unittest

from scorereader import vector


def note(x, length, voice=1):
    head = dict(cx=x, whole=length == 4)
    return dict(head=head, length=length, voice=voice, place=0)


class UnisonTest(unittest.TestCase):
    def test_moving_upper_voice_and_final_unison(self):
        bar = [[note(20, 2), note(20, 2, 2)], [note(50, 1)], [note(60, 4)],
               [note(80, 2)], [note(110, 1)], [note(140, 4), note(140, 4, 2)],
               [note(200, 4)], [note(210, 4)]]
        vector._displaced_wholes([bar], 5)
        self.assertEqual([[n['voice'] for n in col] for col in bar], [[1, 2], [1, 2], [1], [1], [1, 2], [1, 2]])
        self.assertEqual([n['length'] for n in bar[1]], [1, 4])

    def test_separate_notes(self):
        for first, second in [(note(50, 1), note(60, 4)), (note(50, 4), note(85, 4)),
                              (note(50, 4), dict(note(60, 4), place=1))]:
            bar = [[note(20, 2), note(20, 2, 2)], [first], [second]]
            vector._displaced_wholes([bar], 5)
            self.assertEqual(len(bar), 3)
        bar = [[note(50, 4)], [note(60, 4)]]
        vector._displaced_wholes([bar], 5)
        self.assertEqual(len(bar), 2)


if __name__ == '__main__':
    unittest.main()
