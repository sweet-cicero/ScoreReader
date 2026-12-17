"""Check stemless ison cues in printed chant."""
import unittest

from scorereader.vector import _drones


def _event(x, voice=1, place=3, *, whole=False, lyric=None, size=20):
    head = dict(whole=whole, hollow=whole, lyric=lyric, small=size)
    return dict(x=x, voice=voice, place=place, head=head, stem_x=None if whole else x + 3)


class PrintedIson(unittest.TestCase):
    def test_ison_label_is_not_a_sung_syllable(self):
        cue = _event(50, whole=True, lyric='Ison')
        melody = _event(60)
        plan = [[[cue], [melody]]]
        self.assertEqual(_drones(plan, [], 5), [[cue]])
        self.assertEqual(plan, [[[melody]]])

    def test_labeled_open_head_before_a_distant_unison(self):
        for whole in (True, False):
            with self.subTest(whole=whole):
                cue = _event(50, whole=True, lyric='Ison')
                cue['head']['whole'] = whole
                melody = _event(95)
                plan = [[[cue], [melody]]]
                self.assertEqual(_drones(plan, [48], 5), [[cue]])
                self.assertEqual(plan, [[[melody]]])

    def test_keep_a_distant_whole_note_without_an_ison_label(self):
        for lyric, pitch in [(None, 3), ('God', 3), ('Ison', 2)]:
            with self.subTest(lyric=lyric, pitch=pitch):
                cue = _event(50, whole=True, lyric=lyric, place=pitch)
                melody = _event(95)
                plan = [[[cue], [melody]]]
                self.assertEqual(_drones(plan, [], 5), [[]])
                self.assertEqual(plan, [[[cue], [melody]]])

    def test_small_cue_before_a_unison(self):
        for size, pitch, lyric, count in [(14, 3, None, 1), (20, 3, None, 0),
                                          (14, 2, None, 0), (14, 3, 'word', 0)]:
            with self.subTest(size=size, pitch=pitch, lyric=lyric):
                cue = _event(60, whole=True, size=size, place=pitch, lyric=lyric)
                melody = _event(75.1)
                duet = [_event(35), _event(35, 2)]
                plan = [[duet, [cue], [melody]]]
                self.assertEqual(_drones(plan, [], 5), [[cue] if count else []])
                self.assertEqual(plan[0][-1], [melody])
                self.assertEqual([n['voice'] for n in duet], [1, 2])
