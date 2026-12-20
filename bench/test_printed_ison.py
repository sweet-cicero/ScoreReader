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

    def test_two_written_voices_replace_the_ison_before_a_final_unison(self):
        from scorereader.music import held

        def pair(x):
            return [dict(_event(x, v), length=1, onset=(x - 80) // 20) for v in (1, 2)]

        def whole(x, place, voice):
            return dict(_event(x, voice, place, whole=True), length=4, onset=0)

        single = [[dict(_event(20 + i * 6), length=1, onset=i)] for i in range(10)]
        bar = [[dict(_event(80), length=1, onset=0)], pair(100), pair(120)]
        chord = [whole(175, 2, 2), whole(175, 4, 1)]
        plan = [single, bar, [chord], [[whole(214, 3, 1)], [whole(225, 3, 1)]]]
        cues = _drones(plan, [], 5)
        self.assertEqual(cues, [[], [dict(x=100, stop_ison=True)], [], []])
        self.assertEqual(len(plan[-1]), 1)
        self.assertEqual([n['voice'] for n in plan[-1][0]], [1, 2])
        self.assertEqual([n['voice'] for n in chord], [2, 1])
        notes = [[n for col in measure for n in col] for measure in plan]
        state = dict(note=dict(midi=64, voice=1))
        ison = held(notes, cues, lambda _: self.fail('Unexpected ison pitch'), 5, state)
        self.assertEqual([len(row) for row in ison], [1, 1, 0, 0])
        self.assertEqual(ison[1][0]['length'], 1)
        self.assertFalse(ison[1][0]['tie_start'])
        self.assertFalse(state)

    def test_a_single_shared_stem_pair_does_not_end_an_ison(self):
        pair = [_event(100, v) for v in (1, 2)]
        chord = [dict(_event(170, v, place=v, whole=True), length=4) for v in (1, 2)]
        final = [[dict(_event(x, whole=True), length=4)] for x in (210, 220)]
        plan = [[[_event(80)], pair], [chord], final]
        self.assertFalse(any(m.get('stop_ison') for row in _drones(plan, [], 5) for m in row))
        self.assertEqual(len(final), 2)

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
