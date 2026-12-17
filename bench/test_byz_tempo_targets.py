"""Check the printed target of an agogi against a melody event."""
import unittest

from bench.byz_tempo_targets import check, melody_rows


def _span(gid, left=100, top=40, width=20, size=20, font='EZPsaltica', **options):
    box = (left, top, left + width, top + size)
    return dict(font=font, chars=[(0xfffd, gid, (left, top), box)], **options)


def _note(x=110, staff=0, onset=0, **options):
    return dict(x=x, staff=staff, bar=0, onset=onset, length=1, **options)


def _label(x=70, y=50):
    return dict(mark='agogi-gorgi', text='𝂟', size=20, x=x, y=y)


def _result(notes, label, **options):
    mark = dict(label, staff=0, bar=0, onset=0, voice=1, placement='above')
    mark.update(options)
    return dict(notes=notes, markings=[mark])


class ByzantineTempoTargetTest(unittest.TestCase):
    def test_neanes_type3_melody(self):
        position = (100, 60)
        box = (100, 45, 120, 65)
        melody = dict(font='Type3 (38 0 R)', chars=[(0xe000, 3, position, box)])
        modifier = dict(font='Type3 (38 0 R)', chars=[(0xe0a0, 81, (40, 60), (40, 45, 60, 65))])
        self.assertEqual(melody_rows([modifier, melody], 20), self.rows)
        self.assertEqual(melody_rows([modifier, dict(melody, font='Times')], 20), [])
        cue = dict(melody, chars=[(0xe082, 69, (80, 30), (80, 15, 95, 35))])
        mode = dict(melody, chars=[(0xe2f1, 113, (40, 30), (40, 15, 60, 35))])
        self.assertEqual(melody_rows([mode, cue, melody], 20), self.rows)
        self.assertEqual(len(melody_rows([cue, melody], 20)), 2)

    def setUp(self):
        self.rows = melody_rows([_span(76)], 20)
        self.label = _label()

    def test_hidden_signs_overprints_and_pitch_letters(self):
        spans = [_span(5, top=10, type=3), _span(5, left=50, opacity=0), _span(77, left=60),
                 _span(76), _span(76), _span(76, font='Times', top=80)]
        self.assertEqual(melody_rows(spans, 20), [[(100, 40, 120, 60)]])

    def test_ison_on_oligon_can_start_the_new_tempo(self):
        signs = [_span(57, font='EZSpecialII'), _span(76, left=145)]
        notes = [_note(), _note(155, onset=1)]
        rows = melody_rows(signs, 20)
        item, = check(rows, [self.label], _result(notes, self.label))
        self.assertEqual(item['status'], 'note')
        self.assertEqual(item['target'], (0, self.rows[0][0]))
        self.assertEqual(melody_rows([_span(57), _span(57, width=0, font='EZSpecialII')], 20), [])

    def test_yporroi_with_gorgon_is_one_printed_group(self):
        glyph = (0xf009, 132, (100, 60), (100, 45, 120, 65))
        group = dict(font='Type3 (332 0 R)', chars=[glyph])
        self.assertEqual(melody_rows([group], 20), self.rows)
        self.assertEqual(melody_rows([dict(group, font='Times')], 20), [])
        self.assertEqual(melody_rows([dict(group, chars=[(0xe0a0, *glyph[1:])])], 20), [])

    def test_mode_and_small_pitch_cue(self):
        row = _span(76)
        cue = _span(11, left=210, top=10, size=14)
        scale = _span(47, left=220, top=10, font='EZFthora')
        pitch = _span(97, left=245, top=10)
        mode = _span(35, left=180, top=10, font='EZSpecialII')
        self.assertEqual(melody_rows([cue, scale, pitch, row], 20), self.rows)
        self.assertEqual(melody_rows([cue, mode, row], 20), self.rows)
        self.assertEqual(len(melody_rows([cue, pitch, row], 20)), 2)

    def test_first_note_of_a_compound_neume(self):
        notes = [_note(ison=True), _note(), _note(onset=1)]
        for onset, status in [(0, 'note'), (1, 'wrong_event')]:
            result = _result(notes, self.label, onset=onset)
            item, = check(self.rows, [self.label], result)
            self.assertEqual(item['status'], status)

    def test_scan_scale_and_row_break(self):
        rows = melody_rows([_span(76), _span(5, top=90)], 20)
        label = _label(140)
        notes = [_note(220), _note(220, staff=2, onset=1)]
        result = _result(notes, label, staff=2, onset=1)
        item, = check(rows, [label], result, scale=0.5)
        self.assertEqual(item['status'], 'note')
        self.assertEqual(item['target'][0], 1)
        item, = check(rows, [label], result)
        self.assertEqual(item['status'], 'missing_neume')

    def test_final_release(self):
        label = _label(140)
        for onset, status in [(0, 'wrong_event'), (1, 'release')]:
            item, = check(self.rows, [label], _result([_note()], label, onset=onset))
            self.assertEqual(item['status'], status)

    def test_wrong_voice_or_placement(self):
        for options in (dict(voice=2), dict(placement='below')):
            result = _result([_note()], self.label, **options)
            item, = check(self.rows, [self.label], result)
            self.assertEqual(item['status'], 'wrong_event')

    def test_refuse_an_uncertain_match(self):
        result = _result([_note()], self.label)
        item, = check([], [self.label], result)
        self.assertEqual(item['status'], 'row_mismatch')
        result['markings'] *= 2
        items = check(self.rows, [self.label], result)
        self.assertEqual([c['status'] for c in items], ['ambiguous', 'unverified', 'unverified'])
        result['markings'].clear()
        item, = check(self.rows, [self.label], result)
        self.assertEqual(item['status'], 'missing')


if __name__ == '__main__':
    unittest.main()
