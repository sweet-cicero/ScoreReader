"""Check page references against output events without using the recognized markings."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench.audit_markings import _audit, _reference_jobs
from bench.check_mark_exports import compare
from bench.test_abc_roundtrip import _note, parse_abc
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _label(mark, onset=0, **fields):
    return dict(mark=mark, staff=3, bar=0, onset=onset, placement='below', voice=2, **fields)


def _page(dynamics, markings=()):
    earlier = dict(key=0, clef='G', notes=[_note(0, 2, 2, 'D', 4)])
    notes = [_note(0, 1, 2, 'F', 4), _note(1, 1, 2, 'G', 4)]
    notes[0].update(articulations=['accent'], mark_placement={'accent': 'above'})
    notes[1].update(fermata=True, fermata_inverted=True)
    bar = dict(key=0, clef='G', notes=notes, dynamics=dynamics, markings=markings)
    parts = [[earlier, bar]]
    page = dict(parts=parts, notes=[dict(staff=3, bar=0) for _ in notes], part_notes=notes,
                musicxml=musicxml(parts))
    abc = parse_abc(to_abc(parts), strict_meter=False)
    # The checker must use the exported directions even if the original list changes.
    bar.pop('dynamics')
    bar.pop('markings')
    return page, abc


class MarkExports(unittest.TestCase):
    def test_parentheses_must_match_the_breath_shape_in_each_export(self):
        page, _ = _page([])
        parts = page['parts']
        note = parts[0][1]['notes'][0]
        marks = ['breath-mark-upbow', 'breath-mark']
        note.update(articulations=marks, mark_placement=dict.fromkeys(marks, 'above'),
                    mark_parentheses=['breath-mark-upbow'])
        page['musicxml'] = musicxml(parts)
        abc = parse_abc(to_abc(parts), strict_meter=False)
        label = dict(_label('breath-mark'), placement='above', parentheses=True, shape='upbow')
        self.assertEqual(compare([label], page, abc)[1], [])
        note['mark_parentheses'] = ['breath-mark']
        other = parse_abc(to_abc(parts), strict_meter=False)
        self.assertEqual(compare([label], page, other)[1][0]['missing'], ['abc'])
        page['musicxml'] = musicxml(parts)
        self.assertEqual(compare([label], page, abc)[1][0]['missing'], ['xml'])
        self.assertEqual(compare([label], page, other)[1][0]['missing'], ['xml', 'abc'])

    def test_breath_comma_and_upbow_share_a_note(self):
        page, _ = _page([])
        parts = page['parts']
        note = parts[0][1]['notes'][0]
        marks = ['breath-mark-upbow', 'breath-mark']
        note.update(articulations=marks, mark_placement=dict.fromkeys(marks, 'above'))
        page['musicxml'] = musicxml(parts)
        abc = parse_abc(to_abc(parts), strict_meter=False)
        comma = dict(_label('breath-mark'), placement='above')
        upbow = dict(comma, shape='upbow')
        for labels in ([comma, upbow], [upbow, comma]):
            counts, errors = compare(labels, page, abc)
            self.assertEqual(errors, [])
            self.assertEqual(counts['both'], 2)
        for labels in ([comma, comma], [upbow, upbow]):
            counts, errors = compare(labels, page, abc)
            self.assertEqual(counts['both'], 1)
            self.assertEqual(errors[0]['missing'], ['xml', 'abc'])

    def test_staff_offset_and_single_second_voice(self):
        label = _label('mf')
        page, abc = _page([label])
        counts, errors = compare([label, dict(label, mark='p', onset=None)], page, abc)
        self.assertEqual(errors, [])
        self.assertEqual((counts['labels'], counts['timed'], counts['incomplete'], counts['both']), (2, 1, 1, 1))
        self.assertEqual(counts['dynamic_both'], 1)
        for field, value in dict(voice=1, onset=1, staff=4, bar=1, mark='ff').items():
            with self.subTest(field=field):
                counts, errors = compare([dict(label, **{field: value})], page, abc)
                self.assertEqual((counts['both'], len(errors)), (0, 1))
        counts, errors = compare([dict(label, placement='above')], page, abc)
        self.assertEqual(errors[0]['missing'], ['xml', 'abc'])
        self.assertEqual(counts['abc'], 0)
        del abc['voices']['P1']['bars'][1]['dynamics'][0]['placement']
        self.assertEqual(compare([label], page, abc)[1][0]['missing'], ['abc'])

    def test_parentheses_on_a_dynamic_level(self):
        label = _label('mf', parentheses=True)
        page, abc = _page([label])
        counts, errors = compare([label], page, abc)
        self.assertEqual((counts['both'], errors), (1, []))
        plain, plain_abc = _page([_label('mf')])
        for xml, score, missing in [(page, plain_abc, 'abc'), (plain, abc, 'xml')]:
            counts, errors = compare([label], xml, score)
            self.assertEqual((counts['both'], errors[0]['missing']), (0, [missing]))

    def test_partial_choices_keep_the_exact_counts_separate(self):
        label = _label('p')
        uncertain = dict(label, onset=None, event_choices=[dict(onset=0), dict(onset=1)])
        page, abc = _page([label, _label('p', 1)])
        counts, errors = compare([uncertain, label], page, abc)
        self.assertEqual(errors, [])
        self.assertEqual((counts['timed'], counts['both'], counts['incomplete']), (1, 1, 1))
        self.assertEqual(counts['dynamic_choice_both'], 1)
        counts, errors = compare([uncertain], page, abc)
        self.assertEqual((counts['choice_ambiguous'], counts['choice_both'], counts['both']), (1, 0, 0))
        self.assertEqual(errors, [])
        exact = dict(uncertain, event_choices=[dict(onset=0)])
        counts, errors = compare([uncertain, exact, exact], page, abc)
        self.assertEqual((counts['choice_both'], counts['choice_missing'], len(errors)), (2, 1, 1))
        with self.assertRaises(ValueError):
            compare([dict(uncertain, event_choices=[dict(onset=0, voice=1)])], page, abc)
        with self.assertRaises(ValueError):
            compare([dict(uncertain, event_choices=[dict(bar=0)])], page, abc)

    def test_choices_require_the_same_hairpin_in_both_exports(self):
        wedge = _label('crescendo', end_bar=0, x2=120, event_choices=[dict(end_onset=1), dict(end_onset=2)])
        start = _label('crescendo', number=2)
        page, abc = _page([start, _label('crescendo-stop', 1, number=2)])
        _, other = _page([start, _label('crescendo-stop', 2, number=2)])
        counts, errors = compare([wedge], page, abc)
        self.assertEqual((counts['choice_both'], counts['both'], errors), (1, 0, []))
        counts, errors = compare([wedge], page, other)
        self.assertEqual((counts['choice_both'], counts['choice_missing'], len(errors)), (0, 1, 1))

    def test_missing_abc_and_duplicate_reference(self):
        label = _label('sfz')
        page, abc = _page([label])
        counts, errors = compare([label, label], page, abc)
        self.assertEqual((counts['both'], len(errors)), (1, 1))
        abc['voices']['P1']['bars'][1]['dynamics'].clear()
        counts, errors = compare([label], page, abc)
        self.assertEqual((counts['abc'], counts['xml']), (0, 1))
        self.assertEqual(errors[0]['missing'], ['abc'])

    def test_hairpin_needs_both_ends_and_the_printed_modifier(self):
        label = _label('crescendo', end_bar=0, end_onset=1, x2=100, modifier='poco')
        page, abc = _page([_label('crescendo', number=2), _label('crescendo-stop', 1, number=2)],
                          [_label('poco', text='poco')])
        counts, errors = compare([dict(label, end_onset=2), label, label], page, abc)
        self.assertEqual((counts['both'], len(errors)), (1, 2))
        abc['voices']['P1']['bars'][1]['markings'].clear()
        self.assertEqual(compare([label], page, abc)[1][0]['missing'], ['abc'])

    def test_match_the_stop_to_the_same_wedge_in_both_formats(self):
        label = _label('crescendo', end_bar=0, end_onset=2, x2=100)
        notes = [_note(i, 1, 2, 'D', 4) for i in range(3)]
        dynamics = [_label('crescendo', number=1), _label('crescendo', 1, number=2),
                    _label('crescendo-stop', 2, number=2), _label('crescendo-stop', 3, number=1)]
        parts = [[dict(key=0, clef='G', notes=notes, dynamics=dynamics)]]
        page = dict(parts=parts, notes=[dict(staff=3, bar=0)], part_notes=notes[:1], musicxml=musicxml(parts))
        abc = parse_abc(to_abc(parts), strict_meter=False)
        counts, errors = compare([label], page, abc)
        self.assertEqual(errors[0]['missing'], ['xml', 'abc'])
        self.assertEqual((counts['both'], counts['abc']), (0, 0))
        labels = [dict(label, end_onset=3), dict(label, onset=1)]
        counts, errors = compare(labels, page, abc)
        self.assertEqual((counts['both'], errors), (2, []))

    def test_abc_must_preserve_the_side_of_an_accent(self):
        label = dict(_label('accent'), placement='above')
        page, abc = _page([])
        event = abc['voices']['P1']['bars'][1]['events'][0]
        self.assertEqual(event['mark_placement']['accent'], 'above')
        for side in ('below', None):
            event['mark_placement']['accent'] = side
            self.assertEqual(compare([label], page, abc)[1][0]['missing'], ['abc'])

    def test_fermata_placement_without_a_separate_shape_label(self):
        page, below = _page([])
        label = _label('fermata', 1)
        self.assertEqual(compare([label], page, below)[0]['both'], 1)
        parts = page['parts']
        parts[0][1]['notes'][1]['fermata_inverted'] = False
        above = parse_abc(to_abc(parts), strict_meter=False)
        self.assertEqual(compare([label], page, above)[1][0]['missing'], ['abc'])
        page['musicxml'] = musicxml(parts)
        self.assertEqual(compare([label], page, below)[1][0]['missing'], ['xml'])
        self.assertEqual(compare([label], page, above)[1][0]['missing'], ['xml', 'abc'])
        self.assertEqual(compare([dict(label, placement='above')], page, above)[0]['both'], 1)

    def test_directions_and_note_symbols(self):
        change = _label('cresc.', text='poco a poco cresc.', suffix='al fine')
        word = dict(_label('ritardando', 1, text='rit.'), placement='above')
        accent = dict(_label('accent'), placement='above')
        hold = _label('fermata', 1, fermata_inverted=True)
        page, abc = _page([dict(change, text='poco a poco cresc. al fine')], [word])
        counts, errors = compare([change, word, accent, hold], page, abc)
        self.assertEqual((counts['both'], counts['dynamic_both'], errors), (4, 1, []))
        wrong = [dict(change, suffix='al Fine'), dict(word, placement='below'), dict(hold, fermata_inverted=False)]
        self.assertEqual(len(compare(wrong, page, abc)[1]), 3)

    def test_count_stop_at_previous_release_separately(self):
        label = dict(_label('crescendo', end_bar=1, end_onset=0, x2=140), staff=0, voice=1)
        first = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'C', 4)],
                     dynamics=[label, dict(label, mark='crescendo-stop', onset=2)])
        last = dict(key=0, clef='G', notes=[_note(0, 2, 1, 'D', 4)])
        parts = [[first, last]]
        for repeat in (False, True):
            first['repeat_backward'] = repeat
            abc = parse_abc(to_abc(parts), strict_meter=False)
            page = dict(parts=parts, musicxml=musicxml(parts), notes=[dict(staff=0, bar=0)], part_notes=first['notes'])
            for length in (2, 3):
                with self.subTest(repeat=repeat, length=length):
                    marked = dict(label, end_boundary=dict(bar=0, quarters=length))
                    counts, errors = compare([marked], page, abc)
                    self.assertEqual((len(errors), counts['both']), (1, 0))
                    self.assertEqual(counts['repeat_release'], int(repeat and length == 2))
                    self.assertEqual(counts['boundary'], int(not repeat and length == 2))
            self.assertNotIn('alternatives', compare([label], page, abc)[1][0])

    def test_fermata_on_the_second_rest(self):
        from scorereader.markings import attach, scan_holds

        label = dict(mark='fermata', staff=0, bar=0, onset=1, placement='above', voice=1, rest=True)
        for scan in (True, False):
            rests = [dict(x=x, onset=i, length=1, voice=1) for i, x in enumerate((100, 120))]
            bars = [dict(key=0, clef='G', notes=[], rests=rests, system=0)]
            staff = dict(system=0, number=0, x0=0, x1=300, rows=[80, 100, 120, 140, 160])
            if scan:
                hold = dict(x=113, top=46, bottom=63, dome=True)
                mark, = scan_holds([staff], {0: bars}, [hold], {0: [hold]})
            else:
                staff['lines'] = staff.pop('rows')
                mark, = attach([staff], {0: bars}, [dict(mark='fermata', x=113, y=55)])
            self.assertTrue(mark['rest'])
            self.assertEqual(mark['onset'], 1)
            parts = [bars]
            page = dict(parts=parts, musicxml=musicxml(parts), vec_staves=[staff])
            abc = parse_abc(to_abc(parts), strict_meter=False)
            self.assertEqual(compare([label], page, abc)[0]['both'], 1)
            for wrong in (dict(label, rest=False), dict(label, onset=0)):
                self.assertEqual(compare([wrong], page, abc)[1][0]['missing'], ['xml', 'abc'])

    def test_identify_a_silent_scanned_system_from_all_its_rests(self):
        label = dict(mark='refrain', staff=1, bar=0, onset=0, placement='above', voice=1, text='REFRAIN:')

        def silent(x):
            return dict(key=0, clef='G', notes=[dict(x=x, onset=0, length=4, voice=1, rest=True)])

        earlier = dict(key=0, clef='G', notes=[_note(0, 4, 1, 'D', 4)])
        bars = [earlier, silent(81), silent(198), silent(81), silent(219)]
        bars[1]['markings'] = [label]
        parts = [bars]
        staves = [dict(system=i, number=0) for i in range(3)]
        page = dict(parts=parts, musicxml=musicxml(parts), layers=dict(staves=staves), bars={1: [20, 140, 260]},
                    rests=[dict(staff=1, x=81), dict(staff=1, x=198)])
        abc = parse_abc(to_abc(parts), strict_meter=False)
        del bars[1]['markings']
        self.assertEqual(compare([label], page, abc)[0]['both'], 1)
        self.assertEqual(compare([dict(label, bar=1)], page, abc)[1][0]['missing'], ['xml', 'abc'])
        page['rests'][1]['staff'] = 2
        self.assertEqual(compare([label], page, abc)[0]['unrouted'], 1)
        page['rests'][1]['staff'] = 1
        bars[4] = silent(198)
        self.assertEqual(compare([label], page, abc)[0]['unrouted'], 1)

    def test_silent_staff_and_numbered_pass(self):
        label = dict(_label('repeat', text='4:', pass_number=4), staff=0, placement='above', voice=1)
        bar = dict(key=0, clef='G', notes=[], rests=[dict(onset=0, length=2, voice=1)], markings=[label], system=0)
        parts = [[bar]]
        page = dict(parts=parts, musicxml=musicxml(parts), vec_staves=[dict(system=0, number=0)])
        abc = parse_abc(to_abc(parts), strict_meter=False)
        self.assertEqual(compare([label], page, abc)[1], [])
        self.assertEqual(compare([dict(label, pass_number=3)], page, abc)[1][0]['missing'], ['xml', 'abc'])

    def test_byzantine_melody_bars_start_at_the_top_of_the_page(self):
        label = dict(_label('repeat', text='(Twice)'), bar=1)
        page, abc = _page([], [label])
        page.update(byzantine=True, staves=4)
        self.assertEqual(compare([label], page, abc)[1], [])
        self.assertEqual(compare([dict(label, bar=0)], page, abc)[0]['both'], 0)

    def test_reference_file_keeps_pitch_checks_separate(self):
        with tempfile.TemporaryDirectory() as d:
            score, path = Path(d) / 'music.pdf', Path(d) / 'labels.jsonl'
            job = (score, [2], 'auto', {2: [{'mark': 'flat'}]})
            row = json.dumps(dict(pdf=str(score), page=2, marks=[_label('mf'), _label('natural')]))
            path.write_text(row)
            self.assertEqual(_reference_jobs([job], path, 'mark'), [(*job, {2: [_label('mf')]})])
            path.write_text(row + '\n' + row)
            with self.assertRaisesRegex(ValueError, 'Duplicate mark reference'):
                _reference_jobs([job], path, 'mark')

    def test_skipped_page(self):
        with patch('bench.audit_markings.cli.drawn', return_value=None), \
                patch('bench.audit_markings.cli.drawn_byzantine', return_value=None), \
                patch('bench.audit_markings.cli._is_digital_prose_page', return_value=True):
            row, blank = _audit((Path('score.png'), [1, 2], 'auto', {}, {1: [_label('f')]}))['pages']
        self.assertEqual(row['mark_check'], dict(labels=1, skipped=1))
        self.assertIn('mark_reference', row['errors'])
        self.assertFalse(blank['errors'])
