"""Check pages with a scanned verse above digital Byzantine notation."""
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from bench.audit_markings import check_exports, check_split
from scorereader import byz_prefix


class ScannedVerseTest(unittest.TestCase):
    def test_title_must_match_the_label(self):
        words = [dict(text=t, top=60, bottom=70, x0=x, x1=x + 35)
                 for t, x in [('(repeat', 90), ('Stichera', 130), ('A)', 170)]]
        self.assertIsNone(byz_prefix.find(words, [dict(y=100)]))
        cue = byz_prefix.find(words, [dict(y=250)])
        grey = np.full((125, 220), 255, np.uint8)
        grey[70:78, 104:130] = grey[83:91, 84:120] = 0
        name = [('"Come', 54, 82, 90), ('rejoice...")', 85, 141, 86)]
        for label in ('A', 'B'):
            first = [('(Repeat', 74, 103, 90), ('Stichera', 109, 151, 87), (label, 163, 172, 97)]
            with patch('scorereader.ocr._line', side_effect=[first, name]):
                mark = byz_prefix._title(grey, cue, 1)
            if label == 'A':
                self.assertEqual(mark['text'], '(Repeat Stichera A “Come rejoice...”)')
            else:
                self.assertIsNone(mark)

    def test_embedded_ending_after_digital_chant(self):
        words = [dict(text=t, top=180, bottom=190, x0=x, x1=x + 30)
                 for t, x in [('For', 60), ('the', 97), ('ending:', 134)]]
        image = dict(x0=60, top=200, x1=340, bottom=240, width=280, height=40)
        page = SimpleNamespace(images=[image])
        rows = [dict(y=140)]
        self.assertIsNone(byz_prefix.find(words, rows))
        self.assertIsNone(byz_prefix.find(words, [dict(y=220)], page))
        self.assertIsNone(byz_prefix.find(words, rows, SimpleNamespace(images=[image, image])))
        cue = byz_prefix.find(words, rows, page)
        grey = np.full((300, 400), 255, np.uint8)
        note = dict(step='C', octave=4, alter=0, midi=60, onset=Fraction(0), length=Fraction(1), voice=1, x=50)
        bar = dict(notes=[note], key=0, clef='G')
        score = dict(parts=[[bar], [dict(bar)]], names={1: 'Ison'}, notes=[dict(note, staff=0, bar=0)],
                     staves=1, systems=1, clefs=['G'], keys=[0], markings=[], byzantine_state={})
        ending = dict(score, parts=[[dict(bar, notes=[note.copy()])]], names={})
        with patch('scorereader.byz_scan.read_byzantine_image', side_effect=[None, ending]):
            self.assertIs(byz_prefix._append_ending(grey, cue, score, '', 1), score)
            result = byz_prefix._append_ending(grey, cue, score, '', 1)
        self.assertEqual([n['x'] for n in result['notes']], [50, 90])
        self.assertEqual([len(p) for p in result['parts']], [2, 2])
        self.assertEqual(result['parts'][1][1]['notes'], [])
        mark, = result['markings']
        self.assertEqual((mark['text'], mark['bar'], mark['staff'], mark['onset']), ('For the ending:', 1, 1, 0))
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})

    def test_keep_digital_notes_ison_and_marks(self):
        note = dict(step='C', octave=4, alter=0, midi=60, onset=Fraction(0), length=Fraction(1), voice=1, x=50)
        intro = dict(mark='repeat', text='(Repeat Stichera A “Come rejoice...”)', placement='below',
                     voice=1, onset=Fraction(1))
        digital = dict(intro, text='(Twice)')
        bar = dict(notes=[note], key=0, clef='G', markings=[digital])
        prefix = dict(parts=[[dict(bar, notes=[dict(note, x=200)], markings=[intro])]],
                      notes=[dict(note, x=200, staff=0, bar=0)], staves=1, systems=1, clefs=['G'], keys=[0],
                      markings=[dict(intro, staff=0, bar=0)])
        score = dict(parts=[[bar], [dict(notes=[note], key=0, clef='G')]], names={1: 'Ison'},
                     notes=[dict(note, staff=0, bar=0)], staves=1, systems=1, clefs=['G'], keys=[0],
                     markings=[dict(digital, staff=0, bar=0)])
        result = byz_prefix._join(prefix, score, '', 4)
        self.assertEqual([len(p) for p in result['parts']], [2, 2])
        self.assertEqual([n['x'] for n in result['notes']], [50, 50])
        self.assertEqual([(m['staff'], m['bar']) for m in result['markings']], [(0, 0), (1, 1)])
        self.assertEqual(check_exports(result['parts'], result['names'], result['musicxml']), {})
        self.assertEqual(check_split(result['parts'], result['names']), {})
