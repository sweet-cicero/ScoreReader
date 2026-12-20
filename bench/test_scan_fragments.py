"""Check note fragments in handwritten melodies."""

import cv2
import numpy as np

from scorereader import scan_fragments


def _measure():
    staff = dict(rows=[80, 100, 120, 140, 160], space=20)
    bare = np.zeros((240, 380), np.uint8)
    left = dict(cx=60, place=-1, staff=0, stems=[dict(x=70, end=90, direction='up')], tails={'up': 1})
    right = dict(cx=170, place=-1, staff=0, stems=[dict(x=180, end=90, direction='up')], tails={'up': 0})
    return staff, dict(bare=bare), [left, right]


def test_eighth_note_requires_a_stem_flat_head_and_beam():
    staff, layers, notes = _measure()
    bare = layers['bare']
    layers['strokes'] = [dict(x=120, y0=76, y1=120)]
    cv2.line(bare, (120, 76), (120, 120), 1, 2)
    cv2.ellipse(bare, (112, 120), (8, 6), -35, 0, 360, 1, -1)
    cv2.line(bare, (70, 90), (120, 76), 1, 2)
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    cv2.line(bare, (89, 105), (89, 131), 1, 2)
    cv2.ellipse(bare, (93, 120), (5, 4), -20, 0, 360, 1, 2)
    bare[120] = 0
    note, = scan_fragments.missing_notes(layers, staff, notes, [])
    assert note['sign'] == -1 and note['tails'] == {'up': 1}
    assert note['place'] == 0 and abs(note['cx'] - 112) < 2
    assert not list(scan_fragments.missing_notes(layers, staff, [*notes, note], []))
    assert not list(scan_fragments.missing_notes(layers, staff, notes, [105]))
    bare[:95, 73:116] = 0
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))


def test_hollow_head_needs_two_aligned_stem_fragments():
    staff, layers, notes = _measure()
    bare = layers['bare']
    notes[0]['tails']['up'] = 0
    notes[1].update(cx=300, sign=1)
    cv2.line(bare, (173, 125), (168, 135), 1, 2)
    bare[119:132, 188:190] = 1
    bare[134:137, 181:184] = 1
    bare[105:109, 186:189] = 1
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
    bare[91:94, 186:189] = 1
    head, = scan_fragments.missing_notes(layers, staff, notes, [])
    assert head['hollow'] and head['tails'] == {'up': 0}
    assert head['place'] == -1 and abs(head['cx'] - 178) < 2
    bare[130, 177:180] = 1
    assert not list(scan_fragments.missing_notes(layers, staff, notes, []))
