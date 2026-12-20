"""Check a quarter rest above a low sustained note."""
from fractions import Fraction

from scorereader import reader, rests
from scorereader.music import build_staff


def pickup():
    rest = dict(kind='quarter', x=65, x0=55, x1=75, top=16, bottom=76, length=Fraction(1))
    cols = []
    for x, pitch in [(60, -5), (144, -2), (218, 0), (282, -1)]:
        low = x == 60
        stem = dict(direction='up', x=x + (5 if low else 11), end=18)
        head = dict(cx=x, cy=96, hollow=low, stems=[stem], sign=-1 if pitch == 0 else None)
        cols.append([dict(x=x, voice=1, head=head, place=pitch, stem_x=stem['x'], length=Fraction(2 if low else 1))])
    return cols, rest


def test_melody_starts_after_the_rest():
    cols, rest = pickup()
    staff = dict(x0=0, x1=360)
    plan, leftover = reader._insert_shared_rests(staff, [cols], [], [rest], 20)
    assert not leftover
    bar, = build_staff(staff, [], [], 'G', 2, 20, plan)
    low, = [n for n in bar if n['voice'] == 2]
    assert low['onset'] == 0 and low['length'] == 4
    flat, = [n for n in bar if n.get('alter') == -1]
    assert flat['voice'] == 1 and flat['onset'] == 2


def test_short_pickup():
    cols, rest = pickup()
    cols = cols[:2]
    cols[0][0]['head']['stems'] = []
    assert rests.rest_above_ison(cols, rest, 20, None)
    assert cols[0][0]['length'] == 2
    assert cols[0][1]['rest'] and cols[0][1]['voice'] == 1


def test_keep_real_stems_and_separate_rests():
    for reason in ('other voice', 'real stem', 'separate rest', 'wrong meter'):
        cols, rest = pickup()
        if reason == 'other voice':
            cols[1][0]['voice'] = 2
        if reason == 'real stem':
            cols[0][0]['head']['stems'][0]['x'] = 71
        if reason == 'separate rest':
            rest['x'] = 36
        assert not rests.rest_above_ison(cols, rest, 20, 3 if reason == 'wrong meter' else 4)
        assert cols[0][0]['length'] == 2
