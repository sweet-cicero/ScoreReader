"""Check tempo headings that share space with other marks."""
from scorereader import markings, metronome


def _note(x, onset, length=1, voice=1, **extra):
    return dict(x=x, onset=onset, length=length, voice=voice, **extra)


def _staff():
    return dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])


def _speed(x):
    return dict(mark='metronome', text='♩ = 80', x=x, y=75, target_x=x - 10)


def test_tempo_heading_above_a_large_beat_glyph():
    from scorereader import expression

    def read(y):
        speed = dict(_speed(170), target_x=150, box=[150, 55, 190, 95], staff=0)
        word = dict(text='Fervently', x0=160, x1=200, top=y - 6, bottom=y + 6)
        words = expression.without_markings([word], [speed])
        marks = [speed]
        if words:
            marks.append(dict(mark='fervently', text=word['text'], box=[160, y - 6, 200, y + 6],
                              staff=0, x=180, y=y, target_x=170))
        bars = [dict(notes=[_note(120, 0, 4)]), dict(notes=[_note(194, 0, 4)])]
        events = markings.attach([dict(_staff(), barlines=[140])], {0: bars}, marks)
        return {m['mark']: (m['bar'], m['onset']) for m in events}

    assert read(59) == {'metronome': (1, 0), 'fervently': (1, 0)}
    assert read(75) == {'metronome': (0, 0)}


def test_beat_equation_at_a_double_bar_after_a_completed_phrase():
    from bench.audit_markings import check_exports

    def read(edges, lyric, rest=0):
        staff = dict(_staff(), barlines=edges)
        beat = dict(_speed(178), target_x=155, box=[155, 65, 201, 85], opening=False)
        pitch = dict(midi=60, step='C', alter=0, octave=4)
        bars = [dict(notes=[_note(80, 0, 2, **pitch), _note(138, 2, 2, lyrics=[(1, lyric, 'end')], **pitch)],
                     rests=[], key=0, clef='G'),
                dict(notes=[_note(234, rest, 1, **pitch)], rests=[_note(216, 0)] if rest else [], key=0, clef='G')]
        event, = markings.attach([staff], {0: bars}, [beat])
        if event['bar'] == 1:
            assert check_exports([bars], {}) == {}
        return event['bar'], event['onset']

    assert read([200, 205], 'men.') == (1, 0)
    assert read([200], 'men.') == (0, 2)
    assert read([200, 205], 'men') == (0, 2)
    assert read([200, 205], 'men.', 1) == (0, 2)


def test_tempo_at_opening_rest():
    bar = dict(notes=[_note(100, 1), _note(140, 2)], rests=[_note(70, 0)])
    result, = markings.attach([_staff()], {0: [bar]}, [_speed(105)])
    assert result['onset'] == 0
    later, = markings.attach([_staff()], {0: [bar]}, [_speed(146)])
    assert later['onset'] == 2


def test_tempo_before_a_unison_after_the_first_rest():
    notes = [_note(105, 2, voice=v) for v in (1, 2)]
    bar = dict(notes=notes + [_note(140, 3)], rests=[_note(64, 0, 2)])
    word = dict(mark='slow', x=109, y=75, target_x=103)
    first, = markings.attach([_staff()], {0: [bar]}, [word])
    assert first['onset'] == 0
    later, = markings.attach([_staff()], {0: [bar]}, [dict(word, target_x=138)])
    assert later['onset'] == 3


def test_opening_tempo_above_a_silent_upper_voice():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
    bars = [dict(notes=[_note(100, 0, voice=2), _note(130, 1, voice=2)]), dict(notes=[_note(200, 0)])]
    tempo = dict(mark='allegro', text='Allᵒ', x=48, y=74, target_x=42)
    results = markings.attach([staff], {0: bars}, [tempo, _speed(72)])
    assert [(r['onset'], r['voice']) for r in results] == [(0, 1), (0, 1)]
    lower, = markings.attach([staff], {0: bars[:1]}, [_speed(72)])
    assert lower['voice'] == 2


def test_heading_after_a_chant_pitch_letter():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
    bar = dict(notes=[_note(80, 0), _note(135, 1), _note(190, 2)])
    word = dict(mark='quickly', x=132, y=75, box=[102, 68, 162, 82], target_x=112)
    first, = markings.attach([staff], {0: [bar]}, [word])
    assert first['onset'] == 0
    later, = markings.attach([staff], {0: [bar]}, [dict(word, box=[130, 68, 190, 82], target_x=140)])
    assert later['onset'] == 1


def test_repeated_ison_before_a_tempo_on_a_later_staff(monkeypatch):
    import cv2
    import numpy as np
    from scorereader import drone

    staves = [dict(x0=10, x1=400, rows=[top + i * 10 for i in range(5)]) for top in (60, 160, 260)]
    bars = {1: [dict(notes=[_note(80, 0), _note(135, 1), _note(190, 2)])]}
    word = dict(mark='quickly', staff=1, x=132, y=145, box=[102, 138, 162, 152], target_x=112)
    ink = np.zeros((320, 420), np.uint8)
    layers = dict(staves=staves, space=10, bare=ink, words=[dict(top=137, bottom=153)])
    for y in (145, 245):
        cv2.ellipse(ink, (80, y), (5, 7), 0, 50, 310, 1, 2)

    def pitch(y):
        head = dict(letter='C', cx=80, cy=y, x0=74, x1=86, y0=y - 8, y1=y + 8)
        return dict(x=80, head=head)

    earlier = pitch(145)
    letters = {0: [], 1: [], 2: [pitch(245)]}
    monkeypatch.setattr(drone, 'letter_marks', lambda *args: [earlier])

    def read():
        drone.restore_opening_letters(layers, letters, ['G'] * 3)
        mark, = markings.attach(staves, bars, [word], ison_letters=letters)
        return mark['onset']

    letters[2][0]['head']['letter'] = 'D'
    assert read() == 1
    letters[2][0]['head']['letter'] = 'C'
    original = ink.copy()
    ink[137:154] = 0
    assert read() == 1
    ink[:] = original
    assert read() == 0
    assert letters[1] == [earlier]
    word.update(y=125, box=[102, 118, 162, 132])
    assert read() == 1


def test_tempo_over_the_first_solo_measure():
    staves = [dict(x0=10, x1=400, rows=[y + j * 10 for j in range(5)], system=0, barlines=[185])
              for y in (100, 200)]
    opening = dict(notes=[_note(80, 0, 2), _note(120, 2), _note(165, 3)], time=(4, 4, None))
    bars = {0: [opening], 1: [dict(notes=[_note(85, 0, 4, rest=True)])]}
    tempo = dict(mark='moderato', x=201, y=75, box=[166, 68, 236, 82], target_x=176)
    first, = markings.attach(staves, bars, [tempo])
    assert first['onset'] == 0
    bars[1][0]['notes'][0]['rest'] = False
    later, = markings.attach(staves, bars, [tempo])
    assert later['onset'] == 3


def test_wide_count_above_the_first_chord():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
    bar = dict(notes=[_note(100, 0, 3), _note(99, 0, 1, 2), _note(131, 1, 1, 2)])
    count = dict(mark='repeat', text='3 times:', x=115, y=75, box=[87, 68, 143, 82],
                 target_x=115, after_note=True)
    first, = markings.attach([staff], {0: [bar]}, [count])
    assert (first['onset'], first['voice']) == (0, 1)
    staff['repeat_edges'] = [(115, 'repeat_backward')]
    ending, = markings.attach([staff], {0: [bar]}, [count])
    assert ending['onset'] == 3


def test_tempo_change_over_a_shared_down_stem():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
    bar = dict(notes=[_note(100, 0, voice=2), _note(101, 0, voice=2)])
    change = dict(mark='ritardando', text='rit', x=103, y=75)
    upper, = markings.attach([staff], {0: [bar, dict(notes=[_note(200, 0)])]}, [change])
    assert upper['voice'] == 1
    lower, = markings.attach([staff], {0: [bar]}, [change])
    assert lower['voice'] == 2


def test_tempo_after_a_level_above_a_sustained_chord():
    notes = [_note(100, 0, 3), _note(100, 0, 2, 2), _note(145, 2, 1, 2)]
    level = dict(mark='p', onset=0, voice=1, placement='above')
    result, = markings.attach([_staff()], {0: [dict(notes=notes, dynamics=[level])]}, [_speed(137)])
    assert (result['onset'], result['voice']) == (0, 1)
    separate, = markings.attach([_staff()], {0: [dict(notes=notes)]}, [_speed(137)])
    assert (separate['onset'], separate['voice']) == (2, 2)


def test_heading_over_the_first_melisma():
    notes = [_note(80, 0, 0.5, lyrics=[(1, 'O', 'single')]), _note(80, 0, 2, 2),
             _note(110, 0.5, 0.5), _note(140, 1), _note(180, 2, lyrics=[(1, 'ye', 'single')])]
    phrase = [dict(mark='moderato', x=167, y=75, target_x=143), _speed(150)]
    result = markings.attach([_staff()], {0: [dict(notes=notes)]}, phrase)
    assert [m['onset'] for m in result] == [0, 0]
    notes[3]['lyrics'] = [(1, 'come', 'single')]
    separate = markings.attach([_staff()], {0: [dict(notes=notes)]}, phrase)
    assert [m['onset'] for m in separate] == [1, 1]


def test_equivalent_rates_after_a_separate_caption():
    caption = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=10, top=60, bottom=70, fontname='Times')
               for i, c in enumerate('After the final petition', 10)]
    beats = [dict(text=c, x0=i * 5, x1=i * 5 + 5, size=17, top=53, bottom=70, fontname='Times')
             for i, c in enumerate('𝅗𝅥=48 (♩=96)', 39)]
    rates = metronome.vector(caption + beats, set(), [_staff()])
    bars = [dict(notes=[_note(50, 0, 2)]), dict(notes=[_note(190, 0, 2), _note(235, 2, 2)])]
    result = markings.attach([_staff()], {0: bars}, rates)
    assert [(m['bar'], m['onset']) for m in result] == [(1, 0), (1, 0)]


def test_equation_after_a_wide_space_in_the_opening_tempo():
    phrase = dict(mark='allegro', x=40, y=75, box=[10, 65, 70, 83], staff=0, opening=True, target_x=10)
    beat = dict(_speed(130), box=[120, 60, 140, 82], staff=0, opening=False)
    bar = dict(notes=[_note(80, 0, 0.5), _note(120, 0.5)])
    pair = markings.attach([_staff()], {0: [bar]}, [phrase, beat])
    assert [m['onset'] for m in pair] == [0, 0]
    assert pair[1]['x'] == 130
    separate = markings.attach([_staff()], {0: [bar]}, [dict(phrase, opening=False), beat])
    assert [m['onset'] for m in separate] == [0, 0.5]
