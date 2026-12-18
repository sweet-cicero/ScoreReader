"""Check tempo headings that share space with other marks."""
from scorereader import markings, metronome


def _note(x, onset, length=1, voice=1, **extra):
    return dict(x=x, onset=onset, length=length, voice=voice, **extra)


def _staff():
    return dict(x0=10, x1=400, lines=[100, 110, 120, 130, 140])


def _speed(x):
    return dict(mark='metronome', text='♩ = 80', x=x, y=75, target_x=x - 10)


def test_tempo_at_opening_rest():
    bar = dict(notes=[_note(100, 1), _note(140, 2)], rests=[_note(70, 0)])
    result, = markings.attach([_staff()], {0: [bar]}, [_speed(105)])
    assert result['onset'] == 0
    later, = markings.attach([_staff()], {0: [bar]}, [_speed(146)])
    assert later['onset'] == 2


def test_opening_tempo_above_a_silent_upper_voice():
    staff = dict(x0=10, x1=400, rows=[100, 110, 120, 130, 140])
    bars = [dict(notes=[_note(100, 0, voice=2), _note(130, 1, voice=2)]), dict(notes=[_note(200, 0)])]
    tempo = dict(mark='allegro', text='Allᵒ', x=48, y=74, target_x=42)
    results = markings.attach([staff], {0: bars}, [tempo, _speed(72)])
    assert [(r['onset'], r['voice']) for r in results] == [(0, 1), (0, 1)]
    lower, = markings.attach([staff], {0: bars[:1]}, [_speed(72)])
    assert lower['voice'] == 2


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
