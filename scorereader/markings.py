"""Place score directions and note markings on the events that carry them."""
from __future__ import annotations

import re

from .dynamics import _end, _staff

ENGLISH_DIRECTIONS = {
    'broaden': 'Broaden', 'steady-march-like-tempo': 'Steady, march-like tempo',
    'at-the-tempo-of-speech': 'ATTOS',
    'watch-tempo': "Watch tempo - don't rush",
    'dynamic': 'Dynamic', 'dynamic-crisp': 'Dynamic & crisp', 'dynamic-joyful': 'Dynamic & joyful',
    'dynamic-with-life': 'Dynamic, with life', 'dynamic-with-much-life': 'Dynamic, with much life',
    'with-animation': 'With animation', 'with-dignity': 'With dignity', 'with-majesty': 'With Majesty',
    'with-life': 'With life', 'crisp-with-life': 'Crisp, with life', 'crisp': 'Crisp',
    'moving': 'Moving', 'sustained': 'Sustained', 'gentle-then-build': 'gentle, then build',
    'gentle': 'Gentle', 'distinctly': 'Distinctly', 'delicately': 'Delicately',
    'more-quickly': 'More quickly', 'still-slower': 'Still slower', 'fervently': 'Fervently',
    'more-fervently': 'More fervently',
    'with-vigor-rhythm-strongly-marked': 'With vigor; rhythm strongly marked',
    'dont-hurry': "Don't hurry", 'in-a-brisk-4': 'In a brisk 4', 'beat-halves': 'Beat halves',
    'evenly': 'Evenly', 'evenly-with-forward-motion': 'Evenly with forward motion',
    'festively': 'Festively', 'with-energy': 'With energy', 'not-hurriedly': 'Not hurriedly',
    'tranquil': 'Tranquil', 'with-joyful-dignity': 'With joyful dignity',
    'sing-softly-as-though-spoken': 'Sing softly as though spoken',
    'with-awe-and-wonder': 'With awe and wonder', 'with-gentle-joy': 'With gentle joy',
    'serenely': 'Serenely', 'simply': 'Simply', 'stately': 'Stately', 'tenderly': 'Tenderly',
    'with-a-bright-serenity': 'With a bright serenity', 'with-spirit': 'With spirit',
    'intonation': 'Intonation', 'spoken-rhythm': 'Spoken rhythm', 'recitative': 'Recitative',
    'slowly-peacefully': 'Slowly-peacefully', 'not-too-slow-with-motion': 'Not too slow, with motion',
    'gently': 'Gently', 'gently-slower': 'Gently/Slower', 'gently-flowing': 'Gently flowing',
    'calmly': 'Calmly', 'calmly-but-not-too-slowly': 'Calmly, but not too slowly',
    'calmly-flowing': 'Calmly flowing', 'serene-and-spacious': 'Serene and spacious',
    'with-more-movement': 'With more movement', 'chant-like': 'Chant-like',
    'flowing': 'Flowing', 'quietly-flowing': 'Quietly flowing', 'fluidly': 'Fluidly',
    'reverently': 'Reverently', 'with-reverence': 'With reverence', 'majestically': 'Majestically',
    'joyfully': 'Joyfully', 'joyously': 'Joyously', 'lively': 'Lively',
    'with-motion': 'With motion', 'with-stately-motion': 'With stately motion',
    'thoughtfully': 'Thoughtfully', 'flowingly': 'Flowingly', 'very-quietly': 'Very quietly',
    'with-expression': 'With expression', 'freely-and-boldly': 'Freely and boldly',
    'slowly': 'Slowly', 'not-too-slowly': 'Not too slowly', 'not-fast': 'Not fast',
    'not-too-slow': 'Not too slow', 'broader': 'Broader', 'slow-on-last': 'Slow on last',
    'quicker': 'Quicker', 'a-little-faster': 'A little faster', 'a-bit-faster': 'A bit faster',
    'stay-fast': 'Stay fast',
    'fast': 'Fast', 'very-fast': 'Very fast', 'faster': 'Faster', 'not-too-fast': 'Not too fast',
    'slow': 'Slow', 'very-slow': 'Very slow', 'slower': 'Slower', 'slightly-slower': 'Slightly slower',
    'a-little-slower': 'A little slower', 'more-slowly': 'More slowly', 'rather-slowly': 'Rather slowly',
    'very-slowly': 'Very slowly', 'not-slowly': 'Not slowly', 'moderately-slow': 'Moderately slow',
    'a-little-quicker': 'A little quicker', 'quicker-in-unison': 'Quicker, in unison',
    'moderately': 'Moderately', 'not-quickly': 'Not quickly',
    'quietly-rhythmically': 'Quietly; rhythmically', 'slowly-with-devotion': 'Slowly with devotion',
    'quickly': 'Quickly', 'quietly': 'Quietly', 'brightly': 'Brightly', 'briskly': 'Briskly',
    'very-gently': 'Very gently', 'smooth': 'Smooth', 'smoothly': 'Smoothly', 'more-lively': 'More lively',
    'with-joy': 'With joy', 'more-majestic': 'More majestic', 'sung-freely': 'Sung freely',
    'sing-slowly': 'Sing slowly', 'sing-slowly-twice': 'Sing slowly, twice',
    'slowly-and-reverently': 'Slowly and reverently',
    'slowly-and-quietly-reverently': 'Slowly and quietly (reverently)',
    'slowly-solemnly-with-reverence': 'Slowly, solemnly, with reverence',
    'slowly-solemnly-with-great-reverence': 'Slowly, solemnly, with great reverence',
    'not-too-fast-smoothly': 'Not too fast; smoothly',
    'jubilantly-twice-as-fast': 'Jubilantly - twice as fast',
    'very-slowly-continuously-flowing': 'Very slowly, continuously flowing',
    'may-be-sung-slightly-faster': 'May be sung slightly faster',
    'may-be-sung-somewhat-faster': 'May be sung somewhat faster',
    'broad-and-majestic': 'Broad and majestic', 'sung-slowly': 'Sung slowly',
    'quickly-with-no-ritard': 'Quickly, with no ritard', 'maestoso-slowly': 'Maestoso & slowly',
    'rather-quickly': 'Rather quickly', 'sung-quickly': 'Sung quickly',
    'simply-joyously': 'Simply, joyously', 'sweetly-not-too-fast': 'Sweetly, not too fast',
    'simply-not-too-fast': 'Simply, not too fast', 'gently-joyfully': 'Gently, joyfully',
    'meditatively-moderate-tempo': 'Meditatively - moderate tempo',
    'meditatively-joyfully': 'Meditatively, joyfully', 'gently-not-too-fast': 'Gently, not too fast',
    'joyously-but-not-too-fast': 'Joyously, but not too fast', 'gently-and-evenly': 'Gently and evenly',
    'calmly-and-unhurriedly': 'Calmly and unhurriedly', 'slowly-and-softly': 'Slowly and softly',
    'quietly-but-with-intensity': 'Quietly, but with intensity',
    'majestic': 'Majestic', 'joyous': 'Joyous', 'brisk-quarters': 'Brisk quarters',
    'brisk-rhythmic': 'Brisk, rhythmic',
    'with-joyful-vigor': 'With joyful vigor', 'with-majesty-not-too-fast': 'With Majesty; not too fast',
    'allegretto-gently-and-not-too-fast': 'Allegretto; gently and not too fast',
}
BYZANTINE_TEMPOS = {
    'agogi-poli-argi': '𝂚', 'agogi-argoteri': '𝂛', 'agogi-argi': '𝂜',
    'agogi-metria': '𝂝', 'agogi-mesi': '𝂞', 'agogi-gorgi': '𝂟',
    'agogi-gorgoteri': '𝂠', 'agogi-poli-gorgi': '𝂡',
}
BYZANTINE_DIRECTIONS = {**BYZANTINE_TEMPOS, 'fthora-hard-chromatic-pa': '𝃅'}
ENSEMBLE_CUES = {
    'choir': 'Choir', 'clergy': 'Clergy', 'trio': 'Trio', 'people': 'People', 'verse-singers': 'Verse singers',
}
SINGER_CUES = {
    'pitch-cue': 'Pitch cue', 'optional': 'Optional part',
    'solo': 'solo', 'tutti': 'tutti', 'unison': 'Unison', 'echo': '(echo)', 'chanter': 'Chanter',
    'divisi': 'Divisi', 'may-be-hummed': 'May be hummed', 'stagger-breathing': 'Stagger breathing',
}
DIRECTIONS = {
    'read-aloud': 'Read aloud', 'pitch-options': 'Pitch options', 'suggested-tempo': 'suggested tempo',
    **SINGER_CUES, **ENSEMBLE_CUES,
    **BYZANTINE_DIRECTIONS,
    **ENGLISH_DIRECTIONS,
    'alla-marcia': 'Alla Marcia', 'raggiante': 'Raggiante',
    'allegro': 'Allegro', 'andante': 'Andante', 'moderato': 'Moderato',
    'adagio': 'Adagio', 'allegretto': 'Allegretto', 'andantino': 'Andantino',
    'largo': 'Largo', 'larghetto': 'Larghetto', 'lento': 'Lento', 'presto': 'Presto',
    'vivace': 'Vivace', 'maestoso': 'Maestoso', 'ritardando': 'ritardando',
    'accelerando': 'accelerando', 'a-tempo': 'a tempo', 'rallentando': 'rallentando',
    'senza-ritardando': 'senza rit.', 'allargando': 'allargando', 'con-moto': 'con moto',
    'in-tempo': 'in tempo', 'tempo': 'tempo', 'ad-lib': 'ad lib.',
    'ritenuto': 'ritenuto', 'tempo-primo': 'Tempo primo', 'piu-mosso': 'più mosso',
    'meno-mosso': 'meno mosso', 'dolce': 'dolce', 'espressivo': 'espressivo',
    'tenuto-text': 'tenuto', 'no-breath': 'no breath', 'strongly': 'strongly', 'cascading': 'cascading',
    'piu': 'più',
    'agitato': 'agitato', 'poco': 'poco', 'cantabile': 'cantabile', 'marcato': 'marcato', 'legato': 'legato',
    'leggiera-con-moto': 'leggiera con moto', 'leggiero-con-moto': 'leggiero con moto',
    'tranquillo': 'tranquillo', 'sostenuto': 'sostenuto', 'attacca': 'attacca',
    'segno': 'Segno', 'coda': 'Coda', 'fine': 'Fine', 'da-capo': 'D.C.', 'dal-segno': 'D.S.', 'repeat': 'Repeat',
    'refrain': 'Refrain',
    'proceed': 'Proceed', 'section-choice': 'Section choice', 'performance-note': 'Performance note',
    'da-capo-al-fine': 'D.C. al Fine', 'dal-segno-al-fine': 'D.S. al Fine',
    'da-capo-al-coda': 'D.C. al Coda', 'dal-segno-al-coda': 'D.S. al Coda', 'to-coda': 'To Coda',
}
_DIRECTION_MARKS = frozenset(DIRECTIONS) | {'metronome'}
ARTICULATIONS = frozenset({'staccato', 'accent', 'left-angle', 'strong-accent', 'tenuto',
                           'breath-mark', 'breath-mark-upbow', 'caesura'})
ORNAMENTS = frozenset({'trill-mark', 'mordent', 'inverted-mordent', 'turn', 'inverted-turn', 'tremblement',
                       'single-wave'})
ACCIDENTALS = {-2: 'flat-flat', -1: 'flat', 0: 'natural', 1: 'sharp', 2: 'double-sharp'}
ACCIDENTAL_ALTERS = {name: alter for alter, name in ACCIDENTALS.items()}
# The arrow gives a tuning direction. Keep the base pitch if the score gives no interval.
ACCIDENTAL_ALTERS['flat-up'] = -1
ACCIDENTAL_ALTERS['sharp-down'] = 1
NOTE_FIELDS = ('articulations', 'ornaments', 'mark_placement', 'mark_parentheses', 'fermata',
               'fermata_inverted', 'shared_fermata', 'accidental')


_ITALIAN_TEMPOS = frozenset({
    'alla-marcia', 'allegro', 'andante', 'moderato', 'adagio', 'allegretto', 'andantino',
    'largo', 'larghetto', 'lento', 'presto', 'vivace', 'maestoso',
})
_SECTION = re.compile(r'\b(?:verse|stichos|tone|idiomelon|prosomion|glory|both now|psalm|communion hymn)\b', re.I)


def _caption(words: list[dict], direction: dict, space: float) -> float | None:
    """Find a section title or an ison pitch before a tempo on the same line."""
    left, top, _, bottom = direction['box']
    row = (w for w in words if left - 35 * space < w['x0'] < left - 0.1 * space
           and abs((w['bottom'] + w['top']) / 2 - direction['y']) < 1.4 * space)
    title = []
    start = left
    for word in sorted(row, key=lambda w: -w['x0']):
        if not title and left - word['x1'] < 7 * space and re.fullmatch(r'[A-G][#b]?|Un\.', word['text']):
            return word['x0']
        if start - word['x1'] > 4 * space:
            break
        title.append(word)
        start = word['x0']
    # A section title in larger type can include the tempo in parentheses.
    if (_SECTION.search(' '.join(w['text'] for w in reversed(title)))
            or len(title) >= 3 and direction.get('text', '').startswith('(')
            and title[-1]['bottom'] - title[-1]['top'] > 1.15 * (bottom - top)):
        return start
    return None


def align_headings(staves: list[dict], staff_bars: dict[int, list[dict]], directions: list[dict],
                   words: list[dict]) -> None:
    """Align printed tempo headings with the first event of the section."""
    for direction in directions:
        mark = direction['mark']
        if (mark not in _ITALIAN_TEMPOS and mark not in ENGLISH_DIRECTIONS
                or 'box' not in direction or 'staff' not in direction):
            continue
        staff = staves[direction['staff']]
        if direction['y'] >= staff['lines'][0]:
            continue
        gap, left = staff['gap'], staff['x0']
        x = direction.get('target_x', direction['x'])
        # A line at the clef can join the staves. A later barline separates entries.
        edges = [e for e in staff.get('barlines', ()) if e > left + 5 * gap]
        start = _caption(words, direction, gap)
        if start is not None:
            direction['target_x'] = left if start < left + 16 * gap and not any(e < start for e in edges) else start
            continue
        # A pitch cue or beat equation can move the heading to the right of the first syllable.
        limit = 22 if mark in ('sung-slowly', 'with-reverence', 'flowing', 'with-expression', 'with-joy',
                               'fast', 'quicker', 'joyous', 'delicately', 'with-life') else 12
        if x < left + limit * gap and not any(e < x for e in edges):
            direction['target_x'] = left
            continue
        if mark not in ('fast', 'very-fast', 'quickly', 'slowly', 'slower', 'smoothly', 'allegro'):
            continue
        # A heading can cross a barline. Give a forward repeat priority over a nearby single line.
        nearby = [e for e in edges if -7 * gap <= e - x <= 4 * gap]
        repeats = [e for e, kind in staff.get('repeat_edges', ()) if kind == 'repeat_forward'
                   and -11 * gap <= e - x <= 4 * gap]
        if not nearby and not repeats:
            continue
        edge = min(repeats or nearby, key=lambda e: abs(e - x))
        starts = [n['x'] for bar in staff_bars.get(direction['staff'], ())
                  for n in (*bar['notes'], *bar.get('rests', ()))
                  if not n['onset'] and 'x' in n and edge < n['x'] < edge + 8 * gap]
        if starts:
            direction['target_x'] = min(starts)


def _slurred_count(bars: list[dict], symbol: dict) -> float | None:
    """Find the first note of a slurred syllable under a repeat count."""
    left, _, right, _ = symbol['box']
    center = symbol['x']
    if not symbol.get('after_note') or symbol['target_x'] != center:
        return None
    for bar in bars:
        for note in bar['notes']:
            if not note.get('slur_start') or not left <= note.get('x', -1) <= center:
                continue
            if any(end.get('slur_stop') and end.get('voice', 1) == note.get('voice', 1)
                   and end['onset'] == note['onset'] + note['length']
                   and center < end.get('x', -1) <= right for end in bar['notes']):
                return note['x']
    return None


def _section_tempo(staff: dict, bars: list[dict], symbol: dict, space: float) -> float | None:
    """Find the new phrase when a tempo value reaches a double barline."""
    left, _, right, _ = symbol['box']
    edges = [x for x in staff.get('barlines', ()) if right - space <= x <= right + space]
    if len(edges) < 2 or not .2 * space < edges[-1] - edges[0] < space:
        return None
    for before, after in zip(bars, bars[1:]):
        last = max((n['x'] for n in before['notes'] if 'x' in n), default=None)
        first = min((n['x'] for n in after['notes'] if 'x' in n), default=None)
        if last is None or first is None or not last < left < edges[0] < edges[-1] < first:
            continue
        if not any(n['x'] == last and any(text.endswith(('.', '!', '?')) for _, text, _ in n.get('lyrics') or ())
                   for n in before['notes'] if 'x' in n):
            continue
        if any(n.get('x') == first and n['onset'] == 0 for n in after['notes']):
            return first
    return None


def _tempo_start(bar: dict, event: dict, mark: str, first: bool, x: float, space: float) -> dict:
    """Check for a heading above an opening rest or a sustained syllable."""
    notes = bar['notes']
    shared = any(n.get('voice', 1) != event.get('voice', 1) and n['onset'] == event['onset']
                 and n.get('x') == event['x'] for n in notes)
    if (first and (mark == 'metronome' or shared) and x <= event['x']
            and all(n['onset'] >= event['onset'] for n in notes)):
        # The tempo also sets the duration of the rest before the first sung note.
        for rest in bar.get('rests', ()):
            if 'x' in rest and not rest['onset'] and rest['length'] == event['onset']:
                return rest
    for note in notes:
        if note['onset'] or note.get('voice', 1) != 1 or 'x' not in note:
            continue
        # A change from fast to slow can start with the first note of a melisma.
        if (mark == 'slow' and event['onset'] <= 0.5 and note.get('lyrics') and not event.get('lyrics')
                and event.get('voice', 1) == 1 and not event.get('rest')):
            return note
        # A dynamic can move the beat to the right, over a later attack in the lower voice.
        if (mark == 'metronome' and event.get('voice', 1) > 1 and note['length'] > event['onset']
                and 0 < x - note['x'] < 3 * space and any(
                    d.get('onset') == 0 and d.get('placement') == 'above' for d in bar.get('dynamics', ()))):
            return note
        # A slur can move the tempo heading to the end of the first melisma.
        if (first and event['onset'] <= 1 and note.get('lyrics') and not event.get('lyrics')
                and any(n.get('voice', 1) > 1 and not n['onset'] and n['length'] > event['onset'] for n in notes)
                and not any(n.get('lyrics') and 0 < n['onset'] <= event['onset'] for n in notes)):
            return note
    return event


def _target(bars: list[dict], symbol: dict, side: str, space: float, *,
            scanned: bool = False) -> tuple[int, dict] | None:
    mark = symbol['mark']
    x = symbol.get('target_x', symbol['x'])
    after = (symbol.get('after_note') or mark in ('breath-mark', 'caesura', 'fine', 'to-coda')
             or mark.startswith(('da-capo', 'dal-segno')))
    allow_rest = ((mark in _DIRECTION_MARKS and mark not in SINGER_CUES)
                  or mark in ('fermata', 'caesura', 'breath-mark'))
    candidates = []
    preferred = 1 if side == 'above' else 2
    printed_pause = not scanned and mark in ('breath-mark', 'caesura') and 'target_x' not in symbol
    # A typesetter can center a comma over the first syllable of the next phrase.
    after_limit = -0.2 if printed_pause else 0.45
    if printed_pause and mark == 'caesura':
        # A rest can separate the final sung note from the slashes, even across a barline.
        allow_rest = not any(n.get('x', x) < x + after_limit * space and n['length'] > 0
                             for bar in bars for n in bar['notes'] if not n.get('rest'))
    # An accent can sit over the start of a slur, to the right of the first notehead.
    reach = 2.5 if mark in ('accent', 'strong-accent') else 2.2
    for bi, bar in enumerate(bars):
        events = list(bar['notes'])
        if allow_rest:
            events.extend(bar.get('rests', ()))
        if mark == 'fermata':
            # A grace note can have its own hold close to a hold on the main note.
            for grace in bar.get('graces', ()):
                if 'x' in grace and abs(grace['x'] - x) < 0.6 * space:
                    dx = abs(grace['x'] - x) / space
                    voice = grace.get('voice', 1)
                    candidates.append(((False, round(dx, 2), voice != preferred, voice, -grace.get('midi', 0)), bi, grace))
        for event in events:
            if 'x' not in event or event['length'] <= 0 or (event.get('rest') and not allow_rest):
                continue
            dx = (event['x'] - x) / space
            if symbol.get('before_note') and dx < 0:
                continue
            if mark not in _DIRECTION_MARKS and not after and abs(dx) > reach:
                continue
            # A pause can follow a long note at the end of a system. Its nearest note can be in the next bar.
            follows = after and dx > after_limit
            voice = int(event.get('voice', 1))
            rank = (follows, round(abs(dx), 2), voice != preferred, voice, -event.get('midi', 0))
            candidates.append((rank, bi, event))
    if candidates:
        if symbol.get('metric_change'):
            # A choir can share one large time signature. An individual staff can lack the meter.
            starts = [c for c in candidates if c[2]['onset'] == 0 and -space <= c[2]['x'] - x <= 12 * space]
            if starts:
                candidates = starts
        _, bi, event = min(candidates, key=lambda c: c[0])
        if (scanned and mark == 'slow' and side == 'above' and 'box' in symbol and x < symbol['x']
                and event['x'] < symbol['box'][0] and not event.get('rest')):
            # A chant can change tempo on the first step away from a repeated pitch.
            left, _, right, _ = symbol['box']
            phrase = sorted((n for n in bars[bi]['notes'] if 'x' in n and n['x'] <= right
                             and n.get('voice', 1) == event.get('voice', 1)), key=lambda n: n['x'])
            if (len(phrase) >= 4 and phrase[-2] is event and left < phrase[-1]['x'] < right
                    and all('midi' in n and not n.get('rest') for n in phrase[-4:])
                    and all(n['midi'] == event['midi'] for n in phrase[-4:-2])
                    and abs(phrase[-1]['midi'] - event['midi']) in (1, 2)
                    and event['onset'] + event['length'] == phrase[-1]['onset']):
                event = phrase[-1]
        if (not scanned and side == 'above' and event['onset']
                and (mark in _ITALIAN_TEMPOS or mark in ('metronome', 'slow'))):
            event = _tempo_start(bars[bi], event, mark, bi == 0, x, space)
        if not scanned and mark == 'slow' and x < symbol['x'] and any(
                text.endswith((',', '.', '!', '?')) for _, text, _ in event.get('lyrics') or ()):
            # A short tempo over the space after a comma can start the next phrase.
            following = [e for _, i, e in candidates if i == bi and e['onset'] > event['onset']
                         and e.get('lyrics') and abs(e['x'] - symbol['x']) < abs(event['x'] - symbol['x'])]
            if following:
                event = min(following, key=lambda e: e['onset'])
        if mark == 'cascading':
            # A held upper note can share the first beat of a descending passage in the lower voice.
            notes = bars[bi]['notes']
            for start in notes:
                if start['onset'] != event['onset'] or start.get('midi') is None:
                    continue
                if any(n.get('voice', 1) == start.get('voice', 1) and n['onset'] == start['onset'] + start['length']
                       and n.get('midi') is not None and n['midi'] < start['midi'] for n in notes):
                    return bi, start
        if mark in ('no-breath', 'tenuto-text', 'legato', 'sostenuto', 'strongly', 'unison', 'divisi'):
            # Two heads at one onset can sit on opposite sides of a shared stem.
            for note in bars[bi]['notes']:
                if (note.get('voice', 1) == preferred and note['onset'] == event['onset']
                        and 'x' in note and abs(note['x'] - event['x']) <= 1.5 * space):
                    return bi, note
        if mark == 'tutti' and event.get('tie_stop'):
            # A soloist can hold a tied note through the rest before the full choir enters.
            entries = [candidate for candidate in candidates if candidate[1] == bi
                       and not candidate[2].get('tie_stop') and candidate[2]['onset'] >= event['onset']
                       and abs(candidate[2]['x'] - x) <= 6 * space]
            if entries:
                _, bi, event = min(entries, key=lambda c: c[0])
        if mark == 'fermata' and any(event is g for g in bars[bi].get('graces', ())):
            return bi, event
        if not scanned and symbol.get('fermata_inverted') and event.get('voice') == 1:
            # The lower voice can rest directly under the upper note.
            for rest in bars[bi].get('rests', ()):
                if (rest.get('voice') == 2 and rest['onset'] == event['onset'] and rest['length'] == event['length']
                        and 'x' in rest and abs(rest['x'] - x) < 0.5 * space):
                    return bi, rest
        if (mark in ('metronome', 'repeat', 'refrain', 'fine', 'to-coda', 'performance-note')
                or mark == 'pitch-cue' and 'target_x' in symbol
                or scanned and mark == 'stagger-breathing'
                or mark in ENGLISH_DIRECTIONS or mark in ENSEMBLE_CUES
                or mark.startswith(('da-capo', 'dal-segno'))
                or mark in _ITALIAN_TEMPOS and (not scanned or side == 'above')
                or not scanned and mark == 'tutti'
                or side == 'above' and mark in _TEMPO_CHANGES
                or mark in ('con-moto', 'tempo-primo', 'in-tempo', 'tempo')):
            # A small shift between heads must not change the voice of a shared direction.
            shared = [e for _, i, e in candidates if i == bi and e['onset'] == event['onset']]
            # A printed upper rest can lack an x coordinate after the reader assigns the voices.
            if (scanned and side == 'above' and not bi and not event['onset'] and x < event['x']
                    and (mark in ENGLISH_DIRECTIONS or mark in _ITALIAN_TEMPOS or mark == 'metronome')
                    and any(r.get('voice') == 1 and not r['onset'] and r['length'] > 0
                            for r in bars[bi].get('rests', ()))):
                return bi, dict(event, voice=1)
            upper_tempo = (not scanned and mark in _ITALIAN_TEMPOS
                           or scanned and side == 'above' and mark in _TEMPO_CHANGES
                           and any(n.get('voice', 1) == 1 for bar in bars for n in bar['notes']))
            if (upper_tempo and len(shared) > 1
                    and all(e.get('voice', 1) == 2 and not e.get('rest') and e['length'] == event['length']
                            for e in shared)):
                # A single chord with down stems can have only voice 2 in the note data.
                return bi, dict(event, voice=1)
            return bi, min(shared, key=lambda e: e.get('voice', 1))
        if mark in ('breath-mark', 'caesura') and not event.get('rest'):
            if symbol.get('shape') == 'upbow':
                # The upper voice can breathe while the lower voice sustains a note.
                for note in bars[bi]['notes']:
                    if (note.get('voice', 1) == preferred and note['onset'] == event['onset']
                            and abs(note.get('x', float('inf')) - event['x']) <= 1.5 * space
                            and note['length'] <= event['length'] and not note.get('rest')):
                        return bi, note
            if printed_pause and event.get('voice', 1) != preferred:
                # Both voices can finish together after different numbers of notes.
                for note in bars[bi]['notes']:
                    if (not note.get('rest') and note.get('voice', 1) == preferred
                            and note['onset'] + note['length'] == event['onset'] + event['length']):
                        return bi, note
            # A small shift between chord heads must not move a pause to the other voice.
            for note in bars[bi]['notes']:
                if (note.get('rest') or note.get('voice', 1) != preferred or 'x' not in note
                        or note['onset'] != event['onset'] or note['length'] != event['length']):
                    continue
                limit = 0.6
                if scanned and mark == 'breath-mark':
                    # A scan can shift one head in a chord. Two whole notes in unison can sit side by side.
                    unison = event['length'] == 4 and event.get('midi') is not None and event['midi'] == note.get('midi')
                    limit = 1.8 if unison else 0.75
                if abs(note['x'] - event['x']) <= limit * space:
                    return bi, note
        if not after and mark not in _DIRECTION_MARKS and not event.get('rest'):
            # Shifted heads in a chord can put the wrong voice closer to a mark.
            for note in bars[bi]['notes']:
                if note.get('rest') or note.get('voice', 1) != preferred or 'x' not in note:
                    continue
                if note['onset'] == event['onset'] and abs(note['x'] - x) <= reach * space:
                    return bi, note
                # A single printed hold can align with the final attack over a sustained note.
                if (mark == 'fermata' and not scanned and not symbol.get('paired_hold')
                        and abs(event['x'] - x) <= 0.35 * space and abs(note['x'] - x) > reach * space):
                    continue
                # The upper voice can hold a whole note over the lower voice's final half note.
                if (mark == 'fermata' and note['onset'] < event['onset']
                        and note['onset'] + note['length'] == event['onset'] + event['length']):
                    return bi, note
        return bi, event
    return None


_TEMPO_CHANGES = frozenset({
    'allargando', 'broaden', 'ritardando', 'rallentando', 'ritenuto', 'accelerando', 'a-tempo', 'slow-on-last',
})


def _paired_fermata(staves, staff_bars, symbols, symbol, i, side, space):
    """If a hold falls between notes, check the other staff for the same beat."""
    j = i + (1 if side == 'above' else -1)
    if not 0 <= j < len(staves) or 'system' not in staves[i] or staves[j].get('system') != staves[i]['system']:
        return None
    target = None
    for other in symbols:
        if other['mark'] != 'fermata' or other is symbol or abs(other['x'] - symbol['x']) > 4 * space:
            continue
        owner = _staff(staves, other)
        if not owner or owner[0] != j or owner[1] == side:
            continue
        pair = _target(staff_bars.get(j, []), other, owner[1], owner[2])
        if not pair or abs(pair[1]['x'] - other['x']) > owner[2]:
            continue
        match = _target(staff_bars[i], dict(symbol, target_x=pair[1]['x']), side, space)
        if (match and match[0] == pair[0] and match[1]['onset'] == pair[1]['onset']
                and abs(match[1]['x'] - pair[1]['x']) <= space):
            if target is not None and (target[0] != match[0] or target[1] is not match[1]):
                return None
            target = match
    return target


def _next_ritardando(staves, staff_bars, i, symbol, space):
    """Check a ritardando at the bottom of a scan strip against the next choir entrance."""
    if i + 2 >= len(staves) or not symbol.get('box') or symbol.get('placement'):
        return None
    current, upper, lower = staves[i:i + 3]
    bottom = current.get('bottom')
    if (bottom is None or 'top' not in upper or 'rows' not in upper
            or current.get('system') == upper.get('system') or upper.get('system') != lower.get('system')
            or upper.get('number') != 0 or not 0 <= bottom - symbol['box'][3] < space
            or upper['top'] <= bottom or abs(current['x0'] - upper['x0']) > space):
        return None
    # Ignore the blank strip that separates the two systems in the cleaned image.
    above = upper['rows'][0] - upper['top'] + bottom - symbol['y']
    if above > symbol['y'] - current['rows'][-1] + space:
        return None
    # A short upbeat leads into a sustained chord on both staves.
    x = symbol['x']
    for high, low in zip(staff_bars.get(i + 1, ()), staff_bars.get(i + 2, ())):
        for note in high['notes']:
            if (note.get('voice', 1) != 1 or note.get('rest') or note['length'] < 1.5 or note['onset'] % 1
                    or 'x' not in note or not 0 < note['x'] - x <= 2.5 * space):
                continue
            if (any(n.get('voice', 1) == 1 and n['length'] == .5 and n['onset'] + .5 == note['onset']
                    and not n.get('rest') and 0 < x - n.get('x', x) < 2 * space for n in high['notes'])
                    and any(n['onset'] == note['onset'] and n['length'] >= 1.5 and not n.get('rest')
                            and 'x' in n and abs(n['x'] - note['x']) < .5 * space for n in low['notes'])):
                return note['x']
    return None


def _change_x(staff: dict, bars: list[dict], symbol: dict, space: float) -> float:
    """Locate a printed tempo change near a phrase or a barline."""
    x = symbol['x']
    left = symbol['target_x']
    if symbol['mark'] == 'broaden' and symbol.get('box'):
        # A long instruction can start above a pickup and extend across the barline.
        start = symbol['box'][0]
        if x - start >= 2 * space and any(abs(n['x'] - start) <= 0.6 * space
                                         for bar in bars for n in bar['notes'] if 'x' in n):
            return start
    if symbol['mark'] == 'a-tempo':
        # A return to tempo can extend over the second syllable after a held note.
        notes = [n for bar in bars for n in bar['notes'] if 'x' in n and n.get('voice', 1) == 1]
        entries = [n['x'] for j, n in enumerate(notes)
                   if abs(n['x'] - left) <= 5 * space and (not j or notes[j - 1]['length'] >= 2)]
        if entries:
            return min(entries, key=lambda nx: abs(nx - x))
        # A centered instruction between two syllables can cover only one beat.
        inside = [n['x'] for n in notes if abs(n['x'] - x) <= x - left + space]
        return inside[0] if len(inside) == 1 and not symbol['text'].startswith('(') else left
    # A change can start over the meter sign or immediately before the next bar.
    for boundary in staff.get('barlines', ()):
        if not -2.25 * space <= x - boundary <= 2 * space:
            continue
        if any(abs(n['x'] - x) <= space for bar in bars for n in bar['notes'] if 'x' in n):
            break
        start = min((n['x'] for bar in bars for n in bar['notes']
                     if not n['onset'] and n.get('x', 0) > boundary), default=None)
        if start is not None and 0 < start - x <= 7 * space:
            return start
    # A long instruction extends to the right of the affected note.
    return x if x - left <= space or symbol['text'].lower().startswith('poco a poco') else left


def _tempo_match(staves: list[dict], staff_bars: dict[int, list[dict]], symbols: list[dict],
                 symbol: dict, index: int, side: str, space: float) -> tuple[int, dict] | None:
    """Use a repeated direction to time a change over a sustained note."""
    staff = staves[index]
    bars = staff_bars.get(index, [])
    x = _change_x(staff, bars, symbol, space)
    column = []
    if staff.get('system') is not None:
        for other in symbols:
            j = other.get('staff')
            if (other['mark'] == symbol['mark'] and isinstance(j, int) and 0 <= j < len(staves)
                    and j != index and staves[j].get('system') == staff['system']
                    and abs(other['x'] - symbol['x']) <= 2 * space):
                column.append(other)
    if column and x == symbol['x']:
        x = (x + sum(m['x'] for m in column)) / (len(column) + 1)
    match = _target(bars, dict(symbol, target_x=x), side, space)
    if not match:
        return None
    bi, event = match
    if event in bars[bi].get('rests', ()):
        entry = min((n for n in bars[bi]['notes'] if 'x' in n and n['x'] > event['x']),
                    key=lambda n: (n['onset'], n.get('voice', 1)), default=None)
        if entry and abs(entry['x'] - symbol['x']) <= abs(event['x'] - symbol['x']) + 0.5 * space:
            event = entry
    # In unmeasured chant a change can cover both notes of one syllable.
    if (len(bars) == 1 and symbol['mark'] == 'ritardando' and not event.get('lyrics')
            and all(n.get('voice', 1) == 1 for n in bars[bi]['notes'])):
        sung = [n for n in bars[bi]['notes'] if 'x' in n and n.get('lyrics')]
        nearby = min(sung, key=lambda n: abs(n['x'] - x), default=None)
        left = symbol['target_x']
        if nearby:
            tied = event.get('tie_stop') and nearby.get('tie_start')
            close = abs(nearby['x'] - x) <= 3 * space or abs(nearby['x'] - left) < abs(event['x'] - left)
            if tied or event['length'] <= 0.5 and close:
                event = nearby
    # A short change halfway between two eighths usually starts on the quarter beat.
    if (symbol['mark'] == 'ritardando' and event['length'] == 0.5
            and event['onset'] % 1 == 0.5 and event['x'] < x):
        for note in bars[bi]['notes']:
            if (note.get('voice', 1) == event.get('voice', 1) and 'x' in note
                    and note['onset'] == event['onset'] + 0.5 and note['length'] == 0.5
                    and 0 < note['x'] - x <= 1.2 * space
                    and abs(note['x'] + event['x'] - 2 * x) <= 0.25 * space):
                event = note
                break
    for other in column:
        sibling = staff_bars.get(other['staff'], [])
        owner = _staff(staves, other)
        if not owner:
            continue
        alt = _target(sibling, dict(other, target_x=x), owner[1], owner[2])
        if alt and alt[0] < len(bars) and abs(alt[1]['x'] - x) + space < abs(event['x'] - x):
            bar, note = alt
            # The direction can start while this staff sustains a longer note.
            voices = [n.get('voice', 1) for n in bars[bar]['notes']
                      if n['onset'] <= note['onset'] < n['onset'] + n['length']]
            if voices:
                bi, event = bar, dict(note, voice=min(voices))
    # For simultaneous entries, the tempo applies to both voices. Keep a separate lower entry.
    if side == 'below' and event.get('voice', 1) != 1:
        event = next((n for n in bars[bi]['notes'] if n.get('voice', 1) == 1
                      and n['onset'] == event['onset'] and not n.get('rest')), event)
    return bi, event


def _scan_heading(staves, staff_bars, symbol, space, i, letters):
    """Find the first attack under an opening tempo that extends over later notes."""
    staff = staves[i]
    bar = staff_bars[i][0]
    notes = [n for n in bar['notes'] if 'x' in n and not n.get('rest')]
    if not notes or bar.get('rests') or any(n.get('rest') for n in bar['notes']):
        return None
    first = min(notes, key=lambda n: n['x'])
    left, _, right, _ = symbol['box']
    if first['onset'] or left <= first['x']:
        return None
    if symbol['mark'] in ('quickly', 'slowly', 'moderately', 'fast', 'slow') and not bar.get('time'):
        # A later system needs a pitch letter beside the tempo and over the first note.
        if i:
            pitch = letters[i][0].get('head', {})
            if (not pitch.get('letter') or abs(pitch['cy'] - symbol['y']) > space
                    or abs(pitch['cx'] - first['x']) > space or pitch['cx'] >= left):
                return None
        # An ison letter can move a chant heading into the gap before the second note.
        if (left <= staff['x0'] + 10 * space and left - first['x'] <= 2.5 * space
                and all(n['x'] > left + space for n in notes if n['onset'])):
            return first['x']
    if not i and symbol['mark'] in _ITALIAN_TEMPOS and bar.get('time') and 'system' in staff:
        # A heading can span the end of the solo measure before the other voices enter.
        edge = min((x for x in staff.get('barlines', ()) if x > first['x']), default=None)
        if edge is not None and left < edge < right:
            parts = [staff_bars[i][0] for i, other in enumerate(staves) if i and staff_bars.get(i)
                     and other.get('system') == staff['system']]
            if parts and all(p['notes'] and all(n.get('rest') for n in p['notes']) for p in parts):
                return first['x']
    return None


def _coda_entry(staves, staff_bars, signs, i, x, space):
    """Use the opening notes of the final ending to place a coda sign between two notes."""
    if (i + 1 >= len(staves) or staves[i].get('system') == staves[i + 1].get('system')
            or staves[i].get('number') != staves[i + 1].get('number')):
        return
    bars, ending = staff_bars.get(i), staff_bars.get(i + 1)
    if not bars or not ending:
        return
    notes = sorted((n for n in bars[-1]['notes'] if not n.get('rest') and 'x' in n), key=lambda n: n['x'])
    start = sorted((n for n in ending[0]['notes'] if not n.get('rest') and 'x' in n), key=lambda n: n['x'])[:3]
    if len(start) < 3 or start[0]['onset'] or not any(
            m['mark'] == 'coda' and m['x'] < start[0]['x'] and (owner := _staff(staves, m)) and owner[0] == i + 1
            for m in signs):
        return
    for j in range(1, len(notes) - 2):
        if not (0.5 * space < x - notes[j - 1]['x'] < 4 * space and 0.5 * space < notes[j]['x'] - x < 4 * space):
            continue
        phrase = notes[j:j + 3]
        if any(n.get('midi') is None or n['voice'] != 1 for n in phrase + start):
            return
        if any(a['onset'] + a['length'] != b['onset'] for line in (phrase, start) for a, b in zip(line, line[1:])):
            return
        if (all(a['midi'] == b['midi'] for a, b in zip(phrase, start))
                and all(a['length'] == b['length'] for a, b in zip(phrase[:2], start))
                and notes[j - 1].get('midi') != start[0]['midi']):
            return notes[j]['x']


def attach(staves: list[dict], staff_bars: dict[int, list[dict]], symbols: list[dict], *,
           ison_letters: dict | None = None) -> list[dict]:
    """Keep the printed location for review and the musical time for export."""
    records = []
    seen = {}
    signs = [m for m in symbols if m['mark'] in ('coda', 'segno') and not m.get('text')]
    for symbol in symbols:
        mark = symbol['mark']
        if mark not in _DIRECTION_MARKS and mark not in ARTICULATIONS and mark not in ORNAMENTS and mark != 'fermata':
            continue
        # A direction or a handwritten breath mark can sit beyond the final barline.
        use_target = mark in ('proceed', 'performance-note', 'refrain') or (mark in ('breath-mark', 'fine') and 'staff' in symbol)
        anchor = dict(symbol, x=symbol['target_x']) if use_target and 'target_x' in symbol else symbol
        owner = _staff(staves, anchor)
        if owner is None:
            continue
        i, side, space = owner
        if mark == 'ritardando' and side == 'below' and 'rows' in staves[i]:
            entry = _next_ritardando(staves, staff_bars, i, symbol, space)
            if entry is not None:
                i, side = i + 1, 'above'
                space = (staves[i]['rows'][-1] - staves[i]['rows'][0]) / 4
                symbol = dict(symbol, staff=i, target_x=entry)
        if mark == 'staccato' and 'rows' in staves[i]:
            # The dot of the italic i can sit just above the OCR box for rit.
            if any(left <= symbol['x'] <= right and top - 0.25 * (bottom - top) <= symbol['y'] <= bottom
                   for item in symbols if item['mark'] == 'ritardando' and 'box' in item
                   for left, top, right, bottom in [item['box']]):
                continue
        if mark in ('coda', 'segno') and symbol.get('text') and any(
                m['mark'] == mark and abs(m['x'] - symbol['x']) <= 8 * space
                and abs(m['y'] - symbol['y']) <= 1.5 * space for m in signs):
            # A caption next to a navigation sign identifies the same destination.
            continue
        bars = staff_bars.get(i, [])
        if mark == 'coda' and 'rows' in staves[i] and 'target_x' not in symbol and not symbol.get('text'):
            entry = _coda_entry(staves, staff_bars, signs, i, symbol['x'], space)
            if entry is not None:
                symbol = dict(symbol, target_x=entry)
        if ((mark in ('repeat', 'attacca', 'proceed') or mark == 'fine' and 'target_x' in symbol
             or mark in ('performance-note', 'refrain') and symbol.get('final_release'))
                and symbol.get('target_x', staves[i]['x1']) >= staves[i]['x1']):
            # The instruction and its dynamic level apply after the last voice releases the note.
            end = _end(bars)
            if end is None:
                continue
            bi, onset, voice = end.bar, end.onset, end.voice
        else:
            if mark == 'metronome' and 'lines' in staves[i] and 'box' in symbol and not symbol.get('opening'):
                # A wide gap after an opening tempo can put the equation above the second note.
                left = symbol['box'][0]
                # A heading directly above the equation sets the time of both instructions.
                heading = next((m for m in symbols if m.get('staff') == i and 'box' in m and 'target_x' in m
                                and (m['mark'] in ENGLISH_DIRECTIONS or m['mark'] in _ITALIAN_TEMPOS)
                                and left <= m['x'] <= symbol['box'][2] and m['box'][3] <= symbol['y']
                                and 0 < symbol['y'] - m['y'] < 3 * space), None)
                if heading:
                    symbol = dict(symbol, target_x=heading['target_x'])
                elif any(m['mark'] in _ITALIAN_TEMPOS and m.get('opening') and m.get('staff') == i
                         and 'box' in m and 0 <= left - m['box'][2] <= 5.5 * space
                         and abs(m['y'] - symbol['y']) <= space for m in symbols):
                    symbol = dict(symbol, target_x=staves[i]['x0'])
                elif side == 'above' and (start := _section_tempo(staves[i], bars, symbol, space)) is not None:
                    symbol = dict(symbol, target_x=start)
            if mark in ENGLISH_DIRECTIONS and 'lines' in staves[i] and 'box' in symbol:
                # A tempo phrase after a beat equation can extend over the second note.
                left = symbol['box'][0]
                beat = next((m for m in symbols if m['mark'] == 'metronome' and m.get('staff') == i
                             and 'box' in m and 0 <= left - m['box'][2] <= 4 * space
                             and abs(symbol['y'] - m['y']) < space), None)
                if beat and not any(beat['x'] < edge < left for edge in staves[i].get('barlines', ())):
                    symbol = dict(symbol, target_x=beat.get('target_x', beat['x']))
            if ((not i or ison_letters and ison_letters.get(i))
                    and side == 'above' and 'rows' in staves[i] and bars and 'box' in symbol
                    and (mark in _ITALIAN_TEMPOS or mark in ENGLISH_DIRECTIONS)
                    and not any(m.get('staff') == i and m['x'] < symbol['box'][0]
                                and (m['mark'] in _ITALIAN_TEMPOS or m['mark'] in ENGLISH_DIRECTIONS
                                     or m['mark'] == 'metronome') for m in symbols)):
                start = _scan_heading(staves, staff_bars, symbol, space, i, ison_letters)
                if start is not None:
                    symbol = dict(symbol, target_x=start)
            if mark == 'repeat' and side == 'above' and 'box' in symbol:
                left, _, right, _ = symbol['box']
                first = min((n['x'] for bar in bars for n in bar['notes'] if 'x' in n), default=None)
                # An ending description beside a Coda caption starts at the same note.
                if symbol.get('text', '').lower() in ('(final ending)', '(alternate ending)', '(last time)'):
                    caption = next((m for m in symbols if m['mark'] == 'coda' and 'box' in m
                                    and m.get('staff') == i and 0 <= left - m['box'][2] <= 4 * space
                                    and abs(m['y'] - symbol['y']) < space), None)
                    if caption:
                        symbol = dict(symbol, target_x=caption.get('target_x', caption['x']))
                # A wide count can cover the first chord and a moving lower voice.
                opening_count = ('rows' in staves[i] and symbol.get('text', '').endswith(':')
                                 and not any(left <= x <= right and kind == 'repeat_backward'
                                             for x, kind in staves[i].get('repeat_edges', ())))
                if (first is not None and symbol.get('after_note') and left <= first <= right
                        and (abs(symbol['target_x'] - first) <= space or opening_count)):
                    # A count above the first sung note can follow a silent measure.
                    symbol = dict(symbol, target_x=first, after_note=False)
                elif 'rows' in staves[i] and (entry := _slurred_count(bars, symbol)) is not None:
                    symbol = dict(symbol, target_x=entry, after_note=False)
                elif (first is not None and first < left - space
                      and symbol.get('text', '').lower() in ('repeat as needed', 'repeat as necessary')):
                    # An instruction over an ending can span the last two notes.
                    symbol = dict(symbol, target_x=symbol['x'])
            if mark == 'fermata' and 'lines' in staves[i]:
                # Separate holds above and below the staff can apply to two different attacks.
                if any(other['mark'] == mark and other is not symbol
                       and abs(other['x'] - symbol['x']) < 0.5 * space
                       and (owner_pair := _staff(staves, other)) and owner_pair[0] == i and owner_pair[1] != side
                       for other in symbols):
                    symbol = dict(symbol, paired_hold=True)
            if mark in _TEMPO_CHANGES and 'rows' in staves[i] and side == 'above' and 'target_x' in symbol:
                # A new time signature can put the previous note closer to the tempo word.
                x = symbol['target_x']
                edges = staves[i].get('barlines', ())
                if any(0 <= x - edge <= 2 * space for edge in edges):
                    end = min((edge for edge in edges if edge > x), default=staves[i]['x1'])
                    starts = [n['x'] for bar in bars if bar.get('time') for n in (*bar['notes'], *bar.get('rests', ()))
                              if not n['onset'] and 'x' in n and x < n['x'] < end and n['x'] - x <= 7 * space]
                    if starts:
                        symbol = dict(symbol, target_x=min(starts))
            if (mark in _TEMPO_CHANGES and 'lines' in staves[i] and symbol.get('text')
                    and not symbol.get('opening') and 'target_x' in symbol):
                match = _tempo_match(staves, staff_bars, symbols, symbol, i, side, space)
            else:
                match = _target(bars, symbol, side, space, scanned='rows' in staves[i])
                if match is None and mark == 'fermata' and 'lines' in staves[i]:
                    match = _paired_fermata(staves, staff_bars, symbols, symbol, i, side, space)
            if (mark in ('breath-mark', 'caesura') and match and 'number' in staves[i]
                    and match[1]['x'] > symbol['x'] + space):
                # A pause printed before the first note follows the last note of the preceding system.
                previous = next((j for j in reversed(range(i)) if staves[j].get('number') == staves[i]['number']
                                 and staves[j].get('system') != staves[i].get('system')), None)
                if previous is not None:
                    prior_bars = staff_bars.get(previous, [])
                    last = _target(prior_bars, dict(symbol, target_x=staves[previous]['x1']), side, space,
                                   scanned='rows' in staves[previous])
                    if last:
                        i, bars, match = previous, prior_bars, last
            if 'staff' not in symbol and mark in ('accent', 'strong-accent', 'staccato', 'tenuto'):
                prior = None
                if match:
                    bi, event = match
                    prior = seen.get((i, bi, event['onset'], event.get('voice', 1), mark))
                # Between systems, the closest staff can lack a note under the symbol.
                # Two rows of accents can also straddle the midpoint between the staves.
                if not match or (prior and abs(prior['y'] - symbol['y']) > space):
                    adjacent = i + (1 if side == 'below' else -1)
                    if 0 <= adjacent < len(staves):
                        nearby = _staff(staves, dict(symbol, staff=adjacent))
                        if nearby and nearby[1] != side:
                            _, other_side, gap = nearby
                            other = staff_bars.get(adjacent, [])
                            alternative = _target(other, symbol, other_side, gap)
                            if alternative and abs(alternative[1]['x'] - symbol['x']) <= gap:
                                i, side, bars, match = adjacent, other_side, other, alternative
            if match is None:
                continue
            bi, event = match
            onset, voice = event['onset'], int(event.get('voice', 1))
            # Inside a staff, a dot or stroke above a low note can lie below the middle line.
            if (mark in ('staccato', 'tenuto', 'accent') and 'rows' in staves[i]
                    and 'target_x' in symbol and 'placement' not in symbol and event.get('place') is not None
                    and not any(n is not event and not n.get('rest') and n['onset'] == onset for n in bars[bi]['notes'])):
                head_y = staves[i]['rows'][2] - event['place'] * space / 2
                if abs(symbol['y'] - head_y) >= 0.5 * space:
                    side = 'above' if symbol['y'] < head_y else 'below'
            # An opening tempo above the clef also sets the duration of a silent upper voice.
            if (voice > 1 and not bi and not onset and not i and side == 'above' and 'rows' in staves[i]
                    and (mark == 'metronome' or mark in _ITALIAN_TEMPOS)
                    and symbol.get('target_x', symbol['x']) < event['x'] - 2 * space
                    and not any(n.get('voice', 1) == 1 for n in bars[0]['notes'])
                    and any(n.get('voice', 1) == 1 for bar in bars[1:] for n in bar['notes'])):
                voice = 1
            # A count before the first note can label an opening repeat barline.
            if symbol.get('after_note') and event['x'] <= symbol['target_x'] + 0.45 * space:
                onset += event['length']
        key = (i, bi, onset, voice, mark)
        if mark == 'fermata' and any(event is g for g in bars[bi].get('graces', ())):
            key += (event['x'],)
        if mark == 'breath-mark':
            # A penciled comma can precede a printed V on the same note.
            key += (symbol.get('shape'),)
        if mark in ('metronome', 'repeat', 'verse-singers', 'performance-note'):
            # A reference mark and its instruction can share an onset.
            key += (symbol.get('text'),)
        if key in seen:
            # Two adjacent breath commas or two stacked dashes can share an onset.
            prior = seen[key]
            pair = ((mark == 'breath-mark' and 0.45 * space <= abs(prior['x'] - symbol['x']) <= 1.4 * space
                     and abs(prior['y'] - symbol['y']) < 0.3 * space)
                    or (mark == 'tenuto' and 0.3 * space <= abs(prior['y'] - symbol['y']) <= 0.8 * space
                        and abs(prior['x'] - symbol['x']) < 0.3 * space))
            if not pair:
                continue
        seen[key] = symbol
        record = dict(mark=mark, staff=i, bar=bi, onset=float(onset), voice=voice, placement=side,
                      x=float(symbol['x']), y=float(symbol['y']))
        if mark in _DIRECTION_MARKS:
            direction = dict(mark=mark, onset=onset, voice=voice, placement=side)
            if 'pass_number' in symbol:
                direction['pass_number'] = record['pass_number'] = symbol['pass_number']
            if 'box' in symbol:
                record['box'] = list(map(float, symbol['box']))
            if symbol.get('text'):
                direction['text'] = record['text'] = symbol['text']
            bars[bi].setdefault('markings', []).append(direction)
        elif mark == 'fermata':
            event['fermata'] = True
            if event.get('rest') or any(event is r for r in bars[bi].get('rests', ())):
                record['rest'] = True
            if symbol.get('fermata_inverted'):
                event['fermata_inverted'] = record['fermata_inverted'] = True
        else:
            field = 'articulations' if mark in ARTICULATIONS else 'ornaments'
            if mark == 'breath-mark' and symbol.get('shape') == 'upbow':
                record['shape'] = 'upbow'
                mark = 'breath-mark-upbow'
            event.setdefault(field, []).append(mark)
            event.setdefault('mark_placement', {})[mark] = side
            if symbol.get('parentheses') and mark in ('breath-mark', 'breath-mark-upbow'):
                record['parentheses'] = True
                event.setdefault('mark_parentheses', []).append(mark)
        records.append(record)
    return sorted(records, key=lambda m: (m['staff'], m['bar'], m['onset']))


def unison_voice(staves: list[dict], staff_bars: dict[int, list[dict]], symbols: list[dict]) -> None:
    """Keep the shared melody in voice one when a unison passage loses its second stem."""
    for cue in symbols:
        if cue['mark'] != 'unison':
            continue
        owner = _staff(staves, cue)
        if owner is None:
            continue
        index, side, space = owner
        bars = staff_bars.get(index, [])
        target = _target(bars, cue, side, space, scanned=True)
        if target is None:
            continue
        number, first = target
        # The two voices must sing the same notes from the cue to the barline.
        notes = [n for n in bars[number]['notes'] if n['onset'] >= first['onset']]
        if not notes or any('midi' not in n or n.get('tie_start') for n in notes):
            continue
        upper, lower = [sorted((n['onset'], n['length'], n['midi']) for n in notes if n.get('voice') == v)
                        for v in (1, 2)]
        if not upper or upper != lower or len(notes) != 2 * len(upper):
            continue
        length = max(n['onset'] + n['length'] for n in notes)
        stop = min((s['x'] for s in symbols if s['mark'] in ('divisi', 'solo') and s['x'] > cue['x']
                    and (_staff(staves, s) or (None,))[0] == index), default=float('inf'))
        for bar in bars[number + 1:]:
            melody = sorted(bar['notes'], key=lambda n: n['onset'])
            if (not melody or bar.get('rests') or bar.get('graces') or melody[0]['onset'] != 0
                    or melody[-1]['onset'] + melody[-1]['length'] != length
                    or any(n.get('voice') != 2 or n.get('rest') or n.get('tie_start') or n.get('tie_stop')
                           or n.get('x', stop) >= stop for n in melody)
                    or any(a['onset'] + a['length'] != b['onset'] for a, b in zip(melody, melody[1:]))):
                break
            for note in melody:
                note['voice'] = 1


def separate_shared_holds(staff_bars: dict, marks: list[dict]) -> None:
    """Keep one sign in the score. Keep the other holds for the individual vocal parts."""
    printed = {(m['staff'], m['bar'], m['voice'], m['onset']) for m in marks
               if m['mark'] == 'fermata' and not m.get('rest')}
    if not printed:
        return
    for staff, bars in staff_bars.items():
        for i, bar in enumerate(bars):
            for n in bar['notes']:
                if not n.get('fermata') or n.get('rest'):
                    continue
                # All pitches of a chord in one voice already share one sign.
                key = staff, i, int(n.get('voice', 1)), float(n['onset'])
                if key not in printed:
                    n['shared_fermata'] = True
                    n['fermata'] = False


def update_notes(note_pairs: list[tuple[dict, dict]]) -> None:
    """Copy late markings to the JSON notes after the reader has built the parts."""
    for event, note in note_pairs:
        if 'voice' in note and 'voice' in event:
            note['voice'] = event['voice']
        for field in NOTE_FIELDS:
            if field in event:
                note[field] = event[field]


def _hold_staff(staves: list[dict], x: float, y: float, side: str) -> int | None:
    """Exclude the white margin if a system cut separates a fermata from its chord."""
    symbol = dict(mark='fermata', x=x, y=y, placement=side)
    owner = _staff(staves, symbol)
    if owner:
        return owner[0]
    for before, after in zip(staves, staves[1:]):
        if 'bottom' not in before or 'top' not in after:
            continue
        gap = after['top'] - before['bottom']
        if gap <= 0:
            continue
        if side == 'below' and after['top'] <= y < after['rows'][0]:
            symbol['y'] = y - gap
        elif side == 'above' and before['rows'][4] < y < before['bottom']:
            symbol['y'] = y + gap
        else:
            continue
        owner = _staff(staves, symbol)
        if owner:
            return owner[0]
    return None


def scan_holds(staves: list[dict], staff_bars: dict, holds: list[dict], staff_holds: dict) -> list[dict]:
    """Keep one printed location per fermata. A single arc can apply to a chord or a rest."""
    from .fermatas import complete_holds

    complete_holds(staves, staff_bars, staff_holds)
    owners = {id(h): i for i, values in staff_holds.items() for h in values}
    records = []
    for hold in holds:
        x = float(hold['x'])
        y = float(hold['top'] + hold['bottom']) / 2
        side = 'above' if hold['dome'] else 'below'
        preferred = 1 if hold['dome'] else 2
        if id(hold) in owners:
            i = owners[id(hold)]
        else:
            i = _hold_staff(staves, x, y, side)
            if i is None:
                continue
        staff = staves[i]
        space = (staff['rows'][4] - staff['rows'][0]) / 4
        candidates = []
        for bi, bar in enumerate(staff_bars.get(i, ())):
            marked = (n for n in bar['notes'] if n.get('fermata') or n.get('rest'))
            for event in (*marked, *bar.get('rests', ())):
                if 'x' not in event or abs(event['x'] - x) > 1.2 * space:
                    continue
                rank = (not event.get('fermata'), event.get('voice', 1) != preferred, abs(event['x'] - x))
                candidates.append((rank, bi, event))
        if candidates:
            _, bi, event = min(candidates, key=lambda c: c[0])
            # A written unison can put the second head outside the search area.
            if (event.get('fermata') and event.get('voice') != preferred and event.get('midi') is not None
                    and event.get('length') == 4):
                unison = [n for n in staff_bars[i][bi]['notes']
                          if n.get('voice') == preferred and n.get('fermata') and n.get('midi') == event['midi']
                          and n['onset'] == event['onset'] and n['length'] == event['length']
                          and abs(n['x'] - x) <= 1.6 * space]
                if len(unison) == 1:
                    event = unison[0]
            event['fermata'] = True
            records.append(dict(mark='fermata', x=x, y=y, staff=i, bar=bi, voice=int(event.get('voice', 1)),
                                onset=float(event['onset']), placement=side))
            if event.get('rest') or any(event is r for r in staff_bars[i][bi].get('rests', ())):
                records[-1]['rest'] = True
            if not hold['dome']:
                event['fermata_inverted'] = records[-1]['fermata_inverted'] = True
    return records
