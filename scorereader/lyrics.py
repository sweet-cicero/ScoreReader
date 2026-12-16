"""Reads the words under the notes of a scan with a list of words. No model is used.

scorereader.letters groups the letters of a hymn by shape, without names. The names are a puzzle that the hymn sets
itself: the same shape is the same letter in every word, and the words of the hymn are words of the list (the words
of other hymns, given by the user). The names under which the page reads most like the words of the list are the
names of the shapes. A letter's height (over the small letters, under the line), its dot and its holes say which
letters a shape can be at all.

Shapes that come once (a broken letter, letters that touch) get their names after that: from the named shape that
they are near, or as a row of named shapes side by side.

The steps: the kind of each glyph (letter, hyphen, comma), the syllables and the words of each row, the names of the
groups, the text of each syllable, and the note that each syllable stands under.
"""
from __future__ import annotations

import collections
import functools
import gzip
import re
from pathlib import Path

import cv2
import numpy as np

from .letters import STRICT, differ, group_glyphs, normal

ASC = set('bdfhklt')    # the small letters that rise over the others
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
TALL = 1.2              # a letter this many x-heights high rises over the small letters (b, d, h, a capital)
DEEP = 0.2              # a letter that reaches this many x-heights under the line goes down (g, j, p, q, y)
HYPHEN = (0.5, 0.15, 0.9)   # a thick hyphen: at most this many x-heights high, at least as wide as high, and it hangs
#                             between this many x-heights over the line and this many
GAP = 0.45              # two letters this many x-heights apart are two syllables
GAP_WIDE = 2.5          # or this many times the usual gap between two letters, where that is more (a typewriter sets
#                         its letters far apart, and most of all a thin one, as an i)
CAPITALS = (0.15, 0.06, 1.5)    # words in capitals only: under this share of the letters rises, under this share goes
#                                 down; the shapes are then compared at this many times the size
TOUCH = 1.9             # a group this many times as wide as the usual letter holds letters that touch
HOLED = {'a': 1, 'b': 1, 'd': 1, 'e': 1, 'g': 1, 'o': 1, 'p': 1, 'q': 1}    # the holes of a small letter
HOLED_TALL = {'a': 1, 'b': 2, 'd': 1, 'o': 1, 'p': 1, 'q': 1, 'r': 1}       # and of a capital
HOLE = -2.0             # a name whose letter has another count of holes than the shape costs this at each place
HOLE_SURE = 0.75        # when this share of the glyphs of the group has one count of holes
HOLE_AREA = 0.012       # a hole is at least this share of a square x-height
WORD = 4.0              # a whole word of the list counts this much more than its runs of three letters
UNNAMED = -4.5          # a letter with no name counts as a rare letter
MISS = -14.0            # the score of a word that is not in the list (the rarest word of the list has about -10)
VOTE = 0.5              # the first names: a group is named while the words vote for a letter with this weight
SHAKE = (6.0, 0.4, 8000, 600000)    # the shaking of the names: its heat at first and at last, the tries for each
#                                     group, and the most tries in all
BEGINS = 6              # more beginnings for the names, each a shake of the best names so far
EACH = 0.05             # each shape more in a row of touching letters costs this share of the ink
SPLIT = 0.5             # a row of shapes names touching letters when it misses under this share of their ink
ALIKE = (0.4, 12)       # a lone shape has the name of a named shape that it differs from by under this share of the
#                         ink and by no piece of this many points
MEND = (1, 2, 3.0)      # a word that is no word of the list is mended when a word of the list fits it but for this
#                         many letters (a word of up to five letters, a longer word), and that word is this many
#                         times as usual as the next one that fits as well
KNOWN = (0.2, 3.0)      # a shape that an earlier hymn named: a group that differs from it by under this share of the ink,
#                         and by no piece of ink, gets up to this much for that name at each place
KNOWN_LOOK = 24         # this many of the nearest known shapes are looked at for a group
KNOWN_SURE = (0.12, 0.05)   # a group has the name of a known shape at once when it differs from it by under this share
#                         of the ink, and from every known shape with another name by this share more (None: off)
SURE = (0.6, 0.8, 3)    # a hymn teaches its shapes when this share of its words are words of the list; a shape, when
#                         this share of the words of four letters or more that hold it are, and it stands in this many
#                         such words and has this many glyphs
DOUBLE = 1.4            # a letter with no name that is this many times as wide as the usual letter can be two letters
UNDER = 3.0             # a syllable stands at most this many staff spaces beside its note
ONE_NOTE = 0.65         # two syllables that the list of words made of one piece of the page (ocr._parted: the piece
#                         as it was read, and nothing else), with one note for the two, between syllables that
#                         have notes of their own, are one syllable where the piece stands under that note as one
#                         syllable does, its middle within this many staff spaces of the note (in the columns of
#                         the head): the page sets 'glo-rious' under two notes. The first form took any two
#                         syllables that the list parted: a letter that the mending added and a syllable of a
#                         longer piece whose note was not read were joined too, and it lost as many syllables as
#                         it gained. The second form asked nothing of the place: where a page prints a word whole
#                         under two notes and one of them is not read, that note stands over its own syllable and
#                         beside the middle of the piece (the fresh set: 2 syllables gained and 7 lost). A piece
#                         that begins under its note, as a held syllable does, is left out with it: a first
#                         syllable of one letter begins under its note too. None: off
TIED_NOT = True         # the words of a column of notes are set under a note that begins there. The second note of
#                         a tie sings no new syllable: where the top note of the column is one, the words are those
#                         of the voice of the staff that strikes its note there ('you' under the alto's whole note,
#                         where the soprano holds hers over the bar line; the count joins a tie, and the syllable
#                         went with its second note). False: under the top note of the column
RECITED = True          # a syllable that has no note of its own is sung on the note before it (a reciting note holds
#                         many syllables, and a note that was not read must not cost its syllable): it is written
#                         after that note's syllable. False: such a syllable is left out
MELISMA_MAX = 6         # maximum continuation columns skipped inside one cross-pitch melisma slur
VERSE_GAP = 2.6         # maximum gap between stacked verses in multiples of max(space, previous band height)
RUBRIC_LABELS = ('chanter:', 'choir:', 'priest:', 'deacon:', 'reader:', 'clergy:')
_DYNAMIC_TOKENS = frozenset({
    'p', 'pp', 'ppp', 'pppp', 'f', 'ff', 'fff', 'ffff', 'mf', 'mp', 'fp', 'sf', 'sfz', 'sfp',
    'rf', 'rfz', 'cresc', 'crescendo', 'decresc', 'decrescendo', 'dim', 'dimin', 'diminuendo',
    'rit', 'ritard', 'ritardando', 'rall', 'rallentando', 'accel', 'accelerando',
    'allarg', 'allargando', 'tempo', 'a', 'e', 'con', 'moto', 'brio', 'molto', 'poco',
    'piu', 'meno', 'legato', 'leggiero', 'possibile', 'staccato', 'tenuto', 'ten',
    'marcato', 'dolce', 'espress', 'espressivo', 'vivace', 'andante', 'andantino',
    'moderato', 'allegro', 'allegretto', 'adagio', 'largo', 'larghetto', 'lento',
    'presto', 'prestissimo', 'grave', 'maestoso', 'cantabile', 'sostenuto', 'sempre',
    'subito', 'simile', 'fine', 'unison', 'solo', 'tutti', 'div', 'divisi', 'unis',
    'tacet', 'attacca', 'da', 'capo', 'dal', 'segno', 'al', 'coda', 'semzanl',
})
_STRICT_MUSICAL = _DYNAMIC_TOKENS - {'a', 'e', 'con', 'al', 'da', 'grave', 'fine', 'ten'}


class Words(collections.Counter):
    """A list of words, {word: how often}, that also knows how its words are parted into syllables: `parts` is
    {the syllables of a word: how often}, for the words that the file writes with hyphens between them. `pairs`
    is {(a word, the word after it): how often}, for a file of plain text."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.parts: collections.Counter = collections.Counter()
        self.pairs: collections.Counter = collections.Counter()


def load_words(path: str | Path) -> Words:
    """The list of words from a text (or .gz text) file: {word: how often}. The file holds plain text (each word counts
    once each time it stands there) or lines of a word and its count. Small letters and the apostrophe count; all
    else parts the words. A word written with hyphens between its syllables ('mer-cy') is the word without them,
    and it teaches how the word is parted (`parts`). Plain text also teaches which words follow each other
    (`pairs`): two words side by side are a pair, but not over an empty line (the end of a hymn) or a count."""
    p = Path(path)
    if p.suffix.lower() == '.gz':
        with gzip.open(p, 'rt', encoding='utf-8') as fh:
            raw_text = fh.read()
    else:
        raw_text = p.read_text(encoding='utf-8')
    counts = Words()
    for block in re.split(r'\n\s*\n', raw_text):
        last = None
        for token in re.findall(r"[A-Za-z'’]+(?:-[A-Za-z'’]+)*|\d+", block):
            if token.isdigit():
                if last:
                    counts[last[0]] += int(token) - 1
                    if len(last[1]) > 1:
                        counts.parts[last[1]] += int(token) - 1
                last = None
                continue
            parts = tuple(part for part in (piece.strip("'") for piece in token.lower().replace('’', "'").split('-')) if part)
            before, last = last, (''.join(parts), parts) if parts else None
            if before and last:
                counts.pairs[(before[0], last[0])] += 1
            if last:
                counts[last[0]] += 1
                if len(parts) > 1:
                    counts.parts[parts] += 1
    return counts


@functools.lru_cache(maxsize=1)
def default_words() -> Words | None:
    """The bundled offline general English + public choral lexicon (scorereader/lexicon.txt.gz), cached."""
    bundled = Path(__file__).with_name('lexicon.txt.gz')
    return load_words(bundled) if bundled.is_file() else None


def kind_of(glyph: dict) -> str:
    """What a glyph is by its size and its place on the line alone: 'letter', 'hyphen', 'line' (the line that
    holds a syllable), 'dot', 'comma', 'high' (an apostrophe) or 'mark' (a stem or a slur that reaches into the
    words)."""
    xh, base = glyph['xh'], glyph['base']
    high, wide = glyph['y1'] - glyph['y0'] + 1, glyph['x1'] - glyph['x0'] + 1
    middle = (glyph['y0'] + glyph['y1']) / 2
    if wide >= 1.5 * high and high <= 0.35 * xh:
        if abs(middle - base) <= 0.3 * xh and wide >= 0.9 * xh:
            return 'line'
        if base - 0.85 * xh <= middle <= base - 0.15 * xh and wide <= 1.5 * xh:
            return 'hyphen'
        return 'line' if middle > base - 0.3 * xh else 'mark'
    if high > 1.9 * xh:
        return 'mark'
    if HYPHEN and high <= HYPHEN[0] * xh and high <= wide <= 1.5 * xh \
            and glyph['y1'] <= base - HYPHEN[1] * xh and glyph['y0'] >= base - HYPHEN[2] * xh:
        return 'hyphen'     # the short thick hyphen of a bold type: no letter is so low and hangs over the line
    if high <= 0.75 * xh and wide <= 0.45 * xh:
        if glyph['y1'] < base - 0.5 * xh:
            return 'high'
        if glyph['y0'] > base - 0.45 * xh:
            return 'dot' if glyph['y1'] <= base + 0.15 * xh else 'comma'
    return 'letter'


def _rise(glyph: dict) -> float:
    return (glyph['base'] - glyph['y0'] + 1) / glyph['xh']


def _fall(glyph: dict) -> float:
    return (glyph['y1'] - glyph['base']) / glyph['xh']


def shape_class(glyphs: list[dict]) -> set[str]:
    """The letters that a group can be, by how most of its glyphs rise over the small letters and go down under
    the line, and by a dot. (A capital is written here as its small letter: a group has one name.)"""
    if np.median([_fall(glyph) for glyph in glyphs]) >= DEEP:
        return set('gjpqy')
    if np.median([glyph['parts'] for glyph in glyphs]) >= 2:
        return set('ij')
    if np.median([_rise(glyph) for glyph in glyphs]) >= TALL:
        return set(LETTERS)         # b, d, f, h, k, l, t, or any capital
    return set('acemnorsuvwxz')


def holes_of(glyph: dict) -> int:
    """The count of holes of a glyph: the white that its ink closes in."""
    white = np.pad(~glyph['mask'], 1, constant_values=True).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    least = max(2, HOLE_AREA * glyph['xh'] ** 2)
    return sum(1 for label in range(1, count) if label != labels[0, 0] and stats[label][4] >= least)


def hole_bias(glyphs: list[dict], capitals: bool) -> dict[str, float]:
    """What each name costs a group by its holes: {letter: cost}. An o has a hole and a c has none; a thick copy
    fills a hole and a thin one opens it, so the holes cost a little and forbid nothing, and they count only when
    the glyphs of the group agree."""
    counts = collections.Counter(min(2, holes_of(glyph)) for glyph in glyphs)
    holes, share = counts.most_common(1)[0]
    if len(glyphs) < 2 or share < HOLE_SURE * len(glyphs):
        return {}
    tall = np.median([_rise(glyph) for glyph in glyphs]) >= TALL
    bias = {}
    for letter in LETTERS:
        allowed = set()
        if capitals or tall:
            allowed.add(HOLED_TALL.get(letter, 0))
        if not capitals and (not tall or letter in ASC or letter == 'i'):
            allowed.add(HOLED.get(letter, 0))
        if not capitals and letter == 'g':
            allowed.add(2)
        if holes not in allowed:
            bias[letter] = HOLE
    return bias


def syllables_of(glyphs: list[dict]) -> list[dict]:
    """The glyphs of each row as syllables, in the order of the rows and from the left: {'band', 'glyphs', 'join'
    (a hyphen follows: the word goes on)} each. A gap or a hyphen ends a syllable."""
    found = []
    rows = [sorted((glyph for glyph in glyphs if glyph['band'] == band), key=lambda glyph: glyph['x0'])
            for band in sorted({glyph['band'] for glyph in glyphs})]
    # Most letters stand beside a letter of their own syllable: the usual gap of the hymn is a gap inside a syllable.
    gaps = [(glyph['x0'] - before['x1']) / glyph['xh'] for row in rows for before, glyph in zip(row, row[1:])
            if before['kind'] == 'letter' and glyph['kind'] == 'letter']
    apart = max(GAP, GAP_WIDE * float(np.median(gaps))) if gaps else GAP
    for row in rows:
        band = row[0]['band']
        now = None
        for index, glyph in enumerate(row):
            kind = glyph['kind']
            gap = glyph['x0'] - row[index - 1]['x1'] if index else 99
            if kind == 'hyphen':
                if now is not None:
                    now['join'] = True
                    found.append(now)
                    now = None
                elif found and found[-1]['band'] == band:
                    found[-1]['join'] = True
                continue
            if kind in ('line', 'mark'):
                if now is not None:
                    found.append(now)
                    now = None
                continue
            if now is not None and gap > apart * glyph['xh'] and kind == 'letter':
                found.append(now)
                now = None
            if now is None:
                if kind != 'letter':
                    continue        # a comma with no word before it
                now = {'band': band, 'glyphs': [], 'join': False}
            now['glyphs'].append(glyph)
        if now is not None:
            found.append(now)
    return found


def words_of(syllables: list[dict]) -> list[list[dict]]:
    """Whole words: the syllables that hyphens join, within a row (a word cut at the end of a row is left out)."""
    words, now = [], []
    for index, syllable in enumerate(syllables):
        now.append(syllable)
        last = index + 1 == len(syllables) or syllables[index + 1]['band'] != syllable['band']
        if not syllable['join']:
            words.append(now)
            now = []
        elif last:
            now = []
    return words


def _codes(words: list[list[dict]]) -> list[list]:
    """Each word as its signs: the number of the group for a letter, and the apostrophe as itself."""
    codes = []
    for word in words:
        code = [glyph['group'] if glyph['kind'] == 'letter' else "'" for syllable in word for glyph in syllable['glyphs']
                if glyph['kind'] in ('letter', 'high')]
        while code and code[-1] == "'":
            code.pop()
        codes.append(code)
    return codes


def name_groups(words: list[list[dict]], classes: dict[int, set[str]], lex: collections.Counter,
                bias: dict[int, dict[str, float]] | None = None) -> tuple[dict[int, str], dict[str, float]]:
    """Names the groups of shapes: {group: letter}, and the score of each word of the list.

    First the words vote: a word of the page can be each word of the list in which the same shape is the same
    letter, and the group that the words agree on best is named, and so on. Then the names are tried against the
    whole page: a word of the list counts, and so does every run of three letters that the words of the list often
    have (so a piece of a word counts too). The names are shaken, much at first and then less and less, so that
    three or four names that are wrong together can come right together; the best names of several beginnings
    stay. The shakes are the same each time: a page reads the same each time."""
    bias = bias or {}
    total = sum(lex.values())
    logp = {word: float(np.log((count + 0.5) / total)) for word, count in lex.items()}
    by_length = collections.defaultdict(list)
    counts3, counts2 = collections.Counter(), collections.Counter()
    for word, count in lex.items():
        by_length[len(word)].append((word, count))
        padded = '^^' + word + '$'
        for at in range(2, len(padded)):
            counts3[padded[at - 2:at + 1]] += count
            counts2[padded[at - 2:at]] += count
    memo: dict[str, float] = {}

    def threes(text: str) -> float:
        """How usual the runs of three letters of a word are in the words of the list (a log share for each letter)."""
        if text not in memo:
            padded = '^^' + text + '$'
            memo[text] = sum(float(np.log((counts3[padded[at - 2:at + 1]] + 0.05) / (counts2[padded[at - 2:at]] + 0.05 * 28)))
                             for at in range(2, len(padded)))
        return memo[text]

    codes = [code for code in _codes(words) if code and all(sign == "'" or sign in classes for sign in code)]
    named: dict[int, str] = {}

    def candidates(code: list) -> list[tuple[str, int]]:
        found = []
        for word, count in by_length.get(len(code), []):
            seen = {}
            for group, letter in zip(code, word):
                if group == "'":
                    if letter != "'":
                        break
                    continue
                if letter == "'" or named.get(group, letter) != letter or seen.setdefault(group, letter) != letter:
                    break
                if group not in named and letter not in classes[group]:
                    break
            else:
                found.append((word, count))
        return found

    while True:
        votes = collections.defaultdict(collections.Counter)
        for code in codes:
            if all(group == "'" or group in named for group in code):
                continue
            found = candidates(code)
            if not found:
                continue
            all_counts = sum(count for _, count in found)
            weight = 1.0 / (1 + sum(1 for group in set(code) if group != "'" and group not in named)) ** 0.5
            for word, count in found:
                for group, letter in set(zip(code, word)):
                    if group != "'" and group not in named:
                        votes[group][letter] += weight * count / all_counts
        best = None
        for group, tally in votes.items():
            ranked = tally.most_common(2)
            first = ranked[0][1]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            sure = (first - second) * (first / (first + second))
            if best is None or sure > best[0]:
                best = (sure, group, ranked[0][0], first)
        if best is None or best[3] < VOTE:
            break
        named[best[1]] = best[2]

    holds = collections.defaultdict(list)
    for index, code in enumerate(codes):
        for group in set(code):
            if group != "'":
                holds[group].append(index)
    order = sorted(holds, key=lambda group: -len(holds[group]))
    options = {group: [letter for letter in LETTERS if letter in classes[group]] for group in order}

    def score(index: int) -> float:
        code = codes[index]
        shape = sum(bias[group].get(named[group], 0.0) for group in code if group in bias and group in named)
        if any(group != "'" and group not in named for group in code):
            text = ''.join(group if group == "'" else named.get(group, '?') for group in code)
            return shape + sum(threes(piece) for piece in text.split('?') if piece) + UNNAMED * text.count('?')
        text = ''.join(group if group == "'" else named[group] for group in code)
        return shape + threes(text) + (WORD if text in logp else 0.0)

    def climb() -> float:
        """One name at a time is changed where the page then reads more like the words of the list, and two groups
        change their names with each other, until nothing changes."""
        for _ in range(8):
            changed = False
            for group in order:
                before = named.get(group)
                best_letter, best_score = before, sum(score(index) for index in holds[group])
                for letter in options[group]:
                    if letter == before:
                        continue
                    named[group] = letter
                    now = sum(score(index) for index in holds[group])
                    if now > best_score + 1e-9:
                        best_letter, best_score = letter, now
                if best_letter is None:
                    named.pop(group, None)
                else:
                    named[group] = best_letter
                changed = changed or best_letter != before
            for one in order[:24]:
                for other in order[:24]:
                    if one >= other or one not in named or other not in named or named[one] == named[other]:
                        continue
                    if named[other] not in classes[one] or named[one] not in classes[other]:
                        continue
                    touched = set(holds[one]) | set(holds[other])
                    before = sum(score(index) for index in touched)
                    named[one], named[other] = named[other], named[one]
                    if sum(score(index) for index in touched) > before + 1e-9:
                        changed = True
                    else:
                        named[one], named[other] = named[other], named[one]
            if not changed:
                break
        return sum(score(index) for index in range(len(codes)))

    # A beginning with no word: the commonest shape is the commonest letter that it can be, and so on.
    usual = [letter for letter, _ in collections.Counter(''.join(word * count for word, count in lex.items())).most_common()
             if letter in LETTERS]
    by_rank, free = {}, list(usual)
    for group in order:
        letter = next((letter for letter in free if letter in classes[group]), None)
        if letter:
            by_rank[group] = letter
            free.remove(letter)
            if not free:
                free = list(usual)
    rng = np.random.RandomState(7)

    def shake(start: dict[int, str]) -> None:
        named.clear()
        named.update(start)
        for group in order:
            if group not in named:
                named[group] = by_rank.get(group, options[group][0])
        now = [score(index) for index in range(len(codes))]
        total_now = sum(now)
        best_names, best_at = dict(named), total_now
        steps = min(SHAKE[2] * len(order), SHAKE[3])
        for step in range(steps):
            heat = SHAKE[0] * (SHAKE[1] / SHAKE[0]) ** (step / steps)
            one = order[rng.randint(len(order))]
            if rng.rand() < 0.3:
                other = order[rng.randint(len(order))]
                if named[one] == named[other] or named[other] not in classes[one] or named[one] not in classes[other]:
                    continue
                touched = set(holds[one]) | set(holds[other])
                undo = ((one, named[one]), (other, named[other]))
                named[one], named[other] = named[other], named[one]
            else:
                letter = options[one][rng.randint(len(options[one]))]
                if letter == named[one]:
                    continue
                touched = holds[one]
                undo = ((one, named[one]),)
                named[one] = letter
            new = {index: score(index) for index in touched}
            gain = sum(new.values()) - sum(now[index] for index in touched)
            if gain >= 0 or rng.rand() < np.exp(gain / heat):
                for index, value in new.items():
                    now[index] = value
                total_now += gain
                if total_now > best_at + 1e-9:
                    best_names, best_at = dict(named), total_now
            else:
                for group, letter in undo:
                    named[group] = letter
        named.clear()
        named.update(best_names)

    begins = [dict(named), by_rank]
    best_names, best_total = {}, None
    turn = 0
    while turn < len(begins) and order:
        named.clear()
        named.update(begins[turn])
        if SHAKE and turn == 1:
            shake(best_names)
        total_now = climb()
        if best_total is None or total_now > best_total:
            best_names, best_total = dict(named), total_now
        if turn >= 1 and len(begins) < 2 + BEGINS:
            shaken = dict(best_names)
            for group in order:
                if rng.rand() < 0.25:
                    shaken[group] = options[group][rng.randint(len(options[group]))]
            begins.append(shaken)
        turn += 1
    return best_names, logp


def split_touching(mean: np.ndarray, wide: float, templates: list[tuple], keep: int = 5) -> list[tuple[float, str]]:
    """Letters that touch, read with the hymn's own shapes: the rows of named shapes, side by side, that cover the
    ink best. Returns [(the share of the ink that the row misses, its text)], the best first."""
    ink = float(mean.sum())
    width = int(min(mean.shape[1], round(wide) + 1))
    if ink <= 0 or not templates:
        return []
    best = {0: [(0.0, '')]}
    for x in range(width):
        for cost, text in best.get(x, []):
            for letter, shape, w in templates:
                w = int(round(w))
                if w < 3:
                    continue
                for lap in ((0,) if x == 0 else (0, 1, 2)):
                    start = x - lap
                    end = min(start + w, mean.shape[1])
                    if start + w > width + 2 or end <= x:
                        continue
                    window, part = mean[:, start:end], shape[:, :end - start]
                    # Where the shape lies over the letter before it, only its ink that the glyph lacks counts.
                    miss = float(np.abs(window[:, lap:] - part[:, lap:]).sum()) \
                        + float(np.clip(part[:, :lap] - window[:, :lap], 0, None).sum())
                    row = best.setdefault(min(start + w, width), [])
                    if all(other != text + letter for _, other in row):
                        row.append((cost + miss + EACH * ink, text + letter))
                        row.sort()
                        del row[keep:]
    ends = sorted((cost + float(mean[:, x:width].sum()), text) for x, row in best.items() if x >= width - 3
                  for cost, text in row if len(text) >= 2)
    found = []
    for cost, text in ends:
        if all(text != other for _, other in found):
            found.append((cost / ink - EACH * len(text), text))
    return found[:keep]


def name_rest(groups: list[dict], members: dict[int, list[dict]], named: dict[int, str], classes: dict[int, set[str]],
              score) -> dict[int, str]:
    """The names of the groups that the words did not name: {group: text}. A lone shape can have the name of a
    named shape that it is near; letters that touch are a row of the hymn's own shapes. Of the names that the
    shapes allow, the one that makes the most words of the list stays."""
    templates = [(named[group], groups[group]['mean'], groups[group]['wide']) for group in named if len(members[group]) >= 2]
    more: dict[int, str] = {}
    for group in sorted(members, key=lambda group: -len(members[group])):
        if group in named:
            continue
        mean, wide = groups[group]['mean'], groups[group]['wide']
        options = []
        if group in classes:
            for letter, shape, w in templates:
                if abs(w - wide) > 0.25 * max(w, wide) + 1:
                    continue
                share, lacks = differ(shape, mean)
                if share < ALIKE[0] and lacks < ALIKE[1]:
                    options.append((share, letter))
            options = sorted(options)[:4]
        if not options:
            options = [(cost, text) for cost, text in split_touching(mean, wide, templates) if cost < SPLIT]
        if not options:
            continue
        tried = {}
        for cost, text in options:
            if text not in tried:
                tried[text] = score(group, text, more) - 8.0 * cost
        more[group] = max(tried, key=tried.get)
    return more


def _fit(plain: str, double: list[bool], other: str, most: int) -> tuple[int, list[str]] | None:
    """How a word of the list fits a word of the page: (how many named letters are wrong, the letters of the word
    of the list for each sign of the page), or None when more than `most` are wrong. A letter with no name fits
    every letter, and a wide one fits two (letters that touch, as Th)."""
    best: list = [None]

    def walk(at: int, into: int, wrong: int, parts: list[str]) -> None:
        if wrong > most or (best[0] is not None and wrong >= best[0][0]):
            return
        if at == len(plain):
            if into == len(other):
                best[0] = (wrong, list(parts))
            return
        if into >= len(other) or len(other) - into < len(plain) - at:
            return
        sign, letter = plain[at], other[into]
        if sign == '?':
            if letter != "'":
                walk(at + 1, into + 1, wrong, parts + [letter])
                if double[at] and into + 1 < len(other) and other[into + 1] != "'":
                    walk(at + 1, into + 2, wrong, parts + [other[into:into + 2]])
        elif sign == letter:
            walk(at + 1, into + 1, wrong, parts + [letter])
        elif "'" not in (sign, letter):
            walk(at + 1, into + 1, wrong + 1, parts + [letter])

    walk(0, 0, 0, [])
    return best[0]


def mend_words(words: list[list[dict]], lex: collections.Counter) -> int:
    """Mends the words of the page that are no words of the list: a word that one word of the list fits, but for
    a letter or two (a letter with no name fits every letter, and a wide one fits two), becomes that word. The
    mend must be clear: the word of the list is much more usual than the next one that fits as well. Returns how
    many words were mended."""
    by_length = collections.defaultdict(list)
    for word, count in lex.items():
        by_length[len(word)].append((word, count))
    mended = 0
    for word in words:
        places = [(syllable, at) for syllable in word for at, sign in enumerate(syllable['text']) if sign.isalpha() or sign in "?'"]
        while places and places[-1][0]['text'][places[-1][1]] == "'":
            places.pop()
        plain = ''.join(syllable['text'][at] for syllable, at in places).lower()
        unnamed = plain.count('?')
        if not plain or (not unnamed and plain in lex) or 2 * unnamed > len(plain):
            continue
        double = [at in syllable.get('double', ()) for syllable, at in places]
        most = MEND[0] if len(plain) <= 5 else MEND[1]
        fits = []
        for length in range(len(plain), len(plain) + min(2, sum(double)) + 1):
            for other, count in by_length.get(length, []):
                fit = _fit(plain, double, other, most)
                if fit is not None:
                    fits.append((fit[0], -count, other, fit[1]))
        if not fits:
            continue
        fits.sort()
        wrong, count, _, parts = fits[0]
        if len(fits) > 1 and fits[1][0] == wrong and -count < MEND[2] * -fits[1][1]:
            continue
        for (syllable, at), sign, part in reversed(list(zip(places, plain, parts))):
            if sign != part:
                text = syllable['text']
                syllable['text'] = text[:at] + (part.upper() if text[at].isupper() else part) + text[at + 1:]
        mended += 1
    return mended


SHAPE_KEYS = ('wide', 'size', 'glyphs', 'words', 'right', 'hymn')


def load_shapes(path: str | Path) -> list[dict]:
    """The shapes that earlier hymns named, from the file that save_shapes() wrote (see named_shapes()). An empty
    list when there is no such file."""
    path = Path(path)
    if not path.exists():
        return []
    with np.load(path, allow_pickle=False) as held:
        return [dict({key: float(held[key][at]) for key in SHAPE_KEYS}, letter=str(held['letters'][at]),
                     source=str(held['sources'][at]), mean=held['means'][at].astype(np.float32) / 255.0)
                for at in range(len(held['letters']))]


def save_shapes(path: str | Path, shapes: list[dict]) -> None:
    """Writes the named shapes to a file (NumPy's own format: the letters, their shapes on the canvas as pictures,
    the hymn that each came from, and the numbers of named_shapes())."""
    with open(path, 'wb') as file:      # (NumPy adds '.npz' to a name, but not to an open file)
        np.savez_compressed(file, letters=np.array([shape['letter'] for shape in shapes]),
                            means=np.array([np.clip(shape['mean'] * 255.0, 0, 255) for shape in shapes]).astype(np.uint8),
                            sources=np.array([shape['source'] for shape in shapes]),
                            **{key: np.array([shape[key] for shape in shapes], np.float32) for key in SHAPE_KEYS})


def _coarse(mean: np.ndarray) -> np.ndarray:
    """A shape at a quarter of its size, for a first fast look."""
    rows, columns = mean.shape[0] // 4, mean.shape[1] // 4
    return mean[:rows * 4, :columns * 4].reshape(rows, 4, columns, 4).mean(axis=(1, 3)).ravel()


def known_bias(groups: list[dict], wanted, shapes: list[dict], size: float) -> tuple[dict, dict]:
    """What the shapes that earlier hymns named say about the groups of this hymn: ({group: {letter: gain}},
    {group: letter} for the groups whose shape is known for sure). The scores of one choir come from few hands and
    few types, so a shape that one hymn has named can name the same shape in the next hymn, where the text is too
    short for the puzzle alone, or the letter too rare (a capital stands once or twice in a hymn)."""
    held = [shape for shape in shapes if shape['size'] == size and shape['hymn'] >= SURE[0]
            and shape['glyphs'] >= SURE[2] and shape['words'] >= SURE[2] and shape['right'] >= SURE[1] * shape['words']]
    if not held:
        return {}, {}
    coarse = np.array([_coarse(shape['mean']) for shape in held])
    widths = np.array([shape['wide'] for shape in held])
    bias: dict[int, dict[str, float]] = {}
    sure: dict[int, str] = {}
    for group in wanted:
        mean, wide = groups[group]['mean'], groups[group]['wide']
        near = np.nonzero(np.abs(widths - wide) <= 0.25 * np.maximum(widths, wide) + 1)[0]
        if not len(near):
            continue
        apart = np.abs(coarse[near] - _coarse(mean)).sum(axis=1)
        gains: dict[str, float] = {}
        best: dict[str, float] = {}
        for at in near[np.argsort(apart)[:KNOWN_LOOK]]:
            share, lacks = differ(held[at]['mean'], mean)
            letter = held[at]['letter'].lower()      # (a capital and its small letter have one name)
            if lacks < STRICT[1]:
                best[letter] = min(best.get(letter, 1.0), share)
            if share < KNOWN[0] and lacks < STRICT[1]:
                gains[letter] = max(gains.get(letter, 0.0), KNOWN[1] * (1.0 - share / KNOWN[0]))
        if gains:
            bias[group] = gains
        if KNOWN_SURE and best:
            first = min(best, key=best.get)
            if best[first] < KNOWN_SURE[0] and all(share >= best[first] + KNOWN_SURE[1] for letter, share in best.items() if letter != first):
                sure[group] = first
    return bias, sure


def named_shapes(groups: list[dict], members: dict[int, list[dict]], named: dict[int, str], words: list[list[dict]],
                 lex: collections.Counter, size: float, source: str = '') -> list[dict]:
    """The shapes that this hymn named, for the hymns after it: {'letter', 'mean', 'wide', 'size' (the size the
    shapes were compared at), 'source' (the hymn), and how sure the name is: 'glyphs' (how many glyphs have the
    shape), 'words' (how many words of four letters or more hold it), 'right' (how many of those are words of the
    list), 'hymn' (the share of the hymn's words of three letters or more that are words of the list)} each.
    A later hymn takes only the sure ones (SURE)."""
    codes = [code for code in _codes(words) if code and all(sign == "'" or sign in named for sign in code)]
    texts = [(code, ''.join(sign if sign == "'" else named[sign] for sign in code)) for code in codes]
    texts = [(code, text) for code, text in texts if len(text) >= 3]
    if not texts:
        return []
    hymn = sum(1 for _, text in texts if text in lex) / len(texts)
    found = []
    for group, letter in named.items():
        if len(letter) != 1 or len(members[group]) < 2:
            continue
        held = [text in lex for code, text in texts if group in code and len(text) >= 4]
        found.append({'letter': letter, 'mean': groups[group]['mean'], 'wide': groups[group]['wide'], 'size': size,
                      'source': source, 'glyphs': len(members[group]), 'words': len(held), 'right': sum(held), 'hymn': hymn})
    return found


def read_words(glyphs: list[dict], lex: collections.Counter, shapes: list[dict] | None = None,
               learned: list[dict] | None = None, source: str = '') -> list[dict]:
    """The syllables of the words of a hymn, from the glyphs of its pages (scorereader.letters.page_glyphs) and a
    list of words: {'band' (the page and the number of the row), 'x0', 'x1', 'text' ('?' for a letter with no
    name), 'join' (a hyphen follows), 'glyphs'} each, in the order of the rows.

    `shapes` are the shapes that earlier hymns named (load_shapes): they help to name the groups of this hymn.
    The shapes that this hymn names are added to the list `learned`, with `source` as their hymn."""
    if not glyphs or not lex:
        return []
    for glyph in glyphs:
        glyph['kind'] = kind_of(glyph)
    letters = [glyph for glyph in glyphs if glyph['kind'] == 'letter']
    if not letters:
        return []
    # Words in capitals only: every letter has one height, and the height says nothing about the letter. A capital
    # is as high as the line, so the shapes are compared at a larger size (an N and an H differ by one stroke).
    tall = sum(1 for glyph in letters if TALL <= _rise(glyph) < 1.7)
    deep = sum(1 for glyph in letters if _fall(glyph) >= DEEP)
    capitals = tall < CAPITALS[0] * len(letters) and deep < CAPITALS[1] * len(letters)
    if capitals and CAPITALS[2] != 1:
        for glyph in glyphs:
            glyph['canvas'], glyph['wide'] = normal(glyph, glyph['base'], glyph['xh'] / CAPITALS[2])
    groups = group_glyphs(glyphs)
    members = collections.defaultdict(list)
    for glyph in letters:
        members[glyph['group']].append(glyph)
    usual = np.median([glyph['wide'] for glyph in letters])
    classes = {group: set(LETTERS) if capitals else shape_class(own) for group, own in members.items()
               if np.median([glyph['wide'] for glyph in own]) <= TOUCH * usual}
    bias = {group: hole_bias(members[group], capitals) for group in classes} if HOLE else {}
    size = float(CAPITALS[2]) if capitals else 1.0
    if shapes and KNOWN:
        gains, sure = known_bias(groups, classes, shapes, size)
        for group, held in gains.items():
            own = bias.setdefault(group, {})
            for letter, gain in held.items():
                if letter in classes[group]:
                    own[letter] = own.get(letter, 0.0) + gain
        for group, letter in sure.items():
            if letter in classes[group]:
                classes[group] = {letter}
    syllables = syllables_of(glyphs)
    words = words_of(syllables)
    named, logp = name_groups(words, classes, lex, bias)
    if learned is not None:
        learned += named_shapes(groups, members, named, words, lex, size, source)
    signs = _codes(words)

    def score(group: int, text: str, more: dict[int, str]) -> float:
        """How well the words that hold the group are words of the list when the group has this name."""
        total = 0.0
        for code in signs:
            if group not in code:
                continue
            names = [sign if sign == "'" else text if sign == group else named.get(sign, more.get(sign)) for sign in code]
            if any(name is None for name in names):
                continue
            total += logp.get(''.join(names), MISS) - MISS
        return total

    named.update(name_rest(groups, members, named, classes, score))
    for syllable in syllables:
        text, double = '', set()
        for glyph in syllable['glyphs']:
            if glyph['kind'] == 'letter':
                letter = named.get(glyph['group'])
                if letter is None:
                    if glyph['wide'] > DOUBLE * usual:
                        double.add(len(text))
                    text += '?'
                elif len(letter) == 1 and _rise(glyph) >= TALL and letter not in ASC and letter not in 'ij':
                    text += letter.upper()
                else:
                    text += letter
            else:
                text += {'dot': '.', 'comma': ',', 'high': "'"}[glyph['kind']]
        syllable['text'], syllable['double'] = text, double
        syllable['x0'], syllable['x1'] = syllable['glyphs'][0]['x0'], syllable['glyphs'][-1]['x1']
    if MEND:
        mend_words(words, lex)
    return syllables


def _melisma_columns(columns: list[list[int]], notes: list[dict],
                     part_notes: list[dict] | None = None) -> list[bool]:
    """Marks continuation columns inside a slur melisma or full-column tie so they do not take new syllables."""
    count = len(columns)
    melisma = [False] * count
    if not count:
        return melisma

    def _flag(idx: int, key: str) -> bool:
        if notes[idx].get(key):
            return True
        if part_notes is not None and idx < len(part_notes) and part_notes[idx].get(key):
            return True
        return False

    def _primary(col: list[int]) -> int:
        top = min(col, key=lambda at: (notes[at]['voice'], -notes[at]['midi']))
        if TIED_NOT and _flag(top, 'tie_stop'):
            struck = [at for at in col if not _flag(at, 'tie_stop')]
            if struck:
                top = min(struck, key=lambda at: (notes[at]['voice'], -notes[at]['midi']))
        return top

    primaries = [_primary(col) for col in columns]
    for j, col in enumerate(columns):
        # A column where every voice holds a tie from a prior note cannot start a new syllable.
        if all(_flag(at, 'tie_stop') for at in col):
            melisma[j] = True
        top = primaries[j]
        voice = notes[top]['voice']
        starts_slur = any(notes[at]['voice'] == voice and _flag(at, 'slur_start') for at in col)
        if not starts_slur:
            continue
        stop_col = None
        limit = min(count - 1, j + MELISMA_MAX)
        for k in range(j + 1, limit + 1):
            if any(notes[at]['voice'] == voice and _flag(at, 'slur_stop') for at in columns[k]):
                stop_col = k
                break
        if stop_col is not None:
            for m in range(j + 1, stop_col + 1):
                melisma[m] = True
        elif count - 1 - j <= 3:
            # Handle a short slur that continues across a system break at the end of a staff.
            for m in range(j + 1, count):
                melisma[m] = True
    return melisma


_CUE_KEYWORDS = frozenset({
    'alternate', 'allernate', 'alt', 'tenor', 'soprano', 'alto', 'bass', 'cantor',
    'solo', 'tutti', 'unison', 'divisi', 'ossia', 'rit', 'rall', 'accel', 'cresc',
    'decresc', 'dim', 'tempo', 'slowly', 'softly', 'loudly', 'repeat', 'coda',
    'fine', 'segno', 'rubato', 'adagio', 'andante', 'allegro', 'largo', 'lento',
    'sostenuto', 'leggiero', 'leggiera', 'espressivo', 'dolce', 'maestoso', 'moderato',
    'priest', 'deacon', 'choir', 'reader',
})
_EDGE_DYNAMICS = frozenset({'p', 'pp', 'ppp', 'pppp', 'f', 'ff', 'fff', 'ffff', 'mf', 'mp', 'fp', 'sf', 'sfz'})
_HEADER_WORDS = frozenset({
    'tone', 'mode', 'refrain', 'verse', 'chant', 'motif', 'greek', 'russian', 'slavonic',
    'byzantine', 'modern', 'ancient', 'troparion', 'kontakion', 'liturgy', 'arr', 'copyright',
})


_SHORT_LYRIC_WORDS = frozenset({
    'a', 'i', 'o', 'to', 'of', 'in', 'on', 'is', 'be', 'we', 'he', 'me', 'us',
    'by', 'as', 'at', 'or', 'my', 'no', 'so', 'up', 'ye', 'do', 'go', 'if', 'it', 'an', 'am',
})
_NON_LYRIC_PHRASES = (
    '©', 'copyright', 'rights reserved', 'all other rights', 'permission is granted',
    'duplicate for', 'department of liturgical', 'www.', 'http://', 'https://',
    'oca.org', 'antiochian.org', 'antiochian orthodox', 'archdiocese of north america',
    'stanthonysmonastery', 'public domain', '.org/', '.com/', 'used by permission',
    'used with permission', 'pronounced:', 'pronunciation guide', 'excerpted from',
    'adapted and arranged by', 'transcribed and arranged by', 'transcribed by',
    'for additional information', 'common variant', 'as sung by', 'orthodoxpsalm',
    'continue to next page',
)


def _alpha_lower(text: str) -> str:
    """Extracts Unicode letters in lowercase (supports Latin, Cyrillic/Slavonic, Greek, and Arabic)."""
    from .scripts import is_lyric_letter  # noqa: PLC0415
    return ''.join(ch for ch in text.lower() if is_lyric_letter(ch))


def _strip_edge_dynamics(row: list[dict], above: bool = False) -> list[dict]:
    """Drops isolated dynamic marks (p, pp, f, ff, mf, mp) clinging to the start or end of a lyric row."""
    from .scripts import is_latin_only  # noqa: PLC0415

    out = list(row)
    while len(out) >= 2 and not out[0].get('join'):
        raw = out[0].get('text', '').strip(".,;:!?'\"()[]")
        alpha = _alpha_lower(raw)
        is_dyn = raw.lower() in _EDGE_DYNAMICS and (len(raw) >= 2 or raw.islower())
        is_above_noise = above and is_latin_only(raw) and 1 <= len(alpha) <= 2 and alpha not in _SHORT_LYRIC_WORDS
        if is_dyn or is_above_noise:
            out.pop(0)
        else:
            break
    while len(out) >= 2 and not out[-2].get('join'):
        raw = out[-1].get('text', '').strip(".,;:!?'\"()[]")
        alpha = _alpha_lower(raw)
        is_dyn = raw.lower() in _EDGE_DYNAMICS and (len(raw) >= 2 or raw.islower())
        is_above_noise = above and is_latin_only(raw) and 1 <= len(alpha) <= 2 and alpha not in _SHORT_LYRIC_WORDS
        if is_dyn or is_above_noise:
            out.pop()
        else:
            break
    return out


def _is_cue_band(band: dict, row: list[dict], next_band: dict | None, next_row: list[dict] | None,
                 staff: dict, space: float) -> bool:
    """Returns True when a band is a non-sung performance/editorial cue (e.g. 'Alternate-Tenor', 'end alt. tenor')."""
    from .scripts import is_latin_only  # noqa: PLC0415

    joined_raw = ''
    for idx_s, s_it in enumerate(row):
        if idx_s > 0:
            joined_raw += '' if row[idx_s - 1].get('join') else ' '
        joined_raw += s_it.get('text', '')
    joined_low = joined_raw.strip().lower()
    if any(p in joined_low for p in _NON_LYRIC_PHRASES):
        return True
    if re.search(r'(?:www\.|[a-z0-9-]+\.(?:org|com|net)\b)', joined_low):
        return True
    if joined_low.startswith('[') and joined_low.endswith(']') \
            and ('...' in joined_low or '. .' in joined_low or '…' in joined_low):
        return True
    toks = [_alpha_lower(s.get('text', '')) for s in row]
    toks = [t for t in toks if t]
    if not toks:
        return True
    # Assemble whole words across hyphens so lyric syllables like 'ex-alt' become 'exalt' (never matching 'alt').
    whole_words: list[str] = []
    cur = ''
    for s in row:
        part = _alpha_lower(s.get('text', ''))
        cur += part
        if not s.get('join'):
            if cur:
                whole_words.append(cur)
            cur = ''
    if cur:
        whole_words.append(cur)
    # Also detect adjacent split 'ten' + 'or' -> 'tenor' and hyphen-joined voice labels ('alternate-tenor').
    joined_pairs = [a + b for a, b in zip(toks, toks[1:])]
    if all(t in _DYNAMIC_TOKENS for t in whole_words) and any(t in _STRICT_MUSICAL for t in whole_words):
        return True
    # Explicit editorial/voice cue words (checked on whole words + unambiguous >=5-char voice keywords + 'ten'+'or').
    voice_whole = {'alternate', 'allernate', 'alt', 'tenor', 'soprano', 'alto', 'bass', 'cantor', 'solo', 'tutti', 'ossia'}
    voice_part = {'alternate', 'allernate', 'tenor', 'soprano', 'cantor', 'ossia'}
    has_voice_cue = (
        any(w in voice_whole for w in whole_words)
        or any(t in voice_part for t in toks)
        or any(p in voice_part for p in joined_pairs)
    )
    if has_voice_cue and (len(toks) <= 10 or sum(len(t) <= 1 for t in toks) >= 2):
        return True
    if any(w in _CUE_KEYWORDS for w in whole_words) and len(whole_words) <= 4 and not any(s.get('join') for s in row):
        return True
    # Garbled partial-width cue snippet sitting directly above a full-width lyric band (e.g. "end alt. tenor" -> "end it tremor").
    if next_band is not None and next_row and is_latin_only(joined_raw):
        gap = float(next_band['top'] - band['bottom'])
        staff_w = max(space, float(staff['x1'] - staff['x0']))
        real_toks = [t for t in toks if len(t) >= 2]
        next_real = [_alpha_lower(s.get('text', '')) for s in next_row]
        next_real = [t for t in next_real if len(t) >= 2]
        max_cue = 5 if 'end' in real_toks else 4
        if 0 <= gap <= 3.0 * space and len(real_toks) <= max_cue and len(next_real) >= max(5, int(1.4 * len(real_toks))):
            span_cur = float(row[-1]['x1'] - row[0]['x0'])
            span_nxt = float(next_row[-1]['x1'] - next_row[0]['x0'])
            has_join = any(s.get('join') for s in row)
            if not has_join and span_cur < 0.45 * staff_w and span_nxt >= 0.48 * staff_w:
                avg_sure = sum(float(s.get('sure', 0.0)) for s in row) / max(1, len(row))
                if avg_sure < 72.0 or 'end' in real_toks:
                    return True
    return False


def _is_stacked_verse(band: dict, prev_band: dict, staves: list[dict], space: float, row: list[dict],
                      prev_row: list[dict] | None = None) -> bool:
    """Returns True when a subsequent word row under a staff belongs to a stacked verse rather than a heading."""
    from .scripts import is_latin_only  # noqa: PLC0415

    prev_h = max(space, float(prev_band['bottom'] - prev_band['top']))
    gap_prev = float(band['top'] - prev_band['bottom'])
    if gap_prev < -0.25 * prev_h:
        return False
    seam_verse = False
    if prev_row is not None and len(prev_row) >= 4 and len(row) >= 4 and 0.0 <= gap_prev <= 6.8 * prev_h:
        sp_p = float(prev_row[-1]['x1'] - prev_row[0]['x0'])
        sp_c = float(row[-1]['x1'] - row[0]['x0'])
        ov_x = min(float(prev_row[-1]['x1']), float(row[-1]['x1'])) - max(float(prev_row[0]['x0']), float(row[0]['x0']))
        if sp_c >= 0.55 * max(1.0, sp_p) and ov_x >= 0.65 * min(max(1.0, sp_p), max(1.0, sp_c)):
            prev_mids = [0.5 * (float(s['x0']) + float(s['x1'])) for s in prev_row]
            aligned = sum(
                1 for s in row
                if any(abs(0.5 * (float(s['x0']) + float(s['x1'])) - pm) <= 1.65 * space for pm in prev_mids)
            )
            non_lat_pair = (
                not is_latin_only(' '.join(s.get('text', '') for s in prev_row))
                or not is_latin_only(' '.join(s.get('text', '') for s in row))
            )
            both_hyph = any(s.get('join') for s in prev_row) and any(s.get('join') for s in row)
            if aligned >= max(4, int(0.60 * len(row))) and (non_lat_pair or both_hyph):
                seam_verse = True
    if not seam_verse:
        if gap_prev > VERSE_GAP * prev_h:
            return False
        below = [st for st in staves if st['rows'][0] > band['bottom']]
        if below:
            gap_next = float(min(st['rows'][0] for st in below) - band['bottom'])
            if gap_prev > 1.5 * space and gap_next < gap_prev:
                return False
    if row and row[0].get('text', '').strip().lower() in RUBRIC_LABELS:
        return False
    toks = [_alpha_lower(s.get('text', '')) for s in row]
    toks = [t for t in toks if t]
    if not toks:
        return False
    if all(t in _DYNAMIC_TOKENS for t in toks) and any(t in _STRICT_MUSICAL for t in toks):
        return False
    if len(toks) <= 4 and not any(s.get('join') for s in row) \
            and toks[-1] in ('p', 'pp', 'ppp', 'f', 'ff', 'fff', 'mf', 'mp', 'fp', 'sfz', 'cresc', 'dim', 'rit') \
            and sum(len(t) <= 1 or t in _STRICT_MUSICAL for t in toks) >= len(toks) - 1:
        return False
    return True


def _align_row_to_columns(row: list[dict], columns: list[list[int]], result: dict, space: float) -> tuple[dict[int, str], dict[int, int], dict[int, int], list[dict]]:
    """Aligns a sorted lyric row to note columns of one staff via minimum-cost monotonic DP."""
    places = [result['notes'][column[0]]['x'] for column in columns]
    work = list(row)
    # Merge a margin verse number ('1.', '2.') onto the first syllable so it does not shift note alignment.
    if len(work) >= 2 and re.match(r'^[1-9]\.?$', work[0]['text'].strip()):
        w0 = min((work[0]['x0'] + work[0]['x1']) / 2, work[0]['x0'] + 1.5 * space)
        w1 = min((work[1]['x0'] + work[1]['x1']) / 2, work[1]['x0'] + 1.5 * space)
        if work[0]['x0'] < places[0] - 0.25 * space and abs(w1 - places[0]) < abs(w0 - places[0]):
            work = [dict(work[1], text=f"{work[0]['text'].strip()} {work[1]['text']}")] + work[2:]
    wants = [min((syllable['x0'] + syllable['x1']) / 2, syllable['x0'] + 1.5 * space) for syllable in work]
    melisma = _melisma_columns(columns, result['notes'], result.get('part_notes'))
    skip = UNDER * space
    cost = np.zeros((len(work) + 1, len(places) + 1))
    cost[1:, 0] = skip * np.arange(1, len(work) + 1)
    for i in range(1, len(work) + 1):
        for j in range(1, len(places) + 1):
            apart = abs(wants[i - 1] - places[j - 1])
            match_cost = (cost[i - 1, j - 1] + apart) if (apart <= skip and not melisma[j - 1]) else np.inf
            cost[i, j] = min(cost[i, j - 1], cost[i - 1, j] + skip, match_cost)
    i, j = len(work), len(places)
    under: dict[int, int] = {}
    while i and j:
        apart = abs(wants[i - 1] - places[j - 1])
        if apart <= skip and not melisma[j - 1] and cost[i, j] == cost[i - 1, j - 1] + apart:
            under[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif cost[i, j] == cost[i, j - 1]:
            j -= 1
        else:
            i -= 1
    if ONE_NOTE:
        for at in range(len(work) - 1, 0, -1):
            if work[at].get('cut') and work[at - 1].get('join') and (at in under) != (at - 1 in under) \
                    and (at == 1 or at - 2 in under) and (at + 1 == len(work) or at + 1 in under):
                note = under.get(at, under.get(at - 1))
                if abs((work[at - 1]['x0'] + work[at]['x1']) / 2 - places[note]) > ONE_NOTE * space:
                    continue
                work[at - 1] = dict(work[at - 1], text=work[at - 1]['text'] + work[at]['text'], x1=work[at]['x1'],
                                    join=work[at]['join'])
                del work[at]
                under = {(index if index < at else index - 1): col for index, col in under.items() if index != at}
                under[at - 1] = note
    texts: dict[int, str] = {}
    first: dict[int, int] = {}
    final: dict[int, int] = {}
    last, before, begun, end_at = None, '', 0, 0
    for at, syllable in enumerate(work):
        text = syllable['text'].strip(".,'")
        if not text:
            continue
        end_at = at
        link = '-' if at and work[at - 1].get('join') else ' '
        if at in under:
            last = under[at]
            texts[last] = (before + link + text) if before else text
            first[last], final[last] = (begun if before else at), at
            before = ''
        elif not RECITED:
            continue
        elif last is None:
            if not before:
                begun = at
            before = (before + link + text) if before else text
        else:
            texts[last] += link + text
            final[last] = at
    if not texts and before and RECITED and columns:
        usable = [col for col in range(len(columns)) if not melisma[col]]
        if usable:
            row_x0, row_x1 = work[begun]['x0'], work[end_at]['x1']
            best_j = min(usable, key=lambda col: (
                0.0 if row_x0 <= places[col] <= row_x1
                else min(abs(places[col] - row_x0), abs(places[col] - row_x1))
            ))
            dist = (0.0 if row_x0 <= places[best_j] <= row_x1
                    else min(abs(places[best_j] - row_x0), abs(places[best_j] - row_x1)))
            limit = (12.0 if any(s.get('join') for s in work) else 8.0) * space
            from .scripts import has_vowel_or_abjad  # noqa: PLC0415
            toks = [_alpha_lower(s.get('text', '')) for s in work]
            toks = [t for t in toks if t]
            has_vowel_word = any(len(t) >= 2 and has_vowel_or_abjad(t) for t in toks)
            is_rubric = bool(work and work[0].get('text', '').strip().lower() in RUBRIC_LABELS)
            is_dyn = bool(toks and all(t in _DYNAMIC_TOKENS for t in toks) and any(t in _STRICT_MUSICAL for t in toks))
            if dist <= limit and has_vowel_word and not is_rubric and not is_dyn:
                texts[best_j] = before
                first[best_j] = begun
                final[best_j] = end_at
    return texts, first, final, work


def set_under(result: dict, syllables: list[dict], page: int = 0) -> int:
    """Attaches syllables of a page under (or above, for polyphonic voice 1) notes in result['notes'] and result['part_notes'].

    Assigns verse 1 to note['lyric'] and note['syllabic'], and attaches all stacked verses
    as (verse, text, syllabic) tuples in note['lyrics']. Skips continuation notes inside
    melisma slurs (slur_start..slur_stop) so they do not steal the next syllable.
    Returns the count of attached lyric entries.
    """
    layers = result.get('layers')
    if not layers or not syllables:
        return 0
    staves, bands, space = layers['staves'], layers['words'], layers['space']
    rows = collections.defaultdict(list)
    for syllable in syllables:
        if syllable['band'][0] == page:
            rows[syllable['band'][1]].append(syllable)
    # A row that goes on another row (the refrain beside the rows of the verses, see words.BESIDE) is one row with it;
    # what the other row's picture showed of its letters, cut in half, goes.
    for number in sorted(rows):
        onto = bands[number].get('with') if number < len(bands) else None
        if onto is not None and onto != number and rows[number]:
            left, right = bands[number]['x0'], bands[number]['x1']
            rows[onto] = [syllable for syllable in rows.get(onto, []) if not left <= (syllable['x0'] + syllable['x1']) / 2 <= right] \
                + rows[number]
            rows[number] = []

    width = (max(st['number'] for st in staves) + 1) if staves else 0
    sorted_nums = [n for n in sorted(rows) if n < len(bands) and rows[n]]

    def _dedup_case_overlap(r_list: list[dict]) -> list[dict]:
        if len(r_list) < 2:
            return r_list
        out_r: list[dict] = []
        for s_cur in r_list:
            if out_r and not out_r[-1].get('join') and not s_cur.get('join'):
                a_prev = _alpha_lower(out_r[-1].get('text', ''))
                a_cur = _alpha_lower(s_cur.get('text', ''))
                if len(a_cur) >= 3 and a_prev == a_cur:
                    t_p = ''.join(c for c in out_r[-1].get('text', '') if c.isalpha())
                    t_c = ''.join(c for c in s_cur.get('text', '') if c.isalpha())
                    if (t_p.isupper() and t_c.islower()) or (t_p.islower() and t_c.isupper()):
                        if float(s_cur['x0']) - float(out_r[-1]['x1']) <= 3.5 * space:
                            if t_c.isupper() and t_p.islower():
                                out_r[-1] = s_cur
                            continue
            out_r.append(s_cur)
        return out_r

    sorted_rows = {n: _dedup_case_overlap(_strip_edge_dynamics(sorted(rows[n], key=lambda s: s['x0']))) for n in sorted_nums}
    sorted_nums = [n for n in sorted_nums if sorted_rows[n]]

    # Pre-build note columns per staff.
    cols_by_staff: dict[int, list[list[int]]] = {}
    for s_idx in range(len(staves)):
        cols: list[list[int]] = []
        for at in sorted((at for at, note in enumerate(result['notes']) if note['staff'] == s_idx),
                         key=lambda at: result['notes'][at]['x']):
            if cols and result['notes'][at]['x'] - result['notes'][cols[-1][0]]['x'] <= 0.75 * space:
                cols[-1].append(at)
            else:
                cols.append([at])
        cols_by_staff[s_idx] = cols

    # Group candidate bands under each staff first so we can detect below-staff occupancy and editorial cues.
    under_map: dict[int, list[int]] = collections.defaultdict(list)
    above_only: list[int] = []
    for n in sorted_nums:
        b = bands[n]
        over = [i for i, st in enumerate(staves) if st['rows'][4] < b['top']]
        if over:
            up_i = max(over, key=lambda i: staves[i]['rows'][4])
            if up_i == len(staves) - 1 and (b['top'] - staves[up_i]['rows'][4]) > 4.5 * space \
                    and len(sorted_rows[n]) >= max(5, 2 * len(cols_by_staff.get(up_i, ()))):
                continue
            under_map[up_i].append(n)
        else:
            above_only.append(n)

    # Identify polyphonic above-staff Voice-1 lyric bands on multi-staff systems (width >= 2, staff['number'] == 0).
    above_for: dict[int, int] = {}
    reassigned: set[int] = set()
    bottom_usually_silent = False
    if width >= 2:
        # Count how many bottom staves (number == width - 1) have close below-staff lyric bands (within 2.5 space).
        bottom_staves = [i for i, st in enumerate(staves) if st['number'] == width - 1]
        bottom_with_close_below = sum(
            1 for bi in bottom_staves
            if any(
                (bands[n]['top'] - staves[bi]['rows'][4]) <= 2.8 * space
                and not any(
                    staves[di]['rows'][0] > bands[n]['bottom']
                    and (staves[di]['rows'][0] - bands[n]['bottom']) < 0.75 * (bands[n]['top'] - staves[bi]['rows'][4])
                    for di in range(len(staves))
                )
                for n in under_map.get(bi, [])
            )
        )
        bottom_usually_silent = len(bottom_staves) >= 2 and bottom_with_close_below <= 1

        def _valid_above_lyric(n: int, dn_i: int) -> bool:
            if staves[dn_i]['number'] != 0 or not cols_by_staff.get(dn_i):
                return False
            # Require the target top staff to also have a below-staff lyric band (true 2-voice polyphonic text split).
            if not under_map.get(dn_i):
                return False
            row = _strip_edge_dynamics(sorted_rows[n], above=True)
            if not row:
                return False
            first_raw = row[0].get('text', '').strip().lower()
            if first_raw in RUBRIC_LABELS or first_raw.rstrip(':') in _HEADER_WORDS:
                return False
            if _is_cue_band(bands[n], row, None, None, staves[dn_i], space):
                return False
            from .scripts import is_latin_only  # noqa: PLC0415
            toks = [_alpha_lower(s.get('text', '')) for s in row]
            toks = [t for t in toks if t]
            if not toks or any(t in _HEADER_WORDS for t in toks[:2]):
                return False
            # Never treat performance instructions, dynamics, or spoken priest/deacon rubrics as above-staff lyrics.
            if any(t in _CUE_KEYWORDS or t in _STRICT_MUSICAL for t in toks):
                return False
            # Detect whether the below-staff lyric band on dn_i contains an explicit parenthesized Voice-2 echo
            # (e.g. "(mag - ni - fy you.)" below Alto while Soprano holds a single word "you." above).
            below_has_paren_echo = False
            ax0_r, ax1_r = float(row[0]['x0']), float(row[-1]['x1'])
            for bn in under_map.get(dn_i, []):
                brow = sorted_rows.get(bn, [])
                p_open = next((i for i, s in enumerate(brow) if '(' in s.get('text', '')), None)
                p_close = next((i for i in range(len(brow) - 1, -1, -1) if ')' in brow[i].get('text', '')), None)
                if p_open is not None and p_close is not None and p_close > p_open:
                    px0, px1 = float(brow[p_open]['x0']), float(brow[p_close]['x1'])
                    if ax1_r >= px0 - 3.5 * space and ax0_r <= px1 + 3.5 * space:
                        below_has_paren_echo = True
                        break
            if below_has_paren_echo and 1 <= len(toks) <= 3:
                avg_s_p = sum(float(s.get('sure', 0.0)) for s in row) / max(1, len(row))
                lex_p = default_words() if all(is_latin_only(t) for t in toks) else None
                if avg_s_p >= 50.0 and (lex_p is None or all(t in lex_p for t in toks if len(t) >= 2)):
                    return True
            # Require a substantial lyric phrase spanning a real share of the staff (rules out short pencil/tempo marks
            # like 'sins alto', 'dim. leggiero', 'sostenuto', 'poco a poco').
            staff_w = max(space, float(staves[dn_i]['x1'] - staves[dn_i]['x0']))
            row_span = float(row[-1]['x1'] - row[0]['x0'])
            has_join = any(s.get('join') for s in row)
            min_span = 0.25 if (has_join and len(above_for) >= 1) else 0.35
            if row_span < min_span * staff_w:
                return False
            real_syls = [t for t in toks if len(t) >= 2 or t in ('a', 'i', 'o')]
            if len(real_syls) < (3 if has_join else 4):
                return False
            # Require real English/choral words on Latin rows (skip English lexicon check on Cyrillic/Greek/Arabic rows!).
            avg_sure = sum(float(s.get('sure', 0.0)) for s in row) / max(1, len(row))
            if avg_sure < 38.0:
                return False
            latin_row = all(is_latin_only(t) for t in toks)
            lex = default_words() if latin_row else None
            if lex:
                words_in_row: list[str] = []
                cur = ''
                for s in row:
                    cur += _alpha_lower(s.get('text', ''))
                    if not s.get('join'):
                        if cur:
                            words_in_row.append(cur)
                        cur = ''
                if cur:
                    words_in_row.append(cur)
                w_real = [w for w in words_in_row if len(w) >= 2]
                if w_real and sum(1 for w in w_real if w in lex) < 0.50 * len(w_real):
                    return False
                common_long = sum(1 for w in words_in_row if len(w) >= 3 and lex.get(w, 0) >= 20)
                if common_long < 1:
                    return False
            # Reject sparse noisy bands (e.g. stray clef letters + 1 word) from hijacking above-staff Voice 1,
            # except a clean single-word Voice-1 cadence anchor on a page that already has above-staff Voice-1 rows.
            if bands[n].get('few') and (sum(len(t) >= 2 for t in toks) < 2 or sum(len(t) for t in toks) < 5):
                if not (len(above_for) >= 1 and len(toks) == 1 and len(toks[0]) >= 3 and (not lex or lex.get(toks[0], 0) >= 200)):
                    return False
            # Distinguish true contrapuntal two-text polyphony (different text above vs below, e.g. Soprano vs Alto)
            # from imitative/staggered echoes of the same phrase already printed below the staff.
            below_toks = {
                _alpha_lower(s.get('text', ''))
                for bn in under_map.get(dn_i, [])
                for s in sorted_rows.get(bn, [])
            }
            below_toks = {t for t in below_toks if len(t) >= 2}
            above_real = [t for t in toks if len(t) >= 2]
            if above_real and below_toks:
                overlap = sum(1 for t in above_real if t in below_toks) / len(above_real)
                if overlap >= 0.55 and not (len(above_real) <= 3 and len(above_for) >= 1 and len(below_toks) >= len(above_real) + 2):
                    return False
            # Reject dense spoken prose rubrics (many words without hyphens packed much tighter than notes).
            n_cols = len(cols_by_staff[dn_i])
            if not has_join and len(toks) > max(8, int(1.5 * n_cols)):
                return False
            return True

        # Page > 0 top-of-page above-staff soprano lyrics (never page 0 where titles/composers live).
        if page > 0:
            for n in above_only:
                b = bands[n]
                under_s = [i for i, st in enumerate(staves) if st['rows'][0] > b['bottom']]
                if not under_s:
                    continue
                dn_i = min(under_s, key=lambda i: staves[i]['rows'][0])
                g_dn = (staves[dn_i]['rows'][0] - b['bottom']) / space
                if g_dn <= 2.4 and _valid_above_lyric(n, dn_i) and dn_i not in above_for:
                    above_for[dn_i] = n
                    reassigned.add(n)

        # Inter-system above-staff soprano lyrics between system k-1 bottom staff and system k top staff.
        for bi in bottom_staves:
            for n in list(under_map.get(bi, [])):
                b = bands[n]
                under_s = [i for i, st in enumerate(staves) if st['rows'][0] > b['bottom']]
                if not under_s:
                    continue
                dn_i = min(under_s, key=lambda i: staves[i]['rows'][0])
                if staves[dn_i]['number'] != 0 or dn_i in above_for:
                    continue
                g_up = (b['top'] - staves[bi]['rows'][4]) / space
                g_dn = (staves[dn_i]['rows'][0] - b['bottom']) / space
                near_top = g_dn <= 2.35 and g_dn < 0.65 * g_up
                high_ledger_top = bottom_usually_silent and g_dn <= 5.6 and g_up >= 1.8
                if (near_top or high_ledger_top) and _valid_above_lyric(n, dn_i):
                    above_for[dn_i] = n
                    reassigned.add(n)

    def _paren_indices(work: list[dict]) -> set[int]:
        inside_p: set[int] = set()
        open_idx: int | None = None
        for idx_w, syl_w in enumerate(work):
            txt_w = syl_w.get('text', '')
            if '(' in txt_w and open_idx is None:
                open_idx = idx_w
            if open_idx is not None and ')' in txt_w:
                if idx_w - open_idx >= 1:
                    inside_p.update(range(open_idx, idx_w + 1))
                open_idx = None
        return inside_p

    def _emit_entries(s_idx: int, columns: list[list[int]], texts: dict[int, str],
                      first: dict[int, int], final: dict[int, int], work: list[dict],
                      verse_fn, prefer_v2_cols: set[int] | None = None) -> int:
        added = 0
        for col_j, text in texts.items():
            column = columns[col_j]
            if prefer_v2_cols and col_j in prefer_v2_cols and any(result['notes'][at]['voice'] == 2 for at in column):
                v2_cands = [at for at in column if result['notes'][at]['voice'] == 2]
                struck_v2 = [at for at in v2_cands if not result['notes'][at].get('tie_stop')]
                use_pool = struck_v2 or v2_cands
                top = min(use_pool, key=lambda at: -result['notes'][at]['midi'])
            else:
                top = min(column, key=lambda at: (result['notes'][at]['voice'], -result['notes'][at]['midi']))
                if TIED_NOT and result['notes'][top].get('tie_stop'):
                    struck = [at for at in column if not result['notes'][at].get('tie_stop')]
                    if struck:
                        top = min(struck, key=lambda at: (result['notes'][at]['voice'], -result['notes'][at]['midi']))
            inside = (
                (first[col_j] > 0 and bool(work[first[col_j] - 1].get('join')))
                or (first[col_j] == 0 and bool(work[0].get('lead_join')))
            )
            goes_on = bool(work[final[col_j]].get('join'))
            syllabic = {(False, False): 'single', (False, True): 'begin', (True, True): 'middle', (True, False): 'end'}[(inside, goes_on)]
            verse = verse_fn(col_j, top)
            for notes in (result['notes'], result['part_notes']):
                if verse == 1:
                    notes[top]['lyric'] = text
                    notes[top]['syllabic'] = syllabic
                entries = notes[top].setdefault('lyrics', [])
                entries[:] = [item for item in entries if item[0] != verse]
                entries.append((verse, text, syllabic))
                entries.sort(key=lambda item: item[0])
            added += 1
        return added

    verse_of: dict[int, int] = {}
    last_band_of: dict[int, dict] = {}
    last_row_of: dict[int, list[dict]] = {}
    last_recited_of: dict[int, tuple[dict[int, str], list[dict]]] = {}
    above_spans_of: dict[int, list[tuple[float, float]]] = {}
    above_cols_of: dict[int, set[int]] = {}
    count = 0

    # Attach polyphonic above-staff Voice-1 lyrics first so below-staff bands seamlessly split into Voice 2 inside
    # each polyphonic cluster while still supplying Voice 1 outside it.
    for dn_i, n in sorted(above_for.items()):
        columns = cols_by_staff.get(dn_i) or []
        row = _strip_edge_dynamics(sorted_rows[n], above=True)
        if not columns or not row:
            continue
        texts, first, final, work = _align_row_to_columns(row, columns, result, space)
        if not texts:
            continue
        count += _emit_entries(dn_i, columns, texts, first, final, work, lambda _j, _top: 1)
        matched_xs = sorted(result['notes'][columns[col_j][0]]['x'] for col_j in texts)
        staff_span = max(space, result['notes'][columns[-1][0]]['x'] - result['notes'][columns[0][0]]['x'])
        if len(texts) >= 4 and (matched_xs[-1] - matched_xs[0]) >= 0.55 * staff_span:
            above_spans_of[dn_i] = [(0.0, 1e9)]
        else:
            clusters: list[tuple[float, float]] = []
            for mx in matched_xs:
                if clusters and mx - clusters[-1][1] <= 7.5 * space:
                    clusters[-1] = (clusters[-1][0], mx)
                else:
                    clusters.append((mx, mx))
            if clusters:
                last_col = max(texts)
                v2_tail_xs = []
                for k_tail in range(last_col + 1, len(columns)):
                    col_notes = [result['notes'][at] for at in columns[k_tail]]
                    if any(nt['voice'] == 1 and not nt.get('tie_stop') for nt in col_notes):
                        break
                    if any(nt['voice'] == 2 and not nt.get('tie_stop') for nt in col_notes):
                        v2_tail_xs.append(col_notes[0]['x'])
                if len(v2_tail_xs) >= 2:
                    clusters[-1] = (clusters[-1][0], max(clusters[-1][1], v2_tail_xs[-1]))
            above_spans_of[dn_i] = [(c0 - 1.8 * space, c1 + 1.8 * space) for c0, c1 in clusters]
        above_cols_of[dn_i] = set(texts.keys())

    # Process remaining below-staff bands in staff order, filtering non-sung editorial/voice cue bands.
    for index in range(len(staves)):
        cand_nums = [n for n in under_map.get(index, []) if n not in reassigned]
        if not cand_nums:
            continue
        columns = cols_by_staff.get(index) or []
        if not columns:
            continue
        for pos, number in enumerate(cand_nums):
            band = bands[number]
            row = sorted_rows[number]
            next_n = cand_nums[pos + 1] if pos + 1 < len(cand_nums) else None
            next_band = bands[next_n] if next_n is not None else None
            next_row = sorted_rows[next_n] if next_n is not None else None
            if _is_cue_band(band, row, next_band, next_row, staves[index], space):
                continue
            # Skip numbered verse-cue incipits (e.g. '3) O Son of God') printed under an empty cue measure.
            if row and re.match(r'^[1-9]\)$', row[0].get('text', '').strip()):
                if not any(band['x0'] - 1.2 * space <= result['notes'][col[0]]['x'] <= band['x1'] + 1.2 * space for col in columns):
                    continue
            first_col_x = float(result['notes'][columns[0][0]]['x'])
            staff_bars = (result.get('bars') or {}).get(index) or ()
            pre_bars = [
                float(bx) for bx in staff_bars
                if float(staves[index]['x0']) + 3.0 * space < float(bx) < first_col_x - 1.2 * space
            ]
            if pre_bars and len(row) >= 2:
                cut_bx = pre_bars[-1]
                k_pre = 0
                while k_pre < len(row) - 1 and float(row[k_pre]['x1']) <= cut_bx - 0.10 * space and not row[k_pre].get('join'):
                    k_pre += 1
                if k_pre > 0 and float(row[k_pre]['x0']) >= cut_bx - 0.50 * space:
                    row = row[k_pre:]
            if index in last_band_of:
                if not _is_stacked_verse(band, last_band_of[index], staves, space, row, prev_row=last_row_of.get(index)):
                    continue
            else:
                gap_above = float(band['top'] - staves[index]['rows'][4])
                dn_i = index + 1 if index + 1 < len(staves) else None
                inter_system = (
                    dn_i is not None
                    and staves[index].get('system') is not None
                    and staves[dn_i].get('system') is not None
                    and staves[index].get('system') != staves[dn_i].get('system')
                )
                closer_to_next = (
                    dn_i is not None
                    and (float(staves[dn_i]['rows'][0]) - float(band['bottom'])) < 1.35 * max(1.0, gap_above)
                )
                next_is_cue = (
                    next_band is not None and next_row is not None
                    and _is_cue_band(next_band, next_row, None, None, staves[index], space)
                )
                row_span_i = (float(row[-1]['x1']) - float(row[0]['x0'])) if row else 0.0
                staff_w_i = max(space, float(staves[index]['x1'] - staves[index]['x0']))
                cue_title_ok = closer_to_next or (len(row) <= 6 and row_span_i < 0.40 * staff_w_i) or not any(s.get('join') for s in row)
                if inter_system and gap_above > 4.2 * space and (
                    (next_is_cue and cue_title_ok)
                    or (width >= 2 and staves[index]['number'] == width - 1 and bottom_usually_silent and closer_to_next)
                ):
                    continue
                if row and not any(s.get('join') for s in row) and row[0].get('text', '').strip().lower() in RUBRIC_LABELS:
                    continue
            texts, first, final, work = _align_row_to_columns(row, columns, result, space)
            if not texts:
                continue
            # Wrapped 2-line reciting-tone text continuation (e.g. 'Glory to the Father,' /
            # 'and to the Son, and to the Holy | Spi-rit' stacked under the exact same reciting chord):
            # append onto Verse 1 of that reciting note (and emit any trailing cadence columns onto Verse 1).
            if (verse_of.get(index) == 1 and index in last_recited_of and index not in above_spans_of):
                prev_texts, prev_row = last_recited_of[index]
                target_col = max(prev_texts)
                same_recite = (
                    len(prev_texts) <= 2 and len(texts) <= 2
                    and set(texts.keys()).issubset(set(prev_texts.keys()))
                    and sum(len(t.split()) for t in prev_texts.values()) >= 3
                    and sum(len(t.split()) for t in texts.values()) >= 4
                )
                split_recite = (
                    min(texts) == target_col and len(texts) <= 4
                    and len(prev_texts.get(target_col, '').split()) >= 3
                    and len(texts.get(target_col, '').split()) >= 4
                    and (set(texts.keys()) - {target_col}).isdisjoint(set(prev_texts.keys()))
                )
                if same_recite or split_recite:
                    prev_end_t = prev_row[-1].get('text', '').strip() if prev_row else ''
                    cur_first_t = row[0].get('text', '').strip().lstrip('(') if row else ''
                    if (prev_end_t.endswith((',', ';', ':'))
                            or (prev_row and prev_row[-1].get('join'))
                            or (cur_first_t[:1].islower())):
                        if same_recite:
                            cont_str = ' '.join(texts[k] for k in sorted(texts))
                            tail_texts = {}
                        else:
                            cont_str = texts[target_col]
                            tail_texts = {k: v for k, v in texts.items() if k > target_col}
                        column_t = columns[target_col]
                        top_t = min(column_t, key=lambda at: (result['notes'][at]['voice'], -result['notes'][at]['midi']))
                        for notes_arr in (result['notes'], result['part_notes']):
                            old_l = notes_arr[top_t].get('lyric', '')
                            merged_l = f'{old_l} {cont_str}'.strip() if old_l else cont_str
                            notes_arr[top_t]['lyric'] = merged_l
                            entries = notes_arr[top_t].setdefault('lyrics', [])
                            old_syl = notes_arr[top_t].get('syllabic', 'single')
                            entries[:] = [(1, merged_l, old_syl) if item[0] == 1 else item for item in entries]
                        if tail_texts:
                            count += _emit_entries(index, columns, tail_texts, first, final, work, lambda _j, _top: 1)
                        merged_pt = dict(prev_texts)
                        merged_pt[target_col] = f"{merged_pt[target_col]} {cont_str}".strip()
                        merged_pt.update(tail_texts)
                        last_recited_of[index] = (merged_pt, row)
                        last_band_of[index] = band
                        last_row_of[index] = row
                        continue
            verse = verse_of.get(index, 0) + 1
            verse_of[index] = verse
            last_band_of[index] = band
            last_row_of[index] = row
            if verse == 1:
                last_recited_of[index] = (texts, row)
            paren_set = _paren_indices(work)
            paren_v2_cols: set[int] = set()
            if paren_set and verse == 1:
                cand_pcols = {c_j for c_j in texts if first[c_j] in paren_set or final[c_j] in paren_set}
                if len(cand_pcols) >= 2:
                    v2_hits = sum(
                        1 for c_j in cand_pcols
                        if any(result['notes'][at]['voice'] == 2 and not result['notes'][at].get('tie_stop') for at in columns[c_j])
                    )
                    v1_struck = sum(
                        1 for c_j in cand_pcols
                        if any(result['notes'][at]['voice'] == 1 and not result['notes'][at].get('tie_stop') for at in columns[c_j])
                    )
                    if v2_hits >= 2 and (index in above_spans_of or v1_struck <= 1):
                        paren_v2_cols = cand_pcols
            if (index in above_spans_of or paren_v2_cols) and verse == 1:
                spans = above_spans_of.get(index, ())
                taken = above_cols_of.get(index, set())
                shared_paren_cols = {
                    c_j for c_j in paren_v2_cols
                    if index not in above_spans_of
                    and any(result['notes'][at]['voice'] == 1 and not result['notes'][at].get('tie_stop') for at in columns[c_j])
                }
                count += _emit_entries(
                    index, columns, texts, first, final, work,
                    lambda col_j, _top, spans=spans, taken=taken, pcols=paren_v2_cols: (
                        2 if (col_j in pcols or col_j in taken
                              or any(ax0 <= result['notes'][columns[col_j][0]]['x'] <= ax1 for ax0, ax1 in spans)) else 1
                    ),
                    prefer_v2_cols=paren_v2_cols,
                )
                if shared_paren_cols:
                    shared_texts = {c_j: texts[c_j] for c_j in shared_paren_cols}
                    _emit_entries(index, columns, shared_texts, first, final, work, lambda _j, _top: 1)
            else:
                v_out = verse + 1 if index in above_spans_of else verse
                count += _emit_entries(index, columns, texts, first, final, work, lambda _j, _top, v=v_out: v)
    return count
